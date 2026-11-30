"""Exactly twelve fixed months, six saved carriers each; no replacement fits."""
from common import *
import time,traceback,datetime
from concurrent.futures import ProcessPoolExecutor,as_completed
def worker(month):
    import core_realdata as c,guard_support as g
    from certify_complete import certify
    from final_maps import p_rule,criterion,exact_calibration,exact_final
    folder=OUT/'months'/month;assert not (folder/'started.json').exists()
    save(folder/'started.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    (folder/'carriers').mkdir();(folder/'logs').mkdir()
    z=np.load(folder/'training_inputs.npz');y=z['y'];f=z['f'];T=int(z['T']);n0=int(z['n0']);symbols=list(map(str,z['symbols']));z.close()
    result={'month':month,'status':'STARTED','has_output':False,'admitted':False,'carriers':[],'final':[]};start=time.perf_counter()
    U=[];M=[];PIL=[];V=[]
    for i,s in enumerate(symbols):
        reset(g,{'T':T,'month':month,'symbol':s});g.start_log(folder/'logs'/f'{s}.jsonl.gz');t=time.perf_counter()
        rec={'month':month,'symbol':s,'status':'STARTED'};u=m=pil=v=None
        try:
            u,m,pil,v,pd=c.fit_carrier(y[i],f,T,audit_global=False)
            np.savez_compressed(folder/'carriers'/f'{s}.npz',U=u,M=m,pilot=pil,V=v)
            rec.update(status='CARRIER_COMPUTED_CERTIFICATION_PENDING',U=u,M=m,pilot=pil,V=v,optimizer=pd)
            save(folder/'carriers'/f'{s}.json',rec)
            try:cert=certify(y[i,:n0+1],f[:n0],pil,T,max_evals=262143)
            except Exception:cert={'passed':False,'status':'certificate_error','error':traceback.format_exc()}
            rec['certificate']=cert
            diag={}
            for label,eta in [('pilot',pil),('V',v),('U',u)]:
                g.STATE['context']['stage']='diagnostic_'+label
                ll,F=c.features(eta[c.TH],y[i],f);e=np.log(y[i,n0+1:])-ll[n0:]-eta[2]
                diag[label]={'K_slacks':c.BK-c.AK@eta,'H_slack':1-c.ROW@eta,'training_log_loss':float(np.mean(e*e)/2),'innovation_mean':float(np.mean(np.exp(e+eta[2]))),'lambda_min':float(np.exp(ll).min())}
            rec['diagnostics']=diag;rec['status']='CERTIFIED' if cert.get('passed') else 'UNCERTIFIED_CANDIDATE'
        except Exception:rec.update(status='CARRIER_FAILURE',error=traceback.format_exc());u=m=pil=v=None
        finally:
            rec.update(guard=g.STATE,seconds=time.perf_counter()-t)
            if g.LOG:g.LOG.close();g.LOG=None
            save(folder/'carriers'/f'{s}.json',rec)
        result['carriers'].append({k:rec.get(k) for k in ['symbol','status','certificate','seconds']})
        U.append(u);M.append(m);PIL.append(pil);V.append(v)
        save(folder/'result.json',result)
    try:
        if any(u is None for u in U):
            result['status']='NO_ALL_SIX_CARRIERS';return result
        U=np.array(U);M=np.array(M);mu,tau=c.strength(U[:,3],M[:,3,3]/T,'mom')
        emu,etau,esigned=exact_calibration(U,M,T);exactbranch=(etau==0)==(tau==0)
        result['calibration']={'raw_mean':float(U[:,3].mean()),'mu':mu,'center_clipped':mu!=float(U[:,3].mean()),'dispersion':float(U[:,3].var()),'noise':float(M[:,3,3].mean()/T),'signed_MOM':float(U[:,3].var()-M[:,3,3].mean()/T),'tau':tau,'zero_strength':tau==0,'exact_signed_MOM':str(esigned),'exact_zero_branch_matches':exactbranch}
        J=[];PP=[];Q=[];g.start_log(folder/'logs'/'final.jsonl.gz')
        for i,s in enumerate(symbols):
            reset(g,{'T':T,'month':month,'symbol':s,'stage':'final'})
            try:
                j,q,jd=c.final_row(U[i],M[i],mu,tau,T,'joint');p,pd=p_rule(U[i],M[i],q[3])
                if tau==0:assert np.max(abs(j-p))<1e-10
                jc=criterion(j,U[i],M[i],q[3],jd['b'],T);pc=criterion(p,U[i],M[i],q[3],jd['b'],T)
                assert pc['total']-jc['total']>=-1e-7
                diagnostics={}
                for label,eta in [('joint',j),('P',p)]:
                    ll,F=c.features(eta[c.TH],y[i],f);e=np.log(y[i,n0+1:])-ll[n0:]-eta[2]
                    diagnostics[label]={'training_log_loss':float(np.mean(e*e)/2),'innovation_mean':float(np.mean(np.exp(e+eta[2]))),'min_lambda':float(np.exp(ll).min())}
                exact=[]
                try:
                    assert exactbranch
                    for label,eta in [('joint',j),('P',p)]:
                        ck=exact_final(U[i],M[i],emu,etau,T,eta,label);ck['rule']=label;exact.append(ck)
                    exactok=all(x['within_T_inverse_square'] for x in exact)
                except Exception:exactok=False;exact.append({'status':'EXACT_AUDIT_FAILURE','error':traceback.format_exc()})
                result['final'].append({'symbol':s,'joint':j,'P':p,'q':q,'joint_diagnostics':jd,'P_diagnostics':pd,'joint_criterion':jc,'P_criterion':pc,'joint_slacks':c.BT-c.AT@j,'P_slacks':c.BT-c.AT@p,'fit':diagnostics,'exact_checks':exact,'exact_admitted':exactok,'guard':g.STATE})
                J.append(j);PP.append(p);Q.append(q)
            except Exception:result['final'].append({'symbol':s,'status':'FINAL_FAILURE','error':traceback.format_exc(),'guard':g.STATE})
        if len(J)!=6:
            result['status']='NO_ALL_SIX_FINAL_OUTPUT';return result
        J=np.array(J);PP=np.array(PP);Q=np.array(Q)
        np.savez_compressed(folder/'outputs.npz',U=U,M=M,pilot=np.array(PIL),V=np.array(V),q=Q,joint=J,P=PP,mu=mu,tau=tau,T=T,n0=n0,symbols=np.array(symbols))
        admitted=all(x['status']=='CERTIFIED' for x in result['carriers']) and all(x['exact_admitted'] for x in result['final'])
        result.update(status='COMPLETE_ADMITTED' if admitted else 'COMPLETE_UNCERTIFIED',has_output=True,admitted=admitted,max_rule_parameter_difference=float(np.max(abs(J-PP))),max_D_difference=float(np.max(abs(J[:,3]-PP[:,3]))),mean_D_difference=float(np.mean(J[:,3]-PP[:,3])))
        return result
    finally:
        if g.LOG:g.LOG.close();g.LOG=None
        result['seconds']=time.perf_counter()-start;save(folder/'result.json',result)
def main():
    protocol=verify_lock();assert not (OUT/'execution_start.json').exists(),'No automatic repeat fits'
    workers=min(4,os.cpu_count() or 1)
    save(OUT/'execution_start.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'workers':workers,'code_sha256':sha(__file__),'max_carriers':72})
    start=time.perf_counter();summaries=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,r['month']):r['month'] for r in protocol['calendar']}
        for future in as_completed(futures):
            month=futures[future]
            try:r=future.result();small={k:r.get(k) for k in ['month','status','has_output','admitted','seconds','max_rule_parameter_difference','max_D_difference','mean_D_difference']};small['zero_strength']=r.get('calibration',{}).get('zero_strength')
            except Exception:small={'month':month,'status':'WORKER_FATAL','has_output':False,'error':traceback.format_exc()};save(OUT/'months'/month/'fatal.json',small)
            summaries.append(small);save(OUT/'run_status.json',sorted(summaries,key=lambda r:r['month']));print(json.dumps(native({'completed_months':len(summaries),'elapsed_seconds':time.perf_counter()-start,**small})),flush=True)
    save(OUT/'execution_end.json',{'months_returned':len(summaries),'seconds':time.perf_counter()-start,'new_carrier_cap':72,'no_replacement_fits':True})
    print('FIXED_TWELVE_MONTH_RUN_FINISHED',flush=True)
if __name__=='__main__':main()
