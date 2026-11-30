"""Deterministic formula checks and figures; no random draws or dynamic refits.

Run: python analysis/evaluate_extension.py --output NEW_DIRECTORY
Only Python standard library and reportlab are required. Existing outputs are refused.
"""
from pathlib import Path
import math, csv, json, argparse, shutil, hashlib
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, black

ROOT=Path(__file__).resolve().parents[1]
BLUE=HexColor('#215b88'); RED=HexColor('#a54538'); GREEN=HexColor('#187454')
GRAY=HexColor('#59636d'); GRID=HexColor('#d8dde2')
def phi(x): return math.exp(-x*x/2)/math.sqrt(2*math.pi)
def Phi(x): return .5*math.erfc(-x/math.sqrt(2))
def moments(c):
    p=Phi(c/math.sqrt(2)); d=math.sqrt(2)*phi(c/math.sqrt(2))
    return c*p+d, (c*c+2)*p+c*d
def slack(z):
    p=.5*math.erfc(z/math.sqrt(2)); g=phi(z)-z*p
    s=(1+z*z)*p-z*phi(z)
    return p,g,s
def constants(c,z):
    m1,m2=moments(c);p,g,s=slack(z)
    return s*m2-2*p*c*m1,g*g*m2
def critical(z):
    p,g,s=slack(z);q=s/p;lo=0.;hi=2.
    for _ in range(55):
        mid=(lo+hi)/2;m1,m2=moments(mid)
        if q*m2-2*mid*m1>0:lo=mid
        else:hi=mid
    return (lo+hi)/2
def integrate(f,a,b,tol=2e-13):
    def rec(a,b,fa,fm,fb,S,tol,depth):
        m=(a+b)/2;fl=f((a+m)/2);fr=f((m+b)/2)
        left=(m-a)*(fa+4*fl+fm)/6;right=(b-m)*(fm+4*fr+fb)/6
        error=left+right-S
        if depth==0 or abs(error)<15*tol:return left+right+error/15
        return rec(a,m,fa,fl,fm,left,tol/2,depth-1)+rec(m,b,fm,fr,fb,right,tol/2,depth-1)
    m=(a+b)/2;fa,fm,fb=f(a),f(m),f(b)
    return rec(a,b,fa,fm,fb,(b-a)*(fa+4*fm+fb)/6,tol,24)
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def text(c,x,y,s,size=9,color=black,align='left'):
    c.setFillColor(color);c.setFont('Helvetica',size)
    getattr(c,{'left':'drawString','center':'drawCentredString','right':'drawRightString'}[align])(x,y,s)
def line(c,points,color=black,width=1,dash=None):
    c.setStrokeColor(color);c.setLineWidth(width);c.setDash(dash or [])
    p=c.beginPath();p.moveTo(*points[0])
    for a,b in points[1:]:p.lineTo(a,b)
    c.drawPath(p);c.setDash([])
def panel(c,box,xlim,ylim,xticks,yticks):
    x0,y0,x1,y1=box
    X=lambda x:x0+(x-xlim[0])/(xlim[1]-xlim[0])*(x1-x0)
    Y=lambda y:y0+(y-ylim[0])/(ylim[1]-ylim[0])*(y1-y0)
    for y in yticks:
        line(c,[(x0,Y(y)),(x1,Y(y))],GRID,.4);text(c,x0-6,Y(y)-3,f'{y:g}',8,align='right')
    for x in xticks:text(c,X(x),y0-15,f'{x:g}',8,align='center')
    line(c,[(x0,y1),(x0,y0),(x1,y0)],GRAY,.6)
    if ylim[0]<0<ylim[1]:line(c,[(x0,Y(0)),(x1,Y(0))],GRAY,.7)
    return X,Y
def legend(c,x,y,label,col,dash=None):
    line(c,[(x,y),(x+16,y)],col,1.3,dash);text(c,x+21,y-3,label,8,col)
def make_figures(out,grid,parts):
    c=canvas.Canvas(str(out/'critical_boundary.pdf'),pagesize=(560,280),invariant=1)
    text(c,35,263,'A. Individual risk: competing contributions',10)
    X,Y=panel(c,(40,53,269,218),(0,3),(-20,12),[0,1,2,3],[-20,-10,0,10])
    for key,col,dash in [('squared',RED,None),('cross',GREEN,[3,2]),('net',BLUE,None)]:
        line(c,[(X(r['c']),Y(r[key])) for r in parts],col,1.4,dash)
    line(c,[(X(critical(0)),53),(X(critical(0)),218)],GRAY,.6,[2,3])
    legend(c,43,241,'Squared correction / C0',RED)
    legend(c,43,229,'Error cross term / C0',GREEN,[3,2])
    text(c,192,145,'Net / C0',8,BLUE)
    text(c,155,24,'Local heterogeneity c',9,align='center')
    text(c,319,263,'B. Risk differences (joint minus pooled)',10)
    X,Y=panel(c,(321,53,550,218),(0,3),(-8,4),[0,1,2,3],[-8,-4,0,4])
    for key,col in [('net',BLUE),('group',RED)]:line(c,[(X(r['c']),Y(r[key])) for r in parts],col,1.5)
    line(c,[(X(critical(0)),53),(X(critical(0)),218)],GRAY,.6,[2,3])
    legend(c,324,241,'Average individual risk difference / C0',BLUE)
    legend(c,324,229,'Panel-mean risk difference / C0',RED)
    text(c,415,113,'c* = 1.187831...',8,GRAY)
    text(c,435,24,'Local heterogeneity c',9,align='center');c.save()
    c=canvas.Canvas(str(out/'local_slack.pdf'),pagesize=(560,270),invariant=1)
    text(c,35,251,'A. Moving heterogeneity boundary',10)
    X,Y=panel(c,(40,52,269,213),(0,4),(0,1.3),[0,1,2,3,4],[0,.4,.8,1.2])
    line(c,[(X(r['z']),Y(r['c_star'])) for r in grid],BLUE,1.6)
    text(c,82,145,'Conflict above this curve',9,BLUE)
    text(c,155,18,'Standardized local slack z',9,align='center')
    text(c,315,251,'B. Risk increments at c = 2',10)
    X,Y=panel(c,(321,52,550,213),(0,4),(-1.8,1.1),[0,1,2,3,4],[-1.5,-1,-.5,0,.5,1])
    for key,col in [('C_I_over_K',BLUE),('C_G_over_K',RED)]:line(c,[(X(r['z']),Y(r[key])) for r in grid],col,1.6)
    legend(c,327,235,'Individual / K*',BLUE);legend(c,442,235,'Group / K*',RED)
    text(c,435,18,'Standardized local slack z',9,align='center');c.save()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output
    if out.exists():raise RuntimeError('Output exists; choose a new directory')
    out.mkdir(parents=True)
    normal=[]
    for z in [0,.25,.5,1,2,3,4]:
        closed=slack(z)
        for power in range(3):
            numeric=integrate(lambda r:r**power*phi(z+r),0,14)
            normal.append({'z':z,'power':power,'closed':closed[power],'quadrature':numeric,'absolute_error':abs(closed[power]-numeric)})
    # slack() returns p,g,s, corresponding exactly to powers 0,1,2.
    for c in [0,.5,critical(0),2,3]:
        for power,closed in enumerate(moments(c),1):
            numeric=integrate(lambda x:x**power*phi((x-c)/math.sqrt(2))/math.sqrt(2),0,20)
            normal.append({'z':-c,'power':power,'closed':closed,'quadrature':numeric,'absolute_error':abs(closed-numeric)})
    maxerr=max(r['absolute_error'] for r in normal);assert maxerr<1e-10
    write_csv(out/'moment_checks.csv',normal)
    grid=[];maxroot=0
    for j in range(401):
        z=j/100;ci,cg=constants(2,z);root=critical(z);m1,m2=moments(root);p,g,s=slack(z)
        maxroot=max(maxroot,abs(s/p*m2-2*root*m1))
        grid.append({'z':z,'c_star':root,'p':p,'g':g,'s':s,'C_I_over_K':ci,'C_G_over_K':cg})
    assert all(a['c_star']>b['c_star'] for a,b in zip(grid,grid[1:]))
    assert all(a['C_G_over_K']>b['C_G_over_K']>0 for a,b in zip(grid,grid[1:]))
    assert all(r['C_I_over_K']<0 for r in grid)
    assert abs(critical(0)-1.1878314535224144)<2e-14
    # Section 5.1 uses the individual-minus-mean risk difference for deviations.
    lo,hi=0.,critical(0)
    for _ in range(55):
        mid=(lo+hi)/2
        individual,group=constants(mid,0)
        if individual>group:lo=mid
        else:hi=mid
    relative_root=(lo+hi)/2
    assert abs(relative_root-0.72118)<5e-6
    write_csv(out/'local_slack.csv',grid)
    parts=[]
    for j in range(601):
        x=j/200;m1,m2=moments(x)
        parts.append({'c':x,'squared':m2,'cross':-2*x*m1,'net':m2-2*x*m1,'group':m2/math.pi})
        ci,cg=constants(x,0)
        assert abs(2*ci-(m2-2*x*m1))<2e-14 and abs(2*cg-m2/math.pi)<2e-14
    write_csv(out/'critical_boundary.csv',parts)
    h=1e-6;dnum=(constants(2,h)[0]-constants(2,0)[0])/h
    dexact=-4*phi(0)*Phi(math.sqrt(2));assert abs(dnum-dexact)<1e-5
    kktmax=0.;zerocases=0
    for omega in [.5,2.]:
      for chi in [-.7,0.,.7]:
       B=chi-1
       for tau in [0.,.03,.4]:
        for Q in [-.5,0.,.4]:
         for G in [-2.,0.,2.]:
          for kap in [0.,.5,2.]:
            lam=max(G+chi*Q-kap,0)/(omega+tau*chi*chi)
            D=Q-tau*chi*lam;P=G+B*Q-(omega+tau*B*chi)*lam
            residual=P-G-B*D
            errs=[max(P+D-kap,0),abs(residual/omega+lam),abs(lam*(P+D-kap))]
            if tau:errs.append(abs(-B*residual/omega+(D-Q)/tau+lam))
            else:assert D==Q;zerocases+=1
            if chi==0:assert D==Q
            kktmax=max(kktmax,*errs)
    assert kktmax<1e-12
    src=ROOT/'analysis/paired_risk_source.csv'
    rows=list(csv.DictReader(src.open(encoding='utf-8-sig')));rmse=[]
    for r in rows:
        n,t=int(r['N']),int(r['T']);J,P=float(r['joint']),float(r['P'])
        rmse.append({'N':n,'T':t,'loss':r['loss'],'root_mean_squared_error_joint':math.sqrt(J/(n*t)),'root_mean_squared_error_P':math.sqrt(P/(n*t)),'relative_joint_vs_P_percent':100*(math.sqrt(J/P)-1)})
    write_csv(out/'rmse_existing_results.csv',rmse)
    make_figures(out,grid,parts)
    validation={'new_random_draws':0,'new_dynamic_fits':0,'checks':'Deterministic arithmetic and quadrature checks, not interval-certified integration or proof','normal_moment_max_abs_error':maxerr,'root_residual_max':maxroot,'binding_root':critical(0),'threshold_decreasing_on_grid':True,'group_cost_decreasing_on_grid':True,'individual_initial_derivative_numeric':dnum,'individual_initial_derivative_proved':dexact,'zero_strength_arithmetic_cases':zerocases,'halfspace_KKT_max_residual':kktmax,'RMSE_source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'RMSE_intervals_added':False,'scope':'Common covariance, common finite local slack only; independent of original dynamic experiment','python_dependencies':'standard library, reportlab'}
    validation['relative_response_root']=relative_root
    (out/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(json.dumps(validation,indent=2))
if __name__=='__main__':main()
