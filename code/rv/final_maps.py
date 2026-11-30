"""Unchanged P slice and independent exact-arithmetic final-map audit, reused from accepted case."""
from common import np
from fractions import Fraction as F
import core_realdata as c,guard_support as g,exact_qp as ex
rat=lambda x:F.from_float(float(x))
def p_rule(u,M,qd):
    v=M[3,3];B=M[:3,3]/v;Om=M[:3,:3]-np.outer(M[:3,3],M[3,:3])/v
    d=float(np.clip(qd,*c._config['center_interval']));p0=u[:3]+B*(d-u[3]);c._active_mu=d
    try:p,info=c.project(p0,Om,c.AT[:,:3],c.BT-c.AT[:,3]*d)
    finally:c._active_mu=None
    x=np.r_[p,d]
    ar,br=g.rational_domain(c.AT,c.BT);assert max(g.exact_violation(x,ar,br))<=0
    info.update(target_clipped=d!=qd,target_clip_displacement=d-qd)
    return x,info
def criterion(x,u,M,qd,b,T):
    v=M[3,3];B=M[:3,3]/v;Om=M[:3,:3]-np.outer(M[:3,3],M[3,:3])/v
    r=x[:3]-u[:3]-B*(x[3]-u[3]);nu=float(T*r@np.linalg.solve(Om,r)/2)
    if b==0:assert abs(x[3]-qd)<1e-14;target=0.
    else:target=float(T*(x[3]-qd)**2/(2*b*v))
    return {'nuisance':nu,'target':target,'total':nu+target}
def exact_calibration(U,M,T):
    n=len(U);mu0=sum(map(rat,U[:,3]),F(0))/n
    dispersion=sum((rat(d)-mu0)**2 for d in U[:,3])/n
    noise=sum(rat(m[3,3]) for m in M)/(n*T)
    return max(F('.01'),min(F('.58'),mu0)),max(F(0),dispersion-noise),dispersion-noise
def exact_final(u,M,mu,tau,T,stored,which):
    M=[[rat(z) for z in row] for row in M];M=[[(M[i][j]+M[j][i])/2 for j in range(4)] for i in range(4)]
    assert ex.spd(M)
    u=list(map(rat,u));v=M[3][3];B=[M[i][3]/v for i in range(3)]
    Om=[[M[i][j]-v*B[i]*B[j] for j in range(3)] for i in range(3)]
    b=T*tau/(v+T*tau) if tau else F(0);d=mu+b*(u[3]-mu)
    A,rhs=g.rational_domain(c.AT,c.BT);s=list(map(rat,stored))
    assert max(g.exact_violation(stored,A,rhs))<=0
    if which=='P' or not b:
        d=max(F('.01'),min(F('.58'),d)) if which=='P' else d
        p0=[u[i]+B[i]*(d-u[3]) for i in range(3)]
        ar=[r[:3] for r in A];br=[h-r[3]*d for r,h in zip(A,rhs)]
        support,(xp,mult)=ex.discover(p0,Om,ar,br,s[:3]);opt=xp+[d]
    else:
        q=[u[i]+B[i]*(d-u[3]) for i in range(3)]+[d]
        C=[[Om[i][j]+b*v*B[i]*B[j] for j in range(3)]+[b*v*B[i]] for i in range(3)]+[[b*v*z for z in B]+[b*v]]
        assert ex.spd(C);support,(opt,mult)=ex.discover(q,C,A,rhs,s)
    err=ex.sqrt_upper(sum((a-b)**2 for a,b in zip(s,opt)))
    return {'exact_KKT':True,'exact_full_feasibility':True,'support':support,'error_l2_from_exact_MOM_and_covariance_arithmetic':err,'within_T_inverse_square':err<=1/T**2}
