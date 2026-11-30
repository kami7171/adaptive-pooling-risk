"""Exact rational MOM and convex QP certificates, standard library only.

The stored float carriers are exact dyadic inputs; covariance is symmetrized.
The fixed protection and budget constants are their exact decimal values.
An active set may be proposed numerically, but every certificate is checked exactly.
"""
from fractions import Fraction as F
import itertools,math
ZERO=F(0); ONE=F(1)
def rat(x):return F.from_float(float(x))
def decode(x):return F.from_float(float.fromhex(x))
def dot(a,b):return sum((x*y for x,y in zip(a,b)),ZERO)
def mv(A,x):return [dot(a,x) for a in A]
def tr(A):return [list(r) for r in zip(*A)]
def mm(A,B):return [[dot(a,b) for b in tr(B)] for a in A]
def solve(A,b):
    n=len(b);R=[list(a)+[v] for a,v in zip(A,b)]
    for j in range(n):
        pivot=next((i for i in range(j,n) if R[i][j]),None)
        if pivot is None:raise ValueError('singular')
        R[j],R[pivot]=R[pivot],R[j];d=R[j][j]
        R[j]=[v/d for v in R[j]]
        for i in range(n):
            if i!=j and R[i][j]:
                c=R[i][j];R[i]=[u-c*v for u,v in zip(R[i],R[j])]
    return [r[-1] for r in R]
def spd(A):
    n=len(A);L=[[ZERO]*n for _ in range(n)];d=[]
    assert A==tr(A)
    for j in range(n):
        v=A[j][j]-sum((L[j][k]**2*d[k] for k in range(j)),ZERO)
        if v<=0:return False
        d.append(v);L[j][j]=ONE
        for i in range(j+1,n):L[i][j]=(A[i][j]-sum((L[i][k]*L[j][k]*d[k] for k in range(j)),ZERO))/v
    return True
ID=[[F(int(i==j)) for j in range(4)] for i in range(4)]
A=ID+[[-v for v in r] for r in ID]+[[ONE,ONE,ZERO,ZERO],[ONE,ONE,ZERO,F('0.45')],[ONE,ONE,ZERO,ONE]]
B=list(map(F,['0.64','0.60','1.5','0.66','-0.04','-0.04','4','-0.12','0.88','0.92','1']))

def carrier(u,M,center,strength):
    v=M[3][3];beta=[M[j][3]/v for j in range(3)]
    Om=[[M[i][j]-v*beta[i]*beta[j] for j in range(3)] for i in range(3)]
    b=strength/(strength+v);tau=b*v
    d=center+b*(u[3]-center)
    q=[u[i]+beta[i]*(d-u[3]) for i in range(3)]+[d]
    if not strength:
        AA=[r[:3] for r in A];rhs=[h-r[3]*d for r,h in zip(A,B)]
        keep=[j for j,r in enumerate(AA) if any(r)]
        assert all(rhs[j]>=0 for j,r in enumerate(AA) if not any(r))
        return q[:3],Om,[AA[j] for j in keep],[rhs[j] for j in keep],keep,d,tau
    C=[[ZERO]*4 for _ in range(4)]
    for i in range(3):
        for j in range(3):C[i][j]=Om[i][j]+tau*beta[i]*beta[j]
        C[i][3]=C[3][i]=tau*beta[i]
    C[3][3]=tau
    return q,C,A,B,list(range(len(A))),None,tau

def verify_support(q,C,AA,rhs,support):
    if support:
        G=[AA[j] for j in support];V=mm(C,tr(G));K=mm(G,V)
        lam=solve(K,[dot(r,q)-rhs[j] for r,j in zip(G,support)])
        if any(l<0 for l in lam):return None
        move=mv(V,lam);x=[u-v for u,v in zip(q,move)]
    else:lam=[];x=q.copy()
    if any(dot(a,x)>h for a,h in zip(AA,rhs)):return None
    if any(dot(AA[j],x)!=rhs[j] for j in support):return None
    # Exact stationarity, dual feasibility and complementarity imply global optimum.
    delta=[u-v for u,v in zip(q,x)]
    certmove=mv(C,mv(tr([AA[j] for j in support]),lam)) if support else [ZERO]*len(q)
    assert delta==certmove
    return x,lam

def discover(q,C,AA,rhs,saved):
    z=verify_support(q,C,AA,rhs,[])
    if z:return [],z
    active=[j for j,(a,h) in enumerate(zip(AA,rhs)) if abs(float(dot(a,saved)-h))<2e-7]
    for pool in [active,list(range(len(AA)))]:
        for k in range(1,min(len(q),len(pool))+1):
            for support in itertools.combinations(pool,k):
                try:z=verify_support(q,C,AA,rhs,support)
                except ValueError:continue
                if z:return list(support),z
    raise RuntimeError('no exact KKT certificate')

def upper(x):
    assert x>=0
    y=float(x)
    return y if F.from_float(y)>=x else math.nextafter(y,math.inf)
def sqrt_upper(x):
    if not x:return 0.
    y=math.sqrt(upper(x))
    # Verify outward rounding with exact arithmetic rather than trusting libm.
    while F.from_float(y)**2<x:y=math.nextafter(y,math.inf)
    return y

def group_inputs(panel,N):
    U=[[decode(x) for x in r] for r in panel['U']]
    raw=[[[decode(x) for x in r] for r in mat] for mat in panel['M']]
    M=[[[ (mat[i][j]+mat[j][i])/2 for j in range(4)] for i in range(4)] for mat in raw]
    ix=panel['sets'][str(N)]['indices'];labels=panel['labels'];groups={}
    for label in set(labels[i] for i in ix):
        ids=[i for i in ix if labels[i]==label];mean=sum((U[i][3] for i in ids),ZERO)/len(ids)
        center=max(F('0.18'),min(F('0.58'),mean))
        variance=sum(((U[i][3]-mean)**2 for i in ids),ZERO)/len(ids)
        noise=sum((M[i][3][3] for i in ids),ZERO)/len(ids)
        signed=panel['T']*variance-noise
        groups[label]=(center,max(ZERO,signed),signed)
    return U,M,ix,groups
