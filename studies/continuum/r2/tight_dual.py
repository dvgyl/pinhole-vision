"""Compute and verify a dual bound for fixed equal-area rings with a midpoint lens."""
from common import *
from scipy.special import roots_legendre
from scipy.linalg import eigh
from scipy.optimize import minimize
from math import factorial
def cap_matrix(n,t,Q,order):
    # Each ordered pair of disc indicators gives a sum of two circular caps.
    r=np.sqrt(np.arange(1,n+1)/n);g,w=roots_legendre(order);c=(Q**2+r[:,None]**2-r[None,:]**2)/(2*Q*r[:,None])
    a=np.arccos(np.clip(c,-1,1));theta=a[:,:,None]*(1+g)/2
    X=r[:,None,None]*np.cos(theta)-Q/2
    wt=a[:,:,None]*w/2*(2/np.pi)*r[:,None,None]**2*np.sin(theta)**2
    rows=[]
    for k in t:
        cap=np.sum(wt*np.cos(k*X),axis=2);disc=cap+cap.T
        base=np.pad(disc,((1,0),(1,0)));rows.append(n*np.diff(np.diff(base,axis=0),axis=1))
    return np.array(rows)
def run(n=144):
    f=16.;ms=np.linspace(0,2,97);t=.72*f*ms
    H=cap_matrix(n,t,.000555*f*180/(np.pi*2),48)
    Hf=H.reshape(len(ms),-1)
    def fg(x,b,detail=False):
        z=x[:-n]*7;a=np.exp(z-max(z));a/=sum(a);nu=x[-n:]
        M=(a@Hf).reshape(n,n)-np.diag(nu);s,V=eigh(M,check_finite=False)
        if detail:return dict(n=n,f=f,ms=ms.tolist(),weights=a.tolist(),nu=(nu+s[-1]).tolist(),sampled=float(nu.mean()+s[-1]))
        e=np.exp(b*(s-s[-1]));tot=sum(e);e/=tot;W=(V*e)@V.T;da=Hf@W.ravel()
        return nu.mean()+s[-1]+np.log(tot)/b,np.r_[7*a*(da-da@a),1/n-np.diag(W)]
    x=np.r_[np.zeros(len(ms)),json.load(open('dual_ring.json'))['nu']]
    for beta,it in [(90,110),(450,150),(1700,200),(6000,300),(30000,350),(100000,450)]:
        res=minimize(fg,x,args=(beta,),jac=True,method='L-BFGS-B',options={'maxiter':it,'ftol':3e-16,'maxcor':24})
        x=res.x;out=fg(x,beta,True);save('tight_dual.json',out);print(beta,out['sampled'],flush=True)
    # Independently rebuild on a doubled integration rule.
    sel=np.array(out['weights'])>1e-12
    w=np.array(out['weights'])[sel];w/=sum(w)
    A=np.einsum('i,ijk->jk',w,cap_matrix(n,t[sel],.000555*f*180/(np.pi*2),96))
    nu=np.array(out['nu']);margin=2e-5
    D=np.diag(nu+margin)-A;L=np.linalg.cholesky(D)
    residual=np.linalg.norm(D-L@L.T,np.inf)
    out.update(replay_weights=w.tolist(),replay_ms=ms[sel].tolist(),cert_radius=margin,residual=float(residual),upper=float(nu.mean()+margin))
    save('tight_dual.json',out)
if __name__=='__main__':run()
