"""Check the elementary functions and Gauss nodes used in the dual replay."""
from common import *
from decimal import Decimal as D,localcontext
from scipy.special import roots_legendre

def sincos(x):
    # Arguments in this file have magnitude below 50. Reduce them to less than 0.8.
    x=np.asarray(x)/64
    t=x*x
    c=1+t*(-1/2+t*(1/24+t*(-1/720+t*(1/40320+t*(-1/3628800+t*(1/479001600+t*(-1/87178291200+t/20922789888000)))))))
    s=x*(1+t*(-1/6+t*(1/120+t*(-1/5040+t*(1/362880+t*(-1/39916800+t*(1/6227020800+t*(-1/1307674368000+t/355687428096000))))))))
    for _ in range(6):s,c=2*s*c,(c-s)*(c+s)
    return s,c
def gauss_check(n):
    xx,ww=roots_legendre(n)
    with localcontext() as ctx:
        ctx.prec=200
        def leg(t):
            p,q=D(1),t
            for k in range(2,n+1):p,q=q,((2*k-1)*t*q-(k-1)*p)/k
            return q,n*(p-t*q)/(1-t*t)
        maxdx=D(0);maxdw=D(0)
        for j in range(n):
            x=D.from_float(float(xx[j]));rad=D('3e-15')
            assert leg(x-rad)[0]*leg(x+rad)[0]<-D('1e-34')
            for h in range(4):
                y,dy=leg(x);x-=y/dy
            y,dy=leg(x)
            assert leg(x-D('1e-65'))[0]*leg(x+D('1e-65'))[0]<0
            w=2/((1-x*x)*dy*dy)
            maxdx=max(maxdx,abs(x-D.from_float(float(xx[j]))));maxdw=max(maxdw,abs(w-D.from_float(float(ww[j]))))
        return xx,ww,float(maxdx),float(maxdw)
def replay():
    z=json.load(open('tight_dual.json'));n=z['n'];ms=np.array(z['ms']);iw=np.rint(1e10*np.array(z['weights'])).astype(int);iw[iw.argmax()]+=10**10-sum(iw);sel=iw>0
    ms,w=ms[sel],iw[sel]/1e10
    r=np.sqrt(np.arange(1,n+1)/n);Q=.000555*16*180/(np.pi*2);N=96
    g,gw,dx,dw=gauss_check(N)
    c=np.clip((Q**2+(r[:,None]-r[None,:])*(r[:,None]+r[None,:]))/(2*Q*r[:,None]),-1,1)
    a=np.arccos(c)
    assert max(abs(sincos(a)[1]-c).ravel())<3e-14
    theta=a[:,:,None]*(1+g)/2;st,ct=sincos(theta)
    X=r[:,None,None]*ct-Q/2
    wt=a[:,:,None]*gw/2*(2/np.pi)*r[:,None,None]**2*st**2
    # Bound system cosine on these particular arguments against the polynomial replay.
    K=np.zeros_like(X);delta=0.
    for m,aw in zip(ms,w):
        arg=.72*16*m*X;fast=np.cos(arg)
        delta=max(delta,float(np.max(abs(sincos(arg)[1]-fast))))
        K+=aw*fast
    assert delta<2e-13
    cap=np.sum(wt*K,axis=2);disc=cap+cap.T;A=n*np.diff(np.diff(np.pad(disc,((1,0),(1,0))),axis=0),axis=1)
    nu=np.array(z['nu']);slack=np.diag(nu+1e-5)-A;L=np.linalg.cholesky(slack)
    res=np.linalg.norm(slack-L@L.T,np.inf);prod=np.max(abs(L)@(abs(L).T@np.ones(n)))
    # See report for the per-cap quadrature and arithmetic budget.
    caperr=4e-11;operator=8*n*n*caperr
    upper=nu.mean()+1e-5+res+operator+1e-9
    save('dual_replay.json',dict(upper=upper,ring_count=n,angle_cos_error=delta,gauss_x_error=dx,gauss_weight_error=dw,cap_error=caperr,operator_error=operator,chol_residual=res,chol_product=prod,weights=iw[sel].tolist(),depths=ms.tolist()))
if __name__=='__main__':replay()
