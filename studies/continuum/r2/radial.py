"""Assemble unrounded annular operators on a continuous midpoint-focus lens."""
from common import *
from scipy.special import roots_legendre
from scipy.linalg import eigh
from scipy.optimize import linprog
import argparse
def coefficients(n,fs,ms,order,complex_field=False):
    rows=[]
    for f in fs:
        x,area,pair=optical.projection(n,.000555*f*180/np.pi,order)
        xu,ind=np.unique(x,return_inverse=True)
        kk=.36*f*np.outer(ms,xu)
        vals=np.exp(1j*kk) if complex_field else np.cos(kk)
        for val in vals:
            re=np.bincount(pair,weights=area*val.real[ind],minlength=n*n)
            if complex_field:re=re+1j*np.bincount(pair,weights=area*val.imag[ind],minlength=n*n)
            rows.append(re)
    H=np.stack(rows);idx=np.flatnonzero(np.any(H!=0,axis=0))
    return H[:,idx],idx//n,idx%n
def dual(n):
    fs=np.array([4.,7.,9.,11.,12.,13.,14.,15.,15.5,16.]);ms=np.linspace(0,2,25)
    C,i,j=coefficients(n,fs,ms,5);K=len(C)
    print('assembled',C.shape,flush=True)
    def fun(x,beta,lookup=False):
        z=x[:K]*8;nu=x[K:];a=np.exp(z-max(z));a/=sum(a)
        B=np.zeros((n,n));B[i,j]=(a@C)*n/2;B+=B.T.copy();B[np.diag_indices(n)]-=nu
        s,V=eigh(B,check_finite=False);top=s[-1];w=np.exp(beta*(s-top));den=sum(w);w/=den
        U=(V*w)@V.T
        if lookup:return dict(sampled=float(nu.mean()+top),weights=a.tolist(),nu=(nu+top).tolist(),fs=fs.tolist(),ms=ms.tolist(),spectrum=s[-10:].tolist(),n=n)
        da=n*(C@U[i,j])
        return nu.mean()+top+np.log(den)/beta,np.r_[8*a*(da-a@da),1/n-np.diag(U)]
    x=np.zeros(K+n)
    for beta,itr in [(60,110),(350,155),(1700,180),(8000,250),(30000,280)]:
        res=minimize(fun,x,args=(beta,),jac=True,method='L-BFGS-B',options={'maxiter':itr,'ftol':1e-15,'maxcor':16})
        x=res.x
        v=fun(x,beta,True);save('dual_ring.json',v);print(beta,v['sampled'],flush=True)
def optimize(n,tag):
    if tag=='mixture':
        fs=np.r_[4.,6.,8.,10.,11.,12.,13.,14.,14.5,15.,15.5,16.]
        ms=np.linspace(0,2,25)
        C,i,j=coefficients(n,fs,ms,5)
        groups=6;D=np.array([.26,.82,1.39,1.94,.7,1.65])
        r2=4*(np.arange(n)+.5)/n
        phases=np.pi/.555*np.outer(D,r2)
        rng=np.random.default_rng(43)
        phases[-2:]+=rng.normal(0,.24,(2,n))
        x=np.r_[phases.ravel(),np.zeros(groups)]
        def fun(x,beta,out=False):
            v=x[:-groups].reshape(-1,n);w=np.exp(x[-groups:]-max(x[-groups:]));w/=sum(w)
            diff=v[:,i]-v[:,j];co=np.cos(diff)
            h=C@(w@co);vmin=min(h)
            if out:return dict(min=float(vmin),phases=v.tolist(),weights=w.tolist(),fs=fs.tolist(),ms=ms.tolist(),n=n)
            ww=np.exp(-beta*(h-vmin));tot=sum(ww);ww/=tot
            coef=ww@C
            dd=np.sin(diff)*coef*w[:,None]
            grad=np.stack([np.bincount(i,s,minlength=n)-np.bincount(j,s,minlength=n) for s in dd])
            av=co@coef
            return -vmin+np.log(tot)/beta,np.r_[grad.ravel(),-w*(av-av@w)]
        for beta,it in [(100,80),(500,150),(2500,180),(12000,200),(40000,220)]:
            res=minimize(fun,x,args=(beta,),method='L-BFGS-B',jac=True,options={'ftol':1e-14,'maxiter':it})
            x=res.x;v=fun(x,beta,True);save('mixture.json',v);print(tag,beta,v['min'],flush=True)
    else:
        fs=np.array([4.,6.,8.,10.,11.,12.,12.75,13.25,13.75,14.25,14.75,15.25,15.65,16.])
        ms=np.linspace(-2,2,39)
        C,i,j=coefficients(n,fs,ms,5,True)
        src=json.loads((PREV/'poly_144_mono.json').read_text())['best']['hybrid']
        def interp(x):return np.interp((np.arange(n)+.5)/n,(np.arange(len(x))+.5)/len(x),x)
        p0=interp(np.unwrap(src['phase']))-np.pi*2/.555*4*(np.arange(n)+.5)/n
        a=interp(src['a'])
        x=np.r_[a,p0];best=None
        data=[(1.,i,j,C)]
        for start in range(2):
            if start:x=np.r_[np.maximum(.15,a),p0+np.random.default_rng(77).normal(0,.45,n)]
            for beta,it in [(200,75),(1000,120),(5000,170),(25000,220)]:
                res=minimize(optical.objective,x,args=(n,data,beta,True),jac=True,method='L-BFGS-B',
                    bounds=[(0,1)]*n+[(None,None)]*n,options={'maxiter':it,'ftol':1e-14})
                x=res.x;s=min(optical.objective(x,n,data,1,True,True))
                if best is None or s>best:
                    best=s;save('static.json',dict(n=n,train=float(s),a=x[:n].tolist(),phase=x[n:].tolist(),T=float(np.mean(x[:n]**2)),fs=fs.tolist(),ms=ms.tolist()))
                print(tag,start,beta,s,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('n',type=int);a=p.parse_args()
    if a.kind=='dual':dual(a.n)
    else:optimize(a.n,a.kind)
