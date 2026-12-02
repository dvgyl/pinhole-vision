"""Refine a physical mixture and a Shor field on denser optical constraints."""
from common import *
from radial import coefficients
import argparse
def run(kind):
    n=144 if kind=='shor' else 112
    fs=np.r_[np.linspace(4,16,37),15.8];ms=np.linspace(0,2,57)
    C,i,j=coefficients(n,fs,ms,5)
    if kind=='shor':
        U=np.array(json.load(open('shor_primal.json'))['u']);x=U.ravel()
        def fg(x,beta,ret=False):
            v=x.reshape(n,-1);norm=np.linalg.norm(v,axis=1);u=v/norm[:,None];val=C@(u@u.T)[i,j];m=min(val)
            if ret:return dict(n=n,u=u.tolist(),train=float(m))
            al=np.exp(-beta*(val-m));sm=sum(al);al/=sm;B=np.zeros((n,n));B[i,j]=al@C;g=-(B+B.T)@u
            return -m+np.log(sm)/beta,((g-u*np.sum(g*u,axis=1)[:,None])/norm[:,None]).ravel()
    else:
        mix=json.load(open('mixture.json'));g=6
        p=np.array([np.interp((np.arange(n)+.5)/n,(np.arange(len(z))+.5)/len(z),np.unwrap(z)) for z in mix['phases']])
        rng=np.random.default_rng(5);p[3:]=p[:3]+rng.normal(0,.75,(3,n));x=np.r_[p.ravel(),np.log(np.r_[np.array(mix['weights'][:3])*.8,[.08,.06,.06]])]
        def fg(x,beta,ret=False):
            p=x[:-g].reshape(g,n);z=x[-g:];w=np.exp(z-max(z));w/=sum(w)
            d=p[:,i]-p[:,j];co=np.cos(d);val=C@(w@co);m=min(val)
            if ret:return dict(n=n,phases=p.tolist(),weights=w.tolist(),train=float(m))
            al=np.exp(-beta*(val-m));sm=sum(al);al/=sm;cf=al@C
            dm=np.sin(d)*w[:,None]*cf
            grad=np.array([np.bincount(i,v,minlength=n)-np.bincount(j,v,minlength=n) for v in dm]);av=co@cf
            return -m+np.log(sm)/beta,np.r_[grad.ravel(),-w*(av-av@w)]
    for beta,it in [(2000,130),(10000,180),(40000,240),(150000,280)]:
        res=minimize(fg,x,args=(beta,),jac=True,method='L-BFGS-B',options={'maxiter':it,'ftol':1e-15,'maxcor':20});x=res.x
        v=fg(x,1,True);save('refined_'+kind+'.json',v);print(beta,v['train'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind');run(a.parse_args().kind)
