"""Optimize the two paper readers with the five dispersive optical operators."""
from common import *
from pinhole_vision.observer import csf_neural,intrinsic_mtf,cutoff_cpd,logmar
import argparse
from scipy.special import logsumexp

def metric(H,T,f,task):
    if task=='wiener':
        # Uniform radial intervals represent a number of Fourier modes proportional to f.
        widths=np.ones(len(f));widths[[0,-1]]=0.5
        mu=widths*f;mu/=sum(mu)
        S=1/f**2;S/=mu@S
        noise=1/(10000*T)+9/(10000*T)**2
        nd=-1/(10000*T*T)-18/(10000**2*T**3)
        mean=H.mean(0);den=(H*H).mean(0)+noise/S
        W=mean/den
        err=((1-H*W)**2)@(mu*S)+(mu*W*W).sum()*noise
        def grad(a):
            dr=2*mu*(S*(a@((W*H-1)*H))+noise*W*a.sum())
            g=2*a[:,None]*mu*S*(H*W-1)*W + dr*(1-2*H*W)/(len(H)*den)
            gt=((mu*W*W).sum()*a.sum()-np.sum(dr*W/(S*den)))*nd
            return g,gt
        return err,grad
    E=120*np.pi*4*T
    G=intrinsic_mtf(f)*csf_neural(f,E)
    noise=1/(.03*1.24e6*E)
    dl=.5*noise/(T*(noise+3e-8/(1-np.exp(-(f/7)**2))))
    h=np.maximum(H*G,1e-12); v=np.log(h)
    withfirst=np.c_[np.zeros(len(H)),v]
    # The first frequency is 1 cpd. The repo sets its zero-frequency flag to true.
    bad=v<0
    j=np.where(bad.any(1),bad.argmax(1),len(f))
    left=np.maximum(0,j-1);right=np.minimum(len(f)-1,j)
    ia=np.arange(len(H));L=v[ia,left];R=v[ia,right]
    denom=np.where((j>0)&(j<len(f)),L-R,1.)
    c=np.where(j==len(f),f[-1],np.where(j==0,1e-6,f[left]+L/denom))
    err=np.log10(37.3/c)
    def grad(a):
        dr=np.zeros_like(H);mult=-a/(np.log(10)*c)
        supported=(j>0)&(j<len(f))
        dr[ia,left]+=mult*(-R)/denom**2*supported
        dr[ia,right]+=mult*L/denom**2*supported
        dr*=h>1.000001e-12
        return dr/np.maximum(H,1e-12),np.sum(dr*dl)
    return err,grad

def run(task,n,nm,restart=False,zero=False):
    f=np.linspace(4,16,25) if task=='wiener' else np.arange(1.,38.)
    depths=np.linspace(0,4,nm)
    data=optical.matrices(n,f,depths,8)
    def evaluate(x,hy,beta,values=False):
        a=x[:n] if hy else np.ones(n);p=x[n:] if hy else x;T=np.mean(a*a)
        if T<1e-5:return 1000.,np.zeros_like(x)
        hs=0.;mem=[]
        for sc,i,j,M in data:
            z=np.exp(1j*sc*(p[i]-p[j]));field=z*a[i]*a[j]
            hs=hs+(M@field).real
            mem.append((z,field))
        H=hs.reshape(len(f),-1).T/T
        err,back=metric(H,T,f,task)
        if values:return float(max(err))
        y=beta*(err-max(err));weights=np.exp(y);weights/=sum(weights)
        g,gt=back(weights)
        gt-=np.sum(g*H)/T
        a_grad=gt*2*a/n; p_grad=np.zeros(n)
        coef=g.T.ravel()/T
        for (sc,i,j,M),(z,field) in zip(data,mem):
            v=coef@M
            phase=-sc*(v*field).imag
            p_grad+=np.bincount(i,phase,minlength=n)-np.bincount(j,phase,minlength=n)
            if hy:
                amp=(v*z).real
                a_grad+=np.bincount(i,amp*a[j],minlength=n)+np.bincount(j,amp*a[i],minlength=n)
        return max(err)+logsumexp(y)/beta,np.r_[a_grad,p_grad] if hy else p_grad
    init=json.loads((PREV/'poly_80_polished.json').read_text())['best']
    def sample(z):return np.interp((np.arange(n)+.5)/n,(np.arange(len(z))+.5)/len(z),z)
    results={}; hist=[]
    phase=sample(init['phase']['phase']); hy=init['hybrid']
    start=[('phase',np.ones(n),phase),('phase',np.ones(n),sample(hy['phase'])),
           ('hybrid',sample(hy['a']),sample(hy['phase'])),('hybrid',np.ones(n),None)]
    if restart:
        old=json.load(open(HERE/f'task_{task}_{n}.json'))['best']
        results={}
        for label,model in old.items():
            both=label=='hybrid'
            initial_x=np.r_[model['a'],model['phase']] if both else np.asarray(model['phase'])
            results[label]=dict(model,train=evaluate(initial_x,both,1,True))
        start=[('phase',np.ones(n),np.asarray(old['hybrid']['phase'])),('phase',np.ones(n),np.asarray(old['phase']['phase'])),
               ('hybrid',np.asarray(old['hybrid']['a']),np.asarray(old['hybrid']['phase'])),('hybrid',np.ones(n),None)]
    for k,a,p in start:
        if p is None:p=np.asarray(results['phase']['phase'])
        both=k=='hybrid';x=np.r_[a,p] if both else p.copy()
        b=[(0 if zero else .015,1)]*n+[(None,None)]*n if both else None
        bestx=x.copy();best=evaluate(x,both,1,True)
        test=x.copy()+np.random.default_rng(199).normal(0,0.003,size=x.shape); vec=np.random.default_rng(22).normal(size=x.shape)
        loss,gg=evaluate(test,both,180);eps=2e-6
        fd=(evaluate(test+eps*vec,both,180)[0]-evaluate(test-eps*vec,both,180)[0])/(2*eps)
        assert abs(fd-gg@vec)<3e-5,(fd,gg@vec)
        for beta,nit in [(100,48),(450,80),(2000,100),(9000,100)]:
            def cb(v):
                nonlocal best,bestx
                s=evaluate(v,both,1,True)
                if s<best:best=s;bestx=v.copy()
            res=minimize(evaluate,x,args=(both,beta),jac=True,method='L-BFGS-B',bounds=b,callback=cb,
              options={'maxiter':nit,'ftol':3e-13,'gtol':3e-8,'maxls':30})
            x=bestx.copy()
        a=x[:n] if both else np.ones(n)
        hist.append([k,best,float(np.mean(a*a))])
        if k not in results or best<results[k]['train']:
            results[k]=dict(train=best,a=a.tolist(),phase=(x[n:] if both else x).tolist(),T=float(np.mean(a*a)))
        print(hist[-1],flush=True)
        save(f'task_{task}_{n}'+('_zero' if zero else '_restart' if restart else '')+'.json',dict(task=task,rings=n,depths=depths.tolist(),freq=f.tolist(),best=results,history=hist))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('--rings',type=int,default=40);p.add_argument('--depths',type=int,default=25)
    p.add_argument('--restart',action='store_true');p.add_argument('--zero',action='store_true');args=p.parse_args();run(args.task,args.rings,args.depths,args.restart or args.zero,args.zero)
