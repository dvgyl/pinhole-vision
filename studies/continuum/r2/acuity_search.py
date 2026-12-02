"""Optimize the depth and frequency constraints that define the first Barten crossing."""
from common import *
from pinhole_vision.observer import intrinsic_mtf,csf_neural,cutoff_cpd,logmar
from scipy.special import logsumexp
n=64;depth=np.linspace(0,4,37);fs=np.arange(1.,40.)
# Model the integer-frequency bins used by the visual reader with area-weighted quadrature.
def prepare():
    result=[]
    for lam,w in zip(optical.POLY_L,optical.WEIGHTS):
        scales=optical.POLY_L,optical.WEIGHTS
        optical.POLY_L,optical.WEIGHTS=[lam],[w]
        vals=[]
        for offset in [-np.sqrt(1/12),np.sqrt(1/12)]:
            sc,i,j,mat=optical.matrices(n,fs+offset,depth,6)[0]
            allcol=np.zeros((len(mat),n*n),complex)
            allcol[:,i*n+j]=mat*np.repeat((fs+offset)/(2*fs),len(depth))[:,None]
            vals.append(allcol)
        mat=sum(vals);cols=np.flatnonzero(np.any(mat!=0,axis=0))
        result.append((sc,cols//n,cols%n,np.ascontiguousarray(mat[:,cols])))
        optical.POLY_L,optical.WEIGHTS=scales
    return result
def run(deeper=False,zero=False):
    data=prepare()
    initial=json.load(open('task_barten_40.json'))['best'];native=json.load(open(PREV/'poly_80_polished.json'))['best'];best={};hist=[]
    def sample(x):return np.interp((np.arange(n)+.5)/n,(np.arange(len(x))+.5)/len(x),x)
    seeds=[('phase',initial['phase']),('phase',native['hybrid']),('hybrid',initial['hybrid']),('hybrid',None)]
    if deeper:
        old=json.load(open('task_acuity_64.json'))['best'];seeds=[('phase',old['hybrid']),('phase',old['phase']),('hybrid',old['hybrid']),('hybrid',None)]
    if zero:
        model=json.load(open('task_acuity_64.json'))['best']
        seeds=[('phase',model['phase']),('hybrid',model['hybrid']),('hybrid',None)]
    for cls,seed in seeds:
        hy=cls=='hybrid'
        if seed is None:seed=best['phase']
        a,p=sample(seed['a']),sample(seed['phase']);x=np.r_[a,p] if hy else p
        def obj(x,target,beta,only=False):
            a=x[:n] if hy else np.ones(n);p=x[n:] if hy else x;T=np.mean(a*a)
            if T<1e-10:return 8. if only else (1e5,np.zeros_like(x))
            G=intrinsic_mtf(fs)*csf_neural(fs,120*np.pi*4*T)
            photon=1/(.03*1.24e6*120*np.pi*4*T)
            dl=.5*photon/(T*(photon+3e-8/(1-np.exp(-(fs/7)**2))))
            H=0;mem=[]
            for sc,i,j,M in data:
                ph=np.exp(1j*sc*(p[i]-p[j]));z=ph*a[i]*a[j];H=H+(M@z).real;mem.append((ph,z))
            H=H.reshape(len(fs),-1)/T;C=H*G[:,None]
            if only:
                return max(logmar(cutoff_cpd(np.r_[0.,fs],np.r_[1.,np.maximum(0,h)],120*np.pi*4*T)) for h in H.T)
            ind=int(np.floor(target))-1;frac=target-np.floor(target)
            # The lower frequency is included even when the target lies between bins.
            floor=np.where(fs[:ind+1]<target-2,1.25 if deeper else 1.,1.)
            scores=np.r_[(C[:ind+1]/floor[:,None]).ravel(),(1-frac)*C[ind]+frac*C[ind+1]]
            lo=min(scores);ww=np.exp(-beta*(scores-lo));sm=sum(ww);ww/=sm
            grad=np.zeros_like(C);grad[:ind+1]=ww[:-len(depth)].reshape(ind+1,-1)/floor[:,None]
            grad[ind]+=(1-frac)*ww[-len(depth):];grad[ind+1]+=frac*ww[-len(depth):]
            gt=np.sum(grad*C*(dl[:,None]-1/T))
            gp=np.zeros(n);ga=gt*2*a/n
            for (sc,i,j,M),(ph,z) in zip(data,mem):
                cf=(grad*G[:,None]).ravel()@M/T
                t=-sc*(cf*z).imag
                gp+=np.bincount(i,t,minlength=n)-np.bincount(j,t,minlength=n)
                if hy:
                    t=(cf*ph).real;ga+=np.bincount(i,t*a[j],minlength=n)+np.bincount(j,t*a[i],minlength=n)
            return -lo+np.log(sm)/beta,-np.r_[ga,gp] if hy else -gp
        bestv=obj(x,1,1,True);bx=x.copy()
        for off,beta,nit in [(1,10,80),(1.3,30,110),(.75,70,120),(.45,180,130),(.25,350,100)]:
            target=min(38.8,37.3*10**(-bestv)+off)
            res=minimize(obj,x,args=(target,beta),jac=True,method='L-BFGS-B',bounds=([(0 if zero else .015,1)]*n+[(None,None)]*n if hy else None),options={'maxiter':nit,'ftol':2e-13})
            v=obj(res.x,1,1,True)
            if v<=bestv:bestv=v;bx=res.x.copy()
            x=bx.copy()
        a=x[:n] if hy else np.ones(n);p=x[n:] if hy else x
        if cls not in best or bestv<best[cls]['train']:
            best[cls]=dict(train=bestv,T=float(np.mean(a*a)),a=a.tolist(),phase=p.tolist())
        hist.append([cls,bestv,float(np.mean(a*a))]);save('task_acuity_64'+('_zero' if zero else '_restart' if deeper else '')+'.json',dict(best=best,history=hist));print(hist[-1],flush=True)
if __name__=='__main__':
    import sys
    restart='--restart' in sys.argv
    if restart:depth=np.linspace(0,4,61)
    run(restart or "--zero" in sys.argv,"--zero" in sys.argv)
