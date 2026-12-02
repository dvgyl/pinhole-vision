"""Use shared frequency tables to validate continuous pupil witnesses."""
from common import *
from cert import Verifier,sources,ptr,lib
from math import factorial, lgamma, log, exp
from scipy.fft import dct
import argparse
class Fast(Verifier):
    def __init__(self,*args):
        super().__init__(*args)
        self.dd=.012
        # The aperture midpoint lies in [-1,1]. The artificial cap nodes lie in [-2,1].
        self.nk=max(64,int(6*self.K)+30)
        a=np.pi*(np.arange(self.nk)+.5)/self.nk
        self.ct=np.cos(a);self.bw=np.sin(a)*(-1.)**np.arange(self.nk)
        self.exp=np.ascontiguousarray(np.exp(1j*self.K*self.ct[:,None]*self.grid))
        self.kg=np.arange(-int(self.K/self.dd)-1,int(self.K/self.dd)+2)*self.dd
        self.table=self.interp(self.kg)
    def interp(self,k):
        a=k[:,None]/self.K-self.ct[None,:];near=np.abs(a).min(1)<1e-14
        a[near]=1;L=self.bw/a;L/=L.sum(1)[:,None]
        if np.any(near):L[near]=np.eye(self.nk)[np.abs(k[near,None]/self.K-self.ct).argmin(1)]
        return L
    def sample(self,f,target_m=.000025,right=None):
        Q=f*self.fr;khi=.36*(f if right is None else right)*self.D
        n=len(self.r);N=self.N;U=np.empty((n,N));V=np.empty_like(U)
        lib.caps(n,N,Q,ptr(self.r),ptr(self.gr),ptr(self.gi),ptr(U),ptr(V))
        val=(dct(U,type=3,axis=1)+1j*dct(V,type=3,axis=1))/(N*np.sqrt(self.T))
        pts=((self.r[:,None]*self.theta-Q/2)/self.dx+self.nx//2).ravel()
        ix=np.floor(pts).astype(int)-3;t=pts-ix;zz=val.ravel()
        weights=np.zeros(self.nx,complex)
        for j in range(8):
            L=np.ones_like(t)
            for l in range(8):
                if j!=l:L*= (t-l)/(j-l)
            z=zz*L
            weights+=np.bincount(ix+j,weights=z.real,minlength=self.nx)+1j*np.bincount(ix+j,weights=z.imag,minlength=self.nx)
        vals=(self.exp@weights).real
        lo=0. if self.sym else -khi
        il,ir=np.searchsorted(self.kg,[lo,khi])
        scores=self.table[il:ir]@vals
        co=np.r_[scores,self.interp(np.array([lo,khi]))@vals]
        ks=np.r_[self.kg[il:ir],lo,khi];ii=co.argmin()
        # On [-1,1] the error of Chebyshev-root interpolation of exp(i*k*x) is
        # <= 2*(K*|x|/2)^nk / nk!, for real and imaginary components separately.
        kin=4*sum(abs(weights))*exp(self.nk*log(self.K*1.25)-lgamma(self.nk+1))
        ang=2*(1+2*N)*self.jump/np.sqrt(self.T)*exp(N*log(self.K)-lgamma(N+1))
        geo=sum(abs(zz))*(khi*self.dx)**8*576/factorial(8)
        err=float(kin+ang+geo+self.dd**2/8+2e-6)
        self.count+=1
        return float(co[ii]),float(co[ii]-err),float(ks[ii]/(.72*f)),err
def get(kind):
    if kind=='refined_shor':
        u=np.array(json.load(open('refined_shor.json'))['u']);u/=np.linalg.norm(u,axis=1)[:,None]
        obj=Fast(list(u.T),np.ones(u.shape[1]),True,4,16,4.)
        dr=np.diff(np.vstack((u,np.zeros(u.shape[1]))),axis=0);obj.tv=obj.r@np.linalg.norm(dr,axis=1);obj.jump=np.sum(np.linalg.norm(dr,axis=1))**2
        return obj
    if kind=='refined_mixture':
        z=json.load(open('refined_mixture.json'));w=np.array(z['weights']);w/=sum(w)
        return Fast(list(np.exp(1j*np.array(z['phases']))),w,True,4,16,4.)
    return Fast(*sources(kind))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind');a.add_argument('goal',type=float);a.add_argument('--scan',action='store_true');args=a.parse_args()
    v=get(args.kind)
    if args.scan:
        rows=[(f,*v.sample(f)) for f in np.linspace(*v.bounds,101)]
        print(min(rows,key=lambda x:x[1]),flush=True);save('scan_'+args.kind+'.json',rows)
    else:
        res=v.certify(args.goal,100000);save('fast_'+args.kind+'.json',res);print({k:v for k,v in res.items() if k!='leaves'},flush=True)
