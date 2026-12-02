"""Certify a fixed radial mask or mixture on frequency and defocus intervals."""
from common import *
import ctypes as ct
from scipy.fft import dct
from math import factorial
import argparse
P=ct.POINTER(ct.c_double)
lib=ct.CDLL(str(HERE/'cap.dylib'))
lib.caps.argtypes=[ct.c_int,ct.c_int,ct.c_double]+[P]*5
def ptr(x):return np.ascontiguousarray(x,dtype=float).ctypes.data_as(P)
def sources(kind):
    if kind=='static':
        z=json.load(open('static.json'));p=np.array(z['a'])*np.exp(1j*np.array(z['phase']))
        return [p],[1.],False,4,16.,4.
    if kind=='mixture':
        z=json.load(open('mixture.json'))
        return list(np.exp(1j*np.array(z['phases']))),z['weights'],True,4,16.,4.
    D,F=map(float,kind.split('_'))
    a=next(r['a'] for r in json.load(open('diagram_masks.json')) if r['D']==D and r['F']==F)
    return [np.round(a,4)],[1.],True,4,F,D
class Verifier:
    def __init__(self,ps,ws,symmetric,fmin,fmax,D):
        n=len(ps[0]);r=np.sqrt(np.arange(1,n+1)/n);self.D=D;self.sym=symmetric
        self.T=np.sum(np.array(ws)*[np.mean(abs(p)**2) for p in ps])
        gram=np.zeros((n,n),complex);self.tv=0.;self.jump=0.
        for p,w in zip(ps,ws):
            d=p-np.r_[p[1:],0];jump=sum(abs(d))
            gram+=w*np.outer(d,d.conj());self.tv+=w*(r@abs(d));self.jump+=w*jump**2
        if symmetric:gram=gram.real+0j
        self.r,self.gr,self.gi=r,np.ascontiguousarray(gram.real),np.ascontiguousarray(gram.imag)
        self.K=.36*fmax*D
        self.N=max(64,int(3.7*self.K)+32)
        self.fr=(.000555*180/(np.pi*2))
        self.L=(4/np.pi*self.tv*self.fr+.36*D)/np.sqrt(self.T)
        self.dx=.005
        self.nx=1001
        self.grid=(np.arange(self.nx)-self.nx//2)*self.dx
        self.theta=np.cos(np.pi*(np.arange(self.N)+.5)/self.N)
        self.bounds=(fmin,fmax);self.count=0
    def sample(self,f,target_m=.000025,right=None):
        Q=f*self.fr;khi=.36*(f if right is None else right)*self.D
        n=len(self.r);N=self.N
        U=np.empty((n,N));V=np.empty_like(U)
        lib.caps(n,N,Q,ptr(self.r),ptr(self.gr),ptr(self.gi),ptr(U),ptr(V))
        # DCT-III yields I0 + 2*sum I_h*cos(h*theta).
        val=(dct(U,type=3,axis=1)+1j*dct(V,type=3,axis=1))/(N*np.sqrt(self.T))
        loc=(self.r[:,None]*self.theta-Q/2).ravel()
        pts=(loc/self.dx+self.nx//2);ix=np.floor(pts).astype(int)-3
        t=pts-ix
        weights=np.zeros(self.nx,complex)
        zz=val.ravel()
        for j in range(8):
            L=np.ones_like(t)
            for l in range(8):
                if j!=l:L*= (t-l)/(j-l)
            z=zz*L
            weights+=np.bincount(ix+j,weights=z.real,minlength=self.nx)+1j*np.bincount(ix+j,weights=z.imag,minlength=self.nx)
        # Exact finite Fourier sums via chirp z-transform are unnecessary. Use a Taylor series
        # in each of 24 spatial intervals to evaluate a regular depth grid.
        ns=max(1,int(np.ceil(khi/np.sqrt(8*target_m))))
        if not self.sym:ns*=2
        kg=np.linspace(0 if self.sym else -khi,khi,ns+1)
        vals=np.zeros(len(kg))
        tail=0.
        for seg in np.array_split(np.arange(self.nx),40):
            wg=weights[seg]
            if np.abs(wg).sum()<1e-19:continue
            u=self.grid[seg];center=(u[0]+u[-1])/2;h=u-center
            v=np.zeros(len(kg),complex)
            for l in range(22,-1,-1):v=v*(1j*kg)+(wg@(h**l))/float(factorial(l))
            vals+=(v*np.exp(1j*center*kg)).real
            tail+=sum(abs(wg))*(khi*max(abs(h)))**23/factorial(23)
        angerr=2*(1+2*N)*self.jump/np.sqrt(self.T)*self.K**N/factorial(N)
        interperr=sum(abs(zz))*(khi*self.dx)**8*(4*3*2*1)**2/factorial(8)
        depth=(kg[1]-kg[0])**2/8 # normalized numerator has absolute value <= sqrt(T) <= 1.
        self.count+=1
        return float(min(vals)),float(min(vals)-angerr-interperr-tail-depth-1e-7),float(kg[vals.argmin()]/(.72*f)),float(angerr+interperr+tail+depth+1e-7)
    def certify(self,goal,limit=15000):
        # A point with its Lipschitz radius either covers a closed cell or triggers bisection.
        stack=[self.bounds];leaves=[];mind=(1.,0,0);low=1.;maxerr=0.
        while stack:
            l,h=stack.pop();f=(h+l)/2
            v,lb,m,e=self.sample(f,right=h);maxerr=max(maxerr,e)
            if v<mind[0]:mind=(v,f,m)
            cover=lb-(4/np.pi*self.tv*self.fr/np.sqrt(self.T))*(h-l)/2
            if cover>=goal:
                low=min(low,cover);leaves.append([l,h,cover])
            elif (lb<goal and (h-l)<1e-6) or self.count>=limit:
                return dict(passed=False,grid_worst=mind,reason='insufficient lower bound or evaluation limit',count=self.count)
            else:
                stack.extend([(l,f),(f,h)])
        return dict(passed=True,certified=low,goal=goal,L=self.L,T=self.T,depth_and_space_error=maxerr,grid_worst=mind,count=self.count,leaves=leaves)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind');a.add_argument('goal',type=float);a.add_argument('--limit',type=int,default=50000);opt=a.parse_args()
    V=Verifier(*sources(opt.kind));res=V.certify(opt.goal,opt.limit);save('cert_'+opt.kind+'.json',res)
    print({k:v for k,v in res.items() if k!='leaves'},flush=True)
