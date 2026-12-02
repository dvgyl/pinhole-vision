"""Test whether the radial dual also controls angular Fourier modes."""
from common import *
from scipy.special import roots_legendre
from scipy.linalg import eigvalsh
def modes(n=144,mmax=65):
    d=json.load(open('dual_ring.json'));w=np.array(d['weights']).reshape(len(d['fs']),-1)[-1];w/=sum(w);ms=np.array(d['ms']);nu=np.array(d['nu'])
    f=16.;Q=.000555*180/np.pi/2*f;zs,ws=roots_legendre(10);zt,wt=roots_legendre(8)
    r=np.sqrt(np.arange(n+1)/n);mats=np.zeros((mmax+1,n,n));tmp=[]
    for i in range(n):
        br=np.unique(np.clip(np.r_[r[i:i+2],r+Q,r-Q,Q-r],r[i],r[i+1]))
        for lo,hi in zip(br[:-1],br[1:]):
            rs=lo+(hi-lo)*(zs+1)/2
            for rr,rw in zip(rs,ws*(hi-lo)*rs):
                cuts=np.arccos(np.clip((r*r-rr**2-Q**2)/(2*Q*rr),-1,1))
                da=cuts[:-1]-cuts[1:];js=np.nonzero(da>0)[0]
                t=cuts[js+1,None]+(1+zt)*da[js,None]/2
                r2=rr**2+Q**2+2*rr*Q*np.cos(t)
                angle=np.arctan2(Q*np.sin(t),rr+Q*np.cos(t))
                val=rw*da[js,None]*wt/(2*np.pi)*(np.cos(np.pi*4/.555*(r2-rr**2)[:,:,None]*ms)@w)
                a=np.cos(angle);last=np.ones_like(a);prev=None
                for k in range(mmax+1):
                    mats[k,i,js]+=np.sum(val*last,axis=1)
                    if k==0:prev,last=last,a
                    else:prev,last=last,2*a*last-prev
    for k,B in enumerate(mats):
        B=n*(B+B.T)/2
        top=eigvalsh(B-np.diag(nu),subset_by_index=(n-1,n-1))[0]
        clear=B.sum()/n
        tmp.append(dict(m=k,eig=float(top),clear_test=float(clear),dual=float(nu.mean()+top)))
    save('angular_modes.json',tmp);print(sorted(tmp,key=lambda v:-v['dual'])[:8],flush=True)
if __name__=='__main__':modes()
