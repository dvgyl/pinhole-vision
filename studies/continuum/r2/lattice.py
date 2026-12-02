"""Bound unrestricted fields by disintegrating one planar triangular lattice."""
from common import *
from scipy.linalg import eigh
from scipy.special import roots_legendre
from scipy.optimize import minimize
Q=.000555*16*180/(np.pi*2)
B=Q*np.array([[1,0],[.5,np.sqrt(3)/2]])
def cell(t,rpad,w,ms,opt=False):
    xy=np.array([(i,j) for i in range(-6,7) for j in range(-7,8)])
    pos=(xy+t)@B
    live=np.linalg.norm(pos,axis=1)<=1+rpad
    p=pos[live];ids=xy[live];r2=(p*p).sum(1)
    dis=ids[:,None,:]-ids[None,:,:]
    dst=dis[:,:,0]**2+dis[:,:,0]*dis[:,:,1]+dis[:,:,1]**2
    i,j=np.nonzero(np.triu(dst==1,1));n=len(p)
    K=np.zeros((n,n));K[i,j]=np.cos(np.pi*4/.555*(r2[i]-r2[j])[:,None]*ms)@w/6;K+=K.T.copy()
    v=json.load(open('dual_ring.json'))['nu'];nu=np.interp(r2,(np.arange(len(v))+.5)/len(v),v)
    def fg(l,b):
        ev,V=eigh(K-np.diag(l));y=np.exp(b*(ev-ev[-1]));sm=sum(y);y/=sm
        return l.mean()+ev[-1]+np.log(sm)/b,1/n-(V**2)@y
    if opt:
        for beta in [90,900,6000]:
            nu=minimize(fg,nu,args=(beta,),jac=True,method='L-BFGS-B',options={'maxiter':90,'ftol':1e-12}).x
    ub=nu.mean()+eigh(K-np.diag(nu),eigvals_only=True)[-1]
    return n*ub
if __name__=='__main__':
    d=json.load(open('dual_ring.json'));w=np.array(d['weights']).reshape(len(d['fs']),-1)[-1];w/=sum(w);ms=np.array(d['ms'])
    for x in [0,.15,.3,.5]:
        print(x,cell([x,.23],0,w,ms,True)*abs(np.linalg.det(B))/np.pi,flush=True)
