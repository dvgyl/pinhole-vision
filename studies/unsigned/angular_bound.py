"""Build a radial quadratic majorant from the six endpoint pairs in each rectangle."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from energy import quadrature


def configurations(n,x):
    w,iz,dy,i,j=quadrature(n,x,7)
    mass={}
    for rows in np.split(np.arange(len(i)),np.flatnonzero(np.diff(iz))+1):
        idx=np.ravel_multi_index((i[rows],j[rows]),(n,n))
        bins=np.bincount(idx,dy[rows],minlength=n*n)
        a,b=np.nonzero(bins.reshape(n,n))
        widths=bins[a*n+b]
        l,r=np.triu_indices(len(a))
        counts=widths[l]*widths[r]*(1+(l!=r))*w[iz[rows[0]]]
        keys=np.sort(np.stack([a[l],b[l],a[r],b[r]]),axis=0)
        ids=np.ravel_multi_index(keys,(n,)*4)
        uid,jj=np.unique(ids,return_inverse=True)
        for key,val in zip(uid,np.bincount(jj,counts)):
            mass[key]=mass.get(key,0)+val
    keys=np.array(np.unravel_index(list(mass),(n,)*4)).T
    v=np.array(list(mass.values()))
    return keys,v/v.sum()


def majorant(js,p):
    # js has four strictly positive test intensities in its last axis.
    l,r=np.triu_indices(4,1)
    cost=-(p/2)*(np.log(js[...,l])+np.log(js[...,r]))
    logtotal=logsumexp(cost,axis=-1)
    h=np.exp((np.log(6)-logtotal)/p)
    shares=np.exp(cost-logtotal[...,None])
    grads=np.stack([shares[...,(l==i)|(r==i)].sum(-1)*h/(2*js[...,i]) for i in range(4)],axis=-1)
    return h,grads


def optimize(n,x):
    keys,mass=configurations(n,x)
    def loss(y,p):
        J=y/y.mean()
        h,g=majorant(J[keys],p)
        value=mass@h
        grad=np.bincount(keys.ravel(),(mass[:,None]*g).ravel(),minlength=n)
        return -value,-(grad-value/n)/y.mean()
    y=np.ones(n)
    for p in [24,96,384]:
        op=minimize(loss,y,args=(p,),jac=True,method='L-BFGS-B',bounds=[(.05,2)]*n,
                    options=dict(ftol=1e-14,gtol=1e-10,maxiter=150))
        y=op.x/op.x.mean()
    v,g=loss(y,p)
    print(n,-v,float((-n*g-v).max()),flush=True)
    return dict(J=y.tolist(),p=p,sampled_relaxation=-v)


if __name__=='__main__':
    x=.000555*16*180/(4*np.pi)
    out=optimize(32,x)
    Path('angular_majorant.json').write_text(json.dumps(out,indent=2)+'\n')
