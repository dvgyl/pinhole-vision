"""Compute radial witnesses for the orientation-averaged energy by exact chord lengths."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def quadrature(n,x,order):
    radii=np.sqrt(np.arange(n+1)/n)
    breaks=np.unique(np.clip(np.r_[0,1-x,radii+x,radii-x,x-radii,
                                    np.arange(n+1)/(4*n*x)],0,1-x))
    nodes,w=np.polynomial.legendre.leggauss(order)
    half=np.diff(breaks)/2
    z=((breaks[:-1]+half)[:,None]+half[:,None]*nodes).ravel()
    weight=(half[:,None]*w).ravel()*2
    left=(z-x)**2
    right=(z+x)**2
    yy=np.sqrt(np.sort(np.maximum(0,np.minimum(1-right[:,None],
         np.c_[radii[None,:]**2-left[:,None],radii[None,:]**2-right[:,None]])),axis=1))
    iz,iy=np.nonzero(np.diff(yy,axis=1)>0)
    ym=((yy[iz,iy]+yy[iz,iy+1])/2)**2
    i=np.minimum(n-1,(n*(left[iz]+ym)).astype(int))
    j=np.minimum(n-1,(n*(right[iz]+ym)).astype(int))
    return weight,iz,2*(yy[iz,iy+1]-yy[iz,iy]),i,j


def ratio(a,data,x,gradient=False):
    w,iz,dy,i,j=data
    chord=np.bincount(iz,dy*a[i]*a[j],minlength=len(w))
    total=w@chord**2
    t=a@a/len(a)
    clear=8*(1-x)**2*(2+x)/3
    if not gradient:
        return total/(clear*t)
    g=2*(w*chord)[iz]*dy
    g=np.bincount(i,g*a[j],minlength=len(a))+np.bincount(j,g*a[i],minlength=len(a))
    return -total/(clear*t),-(g-total/t*2*a/len(a))/(clear*t)


def run(n,x):
    data=quadrature(n,x,6)
    assert abs(ratio(np.ones(n),data,x)-1)<1e-12
    opt=minimize(ratio,np.ones(n),args=(data,x,True),jac=True,method='L-BFGS-B',
                 bounds=[(0,1)]*n,options=dict(maxiter=200,ftol=1e-14,gtol=1e-10))
    check=ratio(opt.x,quadrature(n,x,14),x)
    return dict(rings=n,ratio=check,T=float(opt.x@opt.x/n),a=opt.x.tolist(),order_error=abs(check+opt.fun))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--rings',type=int,nargs='+',default=[32,64,128])
    args=ap.parse_args()
    x=.000555*180*16/(4*np.pi)
    values=[run(n,x) for n in args.rings]
    print([(v['rings'],v['ratio'],v['T']) for v in values])
    Path('energy.json').write_text(json.dumps(values,indent=2)+'\n')
