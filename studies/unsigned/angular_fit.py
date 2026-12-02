"""Fit a continuous radial test intensity for the global energy upper bound."""
import json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from scipy.interpolate import interp1d


def geometry(r,x,n):
    theta0=np.arccos(np.clip((1-r*r-4*x*x)/(4*x*max(r,1e-12)),-1,1))
    gx,gw=roots_legendre(n)
    theta=theta0+(np.pi-theta0)*(gx+1)/2
    u=np.cos(theta)*r
    Y=np.sqrt(np.maximum(0,1-(abs(u+x)+x)**2))
    y=Y[:,None]*(gx+1)/2
    vals=[np.full(y.shape,r*r),np.broadcast_to((r*r+4*x*(u+x))[:,None],y.shape),
                                   u[:,None]**2+y*y,(u[:,None]+2*x)**2+y*y]
    weights=(np.pi-theta0)*gw[:,None]*gw*Y[:,None]
    clear=8*(1-x)**2*(2+x)/3
    return np.stack(vals,axis=-1),weights*2/clear


def fit():
    x=.000555*180*16/(4*np.pi)
    base=json.loads(Path('angular_majorant.json').read_text())
    p=base['p']
    cut=(1-2*x)**2
    u=np.unique(np.r_[np.linspace(0,1,129),cut,cut+np.geomspace(1e-6,.04,23),np.linspace(.88,1,81)])
    J=np.interp(u,(np.arange(32)+.5)/32,base['J'])
    geo=[geometry(np.sqrt(v),x,40) for v in u]
    # The coefficient of a trial pixel intensity is four times its conditional mean.
    # geometry returns the integral including that factor.
    l,r=np.triu_indices(4,1)
    def degrees(J):
        coeff=[]
        for v,w in geo:
            s=np.interp(v,u,J)
            logits=-p/2*np.log(s)
            off=logits.max(-1,keepdims=True)
            ex=np.exp(logits-off)
            den=(ex[...,l]*ex[...,r]).sum(-1)
            h=np.exp((np.log(6)-np.log(den)-2*off[...,0])/p)
            g=h/(2*s[...,0])*ex[...,0]*ex[...,1:].sum(-1)/den
            coeff.append((w*g).sum())
        return np.asarray(coeff)
    # Simultaneous variation with a finite-difference estimate of the local slope.
    for it in range(110):
        g=degrees(J)
        target=np.trapezoid(g*J,u)/np.trapezoid(J,u)
        dj=.0001*J
        slope=[]
        for k,(v,w) in enumerate(geo):
            s=np.interp(v,u,J)
            s[...,0]+=dj[k]
            log=-p/2*np.log(s)
            off=log.max(-1,keepdims=True)
            ex=np.exp(log-off)
            den=(ex[...,l]*ex[...,r]).sum(-1)
            h=np.exp((np.log(6)-np.log(den)-2*off[...,0])/p)
            d=(w*h/(2*s[...,0])*ex[...,0]*ex[...,1:].sum(-1)/den).sum()
            slope.append((d-g[k])/dj[k])
        J+=.7*np.clip((target-g)/np.minimum(slope,-.1),-.04,.04)
        J/=J[0]
        if it%25==0:
            print(it,g.min(),g.max(),flush=True)
    out=dict(u=u.tolist(),J=J.tolist(),p=p,degree=degrees(J).tolist())
    Path('angular_fit.json').write_text(json.dumps(out)+'\n')


if __name__=='__main__':
    fit()
