"""Integrate the physical through-focus response and bound the omitted tails."""
from pathlib import Path
import json
import numpy as np
from scipy.special import roots_legendre


def verify():
    R=.002
    f=16*180/np.pi
    x=555e-9*f/(2*R)
    mmax=160.
    ms=np.linspace(-mmax,mmax,16001)
    b=1-x
    g,w=roots_legendre(24)
    t=((np.arange(128)[:,None]+(g+1)/2)/128).ravel()
    z=b*(1-t*t)
    wx=np.tile(w,128)*b*t/128
    chord=2*np.sqrt(1-(z+x)**2)
    out={}
    for dim in [1,2]:
        if dim==1:
            h=b*np.sinc(2*ms*f*R*b)
            exact=b/(2*R*f)
            jump=1/R
        else:
            h=np.concatenate([np.cos(2*np.pi*f*R*s[:,None]*z)@(2*wx*chord/np.pi)
                               for s in np.array_split(ms,160)])
            exact=8*b*b*(2+x)/(3*np.pi**2*R*f)
            jump=4*np.sqrt(1-x*x)/(np.pi*R)
        estimate=np.trapezoid(h*h,ms)
        tail=jump**2/(2*np.pi**2*f*f*mmax)
        assert estimate<exact and exact-estimate<tail
        out[str(dim)]=dict(finite_integral=float(estimate),exact=exact,tail_upper=tail,
                           depth_cutoff=mmax,half_mesh_change=float(abs(np.trapezoid(h[::2]**2,ms[::2])-estimate)))
    return out


if __name__=='__main__':
    Path('parseval_continuum.json').write_text(json.dumps(verify(),indent=2)+'\n')
