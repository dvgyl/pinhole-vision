"""Verify a fixed focal mixture with Simpson quadrature and a bounded cosine recurrence."""
import json
import numpy as np
from polychromatic import HERE
from focal_sweep import R,L

if __name__=="__main__":
    sol=json.loads((HERE/"focal_sweep.json").read_text())
    p=np.array(sol["planes_from_midpoint"])
    wi=np.rint(np.array(sol["pair_weights"])*10**8).astype(np.int64)
    wi[-1]+=10**8-wi.sum()
    weights=wi/10**8
    nd=1600; step=2/nd
    off=np.rint(p/step).astype(int)
    assert max(abs(off*step-p))<1e-12
    grid=np.arange(nd+1)
    plus=grid[:,None]+off
    minus=abs(grid[:,None]-off)
    mmax=int(plus.max())
    n=512
    v=np.linspace(0,1,n+1)
    sim=np.full(n+1,2.);sim[1::2]=4;sim[[0,-1]]=1
    worst=1.
    freq=np.linspace(4,16,721)
    for seg in np.array_split(freq,24):
        x=L*seg*180/(np.pi*2*R)
        a=(1-x)[:,None]
        w=(8/np.pi)*a*np.sqrt(a)*v**2*np.sqrt(2-a*v**2)*sim/(3*n)
        angle=(360*R*step*seg)[:,None]*a*(1-v*v)
        # For |angle| < .015 the omitted terms are smaller than 1e-21.
        z=angle**2
        cs=1+z*(-.5+z*(1/24+z*(-1/720+z/40320)))
        sn=angle*(1+z*(-1/6+z*(1/120+z*(-1/5040+z/362880))))
        c,s=np.ones_like(angle),np.zeros_like(angle)
        values=np.empty((len(seg),mmax+1))
        for j in range(mmax+1):
            values[:,j]=np.sum(w*c,axis=1)
            c,s=c*cs-s*sn,s*cs+c*sn
        val=((values[:,plus]+values[:,minus]) @ weights)/2
        worst=min(worst,float(val.min()))
    maxdef=2+p.max()
    k=360*R*16*maxdef
    rad=.04
    magnitude=(1+rad)**2*np.sqrt(2+(1+rad)**2)*np.exp(k*2*(1+rad)*rad)
    fourth=24*magnitude/rad**4
    quadrature=8/np.pi*fourth/(180*n**4)
    dx=L*180/(2*np.pi*R)
    xmax=16*dx
    b=360*R*maxdef
    dff=4/np.pi*(dx*dx*xmax/np.sqrt(1-xmax*xmax)+2*b*dx+(b*(1+2*xmax))**2)
    dmm=(360*R*16)**2
    interp=(dff*(freq[1]-freq[0])**2+dmm*step**2)/8
    lower=worst-quadrature-interp-1e-8
    assert lower>.0767
    result=dict(grid_min=worst,quadrature_allowance=quadrature,interpolation_allowance=interp,
        arithmetic_allowance=1e-8,lower=lower,integer_pair_weights=wi.tolist(),denominator=10**8)
    print(result)
    (HERE/"verified_sweep.json").write_text(json.dumps(result,indent=2))

