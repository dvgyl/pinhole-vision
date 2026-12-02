"""Replay the radial mixture by common-chord quadrature and check the small-span search."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from scipy.optimize import minimize
from offgrid import Disc


def radial(model,f,ms,order):
    if 'phases' in model:
        p=np.exp(1j*np.asarray(model['phases']))
        weights=np.asarray(model['weights'])
        pair=((p.T*(weights/weights.sum()))@p.conj()).real
        T=1.
    else:
        a=np.asarray(model['a'])
        v=a*np.exp(1j*np.asarray(model['phase']))
        T=np.mean(a*a)
        pair=v[:,None]*v.conj()/np.sqrt(T)
    n=len(pair)
    x=.000555*180*f/(4*np.pi)
    r=np.sqrt(np.arange(n+1)/n)
    breaks=np.unique(np.clip(np.r_[0,1-x,r+x,r-x,x-r,np.arange(n+1)/(4*n*x)],0,1-x))
    g,w=roots_legendre(order)
    dz=np.diff(breaks)/2
    z=((breaks[:-1]+dz)[:,None]+dz[:,None]*g).ravel()
    wx=(dz[:,None]*w).ravel()
    lo,hi=(z-x)**2,(z+x)**2
    y=np.sqrt(np.sort(np.maximum(0,np.minimum(1-hi[:,None],
        np.c_[r**2-lo[:,None],r**2-hi[:,None]])),axis=1))
    iz,iy=np.nonzero(np.diff(y,axis=1)>0)
    yy=((y[iz,iy+1]+y[iz,iy])/2)**2
    i=np.minimum(n-1,(n*(yy+lo[iz])).astype(int))
    j=np.minimum(n-1,(n*(yy+hi[iz])).astype(int))
    coef=4/np.pi*wx[iz]*(y[iz,iy+1]-y[iz,iy])*pair[i,j]
    chord=np.bincount(iz,coef.real,minlength=len(z))+1j*np.bincount(iz,coef.imag,minlength=len(z))
    return (np.exp(.72j*f*np.atleast_1d(ms)[:,None]*z)@chord).real


def run(repo,phase):
    rr=repo/'results/continuum'
    models={'mixture':json.loads((rr/'r2_refined_mixture.json').read_text()),
            'hybrid':json.loads((rr/'r2_static.json').read_text()),
            'phase':json.loads(phase.read_text())['best']['phase']}
    out={}
    ms=np.linspace(-2,2,101)
    for key,v in models.items():
        # R1 stores the total reference phase. R2 removes a continuous mid-span lens.
        offset=2 if key=='phase' else 0
        rows=[]
        for f in np.linspace(4,16,49):
            h=radial(v,f,ms+offset,5)
            j=h.argmin()
            rows.append((h[j],f,ms[j]))
        best=min(rows)
        for _,f,m in sorted(rows)[:4]:
            opt=minimize(lambda a:radial(v,a[0],a[1]+offset,6)[0],[f,m],method='Nelder-Mead',
                         bounds=[(4,16),(-2,2)],options=dict(maxiter=55,fatol=2e-7,xatol=3e-4))
            if opt.fun<best[0]:
                best=(opt.fun,*opt.x)
        val,f,m=best
        check=radial(v,f,m+offset,12)[0]
        out[key]=dict(point=float(check),M=float(m+2),f=float(f),order_change=float(abs(check-val)))
        print(key,out[key],flush=True)
    model=Disc('planar_0.3_1.json',18)
    endpoints=[model.score(16,t,[-.15,.15],['phase'])['phase'] for t in np.linspace(0,np.pi,129)]
    out['small_span_cartesian']=dict(min=float(abs(np.asarray(endpoints)).min()),
                                     max=float(abs(np.asarray(endpoints)).max()))
    Path('radial_replay.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path)
    ap.add_argument('phase',type=Path)
    a=ap.parse_args()
    run(a.repo,a.phase)
