"""Optimize the slit edge correlations. The chain recursion constructs a physical pupil."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

A=.004
q=.0003125
f=q/555e-9


def problem(n, span, continuous):
    shift=round(q*n/A)
    z=((np.arange(n-shift)+.5)/(n)-.5+shift/(2*n))*A
    def transform(depths):
        t=2*np.pi*f*np.asarray(depths)
        kernel=np.exp(1j*np.outer(t,z))/n
        if continuous:
            kernel*=np.sinc(t[:,None]*A/(2*np.pi*n))
        return kernel
    return shift,z,transform


def search(n,span,continuous):
    shift,z,transform=problem(n,span,continuous)
    depth=np.linspace(-span/2,span/2,193)
    kernel=transform(depth)
    test=transform(np.linspace(-span/2,span/2,4001))
    edge=n-shift
    def evaluate(x,cls,beta,mat=kernel):
        ph=x[:edge]
        a=x[edge:] if cls=='passive' else np.ones(n)
        r=x[edge:] if cls=='mixture' else np.ones(edge)
        T=a@a/n
        field=np.exp(1j*ph)*a[:-shift]*a[shift:]*r/np.sqrt(T)
        h=mat@field
        u=abs(h)
        if beta==0:
            return float(u.min()),float(h.real.min()),float(T)
        m=u.min()
        w=np.exp(-beta*(u-m))
        value=-m+np.log(w.sum())/beta
        w/=w.sum()
        factor=-(w*h.conj()/np.maximum(u,1e-15))@mat
        g=-np.imag(factor*field)
        if cls=='passive':
            v=np.real(factor*np.exp(1j*ph))/np.sqrt(T)
            ga=(w@u)*a/(n*T)
            ga[:-shift]+=v*a[shift:]
            ga[shift:]+=v*a[:-shift]
            g=np.r_[g,ga]
        if cls=='mixture':
            g=np.r_[g,(factor*np.exp(1j*ph)).real]
        return value,g
    beta0=np.pi*f*span/(A-q)
    def cubic(c):
        return -evaluate(c*beta0*z*z,'phase',0,test)[0]
    cs=np.linspace(0.75,2.7,100)
    i=np.argmin([cubic(c) for c in cs])
    cs0=minimize_scalar(cubic,bounds=(cs[max(0,i-1)],cs[min(len(cs)-1,i+1)]),method='bounded').x
    start=cs0*beta0*z*z
    out={'cubic_edge_chirp':dict(score=evaluate(start,'phase',0,test),relative_curvature=cs0)}
    rng=np.random.default_rng(2027)
    for cls in ['phase','mixture','passive']:
        if cls=='phase':
            seeds=[start,start+rng.normal(0,.18,edge),start*.8]
        else:
            length=edge if cls=='mixture' else n
            seeds=[np.r_[phase,np.ones(length)],np.r_[start,np.full(length,.93)]]
        bounds=[(None,None)]*edge+([(0,1)]*(len(seeds[0])-edge))
        best=None
        for x in seeds:
            for beta,steps in [(125,65),(750,90),(4500,110),(27000,150)]:
                opt=minimize(evaluate,x,args=(cls,beta),jac=True,bounds=bounds,method='L-BFGS-B',
                             options=dict(maxiter=steps,gtol=1e-9,ftol=1e-14))
                x=opt.x
                row=evaluate(x,cls,0,test)
                if best is None or row[0]>best[0][0]:
                    best=(row,x.copy())
        score,x=best
        if cls=='phase':
            phase=x
        out[cls]=dict(score=score,pair_phase=x[:edge].tolist(),extra=x[edge:].tolist(),train=evaluate(x,cls,0)[0])
        # Realize the correlation by a phase recursion on each residue class.
        ang=np.zeros(n)
        for j in range(edge):
            ang[j+shift]=ang[j]-x[j]
        assert np.max(abs(np.exp(1j*(ang[:-shift]-ang[shift:]))-np.exp(1j*x[:edge])))<1e-12
        # A mixture of two masks realizes any edge coefficient in the unit disk.
        if cls=='mixture':
            v=np.arccos(x[edge:])
            assert np.max(abs((np.exp(1j*(x[:edge]+v))+np.exp(1j*(x[:edge]-v)))/2-
                              x[edge:]*np.exp(1j*x[:edge])))<1e-12
        print(n,span,cls,score,flush=True)
    return out


if __name__=='__main__':
    results={}
    for span in [4,12]:
        for n,continuous in [(64,False),(128,True),(256,True)]:
            results[f'{span}_{n}']=search(n,span,continuous)
            Path('slit.json').write_text(json.dumps(results,indent=2)+'\n')
