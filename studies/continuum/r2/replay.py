"""Replay saved frequency cells with elementary-function and transform checks."""
from common import *
from fast_cert import get
from cert import ptr
from arithmetic import sincos
from math import factorial,exp,lgamma,log
import ctypes as ct
import argparse
def trig(x):
    y=x-(2*np.pi)*np.rint(x/(2*np.pi))
    s,c=sincos(y)
    return c+1j*s
lib=ct.CDLL(str(HERE/'cap_checked.dylib'));P=ct.POINTER(ct.c_double)
lib.caps.argtypes=[ct.c_int,ct.c_int,ct.c_double]+[P]*5
def replay(kind,path,selected=None):
    info=json.load(open(path));assert info['passed']
    V=get(kind);n=len(V.r);N=V.N
    h=np.arange(N)[:,None];j=np.arange(N)
    angles=((h*(2*j+1)+2*N)%(4*N)-2*N)*np.pi/(2*N)
    A=trig(angles).real*(2/N);A[0]/=2
    theta=trig((2*j+1)*np.pi/(2*N)).real
    E=trig(V.K*V.ct[:,None]*V.grid)
    # Verify the entire regular-k interpolation table as a linear map on point masses.
    errtab=0
    for idx in np.array_split(np.flatnonzero(abs(V.kg)<=V.K+1e-12),30):
        if len(idx):
            errtab=max(errtab,np.max(abs(V.table[idx]@E-trig(V.kg[idx,None]*V.grid))))
    assert errtab<1e-9
    G1=np.sum(abs(V.gr+1j*V.gi))/np.sqrt(V.T)
    # Absolute l1 error in cap weights. The report gives the recurrence bound.
    eps=np.finfo(float).eps/2
    budget=4/np.pi*(2*N)*G1*(2.5e-13+eps*(14*N+6*n))+1.5e-8
    low=1.;maxnum=0.;maxsp=0.;maxw=0.;parts=info['leaves'];parts.sort()
    assert parts[0][0]==V.bounds[0] and parts[-1][1]==V.bounds[1]
    assert all(p[1]==q[0] for p,q in zip(parts,parts[1:]))
    C=4/np.pi*V.fr*V.tv/np.sqrt(V.T)
    for a,b,_ in parts:
        f=(a+b)/2;khi=.36*b*V.D;Q=f*V.fr
        U=np.empty((n,N));I=np.empty_like(U)
        lib.caps(n,N,Q,ptr(V.r),ptr(V.gr),ptr(V.gi),ptr(U),ptr(I))
        z=((U@A)+1j*(I@A)).ravel()/np.sqrt(V.T)
        pts=((V.r[:,None]*theta-Q/2)/V.dx+V.nx//2).ravel();ix=np.floor(pts).astype(int)-3;t=pts-ix
        weights=np.zeros(V.nx,complex)
        for j in range(8):
            L=np.ones_like(t)
            for l in range(8):
                if j!=l:L*= (t-l)/(j-l)
            v=z*L
            weights+=np.bincount(ix+j,weights=v.real,minlength=V.nx)+1j*np.bincount(ix+j,weights=v.imag,minlength=V.nx)
        zs=sum(abs(z));sw=sum(abs(weights));maxw=max(maxw,zs,sw)
        fixed=(E@weights).real
        klo=0. if V.sym else -khi
        il,ir=np.searchsorted(V.kg,[klo,khi])
        vals=V.table[il:ir]@fixed
        end=(trig(np.array([klo,khi])[:,None]*V.grid)@weights).real
        mn=min(min(vals,default=1.),min(end))
        # Components summed by a bin are at most n*N in number. A product of
        # eight Lagrange factors on t in [3,4] has a bounded absolute condition number.
        arithmetic=budget+sw*(errtab+2e-12)+zs*(4*n*N*eps+1e-10)+3e-9
        ang=2*(1+2*N)*V.jump/np.sqrt(V.T)*exp(N*log(V.K)-lgamma(N+1))
        space=ang+zs*(khi*V.dx)**8*576/factorial(8)
        candidate=mn-space-arithmetic-V.dd**2/8-C*(b-a)/2
        maxnum=max(maxnum,arithmetic);maxsp=max(maxsp,space);low=min(low,candidate)
    result=dict(kind=kind,lower=low,leaves=len(parts),arithmetic=maxnum,spatial=maxsp,k_error=V.dd**2/8,barycentric_check=errtab,max_abs_mass=maxw)
    save('replay_'+kind+'.json',result);print(result,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind');a.add_argument('source');z=a.parse_args();replay(z.kind,z.source)
