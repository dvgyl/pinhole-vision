"""Verify the annular quartic asymptotic and phase synthesis on a disc."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.special import expit
HERE=Path(__file__).resolve().parent

def transition(t):
    v=np.clip(t,1e-8,1-1e-8)
    return expit(1/(1-v)-1/v)

def amplitude(u):
    return transition((u-.49)/.13)*transition((.92-u)/.18)

def quartic(q,h,g,density=1.):
    H=h-q*q/4
    tau=g*q
    nr=int(max(360,tau*.95)*density)
    nt=int(max(350,tau*.45)*density)
    radius=(np.arange(nr)+.5)/nr
    cos=np.cos((np.arange(nt)+.5)*np.pi/(2*nt))
    acc=0.
    for r in np.array_split(radius, max(1,nr//70)):
        x=r[:,None]*cos
        u=r[:,None]**2+q*q/4
        mask=amplitude(u-q*x)*amplitude(u+q*x)
        acc+=np.sum(r[:,None]*mask*np.cos(tau*x*(H-r[:,None]**2)))
    raw=2*acc/(nr*nt)
    return float(raw),float(raw*tau*np.sqrt(H)/2)

def synthesis(n,side,q=.25):
    # Align the shift to the grid. Accumulate row blocks to bound storage.
    dx=2/side
    shift=round(q/dx)
    assert abs(dx*shift-q)<1e-12
    xs=(np.arange(side)+.5)*dx-1
    pred=np.zeros(3,dtype=complex)
    obs=np.zeros_like(pred)
    ts=[0.,4.,9.]
    for yy in np.array_split(xs, max(1,side//32)):
        u=xs[None,:]**2+yy[:,None]**2
        a=.42+.22*u
        z=np.exp(1j*n*u)
        p=(a+z)/(1+a*z)*(u<=1)
        base=a*(u<=1)
        g=np.sum(p[:,:-shift]*p[:,shift:].conj(),axis=0)
        h=np.sum(base[:,:-shift]*base[:,shift:],axis=0)
        for j,t in enumerate(ts):
            ph=np.exp(1j*t*(xs[:-shift]+q/2))
            pred[j]+=h@ph
            obs[j]+=g@ph
    return float(np.max(abs(obs-pred))*dx**2/np.pi)

if __name__=="__main__":
    rows=[]
    for g in [1200,4800,16000]:
        errors=[]
        for q in [.064,.16,.2544]:
            for h in [.64,.68,.72]:
                raw,ratio=quartic(q,h,g)
                errors.append(abs(ratio-1))
                rows.append(dict(g=g,q=q,h=h,raw=raw,ratio=ratio))
        print(g,max(errors),flush=True)
    a,b=quartic(.2544,.72,16000)
    _,check=quartic(.2544,.72,16000,1.35)
    assert abs(check-b)<1e-7
    tests=[(n,s,synthesis(n,s)) for n,s in [(32,1024),(128,2048),(512,4096)]]
    print(tests,flush=True)
    (HERE/"scaling.json").write_text(json.dumps(dict(quartic=rows,T=quad(lambda u:amplitude(u)**2,0,1)[0],
        quadrature_crosscheck=abs(check-b),phase_synthesis=tests),indent=2))

