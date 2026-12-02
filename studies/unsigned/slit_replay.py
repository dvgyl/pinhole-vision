"""Independently enclose each saved pupil's minimum over continuous depth."""
import json
from pathlib import Path
import numpy as np
from scipy.special import fresnel
from scipy.optimize import minimize_scalar
from slit import A,q,f


def run():
    saved=json.loads(Path('slit.json').read_text())
    out={}
    for key,models in saved.items():
        span,n=map(int,key.split('_'))
        s=round(q*n/A)
        z=(np.arange(n-s)+.5-(n-s)/2)*A/n
        ms=np.linspace(-span/2,span/2,48001)
        out[key]={}
        for cls in ['phase','passive','mixture']:
            ph=np.array(models[cls]['pair_phase'])
            a=np.array(models[cls]['extra']) if cls=='passive' else np.ones(n)
            r=np.array(models[cls]['extra']) if cls=='mixture' else np.ones(n-s)
            # Reconstruct amplitude and phase of both constituent pupils.
            P=[]
            for sign in [-1,1]:
                ang=np.zeros(n)
                for j in range(n-s):
                    ang[j+s]=ang[j]-ph[j]-sign*np.arccos(r[j])
                P.append(a*np.exp(1j*ang))
            g=sum(p[:-s]*p[s:].conj() for p in P)/2
            values=[]
            for M in np.array_split(ms,200):
                E=np.exp(2j*np.pi*f*M[:,None]*z)
                h=E@g/(n*np.sqrt(np.mean(a*a)))
                if n!=64:
                    h*=np.sinc(f*M*A/n)
                values.append(h)
            values=np.concatenate(values)
            B=2*np.pi*f*(A-q)/2
            low=np.sqrt(max(0,abs(values).min()**2-(ms[1]-ms[0])**2*B**2/2-1e-12))
            out[key][cls]=dict(lower=float(low),point_upper=float(abs(values).min()+1e-12),
                               signed=float(values.real.min()),T=float(np.mean(a*a)))
        # A genuine, smooth cubic has an exact Fresnel integral.
        b=(A-q)/2
        t=2*np.pi*f*ms
        def score(c):
            k=c*np.pi*f*span/(2*b)
            delta=t/(2*k)
            s0,c0=fresnel((-b-delta)*np.sqrt(2*k/np.pi))
            s1,c1=fresnel((b-delta)*np.sqrt(2*k/np.pi))
            return np.sqrt(np.pi/(2*k))*np.hypot(s1-s0,c1-c0).min()/A
        if n!=64:
            seeds=np.linspace(.75,2.7,81)
            i=np.argmax([score(c) for c in seeds])
            opt=minimize_scalar(lambda c:-score(c),bounds=(seeds[max(0,i-1)],seeds[min(80,i+1)]),method='bounded')
            out[key]['smooth_cubic']=dict(point=float(-opt.fun),relative_curvature=float(opt.x))
    Path('slit_replay.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    run()
