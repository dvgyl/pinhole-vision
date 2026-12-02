"""Independently integrate the disc's radial quartic witness in Cartesian coordinates."""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit


def amplitude(u):
    def ramp(t):
        t=np.clip(t,1e-9,1-1e-9)
        return expit(1/(1-t)-1/t)
    return ramp((u-.49)/.13)*ramp((.92-u)/.18)


def cartesian(q,h,g,n):
    v=(np.arange(n)+.5)/n
    raw=0.
    for x in np.array_split(v,32):
        x=x[:,None]
        rr=x*x+v*v
        mask=amplitude(rr+q*q/4+q*x)*amplitude(rr+q*q/4-q*x)
        raw+=(mask*np.cos(g*q*x*(h-q*q/4-rr))).sum()
    return float(raw*4/(np.pi*n*n))


if __name__=='__main__':
    out=[]
    for g in [1200,4800,16000]:
        for q,h in [(.064,.64),(.16,.68),(.2544,.72)]:
            n=int(max(440,g*q*.8))
            v=cartesian(q,h,g,n)
            compare=cartesian(q,h,g,n+73)
            out.append(dict(g=g,q=q,h=h,unnormalized=v,refinement=abs(compare-v),
                            ratio_to_leading=v*g*q*np.sqrt(h-q*q/4)/2))
    Path('scale_check.json').write_text(json.dumps(out,indent=2)+'\n')
