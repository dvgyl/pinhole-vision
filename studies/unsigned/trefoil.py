"""Check the full-disc harmonic cubic with exact transverse Fresnel integrals."""
import json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre,fresnel


def check(span,density=1):
    G=40*span
    depths=np.linspace(-span/2,span/2,41)
    out=[]
    for f in np.linspace(4,16,9):
        Q=.000555*180*f/(2*np.pi)
        w=G*Q
        nseg=max(6,int(np.ceil(w/3*density)))
        g,wt=roots_legendre(9)
        t=((np.arange(nseg)[:,None]+(g+1)/2)/nseg).ravel()
        z=(1-Q/2)*(1-t*t)
        weight=(wt*(1-Q/2)/nseg*t.reshape(nseg,-1)).ravel()
        z=np.r_[-z,z]
        weight=np.tile(weight,2)
        Y=np.sqrt(1-(abs(z)+Q/2)**2)
        d=2*np.pi*4*depths/(.555*G)
        expz=np.exp(1j*w*d[:,None]*z)
        for theta in np.linspace(0,np.pi/3,19):
            c=np.cos(3*theta)
            s=np.sin(3*theta)
            b=2*w*s*z
            a=w*c
            if abs(c)<1e-10:
                chord=2*Y*np.sinc(b*Y/np.pi)
            else:
                sc=np.sqrt(2*abs(a)/np.pi)
                v=b/(2*a)
                sa,ca=fresnel(sc*(v-Y))
                sb,cb=fresnel(sc*(v+Y))
                chord=np.sqrt(np.pi/(2*abs(a)))*np.exp(-1j*b*b/(4*a))*((cb-ca)+1j*np.sign(a)*(sb-sa))
            h=expz@(weight*chord*np.exp(-1j*w*c*z*z))/np.pi
            i=abs(h).argmin()
            out.append((float(abs(h[i])),float(f),float(theta),float(depths[i]),float((w*abs(h)).min()),
                        float((w*abs(h)).max())))
    return dict(span=span,sampled_worst=min(out)[:4],min_ratio=min(v[4] for v in out),
                max_ratio=max(v[5] for v in out),worst_times_span=min(out)[0]*span)


if __name__=='__main__':
    rows=[check(m) for m in [4,12,48,192]]
    check2=check(192,1.35)
    assert abs(check2['sampled_worst'][0]-rows[-1]['sampled_worst'][0])<2e-9
    Path('trefoil.json').write_text(json.dumps(dict(rows=rows,refined=check2),indent=2)+'\n')
    print(rows)
