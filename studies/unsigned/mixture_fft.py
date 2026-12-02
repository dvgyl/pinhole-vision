"""Independently validate both-frame intensity averaging on the refined Cartesian grid."""
import json
from pathlib import Path
import numpy as np
from scipy.fft import fft2,ifft2
from scipy.ndimage import distance_transform_edt
from planar import grid


def run(seed):
    n=512
    x,y,live,_,pad,band=grid(n,4,1)
    old=grid(64,4,1)[2]
    edge=distance_transform_edt(~old,return_distances=False,return_indices=True)
    ix=np.clip(np.floor(x[live]/(4.8/64)+32.5).astype(int),0,63)
    iy=np.clip(np.floor(y[live]/(4.8/64)+32.5).astype(int),0,63)
    phases=[]
    for row in json.loads(Path(f'mixture_{seed}.json').read_text()).values():
        p=np.zeros((64,64))
        p[old]=row['phase']
        phases.append(p[edge[0,iy,ix],edge[1,iy,ix]])
    field=np.zeros(live.shape,complex)
    rr=(x*x+y*y)[live]
    vm,smin=1.,1.
    for m in np.linspace(-2,2,113):
        power=0.
        for p in phases:
            field[live]=np.exp(1j*(p-np.pi*m*rr/.555))
            power+=abs(fft2(field,s=(pad,pad)))**2/len(phases)
        h=ifft2(power)[band]/live.sum()
        vm=min(vm,float(abs(h).min()))
        smin=min(smin,float(h.real.min()))
    return dict(unsigned=vm,signed=smin,T=1,n=n,depths=113,modes=int(band.sum()))


if __name__=='__main__':
    out={str(seed):run(seed) for seed in [1,2]}
    Path('mixture_fft.json').write_text(json.dumps(out,indent=2)+'\n')
