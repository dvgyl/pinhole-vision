"""Optimize two jointly exposed lossless masks. Average their complex OTFs."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.fft import fft2,ifft2
from scipy.optimize import minimize
from refined import setup
from offgrid import Disc,verify


class Mixture(Disc):
    def __init__(self,file,order):
        super().__init__(file,order)
        self.names=['mixture']
        for k in self.fields:
            self.T[k]=1.
        self.T['mixture']=1.

    def score(self,f,angle,m,names):
        h=super().score(f,angle,m,self.fields)
        return {'mixture':sum(h.values())/len(h)}


def run(seed,replay=False):
    live,lens,pad,N,idx,sizes,interp=setup()
    def loss(z,beta):
        mem=[]
        h=0.
        for ph in z.reshape(2,N):
            v=np.exp(1j*ph)
            field=np.zeros(live.shape,complex)
            field[live]=v[idx]
            F=fft2(lens*field,s=(pad,pad))
            h=h+(interp@ifft2(abs(F)**2).reshape(len(lens),-1).T).T/(2*live.sum())
            mem.append((v,F))
        u=abs(h)
        m=u.min()
        if not beta:
            return m
        w=np.exp(-beta*(u-m))
        value=-m+np.log(w.sum())/beta
        w/=w.sum()
        g=(interp.T@(w*h/np.maximum(u,1e-14)).T).T.reshape(mem[0][1].shape)
        grad=[]
        for v,F in mem:
            d=(ifft2(fft2(g).real*F)[:,:live.shape[0],:live.shape[1]]*lens.conj()).sum(0)[live]/live.sum()
            grad.append(np.bincount(idx,-(d*v[idx].conj()).imag,minlength=N))
        return value,np.concatenate(grad)
    models=json.loads(Path(f'refined_{seed}.json').read_text())
    rng=np.random.default_rng(seed)
    if seed==1:
        ph=np.asarray(models['hybrid']['phase'])
        offset=np.arccos(models['hybrid']['a'])*rng.choice([-1,1],N)
    else:
        ph=np.asarray(models['phase']['phase'])
        offset=rng.normal(0,.35,N)
    z=np.r_[ph+offset,ph-offset]
    d=rng.normal(size=z.size)
    fd=(loss(z+1e-6*d,80)[0]-loss(z-1e-6*d,80)[0])/(2e-6)
    assert abs(fd-loss(z,80)[1]@d)<1e-7
    name=f'mixture_{seed}.json'
    if replay:
        masks=json.loads(Path(name).read_text())
        z=np.concatenate([np.array(row['phase']) for row in masks.values()])
    else:
        for beta,nit in [(100,50),(500,75),(2400,105),(11000,120)]:
            z=minimize(loss,z,args=(beta,),jac=True,method='L-BFGS-B',options=dict(maxiter=nit,ftol=1e-14)).x
        name=f'mixture_{seed}.json'
        Path(name).write_text(json.dumps({str(k):dict(a=np.ones(N).tolist(),phase=p.tolist())
                        for k,p in enumerate(z.reshape(2,N))})+'\n')
    out=dict(train=float(loss(z,0)),offgrid=verify(name,Mixture))
    Path(f'mixture_{seed}_check.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('seed',type=int)
    ap.add_argument("--replay",action="store_true")
    a=ap.parse_args()
    run(a.seed,a.replay)
