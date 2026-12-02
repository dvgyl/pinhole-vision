"""Train a free phase mask with subpixel frequency shifts. Validate by spatial refinement."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2,ifft2
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from planar import grid,verify


def run(seed):
    n=64
    x,y,live,lens,pad,_=grid(n,4,31)
    N=live.sum()
    th=np.pi*np.arange(28)/28
    f=np.linspace(4,16,13)
    shifts=(f[:,None]*.000555*180/np.pi/(4.8/n)).ravel()
    ix=(shifts[:,None]*np.cos(th)).ravel()
    iy=(shifts[:,None]*np.sin(th)).ravel()
    j,i=np.floor(ix).astype(int),np.floor(iy).astype(int)
    vx,vy=ix-j,iy-i
    rows=np.tile(np.arange(ix.size),4)
    cols=np.concatenate([((i+b)%pad)*pad+(j+a)%pad for a,b in [(0,0),(1,0),(0,1),(1,1)]])
    weights=np.r_[(1-vy)*(1-vx),(1-vy)*vx,vy*(1-vx),vy*vx]
    interp=coo_matrix((weights,(rows,cols)),shape=(ix.size,pad*pad)).tocsr()
    def loss(z,hybrid,beta):
        a=z[:N] if hybrid else np.ones(N)
        ph=z[-N:]
        v=a*np.exp(1j*ph)
        field=np.zeros((n,n),complex)
        field[live]=v
        F=fft2(lens*field,s=(pad,pad))
        norm=np.sqrt(N*(a@a))
        h=(interp@ifft2(abs(F)**2).reshape(len(lens),-1).T).T/norm
        u=abs(h)
        m=u.min()
        if beta==0:
            return dict(unsigned=float(m),signed=float(h.real.min()),imag_max=float(abs(h.imag).max()))
        w=np.exp(-beta*(u-m))
        l=-m+np.log(w.sum())/beta
        w/=w.sum()
        g=(interp.T@(w*h/np.maximum(u,1e-14)).T).T.reshape(F.shape)
        adj=(ifft2(2*fft2(g).real*F)[:,:n,:n]*lens.conj()).sum(0)[live]/norm
        adj=(adj-(w*u).sum()*v/(a@a))*np.exp(-1j*ph)
        return l,-(np.r_[adj.real,a*adj.imag] if hybrid else adj.imag)
    p=2.7*(x[live]**3+y[live]**3)
    if seed==2:
        phi=json.loads(Path('planar_4.0_1.json').read_text())['hybrid']['phase']
        p=np.array(phi)
    result={}
    for hy in [False,True]:
        z=np.r_[np.ones(N),p] if hy else p
        for beta,nit in [(70,55),(300,85),(1200,120),(6000,145)]:
            opt=minimize(loss,z,args=(hy,beta),jac=True,method='L-BFGS-B',
                         bounds=[(0,1)]*N+[(None,None)]*N if hy else None,
                         options=dict(maxiter=nit,ftol=1e-14,gtol=1e-10))
            z=opt.x
        p=z[-N:]
        a=z[:N] if hy else np.ones(N)
        key='hybrid' if hy else 'phase'
        result[key]=dict(**loss(z,hy,0),a=a.tolist(),phase=p.tolist(),T=float(a@a/N))
        print(seed,key,result[key]['unsigned'],flush=True)
        Path(f'fractional_{seed}.json').write_text(json.dumps(result)+'\n')
    fine=verify(f'fractional_{seed}.json',4,384,113)
    Path(f'fractional_{seed}_check.json').write_text(json.dumps(fine,indent=2)+'\n')
    print(fine,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    run(parser.parse_args().seed)
