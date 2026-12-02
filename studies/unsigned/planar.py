"""Search physical pupil phases on a Cartesian lattice and verify them on a finer disc."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize, linprog


def grid(n,span,nd):
    dx=4.8/n
    v=(np.arange(n)-n//2)*dx
    x,y=np.meshgrid(v,v)
    r=x*x+y*y
    live=r<=4
    m=np.linspace(-span/2,span/2,nd)
    # Shifts larger than the band do not enter. This padding excludes periodic overlap.
    pad=next_fast_len(n+int(np.ceil(.000555*180/np.pi*16/dx))+2)
    shift=np.fft.fftfreq(pad)*pad*dx
    freq=np.hypot(shift[:,None],shift)/(.000555*180/np.pi)
    band=(freq>=4)&(freq<=16)
    return x,y,live,np.exp(-1j*m[:,None,None]*np.pi*r/.555),pad,band


def search(span,seed,out):
    n=64
    x,y,live,lens,pad,band=grid(n,span,21 if span>1 else 7)
    count=live.sum()
    def response(v):
        full=np.zeros((n,n),complex)
        full[live]=v
        spectra=fft2(full[None,:,:]*lens,s=(pad,pad))
        vals=ifft2(abs(spectra)**2)[:,band]/np.sqrt(count*np.vdot(v,v).real)
        return spectra,vals
    def back(v,spectra,vals,weights):
        norm=np.sqrt(count*np.vdot(v,v).real)
        g=np.zeros((len(lens),pad,pad),complex)
        g[:,band]=weights*vals/np.maximum(abs(vals),1e-15)
        adj=ifft2(2*fft2(g).real*spectra)[:,:n,:n]*lens.conj()
        return adj.sum(0)[live]/norm - (weights*abs(vals)).sum()*v/np.vdot(v,v).real
    def loss(z,hybrid,beta):
        ph=z[-count:]
        a=z[:count] if hybrid else 1
        v=np.exp(1j*ph)*a
        spectra,h=response(v)
        u=abs(h)
        m=u.min()
        w=np.exp(-beta*(u-m))
        value=-m+np.log(w.sum())/beta
        g=back(v,spectra,h,-w/w.sum())*np.exp(-1j*ph)
        return value,np.r_[g.real,a*g.imag] if hybrid else g.imag
    rng=np.random.default_rng(seed)
    if span<1:
        start=rng.normal(0,.15,count)
    elif seed==1:
        start=2.7*(x[live]**3+y[live]**3)
    elif seed==2:
        start=rng.uniform(-np.pi,np.pi,count)
    else:
        start=1.7*(x[live]**3+y[live]**3)+rng.normal(0,.2,count)
    result={}
    for hybrid in [False,True]:
        z=np.r_[np.ones(count),start] if hybrid else start
        direction=rng.normal(size=z.size)
        fd=(loss(z+1e-6*direction,hybrid,80)[0]-loss(z-1e-6*direction,hybrid,80)[0])/(2e-6)
        assert abs(fd-loss(z,hybrid,80)[1]@direction)<1e-7
        for beta,steps in [(80,50),(450,80),(2200,110),(11000,130)]:
            opt=minimize(loss,z,args=(hybrid,beta),jac=True,method='L-BFGS-B',
                         bounds=[(0,1)]*count+[(None,None)]*count if hybrid else None,
                         options=dict(maxiter=steps,ftol=1e-14,gtol=1e-10))
            z=opt.x
        ph=z[-count:]
        a=z[:count] if hybrid else np.ones(count)
        v=a*np.exp(1j*ph)
        fs,h=response(v)
        label='hybrid' if hybrid else 'phase'
        row=dict(a=a.tolist(),phase=ph.tolist(),T=float(np.mean(a*a)),unsigned=float(abs(h).min()),
                 signed=float(h.real.min()),imag_max=float(abs(h.imag).max()))
        if not hybrid:
            start=ph.copy()
            # Check every constraint after a finite, pure amplitude step.
            active=np.argwhere(abs(h)<=abs(h).min()+2e-4)
            grads=[]
            for i,j in active:
                w=np.zeros(h.shape)
                w[i,j]=1
                g=(back(v,fs,h,w)*v.conj()).real
                grads.append(g)
            # A step a <- 1 - t*d improves every included condition when margin > 0.
            mat=np.c_[np.array(grads),np.ones(len(grads))]
            lp=linprog(np.r_[np.zeros(count),-1],A_ub=mat,b_ub=np.zeros(len(grads)),
                       bounds=[(0,1)]*count+[(None,None)],method='highs')
            d=lp.x[:-1]
            tests=[(float(abs(response((1-t*d)*v)[1]).min()),float(t)) for t in np.geomspace(1e-5,.2,40)]
            row.update(near_active=len(active),amplitude_direction_margin=float(lp.x[-1]),
                       finite_pure_dimming=max(tests),direction=d.tolist())
        result[label]=row
        print(span,seed,label,row['unsigned'],row['signed'],row['T'],flush=True)
        Path(out).write_text(json.dumps(result)+'\n')
    return result


def verify(path,span,n,nd):
    old=grid(64,span,1)[2]
    # The closest live parent cell supplies the boundary phase for points inside the true disc.
    edge=distance_transform_edt(~old,return_distances=False,return_indices=True)
    x,y,live,_,pad,band=grid(n,span,1)
    ix=np.clip(np.floor(x/(4.8/64)+32.5).astype(int),0,63)
    iy=np.clip(np.floor(y/(4.8/64)+32.5).astype(int),0,63)
    rr=(x*x+y*y)[live]
    result={}
    for k,row in json.loads(Path(path).read_text()).items():
        p=np.zeros((64,64),complex)
        p[old]=np.array(row['a'])*np.exp(1j*np.array(row['phase']))
        v=p[edge[0,iy,ix],edge[1,iy,ix]][live]
        norm=np.sqrt(live.sum()*np.vdot(v,v).real)
        low,real,real_abs,imag=10,10,10,0
        field=np.zeros((n,n),complex)
        for m in np.linspace(-span/2,span/2,nd):
            field[live]=v*np.exp(-1j*np.pi*m*rr/.555)
            h=ifft2(abs(fft2(field,s=(pad,pad)))**2)[band]/norm
            low=min(low,abs(h).min())
            real=min(real,h.real.min())
            real_abs=min(real_abs,abs(h.real).min())
            imag=max(imag,abs(h.imag).max())
        result[k]=dict(T=float(np.mean(abs(v)**2)),unsigned=float(low),signed=float(real),
                       abs_real=float(real_abs),imag_max=float(imag),modes=int(band.sum()),n=n,depths=nd)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('span',type=float)
    ap.add_argument('seed',type=int)
    ap.add_argument('--verify',type=int)
    args=ap.parse_args()
    name=f'planar_{args.span}_{args.seed}'
    if args.verify:
        out=verify(name+'.json',args.span,args.verify,113)
        print(out)
        Path(name+f'_check{args.verify}.json').write_text(json.dumps(out,indent=2)+'\n')
    else:
        search(args.span,args.seed,name+'.json')
