"""Compare both decoders on the original optical grids. Use --help for inputs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.optimize import minimize
from scipy.special import logsumexp


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def spectrum_and_errors(h, freq, transmission, photons):
    spectrum = freq**-2
    spectrum /= spectrum.sum()
    n = transmission * photons
    noise = (1/n + 9/n**2) / freq.size
    damping = noise / spectrum
    power = abs(h)**2
    fixed = h.mean(axis=0).conj() / (power.mean(axis=0) + damping)
    known = h.conj() / (power + damping)
    err = (damping/(power + damping)) @ spectrum
    quadratic = abs(1-known*h)**2 @ spectrum + noise*(abs(known)**2).sum(axis=1)
    assert np.max(abs(err-quadratic)) < 5e-13
    invariant = abs(1-fixed*h)**2 @ spectrum + noise*(abs(fixed)**2).sum()
    assert np.max(err-invariant) < 5e-13
    return {k:dict(worst=float(e.max()),mean=float(e.mean()),index=int(e.argmax()))
            for k,e in [('known',err),('invariant',invariant)]}


def evaluate(models, grid, optical):
    n,pad,nd,box = grid
    dx = box/n
    x = (np.arange(n)-(n-1)/2)*dx
    rr = x[:,None]**2+x**2
    shift = np.fft.fftfreq(pad)*pad*dx
    f = np.hypot(shift[:,None],shift)/(.000555*180/np.pi)
    band = (f>=4)&(f<=16)
    depths = np.linspace(0,4,nd)
    out = {}
    for name, model in models.items():
        a,p = map(np.array,(model['a'],model['phase']))
        T = np.mean(a[np.minimum(len(a)-1,(rr[rr<=4]*len(a)/4).astype(int))]**2)
        h = np.zeros((nd,band.sum()),complex)
        check = None
        for lam,w in zip(optical.POLY_L,optical.WEIGHTS):
            r = rr*(lam/.555)**2
            live = r<=4
            ids = np.minimum(len(a)-1,(r[live]*len(a)/4).astype(int))
            field = np.zeros_like(rr,dtype=complex)
            for i,m in enumerate(depths):
                power = m-optical.thibos_lca(lam)+optical.thibos_lca(.555)
                field[live] = a[ids]*np.exp(1j*(p[ids]*.555/lam-np.pi*power*r[live]/lam))
                corr = ifft2(abs(fft2(field,s=(pad,pad)))**2)
                h[i] += w*corr[band]/corr[0,0].real
                if i==nd//2:
                    off = int(np.ceil(4*.000555*180/np.pi/dx))
                    check = np.vdot(field[:,:-off],field[:,off:])/np.vdot(field,field)
                    assert abs(check-corr[0,off]/corr[0,0])<5e-13
        out[name]=dict(T=float(T),imag_max=float(abs(h.imag).max()),modes=int(band.sum()),
                       photons={str(v):spectrum_and_errors(h,f[band],T,v)
                                for v in [10,30,100,300,1000,3000,10000,30000,100000]})
        print(name,T,out[name]['photons']['10000'],flush=True)
    return out


def optimize(optical, initial):
    n=72
    depths=np.linspace(0,4,33)
    f=np.linspace(4,16,19)
    mu=f.copy()
    mu[[0,-1]]/=2
    mu/=mu.sum()
    spectrum=f**-2
    spectrum/=mu@spectrum
    data=optical.matrices(n,f,depths,6)
    result={}
    def loss(x,hybrid,beta):
        a=x[:n] if hybrid else np.ones(n)
        p=x[n:] if hybrid else x
        T=a@a/n
        if T<1e-10:
            return 2.,np.zeros_like(x)
        field=[]
        h=0.
        for sc,i,j,mat in data:
            z=np.exp(1j*sc*(p[i]-p[j]))
            v=z*a[i]*a[j]
            h=h+(mat@v).real
            field.append((z,v))
        h=h.reshape(len(f),-1).T/T
        noise=1e-4/T+9e-8/T**2
        den=noise+spectrum*h**2
        mse=(noise/den)@(mu*spectrum)
        if beta==0:
            return mse.max()
        weights=np.exp(beta*(mse-mse.max()))
        weights/=weights.sum()
        dh=-2*weights[:,None]*mu*spectrum**2*noise*h/den**2
        dn=np.sum(weights[:,None]*mu*spectrum**2*h**2/den**2)
        dT=dn*(-1e-4/T**2-18e-8/T**3)-(dh*h).sum()/T
        ga=dT*2*a/n
        gp=np.zeros(n)
        for (sc,i,j,mat),(z,v) in zip(data,field):
            g=(dh.T.ravel()/T)@mat
            ph=-sc*(g*v).imag
            gp+=np.bincount(i,ph,minlength=n)-np.bincount(j,ph,minlength=n)
            if hybrid:
                am=(g*z).real
                ga+=np.bincount(i,am*a[j],minlength=n)+np.bincount(j,am*a[i],minlength=n)
        return logsumexp(beta*mse)/beta,np.r_[ga,gp] if hybrid else gp
    for label in ['phase','hybrid']:
        hybrid=label=='hybrid'
        model=initial[label]
        p=np.array(model['phase'])
        assert len(p)==n
        x=np.r_[model['a'],p] if hybrid else p
        starts=[x]
        if hybrid:
            starts.append(np.r_[np.ones(n),result['phase']['phase']])
        candidates=[]
        for seed in starts:
            x=seed.copy()
            direction=np.random.default_rng(444).normal(size=x.size)
            delta=1e-6
            fd=(loss(x+delta*direction,hybrid,800)[0]-loss(x-delta*direction,hybrid,800)[0])/(2*delta)
            assert abs(fd-loss(x,hybrid,800)[1]@direction)<1e-7
            candidates.append((loss(x,hybrid,0),x.copy()))
            for beta,steps in [(1000,55),(6000,85),(35000,120)]:
                opt=minimize(loss,x,args=(hybrid,beta),jac=True,method='L-BFGS-B',
                             bounds=[(0,1)]*n+[(None,None)]*n if hybrid else None,
                             options=dict(maxiter=steps,ftol=1e-14,gtol=1e-9))
                x=opt.x
                candidates.append((loss(x,hybrid,0),x.copy()))
        score,x=min(candidates,key=lambda row:row[0])
        result[label]=dict(a=(x[:n] if hybrid else np.ones(n)).tolist(),
                           phase=(x[n:] if hybrid else x).tolist(),train_worst=float(score))
        print(label,score,flush=True)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path)
    ap.add_argument('task',choices=['table','opt','fine'])
    ap.add_argument('--designs',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    sys.path.insert(0,str(args.repo.resolve()/'studies/continuum/r1'))
    import polychromatic as optical
    if args.task=='table':
        table=read(args.repo/'results/edof_bounds.json')['section_radial_and_end2end']['end2end_dM4']
        models={k:dict(a=table[k]['profile_a'],phase=table[k]['profile_phi'])
                for k in ['open_4mm','pinhole_opt','radial_phase','radial_cx_hyb']}
        out=evaluate(models,(128,256,25,4.4),optical)
        for k,row in out.items():
            for photons,value in row['photons'].items():
                assert abs(value['invariant']['worst']-table[k]['wiener_poly_disp'][photons]['worst'])<5e-12
    elif args.task=='opt':
        out={'best':optimize(optical,read(args.designs)['best'])}
    else:
        out=evaluate(read(args.designs)['best'],(256,512,113,4.8),optical)
    save(args.out,out)
