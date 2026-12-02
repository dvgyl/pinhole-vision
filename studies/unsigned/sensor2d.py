"""Train physical angular corrections to the radial sensor designs and replay both decoders."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.fft import fft2,ifft2,next_fast_len
from scipy.optimize import minimize
from scipy.special import logsumexp
from sensor import spectrum_and_errors,read,save

LAMS=np.array([.47,.51,.555,.60,.65])
W=np.array([.091,.503,1,.631,.107])
W/=W.sum()


def optics(base,n,nd,pad,nc):
    box=4.8
    c=(np.arange(n)-(n-1)/2)*box/n
    x,y=np.meshgrid(c,c)
    shift=np.fft.fftfreq(pad)*pad*box/n
    f=np.hypot(shift[:,None],shift)/(.000555*180/np.pi)
    band=(f>=4)&(f<=16)
    f=f[band]
    spec=f**-2
    spec/=spec.mean()
    ms=np.linspace(0,4,nd)
    parts=[]
    for lam in LAMS:
        sc=lam/.555
        rr=(x*x+y*y)*sc*sc
        live=rr<=4
        r=rr[live]
        ring=np.minimum(len(base['a'])-1,(r*len(base['a'])/4).astype(int))
        a=np.asarray(base['a'])[ring]
        p=np.asarray(base['phase'])[ring]
        j=np.clip(np.floor((x[live]*sc/4+.5)*nc).astype(int),0,nc-1)
        i=np.clip(np.floor((y[live]*sc/4+.5)*nc).astype(int),0,nc-1)
        power=ms+.63346/(lam-.21410)-.63346/(.555-.21410)
        lenses=np.exp(-1j*np.pi*power[:,None]*r/lam)
        parts.append((a,p,live,j+nc*i,lenses))
    def evaluate(z,hybrid,beta,check=False):
        nvar=nc*nc
        p=z[-nvar:]
        a=z[:nvar] if hybrid else np.ones(nvar)
        stack=[]
        T=None
        for lam,w,(ab,pb,live,idx,lens) in zip(LAMS,W,parts):
            field=np.zeros((nd,n,n),complex)
            phase=(p[idx]+pb)*.555/lam
            phase=np.exp(1j*phase)
            v=a[idx]*ab*phase
            E=np.vdot(v,v).real
            field[:,live]=lens*v
            F=fft2(field,s=(pad,pad))
            raw=ifft2(abs(F)**2)[:,band]/E
            stack.append((v,phase,F,raw,E))
            if lam==.555:
                T=E/len(v)
        H=sum(w*s[3] for w,s in zip(W,stack))
        if check:
            return dict(T=float(T),photons={str(ph):spectrum_and_errors(H,f,T,ph)
                            for ph in [10,30,100,300,1000,3000,10000,30000,100000]})
        noise=1e-4/T+9e-8/T**2
        den=noise+spec*abs(H)**2
        mse=(noise*spec/den).mean(axis=1)
        al=np.exp(beta*(mse-mse.max()))
        al/=al.sum()
        g=-2*al[:,None]*spec**2*noise*H/(den**2*len(f))
        dT=np.mean((al[:,None]*spec**2*abs(H)**2/den**2).sum(0))*(-1e-4/T**2-18e-8/T**3)
        ga=np.zeros(nvar)
        gp=np.zeros(nvar)
        for lam,w,(ab,pb,live,idx,lens),(v,phase,F,raw,E) in zip(LAMS,W,parts,stack):
            G=np.zeros(F.shape,complex)
            G[:,band]=w*g
            grad=((ifft2(2*fft2(G).real*F)[:,:n,:n][:,live]*lens.conj()).sum(0)
                  -2*w*(g.conj()*raw).real.sum()*v)/E
            gp+=np.bincount(idx,(grad*v.conj()).imag*.555/lam,minlength=nvar)
            if hybrid:
                ga+=np.bincount(idx,(grad*phase.conj()).real*ab,minlength=nvar)
                if lam==.555:
                    ga+=np.bincount(idx,2*dT*ab**2*a[idx]/len(v),minlength=nvar)
        return logsumexp(beta*mse)/beta,np.r_[ga,gp] if hybrid else gp
    return evaluate


def run(file):
    bases=read(file)['best']
    nc=10
    results={}
    for key,base in bases.items():
        hybrid=key=='hybrid'
        evaluate=optics(base,80,25,100,nc)
        rng=np.random.default_rng(210)
        p=rng.normal(0,.28,nc*nc)
        z=np.r_[np.ones(nc*nc),p] if hybrid else p
        d=rng.normal(size=len(z))
        eps=1e-6
        fd=(evaluate(z+eps*d,hybrid,800)[0]-evaluate(z-eps*d,hybrid,800)[0])/(2*eps)
        assert abs(fd-evaluate(z,hybrid,800)[1]@d)<1e-7
        for b,nit in [(500,34),(2500,50),(12000,75)]:
            z=minimize(evaluate,z,args=(hybrid,b),jac=True,bounds=[(.03,1)]*(nc*nc)+[(None,None)]*(nc*nc) if hybrid else None,
                       method='L-BFGS-B',options=dict(maxiter=nit,ftol=1e-13)).x
        results[key]=dict(nc=nc,z=z.tolist(),train=evaluate(z,hybrid,0,True))
        print(key,results[key]['train']['photons']['10000'],flush=True)
        save('sensor2d_designs.json',results)


def verify(file):
    bases=read(file)['best']
    designs=read('sensor2d_designs.json')
    out={}
    # Accumulate a few depths per batch to keep memory bounded.
    for key,model in designs.items():
        nc=model['nc']
        z=np.asarray(model['z'])
        ab=np.asarray(bases[key]['a'])
        pb=np.asarray(bases[key]['phase'])
        n,pad=256,512
        c=(np.arange(n)-(n-1)/2)*4.8/n
        x,y=np.meshgrid(c,c)
        shifts=np.fft.fftfreq(pad)*pad*4.8/n
        f=np.hypot(shifts[:,None],shifts)/(.000555*180/np.pi)
        band=(f>=4)&(f<=16)
        H=np.zeros((113,band.sum()),complex)
        for lam,w in zip(LAMS,W):
            sc=lam/.555
            rr=(x*x+y*y)*sc**2
            live=rr<=4
            r=rr[live]
            ring=np.minimum(len(ab)-1,(r*len(ab)/4).astype(int))
            ix=np.clip(np.floor((x[live]*sc/4+.5)*nc).astype(int),0,nc-1)
            iy=np.clip(np.floor((y[live]*sc/4+.5)*nc).astype(int),0,nc-1)
            j=ix+nc*iy
            a=(z[j] if key=='hybrid' else 1)*ab[ring]
            ph=(pb[ring]+z[-nc*nc:][j])*.555/lam
            if lam==.555:
                T=np.mean(a*a)
            field=np.zeros((n,n),complex)
            for im,m in enumerate(np.linspace(0,4,113)):
                power=m+.63346/(lam-.21410)-.63346/(.555-.21410)
                field[live]=a*np.exp(1j*(ph-np.pi*power*r/lam))
                h=ifft2(abs(fft2(field,s=(pad,pad)))**2)
                H[im]+=w*h[band]/h[0,0].real
        out[key]=dict(T=float(T),imag_max=float(abs(H.imag).max()),photons={str(ph):spectrum_and_errors(H,f[band],T,ph)
                                  for ph in [10,30,100,300,1000,3000,10000,30000,100000]})
        print(key,T,out[key]['photons']['10000'],flush=True)
        save('sensor2d_fine.json',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('designs',type=Path)
    args=parser.parse_args()
    run(args.designs)
    verify(args.designs)
