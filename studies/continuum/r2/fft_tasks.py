"""Evaluate physical radial masks independently by Cartesian FFT autocorrelation."""
from common import *
from pinhole_vision.observer import cutoff_cpd,logmar
from scipy.fft import fft2,ifft2
import argparse
def run(n,pad,nd,files,out,box=4.8):
    dx=box/n
    x=(np.arange(n)-(n-1)/2)*dx
    r2=x[:,None]**2+x**2
    shifts=np.fft.fftfreq(pad)*pad*dx
    F=np.hypot(shifts[:,None],shifts)/(.000555*180/np.pi)
    band=(F>=4)&(F<=16);fb=np.arange(42)
    binidx=np.minimum(41,np.rint(F).astype(int)).ravel()
    cnt=np.bincount(binidx,minlength=42).clip(1)
    Sp=1/F[band]**2;Sp/=sum(Sp);res={}
    depths=np.linspace(0,4,nd)
    for file in files:
        models=json.loads(Path(file).read_text())['best']
        for name,model in models.items():
            a,p=np.array(model['a']),np.array(model['phase'])
            nr=len(a); disc=r2<=4; T=np.mean(a[np.minimum(nr-1,(r2[disc]*nr/4).astype(int))]**2)
            stack=[];acu=[]
            for m in depths:
                H=0.
                for lam,w in zip(optical.POLY_L,optical.WEIGHTS):
                    rr=r2*(lam/.555)**2;live=rr<=4
                    ids=np.minimum(nr-1,(rr[live]*nr/4).astype(int))
                    power=m-optical.thibos_lca(lam)+optical.thibos_lca(.555)
                    field=np.zeros((n,n),complex)
                    field[live]=a[ids]*np.exp(1j*(p[ids]*.555/lam-np.pi*power*rr[live]/lam))
                    o=ifft2(abs(fft2(field,s=(pad,pad)))**2)
                    H=H+w*(o.real/o[0,0].real)
                stack.append(H[band]);rad=np.bincount(binidx,weights=H.ravel(),minlength=42)/cnt
                acu.append(float(logmar(cutoff_cpd(fb,np.maximum(rad,0),120*np.pi*4*T))))
            H=np.array(stack);nv=(1/(10000*T)+9/(10000*T)**2)/len(Sp)
            W=H.mean(0)/((H**2).mean(0)+nv/Sp)
            err=((1-H*W)**2)@Sp+nv*(W*W).sum()
            row=dict(T=float(T),barten=max(acu),wiener=max(err),acu_curve=acu,mse_curve=err.tolist())
            key=Path(file).stem+'_'+name;res[key]=row
            save(out,dict(n=n,pad=pad,depths=depths.tolist(),box_mm=box,results=res));print(key,row['barten'],row['wiener'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--n',type=int,default=256);p.add_argument('--pad',type=int,default=512);p.add_argument('--depths',type=int,default=49);p.add_argument('--box',type=float,default=4.8);p.add_argument('--out',default='fft_validation.json')
    a=p.parse_args();run(a.n,a.pad,a.depths,a.files,a.out,a.box)
