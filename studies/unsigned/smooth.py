"""Evaluate continuous polynomial phases by Gauss integration over the common lens."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_legendre


class Lens:
    def __init__(self,freq,angle,depths,nz,ny):
        gz,wz=roots_legendre(nz)
        gy,wy=roots_legendre(ny)
        self.parts=[]
        for f in freq:
            x=.000555*180*f/(4*np.pi)
            # z=(1-x)(1-t^2) removes the square root at the lens tip.
            t=(gz+1)/2
            z=(1-x)*(1-t*t)
            wz1=(1-x)*t*wz
            z=np.r_[-z,z]
            wz1=np.tile(wz1,2)
            height=np.sqrt(1-(abs(z)+x)**2)
            y=height[:,None]*gy
            theta=angle[:,None,None]
            c,s=np.cos(theta),np.sin(theta)
            xp=(z[:,None]+x)*c-y*s
            yp=(z[:,None]+x)*s+y*c
            xm=(z[:,None]-x)*c-y*s
            ym=(z[:,None]-x)*s+y*c
            rp=xp*xp+yp*yp
            rm=xm*xm+ym*ym
            hp=xp**3-3*xp*yp**2
            hm=xm**3-3*xm*ym**2
            bp=np.stack([hm-hp,hm*rm-hp*rp,hm*rm**2-hp*rp**2,rm**2-rp**2,
                         (xm*xm+ym*ym)*xm-(xp*xp+yp*yp)*xp],axis=-1)
            kernel=np.exp(1j*(.72*f*depths[:,None])*z)*wz1*height/np.pi
            self.parts.append((bp,rm,rp,wy,kernel))

    def value(self,p,der=False):
        c=p[:5]
        # A smooth amplitude profile a(r)=1-d*r^(2*k), here k=4.
        d=p[5]
        T=1-2*d/5+d*d/9
        rows=[]
        grads=[]
        for b,rm,rp,wy,kernel in self.parts:
            wave=np.exp(1j*(b@c))
            am,ap=1-d*rm**4,1-d*rp**4
            field=wave*(am*ap)/np.sqrt(T)
            h=(field@wy)@kernel.T
            rows.append(h.ravel())
            if der:
                rot=h.conj()/np.maximum(abs(h),1e-14)
                g=[(rot*((1j*field*b[...,i])@wy@kernel.T)).real.ravel() for i in range(5)]
                da=wave*(-rm**4*ap-rp**4*am)/np.sqrt(T)-field*(-2/5+2*d/9)/(2*T)
                g.append((rot*(da@wy@kernel.T)).real.ravel())
                grads.append(np.array(g).T)
        h=np.concatenate(rows)
        return (h,np.concatenate(grads)) if der else h


def solve():
    optgrid=Lens(np.linspace(4,16,7),np.linspace(0,np.pi,13,endpoint=False),np.linspace(-2,2,19),24,32)
    out={}
    for family,seed in [('trefoil',[16,0,0,0,0,0]),('coma',[0,0,0,0,18,0]),('separable_cubic',[-7.6,0,0,0,22.8,0])]:
        for hybrid in [False,True]:
            p=np.array(seed,dtype=float) if not hybrid else np.array(out[family+'_phase']['p'])
            bounds=[(-90,90)]*5+([(0,1)] if hybrid else [(0,0)])
            def loss(v,beta):
                h,g=optgrid.value(v,True)
                u=abs(h)
                w=np.exp(-beta*(u-u.min()))
                return -u.min()+np.log(w.sum())/beta,-(w/w.sum())@g
            best=(abs(optgrid.value(p)).min(),p.copy())
            for beta,it in [(80,28),(350,50),(1600,75),(8500,75)]:
                res=minimize(loss,p,args=(beta,),jac=True,bounds=bounds,method='L-BFGS-B',
                             options=dict(ftol=1e-13,maxiter=it))
                p=res.x
                value=abs(optgrid.value(p)).min()
                if value>best[0]:
                    best=(value,p.copy())
            name=family+('_hybrid' if hybrid else '_phase')
            u,p=best
            out[name]=dict(p=p.tolist(),train=float(u),T=float(1-2*p[5]/5+p[5]**2/9))
            print(name,out[name],flush=True)
            Path('smooth.json').write_text(json.dumps(out,indent=2)+'\n')


def validate(filename,N):
    models=json.loads(Path(filename).read_text())
    out={k:dict(unsigned=1,signed=1,imag_max=0) for k in models}
    ang=np.linspace(0,np.pi,2*N+1,endpoint=False)
    ms=np.linspace(-2,2,2*N+1)
    for f in np.linspace(4,16,N+1):
        for angles in np.array_split(ang,5):
            lens=Lens([f],angles,ms,32,44)
            for k,row in models.items():
                h=lens.value(row['p']).reshape(len(angles),-1)
                i,j=np.unravel_index(abs(h).argmin(),h.shape)
                if abs(h[i,j])<out[k]['unsigned']:
                    out[k].update(unsigned=float(abs(h[i,j])),f=float(f),theta=float(angles[i]),M=float(ms[j]+2))
                out[k]['signed']=min(out[k]['signed'],float(h.real.min()))
                out[k]['imag_max']=max(out[k]['imag_max'],float(abs(h.imag).max()))
    print(out,flush=True)
    Path('smooth_check.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--validate',type=int)
    a=ap.parse_args()
    if a.validate:
        validate('smooth.json',a.validate)
    else:
        solve()
