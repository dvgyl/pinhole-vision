"""Check complex Cartesian pupils at unrounded shifts and exact band edges."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from scipy.special import roots_legendre


class Disc:
    def __init__(self,file,order):
        self.dx=4.8/64
        self.n=64
        c=(np.arange(64)-32)*self.dx
        self.x,self.y=np.meshgrid(c,c)
        old=self.x**2+self.y**2<=4
        edge=distance_transform_edt(~old,return_distances=False,return_indices=True)
        self.fields={}
        for name,v in json.loads(Path(file).read_text()).items():
            p=np.zeros_like(self.x,complex)
            p[old]=np.array(v['a'])*np.exp(1j*np.array(v['phase']))
            self.fields[name]=p[edge[0],edge[1]]
        self.g,self.w=roots_legendre(order)
        ids,js,weights,_,_,_,_=self.parts(np.array([0.,0.]))
        self.T={k:(1.0 if k=='phase' else float(weights@abs(p.ravel()[ids])**2/(4*np.pi))) for k,p in self.fields.items()}

    def parts(self,q):
        dx=self.dx
        qx,qy=q
        parts=[]
        for i in {int(np.floor(qx/dx)),int(np.ceil(qx/dx))}:
            for j in {int(np.floor(qy/dx)),int(np.ceil(qy/dx))}:
                wx,wy=np.maximum(0,dx-abs(qx-i*dx)),np.maximum(0,dx-abs(qy-j*dx))
                if min(wx,wy)<1e-12:
                    continue
                xx=self.x+i*dx/2
                yy=self.y+j*dx/2
                dist=np.maximum(np.hypot(xx-qx/2,yy-qy/2),np.hypot(xx+qx/2,yy+qy/2))
                rad=np.hypot(wx,wy)/2
                for full,mask in [(True,dist<=2-rad),(False,(dist>2-rad)&(dist<=2+rad))]:
                    iy,ix=np.nonzero(mask)
                    a,b=ix+64*iy,(ix+i)+64*(iy+j)
                    x,y=xx[mask],yy[mask]
                    if full:
                        parts.append((a,b,np.full(x.shape,wx*wy),x,y,np.full(x.shape,wx),np.full(x.shape,wy)))
                    else:
                        # Each vertical segment follows both circular boundaries exactly.
                        X=x[:,None]+wx/2*self.g
                        ylo=np.broadcast_to(y[:,None]-wy/2,X.shape).copy()
                        yhi=np.broadcast_to(y[:,None]+wy/2,X.shape).copy()
                        for sign in [-1,1]:
                            arg=4-(X+sign*qx/2)**2
                            ht=np.sqrt(np.maximum(0,arg))
                            ylo=np.maximum(ylo,-sign*qy/2-ht)
                            yhi=np.minimum(yhi,-sign*qy/2+ht)
                        h=np.maximum(0,yhi-ylo)
                        ia,ib=np.nonzero(h>0)
                        parts.append((a[ia],b[ia],self.w[ib]*wx/2*h[ia,ib],X[ia,ib],
                                      (ylo[ia,ib]+yhi[ia,ib])/2,np.zeros(len(ia)),h[ia,ib]))
        return [np.concatenate(v) for v in zip(*parts)]

    def score(self,f,angle,m,names):
        q=.000555*180/np.pi*f*np.array([np.cos(angle),np.sin(angle)])
        i,j,w,x,y,wx,wy=self.parts(q)
        t=2*np.atleast_1d(m)[:,None]/.000555*1e-3
        h=np.exp(1j*np.pi*t*(q[0]*x+q[1]*y))*np.sinc(t*q[0]*wx/2)*np.sinc(t*q[1]*wy/2)
        return {k:h@(w*p.ravel()[i]*p.ravel()[j].conj())/(4*np.pi*np.sqrt(self.T[k]))
                for k,p in self.fields.items() if k in names}


def verify(file,lens_type=Disc):
    disc=lens_type(file,5)
    scores={k:[] for k in getattr(disc,'names',disc.fields)}
    ms=np.linspace(-2,2,19)
    for f in np.linspace(4,16,13):
        for theta in np.linspace(0,np.pi,32,endpoint=False):
            for k,h in disc.score(f,theta,ms,scores).items():
                i=abs(h).argmin()
                scores[k].append((abs(h[i]),f,theta,ms[i]))
    result={}
    for k,rows in scores.items():
        best=min(rows)
        starts=[]
        for _,f,th,m in sorted(rows):
            if all(abs(f-fi)>1 or abs(th-ti)>.14 or abs(m-mi)>.3 for fi,ti,mi in starts):
                starts.append((f,th,m))
            if len(starts)==12:
                break
        for start in starts:
            def fun(v):
                return float(abs(disc.score(*v,[k])[k][0]))
            opt=minimize(fun,start,method='Nelder-Mead',bounds=[(4,16),(-np.pi,2*np.pi),(-2,2)],
                         options=dict(maxiter=95,xatol=4e-4,fatol=1e-6))
            if opt.fun<best[0]:
                best=(opt.fun,*opt.x)
        _,f,theta,m=best
        check=lens_type(file,16)
        exact=check.score(f,theta,m,[k])[k][0]
        result[k]=dict(unsigned=float(abs(exact)),T=check.T[k],f=float(f),theta=float(theta),M=float(m+2),
                       H_scaled_real=float(exact.real),H_scaled_imag=float(exact.imag),order_change=float(abs(abs(exact)-best[0])))
        print(k,result[k],flush=True)
    return result


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('file',type=Path)
    a=ap.parse_args()
    Path(a.file.stem+'_offgrid.json').write_text(json.dumps(verify(a.file),indent=2)+'\n')
