"""Certify finite focal mixtures at 30 and 50 cycles per degree."""
from common import *
from focal_sweep import make
from scipy.optimize import linprog
from arithmetic import gauss_check
from replay import trig
from math import pi
def run():
    g,gw,_,dw=gauss_check(96)
    data=json.load(open('practical_bounds.json'));out=[]
    for r in data:
        F,D=r['F'],r['D']
        if F not in [30,50]:continue
        m=D/2;ng=384;step=m/ng;ip=np.arange(0,ng+1,6);p=ip*step
        train=make(np.linspace(4,F,27),np.linspace(0,m,33),p).reshape(-1,len(p))
        res=linprog(np.r_[np.zeros(len(p)),-1],A_ub=np.c_[-train,np.ones(len(train))],b_ub=np.zeros(len(train)),A_eq=[np.r_[np.ones(len(p)),0]],b_eq=[1],bounds=[(0,1)]*len(p)+[(None,None)],method='highs')
        w=np.rint(res.x[:-1]*1e8).astype(int);w[w.argmax()]+=10**8-sum(w);good=w>0;pg=ip[good];iw=w[good];w=iw/1e8
        kd=np.arange(ng+max(pg)+1)*step;ii=np.arange(ng+1)[:,None]
        b=.72*(m+max(pg)*step);dx=.000555*180/(4*pi);xmax=dx*F
        ff=4/pi*(dx*dx*xmax/np.sqrt(1-xmax*xmax)+2*b*dx+(b*(1+2*xmax))**2)
        nm=.72*F
        nf=int(np.ceil((F-4)*np.sqrt(ff/.004)))+1
        freq=np.linspace(4,F,nf);worst=2
        # Verify all trigonometric steps used in the rotation. The angle increment is small.
        for chunk in np.array_split(freq,int(np.ceil(nf/64))):
            x=dx*chunk;end=np.arccos(x);assert np.max(abs(trig(end).real-x))<3e-14
            th=end[:,None]*(g+1)/2;st=trig(th);coef=4/pi*st.imag**2*gw*end[:,None]/2
            angle=.72*chunk[:,None]*(st.real-x[:,None])*step
            rot=trig(angle);state=np.ones_like(rot);vals=np.empty((len(chunk),len(kd)))
            for j in range(len(kd)):
                vals[:,j]=np.sum(coef*state.real,axis=1);state=state*rot
            curves=(vals[:,ii+pg]+vals[:,abs(ii-pg)])@w/2
            worst=min(worst,float(curves.min()))
        interp=ff*((F-4)/(nf-1))**2/8+nm**2*step**2/8
        # E_1.4 has |Im(theta)|<=0.27. The 96-node Gaussian rule is exact through degree 191.
        a=(pi/4)*(.7-1/2.8);mag=4*np.exp(.72*F*D*np.sinh(a))*np.cosh(a)**2
        quadrature=8*mag/(.4*1.4**191)
        lower=worst-interp-quadrature-2e-8
        out.append(dict(D=D,F=F,physical_lower=lower,passive_upper=r['passive_upper'],ratio_upper=r['passive_upper']/lower,
            nf=nf,depth_intervals=ng,offset_indices=pg.tolist(),integer_weights=iw.tolist(),minimum=worst,interp=interp,quadrature=quadrature))
        print(D,F,lower,r['passive_upper']/lower,flush=True);save('practical_sweep.json',out)
if __name__=='__main__':run()
