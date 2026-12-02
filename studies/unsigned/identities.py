"""Verify the energy identities, the slit optimum and small-span curvature."""
import json
from pathlib import Path
from itertools import product
import numpy as np
from scipy.integrate import quad
from scipy.special import fresnel
from scipy.optimize import minimize_scalar, minimize


def sharp_chains():
    result={}
    for A,q in [(13,1),(64,5),(17,6),(12,6),(13,8)]:
        n=(A+q-1)//q
        best=0.
        # A ratio of multiaffine polynomials has a vertex maximizer on each chain.
        for mask in product((0,1),repeat=n):
            a=np.array(mask)
            if a.sum():
                best=max(best,(a[:-1]@a[1:])/a.sum())
        assert abs(best-(1-1/n))<1e-14
        result[f'{A}_{q}']=dict(vertices=n,ratio=best,phase=1-q/A)
    return result


def slit_chirp():
    q=.0003125
    A=.004
    f=q/555e-9
    d=(A-q)/2
    out=[]
    for span in [4,12,64,256,1024,4096,16384]:
        # The stationary points stay a shrinking fraction away from the edge.
        W=f*span
        beta=np.pi*W/(2*d)*(1+(W*d)**(-.22))
        t=np.pi*W*np.linspace(-1,1,12001)
        center=t/(2*beta)
        a,b=[np.sqrt(2*beta/np.pi)*(s*d-center) for s in (-1,1)]
        sa,ca=fresnel(a)
        sb,cb=fresnel(b)
        val=np.sqrt(np.pi/(2*beta))*np.hypot(sb-sa,cb-ca)/A
        upper=np.sqrt((1-q/A)/(A*f*span))
        out.append(dict(span=span,min=float(val.min()),energy_cap=upper,ratio_to_cap=float(val.min()/upper)))
    return out


def pl_check():
    z=(np.arange(128)+.5)/128*2-1
    dz=2/len(z)
    out=[]
    for dim in (1,2):
        x=.27
        inside=abs(z)+x<1
        height=np.sqrt(np.maximum(0,1-(abs(z)+x)**2))
        def p(r,y):
            return (.7+.2*r)*np.exp(1j*(2*r**3+1.4*r*y+y*y))
        if dim==1:
            g=p(z-x,0)*p(z+x,0).conj()*inside
            energy=quad(lambda r:(.7+.2*r)**2,-1,1)[0]
            area=2
        else:
            g=np.array([quad(lambda y:p(s-x,y)*p(s+x,y).conj(),-h,h,complex_func=True)[0]
                        for s,h in zip(z,height)])
            energy=quad(lambda r:(.7+.2*r)**2*2*np.sqrt(1-r*r),-1,1)[0]
            area=np.pi
        rhs=dz*(abs(g)**2).sum()/(area*energy)
        N=512
        m=np.fft.fftfreq(N,dz)
        h=np.exp(2j*np.pi*np.outer(m,z))@g*dz/np.sqrt(area*energy)
        lhs=(abs(h)**2).sum()/(N*dz)
        assert abs(lhs-rhs)<1e-13
        out.append(dict(dim=dim,frequency_sum=float(lhs),chord_sum=float(rhs)))
    return out


def fibre(x,t):
    # A single horizontal residue class. Match the transverse RMS on each shell.
    nodes=np.arange(-1+t,1,2*x)
    radii=np.sqrt(1-nodes**2)
    cuts=np.unique(np.r_[0,radii])
    width=2*np.diff(cuts)
    live=radii[:,None]>=(cuts[:-1]+cuts[1:])/2
    def fun(z):
        a=np.zeros(live.shape)
        a[live]=z
        b=(a[:-1]*a[1:])@width
        e=((a*a)@width).sum()
        if e<1e-16:
            return 0.,np.zeros_like(z)
        s=b@b/e
        g=-s*2*a
        g[:-1]+=2*b[:,None]*a[1:]
        g[1:]+=2*b[:,None]*a[:-1]
        return -s,-(g*width/e)[live]
    rng=np.random.default_rng(409)
    best=0
    for seed in [np.ones(live.sum()),rng.uniform(.35,1,live.sum())]:
        op=minimize(fun,seed,jac=True,bounds=[(0,1)]*len(seed),method='L-BFGS-B',
                    options=dict(ftol=1e-14,gtol=1e-10))
        best=max(best,-op.fun)
    return best


def endpoint_variation():
    x=.000555*180*16/(4*np.pi)
    b=.36*.3*16
    g,w=np.polynomial.legendre.leggauss(90)
    t=(g+1)/2
    z=(1-x)*(1-t*t)
    wz=(1-x)*t*w
    z=np.r_[-z,z]
    wz=np.tile(wz,2)
    ht=np.sqrt(1-(abs(z)+x)**2)
    y=ht[:,None]*g
    w2=wz[:,None]*ht[:,None]*w/np.pi
    z=z[:,None]
    phi=(z-x)**3+.3*(z-x)*y**2-((z+x)**3+.3*(z+x)*y**2)
    C=(w2*np.cos(b*z)).sum()
    second=-(w2*phi**2*np.cos(b*z)).sum()+(w2*phi*np.cos(b*z)).sum()**2/C
    def score(e):
        return min(abs((w2*np.exp(1j*(e*phi+sgn*b*z))).sum()) for sgn in [-1,1])
    h=.0004
    finite=(score(h)+score(-h)-2*score(0))/h**2
    assert abs(finite-second)<2e-8
    return dict(clear=float(C),odd_curvature=float(second),finite_difference=float(finite))


if __name__=='__main__':
    x=.000555*180*16/(4*np.pi)
    t=np.linspace(.0001,2*x-.0001,81)
    v=np.asarray([fibre(x,s) for s in t])
    i=v.argmax()
    opt=minimize_scalar(lambda u:-fibre(x,u),bounds=(t[max(0,i-1)],t[min(len(t)-1,i+1)]),method='bounded')
    ref=8*(1-x)**2*(2+x)/(3*np.pi)
    out=dict(chain=sharp_chains(),chirp=slit_chirp(),plancherel=pl_check(),
             small_span=endpoint_variation(),single_direction16=dict(t=opt.x,ratio=-opt.fun/ref))
    Path('identities.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['single_direction16'],out['small_span'])
