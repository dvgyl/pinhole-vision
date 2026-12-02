"""Finite-pitch response, annular witness, and explicit rim threshold."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog
from one_dimensional import A,Q,F
from disc import R,L,F as F2,X,kernel
HERE=Path(__file__).resolve().parent

def finite_pitch():
    n=64
    dx=A/n
    shift=round(Q/dx)
    x=(np.arange(n-shift)-(n-shift-1)/2)*dx
    x=x[x>=0]
    wt=np.where(x==0,1,2)/n
    M=np.linspace(0,12,601)
    def basis(M):
        ang=2*np.pi*F*M[:,None]*x
        factor=wt*np.sinc(M[:,None]*F*dx)
        return np.c_[factor*np.cos(ang),-factor*np.sin(ang)]
    K=basis(M)
    theta=2*np.pi*np.arange(64)/64
    eye=np.eye(len(x))
    polygon=np.stack([np.c_[eye*np.cos(v),eye*np.sin(v)] for v in theta]).reshape(-1,2*len(x))
    constr=np.r_[np.c_[-K,np.ones(len(M))],np.c_[polygon,np.zeros(len(polygon))]]
    res=linprog(np.r_[np.zeros(2*len(x)),-1],A_ub=constr,b_ub=np.r_[np.zeros(len(M)),np.ones(len(polygon))],
                bounds=[(None,None)]*(2*len(x)+1),method="highs")
    assert res.success
    al=np.maximum(0,-res.ineqlin.marginals[:len(M)])
    al/=al.sum()
    C,S=np.split(al@K,2)
    upper=np.hypot(C,S).sum()
    z=res.x[:len(x)]+1j*res.x[len(x):-1]
    z/=np.maximum(1,abs(z))
    M=np.linspace(0,12,10001)
    lower=(basis(M)@np.r_[z.real,z.imag]).min()-(2*np.pi*F*(A-Q)/2*(M[1]-M[0]))**2/8
    return dict(lower=float(lower-1e-11),upper=float(upper+1e-11),sinc_12=float(np.sinc(12*F*dx)))

def rim():
    x=X
    u=np.sqrt(1-x*x); h=np.arccos(x)
    c2=((.5+x*x)*h-1.5*x*u)/np.pi
    s2=4/np.pi*(h/8-np.sin(4*h)/32-2*x*u**3/3+x*x*(h/2-np.sin(2*h)/4))
    coef=(.5-np.pi**2/96)*c2-s2/4
    crit=np.sqrt(x*u/(np.pi*coef))/(np.pi*F2*R)
    return dict(c2=c2,s2=s2,coefficient=coef,sufficient_D=crit)

def high_cutoff():
    d=4
    rho=.996
    t=1-rho*rho
    q=1.9998
    ang=np.pi*d*R*R*t/(2*L)
    overlap=2/np.pi*(np.arccos(q/2)-(q/2)*np.sqrt(1-q*q/4))
    factor=np.cos(ang)/np.sqrt(t)
    # Direct annulus integration at the endpoint depth. The phase bound on a
    # transmitted pair makes this the worst depth at every frequency.
    direct=[]
    for qq in np.unique(np.r_[np.linspace(.06,1.998,90),[.2544,1.999,1.9997,q]]):
        b=np.pi*d*R*(qq*R/L)
        num=kernel(1,1,qq/2,b)-2*kernel(1,rho,qq/2,b)+kernel(rho,rho,qq/2,b)
        direct.append(num/np.sqrt(t))
    assert min(direct)>factor*min(overlap,(1-rho)**2/4)
    return dict(outer_fraction=rho,T=t,qmax_over_R=q,frequency_cpd=q*R/L*np.pi/180,
                phase_upper=overlap,guaranteed_ratio=factor*min(1,(1-rho)**2/(4*overlap)),
                hybrid_lower=factor*min(overlap,(1-rho)**2/4),sampled_minimum=min(direct))

if __name__=="__main__":
    result=dict(pitch=finite_pitch(),rim=rim(),high_cutoff=high_cutoff())
    assert result["high_cutoff"]["guaranteed_ratio"]>1
    print(result)
    (HERE/"extras.json").write_text(json.dumps(result,indent=2))

