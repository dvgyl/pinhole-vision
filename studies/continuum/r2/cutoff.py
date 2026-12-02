"""Evaluate closed-form annulus bounds and the sharp cutoff exponents."""
from common import *
from annulus import overlap,Qfactor
from scipy.optimize import minimize_scalar
from math import pi,cos,sqrt
def calc(F,D,T):
    rho=sqrt(1-T);sig=(1+rho)/2;q=F*Qfactor
    if 1-rho>=4*Qfactor or rho<1/sqrt(2):return 0
    # The denominator of the coarea integral is at most 2 in the first interval.
    a=T*T/(2*pi)
    # In the second interval the maximum determinant occurs at both squared radii equal to 1.
    b=(1-sig*sig)**2/(pi*(2*rho)*sqrt(4-(2*rho)**2))
    areas=[a]
    if q>2*rho:areas.append(b)
    if q>1+rho:areas.append(4/(3*pi)*(2-q)**1.5*sqrt(1-(2-q)/4))
    return cos(pi*D*4*T/(2*.555))*min(areas)/sqrt(T)
def run():
    rows=[]
    for D in [.5,1.,2.,4.]:
        for F in [118,120,122,123,124,125,125.5,125.7]:
            op=minimize_scalar(lambda t:-calc(F,D,t),bounds=(1e-7,min(.11,.555/(4*D))),method='bounded')
            T=round(op.x,7);score=calc(F,D,T)
            # Bound the open area by its elementary cap integral using sqrt(2y).
            e=2-F*Qfactor
            ub=4/(3*pi)*e**1.5
            rows.append(dict(D=D,F=F,T=T,lower=score-1e-9,upper=ub+1e-9,ratio=(score-1e-9)/(ub+1e-9)))
        print(D,[(x['F'],round(x['ratio'],3)) for x in rows if x['D']==D],flush=True)
    save('cutoff.json',rows)
if __name__=='__main__':run()
