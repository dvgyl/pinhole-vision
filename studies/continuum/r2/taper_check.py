"""Check the cutoff construction using positive polar quadrature."""
from common import *
from scipy.special import roots_legendre
from math import pi
def measure(e,D,order):
    h=min(.15,.555/(4*4*D));c=np.cos(pi*D*4*(2*h-h*h)/(2*.555))
    T=2*(e-e*e/2+e**1.5*(2/e**.5-2/h**.5-2*h**.5+2*e**.5))
    tbreak=np.unique(np.r_[0,np.geomspace(e,h,18)]);rbreak=(1-tbreak)[::-1];g,w=roots_legendre(order)
    def amp(r):return np.minimum(1,(e/np.maximum(1-r,1e-18))**.75)
    qs=np.unique(np.r_[np.linspace(.0636,1.94,81),2-np.geomspace(e,.1,90)])
    rows=[]
    for Q in qs:
        splits=np.unique(np.clip(np.r_[rbreak,Q-rbreak,rbreak-Q,Q+rbreak],1-h,1))
        r=(splits[:-1,None]+(1+g)*np.diff(splits)[:,None]/2).ravel()
        rw=(np.diff(splits)[:,None]*w).ravel()*r
        th=np.arccos(np.clip((rbreak[None,:]**2-r[:,None]**2-Q**2)/(2*r[:,None]*Q),-1,1))
        i,j=np.nonzero(th[:,:-1]>th[:,1:]);length=th[i,j]-th[i,j+1]
        angles=th[i,j+1,None]+length[:,None]*(1+g)/2
        v=r[i,None]**2+Q**2+2*r[i,None]*Q*np.cos(angles)
        coef=rw[i,None]*amp(r[i,None])*amp(np.sqrt(np.maximum(0,v)))*length[:,None]*w/(2*pi)
        m=D/2*np.pi*4/.555
        rows.append(float(np.sum(coef*np.cos(m*(r[i,None]**2-v)))/np.sqrt(T)))
    universal=np.sqrt((4/(3*pi)*e**1.5)*np.arccos(1-e/2)/pi)
    bound=c*min(4/(3*pi)*np.sqrt(1-h/4),np.sqrt(h)/4)*e/np.sqrt(6)
    return dict(e=e,analytic_lower=bound,all_passive_upper=universal,T=T,sampled_min=min(rows),endpoint=rows[-1],sampled_worst_Q=qs[np.argmin(rows)],score_over_e=min(rows)/e,frequencies=len(qs))
if __name__=='__main__':
    out=[]
    for e in [.008,.002,.0005,.000125]:
        v=measure(e,2,10);v['order_change']=abs(measure(e,2,6)['sampled_min']-v['sampled_min']);assert v['analytic_lower']<v['sampled_min']<v['all_passive_upper']
        out.append(v)
    save('taper_check.json',out);print(out)
