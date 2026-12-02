"""Bound the transfer of a uniform annulus across all shifts and depths."""
from common import *
from math import acos,cos,sqrt,pi
from scipy.optimize import minimize_scalar
Qfactor=.000555*180/(np.pi*2)
def overlap(r,s,Q):
    d=np.asarray(Q)
    u=np.clip((r*r+d*d-s*s)/(2*r*d),-1,1)
    v=np.clip((s*s+d*d-r*r)/(2*s*d),-1,1)
    det=np.clip(((r+s)**2-d*d)*(d*d-(r-s)**2),0,None)
    return (r*r*np.arccos(u)+s*s*np.arccos(v)-.5*np.sqrt(det))/np.pi
def run():
    results=[]
    for D in [.5,1.,2.,4.]:
        for F in [90,100,110,115,118,120,122,123,124,125,125.5]:
            q=np.linspace(4*Qfactor,F*Qfactor,2001)
            def search(T):
                r=np.sqrt(1-T);v=overlap(1,1,q)-2*overlap(1,r,q)+overlap(r,r,q)
                return min(v)*np.cos(np.pi*D*4*T/(2*.555))/np.sqrt(T)
            op=minimize_scalar(lambda t:-search(t),bounds=(.00001,min(.95,.555/(4*D))),method='bounded')
            T=round(op.x,6);u=overlap(1,1,q[-1])
            results.append(dict(D=D,F=F,T=T,lower=search(T),open_upper=float(u),ratio=search(T)/u))
        print(D,[(z['F'],round(z['ratio'],2)) for z in results if z['D']==D],flush=True)
    save('annulus_search.json',results)
if __name__=='__main__':run()
