"""Bound both sides of the passive-to-Shor ratio on practical bands."""
from common import *
from replay import trig
from annulus import Qfactor
from math import pi
def passive(F,D,r):
    nr=1100;na=1400;ds=1/nr;dt=pi/na;Q=Qfactor*F
    theta=(np.arange(na)+.5)*dt;c=trig(theta).real
    k=np.array(r['t_over_64'])*(.36*D*F/64);w=np.array(r['weights_over_1e9'])/1e9
    gs=[]
    for ids in np.array_split(np.arange(nr),35):
        rad=(ids[:,None]+.5)*ds;err=ds/2+(rad+ds/2)*dt/2
        dist=np.sqrt(np.maximum(0,rad*rad+Q*Q-2*rad*Q*c))
        z=rad*c-Q/2
        kernel=0.
        for a,b in zip(k,w):kernel+=b*trig(a*z).real
        gs.extend(np.mean(np.minimum(1,abs(kernel)+err*(w@k)+1e-10)*(dist<=1+err+1e-9),axis=1))
    g=np.array(gs);order=np.argsort(-g);measure=(2*np.arange(nr)+1)/nr**2
    charge=np.cumsum(g[order]*measure[order]);mass=np.cumsum(measure[order])
    return float(max(charge/np.sqrt(mass))+1e-8)
def sweep(F,D):
    # Use a continuous random focal power with a triangular characteristic function.
    # The triangle clips before the first negative cosine for every tested depth.
    x=Qfactor*F/2;b=.36*D*F;kappa=1.57079
    a=kappa/b;n=100000;end=min(1-x,a);h=end/n
    z=(np.arange(n)+1)*h
    # The integrand at the right endpoint is a pointwise lower bound on each cell.
    return float(4*h/pi*np.sum(np.sqrt(np.maximum(0,1-(x+z)**2))*(1-z/a)*trig(b*z).real)-1e-8)
def main():
    data=json.load(open('diagram_cert.json'));strong=json.load(open('tight_diagram.json'))
    rows=[]
    for z in data:
        F,D=z['F'],z['D']
        if F not in [16,30,50,60]:continue
        L=sweep(F,D);A=passive(F,D,z);P=max([z['lower']]+[r['lower'] for r in strong if r['F']==F and r['D']==D])-4e-6
        rows.append(dict(D=D,F=F,passive_lower=P,passive_upper=A,shor_lower=L,shor_upper=z['upper'],ratio_lower=max(0,P/z['upper']),ratio_upper=A/L))
    save('practical_bounds.json',rows);print(rows,flush=True)
if __name__=='__main__':main()
