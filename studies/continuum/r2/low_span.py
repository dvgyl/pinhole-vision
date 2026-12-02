"""Certify the endpoint theorem at a two-dioptre span on a low-frequency band."""
from common import *
from diagram_cert import ub
from fast_cert import Fast
from scipy.optimize import differential_evolution
import disc
def run():
    D=2.;F=2.2;x=.000555*180*F/(4*np.pi);k=.36*D*F
    optimum=differential_evolution(lambda v:-disc.score(v[0],v[1],x,k),[(.94,.999),(.45,.95)],seed=92,tol=1e-7)
    r,a=np.round(optimum.x,4)
    # Direct cap integral with midpoint mesh and a total variation remainder.
    from decimal import Decimal as N,localcontext
    with localcontext() as ctx:
        ctx.prec=55;pi=N('3.1415926535897932384626433832795028841971693993751')
        x=N('.000555')*180*N('2.2')/(4*pi);k=N('.36')*2*N('2.2')
        r=N(str(r));a=N(str(a));step=N(2)/200000;tot=[N(0)]*3
        for i in range(200000):
            z=-1+(N(i)+N('.5'))*step;power=(k*z)**2;t=N(1);co=N(1)
            for j in range(1,15):t*=-power/(2*j*(2*j-1));co+=t
            y=(z-x)**2;v=(z+x)**2
            for h,(l,m) in enumerate([(1,1),(1,r*r),(r*r,r*r)]):
                tot[h]+=max(N(0),min(l-y,m-v)).sqrt()*co
        tot=[2*step*y/pi for y in tot];err=8*step/pi+N('1e-19')
        T=r*r+a*a*(1-r*r);up=tot[0]+err;low=(a*a*tot[0]+2*a*(1-a)*tot[1]+(1-a)**2*tot[2]-err)/T.sqrt()
        assert low>up
        save('low_span.json',dict(D=D,F=F,r=str(r),a=str(a),upper=str(up),lower=str(low),ratio=str(low/up),T=str(T)))
if __name__=='__main__':run()
