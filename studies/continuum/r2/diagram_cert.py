"""Enclose the continuous-domain support bound and test the passive candidates."""
from common import *
from fast_cert import get
from diagram_search import upper
from annulus import Qfactor
def ub(F,D):
    ub0,t,w=upper(F,D);iw=np.rint(np.array(w)*10**9).astype(int);iw[iw.argmax()]+=10**9-sum(iw);w=iw/1e9
    t=np.rint(np.array(t)*64).astype(int);k=.36*D*F*t/64;x=Qfactor*F/2
    n=250000;h=(1-x)/n;total=0
    for idx in np.array_split(np.arange(n),20):
        z=h*(idx+.5);wl=np.sqrt(np.maximum(0,1-(z-h/2+x)**2))
        up=abs(np.cos(z[:,None]*k)@w)+h*(w@k)/2
        total+=np.sum(wl*up)
    return float(total*h*4/np.pi+1e-8),t.tolist(),iw.tolist()
def run():
    rows=[]
    for D,F,goal in [(.5,9,.67765),(.5,10,.6276),(1.,4.5,.69311),(.5,110,.032),(.5,120,.016),(1.,120,.010),(2.,120,.004),
        (.5,30,.17),(.5,50,.09),(.5,16,.385),(.5,60,.07),(1.,16,.18),(1.,30,.09),(1.,50,.045),(1.,60,.033),(2.,16,.085),(2.,30,.04),(2.,50,.016),(2.,60,.013)]:
        kind=f'{D}_{F}';v=get(kind);u,t,w=ub(F,D)
        # Lower values can be required if the original coarse design missed a depth.
        for opt in [goal,.90*goal,.75*goal,.5*goal]:
            cert=v.certify(opt)
            if cert['passed']:break
            v.count=0
        if cert['passed']:save('band_'+kind+'.json',cert)
        row=dict(D=D,F=F,upper=u,t_over_64=t,weights_over_1e9=w,lower=cert.get('certified'),tests=cert['count'])
        print(row,flush=True);rows.append(row);save('diagram_cert.json',rows)
if __name__=='__main__':run()
