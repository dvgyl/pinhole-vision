"""Integrate the interpolation remainder over each translated-lattice tile."""
from common import *
from math import pi,sqrt
results=[]
for name in ['planar_cert_fitted.json','planar_cert_fitted_125.json']:
    p=json.load(open(name))
    d=.000555*16*180/(pi*2)/sqrt(p['den']);s=.5/p['parts']
    for t in p['tiles']:
        t['integrated_upper']=sum(t['corner'])/4+t['n']*d*d/pi*p['curvature']*s*s/12
    value=sum(t['weight']*t['integrated_upper'] for t in p['tiles'])+1e-9
    results.append(dict(upper=value,tiles=p['tiles'],source=name))
best=min(results,key=lambda r:r['upper']);save('planar_integrated.json',dict(**best,alternatives=[(r['source'],r['upper']) for r in results]))
print(best['source'],best['upper'])
