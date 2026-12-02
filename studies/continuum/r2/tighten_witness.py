"""Tighten and replay the two physical witnesses."""
from fast_cert import get
from replay import replay
from common import *
for kind in ['static','refined_mixture']:
    o=get(kind)
    # Measure only actual depths for this scan.
    scores=[(f,*o.sample(f)) for f in np.linspace(*o.bounds,121)];fixed=min(scores,key=lambda a:a[1])
    print(kind,'physical scan',fixed,flush=True)
    for distance in [.00007,.00015,.00035]:
        o.count=0
        goal=float(np.floor((fixed[2]-distance)*1e5)/1e5)
        cert=o.certify(goal,45000)
        if cert['passed']:
            name='tight_'+kind+'.json';cert['physical_scan']=fixed;save(name,cert);replay(kind,name);break
