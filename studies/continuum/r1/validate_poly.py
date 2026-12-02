"""Check the dispersive designs on an independent frequency and depth grid."""
import json
import numpy as np
from polychromatic import HERE, POLY_L, WEIGHTS, LAM, projection, thibos_lca, matrices, objective

def sweep(profiles,freq,depth,order):
    outputs={k:np.zeros((len(freq),len(depth))) for k in profiles}
    for fi,f in enumerate(freq):
        cycles=f*180/np.pi
        for lam,w in zip(POLY_L,WEIGHTS):
            q=lam*1e-3*cycles
            ts=(depth-thibos_lca(lam)+thibos_lca(LAM))*2*np.pi*cycles*1e-3
            n=len(next(iter(profiles.values()))["a"])
            xx,area,pair=projection(n,q,order)
            x,ids=np.unique(xx,return_inverse=True)
            e=np.exp(1j*ts[:,None]*x)
            for k,v in profiles.items():
                a,p=np.array(v["a"]),np.array(v["phase"])
                z=a*np.exp(1j*p*LAM/lam)
                part=area*z[pair//n]*z[pair%n].conj()
                conc=np.bincount(ids,part.real)+1j*np.bincount(ids,part.imag)
                outputs[k][fi]+=w*(e@conc).real/np.sqrt(np.mean(a*a))
    return outputs

if __name__=="__main__":
    models={}
    for name in ["poly_80","poly_80_native","poly_80_polished"]:
        for k,v in json.loads((HERE/(name+".json")).read_text())["best"].items():
            models[name+"_"+k]=v
    f,d=np.linspace(4,16,73),np.linspace(0,4,81)
    o=sweep(models,f,d,12)
    cross=sweep(models,f[::8],d[::8],18)
    out={}
    for k,res in o.items():
        i,j=np.unravel_index(res.argmin(),res.shape)
        out[k]=dict(worst=float(res[i,j]),freq=float(f[i]),depth=float(d[j]),quad_check=float(abs(cross[k]-res[::8,::8]).max()))
    # Verify both gradients away from amplitude bounds.
    data=matrices(12,[4,8,16],np.array([0,1,2,3,4]),7)
    rng=np.random.default_rng(36)
    checks=[]
    for hybrid in [False,True]:
        p=rng.normal(size=12)
        v=np.r_[rng.uniform(.35,.85,12),p] if hybrid else p
        dr=rng.normal(size=len(v))
        g=objective(v,12,data,80,hybrid)[1]
        fd=(objective(v+1e-6*dr,12,data,80,hybrid)[0]-objective(v-1e-6*dr,12,data,80,hybrid)[0])/2e-6
        checks.append(float(abs(g@dr-fd)))
    assert max(checks)<1e-7
    print(out,checks,flush=True)
    (HERE/"poly_validation.json").write_text(json.dumps(dict(frequencies=len(f),depths=len(d),designs=out,gradient_errors=checks),indent=2))

