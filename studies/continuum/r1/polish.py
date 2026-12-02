"""Refine both designs on the low values found by a denser test grid."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import minimum_filter
from polychromatic import HERE, matrices, objective
from validate_poly import sweep

def grouped(n,f,d,ix):
    blocks=[]
    for i in np.unique(ix[:,0]):
        ds=d[ix[ix[:,0]==i,1]]
        blocks.append(matrices(n,[f[i]],ds,9))
    out=[]
    for group in zip(*blocks):
        cols=np.unique(np.concatenate([i*n+j for _,i,j,_ in group]))
        rows=[]
        for _,i,j,H in group:
            row=np.zeros((len(H),len(cols)),complex)
            row[:,np.searchsorted(cols,i*n+j)]=H
            rows.append(row)
        out.append((group[0][0],cols//n,cols%n,np.ascontiguousarray(np.vstack(rows))))
    return out

if __name__=="__main__":
    models=json.loads((HERE/"poly_80_native.json").read_text())["best"]
    history=[]
    f,d=np.linspace(4,16,49),np.linspace(0,4,49)
    for it in range(3):
        vals=sweep(models,f,d,8)
        proposals={}
        for mode,v in models.items():
            z=vals[mode]
            low=np.argwhere(z<=minimum_filter(z,size=3,mode="nearest")+1e-12)
            allsmall=np.array(np.unravel_index(np.argsort(z,axis=None)[:115],z.shape)).T
            ix=np.unique(np.r_[low,allsmall],axis=0)
            hist=history[-1][mode]["ix"] if it else []
            if len(hist):
                ix=np.unique(np.r_[ix,hist],axis=0)
            n=len(v["a"])
            data=grouped(n,f,d,ix)
            hybrid=mode=="hybrid"
            p=np.r_[v["a"],v["phase"]] if hybrid else np.array(v["phase"])
            bounds=[(0.,1.)]*n+[(None,None)]*n if hybrid else None
            for beta in [1600,6000,15000]:
                res=minimize(objective,p,args=(n,data,beta,hybrid),jac=True,bounds=bounds,method="L-BFGS-B",
                     options={"maxiter":190,"gtol":2e-8,"ftol":2e-14,"maxcor":14})
                p=res.x
            a=p[:n] if hybrid else np.ones(n)
            new=dict(a=a.tolist(),phase=(p[n:] if hybrid else p).tolist(),T=float(np.mean(a*a)))
            proposals[mode]=(new,ix)
        newval=sweep({k:v[0] for k,v in proposals.items()},f,d,8)
        step={}
        for mode,(new,ix) in proposals.items():
            val=float(newval[mode].min())
            if val>=vals[mode].min():
                models[mode]=new
                models[mode]["train"]=val
            step[mode]=dict(old=float(vals[mode].min()),new=val,ix=ix.tolist())
            print(it,mode,step[mode]["old"],val,models[mode]["T"],flush=True)
        history.append(step)
        (HERE/"poly_80_polished.json").write_text(json.dumps(dict(best=models,history=history),indent=2))

