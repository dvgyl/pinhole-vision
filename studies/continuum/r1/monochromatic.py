"""Optimize new static monochromatic designs at finer radial resolution."""
import json
import numpy as np
import polychromatic as design
import validate_poly as validate

if __name__=="__main__":
    design.POLY_L=validate.POLY_L=[design.LAM]
    design.WEIGHTS=validate.WEIGHTS=np.array([1.])
    design.run(96,19,21,8,None,"_mono")
    design.run(144,25,25,8,"poly_96_mono.json","_mono")
    out={}
    f,d=np.linspace(4,16,61),np.linspace(0,4,61)
    for n in [96,144]:
        models=json.loads((design.HERE/f"poly_{n}_mono.json").read_text())["best"]
        val=validate.sweep(models,f,d,12)
        out[str(n)]={}
        for k,y in val.items():
            i,j=np.unravel_index(y.argmin(),y.shape)
            out[str(n)][k]=dict(T=models[k]["T"],train=models[k]["train"],heldout=float(y[i,j]),freq=f[i],depth=d[j])
    print(out,flush=True)
    (design.HERE/"mono_validation.json").write_text(json.dumps(out,indent=2))

