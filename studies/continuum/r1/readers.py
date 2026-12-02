"""Run the paper's reader calculations with supplied physical ring heights."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0,str(REPO))
from studies import edof_bounds as paper


def evaluate(name,n,pad,box):
    best = json.loads((HERE/name).read_text())["best"]
    models = [(k,k,np.array(v["a"])*np.exp(1j*np.array(v["phase"]))) for k,v in best.items()]
    original = inspect.getsource(paper.run_radial_and_end2end)
    a = original.index("    Ms_eval =")
    b = original.index("    models = [",a)
    c = original.index("    end2end = {}",b)
    d = original.index("    return {",c)
    source = original[a:b]+original[c:d]+"    return end2end\n"
    for before,after in [("N_grid = 128","N_grid = "+str(n)),("NPAD = 256","NPAD = "+str(pad)),
                         ("L_box = 4.4","L_box = "+str(box)),
                         ("[4AFC Calibration] 256x256 grid","[4AFC Calibration] {NPAD}x{NPAD} grid"),
                         ("ph_r = np.unwrap(np.angle(P_rings))",'ph_r = np.asarray(best[key]["phase"])')]:
        assert source.count(before)==1
        source = source.replace(before,after)
    ns = dict(vars(paper))
    ns.update(models=models,best=best,champ_4D={"prob":{"rr":2*np.sqrt((np.arange(len(models[0][2]))+.5)/len(models[0][2]))}})
    exec("def measure():\n"+source,ns)
    results = ns["measure"]()
    rows = {k: {metric: v[metric] for metric in ("T","poly_disp_min_signed","barten_day_disp_worst","letter_4afc_day_worst",
             "letter_4afc_day_M0_to_4","barten_day_disp_curve","barten_dim_disp_worst")} |
             {"wiener_10000":v["wiener_poly_disp"]["10000"]} for k,v in results.items()}
    (HERE/f"readers_{Path(name).stem}_{n}.json").write_text(json.dumps(dict(grid=n,pad=pad,box=box,results=rows),indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--grid",type=int,default=128)
    p.add_argument("--pad",type=int,default=256)
    p.add_argument("--box",type=float,default=4.4)
    a=p.parse_args()
    evaluate(a.model,a.grid,a.pad,a.box)

