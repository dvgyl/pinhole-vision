"""Threshold-rule sensitivity: the first-crossing rule we use against the clinical reading-down rule, from raw curves."""
import numpy as np
from pinhole_vision import first_crossing, read_down
from ._shared import HOLLADAY, load_json, load_keyed, save_json


def _rms(pred, meas, sel=None):
    r = np.asarray(pred) - np.asarray(meas)
    return float(np.sqrt(np.mean((r if sel is None else r[sel]) ** 2)))


def run(verbose=False):
    S = np.array(load_json("robustness.json")["sizes"]); HI = S[-1]
    RES = load_keyed("robustness.json"); HEX = load_keyed("robustness_hex.json"); F = load_keyed("acuity_grid.json")
    grid = load_json("acuity_grid.json"); HD, HP = grid["HD"], grid["HP"]
    out = {"hol": {}}; repro = []
    for i in range(1, len(HD)):
        for j in range(len(HP)):
            c = RES[("psy_hol", i, j)]
            a = first_crossing(S, c["fixed"]); repro.append(abs(a - F[("hol", i, j)][0]))
            out["hol"][f"{HD[i]}_{HP[j]}"] = dict(meas=HOLLADAY[HD[i]][j], cur=a, down=read_down(S, c["fixed"]), cur_i=first_crossing(S, c["ideal"]),
                                                  down_i=read_down(S, c["ideal"]), dips=int(np.sum(np.diff(np.array(c["fixed"])) < -0.1)))
    if verbose:
        print("first-crossing on raw curves vs stored thresholds: max |diff| = %.4f over %d cells" % (max(repro), len(repro)))
    for L in (120.0, 4000.0):
        ds = sorted({k[1] for k in RES if k[0] == "psy_single"})
        out[f"single_{L:.0f}"] = dict(d=ds, cur=[first_crossing(S, RES[("psy_single", d, L)]["fixed"]) for d in ds],
                                      down=[read_down(S, RES[("psy_single", d, L)]["fixed"]) for d in ds])
    films = {0.12: [RES[("psy_hex", q)] for q in range(36)]}
    films.update({T: [HEX[("psy_hexT", T, q)] for q in range(36)] for T in sorted({k[1] for k in HEX})})
    for T, cs in sorted(films.items()):
        cur = [first_crossing(S, c["fixed"]) for c in cs]; dn = [read_down(S, c["fixed"]) for c in cs]; bd = [first_crossing(S, c["ideal"]) for c in cs]
        out[f"hex{int(round(T * 100))}"] = dict(cur=float(np.mean(cur)), down=float(np.mean(dn)), p90_cur=float(np.percentile(cur, 90)),
                                                p90_down=float(np.percentile(dn, 90)), p90_bound=float(np.percentile(bd, 90)))
    hol = list(out["hol"].items())
    meas = np.array([d["meas"] for _, d in hol]); cur = np.array([d["cur"] for _, d in hol]); down = np.array([d["down"] for _, d in hol])
    hp = np.array([float(k.split("_")[1]) for k, _ in hol])
    out["hol_down_rms"] = _rms(down, meas); out["hol_down_rms_small"] = _rms(down, meas, hp <= 2.0)
    out["n_rule_diff"] = int(np.sum(np.abs(cur - down) > 0.02))
    both = (cur < HI - 1e-9) & (down < HI - 1e-9)
    out["both_unc"] = dict(n=int(both.sum()), rms_cur=_rms(cur[both], meas[both]), rms_down=_rms(down[both], meas[both]),
                           rms_cur_small=_rms(cur[both], meas[both], hp[both] <= 2), rms_down_small=_rms(down[both], meas[both], hp[both] <= 2))
    return out


def main():
    out = run(verbose=True); save_json("threshold_rule.json", out)
    for k in sorted(k for k in out if k.startswith("hex")):
        h = out[k]; print(f"{k}: p90 first-crossing {h['p90_cur']:.3f}, reading down {h['p90_down']:.3f}, ideal {h['p90_bound']:.3f}")
    print("both uncensored:", out["both_unc"])


if __name__ == "__main__":
    main()
