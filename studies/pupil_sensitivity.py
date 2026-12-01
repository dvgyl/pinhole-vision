"""How the darkness rule depends on the sunlit pupil.

The darkness rule (ripple_rule) picks, for each prescription's best hole, the open area that makes sunlit brightness
most even while fewer than half of the pupil positions see a double image. Its only input from the eye is the sunlit
pupil, from the Watson-Yellott formula. The rule always lands near spacing = 0.9 x sunlit pupil, and at a fixed ratio of
spacing to pupil the open area falls as 1/p^2. So the spacing rule is robust, but the sunglass category depends on the
pupil. This study reruns the rule with the pupil 0.3 mm narrower and 0.3 mm wider than the formula.
"""
import numpy as np
from pinhole_vision import lattice, spacing, uniformity, watson_yellott
from ._shared import cell_offsets, load_json, save_json
from .floor_scale import meta

SHIFTS = (-0.3, 0.0, 0.3)  # mm added to the Watson-Yellott sunlit pupil
CATEGORIES = ((0.80, 0), (0.43, 1), (0.18, 2), (0.08, 3), (0.03, 4))  # ISO 12312-1: category k when transmission is over the bound
IN_USE = dict(M=2.0, T=0.12)  # the -2 D film in use, next to the rule's optimum


def category(T):
    """Sunglass category of a luminous transmission T; None below 3%."""
    return next((k for lo, k in CATEGORIES if T > lo), None)


def metrics(d, T, shift, n=6000, seed=2):
    """ripple_rule.metrics with the pupil moved by `shift` mm."""
    s = spacing("tri", T, d); p = watson_yellott(4000 * T, 1000) + shift
    u = uniformity(lattice("tri", s, extent=3 * s + p + 2, seed=5), cell_offsets(s, n, seed), p, d)
    return dict(T=float(T), s=float(s), p=float(p), sp=float(s / p), ripple=u.ripple, minlight=u.minlight, ghost=u.ghost)


def rule(d, shift):
    """The ripple rule on ripple_rule's grid of open areas, with a moved pupil."""
    Ts = np.linspace(0.9069 * (d / (1.2 * 3.0)) ** 2, 0.9069 * (d / (0.72 * 2.6)) ** 2, 41)
    rows = [metrics(d, T, shift) for T in Ts]
    ok = [k for k, r in enumerate(rows) if r["ghost"] < 0.5]
    k = min(ok, key=lambda k: rows[k]["ripple"])
    return dict(**rows[k], category=category(rows[k]["T"]), at_grid_edge=k in (0, len(Ts) - 1))


def run():
    rip = load_json("ripple_rule.json")
    out = {}
    for key, r in rip.items():
        d = r["d"]
        out[key] = dict(d=d, **{f"{sh:+.1f}": rule(d, sh) for sh in SHIFTS})
    sp = [out[k]["+0.0"]["sp"] for k in out]
    m = out[f"{IN_USE['M']}"]
    s_use = float(spacing("tri", IN_USE["T"], m["d"]))
    in_use = dict(T=IN_USE["T"], s=s_use, p=float(watson_yellott(4000 * IN_USE["T"], 1000)), category=category(IN_USE["T"]),
                  rule_T=m["+0.0"]["T"], rule_s=m["+0.0"]["s"], rule_sp=m["+0.0"]["sp"])
    in_use["sp"] = in_use["s"] / in_use["p"]
    return dict(meta=meta("pupil_sensitivity", "film"),
                inputs=dict(shifts_mm=list(SHIFTS), luminance=4000.0, pupil="Watson-Yellott, 1000 deg2, both eyes, age 25", lattice="tri",
                            positions=6000, categories="ISO 12312-1: 0 over 80%, 1 over 43%, 2 over 18%, 3 over 8%, 4 over 3%", reads=["ripple_rule.json"]),
                prescriptions=out, sp_range=[min(sp), max(sp)], in_use=in_use)


def main():
    out = run(); save_json("pupil_sensitivity.json", out)
    for k, r in out["prescriptions"].items():
        print(f"-{float(k):g} D, d {r['d']}: " + "  ".join(f"p{sh}: T {r[sh]['T']:.4f} cat {r[sh]['category']} s/p {r[sh]['sp']:.3f}" for sh in ("-0.3", "+0.0", "+0.3")))
    print("s/p range at the formula pupil: %.4f to %.4f" % tuple(out["sp_range"]), "; in use:", out["in_use"])


if __name__ == "__main__":
    main()
