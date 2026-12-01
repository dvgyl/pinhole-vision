"""Does the film ranking depend on the cost of double images?

Each stored film position (-2 D, sunlight, 36 pupil positions) is read by the sharp reader twice: as modelled, where
every hole in the pupil adds an image, and with no cost for double images, where only the brightest hole stays open.

Claim P-E: the hexagonal film at 12% open area stays the best film in both cases. It fails if, with no double-image
cost, another film has both a better 90th-percentile acuity and a smaller brightness variation (ripple).

A position whose other holes all miss the pupil has the same pupil function with one hole open, so its stored value is
reused. Every other position is computed again with only its brightest hole.
"""
import sys
import numpy as np
from pinhole_vision import Eye, first_crossing, lattice, retinal_image, sample_offsets, spacing, uniformity, watson_yellott, weights
from pinhole_vision.optics import LAM0_UM, POLY_L, STANDARD_GRID
from ._shared import TRAY, load_json, load_keyed, observer
from .floor_scale import finish, meta, resumable_map, stripe_floor

M, L, D = 2.0, 4000.0, 0.9  # myopia (D), luminance (cd/m2) and hole diameter (mm) of the stored films
FILMS = [("tri", T) for T in (0.08, 0.10, 0.12, 0.14, 0.18)] + [(lat, T) for lat in ("square", "random") for T in (0.08, 0.12, 0.18)]
DESIGN = ("tri", 0.12)
N_RIPPLE, SEED_RIPPLE = 20000, 2
COMMERCIAL_T = float(np.pi * D**2 / 4 / 9.0)  # 0.9 mm holes, one per 9 mm^2; unit cell 3 mm x 6 mm
REACH = STANDARD_GRID.dx * max(POLY_L) / LAM0_UM  # widest soft edge (mm) of a hole or the iris on the pupil grid


def name(lat, T):
    return f"{lat}_{round(T * 100)}"


def geometry(lat, T):
    """Spacing, sunlit pupil, hole centres and the 36 pupil positions of a stored film (as in acuity_grid)."""
    s = spacing(lat, T, D); p = watson_yellott(L * T, 1000)
    return s, p, lattice(lat, s, extent=6 * s + 6, seed=5), sample_offsets(lat, s, n=36, seed=11)


def position(lat, T, q):
    """Light per hole at position q, the brightest hole, and whether any other hole reaches the pupil function."""
    s, p, c, offs = geometry(lat, T)
    off = offs[q]
    w = weights(c, off[None, :], p, D)[0]
    k = int(np.argmax(w))
    dist = np.hypot(*(c - off).T)
    others = np.delete(dist, k) < p / 2 + D / 2 + REACH
    return dict(p=p, c=c, off=off, w=w, k=k, empty=bool(w.sum() < 0.02 * np.pi * D * D / 4), alone=not others.any())


def with_ghosts(lat, T):
    """Sharp-reader thresholds of the 36 positions as modelled, from the stored grids."""
    if (lat, T) in (("tri", 0.10), ("tri", 0.14)):
        sizes = observer().settings.sizes; H = load_keyed("robustness_hex.json")
        return [float(first_crossing(sizes, H[("psy_hexT", T, q)]["fixed"])) for q in range(36)]
    R = load_keyed("acuity_grid.json")
    return [float(R[("array", T, lat, q)][0]) for q in range(36)]


def job(a):
    lat, T, q = a
    g = position(lat, T, q)
    img = retinal_image(Eye(M, g["p"]), g["c"][g["k"]:g["k"] + 1], D, g["off"])
    obs = observer(); curve = obs.curve(img, L)
    return a, [float(first_crossing(obs.settings.sizes, curve)), [float(x) for x in curve]]


def compute():
    """Per-position thresholds of every film, as modelled and with only the brightest hole."""
    hi = observer().settings.hi
    raw, todo = {}, []
    for lat, T in FILMS:
        mod = with_ghosts(lat, T); free, how, share = [], [], []
        for q in range(36):
            g = position(lat, T, q)
            share.append(float(g["w"].max() / g["w"].sum()) if not g["empty"] else 0.0)
            if g["empty"]:
                free.append(hi); how.append("empty")
            elif g["alone"]:
                free.append(mod[q]); how.append("reused")
            else:
                free.append(None); how.append("computed"); todo.append((lat, T, q))
        raw[name(lat, T)] = dict(lattice=lat, T=T, modelled=mod, ghost_free=free, how=how, main_share=share, curves={})
    done = resumable_map("ghost_free_case", job, todo)
    for lat, T, q in todo:
        v, curve = done[repr((lat, T, q))]
        r = raw[name(lat, T)]; r["ghost_free"][q] = v; r["curves"][str(q)] = curve
    return raw


def ripples():
    """Brightness statistics of every film and of the commercial glasses, over uniformly sampled pupil positions."""
    out = {}
    for lat, T in FILMS:
        s, p, c, _ = geometry(lat, T)
        with np.errstate(invalid="ignore"):  # random films have positions with no light, where the main share is undefined
            u = uniformity(c, sample_offsets(lat, s, n=N_RIPPLE, seed=SEED_RIPPLE), p, D)
        out[name(lat, T)] = dict(spacing=float(s), pupil=float(p), sp=float(s / p), ripple=u.ripple, minlight=u.minlight, ghost=u.ghost)
    p = watson_yellott(L * COMMERCIAL_T, 1000)
    offs = np.random.default_rng(SEED_RIPPLE).uniform(0, 1, (N_RIPPLE, 2)) * np.array([3.0, 6.0])
    u = uniformity(TRAY, offs, p, D)
    out["commercial"] = dict(T=COMMERCIAL_T, spacing=3.0, pupil=float(p), ripple=u.ripple, minlight=u.minlight, ghost=u.ghost)
    return out


def stats(v, hi):
    v = np.asarray(v, float); fl = stripe_floor(D)
    return dict(mean=float(v.mean()), p90=float(np.percentile(v, 90)), p90_capped=float(np.percentile(np.maximum(v, fl), 90)),
                censored=int(np.sum(v >= hi - 1e-9)))


def summarize(raw, rip, hi):
    """Rank the films under both scorings and evaluate claim P-E."""
    films = {}
    for lat, T in FILMS:
        n = name(lat, T); r = raw[n]
        films[n] = dict(lattice=lat, T=T, **rip[n], modelled=stats(r["modelled"], hi), ghost_free=stats(r["ghost_free"], hi),
                        positions=dict(computed=r["how"].count("computed"), reused=r["how"].count("reused"), empty=r["how"].count("empty")))
    ref = name(*DESIGN); out = {}
    for scoring in ("modelled", "ghost_free"):
        key = lambda n: films[n][scoring]["p90"]
        better = lambda a, b: key(a) < key(b) and films[a]["ripple"] < films[b]["ripple"]
        dominating = [n for n in films if better(n, ref)]
        front = [n for n in films if not any(better(m, n) for m in films)]
        best = min(films, key=key)
        by_T = {f"{round(T * 100)}": sorted((n for n in films if films[n]["T"] == T), key=key) for T in (0.08, 0.12, 0.18)}
        out[scoring] = dict(best_p90=dict(film=best, p90=key(best), ripple=films[best]["ripple"]),
                            least_ripple=min(films, key=lambda n: films[n]["ripple"]), design=dict(film=ref, p90=key(ref), ripple=films[ref]["ripple"]),
                            dominating_design=dominating, pareto_front=sorted(front, key=key), lattice_order_by_T=by_T)
    passed = not out["ghost_free"]["dominating_design"]
    return dict(films=films, ranking=out, commercial=rip["commercial"],
                test=dict(design=ref, rule="no film has both a better p90 (sharp reader, uncapped) and a smaller ripple with no double-image cost",
                          passed=passed, decided_by_ripple=all(films[n]["ripple"] > films[ref]["ripple"] for n in films if n != ref)))


def run():
    raw = compute(); rip = ripples(); obs = observer()
    return dict(meta=meta("ghost_free_case", "optics", "film", "observer"),
                inputs=dict(M=M, luminance=L, d=D, kappa=obs.kappa, positions=36, ripple_positions=N_RIPPLE, pupil="Watson-Yellott at L T, 1000 deg2",
                            reads=["acuity_grid.json", "robustness_hex.json"], floor=stripe_floor(D)),
                summary=summarize(raw, rip, obs.settings.hi), raw=raw)


def resummarize():
    """Rebuild the summary from the stored raw values, without the slow part."""
    out = load_json("ghost_free_case.json")
    out["meta"] = meta("ghost_free_case", "optics", "film", "observer")
    out["summary"] = summarize(out["raw"], ripples(), observer().settings.hi)
    return out


def main(summary_only=False):
    out = resummarize() if summary_only else run(); finish("ghost_free_case", out)
    s = out["summary"]
    for n, f in s["films"].items():
        print(f"{n:10s} ripple {f['ripple']:.3f}  p90 modelled {f['modelled']['p90']:+.3f}  ghost-free {f['ghost_free']['p90']:+.3f}  {f['positions']}")
    for k, r in s["ranking"].items():
        print(k, "best p90", r["best_p90"], "front", r["pareto_front"], "dominating design", r["dominating_design"])
    print("commercial ripple %.3f" % s["commercial"]["ripple"], "P-E:", "PASS" if s["test"]["passed"] else "FAIL", "decided by ripple:", s["test"]["decided_by_ripple"])


if __name__ == "__main__":
    main(summary_only="--summary" in sys.argv)
