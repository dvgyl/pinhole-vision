"""Zone-ring films against the single-hole film, with every letter reading floored at its stripe limit.

The floor rule is in pinhole_vision/capping.py: a single round hole is floored at log10(30 / f_c) with
f_c = (d / lambda)(pi / 180); a ring cluster at the signed passband cutoff of one isolated, centred cluster, checked
gap-free. Never the PSF of several clusters and never the outer diameter.

Part 1 (first_reading) reads the stored zone_film.json under this rule. There the ring films kept the single-hole
spacing.

Part 2 (respaced) puts every ring film on a hexagonal lattice at s = 0.90 times its own sunlit pupil (Watson-Yellott,
1000 deg2, two eyes, 4000 cd/m2 times the open area), at -2, -3, -4 and -6 D, with the film's field propagated 15 mm
to the pupil. Each film is read at 36 pupil positions by the sharp-template and the bound reader. The baselines are
the single-hole design film (ripple_rule.json) and, at -4 and -6 D, the best capped single hole in sunlight (0.8 and
0.7 mm) at 0.90 times its own pupil. Gates (a) to (g), fixed before the run, decide if a ring film beats a baseline:

  (a) capped bound-reader p90 not worse by more than 0.03 logMAR; (b) the same for the sharp reader;
  (c) light (open-area fraction) at least 1.5 times; (d) share of positions with a second image above 25% rises by
  at most 10 points (6000 positions, the same cell positions for both films, so the rise has a paired standard error); (e) ripple not worse than the baseline or at most 10%, and minimum light at
  least 0.50 of one cluster; (f) clusters do not overlap: 2 R_out < s - bridge; (g) filter category 3 at the formula
  pupil (ISO 12312-1 luminous transmittance). The category at +0.5 and +1.2 mm of pupil is stored beside it.

Two checks of the floor are stored but do not decide: "position" raises the floor at each position to that of the
brightest cluster alone, clipped where it sits in the pupil (unsigned |MTF|); "isolated_hole" floors the single hole
at its own isolated cutoff in place of d / lambda. A ring win is a prediction of the capped model: no eye data exist
for zone rings.

"verdicts_uncapped" repeats every verdict with gates (a) and (b) read from the uncapped readers. Gates (c) to (g) do
not use a reader, so they keep their capped results.
"""
import json, os, platform
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
from pinhole_vision import Eye, lattice, sample_offsets, watson_yellott
from pinhole_vision import capping, zones
from pinhole_vision.film import CELL_AREA
from pinhole_vision.optics import LAM0_UM, POLY_L, POLY_W
from ._shared import RESULTS, cell_offsets, load_json, observer, save_json
from .zone_film import FILMS as STORED_FILMS, KIPP, NO_LIGHT, category, film as stored_film
from .zone_holes import SUN, VERTEX, read, single_film, version

NAME = "zone_film_capped"
SPACING = 0.90  # lattice spacing over the film's own sunlit pupil
NPOS = 36
NGHOST = 6000
ONE_RING = ((1, 0.4, "spokes"), (1, 0.5, "spokes"), (1, KIPP, "sieve"))
RINGS = {2.0: ((1, 0.4, "spokes"), (2, 0.4, "spokes")), 3.0: ONE_RING + ((2, 0.4, "spokes"),), 4.0: ONE_RING, 6.0: ONE_RING}
SUN_HOLE = {4.0: 0.8, 6.0: 0.7}  # best single hole in sunlight under the stripe floor
READERS = {"sharp": "fixed", "bound": "ideal"}
ACUITY_MARGIN = 0.03  # gates (a), (b): logMAR
LIGHT_GAIN = 1.5  # gate (c)
GHOST_SHARE = 0.25  # a second image counts above this share of the main image's light
GHOST_RISE = 0.10  # gate (d)
RIPPLE_MAX = 0.10  # gate (e)
MIN_LIGHT = 0.50  # gate (e), in units of one cluster's open area
CATEGORY = 3  # gate (g)
PUPIL_STEPS = (0.5, 1.2)  # mm added to the formula pupil, for the category beside gate (g)
JOB_TAG = 1  # raise when a change to job() changes what a job computes
SOURCES = ("pinhole_vision/capping.py", "studies/zone_film.py", "studies/zone_film_capped.py")


# ---------- films
def films():
    """Film keys (M, d, rings, half_width, support, spacing rule) in run order."""
    out = []
    for M, rings in RINGS.items():
        d = single_film(M)["d"]
        out.append((M, d, 0, 0.0, "none", "design"))
        if M in SUN_HOLE:
            out.append((M, SUN_HOLE[M], 0, 0.0, "none", "own"))
        out += [(M, d, n, w, s, "own") for n, w, s in rings]
    return out


def film_id(key):
    M, d, n, w, s, rule = key
    return f"M{M:g}_hole{d:g}_{rule}" if n == 0 else f"M{M:g}_r{n}_w{w:g}_{s}"


def own_pupil(area, ratio=SPACING):
    """Sunlit pupil p (mm) of a hexagonal film of clusters of open area `area` (mm2) at spacing ratio * p."""
    T = lambda p: area / (CELL_AREA["tri"] * (ratio * p) ** 2)
    return float(brentq(lambda p: watson_yellott(SUN * T(p), 1000) - p, 1.0, 9.0, xtol=1e-14, rtol=1e-15))


def build(key):
    """Cluster, hole centres, spacing, open-area fraction and sunlit pupil of one film."""
    M, d, n, w, s, rule = key
    z = zones.Zones.design(M, d, n, w, s if n else "none", vertex_mm=VERTEX)
    A = z.open_area()
    if rule == "design":
        sp = single_film(M)["s"]
        T = A / (CELL_AREA["tri"] * sp**2)
        p = float(watson_yellott(SUN * T, 1000))
    else:
        p = own_pupil(A)
        sp = SPACING * p
        T = A / (CELL_AREA["tri"] * sp**2)
    return z, lattice("tri", sp, extent=6 * sp + 6, seed=5), sp, T, p


# ---------- jobs
def job(a):
    kind = a[0]
    if kind == "first":  # isolated centred cluster of a stored zone_film film, at that film's pupil
        M, n, w, s = a[1:]
        z, _, _, _, p = stored_film(M, n, w, s)
        return a, capping.cluster_cutoff(Eye(M, p), z, SUN)._asdict()
    key = a[1]
    M = key[0]
    z, c, sp, T, p = build(key)
    if kind == "floor":
        return a, capping.cluster_cutoff(Eye(M, p), z, SUN)._asdict()
    if kind == "ghost":
        u = zones.uniformity(c, cell_offsets(sp, NGHOST, 2), p, z)
        return a, dict(ripple=u.ripple, minlight=u.minlight, ghost=u.ghost, main_share=u.main_share)
    if kind == "pos":
        off = sample_offsets("tri", sp, n=NPOS, seed=11)[a[2]]
        w8 = zones.light(c, off[None, :], p, z)[0]
        lit = w8.sum() >= NO_LIGHT * z.open_area()
        img = zones.retinal_image(Eye(M, p), c, z, off) if lit else None
        r = read(img, SUN)
        r["second_share"] = float(np.sort(w8)[-2] / z.open_area())
        if lit:
            cut, i = capping.brightest_cutoff(Eye(M, p), c, z, SUN, off)
            r["brightest"] = dict(cut._asdict(), index=i)
        return a, r
    raise ValueError(a)


def jobs():
    first = [("first", M, n, w, s) for M, ds in STORED_FILMS.items() for n, w, s in ds]
    out = first + [("floor", k) for k in films()] + [("ghost", k) for k in films()]
    return out + [("pos", k, q) for k in films() for q in range(NPOS)]


def ghost_flags(key):
    """Per-position flags of gate (d): the second-brightest cluster passes at least GHOST_SHARE of one cluster's light.

    The positions are those of the "ghost" job (cell_offsets seed 2, scaled to each film's own cell), so two films pair
    position by position.
    """
    z, c, sp, _, p = build(key)
    w = np.sort(zones.light(c, cell_offsets(sp, NGHOST, 2), p, z), 1)
    return w[:, -2] / z.open_area() >= GHOST_SHARE


def paired_rise(ring_flags, base_flags, limit=GHOST_RISE):
    """Rise of the double-image share and its paired standard error, with the independent-sample error beside it."""
    r, b = np.asarray(ring_flags, bool), np.asarray(base_flags, bool)
    n, diff = len(r), r.astype(float) - b
    se = float(diff.std(ddof=1) / np.sqrt(n))
    indep = float(np.sqrt((r.mean() * (1 - r.mean()) + b.mean() * (1 - b.mean())) / n))
    rise = float(diff.mean())
    return dict(rise=rise, se=se, margin_se=(limit - rise) / se if se > 0 else None, ring_only=int((r & ~b).sum()),
                single_only=int((~r & b).sum()), independent_se=indep, independent_margin_se=(limit - rise) / indep if indep > 0 else None)


def cache_version():
    return dict(version(("pinhole_vision/capping.py", "studies/zone_film.py")), job_tag=JOB_TAG)


def resumable_map(todo, processes):
    """Run job over todo with `processes` workers. Each finished item is appended to results/<NAME>.partial.jsonl.

    A rerun skips finished items. The first line holds the code version; a partial file of another version is discarded.
    With no partial file, the cells of a saved result of the same version are reused, so the summary can be rebuilt.
    """
    path = RESULTS / f"{NAME}.partial.jsonl"
    head = json.dumps(["version", cache_version()], sort_keys=True)
    done = {}
    if path.exists():
        lines = path.read_text().splitlines()
        if lines and lines[0] == head:
            for line in lines[1:]:
                try:
                    k, v = json.loads(line); done[k] = v
                except ValueError:
                    pass  # a line cut short by an interruption
    elif (RESULTS / f"{NAME}.json").exists():
        saved = load_json(f"{NAME}.json")
        if saved.get("cache_version") == cache_version():
            done = dict(saved["cells"])
    path.write_text(head + "\n" + "".join(json.dumps([k, v]) + "\n" for k, v in done.items()))
    rest = [a for a in todo if repr(a) not in done]
    print(f"{NAME}: {len(todo) - len(rest)} of {len(todo)} items from an earlier run", flush=True)
    if rest:
        with open(path, "a") as f, Pool(processes) as pool:
            for i, (a, v) in enumerate(pool.imap_unordered(job, rest, chunksize=1)):
                done[repr(a)] = v
                f.write(json.dumps([repr(a), v]) + "\n"); f.flush()
                if i % 20 == 0:
                    print(f"  {i + 1}/{len(rest)}", flush=True)
    return {repr(a): done[repr(a)] for a in todo}


# ---------- statistics
def stats(values):
    v = np.asarray(values, float)
    return dict(p90=float(np.percentile(v, 90)), mean=float(np.mean(v)))


def readings(pos, floor, position_floors=None):
    """p90 and mean of both readers, uncapped and capped at `floor` (or at the larger of floor and the position floor)."""
    out = {}
    for name, k in READERS.items():
        raw = [x[k] for x in pos]
        fl = [max(floor, f) for f in position_floors] if position_floors is not None else [floor] * len(raw)
        out[name] = dict(uncapped=stats(raw), capped=stats(np.maximum(raw, fl)))
    return out


# ---------- part 1: the stored zone_film.json under the rule
def first_reading(stored, cutoffs):
    """Capped readers of the stored films. cutoffs: {repr(("first", M, n, w, s)): Cutoff fields} for the films to read."""
    rows = []
    for row in stored["summary"]:
        M, n, w, s = row["M"], row["rings"], row["half_width"], row["support"]
        key = repr(("first", M, n, w, s))
        if key not in cutoffs:
            continue
        cut = capping.Cutoff(*(cutoffs[key][f] for f in capping.Cutoff._fields))
        d = stored["inputs"]["single_film"][str(M)]["d"]
        pos = [stored["cells"][repr(("pos", M, n, w, s, q))] for q in range(stored["inputs"]["positions"])]
        rule = capping.hole_floor(d) if n == 0 else cut.floor
        out = dict(M=M, rings=n, half_width=w, support=s, d=d, pupil=row["pupil"], spacing=row["spacing"], T=row["T"],
                   floor_rule="hole d/lambda" if n == 0 else "isolated cluster", floor_logmar=rule,
                   isolated=dict(cut._asdict(), gap_free=cut.gap_free, floor=cut.floor), readers=readings(pos, rule))
        if n == 0:
            out["hole_cutoff_cpd"] = capping.hole_cutoff_cpd(d)
            out["readers_isolated_floor"] = readings(pos, cut.floor)
        rows.append(out)
    return rows


# ---------- part 2: re-spaced films
def film_row(key, cells):
    M, d, n, w, s, rule = key
    z, _, sp, T, p = build(key)
    cut = capping.Cutoff(*(cells[repr(("floor", key))][f] for f in capping.Cutoff._fields))
    pos = [cells[repr(("pos", key, q))] for q in range(NPOS)]
    floor = capping.hole_floor(d) if n == 0 else cut.floor
    pfl = [capping.bar_floor(x["brightest"]["unsigned"]) if "brightest" in x else floor for x in pos]
    ratio = sp / p
    wider = {str(dp): dict(pupil=p + dp, T=z.open_area() / (CELL_AREA["tri"] * (ratio * (p + dp)) ** 2)) for dp in PUPIL_STEPS}
    for v in wider.values():
        v["category"] = category(v["T"])
    row = dict(id=film_id(key), M=M, d=d, rings=n, half_width=w, support=s, spacing_rule=rule, radii=z.rings, outer_radius=z.radius,
               open_area=z.open_area(), spacing=sp, pupil=p, s_over_p=ratio, T=T, category=category(T), wider_pupil=wider,
               floor_rule="hole d/lambda" if n == 0 else "isolated cluster", floor_logmar=floor,
               isolated=dict(cut._asdict(), gap_free=cut.gap_free, floor=cut.floor),
               readers=readings(pos, floor), readers_position_floor=readings(pos, floor, pfl),
               position_floor=dict(min=min(pfl), max=max(pfl), above_rule=int(sum(f > floor for f in pfl))),
               censored=int(sum(bool(x["censored"]) for x in pos)), ghost_36=float(np.mean([x["second_share"] >= GHOST_SHARE for x in pos])),
               uniformity=cells[repr(("ghost", key))])
    if n == 0:
        row["hole_cutoff_cpd"] = capping.hole_cutoff_cpd(d)
        row["readers_isolated_floor"] = readings(pos, cut.floor)
    return row


def acuity_gate(ring, base, reader, ring_readers="readers", base_readers="readers", kind="capped"):
    r, b = ring[ring_readers][reader][kind], base[base_readers][reader][kind]
    loss = r["p90"] - b["p90"]
    return dict(reader=reader, ring_p90=r["p90"], single_p90=b["p90"], loss_p90=loss, ring_mean=r["mean"], single_mean=b["mean"],
                loss_mean=r["mean"] - b["mean"], limit=ACUITY_MARGIN, passed=bool(loss <= ACUITY_MARGIN))


def gates(ring, base, bridge_mm, flags=None):
    """Gates (a) to (g) of one ring film against one single-hole film. loss > 0: the ring film reads worse.

    flags: (ring, single) per-position double-image flags; with them gate (d) also stores the paired standard error.
    """
    u, ub = ring["uniformity"], base["uniformity"]
    g = dict(a=acuity_gate(ring, base, "bound"), b=acuity_gate(ring, base, "sharp"))
    g["c"] = dict(ring_T=ring["T"], single_T=base["T"], ratio=ring["T"] / base["T"], limit=LIGHT_GAIN, passed=bool(ring["T"] / base["T"] >= LIGHT_GAIN))
    rise = u["ghost"] - ub["ghost"]
    g["d"] = dict(ring_share=u["ghost"], single_share=ub["ghost"], rise=rise, ring_share_36=ring["ghost_36"], single_share_36=base["ghost_36"],
                  limit=GHOST_RISE, passed=bool(rise <= GHOST_RISE))
    if flags is not None:
        g["d"]["paired"] = paired_rise(*flags)
    g["e"] = dict(ring_ripple=u["ripple"], single_ripple=ub["ripple"], ripple_limit=RIPPLE_MAX, ring_minlight=u["minlight"],
                  single_minlight=ub["minlight"], minlight_limit=MIN_LIGHT,
                  passed=bool((u["ripple"] <= ub["ripple"] or u["ripple"] <= RIPPLE_MAX) and u["minlight"] >= MIN_LIGHT))
    D = 2 * ring["outer_radius"]
    g["f"] = dict(outer_diameter=D, spacing=ring["spacing"], bridge_mm=bridge_mm, clearance=ring["spacing"] - bridge_mm - D,
                  passed=bool(D < ring["spacing"] - bridge_mm))
    g["g"] = dict(T=ring["T"], category=ring["category"], required=CATEGORY, wider_pupil=ring["wider_pupil"], passed=bool(ring["category"] == CATEGORY))
    failed = [k for k, v in g.items() if not v["passed"]]
    checks = {"position": dict(a=acuity_gate(ring, base, "bound", "readers_position_floor", "readers_position_floor"),
                               b=acuity_gate(ring, base, "sharp", "readers_position_floor", "readers_position_floor")),
              "isolated_hole": dict(a=acuity_gate(ring, base, "bound", "readers", "readers_isolated_floor"),
                                    b=acuity_gate(ring, base, "sharp", "readers", "readers_isolated_floor"))}
    for v in checks.values():
        v["changes_verdict"] = bool((v["a"]["passed"] and v["b"]["passed"]) != (g["a"]["passed"] and g["b"]["passed"]))
    return dict(gates=g, passed=not failed, failed=failed, floor_checks=checks)


def verdicts(rows, bridge_mm, flags=None):
    out = {}
    for M in RINGS:
        sel = {r["id"]: r for r in rows if r["M"] == M}
        bases = {"design": next(r for r in sel.values() if r["spacing_rule"] == "design")}
        if M in SUN_HOLE:
            bases["sun_hole"] = next(r for r in sel.values() if r["rings"] == 0 and r["spacing_rule"] == "own")
        rings = [r for r in sel.values() if r["rings"]]
        v = {}
        for name, base in bases.items():
            per = {r["id"]: gates(r, base, bridge_mm, None if flags is None else (flags[r["id"]], flags[base["id"]])) for r in rings}
            v[name] = dict(baseline=base["id"], films=per, passing=[k for k, x in per.items() if x["passed"]],
                           ring_beats_single=any(x["passed"] for x in per.values()))
        out[f"{M:g}"] = v
    return out


def uncapped_verdicts(rows, capped):
    """The capped verdicts with gates (a) and (b) read from the uncapped readers; gates (c) to (g) keep their stored results."""
    films = {r["id"]: r for r in rows}
    out = {}
    for M, v in capped.items():
        out[M] = {}
        for name, x in v.items():
            base, per = films[x["baseline"]], {}
            for fid, f in x["films"].items():
                g = dict(a=acuity_gate(films[fid], base, "bound", kind="uncapped"), b=acuity_gate(films[fid], base, "sharp", kind="uncapped"))
                failed = [k for k in "abcdefg" if not (g[k] if k in g else f["gates"][k])["passed"]]
                per[fid] = dict(gates=g, other_gates_from="verdicts", passed=not failed, failed=failed)
            out[M][name] = dict(baseline=x["baseline"], films=per, passing=[k for k, y in per.items() if y["passed"]],
                                ring_beats_single=any(y["passed"] for y in per.values()))
    return out


def run():
    ver = version(SOURCES)
    cells = resumable_map(jobs(), int(os.environ.get("ZONE_PROCESSES", 2)))
    stored = load_json("zone_film.json")
    rows = [film_row(k, cells) for k in films()]
    flags = {film_id(k): ghost_flags(k) for k in films()}
    for r in rows:  # the flags repeat the stored "ghost" job exactly
        assert float(np.mean(flags[r["id"]])) == r["uniformity"]["ghost"], r["id"]
    bridge_mm = zones.Zones(1.0).bridge_mm
    obs = observer()
    capped = verdicts(rows, bridge_mm, flags)
    return dict(about=__doc__.split("\n")[0], version=ver, cache_version=cache_version(), python=platform.python_version(), numpy=np.__version__,
                inputs=dict(luminance=SUN, spacing_over_pupil=SPACING, positions=NPOS, ghost_positions=NGHOST, rings={f"{M:g}": [list(r) for r in v] for M, v in RINGS.items()},
                            sun_hole={f"{M:g}": d for M, d in SUN_HOLE.items()}, single_film={f"{M:g}": single_film(M) for M in RINGS},
                            lattice="tri, extent 6 s + 6, seed 5", offsets="sample_offsets('tri', s, n=36, seed=11)", ghost_offsets="cell_offsets(s, 6000, 2)",
                            bridge_mm=bridge_mm, spokes=zones.Zones(1.0).spokes, zone_film_version=stored["version"],
                            gates=dict(acuity_margin=ACUITY_MARGIN, light_gain=LIGHT_GAIN, ghost_share=GHOST_SHARE, ghost_rise=GHOST_RISE, ripple_max=RIPPLE_MAX,
                                       min_light=MIN_LIGHT, category=CATEGORY, pupil_steps=PUPIL_STEPS),
                            floor=dict(bar_cpd_arcmin=capping.BAR_CPD_ARCMIN, gap_tolerance=capping.GAP_TOL, wavelength_um=LAM0_UM)),
                eye=dict(vertex_mm=VERTEX, sce_rho=Eye(0, 1).sce_rho, wavelengths_um=POLY_L, weights=POLY_W, design_wavelength_um=LAM0_UM,
                         pupil="Watson-Yellott, 1000 deg2, two eyes, age 25, at 4000 cd/m2 times the film's open-area fraction"),
                observer=dict(kappa=obs.kappa, canvas=obs.settings.canvas, nmc=obs.settings.nmc),
                first_reading=first_reading(stored, {k: v for k, v in cells.items() if k.startswith("('first'")}),
                respaced=dict(films={r["id"]: r for r in rows}, verdicts=capped, verdicts_uncapped=uncapped_verdicts(rows, capped)), cells=cells)


def main():
    out = run()
    save_json(f"{NAME}.json", out)
    (RESULTS / f"{NAME}.partial.jsonl").unlink(missing_ok=True)
    for r in out["first_reading"]:
        print("first M=%g rings=%d w=%g %-6s floor %+.3f  p90 sharp %+.3f bound %+.3f" % (
            r["M"], r["rings"], r["half_width"], r["support"], r["floor_logmar"], r["readers"]["sharp"]["capped"]["p90"], r["readers"]["bound"]["capped"]["p90"]))
    for r in out["respaced"]["films"].values():
        print("%-22s s %.3f p %.3f T %.3f cat %s floor %+.3f gap-free %s  p90 sharp %+.3f bound %+.3f  ghost %.3f ripple %.3f minlight %.3f" % (
            r["id"], r["spacing"], r["pupil"], r["T"], r["category"], r["floor_logmar"], r["isolated"]["gap_free"],
            r["readers"]["sharp"]["capped"]["p90"], r["readers"]["bound"]["capped"]["p90"], r["uniformity"]["ghost"], r["uniformity"]["ripple"], r["uniformity"]["minlight"]))
    for M, v in out["respaced"]["verdicts"].items():
        for base, x in v.items():
            print(f"-{M} D vs {x['baseline']}: passing {x['passing']}; failed", {k: f["failed"] for k, f in x["films"].items()})
    for M, v in out["respaced"]["verdicts_uncapped"].items():
        for base, x in v.items():
            print(f"uncapped -{M} D vs {x['baseline']}: passing {x['passing']}; failed",
                  {k: (f["failed"], round(f["gates"]["a"]["loss_p90"], 4)) for k, f in x["films"].items()})


if __name__ == "__main__":
    main()
