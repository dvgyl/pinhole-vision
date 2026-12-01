"""Zone-ring films and their single-hole films when the eye's focus error differs from the film's prescription.

The films are the re-spaced films of zone_film_capped.json: M4_r1_w0.4_spokes, M6_r1_w0.4_spokes, M6_r1_w0.5_spokes
and the single-hole design films of -4 and -6 D. The film stays as built. Only the eye changes: the PSF uses
Eye(M + dM, p), where M is the film's prescription and dM the extra defocus.

Sign of dM: the code writes myopia as a positive M (the image lies in front of the retina). dM > 0 makes the eye more
myopic than the film (a prescription that is too weak). dM < 0 makes it less myopic: a prescription that is too
strong, or an object at distance u with dM = -1/u. Example: the -6 D eye that reads at 50 cm (dM = -2.0 D) sees
through its -6 D film as a -4 D eye. The model adds dM at the pupil and lights the film with a plane wave, so it
ignores the 3% larger shadow of the film that a 50 cm source gives over 15 mm. A myope does not accommodate for objects
beyond the far point, and these objects are all beyond it.

The pupil stays the film's sunlit pupil (light, not defocus, sets it), and the geometric gates (c) to (g) of
zone_film_capped do not change with defocus, so they are not run again. At each dM, each film is read at the same 36
pupil positions by the sharp-template and the bound reader, uncapped and capped at the floor of zone_film_capped (a
ring: the signed cutoff of one isolated centred cluster at this dM; a hole: d / lambda). The signed and unsigned
cutoffs and gap_free of the isolated cluster are stored, and the light that reaches the retina.

A ring keeps its claim at dM when gates (a) and (b) hold against the single-hole design film at the same dM and its
isolated cluster is gap-free. The window is the run of dM values around 0 where the claim holds; -2.0 D is reported
alone. Rules fixed before the run: lost at +-0.25 D: "exact" (the ring needs an exact prescription and a fixed object
distance); kept at +-0.25 D but lost by +-1.0 D: "window" (state the window); kept to +-1.0 D: "robust". The capped
readers decide. The uncapped window, and the window where both readers keep the claim, are stored beside it.
"""
import json, os, platform
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
from pinhole_vision import Eye, sample_offsets, capping, zones
from pinhole_vision.optics import LAM0_UM, POLY_L, POLY_W
from ._shared import RESULTS, load_json, observer, save_json
from . import zone_film_capped as Z
from .zone_film import NO_LIGHT
from .zone_holes import SUN, VERTEX, read, single_film, version

NAME = "zone_defocus"
RINGS = {4.0: ((1, 0.4, "spokes"),), 6.0: ((1, 0.4, "spokes"), (1, 0.5, "spokes"))}
EXTRA = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)  # extra defocus dM (D), sign as in the docstring
STEPS = (0.25, 0.5, 1.0)  # the symmetric steps of the window rule
NEAR = -2.0  # an object at 50 cm, reported alone
NPOS = Z.NPOS
JOB_TAG = 1  # raise when a change to job() changes what a job computes
SOURCES = ("pinhole_vision/capping.py", "studies/zone_film.py", "studies/zone_film_capped.py", "studies/zone_defocus.py")


# ---------- films
def films():
    """Film keys of zone_film_capped, in run order: per prescription, the single-hole design film, then the rings."""
    out = []
    for M, rings in RINGS.items():
        d = single_film(M)["d"]
        out += [(M, d, 0, 0.0, "none", "design")] + [(M, d, n, w, s, "own") for n, w, s in rings]
    return out


@lru_cache(maxsize=None)
def build(key):
    return Z.build(key)


def eye(key, dM):
    """The eye behind the film at extra defocus dM: the film's prescription plus dM, at the film's sunlit pupil."""
    return Eye(key[0] + dM, build(key)[4])


def object_distance_m(dM):
    """Distance (m) of an object that gives the extra defocus dM < 0; None for dM >= 0."""
    return -1.0 / dM if dM < 0 else None


# ---------- jobs
def job(a):
    kind, key, dM = a[:3]
    z, c, sp, _, p = build(key)
    if kind == "floor":
        return a, capping.cluster_cutoff(eye(key, dM), z, SUN)._asdict()
    if kind == "pos":
        off = sample_offsets("tri", sp, n=NPOS, seed=11)[a[3]]
        w8 = zones.light(c, off[None, :], p, z)[0]
        img = zones.retinal_image(eye(key, dM), c, z, off) if w8.sum() >= NO_LIGHT * z.open_area() else None
        return a, read(img, SUN)
    raise ValueError(a)


def jobs():
    out = [("floor", k, dM) for k in films() for dM in EXTRA]
    return out + [("pos", k, dM, q) for dM in EXTRA for k in films() for q in range(NPOS)]


def cache_version():
    return dict(version(("pinhole_vision/capping.py", "studies/zone_film.py", "studies/zone_film_capped.py")), job_tag=JOB_TAG)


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


# ---------- summary
def film_row(key, dM, cells):
    """Readers, floor, cutoffs and light of one film at one dM."""
    M, d, n, w, s, rule = key
    _, _, sp, T, p = build(key)
    cut = capping.Cutoff(*(cells[repr(("floor", key, dM))][f] for f in capping.Cutoff._fields))
    pos = [cells[repr(("pos", key, dM, q))] for q in range(NPOS)]
    floor = capping.hole_floor(d) if n == 0 else cut.floor
    lit = [x["throughput"] for x in pos if not x["censored"]]
    return dict(id=Z.film_id(key), M=M, extra_D=dM, eye_M=M + dM, d=d, rings=n, half_width=w, support=s, spacing=sp, pupil=p, T=T,
                floor_rule="hole d/lambda" if n == 0 else "isolated cluster", floor_logmar=floor,
                isolated=dict(cut._asdict(), gap_free=cut.gap_free, floor=cut.floor), readers=Z.readings(pos, floor),
                light=dict(T=T, throughput_mean_mm2=float(np.mean(lit)), lit_positions=len(lit)),
                censored=int(sum(bool(x["censored"]) for x in pos)))


def claim(ring, base, kind):
    """Gates (a) and (b) against the single-hole film at the same dM, with the readers of `kind`, and gap_free of the ring."""
    a = Z.acuity_gate(ring, base, "bound", kind=kind)
    b = Z.acuity_gate(ring, base, "sharp", kind=kind)
    gf = ring["isolated"]["gap_free"]
    failed = [k for k, ok in (("a", a["passed"]), ("b", b["passed"]), ("gap_free", gf)) if not ok]
    return dict(a=a, b=b, gap_free=gf, failed=failed, kept=not failed)


def window(kept):
    """Window of dM around 0 where the claim holds, from {dM: kept}, and the rule class.

    lo and hi are the outermost kept steps reached from 0 without a loss; None when the claim fails at 0.
    """
    def side(sign):
        edge, lost = 0.0, None
        for x in STEPS:
            if not kept[sign * x]:
                lost = sign * x
                break
            edge = sign * x
        return edge, lost
    if not kept[0.0]:
        return dict(lo=None, hi=None, lost_below=0.0, lost_above=0.0, rule="fails_at_zero", near_object=kept[NEAR], near_object_m=None)
    (lo, lost_lo), (hi, lost_hi) = side(-1), side(1)
    rule = "exact" if min(-lo, hi) < STEPS[0] else ("robust" if min(-lo, hi) >= STEPS[-1] else "window")
    return dict(lo=lo, hi=hi, lost_below=lost_lo, lost_above=lost_hi, rule=rule, near_object=kept[NEAR], near_object_m=object_distance_m(lo))


def verdicts(rows):
    """Per ring film: the claim at every dM, capped and uncapped, and the windows."""
    out = {}
    for M, rings in RINGS.items():
        base_id = Z.film_id((M, single_film(M)["d"], 0, 0.0, "none", "design"))
        for n, w, s in rings:
            fid = Z.film_id((M, single_film(M)["d"], n, w, s, "own"))
            per = {f"{dM:g}": {kind: claim(rows[fid][dM], rows[base_id][dM], kind) for kind in ("capped", "uncapped")} for dM in EXTRA}
            win = {kind: window({dM: per[f"{dM:g}"][kind]["kept"] for dM in EXTRA}) for kind in ("capped", "uncapped")}
            win["both"] = window({dM: per[f"{dM:g}"]["capped"]["kept"] and per[f"{dM:g}"]["uncapped"]["kept"] for dM in EXTRA})
            out[fid] = dict(baseline=base_id, by_extra_D=per, window=win, rule=win["capped"]["rule"])
    return out


def zero_check(cells, stored):
    """The readings and floors at dM = 0 against the cells of zone_film_capped.json: the same jobs, so equal bit for bit."""
    bad = []
    for k in films():
        if cells[repr(("floor", k, 0.0))] != stored[repr(("floor", k))]:
            bad.append(("floor", Z.film_id(k)))
        for q in range(NPOS):
            new, old = cells[repr(("pos", k, 0.0, q))], stored[repr(("pos", k, q))]
            if {f: old[f] for f in new} != new:
                bad.append(("pos", Z.film_id(k), q))
    return dict(equal=not bad, differences=bad)


def run():
    ver = version(SOURCES)
    cells = resumable_map(jobs(), int(os.environ.get("ZONE_PROCESSES", 2)))
    stored = load_json("zone_film_capped.json")
    rows = {}
    for k in films():
        rows[Z.film_id(k)] = {dM: film_row(k, dM, cells) for dM in EXTRA}
    zero = zero_check(cells, stored["cells"])
    assert zero["equal"], zero["differences"][:5]
    obs = observer()
    return dict(about=__doc__.split("\n")[0], version=ver, cache_version=cache_version(), python=platform.python_version(), numpy=np.__version__,
                inputs=dict(luminance=SUN, extra_D=EXTRA, window_steps=STEPS, near_object_D=NEAR, positions=NPOS,
                            rings={f"{M:g}": [list(r) for r in v] for M, v in RINGS.items()}, single_film={f"{M:g}": single_film(M) for M in RINGS},
                            spacing_over_pupil=Z.SPACING, offsets="sample_offsets('tri', s, n=36, seed=11)", lattice="tri, extent 6 s + 6, seed 5",
                            acuity_margin=Z.ACUITY_MARGIN, zone_film_capped_version=stored["version"],
                            sign="eye focus error = M + extra_D with myopia positive; extra_D = -1/u for an object at u metres",
                            floor=dict(bar_cpd_arcmin=capping.BAR_CPD_ARCMIN, gap_tolerance=capping.GAP_TOL, wavelength_um=LAM0_UM)),
                eye=dict(vertex_mm=VERTEX, sce_rho=Eye(0, 1).sce_rho, wavelengths_um=POLY_L, weights=POLY_W, design_wavelength_um=LAM0_UM,
                         pupil="the film's sunlit pupil of zone_film_capped (Watson-Yellott, 1000 deg2, two eyes, age 25, 4000 cd/m2 times T); it does not change with defocus"),
                observer=dict(kappa=obs.kappa, canvas=obs.settings.canvas, nmc=obs.settings.nmc),
                zero_matches_stored=zero,
                films={fid: {f"{dM:g}": r for dM, r in v.items()} for fid, v in rows.items()},
                verdicts=verdicts(rows), cells=cells)


def main():
    out = run()
    save_json(f"{NAME}.json", out)
    (RESULTS / f"{NAME}.partial.jsonl").unlink(missing_ok=True)
    for fid, v in out["films"].items():
        for x, r in v.items():
            print("%-20s dM %+5s  floor %+.3f gap-free %-5s signed %5.1f unsigned %5.1f  p90 bound %+.3f/%+.3f sharp %+.3f/%+.3f (capped/uncapped)" % (
                fid, x, r["floor_logmar"], r["isolated"]["gap_free"], r["isolated"]["signed"], r["isolated"]["unsigned"],
                r["readers"]["bound"]["capped"]["p90"], r["readers"]["bound"]["uncapped"]["p90"],
                r["readers"]["sharp"]["capped"]["p90"], r["readers"]["sharp"]["uncapped"]["p90"]))
    for fid, v in out["verdicts"].items():
        for kind in ("capped", "uncapped", "both"):
            print(f"{fid} {kind}: window {v['window'][kind]}" + ("" if kind == "both" else "; failed %s" % {x: c[kind]["failed"] for x, c in v["by_extra_D"].items() if c[kind]["failed"]}))


if __name__ == "__main__":
    main()
