"""Films of two-zone holes for strong short sight, against the single-hole film (claim P-D).

For M = 4 and 6 D every hole of the single-hole film (ripple_rule.json) gets one ring on the next Fresnel zone, held
by spokes or made of sieve holes. The lattice spacing stays the same, so the film passes more light and the sunlit
pupil (Watson-Yellott) gets smaller. Each film is read at the 36 pupil positions of the stored film cells, with the
field propagated 15 mm from the film to the pupil. The -2 D film with one or two rings per hole is the film-level
test of claim P-C: here the neighbouring holes enter the pupil, as they do on a real film.

The sieve with half-width 0.765 pi has holes 1.53 zone widths wide, the size that sends the most light from one
hole into the focus (Kipp et al., Nature 414, 184, 2001).
"""
import os, platform
import numpy as np
from pinhole_vision import Eye, lattice, sample_offsets, uniformity, watson_yellott
from pinhole_vision import zones
from pinhole_vision.film import CELL_AREA
from pinhole_vision.optics import LAM0_UM, POLY_L, POLY_W
from ._shared import PROCESSES, cell_offsets, observer, save_json
from .zone_holes import PC_MARGIN, READERS, SUN, VERTEX, floor_logmar, fresnel_number, read, run_jobs, single_film, version

KIPP = 1.53 / 2
STRONG = ((0, 0.0, "none"), (1, 0.4, "spokes"), (1, 0.5, "spokes"), (1, KIPP, "sieve"))
FILMS = {4.0: STRONG, 6.0: STRONG, 2.0: ((0, 0.0, "none"), (1, 0.4, "spokes"), (2, 0.4, "spokes"))}
NPOS = 36
NGHOST = 6000
LIGHT_GAIN = 1.7  # P-D: the ring film must pass at least this much more light
GHOST_RISE = 0.10  # P-D: the share of double-image positions may rise by at most this
NO_LIGHT = 0.02  # a position whose clusters pass less than this share of one cluster is read as blank (as acuity_grid.hex_film_image)
CATEGORIES = ((0.80, 0), (0.43, 1), (0.18, 2), (0.08, 3), (0.03, 4))  # sunglass filter categories by luminous transmittance (ISO 12312-1)
SOURCES = ("studies/zone_film.py",)


def category(T):
    return next((c for lo, c in CATEGORIES if T > lo), None)


def film(M, n, w, s):
    """Cluster, hole centres, spacing, open-area fraction and sunlit pupil of one film."""
    f = single_film(M)
    z = zones.Zones.design(M, f["d"], n, w, s if n else "none", vertex_mm=VERTEX)
    T = z.open_area() / (CELL_AREA["tri"] * f["s"] ** 2)
    return z, lattice("tri", f["s"], extent=6 * f["s"] + 6, seed=5), f["s"], T, float(watson_yellott(SUN * T, 1000))


def job(a):
    kind, M, n, w, s = a[:5]
    z, c, sp, T, p = film(M, n, w, s)
    if kind == "ghost":
        u = zones.uniformity(c, cell_offsets(sp, NGHOST, 2), p, z)
        out = dict(ripple=u.ripple, minlight=u.minlight, ghost=u.ghost, main_share=u.main_share)
        if n == 0:  # the library's own statistic for equal holes, as a cross-check of zones.light
            lib = uniformity(c, cell_offsets(sp, NGHOST, 2), p, z.d)
            out["library"] = dict(ripple=lib.ripple, minlight=lib.minlight, ghost=lib.ghost, main_share=lib.main_share)
        return a, out
    off = sample_offsets("tri", sp, n=NPOS, seed=11)[a[5]]
    w8 = zones.light(c, off[None, :], p, z)[0]
    img = zones.retinal_image(Eye(M, p), c, z, off) if w8.sum() >= NO_LIGHT * z.open_area() else None
    r = read(img, SUN)
    r["second_share"] = float(np.sort(w8)[-2] / z.open_area()) if len(w8) > 1 else 0.0
    return a, r


def jobs():
    out = [("ghost", M, n, w, s) for M, ds in FILMS.items() for n, w, s in ds]
    out += [("pos", M, n, w, s, q) for M, ds in FILMS.items() for n, w, s in ds for q in range(NPOS)]
    return out


def summary(cells):
    rows = {}
    for M, ds in FILMS.items():
        for n, w, s in ds:
            z, _, sp, T, p = film(M, n, w, s)
            pos = [cells[repr(("pos", M, n, w, s, q))] for q in range(NPOS)]
            row = dict(M=M, rings=n, half_width=w, support=s, radii=z.rings, outer_radius=z.radius, spacing=sp, open_area=z.open_area(),
                       T=T, category=category(T), pupil=p, fresnel_numbers=[fresnel_number(r) for r in z.rings],
                       p90={k: float(np.percentile([x[k] for x in pos], 90)) for k in READERS},
                       mean={k: float(np.mean([x[k] for x in pos])) for k in READERS},
                       censored=int(sum(bool(x["censored"]) for x in pos)),
                       ghost_36=float(np.mean([x["second_share"] >= 0.25 for x in pos])), uniformity=cells[repr(("ghost", M, n, w, s))])
            if n == 0:
                row["floor_logmar"] = floor_logmar(z.d)
            rows[(M, n, w, s)] = row
    out = []
    for (M, n, w, s), row in rows.items():
        if n:
            base = rows[(M, 0, 0.0, "none")]
            row["light_ratio"] = row["T"] / base["T"]
            row["p90_loss"] = {k: row["p90"][k] - base["p90"][k] for k in READERS}  # > 0: the ring film reads worse
            row["mean_loss"] = {k: row["mean"][k] - base["mean"][k] for k in READERS}
            row["ghost_rise"] = row["uniformity"]["ghost"] - base["uniformity"]["ghost"]
            row["tests"] = dict(light=bool(row["light_ratio"] >= LIGHT_GAIN), acuity=all(v <= 0 for v in row["p90_loss"].values()),
                                double_images=bool(row["ghost_rise"] <= GHOST_RISE))
            row["passed"] = all(row["tests"].values())
        out.append(row)
    return out


def claims(rows):
    pc = {"%d x %.1f %s" % (r["rings"], r["half_width"], r["support"]):
          {f"{st}_{k}": -r[f"{st}_loss"][k] for st in ("p90", "mean") for k in READERS} for r in rows if r["M"] == 2.0 and r["rings"]}
    pd = {}
    for M in (4.0, 6.0):
        sel = [r for r in rows if r["M"] == M and r["rings"]]
        ok = [r for r in sel if r["passed"]]
        pd[str(M)] = dict(passing=[(r["half_width"], r["support"]) for r in ok], holds=bool(ok),
                          driving_rescue=any(r["category"] is not None and r["category"] <= 3 for r in ok),
                          single_category=next(r["category"] for r in rows if r["M"] == M and not r["rings"]))
    return dict(
        P_D=dict(statement="At -4 D and -6 D a two-zone hole on the lattice reads at least as well as the single hole at the 90th percentile "
                           "of pupil positions, for every reader, passes at least %.1f times the light, and raises the share of positions "
                           "with a second image above 25%% by at most %.0f points." % (LIGHT_GAIN, 100 * GHOST_RISE), by_M=pd,
                 holds=all(v["holds"] for v in pd.values())),
        P_C_film=dict(statement="On the -2 D film in sunlight, no ring design reads more than %.2f logMAR better than the single-hole film, "
                                "for any reader, at the 90th percentile or in the mean over 36 pupil positions." % PC_MARGIN,
                      gains=pc, largest=max(v for g in pc.values() for v in g.values()),
                      falsified=bool(max(v for g in pc.values() for v in g.values()) > PC_MARGIN)))


def run():
    ver = version(SOURCES)
    cells = run_jobs("zone_film", jobs(), job, int(os.environ.get("ZONE_PROCESSES", PROCESSES)))
    rows = summary(cells)
    obs = observer()
    return dict(about=__doc__.split("\n")[0], version=ver, python=platform.python_version(), numpy=np.__version__,
                inputs=dict(films={str(M): [list(d) for d in ds] for M, ds in FILMS.items()}, positions=NPOS, ghost_positions=NGHOST,
                            single_film={str(M): single_film(M) for M in FILMS}, luminance=SUN, lattice="tri, extent 6 s + 6, seed 5",
                            offsets="sample_offsets('tri', s, n=36, seed=11)", bridge_mm=zones.Zones(1.0).bridge_mm, spokes=zones.Zones(1.0).spokes),
                eye=dict(vertex_mm=VERTEX, sce_rho=Eye(0, 1).sce_rho, wavelengths_um=POLY_L, weights=POLY_W, design_wavelength_um=LAM0_UM,
                         pupil="Watson-Yellott, 1000 deg2, two eyes, at 4000 cd/m2 times the film's open area"),
                observer=dict(kappa=obs.kappa, canvas=obs.settings.canvas, nmc=obs.settings.nmc),
                claims=claims(rows), summary=rows, cells=cells)


def main():
    out = run()
    save_json("zone_film.json", out)
    for r in out["summary"]:
        print("M=%g rings=%d w=%.3f %-6s T=%.3f cat %s pupil %.2f p90 %s ghost %.3f%s" % (
            r["M"], r["rings"], r["half_width"], r["support"], r["T"], r["category"], r["pupil"],
            {k: round(v, 3) for k, v in r["p90"].items()}, r["uniformity"]["ghost"], "  passed %s %s" % (r["passed"], r["tests"]) if r["rings"] else ""))
    print(out["claims"])


if __name__ == "__main__":
    main()
