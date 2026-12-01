"""Which fixed hexagonal film stays even when the pupil is wider or narrower than the formula?

The 12% film is best at the formula pupil. A wearer's sunlit pupil can differ from the formula, and the film cannot
change. This study holds the hole at 0.9 mm (the -2 D film) and fixes hexagonal films from 6% to 18% open area, plus
the commercial film. Each film meets pupils from -0.3 to +1.2 mm around the formula pupil and scenes from 1000 to
10 000 cd/m2. Each cell is fixed_film.cell, so the 12% and commercial cells equal those of fixed_film.json.

Each film is summarised over five pupil ranges: the formula pupil, 0 to +1.2 mm, -0.3 to +1.2 mm, and the symmetric
ranges -0.2 to +0.2 mm and -0.3 to +0.3 mm. The symmetric ranges were added after the run, as summaries of the same
cells: pupils between people spread both ways around the formula. Every summary takes all five luminances. The worst
ripple of a film is its largest ripple in the range.

Band rule, fixed before the run:
  (1) category-3 films within 1.5 points of the smallest worst ripple among category-3 films;
  (2) films within 1 point of the smallest worst ripple among films with fewer than 50% double images in sun
      (4000 cd/m2) at the formula pupil.
Only the hexagonal films take part in the band. The commercial film is the comparison.
"""
import json
from multiprocessing import Pool
import numpy as np
from pinhole_vision import lattice, sample_offsets, spacing
from ._shared import RESULTS, save_json
from . import fixed_film as ff
from .floor_scale import code_version, meta
from .ghost_free_case import D, L, N_RIPPLE, SEED_RIPPLE
from .pupil_sensitivity import category

OPEN_AREAS = tuple(k / 100 for k in range(6, 19))  # hexagonal films, 6% to 18% open area
DESIGN_T = 0.12  # the film in use
SHIFTS = tuple(s for s in ff.SHIFTS if s >= -0.3)  # mm added to the formula pupil
RANGES = {"formula": (0.0, 0.0), "wider": (0.0, 1.2), "all": (-0.3, 1.2),  # pupil ranges of the summaries (mm of shift)
          "symmetric_0.2": (-0.2, 0.2), "symmetric_0.3": (-0.3, 0.3)}
CAT3_BAND, SUN_BAND = 0.015, 0.010  # band widths of rules (1) and (2), in ripple (1 point = 0.01)
DOUBLE_LIMIT = 0.5  # the rule: fewer than this share of double images in sun at the formula pupil
WORKERS = 2
NAME = "darkness_robust"


def hex_name(T):
    return f"hex_{round(100 * T)}"


def films():
    """Hole centres and pupil positions of each hexagonal film (as fixed_film.films) and of the commercial film."""
    out = {}
    for T in OPEN_AREAS:
        s = float(spacing("tri", T, D))
        out[hex_name(T)] = dict(holes=lattice("tri", s, extent=6 * s + 6, seed=5), offsets=sample_offsets("tri", s, n=N_RIPPLE, seed=SEED_RIPPLE),
                                T=T, spacing=s, layout="hexagonal")
    out["commercial"] = ff.films()["commercial"]
    return out


def job(name):
    f = films()[name]
    return name, [ff.cell(f, lum, sh) for lum in ff.LUMINANCES for sh in SHIFTS]


def run_grid(names):
    """All cells of each film. Each finished film goes to results/darkness_robust.partial.jsonl, so a restart continues."""
    path = RESULTS / f"{NAME}.partial.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                k, v = json.loads(line); done[k] = v
            except ValueError:
                pass  # a line cut short by an interruption
    rest = [n for n in names if n not in done]
    print(f"{NAME}: {len(names) - len(rest)} of {len(names)} films from an earlier run", flush=True)
    with open(path, "a") as fh, Pool(WORKERS) as pool:
        for name, rows in pool.imap_unordered(job, rest):
            done[name] = rows
            fh.write(json.dumps([name, rows]) + "\n"); fh.flush()
            print(" ", name, flush=True)
    return {n: done[n] for n in names}


def in_range(rows, rng):
    lo, hi = RANGES[rng]
    return [r for r in rows if lo <= r["shift"] <= hi]


def summarize(rows, T):
    """For each pupil range: spans of the metrics and the cell with the worst ripple."""
    out = dict(T=T, category=category(T), sun_double=next(r["ghost"] for r in rows if r["L"] == L and r["shift"] == 0.0))
    for rng in RANGES:
        sel = in_range(rows, rng)
        worst = max(sel, key=lambda r: r["ripple"])
        out[rng] = dict(cells=len(sel), worst_at=dict(L=worst["L"], shift=worst["shift"]),
                        **ff.span(sel, keys=("pupil", "ripple", "minlight", "dim", "ghost", "mean_light")))
    return out


def band(summary, rng):
    """The two band rules for one pupil range."""
    hexes = {n: s for n, s in summary.items() if n != "commercial"}
    worst = {n: s[rng]["ripple"][1] for n, s in hexes.items()}

    def rule(pool, width):
        best = min(pool, key=worst.get)
        members = [n for n in pool if worst[n] <= worst[best] + width]
        Ts = [hexes[n]["T"] for n in members]
        return dict(best=best, best_T=hexes[best]["T"], best_worst_ripple=worst[best], width=width, candidates=sorted(pool, key=lambda n: hexes[n]["T"]),
                    members=sorted(members, key=lambda n: hexes[n]["T"]), T_range=[min(Ts), max(Ts)],
                    contiguous=len(members) == sum(min(Ts) <= hexes[n]["T"] <= max(Ts) for n in pool))

    return dict(category3=rule([n for n, s in hexes.items() if s["category"] == 3], CAT3_BAND),
                sun_doubles=rule([n for n, s in hexes.items() if s["sun_double"] < DOUBLE_LIMIT], SUN_BAND))


def compare(grid):
    """The design film against the commercial film: worst ripple and the cells where ours has less ripple."""
    ours, com = grid[hex_name(DESIGN_T)], grid["commercial"]
    assert all((a["L"], a["shift"]) == (b["L"], b["shift"]) for a, b in zip(ours, com))
    out = {}
    for rng in RANGES:
        pairs = list(zip(in_range(ours, rng), in_range(com, rng)))
        out[rng] = dict(worst_ripple_ours=max(a["ripple"] for a, _ in pairs), worst_ripple_commercial=max(b["ripple"] for _, b in pairs),
                        ours_less_ripple=sum(a["ripple"] < b["ripple"] for a, b in pairs), of=len(pairs),
                        commercial_more_even=[[a["L"], a["shift"]] for a, b in pairs if a["ripple"] >= b["ripple"]])
    return out


def pre_run_check(summary, versus):
    """Values stated before the run, set against the result. A failed check stays in the file."""
    worst = {n: s["wider"]["ripple"][1] for n, s in summary.items()}
    spread = [worst[hex_name(T)] for T in (0.11, 0.12, 0.13, 0.14, 0.15)]
    meets = [s["T"] for n, s in summary.items() if n != "commercial" and s["sun_double"] < DOUBLE_LIMIT]
    w = versus["wider"]
    return dict(worst_ripple_wider=dict(expected=[0.219, 0.613], got=[w["worst_ripple_ours"], w["worst_ripple_commercial"]],
                                        holds=round(w["worst_ripple_ours"], 3) == 0.219 and round(w["worst_ripple_commercial"], 3) == 0.613),
                films_11_to_15_within_half_point=dict(spread=max(spread) - min(spread), holds=max(spread) - min(spread) <= 0.005),
                double_rule_up_to_15=dict(expected_max_T=0.15, got_max_T=max(meets), holds=max(meets) == 0.15))


def run():
    spec = films()
    grid = run_grid(list(spec))
    summary = {n: summarize(rows, spec[n]["T"]) for n, rows in grid.items()}
    versus = compare(grid)
    return dict(meta=dict(**meta(NAME, "film", "optics"), read_code=code_version("studies/fixed_film.py")),
                inputs=dict(d=D, open_areas=list(OPEN_AREAS), design_T=DESIGN_T, luminances=list(ff.LUMINANCES), shifts_mm=list(SHIFTS),
                            sun_L=L, positions=N_RIPPLE, seed=SEED_RIPPLE, ranges_mm={k: list(v) for k, v in RANGES.items()},
                            pupil="Watson-Yellott 2012, 1000 deg2, both eyes, age 25, at scene luminance x open area, plus the shift",
                            cell="fixed_film.cell: ripple, dimmest light, double-image share, dim share, mean light",
                            band_rules=dict(category3=f"category-3 films within {100 * CAT3_BAND:g} points of the smallest worst ripple among category-3 films",
                                            sun_doubles=f"films within {100 * SUN_BAND:g} points of the smallest worst ripple among films with "
                                                        f"fewer than {100 * DOUBLE_LIMIT:g}% double images at {L:g} cd/m2 and the formula pupil"),
                            films={n: dict(layout=f["layout"], T=f["T"], spacing_mm=f["spacing"], category=category(f["T"])) for n, f in spec.items()}),
                grid=grid, summary=summary, band={rng: band(summary, rng) for rng in RANGES}, design_vs_commercial=versus,
                pre_run_check=pre_run_check(summary, versus))


def main():
    out = run()
    save_json(f"{NAME}.json", out)
    (RESULTS / f"{NAME}.partial.jsonl").unlink(missing_ok=True)
    print(f"{'film':>10} {'cat':>3} {'sun double':>10}" + "".join(f" {r + ' worst':>14}" for r in RANGES))
    for n, s in out["summary"].items():
        print(f"{n:>10} {s['category']!s:>3} {100 * s['sun_double']:9.1f}%" + "".join(f" {100 * s[r]['ripple'][1]:13.1f}%" for r in RANGES))
    for rng, b in out["band"].items():
        for rule, v in b.items():
            print(f"{rng:>8} {rule:>12}: best {v['best']} {100 * v['best_worst_ripple']:.1f}%, band {v['T_range']}, members {v['members']}")
    print("design against commercial:", {r: (v["worst_ripple_ours"], v["worst_ripple_commercial"], v["ours_less_ripple"], v["of"])
                                          for r, v in out["design_vs_commercial"].items()})
    print("pre-run check:", out["pre_run_check"])


if __name__ == "__main__":
    main()
