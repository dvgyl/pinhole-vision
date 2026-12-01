"""Checks of darkness_robust: its grid, its agreement with fixed_film, its summaries and its band rule."""
import json, unittest
from studies import darkness_robust as dr
from studies import fixed_film as ff
from studies._shared import load_json
from studies.floor_scale import code_version


class ResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = load_json("darkness_robust.json")
        cls.grid, cls.summary = cls.out["grid"], cls.out["summary"]

    def test_code_is_current(self):
        for key, f in (("code", "studies/darkness_robust.py"), ("read_code", "studies/fixed_film.py")):
            self.assertEqual(self.out["meta"][key][f], code_version(f)[f], f)

    def test_grid_covers_the_agreed_range(self):
        self.assertEqual(list(self.grid), [f"hex_{k}" for k in range(6, 19)] + ["commercial"])
        for rows in self.grid.values():
            self.assertEqual(sorted({r["L"] for r in rows}), [1000.0, 2000.0, 4000.0, 7000.0, 10000.0])
            shifts = sorted({r["shift"] for r in rows})
            self.assertEqual((shifts[0], shifts[-1], len(rows)), (-0.3, 1.2, 5 * len(shifts)))
            self.assertIn(0.0, shifts)
        for name, f in self.out["inputs"]["films"].items():
            if name != "commercial":
                self.assertEqual(f["layout"], "hexagonal")
        self.assertEqual(self.out["inputs"]["d"], 0.9)

    def test_design_and_commercial_cells_equal_fixed_film(self):
        ref = load_json("fixed_film.json")["grid"]
        for name, old in (("hex_12", "design"), ("commercial", "commercial")):
            by_cell = {(r["L"], r["shift"]): r for r in ref[old]}
            for r in self.grid[name]:
                self.assertEqual(json.dumps(r), json.dumps(by_cell[(r["L"], r["shift"])]), (name, r["L"], r["shift"]))

    def test_cells_reproduce(self):
        films = dr.films()
        for name, L, shift in (("hex_6", 10000.0, -0.3), ("hex_18", 1000.0, 1.2)):
            row = next(r for r in self.grid[name] if r["L"] == L and r["shift"] == shift)
            self.assertEqual(json.dumps(ff.cell(films[name], L, shift)), json.dumps(row), (name, L, shift))

    def test_categories(self):
        """ISO 12312-1 puts exactly 8% in category 4; 9% to 18% are category 3."""
        cats = {n: s["category"] for n, s in self.summary.items()}
        self.assertEqual([cats[f"hex_{k}"] for k in range(6, 19)], [4, 4, 4] + [3] * 10)
        self.assertEqual(cats["commercial"], 4)

    def test_summaries_follow_the_grid(self):
        for name, rows in self.grid.items():
            s = self.summary[name]
            self.assertEqual(s["sun_double"], next(r["ghost"] for r in rows if r["L"] == 4000.0 and r["shift"] == 0.0))
            for rng, (lo, hi) in (("formula", (0.0, 0.0)), ("wider", (0.0, 1.2)), ("all", (-0.3, 1.2)),
                                  ("symmetric_0.2", (-0.2, 0.2)), ("symmetric_0.3", (-0.3, 0.3))):
                sel = [r for r in rows if lo <= r["shift"] <= hi]
                self.assertEqual(s[rng]["cells"], len(sel))
                for k in ("ripple", "dim", "ghost", "minlight", "pupil"):
                    self.assertEqual(s[rng][k], [min(r[k] for r in sel), max(r[k] for r in sel)], (name, rng, k))

    def test_band_rule(self):
        """Recompute both rules from the summaries, written out independently of the study code."""
        for rng, b in self.out["band"].items():
            worst = {n: s[rng]["ripple"][1] for n, s in self.summary.items() if n != "commercial"}
            cat3 = [n for n in worst if self.summary[n]["category"] == 3]
            best = min(worst[n] for n in cat3)
            self.assertEqual(b["category3"]["members"], [n for n in cat3 if worst[n] - best <= 0.015], rng)
            sun = [n for n in worst if self.summary[n]["sun_double"] < 0.5]
            best = min(worst[n] for n in sun)
            self.assertEqual(b["sun_doubles"]["members"], [n for n in sun if worst[n] - best <= 0.010], rng)

    def test_design_against_commercial(self):
        v = self.out["design_vs_commercial"]["wider"]
        ours = [r for r in self.grid["hex_12"] if 0.0 <= r["shift"] <= 1.2]
        com = [r for r in self.grid["commercial"] if 0.0 <= r["shift"] <= 1.2]
        self.assertEqual(v["worst_ripple_ours"], max(r["ripple"] for r in ours))
        self.assertEqual(v["worst_ripple_commercial"], max(r["ripple"] for r in com))
        self.assertEqual(v["ours_less_ripple"], sum(a["ripple"] < b["ripple"] for a, b in zip(ours, com)))
        self.assertEqual(v["of"], 50)


if __name__ == "__main__":
    unittest.main()
