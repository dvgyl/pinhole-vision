"""Checks of sun_films: the clinical-law films, the category-3 hole, the sun acuity at -2 D and the exact light."""
import unittest
import numpy as np
from pinhole_vision import transmission, watson_yellott
from pinhole_vision import pattern as pt
from studies import darkness_robust as dr
from studies import sun_films as sf
from studies._shared import HOLLADAY, load_json
from studies.floor_scale import code_version, law_mar
from studies.pupil_sensitivity import category


class ResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = load_json("sun_films.json")
        cls.I = cls.out["inputs"]

    def test_code_is_current(self):
        for f, v in self.out["meta"]["code"].items():
            self.assertEqual(v, code_version(f)[f], f)
        for f, v in self.out["meta"]["read_code"].items():
            self.assertEqual(v, code_version(f)[f], f)

    def test_inputs(self):
        I, law = self.I, load_json("aperture_law.json")["inputs"]
        self.assertEqual((I["a"], I["b"]), (law["a"], law["b"]))
        self.assertEqual(I["rules"]["in_use"], load_json("pupil_sensitivity.json")["in_use"]["sp"])
        self.assertEqual(I["category3_min"], 0.08)
        self.assertEqual(I["offsets"]["dim_room"], max(load_json("design_map.json")["inputs"]["offsets"].values()))

    def test_films_are_self_consistent(self):
        I = self.I
        for r in self.out["films"]["rows"][::5]:
            self.assertAlmostEqual(r["d"], np.sqrt(I["a"] * I["lam_um"] / (I["b"] * r["M"])), places=12)
            self.assertAlmostEqual(r["p"], float(watson_yellott(I["luminance"] * r["T"], I["area_deg2"])), places=10)
            self.assertAlmostEqual(r["s"], I["rules"]["in_use"] * r["p"], places=10)
            self.assertAlmostEqual(r["T"], float(transmission("tri", r["s"], r["d"])), places=10)
            self.assertEqual(r["category"], category(r["T"]))
            self.assertTrue(r["T_dim_room"] < r["T_wide"] < r["T"] < r["T_narrow"])  # a wider pupil gets a darker re-spaced film

    def test_first_category_4(self):
        f = self.out["films"]
        self.assertEqual(f["M_first_cat4"], min(r["M"] for r in f["rows"] if r["T"] <= 0.08))
        self.assertTrue(all(r["category"] == 4 for r in f["rows"] if r["M"] >= f["M_first_cat4"]))

    def test_category3_hole(self):
        I, t = self.I, self.out["threshold"]["in_use"]
        T, p, s = sf.dm.solve(t["d"], lambda q: I["rules"]["in_use"], 0.0, I["luminance"], I["area_deg2"])
        self.assertAlmostEqual(T, 0.08, places=9)
        for M, c in t["cost_logmar"].items():
            dl = np.sqrt(I["a"] * I["lam_um"] / (I["b"] * float(M)))
            want = np.log10(law_mar(max(dl, t["d"]), float(M), I["a"], I["b"]) / law_mar(dl, float(M), I["a"], I["b"]))
            self.assertAlmostEqual(c, want, places=12)
            self.assertGreaterEqual(c, 0.0)

    def test_sun_acuity(self):
        I, s = self.I, self.out["sun_acuity"]
        self.assertAlmostEqual(s["pupils"]["bare"], float(watson_yellott(I["luminance"], I["area_deg2"])), places=12)
        self.assertAlmostEqual(s["pupils"]["filter"], float(watson_yellott(I["luminance"] * I["in_use"]["T"], I["area_deg2"])), places=12)
        for k, d in s["pupils"].items():
            self.assertAlmostEqual(s["law"]["film" if k == "hole" else k], np.log10(law_mar(d, s["M"], I["a"], I["b"])), places=12)
        row = HOLLADAY[s["M"]]
        self.assertAlmostEqual(s["holladay"]["bare"], float(np.interp(s["pupils"]["bare"], [1.0, 2.0, 3.0], row[1:4])), places=12)
        self.assertEqual(s["holladay"]["film"], row[1])
        for src in ("law", "holladay"):  # a dark filter opens the pupil and blurs a short-sighted eye more; the hole sharpens it
            self.assertTrue(s[src]["film"] < s[src]["bare"] < s[src]["filter"], src)

    def test_exact_light_design_matches_pattern_theory(self):
        f = self.out["exact_light"]["formula_pupil"]
        self.assertAlmostEqual(f["design"], load_json("pattern_theory.json")["conflict"]["design_ripple_true"], places=9)

    def test_exact_cell_reproduces(self):
        I = self.I
        r = next(r for r in self.out["exact_light"]["grid"]["commercial"] if r["L"] == 10000.0 and r["shift"] == -0.3)
        K = pt.true_kernel(r["pupil"], 0.9, I["rho_sce"], I["kmax"], I["dk"])
        self.assertEqual(pt.lattice_ripple(K, *sf.COMMERCIAL_BASIS), r["ripple_exact"])

    def test_exact_band_rule(self):
        ex, rob = self.out["exact_light"], load_json("darkness_robust.json")
        for rng, b in ex["band"].items():
            worst = {n: s[rng]["ripple"][1] for n, s in ex["summary"].items() if n != "commercial"}
            sun = [n for n in worst if rob["summary"][n]["sun_double"] < dr.DOUBLE_LIMIT]
            best = min(worst[n] for n in sun)
            self.assertEqual(b["sun_doubles"]["members"], [n for n in sun if worst[n] - best <= dr.SUN_BAND], rng)
            self.assertEqual(b["sun_doubles"]["same_members_as_film_light"], b["sun_doubles"]["members"] == rob["band"][rng]["sun_doubles"]["members"])


if __name__ == "__main__":
    unittest.main()
