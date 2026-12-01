"""Checks of the coverage-limit study: the closed forms, the grid, the real-hole scan and the result file."""
import unittest
import numpy as np
from pinhole_vision import counts, lattice
from studies import lattice_limits as ll
from studies import two_eyes as te
from studies._shared import load_json
from studies.floor_scale import code_version


class ClosedForm(unittest.TestCase):
    def test_optimum_is_the_known_constant(self):
        self.assertAlmostEqual(ll.optimum("hexagonal")["f1"], np.sqrt(48) - 6, places=14)
        self.assertAlmostEqual(ll.optimum("square")["f1"], 2 * (np.sqrt(2) - 1), places=14)
        self.assertAlmostEqual(ll.optimum("hexagonal")["p_over_s"], 1 / np.cos(np.radians(15)), places=14)
        self.assertAlmostEqual(ll.optimum("square")["p_over_s"], 1 / np.cos(np.radians(22.5)), places=14)

    def test_optimum_is_the_maximum_of_the_formula(self):
        for name in ll.LATTICES:
            opt = ll.optimum(name)
            self.assertAlmostEqual(ll.closed_form(name, opt["p_over_s"]), opt["f1"], places=12)
            for dx in (-0.01, 0.01):
                self.assertLess(ll.closed_form(name, opt["p_over_s"] + dx), opt["f1"])

    def test_no_overlap_gives_the_mean_count(self):
        for name, lat in ll.LATTICES.items():
            for x in (0.5, 0.8, 1.0):
                self.assertAlmostEqual(ll.closed_form(name, x), np.pi * x * x / 4 / lat["cell"], places=12)

    def test_formula_stops_where_three_discs_overlap(self):
        self.assertIsNotNone(ll.closed_form("hexagonal", 1.15))
        self.assertIsNone(ll.closed_form("hexagonal", 1.16))
        self.assertIsNotNone(ll.closed_form("square", 1.41))
        self.assertIsNone(ll.closed_form("square", 1.42))

    def test_formula_against_an_independent_count(self):
        """Random pupil positions, holes counted by the library (not by the study's nearest-two grid)."""
        rng = np.random.default_rng(1)
        for name, ratios in (("hexagonal", (0.9, 1.035, 1.1, 1.15)), ("square", (1.0, 1.08, 1.3, 1.41))):
            pts = rng.random((100_000, 2)) @ ll.basis(name)
            holes = lattice(ll.LATTICES[name]["kind"], 1.0, extent=5.0)
            for x in ratios:
                hit = counts(holes, pts, x) == 1
                se = hit.std() / np.sqrt(len(hit))
                self.assertLess(abs(hit.mean() - ll.closed_form(name, x)), 4 * se, f"{name} {x}")


class Grid(unittest.TestCase):
    def test_nearest_two_matches_a_direct_count(self):
        n = 120
        for name in ll.LATTICES:
            d1, d2 = ll.nearest_two(name, n)
            f = (np.arange(n) + 0.5) / n
            i, j = np.meshgrid(f, f, indexing="ij")
            pts = np.column_stack([i.ravel(), j.ravel()]) @ ll.basis(name)
            holes = lattice(ll.LATTICES[name]["kind"], 1.0, extent=5.0)
            for x in (0.7, 1.0, 1.08, 1.3):
                direct = np.mean(counts(holes, pts, x) == 1)
                self.assertLessEqual(abs(ll.grid_f1(d1, d2, x) - direct), 2 / n ** 2, f"{name} {x}")


class RealHoles(unittest.TestCase):
    def test_design_film_reproduces_two_eyes(self):
        """The design film on the 160 grid gives the stored one-eye failure of two_eyes.json, bit for bit."""
        stored = load_json("two_eyes.json")["films"]["hex12"]["grid"]["160"]
        s, p = ll.design_film()
        film = te.Film.build(lattice("tri", s, extent=6 * s + 6), *ll.basis("hexagonal", s), p, ll.D)
        row = ll.evaluate(film, s, "tri", 160)
        for rule in ll.CLEAN_RULES:
            self.assertEqual(row["clean"][rule], 1 - stored[rule]["one_eye"])

    def test_own_pupil_film_has_the_asked_ratio(self):
        film, s = ll.make_film("square", 0.95, "own")
        self.assertAlmostEqual(s / film.p, 0.95, places=10)
        self.assertAlmostEqual(film.p, ll.sunlit_pupil("square", s), places=12)


class ResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_json("lattice_limits.json")
        cls.two = load_json("two_eyes.json")

    def test_written_by_this_code(self):
        self.assertEqual(self.r["meta"]["code"]["studies/lattice_limits.py"], code_version("studies/lattice_limits.py")["studies/lattice_limits.py"])

    def test_t38(self):
        t = self.r["T38"]
        self.assertTrue(t["pass"])
        for name in ll.LATTICES:
            row = t["rows"][name]
            self.assertAlmostEqual(row["closed_form_f1"], ll.optimum(name)["f1"], places=14)
            self.assertLessEqual(abs(row["closed_form_f1"] - ll.FABLE[name]["f1"]), ll.T38_TOL)
            self.assertLessEqual(abs(row["grid_f1"] - row["closed_form_f1"]), ll.T38_TOL)
        self.assertAlmostEqual(t["rows"]["hexagonal"]["two_eyes_grid_f1"], 1 - self.two["films"]["hex_exactly_one"]["rules"]["point"]["one_eye"], places=15)

    def test_range_85(self):
        lo, hi = self.r["point"]["hexagonal"]["range_85"]["p_over_s"]
        for x in (lo, hi):
            self.assertAlmostEqual(ll.closed_form("hexagonal", x), ll.THRESHOLD, places=9)
        self.assertLess(ll.closed_form("hexagonal", ll.LATTICES["hexagonal"]["domain"]), ll.THRESHOLD)
        self.assertLess(self.r["point"]["hexagonal"]["beyond_domain_grid_max"], ll.THRESHOLD)
        self.assertIsNone(self.r["point"]["square"]["range_85"]["p_over_s"])

    def test_t39_is_consistent_with_the_scan(self):
        t, scans = self.r["T39"], self.r["real_holes"]["scans"]["hexagonal"]
        for pupil in ("own", "design"):
            for rule in ll.CLEAN_RULES:
                best = scans[pupil]["best"][rule]
                self.assertAlmostEqual(best["refine_ratios"][int(np.argmax(best["refine_clean"]))], best["refined"]["s_over_p"], places=9)
                self.assertGreaterEqual(best["refined"]["clean"][rule], best["scan"]["clean"][rule])
                row = t["rows"][f"{rule}_{pupil}_pupil"]
                self.assertEqual(row["within_tolerance"], abs(row["s_over_p_max"] / t["design_s_over_p"] - 1) <= ll.T39_TOL)
        primary = [t["rows"][f"{rule}_own_pupil"]["within_tolerance"] for rule in ll.CLEAN_RULES]
        self.assertEqual(t["pass"], all(primary))
        self.assertEqual(t["trade_statement_required"], not all(primary))

    def test_display_values_are_those_of_two_eyes(self):
        for name, f in self.r["display"]["films"].items():
            src = self.two["films"][name]
            for rule, vals in f["rules"].items():
                for k, v in vals.items():
                    self.assertEqual(v, src["rules"][rule][k], f"{name} {rule} {k}")
        for rule in ll.CLEAN_RULES:
            self.assertEqual(self.r["display"]["bound"][rule], self.two["bound"][rule]["fraction"])

    def test_square_display_point(self):
        sq = self.r["display"]["square_point_optimum"]
        self.assertLessEqual(abs(1 - sq["one_eye"] - ll.optimum("square")["f1"]), 1e-3)
        self.assertEqual(sq["zero_shift"], sq["one_eye"])


if __name__ == "__main__":
    unittest.main()
