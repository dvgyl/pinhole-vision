"""Checks of the brightness theory (pinhole_vision.pattern) and of the stored result of studies/pattern_theory.py."""
import unittest
import numpy as np
from scipy.special import jn_zeros
from pinhole_vision import counts, lattice, uniformity
from pinhole_vision import pattern as pt
from pinhole_vision.film import lens_area
from studies import pattern_theory as st
from studies._shared import load_json
from studies.floor_scale import code_version

P, D = 2.7613922779118814, 0.9  # the design pupil and hole (mm)


class OneHole(unittest.TestCase):
    def test_light_on_the_axis_is_the_closed_form(self):
        self.assertAlmostEqual(pt.hole_light(0.0, P, D)[0], pt.sce_integral(D / 2, 0.05), places=14)

    def test_hard_pupil_light_is_the_lens_area(self):
        r = np.linspace(0, (P + D) / 2 + 0.1, 500)
        self.assertLess(np.max(np.abs(pt.hole_light(r, P, D, 0.0) - lens_area(P / 2, D / 2, r))), 1e-12)

    def test_quadrature_has_converged(self):
        r = np.linspace(0, (P + D) / 2, 700)
        self.assertLess(np.max(np.abs(pt.hole_light(r, P, D, n=64) - pt.hole_light(r, P, D, n=256))), 1e-12)

    def test_light_summed_over_positions_is_w0_h0(self):
        phi, w = pt._nodes(400)
        total = 0.0
        for lo, hi in ((0.0, (P - D) / 2), ((P - D) / 2, (P + D) / 2)):
            r = lo + (hi - lo) * (1 - np.cos(phi)) / 2
            total += np.sum(w * pt.hole_light(r, P, D) * 2 * np.pi * r * (hi - lo) / 2 * np.sin(phi))
        self.assertAlmostEqual(total / pt.light_integral(P, D), 1.0, places=10)

    def test_window_quadrature_matches_the_bessel_form(self):
        k = np.linspace(0, 100, 3001)
        W = pt.window_transform(k, P, 0.0)
        self.assertLess(np.max(np.abs(pt.window_transform(k, P, 1e-14) - W)) / W[0], 1e-10)

    def test_parseval(self):
        K = pt.true_kernel(P, D)
        self.assertAlmostEqual(np.trapezoid(K.F**2 * K.k, K.k) / (2 * np.pi) / pt.square_integral(P, D), 1.0, places=5)


class FirstShell(unittest.TestCase):
    def test_hard_pupil_zero(self):
        self.assertAlmostEqual(pt.first_zero(P, 0.0), jn_zeros(1, 1)[0], places=12)
        self.assertAlmostEqual(pt.first_shell_hex(P, 0.0), 4 * np.pi / (2 * np.sqrt(3) * jn_zeros(1, 1)[0]), places=12)

    def test_stiles_crawford_zero_is_a_zero(self):
        for p in (2.0, 4.0, 6.0):
            x = pt.first_zero(p)
            self.assertLess(abs(pt.window_transform(np.array([2 * x / p]), p)[0]), 1e-9 * pt.window_transform(np.array([0.0]), p)[0])
            self.assertGreater(x, jn_zeros(1, 1)[0])  # the weight softens the edge, so the zero moves out

    def test_first_hexagonal_shell(self):
        s = 2.5
        G = pt.reciprocal(*pt.hexagonal(s), 4 * np.pi / (np.sqrt(3) * s) * 1.0001)
        self.assertEqual(len(G), 6)
        a1, a2 = pt.hexagonal(s)
        for v in (a1, a2):
            m = G @ v / (2 * np.pi)
            self.assertLess(np.max(np.abs(m - np.round(m))), 1e-12)


class ClosedForm(unittest.TestCase):
    def test_true_light_against_a_direct_sum(self):
        K = pt.true_kernel(P, D)
        for basis, x, kind in ((pt.hexagonal, 0.92, "tri"), (pt.square, 0.75, "square")):
            closed = pt.lattice_ripple(K, *basis(x * P))
            self.assertLess(abs(closed - st.direct_ripple(kind, x * P, P, D, 0.05, 48)), 1e-5)

    def test_film_light_against_film_uniformity(self):
        K = pt.film_kernel(P, D)
        a1, a2 = pt.hexagonal(0.9 * P)
        direct = uniformity(lattice("tri", 0.9 * P, extent=3 * P + 3), pt.cell_grid(a1, a2, 48), P, D).ripple
        self.assertLess(abs(pt.lattice_ripple(K, a1, a2) - direct), 1e-5)

    def test_point_holes_against_a_count(self):
        """Hard pupil and point holes: the ripple is the SD / mean of the number of lattice points inside the pupil."""
        K = pt.true_kernel(P, 0.0, 0.0)
        for x in (0.8, 0.95):
            a1, a2 = pt.hexagonal(x * P)
            n = counts(pt.lattice_points(a1, a2, 4 * P), pt.cell_grid(a1, a2, 600), P)
            self.assertLess(abs(pt.lattice_ripple(K, a1, a2) / (n.std() / n.mean()) - 1), 0.01, x)

    def test_shift_limits(self):
        """No shift gives the lattice. A large shift sigma gives the random layout less the long-wave part that a
        shifted lattice keeps out (one hole per cell): Var falls by density F(0)^2 / (4 pi sigma^2)."""
        K = pt.true_kernel(P, D)
        a1, a2 = pt.hexagonal(0.9 * P)
        t2 = pt.square_integral(P, D)
        self.assertAlmostEqual(pt.jitter_ripple(K, a1, a2, 0.0, t2), pt.lattice_ripple(K, a1, a2), places=4)
        rnd = pt.random_ripple(P, D, 1 / pt.cell_area(a1, a2))
        for m in (3, 6):
            sigma = m * 0.9 * P
            expected = np.sqrt(1 - K.F0**2 / (4 * np.pi * sigma**2 * t2))
            self.assertLess(abs(pt.jitter_ripple(K, a1, a2, sigma, t2) / rnd - expected), 1e-4, m)


class ResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_json("pattern_theory.json")

    def test_written_by_this_code(self):
        for f in ("studies/pattern_theory.py", "pinhole_vision/pattern.py", "pinhole_vision/film.py", "pinhole_vision/optics.py"):
            self.assertEqual(self.r["meta"]["code"][f], code_version(f)[f], f)

    def test_criteria_are_those_of_the_code(self):
        for name, spec in st.TESTS.items():
            for k, v in spec.items():
                self.assertEqual(self.r[name][k], v, f"{name}.{k}")

    def test_verdicts_follow_from_the_numbers(self):
        r = self.r
        a = r["T40a"]
        self.assertEqual(a["passed"], a["largest_difference"] <= a["tolerance"]
                         and all(abs(x["grid_minimum_closed"] - x["grid_minimum_direct"]) <= a["position_tolerance"] + 1e-12 for x in a["lattices"].values()))
        b = r["T40b"]
        o = b["optics"]
        self.assertEqual(b["passed_optics"], o["max_ripple_difference"] <= b["optics_tolerance"] and o["max_light_deviation"] <= b["optics_light_tolerance"]
                         and o["minimum_difference"] <= b["optics_position_tolerance"])
        self.assertEqual(b["passed"], b["passed_direct"] and b["passed_optics"])
        for name in ("T41", "EB", "MC"):
            self.assertEqual(r[name]["passed"], r[name]["largest_relative_difference"] <= r[name]["tolerance"], name)
        self.assertEqual(r["T42"]["passed"], r["T42"]["best_minus_hexagonal"] >= -r["T42"]["tolerance"])
        t = r["T43"]
        self.assertEqual(t["passed"], all(not row["dominating_hexagonal"] for row in t["by_T"].values()) and all(o["same"] for o in t["ghost_free_order"].values()))
        g = r["T44"]
        self.assertEqual(g["passed"], g["share"] < g["max_share"] and g["light_change_mm"] > g["width_mm"])

    def test_dominance_is_read_from_the_layouts(self):
        for row in self.r["T43"]["by_T"].values():
            h = row["layouts"]["hexagonal"]
            dom = [n for n in st.LAYOUTS[1:] if row["layouts"][n]["clean"]["ghost"] > h["clean"]["ghost"] and row["layouts"][n]["ripple"] < h["ripple"]]
            self.assertEqual(dom, row["dominating_hexagonal"])

    def test_stored_curve_reproduces(self):
        p, d = self.r["inputs"]["p"], self.r["inputs"]["d"]
        K = pt.true_kernel(p, d, st.RHO, st.KMAX, st.DK)
        curve = self.r["T40b"]["lattices"]["hexagonal"]["closed"]
        for i in (0, 42, 100):
            self.assertAlmostEqual(pt.lattice_ripple(K, *pt.hexagonal(st.SP[i] * p)), curve[i], places=12)

    def test_minimum_is_the_first_shell_point(self):
        m = self.r["T40b"]["lattices"]["hexagonal"]["minimum"]
        self.assertFalse(m["at_edge"])
        self.assertLess(abs(m["s_over_p"] / self.r["conflict"]["rule_true"] - 1), 0.02)
        self.assertLess(m["s_over_p"], self.r["conflict"]["coverage_s_over_p"])  # the conflict: even brightness wants a closer spacing


if __name__ == "__main__":
    unittest.main()
