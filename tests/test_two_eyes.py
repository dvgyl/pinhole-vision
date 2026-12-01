"""Checks of the two-eye study: the lower bound, the mean over shifts, the shift bookkeeping and the result file."""
import hashlib, json, unittest
import numpy as np
from pinhole_vision import ARCMIN, lattice
from studies import two_eyes as te
from studies._shared import load_json

D = 0.9


def hex12():
    spec = te.films()["hex12"]
    return spec["film"], spec["s"]


def periodic_layout(a1, a2, motif, reps=8):
    """A periodic layout: the motif (mm) repeated over the lattice of a1, a2."""
    i, j = np.meshgrid(np.arange(-reps, reps + 1), np.arange(-reps, reps + 1))
    shifts = i.reshape(-1, 1) * np.asarray(a1) + j.reshape(-1, 1) * np.asarray(a2)
    return (shifts[:, None, :] + np.asarray(motif)[None, :, :]).reshape(-1, 2)


def best_both_fail(film, n):
    fails = film.fails(film.state(film.grid(n)))
    return {rule: float(te.autocorrelation(b.reshape(n, n)).min()) for rule, b in fails.items()}


class Bound(unittest.TestCase):
    def setUp(self):
        self.film, _ = hex12()
        self.p = self.film.p

    def test_light_falls_with_distance(self):
        """The bound and 'brightest hole = nearest hole' both need this."""
        r = np.linspace(0, (self.p + D) / 2, 2001)
        w = np.array([te.hole_light(x, self.p, D) for x in r])
        self.assertAlmostEqual(w[0], 1.0, places=12)
        self.assertEqual(w[-1], 0.0)
        self.assertTrue(np.all(np.diff(w) <= 0))

    def test_radii_meet_the_thresholds(self):
        for rule in te.RULES.values():
            b = te.bound(self.p, D, rule)
            self.assertAlmostEqual(te.hole_light(b["R_b"], self.p, D), rule.main_min, places=10)
            self.assertAlmostEqual(te.hole_light(b["R_g"], self.p, D), rule.other_max, places=10)
            self.assertAlmostEqual(b["fraction"], np.pi * (b["R_g"] - b["R_b"]) ** 2 / (16 * b["R_g"] ** 2), places=15)

    def test_values_for_the_sunlit_pupil(self):
        self.assertAlmostEqual(self.p, 2.7614, places=4)
        self.assertAlmostEqual(te.bound(self.p, D, te.RULES["strict"])["fraction"], 0.00701, places=5)
        self.assertAlmostEqual(te.bound(self.p, D, te.RULES["ghost"])["fraction"], 0.00369, places=5)

    def test_no_layout_beats_the_bound(self):
        """Hexagonal, square and irregular periodic films, at every shift on a grid, stay above the bound."""
        rng = np.random.default_rng(0)
        bounds = {k: te.bound(self.p, D, r)["fraction"] for k, r in te.RULES.items()}
        cases = []
        for s in (2.2, 2.5, 2.8, 3.1):
            cases.append(te.Film.build(lattice("square", s, extent=8 * s + 8), (s, 0.0), (0.0, s), self.p, D))
            a1, a2 = (s, 0.0), (s / 2, s * np.sqrt(3) / 2)
            cases.append(te.Film.build(lattice("tri", s, extent=8 * s + 8), a1, a2, self.p, D))
            # a 3 x 3 supercell with jittered holes: periodic, but not a lattice
            A1, A2 = 3 * np.asarray(a1), 3 * np.asarray(a2)
            motif = np.array([i * np.asarray(a1) + j * np.asarray(a2) for i in range(3) for j in range(3)]) + rng.normal(0, 0.25 * s, (9, 2))
            cases.append(te.Film.build(periodic_layout(A1, A2, motif, reps=4), A1, A2, self.p, D))
        for film in cases:
            best = best_both_fail(film, 96 if film.a1[0] < 4 else 192)
            for rule, floor in bounds.items():
                self.assertGreaterEqual(best[rule], floor, (rule, film.a1))


class Shifts(unittest.TestCase):
    def test_autocorrelation_matches_direct_sums(self):
        b = np.random.default_rng(1).random((24, 24)) < 0.4
        C = te.autocorrelation(b)
        for k, l in [(0, 0), (3, 5), (23, 1), (12, 12)]:
            self.assertEqual(C[k, l], np.mean(b & np.roll(b, (-k, -l), axis=(0, 1))))

    def test_mean_over_shifts_is_mean_squared(self):
        film, _ = hex12()
        n = 64
        for rule, b in film.fails(film.state(film.grid(n))).items():
            C = te.autocorrelation(b.reshape(n, n))
            self.assertAlmostEqual(C.mean(), b.mean() ** 2, places=14)

    def test_grid_shift_is_a_real_shift_of_the_pupil(self):
        """The right eye at x + u, evaluated on its own film, gives the autocorrelation value at u."""
        film, _ = hex12()
        n = 64
        x = film.grid(n)
        left = film.fails(film.state(x))["strict"]
        C = te.autocorrelation(left.reshape(n, n))
        for k, l in [(5, 0), (17, 40), (63, 63)]:
            u = k / n * film.a1 + l / n * film.a2
            right = film.fails(film.state(film.to_cell(x + u)))["strict"]
            self.assertEqual(np.mean(left & right), C[k, l])

    def test_disparity_steps_at_a_triangle_centre(self):
        """With one eye's holes at the centres of the other eye's triangles, the vertical disparity takes the values
        -M|u|/2 and +M|u| (|u| = s / sqrt 3) and jumps by 1.5 M|u| when an eye changes hole."""
        film, s = hex12()
        n, M = 192, 2.0
        st = film.state(film.grid(n))
        out = te.disparity_steps(st, n, (n // 3, n // 3), M)["vertical"]
        mu = M * 1e-3 * s / np.sqrt(3) / ARCMIN
        np.testing.assert_allclose(sorted(out["levels_arcmin"]), [-mu / 2, mu], atol=1e-5)
        self.assertAlmostEqual(out["constant_arcmin"], mu / 2, places=6)
        self.assertAlmostEqual(out["largest_step_arcmin"], 1.5 * mu, places=6)
        np.testing.assert_allclose(out["level_shares"], [2 / 3, 1 / 3], atol=0.01)  # levels are sorted: -mu/2 first

    def test_shortest_representative(self):
        film, s = hex12()
        deep = (film.a1 + film.a2) / 3  # centre of a triangle of holes
        u = film.shortest(deep + 2 * film.a1 - film.a2)
        self.assertAlmostEqual(np.hypot(*u), s / np.sqrt(3), places=12)


class ResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = load_json("two_eyes.json")

    def test_coarse_grid_reproduces(self):
        """The 160 x 160 entries of the result file come back bit for bit."""
        n = te.GRIDS[0]
        for name, spec in te.films().items():
            film = spec["film"]
            fails = film.fails(film.state(film.grid(n)))
            for rule, b in fails.items():
                C = te.autocorrelation(b.reshape(n, n))
                got = dict(one_eye=float(b.mean()), best=float(C.min()), mean_over_shifts=float(C.mean()))
                self.assertEqual(json.dumps(got), json.dumps(self.out["films"][name]["grid"][str(n)][rule]), (name, rule))

    def test_every_film_respects_the_bound(self):
        for f in self.out["films"].values():
            for rule in te.RULES:
                self.assertGreater(f["rules"][rule]["best"], f["bound"][rule]["fraction"])

    def test_grid_is_converged(self):
        for f in self.out["films"].values():
            for rule, r in f["rules"].items():
                coarse = f["grid"][str(te.GRIDS[-2])][rule]
                self.assertLess(abs(coarse["best"] - r["best"]), 5e-4)
                self.assertLess(abs(coarse["one_eye"] - r["one_eye"]), 5e-4)

    def test_monte_carlo_confirms_the_mean_over_shifts(self):
        for name, f in self.out["films"].items():
            for rule, mc in f["identity_mc"].items():
                self.assertLessEqual(abs(mc["both"] - f["rules"][rule]["mean_b_squared"]), 4 * mc["se"], (name, rule))  # se = 0 when no eye fails

    def test_disparity_of_the_best_shift(self):
        f = self.out["films"]["hex12"]
        M, s = self.out["inputs"]["M"], f["s_mm"]
        self.assertAlmostEqual(f["jump_arcmin"], load_json("image_jump.json")["films"]["in_use_2"]["jump_arcmin"], places=12)
        # the best shift puts one eye's holes at the centres of the other eye's triangles of holes
        self.assertAlmostEqual(f["rules"]["strict"]["shift_disparity_arcmin"], M * 1e-3 * s / np.sqrt(3) / ARCMIN, delta=0.05)

    def test_vertical_step_is_stored(self):
        """The stored step: the vertical part is at least 4.9' everywhere and jumps by 14.7' at a change of hole."""
        f = self.out["films"]["hex12"]
        r = f["rules"]["strict"]
        v = r["disparity_steps"]["vertical"]
        mu = r["shift_disparity_arcmin"]
        self.assertAlmostEqual(v["constant_arcmin"], r["disparity_at_best"]["all_positions"]["vertical_rows_horizontal"]["median"], places=9)
        self.assertAlmostEqual(v["constant_arcmin"], mu / 2, delta=0.01)
        self.assertAlmostEqual(v["largest_step_arcmin"], 1.5 * mu, delta=0.01)
        self.assertAlmostEqual(v["largest_step_arcmin"], 14.7, delta=0.05)
        self.assertEqual(len(v["levels_arcmin"]), 2)
        self.assertLess(v["levels_arcmin"][0], 0.0)
        self.assertGreater(v["levels_arcmin"][1], 0.0)

    def test_earlier_values_are_unchanged(self):
        """Without the disparity steps and the meta block, the file is the one written before the steps were added."""
        out = json.loads(json.dumps(self.out))
        out.pop("meta")
        for f in out["films"].values():
            for r in f["rules"].values():
                r.pop("disparity_steps", None)
        self.assertEqual(hashlib.sha256(json.dumps(out).encode()).hexdigest(),
                         "6090f49793699d6a0d5e5d7ce02ae2232a6fceac48a6478b2486a74c63beebfc")


if __name__ == "__main__":
    unittest.main()
