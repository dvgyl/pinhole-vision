"""Checks of the stripe limit, the two-term law, the ghost-free ranking, the pupil sensitivity, the Kim 2017 split and
the image jump.

The quick studies must reproduce their result files. The slow studies (ghost_free_case, kim_split) are checked from the
raw values they store; SLOW=1 also recomputes one position of each.
"""
import ast, json, os, unittest, warnings
import numpy as np
from pinhole_vision import ARCMIN, POLY_L, STANDARD_GRID, Eye, first_crossing, psf
from pinhole_vision.optics import LAM0_UM, aperture
from studies import floor_scale, ghost_free_case, image_jump, kim_split, pupil_sensitivity
from studies._shared import HOLLADAY, load_json, load_keyed, observer

SLOW = os.environ.get("SLOW") == "1"


def dumps(x):
    return json.dumps({k: v for k, v in x.items() if k != "meta"}, default=float)


def stored(name):
    return load_json(name)


class StripeLimit(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore", RuntimeWarning)

    def test_limit_is_half_the_cutoff_period(self):
        for d in (0.5, 0.9, 1.0, 2.0):
            self.assertAlmostEqual(floor_scale.stripe_floor(d), np.log10(30 / floor_scale.stripe_cutoff_cpd(d)), places=12)
        self.assertAlmostEqual(floor_scale.stripe_cutoff_cpd(0.9), 28.30, places=2)
        self.assertAlmostEqual(10 ** floor_scale.stripe_floor(0.9) * 20, 21.2, places=1)  # 20/21

    def test_transfer_function_is_zero_between_one_hole_and_the_next(self):
        """Two 0.9 mm holes 2.5 mm apart, defocused: the OTF vanishes between d/lambda and (s - d)/lambda."""
        g, d, s = STANDARD_GRID, 0.9, 2.5
        P, _ = psf(g, Eye(2.0, 6.0), centers=np.array([[-s / 2, 0.0], [s / 2, 0.0]]), d=d, lams=(LAM0_UM,), weights=(1.0,))
        o = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(P)))); o /= o.max()
        f = (np.arange(g.n) - g.n / 2) * g.dfreq_cpd(); R = np.hypot(*np.meshgrid(f, f))
        edge = 2 * g.dx / (LAM0_UM * 1e-3) * np.pi / 180  # two pixels of soft hole edge, in cpd
        gap = (R > floor_scale.stripe_cutoff_cpd(d) + edge) & (R < floor_scale.stripe_cutoff_cpd(s - d) - edge)
        inside = R < floor_scale.stripe_cutoff_cpd(d) / 2
        self.assertLess(o[gap].max(), 1e-9)
        self.assertGreater(o[inside].max(), 0.1)

    def test_claim_p_a(self):
        res = stored("floor_scale.json")["stripe_limit"]
        HP = load_json("acuity_grid.json")["HP"]
        margins = [floor_scale.stripe_floor(p) - HOLLADAY[0.0][j] for j, p in enumerate(HP) if p <= floor_scale.TEST_HOLE]
        self.assertEqual(len(margins), res["test"]["cells"])
        self.assertAlmostEqual(max(margins), res["test"]["worst"], places=12)
        self.assertEqual(res["test"]["passed"], max(margins) <= floor_scale.P_A_MARGIN)

    def test_grating_cutoff_stays_below_the_hole_cutoff(self):
        res = stored("floor_scale.json")
        lam_min = min(POLY_L)
        for c in res["stripe_limit"]["cells"]:
            if "grating_cpd" in c:
                self.assertLessEqual(c["grating_cpd"], floor_scale.stripe_cutoff_cpd(c["d"], lam_min))
        for v in res["headline"]["grating_design_hole_cpd"].values():
            self.assertLessEqual(v, floor_scale.stripe_cutoff_cpd(0.9, lam_min))

    def test_capping_never_lowers_acuity(self):
        for f in stored("floor_scale.json")["headline"]["films"].values():
            self.assertTrue(f["cap_holds"])
            for reader in ("sharp", "bound"):
                for stat in ("mean", "p90"):
                    self.assertGreaterEqual(f[f"{reader}_{stat}_capped"], f[f"{reader}_{stat}"])

    def test_result_reproduces(self):
        self.assertEqual(dumps(floor_scale.run()), dumps(stored("floor_scale.json")))


class TwoTermLaw(unittest.TestCase):
    def test_best_hole_is_the_minimum_of_the_law(self):
        a, b = 0.49, 0.155
        ds = np.linspace(0.2, 3.0, 28001)
        for M in (1.0, 2.0, 4.0):
            mar = np.array([floor_scale.law_mar(d, M, a, b) for d in ds])
            d_best, lm_best = floor_scale.law_best(M, a, b)
            self.assertAlmostEqual(ds[np.argmin(mar)], d_best, places=3)
            self.assertAlmostEqual(np.log10(mar.min()), lm_best, places=6)

    def test_claim_p_b_verdict(self):
        law = stored("floor_scale.json")["two_term_law"]
        f, t = law["fit"], law["test"]
        self.assertEqual(f["cells"], 21)
        self.assertAlmostEqual(f["c"], f["a"] / f["b"], places=12)
        self.assertEqual(t["passed"], f["rms"] <= t["max_rms"] and t["c_range"][0] <= f["c"] <= t["c_range"][1])
        r = np.array([x["law"] - x["measured"] for x in f["residuals"]])
        self.assertAlmostEqual(float(np.sqrt(np.mean(r**2))), f["rms"], places=12)


class PupilSensitivity(unittest.TestCase):
    def test_categories(self):
        cat = pupil_sensitivity.category
        self.assertEqual([cat(T) for T in (0.9, 0.5, 0.3, 0.18, 0.12, 0.08, 0.05, 0.03)], [0, 1, 2, 3, 3, 4, 4, None])

    def test_formula_pupil_reproduces_the_darkness_rule(self):
        res, rip = stored("pupil_sensitivity.json")["prescriptions"], stored("ripple_rule.json")
        for M, r in rip.items():
            got = res[M]["+0.0"]
            for k, v in r["best"].items():
                self.assertEqual(got[k], v, (M, k))

    def test_wider_pupil_darker_film(self):
        for M, r in stored("pupil_sensitivity.json")["prescriptions"].items():
            self.assertLess(r["+0.3"]["T"], r["+0.0"]["T"], M)
            self.assertLess(r["+0.0"]["T"], r["-0.3"]["T"], M)
            self.assertFalse(any(r[sh]["at_grid_edge"] for sh in ("-0.3", "+0.0", "+0.3")), M)

    def test_result_reproduces(self):
        warnings.simplefilter("ignore", RuntimeWarning)
        self.assertEqual(dumps(pupil_sensitivity.run()), dumps(stored("pupil_sensitivity.json")))


class ImageJump(unittest.TestCase):
    def test_hexagonal_films_follow_crofton(self):
        for k, f in stored("image_jump.json")["films"].items():
            if f["crofton_per_mm"] is not None:
                self.assertLess(abs(f["changes_per_mm"] - f["crofton_per_mm"]), 4 * f["changes_per_mm_se"] + 0.002, k)

    def test_jump_angle(self):
        f = stored("image_jump.json")["films"]["in_use_2"]
        self.assertAlmostEqual(f["jump_arcmin"], 2.0 * f["s"] * 1e-3 / ARCMIN, places=12)

    def test_result_reproduces(self):
        self.assertEqual(dumps(image_jump.run()), dumps(stored("image_jump.json")))


class GhostFree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = stored("ghost_free_case.json")

    def setUp(self):
        warnings.simplefilter("ignore", RuntimeWarning)

    def test_film_geometry_matches_the_stored_grid(self):
        R = load_keyed("acuity_grid.json")
        for lat, T in ghost_free_case.FILMS:
            if T in (0.10, 0.14):
                continue
            for q in range(36):
                g = ghost_free_case.position(lat, T, q)
                if not g["empty"]:
                    self.assertEqual(float(g["w"].max() / g["w"].sum()), R[("array", T, lat, q)][3], (lat, T, q))

    def test_modelled_values_are_the_stored_values(self):
        for lat, T in ghost_free_case.FILMS:
            self.assertEqual(self.res["raw"][ghost_free_case.name(lat, T)]["modelled"], ghost_free_case.with_ghosts(lat, T))

    def test_reused_positions_have_the_same_pupil_function(self):
        r = self.res["raw"]["tri_12"]
        for q in [q for q, h in enumerate(r["how"]) if h == "reused"][:2]:
            g = ghost_free_case.position("tri", 0.12, q); eye = Eye(ghost_free_case.M, g["p"])
            for lam in POLY_L:
                sc = lam / LAM0_UM
                np.testing.assert_array_equal(aperture(STANDARD_GRID, eye, g["c"], 0.9, g["off"], sc),
                                              aperture(STANDARD_GRID, eye, g["c"][g["k"]:g["k"] + 1], 0.9, g["off"], sc))

    def test_curves_give_the_stored_thresholds(self):
        sizes = observer().settings.sizes
        for n, r in self.res["raw"].items():
            for q, c in r["curves"].items():
                self.assertEqual(first_crossing(sizes, c), r["ghost_free"][int(q)], (n, q))

    def test_summary_from_stored_raw(self):
        got = ghost_free_case.summarize(self.res["raw"], ghost_free_case.ripples(), observer().settings.hi)
        self.assertEqual(json.dumps(got, default=float), json.dumps(self.res["summary"], default=float))

    def test_claim_p_e_verdict(self):
        s = self.res["summary"]; f = s["films"]; ref = f[s["test"]["design"]]
        dom = [n for n, v in f.items() if v["ghost_free"]["p90"] < ref["ghost_free"]["p90"] and v["ripple"] < ref["ripple"]]
        self.assertEqual(s["test"]["passed"], not dom)

    @unittest.skipUnless(SLOW, "SLOW=1")
    def test_one_position_recomputes(self):
        r = self.res["raw"]["tri_12"]; q = r["how"].index("computed")
        _, (v, curve) = ghost_free_case.job(("tri", 0.12, q))
        self.assertEqual(v, r["ghost_free"][q]); self.assertEqual(curve, r["curves"][str(q)])


class KimSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = stored("kim_split.json")
        cls.KM = load_json("acuity_grid.json")["KM"]

    def test_cohort_matches_the_published_refractions(self):
        co = kim_split.cohort()
        self.assertEqual(len(co["se"]), 36)
        self.assertAlmostEqual(co["se_mean"], -2.70, delta=0.005)
        self.assertAlmostEqual(co["se_sd"], 2.30, delta=0.005)
        self.assertEqual(co["beta"], self.res["summary"]["cohort"]["beta"])

    def test_curves_give_the_stored_thresholds(self):
        sizes = observer().settings.sizes; R = load_keyed("acuity_grid.json")
        for key, c in self.res["curves"].items():
            arm, M, q = ast.literal_eval(key)
            self.assertEqual(first_crossing(sizes, c), R[("kim", arm, M, q)][0], key)

    def test_summary_from_stored_curves(self):
        got = kim_split.summarize(self.KM, load_keyed("acuity_grid.json"), self.res["curves"], observer().settings.sizes)
        self.assertEqual(json.dumps(got, default=float), json.dumps(self.res["summary"], default=float))

    @unittest.skipUnless(SLOW, "SLOW=1")
    def test_one_curve_recomputes(self):
        _, c = kim_split.job(("multi", 1.0, 3))
        self.assertEqual(c, self.res["curves"][repr(("multi", 1.0, 3))])


if __name__ == "__main__":
    unittest.main()
