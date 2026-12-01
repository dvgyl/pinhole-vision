"""Ring and sieve apertures, and propagation from the film to the pupil (pinhole_vision.zones).

Set SLOW=1 to add one letter-acuity cell.
"""
import ast, hashlib, json, os, unittest
from pathlib import Path
import numpy as np
from scipy import ndimage
from pinhole_vision import STANDARD_GRID, Eye, Observer, lattice, sample_offsets, spacing, watson_yellott
from pinhole_vision import zones
from pinhole_vision.film import lens_area
from pinhole_vision.optics import LAM0_UM, POLY_L, POLY_W

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests" / "golden.json").read_text())
SLOW = os.environ.get("SLOW") == "1"


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def focus_efficiency(M, p, design_power, vertex_mm, propagate_field):
    """Share of the light on the pupil that a full binary zone plate sends to the centre of the corrected image."""
    d = 2 * np.sqrt(LAM0_UM / design_power)
    z = zones.Zones(d, zones.zone_radii(design_power, d, 12, 0.5), "none")
    P1, _ = zones.psf(STANDARD_GRID, Eye(M, p, sce_rho=0.0, vertex_mm=vertex_mm), np.zeros((1, 2)), z, propagate_field=propagate_field)
    P0, _ = zones.psf(STANDARD_GRID, Eye(0.0, p, sce_rho=0.0), np.zeros((1, 2)), zones.Zones(p + 1.0), propagate_field=False)
    n = STANDARD_GRID.n // 2
    return P1[n, n] / P0[n, n]


class Geometry(unittest.TestCase):
    def test_ring_radii_follow_the_zones_of_the_focus_error(self):
        """Radii from an earlier, independent calculation: -2 D with a 0.9 mm disc and -4 D with a 0.7 mm disc, +-0.4 pi."""
        want = (((0.738, 0.876), (1.049, 1.150), (1.287, 1.370)), ((0.532, 0.628),))
        for (M, d, n), w in zip(((2.0, 0.9, 3), (4.0, 0.7, 1)), want):
            np.testing.assert_allclose(zones.zone_radii(M, d, n, 0.4), w, atol=6e-4)
        self.assertAlmostEqual(zones.film_power(2.0, 15.0), 2.0 / 0.97)

    def test_open_area(self):
        z = zones.Zones.design(4.0, 0.7, 2, 0.4, "none")
        exact = np.pi * 0.35**2 + sum(np.pi * (ro**2 - ri**2) for ri, ro in z.rings)
        self.assertAlmostEqual(z.open_area() / exact, 1.0, delta=0.002)
        bars = 3 * 0.03 * sum(ro - ri for ri, ro in z.rings)
        self.assertAlmostEqual((exact - zones.Zones(z.d, z.rings, "spokes").open_area()) / bars, 1.0, delta=0.1)
        sieve = zones.Zones(z.d, z.rings, "sieve")
        holes = sum(int(np.pi * (ri + ro) // (ro - ri + 0.03)) * np.pi * (ro - ri) ** 2 / 4 for ri, ro in z.rings)
        self.assertAlmostEqual(sieve.open_area() / (np.pi * 0.35**2 + holes), 1.0, delta=0.01)

    def test_film_stays_in_one_piece(self):
        """The opaque film around a three-ring cluster is one piece with spokes or a sieve, and four pieces without."""
        for support, pieces in (("none", 4), ("spokes", 1), ("sieve", 1)):
            _, _, m = zones.Zones.design(6.0, 0.6, 3, 0.2, support).local(0.002)
            self.assertEqual(ndimage.label(m < 0.5)[1], pieces, support)

    def test_light_matches_the_lens_area_of_a_disc(self):
        offs = np.array([[0.0, 0.0], [0.6, 0.0], [1.2, 0.3], [1.5, 0.4]])
        got = zones.light(np.zeros((1, 2)), offs, 2.8, zones.Zones(0.9), rho=0.0)[:, 0]
        want = lens_area(1.4, 0.45, np.hypot(offs[:, 0], offs[:, 1]))
        np.testing.assert_allclose(got, want, rtol=0.01)


class Propagation(unittest.TestCase):
    def test_projection_without_rings_is_the_library(self):
        """With no rings and no propagation, zones.psf gives the golden arrays of optics.psf bit for bit."""
        s12 = spacing("tri", 0.12, 0.9); p12 = watson_yellott(4000 * 0.12, 1000)
        hexc = lattice("tri", s12, extent=6 * s12 + 6, seed=5); hexoff = sample_offsets("tri", s12, n=36, seed=11)[3]
        cases = {"hole_M2_d0.9": (Eye(2.0, 6.5), np.array([[0.0, 0.0]]), (0.0, 0.0)),
                 "hole_M2_d0.9_off1.5": (Eye(2.0, 5.9), np.array([[1.5, 0.0]]), (0.0, 0.0)), "hex12_M2_q3": (Eye(2.0, p12), hexc, hexoff)}
        for name, (eye, c, off) in cases.items():
            P, t = zones.psf(STANDARD_GRID, eye, c, zones.Zones(0.9), off, POLY_L, POLY_W, propagate_field=False)
            self.assertEqual(h(P), GOLDEN[f"psf:{name}"], name)
            self.assertEqual(float(t), GOLDEN[f"throughput:{name}"], name)

    def test_round_trip(self):
        X, Y = STANDARD_GRID.coords()
        H = zones.film_mask(X, Y, STANDARD_GRID.dx, np.array([[0.2, -0.1]]), zones.Zones.design(4.0, 0.7, 1, 0.4, "sieve"))
        back = zones.propagate(zones.propagate(H, STANDARD_GRID.dx, 5.55e-4, 15.0), STANDARD_GRID.dx, 5.55e-4, -15.0)
        np.testing.assert_allclose(back, H, atol=1e-12)

    def test_zone_plate_focuses_one_over_pi_squared(self):
        """Check 1. A full zone plate sends 1/pi^2 of the light on the pupil into the corrected focus, in the pupil plane
        and at the film. At the film it does so only with the spectacle vertex rule M/(1 - vM), which fixes the
        direction of propagation."""
        for M, p in ((1.0, 6.0), (2.0, 4.0)):
            self.assertAlmostEqual(focus_efficiency(M, p, M, 15.0, False) * np.pi**2, 1.0, delta=0.1)
            self.assertAlmostEqual(focus_efficiency(M, p, zones.film_power(M, 15.0), 15.0, True) * np.pi**2, 1.0, delta=0.1)
        self.assertLess(focus_efficiency(2.0, 4.0, 2.0 / (1 + 2e-3 * 15.0), 15.0, True) * np.pi**2, 0.6)

    @unittest.skipUnless(SLOW, "SLOW=1")
    def test_no_rings_reads_like_the_stored_single_hole(self):
        """Check 2 at the level of letters: -2 D, 0.9 mm, 120 cd/m2, behind a pupil of 2.77 mm instead of 6.5 mm."""
        grid = json.loads((ROOT / "results" / "acuity_grid.json").read_text())
        res = {ast.literal_eval(k): v for k, v in grid["results"].items()}
        obs = Observer.from_kappa(json.loads((ROOT / "results" / "kappa.json").read_text())["kappa"])
        img = zones.retinal_image(Eye(2.0, 2.77), np.zeros((1, 2)), zones.Zones(0.9), propagate_field=False)
        a = obs.acuity(img, 120.0)
        want = res[("single", grid["MS"].index(2.0), grid["DS"].index(0.9))][grid["LS"].index(120.0)]
        self.assertEqual((a.fixed, a.ideal, a.censored), (want[0], want[1], bool(want[2])))


if __name__ == "__main__":
    unittest.main()
