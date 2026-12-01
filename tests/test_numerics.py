"""The library reproduces the reference numbers bit for bit: golden array hashes and stored acuity cells.

golden.json holds hashes from the original implementation. Set SLOW=1 to add calibration and the film cells.
"""
import ast, hashlib, json, os, unittest
from pathlib import Path
import numpy as np
from pinhole_vision import (CELL_AREA, STANDARD_GRID, Eye, Observer, counts, cutoff_cpd, field_weights, lattice, psf, radial_mtf,
                            retinal_image, sample_offsets, spacing, watson_yellott, weights)
from pinhole_vision.film import lens_area
from pinhole_vision.observer import csf_neural
from pinhole_vision.optics import POLY_L, POLY_W

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests" / "golden.json").read_text())
SLOW = os.environ.get("SLOW") == "1"


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def stored():
    grid = json.loads((ROOT / "results" / "acuity_grid.json").read_text())
    return grid, {ast.literal_eval(k): v for k, v in grid["results"].items()}


def observer():
    return Observer.from_kappa(json.loads((ROOT / "results" / "kappa.json").read_text())["kappa"])


class Golden(unittest.TestCase):
    def test_psf_and_throughput(self):
        s12 = spacing("tri", 0.12, 0.9); p12 = watson_yellott(4000 * 0.12, 1000)
        hexc = lattice("tri", s12, extent=6 * s12 + 6, seed=5); hexoff = sample_offsets("tri", s12, n=36, seed=11)[3]
        cases = {"naked_M2_p4": dict(eye=Eye(2.0, 4.0)), "hole_M2_d0.9": dict(eye=Eye(2.0, 6.5), centers=np.array([[0.0, 0.0]]), d=0.9),
                 "hole_M2_d0.9_off1.5": dict(eye=Eye(2.0, 5.9), centers=np.array([[1.5, 0.0]]), d=0.9),
                 "hex12_M2_q3": dict(eye=Eye(2.0, p12), centers=hexc, d=0.9, offset=hexoff)}
        for name, kw in cases.items():
            P, t = psf(STANDARD_GRID, kw["eye"], centers=kw.get("centers"), d=kw.get("d"), offset=kw.get("offset", (0, 0)), lams=POLY_L, weights=POLY_W)
            self.assertEqual(h(P), GOLDEN[f"psf:{name}"], name)
            self.assertEqual(float(t), GOLDEN[f"throughput:{name}"], name)
            if name == "hole_M2_d0.9":
                f, m = radial_mtf(P, STANDARD_GRID)
                self.assertEqual(h(m), GOLDEN["radial_mtf:hole_M2_d0.9"]); self.assertEqual(h(f), GOLDEN["radial_mtf_freq"])
                self.assertEqual(float(cutoff_cpd(f, m, 120.0 * t)), GOLDEN["cutoff_cpd:hole_M2_d0.9_L120"])

    def test_geometry(self):
        s12 = spacing("tri", 0.12, 0.9); p12 = watson_yellott(4000 * 0.12, 1000)
        hexc = lattice("tri", s12, extent=6 * s12 + 6, seed=5)
        self.assertEqual(h(hexc), GOLDEN["lattice:tri"])
        self.assertEqual(h(lattice("random", s12, extent=6 * s12 + 6, seed=5)), GOLDEN["lattice:random"])
        self.assertEqual(h(lattice("square", 2.302, extent=20, seed=0)), GOLDEN["lattice:square"])
        self.assertEqual(h(sample_offsets("tri", s12, n=36, seed=11)[3]), GOLDEN["sample_offsets:tri"])
        self.assertEqual(h(sample_offsets("square", 2.302, n=36, seed=11)), GOLDEN["sample_offsets:square"])
        offs = np.random.default_rng(2).uniform(0, 1, (500, 2)) * np.array([s12, s12 * np.sqrt(3)])
        self.assertEqual(h(weights(hexc, offs, p12, 0.9)), GOLDEN["weights:hex12"])
        self.assertEqual(h(counts(hexc, offs, p12)), GOLDEN["counts:hex12"])
        self.assertEqual(h(lens_area(1.4, 0.45, np.linspace(0, 2, 101))), GOLDEN["lens_area"])
        self.assertEqual(float(watson_yellott(480.0, 1000)), GOLDEN["watson_yellott:480"])
        self.assertEqual(h(csf_neural(np.linspace(0.5, 60, 50), 300.0)), GOLDEN["csf_neural"])
        self.assertEqual(h(field_weights((64, 96), 40.0, 2.0, p12, 0.9, hexc, offset=(0.4, 0.25))), GOLDEN["field_weights:hex12"])

    def test_cell_area_is_read_only(self):
        with self.assertRaises(TypeError):
            CELL_AREA["tri"] = 1.0


class StoredCells(unittest.TestCase):
    """Recompute cells of results/acuity_grid.json with the observer built from results/kappa.json."""

    @classmethod
    def setUpClass(cls):
        cls.grid, cls.res = stored()
        cls.obs = observer()

    def check(self, key, got, want):
        self.assertEqual(float(got[0]), want[0], key); self.assertEqual(float(got[1]), want[1], key); self.assertEqual(bool(got[2]), bool(want[2]), key)

    def test_kappa_matches_the_grid(self):
        self.assertEqual(self.obs.kappa, self.grid["kappa"])

    def test_single_hole_minus2_0p9_room_light(self):
        i, j = self.grid["MS"].index(2.0), self.grid["DS"].index(0.9)
        img = retinal_image(Eye(2.0, 6.5), np.array([[0.0, 0.0]]), 0.9)
        self.check(("single", i, j), self.obs.acuity(img, 120.0), self.res[("single", i, j)][self.grid["LS"].index(120.0)])

    def test_naked_eye_minus2_sun(self):
        i, k = self.grid["MS"].index(2.0), self.grid["LS"].index(4000.0)
        p = watson_yellott(4000.0, 1000)
        want = self.res[("naked", i, k)]
        self.check(("naked", i, k), self.obs.acuity(retinal_image(Eye(2.0, p)), 4000.0), want)
        self.assertEqual(p, want[3])

    @unittest.skipUnless(SLOW, "SLOW=1")
    def test_hexagonal_film_position(self):
        T, q, M, L, d = 0.12, 3, 2.0, 4000.0, 0.9
        s = spacing("tri", T, d); p = watson_yellott(L * T, 1000)
        c = lattice("tri", s, extent=6 * s + 6, seed=5); off = sample_offsets("tri", s, n=36, seed=11)[q]
        img = retinal_image(Eye(M, p), c, d, off)
        want = self.res[("array", T, "tri", q)]
        self.check(("array", T, "tri", q), self.obs.acuity(img, L), want)
        self.assertEqual(img.main_share, want[3])

    @unittest.skipUnless(SLOW, "SLOW=1")
    def test_calibration_reproduces_kappa(self):
        self.assertEqual(Observer.calibrated().kappa, self.obs.kappa)


if __name__ == "__main__":
    unittest.main()
