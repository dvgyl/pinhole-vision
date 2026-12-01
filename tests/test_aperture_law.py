"""Checks of the aperture-law study: the optics helpers, the fits, the digitized data and the result file."""
import codecs, json, unittest
from pathlib import Path
import numpy as np
from studies import aperture_law as al
from studies._shared import load_json
from studies.floor_scale import law_mar

A, B = 0.486, 0.155
ROOT = Path(__file__).resolve().parents[1]
# Words that no project file may contain, kept in rot13 so that this file does not contain them either.
FORBIDDEN = [codecs.decode(w, "rot13") for w in ("vlcg", "gbheanzrag", "whebe", "ercbeg")]


class Optics(unittest.TestCase):
    def test_entrance_pupil_of_le_grand_eye(self):
        """The iris of the Le Grand eye (3.6 mm deep) has its entrance pupil 3.038 mm deep, enlarged about 1.13 times."""
        scale, pos = al.entrance_scale(3.6)
        self.assertAlmostEqual(pos, 3.038, delta=0.003)
        self.assertAlmostEqual(scale, 1.13, delta=0.005)

    def test_deeper_aperture_looks_larger(self):
        scales = [al.entrance_scale(z)[0] for z in (0.2, 3.6, 4.75, 5.25)]
        self.assertTrue(np.all(np.diff(scales) > 0))
        self.assertLess(scales[0], 1.01)  # an aperture just under the corneal surface is barely enlarged

    def test_law_without_floor_is_the_grid_law(self):
        for d, M in ((0.5, 0.0), (0.9, 2.0), (1.6, 3.0), (2.0, 5.0)):
            self.assertAlmostEqual(float(al.law_logmar(M, d, B, 0.0, A)), float(np.log10(law_mar(d, M, A, B))), places=12)

    def test_floor_only_acts_near_focus(self):
        near = al.law_logmar(0.0, 1.6, B, 1.0, A) - al.law_logmar(0.0, 1.6, B, 0.0, A)
        far = al.law_logmar(5.0, 1.6, B, 1.0, A) - al.law_logmar(5.0, 1.6, B, 0.0, A)
        self.assertGreater(near, 0.2)
        self.assertLess(far, 0.02)


class Fits(unittest.TestCase):
    def test_fit_recovers_b_and_centre(self):
        x = np.arange(-3.0, 2.01, 0.5)
        y = al.law_logmar(np.abs(x - 0.3), 1.6, 0.21, 1.0, A)
        b, c, rms = al.fit_b(x, y, 1.6, 1.0, A, centre=True)
        self.assertAlmostEqual(b, 0.21, places=6)
        self.assertAlmostEqual(c, 0.3, places=6)
        self.assertLess(rms, 1e-8)

    def test_range_of_the_law_matches_its_crossings(self):
        x = np.linspace(-4, 4, 80001)
        y = al.law_logmar(np.abs(x), 1.36, B, 1.0, A)
        hi, lo = al.crossings(x[::-1], y[::-1], 0.2)
        self.assertAlmostEqual(hi - lo, al.law_range(0.2, 1.36, B, 1.0, A), delta=2e-4)
        self.assertAlmostEqual(al.law_range(0.2, 1.36, B, 1.0, A), 3.39, delta=0.01)  # the plan: 3.39 D at 0.0 logMAR

    def test_blur_slope_of_pure_blur(self):
        L = np.arange(0.0, 3.01, 0.5)
        y = np.log10(np.hypot(1.0, 1.7 * L))
        self.assertAlmostEqual(al.blur_slope(L, y, 0.0, 0.5, 2.5), 1.7, places=10)


class Data(unittest.TestCase):
    def test_two_digitizations_agree(self):
        inl = al.read_csv("U_inlay.csv")
        for k in ("pre", "post"):
            seen = inl[f"{k}_B_hidden"] == 0
            self.assertLess(np.max(np.abs(inl[f"{k}_A"] - inl[f"{k}_B"])[seen]), 0.015)
        lens = al.read_csv("U_lens.csv")
        self.assertLess(np.max(np.abs(lens["lens_eyes_A"] - lens["lens_eyes_B"])), 0.005)
        ao = al.read_csv("U_aopupil.csv")
        for k in ("d2", "d5"):
            self.assertLess(np.max(np.abs(ao[f"{k}_A"] - ao[f"{k}_B"])), 0.005)
        tb = al.read_csv("U_tabernero.csv")
        for k in ("d1p5", "d4"):
            self.assertLess(np.max(np.abs(tb[f"{k}_A"] - tb[f"{k}_B"])), 0.035)  # read by eye

    def test_numbers_stated_in_the_sources(self):
        lens = al.read_csv("U_lens.csv")
        y = al.value(lens, "lens_eyes_A", "lens_eyes_B")
        self.assertAlmostEqual(al.crossings(lens["lens_D"], y, 0.2)[1], -1.99, delta=0.03)  # FDA text
        ao = al.read_csv("U_aopupil.csv")
        d2, d5 = al.value(ao, "d2_A", "d2_B"), al.value(ao, "d5_A", "d5_B")
        focus = ao["defocus_D"] == 0
        self.assertAlmostEqual(float(d2[focus][0]), 0.012, delta=0.005)
        self.assertAlmostEqual(float(d5[focus][0]), -0.218, delta=0.005)
        self.assertAlmostEqual(float(d2.mean()), 0.061, delta=0.005)

    def test_metadata_reads_as_json(self):
        info = json.loads((al.DATA / "U.yaml").read_text())
        self.assertIsNone(info["sets"]["inlay"]["pupil_fda"]["measured_mean_mm"])
        for f in al.FILES[1:]:
            self.assertTrue((al.DATA / f).exists(), f)


class Result(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stored = load_json("aperture_law.json")
        cls.fresh = json.loads(json.dumps(al.run(), default=float))

    def test_result_file_matches_a_rerun(self):
        self.assertEqual(self.fresh, self.stored)

    def test_statuses_follow_the_criteria(self):
        t = self.stored["tests"]
        self.assertEqual(t["T34_slope_ratio"]["status"], "no data")
        p = t["T35_fixed_constants"]
        self.assertEqual(p["status"], "pass" if p["plan"]["rms_0p5_to_2p5"] <= 0.10 else "fail")
        q = t["T36_lens_range"]
        self.assertEqual(q["status"], "pass" if abs(q["plan_1.36"]["law_D"] - q["measured_D"]) <= 0.5 else "fail")
        r = t["T37_one_constant"]
        within = {n: abs(b / r["common_b"] - 1) <= 0.25 for n, b in r["b"].items()}
        self.assertEqual(within, r["within"])
        self.assertEqual(r["status"], "pass" if all(within.values()) else "fail")

    def test_headline_range_spans_the_measured_b(self):
        r = self.stored["tests"]["T37_one_constant"]
        grid = self.stored["headline"]["grid"]["myopia_limit_2020"]
        lo, hi = r["headline_range"]["myopia_limit_2020"]
        self.assertAlmostEqual(lo, grid * self.stored["inputs"]["b"] / r["b_range"][1], places=10)  # limit scales as 1/b
        self.assertAlmostEqual(hi, grid * self.stored["inputs"]["b"] / r["b_range"][0], places=10)

    def test_excluded_sets_stay_out_of_t37(self):
        r = self.stored["tests"]["T37_one_constant"]
        for n, f in self.stored["sets"].items():
            self.assertEqual(n in r["b"], f["included"])
            if not f["included"]:
                self.assertTrue(f["excluded"])

    def test_no_tournament_words_in_project_files(self):
        files = [ROOT / "studies" / "aperture_law.py"] + [ROOT / "data" / f for f in al.FILES]
        for f in files:
            text = f.read_text().lower()
            for word in FORBIDDEN:
                self.assertNotIn(word, text, f"{f.name} mentions {word}")


if __name__ == "__main__":
    unittest.main()
