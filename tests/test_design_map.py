"""Checks of the design map (studies/design_map.py) and its stored result."""
import unittest
import numpy as np
from pinhole_vision import transmission, watson_yellott
from pinhole_vision import pattern as pt
from studies import design_map as dm
from studies._shared import load_json
from studies.floor_scale import code_version
from studies.pupil_sensitivity import category


class ClosedForm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.I = dm.inputs()

    def test_solution_is_self_consistent(self):
        I = self.I
        for off in I["offsets"].values():
            T, p, s = dm.solve(0.9, lambda q: pt.first_shell_hex(q, I["rho_sce"]), off, I["luminance"], I["area_deg2"])
            self.assertAlmostEqual(p, float(watson_yellott(I["luminance"] * T, I["area_deg2"])) + off, places=12)
            self.assertAlmostEqual(s, pt.first_shell_hex(p, I["rho_sce"]) * p, places=12)
            self.assertAlmostEqual(T, float(transmission("tri", s, 0.9)), places=12)

    def test_wider_pupil_gives_less_light(self):
        I = self.I
        k = lambda q: I["coverage_k"]
        T = [dm.solve(0.9, k, off, I["luminance"], I["area_deg2"])[0] for off in (0.0, 0.5, 1.2)]
        self.assertTrue(T[0] > T[1] > T[2])

    def test_double_image_and_jumps_match_image_jump(self):
        """M s and 4 / (pi s) at the stored spacings of image_jump.json."""
        films = load_json("image_jump.json")["films"]
        for f in films.values():
            row = dm.describe(self.I, f["M"], f["d"], 0.1, 3.0, f["s"])
            self.assertAlmostEqual(row["double_arcmin"], f["jump_arcmin"], places=9)
            if f["crofton_per_mm"] is not None:
                self.assertAlmostEqual(row["jumps_per_mm"], f["crofton_per_mm"], places=12)

    def test_offsets_come_from_the_array_tests(self):
        self.assertEqual(self.I["offsets"]["formula"], 0.0)
        self.assertEqual(set(self.I["offsets"]) - {"formula"}, {"kim2017_multi", "kim2017_single", "kim2014_multi"})


class ResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_json("design_map.json")

    def test_written_by_this_code(self):
        for f in ("studies/design_map.py", "pinhole_vision/pattern.py"):
            self.assertEqual(self.r["meta"]["code"][f], code_version(f)[f], f)
        for f in ("studies/array_tests.py", "studies/pattern_theory.py"):
            self.assertEqual(self.r["meta"]["read_code"][f], code_version(f)[f], f)

    def test_t45_criterion_and_verdict(self):
        t = self.r["T45"]
        for k, v in dm.TESTS["T45"].items():
            self.assertEqual(t[k], v)
        self.assertEqual(t["largest_difference"], max(abs(r["T_difference"]) for r in t["rows"]))
        self.assertEqual(t["passed"], t["largest_difference"] <= t["tolerance"])

    def test_t45_rows_reproduce(self):
        I = dm.inputs()
        rr = load_json("ripple_rule.json")
        for row in self.r["T45"]["rows"][:2]:
            T, p, s = dm.solve(rr[str(row["M"])]["d"], lambda q: pt.first_shell_hex(q, I["rho_sce"]), 0.0, I["luminance"], I["area_deg2"])
            self.assertAlmostEqual(T, row["T"], places=12)
            self.assertEqual(row["stored_T"], rr[str(row["M"])]["best"]["T"])

    def test_map_is_ordered(self):
        m = self.r["map"]
        for b in m.values():
            for o in b.values():
                for rule in o.values():
                    self.assertTrue(np.all(np.diff(rule["T"]) < 0))  # more myopia, smaller hole, less light
                    self.assertEqual(rule["category"], [category(T) for T in rule["T"]])
        fit = m["fit"]["formula"]
        self.assertTrue(np.all(np.array(fit["coverage"]["T"]) < np.array(fit["brightness"]["T"])))  # coverage spacing is wider
        self.assertTrue(np.all(np.array(m["natural_max"]["formula"]["brightness"]["T"]) < np.array(fit["brightness"]["T"])))  # larger b, smaller hole


if __name__ == "__main__":
    unittest.main()
