"""The quick studies reproduce their committed result files (about a minute)."""
import json, unittest, warnings
import numpy as np
from studies import geometry_T, geometry_scan, ripple_rule, threshold_rule, view_ripple
from studies._shared import RESULTS


def committed(name):
    return (RESULTS / name).read_text()


class Studies(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore", RuntimeWarning)

    def test_byte_identical(self):
        for mod, name in ((ripple_rule, "ripple_rule.json"), (view_ripple, "view_ripple.json"), (threshold_rule, "threshold_rule.json")):
            self.assertEqual(json.dumps(mod.run(), default=float), committed(name), name)

    def test_geometry_scan(self):
        out, z = geometry_scan.run(), np.load(RESULTS / "geometry_scan.npz")
        self.assertEqual(sorted(out), sorted(z.files))
        for k in z.files:
            np.testing.assert_array_equal(out[k], z[k], err_msg=k)

    def test_geometry_T_within_monte_carlo_error(self):
        """The committed file came from an earlier random stream; the study must agree within three standard errors."""
        for got, want in zip(geometry_T.run(), json.loads(committed("geometry_T.json"))):
            for k in ("T", "s", "p", "sp"):
                self.assertEqual(got[k], want[k])
            self.assertAlmostEqual(got["minlight"], want["minlight"], delta=0.002)
            self.assertAlmostEqual(got["ghost"], want["ghost"], delta=0.012)
            self.assertAlmostEqual(got["ripple"], want["ripple"], delta=0.03 * want["ripple"])
            if not np.isnan(want["main_share"]):
                self.assertAlmostEqual(got["main_share"], want["main_share"], delta=0.012)


if __name__ == "__main__":
    unittest.main()
