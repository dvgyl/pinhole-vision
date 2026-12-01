"""Zone-ring films with extra defocus (studies/zone_defocus.py).

Run alone: python -m unittest tests.test_zone_defocus (about 10 s; it computes one PSF and one isolated cluster).
The last class checks results/zone_defocus.json.
"""
import unittest
from pinhole_vision import capping
from studies import zone_defocus as D, zone_film_capped as Z
from studies._shared import load_json
from studies.zone_holes import version


def kept(lost=()):
    return {dM: dM not in lost for dM in D.EXTRA}


class Window(unittest.TestCase):
    def test_kept_everywhere_is_robust(self):
        w = D.window(kept())
        self.assertEqual((w["lo"], w["hi"], w["rule"], w["near_object"]), (-1.0, 1.0, "robust", True))
        self.assertEqual(w["near_object_m"], 1.0)

    def test_lost_at_a_quarter_dioptre_is_exact(self):
        for side in (-0.25, 0.25):
            w = D.window(kept((side,)))
            self.assertEqual(w["rule"], "exact", side)
        w = D.window(kept((0.25,)))
        self.assertEqual((w["lo"], w["hi"], w["lost_above"], w["lost_below"]), (-1.0, 0.0, 0.25, None))

    def test_lost_by_one_dioptre_gives_the_window(self):
        w = D.window(kept((-1.0, -2.0)))
        self.assertEqual((w["lo"], w["hi"], w["lost_below"], w["rule"], w["near_object"]), (-0.5, 1.0, -1.0, "window", False))
        self.assertEqual(w["near_object_m"], 2.0)
        self.assertEqual(D.window(kept((0.5,)))["rule"], "window")

    def test_a_loss_beyond_the_first_loss_does_not_widen_the_window(self):
        w = D.window(kept((-0.5,)))
        self.assertEqual((w["lo"], w["lost_below"]), (-0.25, -0.5))

    def test_fails_at_zero(self):
        self.assertEqual(D.window(kept((0.0,)))["rule"], "fails_at_zero")


def row(bound, sharp, gap_free=True):
    r = {"readers": {k: {"capped": {"p90": v, "mean": 0.0}, "uncapped": {"p90": v - 0.05, "mean": 0.0}} for k, v in (("bound", bound), ("sharp", sharp))}}
    r["isolated"] = {"gap_free": gap_free}
    return r


class Claim(unittest.TestCase):
    def test_each_part_detects_its_failure(self):
        base = row(0.10, 0.20)
        self.assertEqual(D.claim(row(0.13, 0.23), base, "capped")["failed"], [])
        self.assertEqual(D.claim(row(0.131, 0.20), base, "capped")["failed"], ["a"])
        self.assertEqual(D.claim(row(0.10, 0.231), base, "capped")["failed"], ["b"])
        self.assertEqual(D.claim(row(0.10, 0.20, False), base, "capped")["failed"], ["gap_free"])

    def test_uncapped_reads_the_uncapped_values(self):
        ring, base = row(0.10, 0.20), row(0.10, 0.20)
        base["readers"]["bound"]["uncapped"]["p90"] = 0.0
        c = D.claim(ring, base, "uncapped")
        self.assertAlmostEqual(c["a"]["loss_p90"], 0.05, places=12)
        self.assertEqual(c["failed"], ["a"])


class Sign(unittest.TestCase):
    def test_a_near_object_makes_the_eye_less_myopic(self):
        """The -6 D eye reading at 50 cm (extra -2.0 D) sees through its -6 D film as a -4 D eye at the film's pupil."""
        key = D.films()[2]
        self.assertEqual(key[0], 6.0)
        e = D.eye(key, D.NEAR)
        self.assertEqual((e.M, e.pupil_mm), (4.0, D.build(key)[4]))
        self.assertEqual(D.object_distance_m(-2.0), 0.5)
        self.assertIsNone(D.object_distance_m(0.5))

    def test_zero_extra_defocus_repeats_zone_film_capped(self):
        """At dM = 0 a job is the job of zone_film_capped, bit for bit."""
        stored = load_json("zone_film_capped.json")["cells"]
        key = D.films()[1]
        _, floor = D.job(("floor", key, 0.0))
        self.assertEqual(floor, stored[repr(("floor", key))])
        _, pos = D.job(("pos", key, 0.0, 5))
        old = stored[repr(("pos", key, 5))]
        self.assertEqual({k: old[k] for k in pos}, pos)

    def test_films(self):
        ids = [Z.film_id(k) for k in D.films()]
        self.assertEqual(ids, ["M4_hole0.7_design", "M4_r1_w0.4_spokes", "M6_hole0.6_design", "M6_r1_w0.4_spokes", "M6_r1_w0.5_spokes"])
        self.assertEqual(D.EXTRA, (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0))


class Result(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = load_json("zone_defocus.json")

    def test_made_by_this_code(self):
        self.assertEqual(self.R["version"], version(D.SOURCES))
        self.assertTrue(self.R["zero_matches_stored"]["equal"])

    def test_every_cell_is_stored(self):
        for a in D.jobs():
            self.assertIn(repr(a), self.R["cells"])

    def test_light_does_not_change_with_defocus(self):
        """The light that reaches the retina at each position is the same at every dM (defocus only moves it)."""
        cells = self.R["cells"]
        for k in D.films():
            for q in range(D.NPOS):
                t = {cells[repr(("pos", k, dM, q))]["throughput"] for dM in D.EXTRA}
                self.assertEqual(len(t), 1, (Z.film_id(k), q))

    def test_floors_follow_the_rule(self):
        for fid, v in self.R["films"].items():
            for x, f in v.items():
                want = capping.hole_floor(f["d"]) if f["rings"] == 0 else capping.bar_floor(f["isolated"]["signed"])
                self.assertEqual(f["floor_logmar"], want, (fid, x))
                self.assertEqual(f["eye_M"], f["M"] + f["extra_D"])
                for reader in Z.READERS:
                    r = f["readers"][reader]
                    self.assertGreaterEqual(r["capped"]["p90"], max(f["floor_logmar"], r["uncapped"]["p90"]) - 1e-12)

    def test_verdicts_follow_the_stored_readings(self):
        F = self.R["films"]
        self.assertEqual(sorted(self.R["verdicts"]), ["M4_r1_w0.4_spokes", "M6_r1_w0.4_spokes", "M6_r1_w0.5_spokes"])
        for fid, v in self.R["verdicts"].items():
            self.assertEqual(sorted(v["by_extra_D"]), sorted(f"{dM:g}" for dM in D.EXTRA))
            for x, c in v["by_extra_D"].items():
                ring, base = F[fid][x], F[v["baseline"]][x]
                for kind in ("capped", "uncapped"):
                    g = c[kind]
                    for gate, reader in (("a", "bound"), ("b", "sharp")):
                        loss = ring["readers"][reader][kind]["p90"] - base["readers"][reader][kind]["p90"]
                        self.assertEqual((g[gate]["loss_p90"], g[gate]["passed"]), (loss, loss <= Z.ACUITY_MARGIN))
                    self.assertEqual(g["gap_free"], ring["isolated"]["gap_free"])
                    self.assertEqual(g["kept"], g["a"]["passed"] and g["b"]["passed"] and g["gap_free"])
            for kind in ("capped", "uncapped"):
                self.assertEqual(v["window"][kind], D.window({dM: v["by_extra_D"][f"{dM:g}"][kind]["kept"] for dM in D.EXTRA}))
            self.assertEqual(v["window"]["both"], D.window({dM: all(v["by_extra_D"][f"{dM:g}"][k]["kept"] for k in ("capped", "uncapped")) for dM in D.EXTRA}))
            self.assertEqual(v["rule"], v["window"]["capped"]["rule"])

    def test_zero_extra_defocus_repeats_the_stored_verdicts(self):
        """At dM = 0 the capped and uncapped gates (a), (b) equal those of zone_film_capped.json against the design film."""
        S = load_json("zone_film_capped.json")["respaced"]
        for fid, v in self.R["verdicts"].items():
            M = fid.split("_")[0][1:]
            for kind, src in (("capped", "verdicts"), ("uncapped", "verdicts_uncapped")):
                old = S[src][M]["design"]["films"][fid]["gates"]
                for gate in "ab":
                    self.assertEqual(v["by_extra_D"]["0"][kind][gate]["loss_p90"], old[gate]["loss_p90"], (fid, kind, gate))


if __name__ == "__main__":
    unittest.main()
