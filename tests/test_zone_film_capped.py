"""Stripe floors (pinhole_vision.capping) and the capped zone-ring films (studies/zone_film_capped.py).

Run alone: python -m unittest tests.test_zone_film_capped (about one minute; it computes 13 isolated-cluster PSFs).
The last class checks results/zone_film_capped.json.
"""
import hashlib, json, unittest
import numpy as np
from pinhole_vision import Eye, capping, watson_yellott, zones
from studies import zone_film_capped as Z
from studies._shared import load_json
from studies.zone_film import FILMS, KIPP, category
from studies.zone_holes import SUN, VERTEX, floor_logmar, single_film, version

ONE_RING_4D = ((1, 0.4, "spokes"), (1, 0.5, "spokes"), (1, KIPP, "sieve"))


class Floors(unittest.TestCase):
    def test_hole_of_0_9_mm(self):
        """0.9 mm at 555 nm: cutoff 28.30 cpd, floor +0.025 logMAR (20/21)."""
        self.assertEqual(round(capping.hole_cutoff_cpd(0.9), 2), 28.30)
        self.assertEqual(round(capping.hole_floor(0.9), 3), 0.025)
        self.assertEqual(round(20 * 10 ** capping.hole_floor(0.9)), 21)

    def test_bar_floor_equals_half_the_cutoff_period(self):
        """log10(30 / f_c) is the same floor as lambda / (2 d) in arcmin, written independently in zone_holes."""
        for d in (0.5, 0.7, 0.8, 0.9, 1.3, 2.0):
            self.assertAlmostEqual(capping.hole_floor(d), floor_logmar(d), places=12)

    def test_isolated_cutoffs_at_minus_4_D(self):
        """One centred cluster behind the pupil of the -4 D single-hole film: rings 31.9, 32.1, 30.6 cpd; the 0.7 mm hole 23.0."""
        sf = single_film(4.0)
        eye = Eye(4.0, float(watson_yellott(SUN * sf["T"], 1000)))
        want = {(0, 0.0, "none"): 23.0, ONE_RING_4D[0]: 31.9, ONE_RING_4D[1]: 32.1, ONE_RING_4D[2]: 30.6}
        for (n, w, s), f in want.items():
            c = capping.cluster_cutoff(eye, zones.Zones.design(4.0, sf["d"], n, w, s, vertex_mm=VERTEX), SUN)
            self.assertEqual(round(c.signed, 1), f, (n, w, s))
            self.assertTrue(c.gap_free, (n, w, s))

    def test_a_clipped_ring_has_a_gap(self):
        """The pupil edge clips a -4 D ring 1.2 mm off centre: the signed cutoff falls to 11.6 cpd, |MTF| keeps 27.5."""
        z = zones.Zones.design(4.0, 0.7, 1, 0.4, "spokes", vertex_mm=VERTEX)
        c = capping.cluster_cutoff(Eye(4.0, 2.73), z, SUN, offset=(1.2, 0.0))
        self.assertEqual((round(c.signed, 1), round(c.unsigned, 1)), (11.6, 27.5))
        self.assertFalse(c.gap_free)

    def test_brightest_cluster_is_the_nearest_full_one(self):
        centers = np.array([[0.0, 0.0], [2.5, 0.0]])
        z = zones.Zones(0.7)
        cut, i = capping.brightest_cutoff(Eye(4.0, 2.9), centers, z, SUN, (2.1, 0.0))
        self.assertEqual(i, 1)
        self.assertGreater(cut.unsigned, 20.0)


class FirstReading(unittest.TestCase):
    """The stored zone_film.json under the floor rule (the films kept the single-hole spacing)."""

    @classmethod
    def setUpClass(cls):
        todo = [("first", M, n, w, s) for M in (4.0, 2.0) for n, w, s in FILMS[M]]
        rows = Z.first_reading(load_json("zone_film.json"), {repr(a): v for a, v in map(Z.job, todo)})
        cls.rows = {(r["M"], r["rings"], r["half_width"], r["support"]): r for r in rows}

    def p90(self, key, reader, field="readers"):
        return round(self.rows[key][field][reader]["capped"]["p90"], 3)

    def test_minus_4_D(self):
        single = (4.0, 0, 0.0, "none")
        self.assertEqual(self.p90(single, "bound"), 0.134)
        self.assertEqual(self.p90(single, "bound", "readers_isolated_floor"), 0.116)
        self.assertEqual(self.p90(single, "sharp"), 0.263)
        self.assertEqual([self.p90((4.0,) + k, "bound") for k in ONE_RING_4D], [0.051, 0.067, 0.107])
        self.assertEqual([self.p90((4.0,) + k, "sharp") for k in ONE_RING_4D], [0.211, 0.226, 0.257])
        self.assertTrue(all(self.rows[(4.0,) + k]["isolated"]["gap_free"] for k in ONE_RING_4D))

    def test_minus_2_D_one_ring_bound_reader(self):
        self.assertEqual(self.p90((2.0, 1, 0.4, "spokes"), "bound"), -0.013)
        self.assertEqual(self.p90((2.0, 0, 0.0, "none"), "bound"), 0.025)

    def test_uncapped_values_are_the_stored_ones(self):
        stored = {(r["M"], r["rings"], r["half_width"], r["support"]): r for r in load_json("zone_film.json")["summary"]}
        for key, row in self.rows.items():
            for name, k in Z.READERS.items():
                self.assertEqual(row["readers"][name]["uncapped"]["p90"], stored[key]["p90"][k])


class Respacing(unittest.TestCase):
    def test_spacing_is_0_90_of_the_own_sunlit_pupil(self):
        for key in Z.films():
            z, _, s, T, p = Z.build(key)
            self.assertAlmostEqual(p, watson_yellott(SUN * T, 1000), places=9)
            if key[-1] == "own":
                self.assertAlmostEqual(s / p, Z.SPACING, places=12)
            else:
                self.assertEqual(s, single_film(key[0])["s"])

    def test_geometry_fixed_before_the_run(self):
        z, _, s, _, _ = Z.build((2.0, 0.9, 2, 0.4, "spokes", "own"))
        self.assertEqual((round(2 * z.radius, 3), round(s, 3)), (2.268, 2.214))
        _, _, _, T, _ = Z.build((2.0, 0.9, 1, 0.4, "spokes", "own"))
        self.assertEqual((round(T, 3), category(T)), (0.284, 2))
        _, _, s, T, p = Z.build((4.0, 0.8, 0, 0.0, "none", "own"))
        self.assertEqual((round(p, 3), round(T, 3), category(T)), (2.850, 0.088, 3))


def row(T=0.12, ghost=0.30, ripple=0.05, minlight=0.9, bound=0.1, sharp=0.2, outer_radius=0.6, spacing=2.4, category_=3):
    acu = {"capped": {"p90": None, "mean": 0.0}}
    r = dict(T=T, category=category_, wider_pupil={}, outer_radius=outer_radius, spacing=spacing, ghost_36=0.0,
             uniformity=dict(ghost=ghost, ripple=ripple, minlight=minlight))
    for f in ("readers", "readers_position_floor", "readers_isolated_floor"):
        r[f] = {"bound": {"capped": dict(acu["capped"], p90=bound)}, "sharp": {"capped": dict(acu["capped"], p90=sharp)}}
    return r


class Gates(unittest.TestCase):
    def failed(self, ring, base=None):
        return Z.gates(ring, base or row(T=0.06), 0.03)["failed"]

    def test_a_ring_that_meets_every_gate_passes(self):
        self.assertEqual(self.failed(row()), [])

    def test_each_gate_detects_its_failure(self):
        cases = {"a": dict(bound=0.131), "b": dict(sharp=0.231), "c": dict(T=0.089), "d": dict(ghost=0.41),
                 "e": dict(ripple=0.11), "f": dict(outer_radius=1.19), "g": dict(category_=2)}
        for gate, kw in cases.items():
            self.assertEqual(self.failed(row(**kw)), [gate], gate)
        self.assertEqual(self.failed(row(minlight=0.49)), ["e"])

    def test_ripple_may_exceed_the_baseline_up_to_10_percent(self):
        self.assertEqual(self.failed(row(ripple=0.09), row(T=0.06, ripple=0.02)), [])
        self.assertEqual(self.failed(row(ripple=0.12), row(T=0.06, ripple=0.13)), [])


def recheck(g):
    """Pass or fail of each gate from its stored numbers."""
    return dict(a=g["a"]["loss_p90"] <= g["a"]["limit"], b=g["b"]["loss_p90"] <= g["b"]["limit"], c=g["c"]["ratio"] >= g["c"]["limit"],
                d=g["d"]["rise"] <= g["d"]["limit"],
                e=(g["e"]["ring_ripple"] <= g["e"]["single_ripple"] or g["e"]["ring_ripple"] <= g["e"]["ripple_limit"]) and g["e"]["ring_minlight"] >= g["e"]["minlight_limit"],
                f=g["f"]["outer_diameter"] < g["f"]["spacing"] - g["f"]["bridge_mm"], g=g["g"]["category"] == g["g"]["required"])


class Result(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = load_json("zone_film_capped.json")

    def test_made_by_this_code(self):
        self.assertEqual(self.R["version"], version(Z.SOURCES))

    def test_every_gate_is_stored_for_every_ring_film(self):
        V, F = self.R["respaced"]["verdicts"], self.R["respaced"]["films"]
        for M, rings in Z.RINGS.items():
            bases = ("design", "sun_hole") if M in Z.SUN_HOLE else ("design",)
            self.assertEqual(sorted(V[f"{M:g}"]), sorted(bases))
            for b in bases:
                v = V[f"{M:g}"][b]
                self.assertEqual(sorted(v["films"]), sorted(Z.film_id((M, single_film(M)["d"], n, w, s, "own")) for n, w, s in rings))
                for fid, x in v["films"].items():
                    g = x["gates"]
                    self.assertEqual(sorted(g), list("abcdefg"))
                    self.assertEqual({k: g[k]["passed"] for k in g}, recheck(g), (M, b, fid))
                    self.assertEqual(x["failed"], [k for k in "abcdefg" if not g[k]["passed"]])
                    self.assertEqual(x["passed"], not x["failed"])
                    self.assertEqual(sorted(g["g"]["wider_pupil"]), ["0.5", "1.2"])
                self.assertEqual(v["passing"], [k for k, x in v["films"].items() if x["passed"]])
        self.assertEqual(sorted(F), sorted(Z.film_id(k) for k in Z.films()))
        for k in Z.films():
            for q in range(Z.NPOS):
                self.assertIn(repr(("pos", k, q)), self.R["cells"])

    def test_design_films_repeat_zone_film(self):
        """The single-hole design films are the films of zone_film.json, so their readings are the same bit for bit."""
        stored = load_json("zone_film.json")["cells"]
        for M in (2.0, 4.0, 6.0):
            key = (M, single_film(M)["d"], 0, 0.0, "none", "design")
            for q in range(Z.NPOS):
                new, old = self.R["cells"][repr(("pos", key, q))], stored[repr(("pos", M, 0, 0.0, "none", q))]
                self.assertEqual({k: new[k] for k in old}, old, (M, q))

    def test_floors_follow_the_rule(self):
        for f in self.R["respaced"]["films"].values():
            if f["rings"]:
                self.assertEqual(f["floor_logmar"], capping.bar_floor(f["isolated"]["signed"]))
            else:
                self.assertEqual(f["floor_logmar"], capping.hole_floor(f["d"]))
            for reader in Z.READERS:
                r = f["readers"][reader]
                self.assertGreaterEqual(r["capped"]["p90"], f["floor_logmar"] - 1e-12)
                self.assertGreaterEqual(r["capped"]["p90"], r["uncapped"]["p90"] - 1e-12)


class UncappedVerdicts(unittest.TestCase):
    """respaced.verdicts_uncapped: gates (a) and (b) from the uncapped readers, added to a result that stays the same."""

    # sha256 of the result before verdicts_uncapped was added, with "version" removed (canonical JSON, sorted keys)
    BEFORE = "ea5cab85c0b7afc0f5d6f4e8670008ff1441277fc64ed49ab552d18037be7944"

    @classmethod
    def setUpClass(cls):
        cls.R = load_json("zone_film_capped.json")

    def test_existing_values_are_unchanged(self):
        R = json.loads(json.dumps(self.R))
        R.pop("version"); R["respaced"].pop("verdicts_uncapped")
        self.assertEqual(hashlib.sha256(json.dumps(R, sort_keys=True).encode()).hexdigest(), self.BEFORE)

    def test_uncapped_gates_follow_the_stored_readers(self):
        F, V, U = self.R["respaced"]["films"], self.R["respaced"]["verdicts"], self.R["respaced"]["verdicts_uncapped"]
        self.assertEqual(sorted(U), sorted(V))
        for M, v in V.items():
            self.assertEqual(sorted(U[M]), sorted(v))
            for b, x in v.items():
                u = U[M][b]
                self.assertEqual((u["baseline"], sorted(u["films"])), (x["baseline"], sorted(x["films"])))
                for fid, f in u["films"].items():
                    for gate, reader in (("a", "bound"), ("b", "sharp")):
                        loss = F[fid]["readers"][reader]["uncapped"]["p90"] - F[x["baseline"]]["readers"][reader]["uncapped"]["p90"]
                        self.assertEqual(f["gates"][gate]["loss_p90"], loss)
                        self.assertEqual(f["gates"][gate]["passed"], loss <= Z.ACUITY_MARGIN)
                    passed = {k: (f["gates"][k] if k in "ab" else x["films"][fid]["gates"][k])["passed"] for k in "abcdefg"}
                    self.assertEqual(f["failed"], [k for k in "abcdefg" if not passed[k]], (M, b, fid))
                    self.assertEqual(f["passed"], not f["failed"])
                self.assertEqual(u["passing"], [k for k, f in u["films"].items() if f["passed"]])

    def test_checked_cases(self):
        """-6 D: the two spoke rings pass uncapped, the sieve fails (a) at +0.053; -4 D: w0.4 misses (a) by 0.0028."""
        U = self.R["respaced"]["verdicts_uncapped"]
        six, four = U["6"]["design"]["films"], U["4"]["design"]["films"]
        self.assertTrue(six["M6_r1_w0.4_spokes"]["passed"] and six["M6_r1_w0.5_spokes"]["passed"])
        self.assertEqual((six["M6_r1_w0.765_sieve"]["failed"], round(six["M6_r1_w0.765_sieve"]["gates"]["a"]["loss_p90"], 3)), (["a"], 0.053))
        a = four["M4_r1_w0.4_spokes"]["gates"]["a"]
        self.assertEqual((four["M4_r1_w0.4_spokes"]["failed"], round(a["loss_p90"] - a["limit"], 4)), (["a"], 0.0028))


def counts_se(ring_only, single_only, n):
    """Paired SE written from the counts alone: the differences are +1 (ring_only), -1 (single_only) and 0 (the rest)."""
    rise = (ring_only - single_only) / n
    return rise, np.sqrt((ring_only + single_only - n * rise ** 2) / (n - 1) / n)


class PairedRise(unittest.TestCase):
    """Gate (d) pairs the ring film and its baseline position by position (studies/zone_film_capped.paired_rise)."""

    def test_hand_case(self):
        """36 positions: 5 double only with the ring, 1 only without it, 4 with both."""
        ring = np.zeros(36, bool); base = np.zeros(36, bool)
        ring[:9] = True; base[5:10] = True
        p = Z.paired_rise(ring, base)
        rise, se = counts_se(5, 1, 36)
        self.assertEqual((p["ring_only"], p["single_only"]), (5, 1))
        self.assertAlmostEqual(p["rise"], rise, delta=1e-15)
        self.assertAlmostEqual(p["se"], se, delta=1e-15)
        self.assertAlmostEqual(p["margin_se"], (Z.GHOST_RISE - rise) / se, delta=1e-12)
        self.assertAlmostEqual(p["independent_se"], np.sqrt((9 / 36 * 27 / 36 + 5 / 36 * 31 / 36) / 36), delta=1e-15)

    def test_stored_values_recompute_from_the_flags(self):
        """Each stored pairing repeats from the per-position flags; a shifted or swapped pairing does not."""
        R = load_json("zone_film_capped.json")
        flags = {Z.film_id(k): Z.ghost_flags(k) for k in Z.films()}
        films = R["respaced"]["films"]
        n_checked = 0
        for M, v in R["respaced"]["verdicts"].items():
            for name, x in v.items():
                fb = flags[x["baseline"]]
                for fid, f in x["films"].items():
                    d, fr = f["gates"]["d"], flags[fid]
                    p = d["paired"]
                    self.assertEqual(p, Z.paired_rise(fr, fb), (M, name, fid))
                    self.assertEqual(float(fr.mean()), films[fid]["uniformity"]["ghost"])
                    self.assertEqual(float(fb.mean()), films[x["baseline"]]["uniformity"]["ghost"])
                    self.assertEqual((p["ring_only"], p["single_only"]), (int((fr & ~fb).sum()), int((~fr & fb).sum())))
                    rise, se = counts_se(p["ring_only"], p["single_only"], len(fr))
                    self.assertAlmostEqual(p["rise"], rise, delta=1e-15)
                    self.assertAlmostEqual(p["rise"], d["ring_share"] - d["single_share"], delta=1e-15)
                    self.assertAlmostEqual(p["se"], se, delta=1e-15)
                    # wrong pairing 1: the same baseline flags shifted by one position. The shares and their difference
                    # stay, so only the paired SE and the counts expose it.
                    wrong = Z.paired_rise(fr, np.roll(fb, 1))
                    self.assertEqual(wrong["rise"], p["rise"])
                    self.assertNotEqual(wrong["se"], p["se"], (M, name, fid))
                    self.assertNotEqual((wrong["ring_only"], wrong["single_only"]), (p["ring_only"], p["single_only"]))
                    n_checked += 1
                # wrong pairing 2: a ring film against another ring film of the same myopia instead of its baseline
                ids = list(x["films"])
                if len(ids) > 1:
                    swapped = Z.paired_rise(flags[ids[0]], flags[ids[1]])
                    self.assertNotEqual(swapped, x["films"][ids[0]]["gates"]["d"]["paired"])
        self.assertEqual(n_checked, sum(len(x["films"]) for v in R["respaced"]["verdicts"].values() for x in v.values()))
        self.assertGreater(n_checked, 0)


if __name__ == "__main__":
    unittest.main()
