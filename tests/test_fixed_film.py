"""Checks of the fixed-film study: its inputs, its agreement with ghost_free_case and its stored values."""
import json, unittest
import numpy as np
from pinhole_vision import watson_yellott
from studies import fixed_film as ff
from studies._shared import load_json


class ResultFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = load_json("fixed_film.json")
        cls.grid = cls.out["grid"]

    def row(self, film, L, shift):
        return next(r for r in self.grid[film] if r["L"] == L and r["shift"] == shift)

    def test_pupil_follows_the_light_behind_the_film(self):
        """Watson-Yellott with 1000 deg2, age 25, both eyes, at scene luminance x open area, plus the shift."""
        inp = self.out["inputs"]["pupil"]
        self.assertEqual((inp["area_deg2"], inp["age"], inp["eyes"]), (1000.0, 25, 2))
        for film, rows in self.grid.items():
            T = self.out["inputs"]["films"][film]["T"]
            for r in rows:
                self.assertEqual(r["pupil"], float(watson_yellott(r["L"] * T, 1000.0, 25, 2) + r["shift"]), (film, r["L"], r["shift"]))

    def test_grid_covers_the_requested_range(self):
        for rows in self.grid.values():
            self.assertEqual(sorted({r["L"] for r in rows}), [1000.0, 2000.0, 4000.0, 7000.0, 10000.0])
            shifts = sorted({r["shift"] for r in rows})
            self.assertEqual((shifts[0], shifts[-1]), (-0.5, 1.2))
            self.assertIn(0.0, shifts)

    def test_design_point_matches_ghost_free_case(self):
        """At 4000 cd/m2 and no shift, both films give the stored ghost_free_case values bit for bit."""
        gfc = load_json("ghost_free_case.json")["summary"]
        for film, ref in (("design", gfc["films"]["tri_12"]), ("commercial", gfc["commercial"])):
            r = self.row(film, 4000.0, 0.0)
            for k in ("pupil", "ripple", "minlight", "ghost"):
                self.assertEqual(r[k], ref[k], (film, k))

    def test_design_point_row(self):
        s = self.out["summary"]["design_point"]
        self.assertEqual(s["design"], self.row("design", 4000.0, 0.0)["ghost"])
        self.assertEqual(s["commercial"], self.row("commercial", 4000.0, 0.0)["ghost"])
        self.assertAlmostEqual(s["design"], 0.30, delta=0.01)
        self.assertAlmostEqual(s["commercial"], 0.01, delta=0.005)

    def test_film_stays_fixed(self):
        """Open area and category do not move with the pupil; the light into the eye stays near the open area."""
        films = self.out["inputs"]["films"]
        self.assertEqual((films["design"]["T"], films["design"]["category"]), (0.12, 3))
        self.assertEqual(films["commercial"]["category"], 4)
        self.assertAlmostEqual(films["design"]["spacing_mm"], 2.4742, places=4)
        for film, rows in self.grid.items():
            for r in rows:
                self.assertAlmostEqual(r["T_eye"], films[film]["T"], delta=0.02 * films[film]["T"])
                self.assertAlmostEqual(r["sp"], films[film]["spacing_mm"] / r["pupil"], places=12)

    def test_double_images_grow_with_the_pupil(self):
        for film, rows in self.grid.items():
            for L in ff.LUMINANCES:
                g = [r["ghost"] for r in rows if r["L"] == L]
                self.assertTrue(np.all(np.diff(g) >= 0), (film, L))

    def test_summary_spans_the_grid(self):
        for film in ("design", "commercial"):
            span = self.out["summary"][film]["whole_grid"]
            for k, (lo, hi) in span.items():
                self.assertEqual((lo, hi), (min(r[k] for r in self.grid[film]), max(r[k] for r in self.grid[film])), (film, k))

    def test_sunlit_sweep(self):
        for film in ("design", "commercial"):
            rows = [r for r in self.grid[film] if r["shift"] == 0.0 and r["L"] >= 2000.0]
            self.assertEqual(len(rows), 4)
            self.assertEqual(self.out["summary"][film]["sunlit_sweep"]["ripple"], [min(r["ripple"] for r in rows), max(r["ripple"] for r in rows)])

    def test_one_cell_reproduces(self):
        """A cell far from the design point comes back bit for bit from the study code."""
        films = ff.films()
        for film, L, shift in (("design", 1000.0, 1.2), ("commercial", 10000.0, -0.5)):
            got = ff.cell(films[film], L, shift)
            self.assertEqual(json.dumps(got), json.dumps(self.row(film, L, shift)), (film, L, shift))


if __name__ == "__main__":
    unittest.main()
