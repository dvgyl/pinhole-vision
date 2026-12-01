"""Run studies by name, or all of them in dependency order: python -m studies [--all | NAME ...]."""
import importlib, sys, time

ORDER = ["calibrate", "acuity_grid", "robustness", "robustness_hex", "commercial_sun", "threshold_rule", "ripple_rule", "geometry_T",
         "geometry_scan", "single_scan", "view_ripple", "convergence", "convergence_hol", "fresnel_check",
         "floor_scale", "ghost_free_case", "fixed_film", "darkness_robust", "kim_split", "aperture_law", "pupil_sensitivity", "image_jump", "zone_holes",
         "zone_film", "zone_film_capped", "zone_defocus", "two_eyes", "lattice_limits", "pattern_theory", "design_map", "sun_films"]

if __name__ == "__main__":
    names = ORDER if sys.argv[1:] == ["--all"] else sys.argv[1:]
    if not names or any(n not in ORDER for n in names):
        sys.exit("usage: python -m studies [--all | NAME ...]\nstudies: " + " ".join(ORDER))
    for n in names:
        t0 = time.time(); importlib.import_module(f"studies.{n}").main(); print(f"{n} done in {time.time() - t0:.0f} s", flush=True)
