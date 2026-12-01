# pinhole-vision

`pinhole-vision` simulates what a short-sighted eye sees through a film full of small holes. It computes the eye's point-spread function with scalar wave optics, then asks a model observer to read tumbling-E letters through it at a given light level. The studies in `studies/` use the library to find the best hole size, layout and open area, and they check the model against published clinical measurements.

## Set up

The library needs NumPy and SciPy, and is tested with Python 3.14. Create an environment in the project folder and install the pinned versions:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The committed results were produced with exactly these versions. Other versions can change the last bits of a float, so the byte-exact tests in `tests/` may fail even when the physics is unchanged.

## Compute one acuity

Run this from the project folder. It builds the calibrated observer from `results/kappa.json`, then reads letters through one 0.9 mm hole at 2 dioptres of myopia in room light:

```python
import json
import numpy as np
from pinhole_vision import Eye, Observer, retinal_image

kappa = json.load(open("results/kappa.json"))["kappa"]
obs = Observer.from_kappa(kappa)
img = retinal_image(Eye(M=2.0, pupil_mm=6.5), centers=np.array([[0.0, 0.0]]), d=0.9)
print(obs.acuity(img, luminance=120.0))
```

The output is `Acuity(fixed=0.017736598279285233, ideal=-0.005932686822589808, censored=False)`, in logMAR. `fixed` is the reader that matches letters as they look in focus. `ideal` is a reader that knows its own blur, so no real observer reads better. One call takes about 6 seconds on one core.

To place a film in front of the eye, pass its hole centres in mm and the pupil's position on the film:

```python
from pinhole_vision import lattice, sample_offsets, spacing, watson_yellott

s = spacing("tri", T=0.12, d=0.9)          # hexagonal holes, 12% open area
holes = lattice("tri", s, extent=6 * s + 6, seed=5)
pupil = watson_yellott(4000 * 0.12, 1000)  # sunlight behind the film
img = retinal_image(Eye(2.0, pupil), holes, 0.9, offset=sample_offsets("tri", s, n=36, seed=11)[3])
print(obs.acuity(img, luminance=4000.0), img.main_share)
```

## Layout

- `pinhole_vision/` is the library. It does no file IO and keeps no module state, and `tests/test_hygiene.py` fails if that changes.
  - `optics.py` builds the pupil function and the polychromatic PSF, and `retinal_image()` picks the brightest hole as the main image.
  - `film.py` holds the hole layouts, the light each hole sends into the pupil, and the brightness statistics of a film.
  - `pattern.py` gives the brightness ripple of any hole layout in closed form, from the Fourier transform of the light of one hole.
  - `observer.py` holds the letter observer (`Observer`, `Settings`, `Acuity`, the two threshold rules) and the older grating observer.
  - `render.py` renders a wide-field view of a scene through a film.
  - `capping.py` floors a letter reading at the stripe limit of one round hole or one isolated ring cluster.
- `studies/` has one script per result file. `studies/_shared.py` holds the condition grids, the Holladay table and the result paths.
- `results/` holds every committed result. Each file is written by the study of the same name.
- `data/` holds published measurements digitized for `aperture_law`: `U.yaml` names the sources and the rules, and each CSV holds two digitizations of every curve.
- `tests/` checks the library bit for bit against `tests/golden.json` and checks the quick studies against `results/`.

## Run the studies

Run one study, several, or all of them in dependency order:

```sh
python -m studies ripple_rule
python -m studies --all
```

Every study writes its file atomically, so an interrupted run leaves the previous result in place. A study marked resumable also appends each finished item to `results/<name>.partial.jsonl`, so a rerun continues where it stopped, and removes that file after the final save. The table lists each study's output, inputs and approximate run time on 7 processes.

| Study | Writes | Reads | Time |
|---|---|---|---|
| `calibrate` | `kappa.json` | nothing | 1.5 min |
| `acuity_grid` | `acuity_grid.json` | `kappa.json` | 50 min |
| `robustness` | `robustness.json` | `kappa.json` | 40 min |
| `robustness_hex` | `robustness_hex.json` | `kappa.json` | 10 min |
| `commercial_sun` | `commercial_sun.json` | `kappa.json` | 4 min |
| `threshold_rule` | `threshold_rule.json` | `robustness.json`, `robustness_hex.json`, `acuity_grid.json` | 1 s |
| `ripple_rule` | `ripple_rule.json` | `acuity_grid.json` | 5 s |
| `geometry_T` | `geometry_T.json` | nothing | 1 s |
| `geometry_scan` | `geometry_scan.npz` | nothing | 30 s |
| `single_scan` | `single_scan.npz` | nothing | 3.5 min |
| `view_ripple` | `view_ripple.json` | nothing | 10 s |
| `convergence` | `convergence.json` | `kappa.json` | 2 min |
| `convergence_hol` | `convergence_hol.json` | `kappa.json`, `acuity_grid.json` | 2 min |
| `fresnel_check` | `fresnel_check.json` | `kappa.json` | 1 min |
| `floor_scale` | `floor_scale.json` | `acuity_grid.json`, `commercial_sun.json` | not timed, resumable |
| `ghost_free_case` | `ghost_free_case.json` | `kappa.json`, `acuity_grid.json`, `robustness_hex.json` | not timed, resumable |
| `fixed_film` | `fixed_film.json` | nothing | 1 min |
| `darkness_robust` | `darkness_robust.json` | nothing | 2.5 min on 2 processes, resumable |
| `kim_split` | `kim_split.json` | `kappa.json`, `acuity_grid.json`, `floor_scale.json` | not timed, resumable |
| `aperture_law` | `aperture_law.json` | `floor_scale.json`, `kim_split.json`, `data/` | 1 s |
| `pupil_sensitivity` | `pupil_sensitivity.json` | `ripple_rule.json` | not timed |
| `image_jump` | `image_jump.json` | `ripple_rule.json` | not timed |
| `zone_holes` | `zone_holes.json` | `kappa.json`, `acuity_grid.json`, `ripple_rule.json`, `fresnel_check.json` | not timed, resumable |
| `zone_film` | `zone_film.json` | `kappa.json`, `ripple_rule.json` | not timed, resumable |
| `zone_film_capped` | `zone_film_capped.json` | `kappa.json`, `ripple_rule.json`, `zone_film.json` | 1 h on 2 processes, resumable |
| `two_eyes` | `two_eyes.json` | nothing | not timed |
| `lattice_limits` | `lattice_limits.json` | `two_eyes.json`, `ripple_rule.json` | 20 s |
| `pattern_theory` | `pattern_theory.json` | `lattice_limits.json`, `ripple_rule.json`, `ghost_free_case.json` | 5 min on one core |
| `design_map` | `design_map.json` | `aperture_law.json`, `lattice_limits.json`, `image_jump.json`, `ripple_rule.json`, `data/K_arrays.yaml` | 1.5 min on one core |
| `sun_films` | `sun_films.json` | `aperture_law.json`, `pupil_sensitivity.json`, `ripple_rule.json`, `pattern_theory.json`, `darkness_robust.json`, `data/K_arrays.yaml` | 2.5 min on 2 processes, resumable |

Keys of `acuity_grid.json`, `robustness.json` and `robustness_hex.json` are `repr()` of the job tuple, for example `"('single', 4, 5)"`. `studies._shared.load_keyed()` turns them back into tuples.

## Test

Run the fast tests (about 2 minutes) from the project folder:

```sh
python -m unittest
```

Set `SLOW=1` to add recalibration and one film cell (about 3 minutes more).

## Known differences from a clean rerun

- `geometry_T.json` came from an earlier random stream. `studies/geometry_T.py` reproduces its geometry exactly and its Monte Carlo columns within three standard errors, and `tests/test_studies.py` checks that tolerance.
- `acuity_grid.json` stores the censored flag as `0.0` or `1.0`, because an older writer converted NumPy booleans to floats. A rerun writes `false` or `true`. Both read the same as numbers.
- `robustness_hex.json` merges two earlier runs, for 8 and 18% and for 10 and 14% open area. Its keys are sorted in the order the study now produces them.

## How the model works

The film sits 15 mm in front of the pupil. It is treated as projected onto the pupil plane, and `studies/fresnel_check.py` measures the error of that step against full propagation (at most 0.012 logMAR in the four cases it tests, with the field propagated from the film toward the eye). The pupil function multiplies the iris, the Stiles-Crawford apodisation and the holes. Defocus adds a quadratic phase, and the chromatic eye of Thibos and colleagues shifts it for each of five wavelengths. The PSF is the squared modulus of the Fourier transform of the pupil function.

The letter observer blurs a tumbling E of each size with that PSF, at a retinal illuminance of luminance times open area. It whitens the image by Barten's noise spectrum and decides among the four orientations by template matching with Monte Carlo noise. Acuity is the smallest letter read correctly 62.5% of the time. One efficiency constant, `kappa`, is set so that an emmetropic eye behind a 3 mm hole reads logMAR -0.35 at 120 cd/m². Nothing else is fitted.

## References

- Holladay JT et al., Arch Ophthalmol 109, 70 (1991): acuity by aperture and defocus.
- Kim WS et al., J Korean Med Sci 32, 850 (2017): a trial of pinhole glasses.
- Barten PGJ, Contrast Sensitivity of the Human Eye and Its Effects on Image Quality (SPIE, 1999): photon and neural noise.
- Watson AB, Yellott JI, J Vision 12(10):12 (2012): pupil diameter from luminance.
- Thibos LN et al., Appl Opt 31, 3594 (1992): the chromatic eye.
