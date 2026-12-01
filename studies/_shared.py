"""Result paths, condition grids and helpers shared by the studies."""
import ast, json, os, tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np
from pinhole_vision import Observer, Settings

RESULTS = Path(__file__).resolve().parents[1] / "results"
PROCESSES = max(1, (os.cpu_count() or 2) - 1)

HP = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]  # Holladay grid: aperture diameters (mm)
HD = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]  # Holladay grid: defocus (D)
MS = [0.0, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]  # myopia (D)
DS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]  # single-hole diameters (mm)
LS = [30.0, 120.0, 1000.0, 4000.0]  # scene luminance (cd/m2)
KM = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 5.75]  # Kim 2017 cohort defocus samples (D)

# commercial pinhole glasses: staggered rows of 0.9 mm holes 3 mm apart
_i, _j = np.meshgrid(np.arange(-8, 9), np.arange(-8, 9))
TRAY = np.column_stack([(3 * _i + 1.5 * (_j % 2)).ravel(), (3 * _j).ravel()]).astype(float)
KOFF = np.column_stack([np.random.default_rng(3).uniform(0, 3, 20), np.random.default_rng(4).uniform(0, 6, 20)])  # pupil positions on TRAY

# Holladay et al., Arch Ophthalmol 109, 70 (1991): measured logMAR by defocus (D) and aperture (HP)
HOLLADAY = {0.0: [0.26, -0.05, -0.30, -0.35, -0.30, -0.30, -0.26, -0.26], 0.5: [0.26, 0.04, -0.22, -0.12, -0.02, 0.08, 0.15, 0.02],
            1.0: [0.26, 0.13, -0.02, 0.08, 0.22, 0.34, 0.41, 0.46], 2.0: [0.27, 0.22, 0.26, 0.39, 0.53, 0.68, 0.78, 0.83],
            3.0: [0.28, 0.29, 0.48, 0.62, 0.77, 0.92, 1.03, 1.08], 4.0: [0.29, 0.37, 0.68, 0.82, 0.96, 1.10, 1.19, 1.23],
            5.0: [0.30, 0.45, 0.85, 0.98, 1.11, 1.24, 1.33, 1.38]}


def _replace_atomically(name, write):
    RESULTS.mkdir(exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=RESULTS, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        write(f)
    os.replace(tmp, RESULTS / name)


def save_json(name, obj):
    _replace_atomically(name, lambda f: f.write(json.dumps(obj, default=float).encode()))


def save_npz(name, **arrays):
    _replace_atomically(name, lambda f: np.savez(f, **arrays))


def load_json(name):
    return json.loads((RESULTS / name).read_text())


def load_keyed(name):
    """A result whose "results" keys are repr() of tuples, keyed back by tuple."""
    return {ast.literal_eval(k): v for k, v in load_json(name)["results"].items()}


@lru_cache(maxsize=None)
def observer(canvas=768):
    return Observer.from_kappa(load_json("kappa.json")["kappa"], Settings(canvas=canvas))


def cell_offsets(s, n, seed):
    """Uniform pupil positions over one hexagonal unit cell of spacing s."""
    return np.random.default_rng(seed).uniform(0, 1, (n, 2)) * np.array([s, s * np.sqrt(3)])
