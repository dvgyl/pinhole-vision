# Continuum Proofs and Certificates

This directory holds the self-contained scripts for the continuous slit and continuous disc theorems, interval certificates, and direct five-wavelength task optimizations reported in the Letter.

- `r1/` contains the exact one-dimensional continuum solver, the 56-digit decimal replay (`decimal_slit.py`), the small-span Endpoint Theorem and dimmed-rim witness (`disc.py`, `extras.py`), the two-dimensional asymptotic scaling checks (`scaling.py`), and the polychromatic baseline scripts.
- `r2/` contains the interval-verified 4 D hierarchy (`radial.py`, `refine.py`, `shor_primal.py`, `tight_dual.py`, `planar_cert.py`, `replay.py`), the wide-band and cutoff separation scripts (`cutoff.py`, `taper_check.py`, `rectangles.py`, `practical_bounds.py`, `diagram_cert.py`), and the direct five-wavelength task optimizers (`tasks.py`, `acuity_search.py`, `fft_tasks.py`, `continuum_tasks.py`).

## Running scripts

Set single-threaded BLAS variables before invoking scripts in `r2/`:

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

To compile the exact circular-cap integrator used by `r2/cert.py` and `r2/replay.py`:

```sh
cd studies/continuum/r2
c++ -O2 -shared -fPIC cap.cpp -o cap.dylib
cp cap.dylib cap_checked.dylib
```

All precomputed verified outputs used to generate the paper's macros live in `results/continuum/`. Run `python paper/make_tables.py` from the repository root to regenerate `paper/numbers_extra.tex` and `paper/table_summary.tex`.
