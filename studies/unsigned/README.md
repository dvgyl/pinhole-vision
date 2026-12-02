# Unsigned Transfer and Depth-Known Decoder Analysis

This directory holds the self-contained scripts and C++ certificate verifier for the unsigned-transfer ($\sqrt{T}\,|\mathrm{OTF}|$) conservation law, asymptotic scaling, continuous-disc survival proofs, off-grid asymmetric pupil searches, and five-wavelength depth-known Wiener decoder comparisons reported in the Letter.

- **Unsigned $L^2$ defocus energy (`identities.py`, `parseval_continuum.py`, `energy.py`, `energy_lower.py`, `angular_bound.py`, `angular_fit.py`, `global_energy.py`, `enclose_energy.cpp`):** Exact Plancherel defocus-energy law in 1D and 2D, angular quantile rearrangement, radial witness, and C++ continuum upper enclosure at 16 cpd (`[1.00088, 1.0037]`).
- **Unsigned continuous-disc theorems (`bounds.py`, `trefoil.py`, `scale_check.py`, `planar.py`):** Exact two-depth unsigned phase-offset bound certifying all four near-cutoff separations and the 0.30 D dimmed-rim Endpoint Theorem against arbitrary asymmetric static and time-multiplexed lossless pupils, plus the lossless trefoil cubic disc verification.
- **1D slit and 4 D asymmetric 2D disc comparisons (`slit.py`, `slit_replay.py`, `signed_reference.py`, `fractional.py`, `refined.py`, `offgrid.py`, `mixture.py`, `mixture_fft.py`, `smooth.py`, `replay.py`):** 1D unsigned asymptotes and 64/128/256-cell replays, plus off-grid clipped-pixel searches for asymmetric 2D pupils on 4 to 16 cpd at 4 D.
- **Broadband depth-known vs depth-invariant Wiener reconstruction (`sensor.py`, `sensor2d.py`, `collect.py`):** Five-wavelength 72-ring and 2D-perturbed optimization and padded $512^2$, 113-depth validation comparing depth-known and depth-invariant Wiener filters.

## Running scripts

Set single-threaded BLAS variables before running scripts:

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

All verified machine-readable outputs used by `paper/make_tables.py` live in `results/unsigned/summary.json`.
