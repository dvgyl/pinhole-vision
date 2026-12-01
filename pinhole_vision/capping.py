"""Stripe-limit floors for letter acuity through one round hole or one ring cluster.

A reader that knows its own blur can name a tumbling E smaller than the finest stripes that the aperture passes.
We floor each reading at the stripe limit. One stroke of a letter at logMAR L is 10^L arcmin wide, and one bar
period of the E is two strokes, so its bar frequency is 30 / 10^L cycles per degree. A cutoff f_c (cpd) therefore
gives the floor logMAR >= log10(30 / f_c).

- One round hole: f_c = (d / lambda)(pi / 180), the optical cutoff of the hole.
- One ring cluster: f_c is the passband cutoff of one isolated cluster, centred in the pupil, read from its signed
  MTF with Barten's threshold (observer.cutoff_cpd). The passband must be gap-free: the unsigned |MTF| must give the
  same cutoff, and no frequency above it may pass. The floor never comes from the PSF of several clusters (their
  double images put fringe zeros near 1 cpd) and never from the outer diameter of the cluster.

brightest_cutoff() gives the per-position check: the unsigned cutoff of the brightest cluster alone, where it
really sits in the pupil. |MTF| does not depend on where the PSF is centred, so a clipped cluster gives no false gap.
"""
from typing import NamedTuple
import numpy as np
from .observer import csf_neural, cutoff_cpd, intrinsic_mtf
from .optics import DEG, LAM0_UM, POLY_L, POLY_W, STANDARD_GRID, radial_mtf
from . import zones

BAR_CPD_ARCMIN = 30.0  # bar frequency (cpd) of an E with 1 arcmin strokes: one period of 2 arcmin
GAP_TOL = 0.02  # largest relative difference between the signed cutoff and the unsigned limits of a gap-free passband


def bar_floor(f_cpd):
    """logMAR of the tumbling E whose bar frequency equals f_cpd."""
    return float(np.log10(BAR_CPD_ARCMIN / max(f_cpd, 1e-9)))


def hole_cutoff_cpd(d, lam_um=LAM0_UM):
    """Optical cutoff (cpd) of a round hole of diameter d (mm): d / lambda radians^-1."""
    return float(d / (lam_um * 1e-3) * DEG)


def hole_floor(d, lam_um=LAM0_UM):
    """Stripe floor (logMAR) of a round hole of diameter d (mm)."""
    return bar_floor(hole_cutoff_cpd(d, lam_um))


class Cutoff(NamedTuple):
    """Cutoffs (cpd) of one isolated cluster.

    signed: end of the passband of the signed MTF. unsigned: end of the passband of |MTF|. highest: the highest
    frequency at which |MTF| still passes Barten's threshold. gap_free: the three agree within GAP_TOL.
    """
    signed: float
    unsigned: float
    highest: float
    throughput_mm2: float

    @property
    def gap_free(self):
        return bool(self.unsigned - self.signed <= GAP_TOL * self.signed and self.highest - self.signed <= GAP_TOL * self.signed)

    @property
    def floor(self):
        """Stripe floor (logMAR) from the signed passband."""
        return bar_floor(self.signed)


def cluster_cutoff(eye, cluster, luminance, center=(0.0, 0.0), offset=(0.0, 0.0), grid=STANDARD_GRID, lams=POLY_L, weights=POLY_W):
    """Cutoffs of one isolated cluster at `center` on the film, seen with the pupil centre at `offset`.

    The film's field is propagated eye.vertex_mm to the pupil, as in zones.psf. Barten's threshold uses the retinal
    illuminance luminance x the cluster's own throughput.
    """
    P, t = zones.psf(grid, eye, np.asarray([center], float), cluster, offset, lams, weights)
    E = luminance * t
    f, signed = radial_mtf(P, grid, signed=True)
    _, unsigned = radial_mtf(P, grid, signed=False)
    above = np.nonzero(unsigned * intrinsic_mtf(f) * csf_neural(f, E) >= 1.0)[0]
    return Cutoff(float(cutoff_cpd(f, signed, E)), float(cutoff_cpd(f, unsigned, E)), float(f[above[-1]]) if len(above) else 0.0, float(t))


def brightest_cutoff(eye, centers, cluster, luminance, offset, grid=STANDARD_GRID, lams=POLY_L, weights=POLY_W):
    """Cutoffs of the cluster that sends the most light into the pupil at `offset`, taken alone, and its index.

    Use .unsigned for the per-position floor.
    """
    w = zones.light(centers, np.asarray(offset, float)[None, :], eye.pupil_mm, cluster, eye.sce_rho)[0]
    i = int(np.argmax(w))
    return cluster_cutoff(eye, cluster, luminance, centers[i], offset, grid, lams, weights), i
