"""Brightness of a film of holes seen by a moving pupil, from the Fourier transform of the light of one hole.

A pupil at position x on the film gets L(x) = sum over holes c of t(c - x). Here t(r) is the light of one hole whose
centre is r from the pupil centre. On a lattice of density rho, L is periodic. Its mean is rho F(0), and its variance
over x is rho^2 times the sum of F(G)^2 over the reciprocal vectors G != 0 (Parseval). F is the 2D Fourier transform
of t. So the ripple (SD / mean) is sqrt(sum F(G)^2) / F(0), and the density enters only through G.

Two models of t:
- true: the Stiles-Crawford weight 10^(-rho_sce u^2) integrated over the part of the hole inside the pupil, as
  `optics.py` does on its pixel grid. Then t is the correlation of the hole with the window w (pupil times weight),
  and F = W H, with W the transform of w and H the transform of the hole.
- film: the light of `film.weights`, the area of the hole inside the pupil times the weight at the hole centre.

A random layout and a lattice with random shifts follow from the structure factor.

Units: mm and 1/mm. rho_sce is the constant of the intensity weight 10^(-rho_sce r^2), as in film.py and optics.py.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1
from .film import lens_area

LN10 = float(np.log(10.0))
J1_ZERO = 3.8317059702075125  # first zero of the Bessel function J1


def _nodes(n):
    """Gauss-Legendre nodes and weights on [0, pi], for the substitution u = A + (B - A)(1 - cos phi) / 2.

    The substitution removes the square-root edges of the integrands below.
    """
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) * np.pi / 2, w * np.pi / 2


def _hankel(f, lo, hi, k, n):
    """2 pi * integral from lo to hi of f(r) J0(k r) r dr, for each k."""
    out = np.zeros(len(k))
    if hi <= lo:
        return out
    phi, w = _nodes(n)
    r = lo + (hi - lo) * (1 - np.cos(phi)) / 2
    g = f(r) * r * (hi - lo) / 2 * np.sin(phi) * w
    for i in range(0, len(k), 2048):
        out[i:i + 2048] = 2 * np.pi * (j0(np.outer(k[i:i + 2048], r)) @ g)
    return out


def sce_integral(u, rho_sce):
    """Integral of the weight 10^(-rho_sce r^2) over a disc of radius u centred on the pupil axis (mm^2)."""
    u = np.asarray(u, float)
    if rho_sce == 0:
        return np.pi * u * u
    beta = rho_sce * LN10
    return np.pi * -np.expm1(-beta * u * u) / beta


def hole_light(r, p, d, rho_sce=0.05, n=64):
    """True light (mm^2) of one round hole of diameter d whose centre is r from the centre of a pupil of diameter p."""
    r = np.atleast_1d(np.asarray(r, float))
    R, a = p / 2, d / 2
    beta = rho_sce * LN10
    out = sce_integral(np.clip(np.minimum(a - r, R), 0, None), rho_sce)  # circles about the axis that lie inside the hole
    lo, hi = np.abs(r - a), np.minimum(r + a, R)  # circles that cross the hole edge
    m = hi > lo
    if m.any():
        phi, w = _nodes(n)
        A, B, rr = lo[m, None], hi[m, None], r[m, None]
        u = A + (B - A) * (1 - np.cos(phi)) / 2
        arc = 2 * np.arccos(np.clip((u * u + rr * rr - a * a) / (2 * u * rr), -1, 1))
        out[m] += np.sum(w * np.exp(-beta * u * u) * arc * u * (B - A) / 2 * np.sin(phi), axis=1)
    return out


def film_light(r, p, d, rho_sce=0.05):
    """Light (mm^2) of one hole as `film.weights` gives it: area inside the pupil times the weight at the hole centre."""
    r = np.asarray(r, float)
    return lens_area(p / 2, d / 2, r.ravel()).reshape(r.shape) * 10.0 ** (-rho_sce * r * r)


def window_transform(k, p, rho_sce=0.05):
    """W(k), the 2D Fourier transform of the window: a pupil of diameter p times the Stiles-Crawford weight."""
    k = np.atleast_1d(np.asarray(k, float))
    R = p / 2
    if rho_sce == 0:
        safe = np.where(k > 0, k, 1.0)
        return np.where(k > 0, 2 * np.pi * R * j1(k * R) / safe, np.pi * R * R)
    return _hankel(lambda r: 10.0 ** (-rho_sce * r * r), 0.0, R, k, int(k.max() * R) + 128)


def hole_transform(k, d):
    """H(k), the 2D Fourier transform of a round hole of diameter d (1 for a point hole of unit weight)."""
    k = np.atleast_1d(np.asarray(k, float))
    a = d / 2
    if a == 0:
        return np.ones_like(k)
    x = k * a
    return np.pi * a * a * np.where(x > 0, 2 * j1(x) / np.where(x > 0, x, 1.0), 1.0)


@dataclass(frozen=True, eq=False)
class Kernel:
    """F(k) of one hole's light, tabulated for 0 <= k <= kmax (1/mm).

    tail / density estimates the sum of F(G)^2 over the reciprocal vectors beyond kmax.
    """
    k: np.ndarray
    F: np.ndarray
    tail: float = 0.0

    def __call__(self, q):
        return np.interp(q, self.k, self.F)

    @property
    def kmax(self):
        return float(self.k[-1])

    @property
    def F0(self):
        return float(self.F[0])


def true_kernel(p, d, rho_sce=0.05, kmax=100.0, dk=0.002):
    """F = W H for the true light.

    Tail: far out, the pupil edge gives <W^2> = 2 pi p w(R)^2 / k^3. The hole gives <H^2> = 1 for a point hole and
    (pi a^2)^2 4 / (pi (k a)^3) for a hole of radius a. There are k dk / (2 pi density) reciprocal vectors per dk.
    """
    k = np.arange(0.0, kmax + dk / 2, dk)
    a = d / 2
    edge = 10.0 ** (-2 * rho_sce * (p / 2) ** 2)
    tail = p * edge / kmax if a == 0 else p * edge * (np.pi * a * a) ** 2 / (np.pi * a**3 * kmax**4)
    return Kernel(k, window_transform(k, p, rho_sce) * hole_transform(k, d), float(tail))


def film_kernel(p, d, rho_sce=0.05, kmax=100.0, dk=0.002):
    """F for the light of `film.weights`, by a Hankel transform split where the hole meets the pupil edge."""
    k = np.arange(0.0, kmax + dk / 2, dk)
    R, a = p / 2, d / 2
    n = int(kmax * (R + a)) + 128
    f = lambda r: film_light(r, p, d, rho_sce)
    return Kernel(k, _hankel(f, 0.0, abs(R - a), k, n) + _hankel(f, abs(R - a), R + a, k, n))


def light_integral(p, d, rho_sce=0.05):
    """F(0): the light of one hole integrated over all pupil positions (mm^4), W(0) H(0)."""
    return float(sce_integral(p / 2, rho_sce) * hole_transform(0.0, d)[0])


def square_integral(p, d, rho_sce=0.05, n=400):
    """Integral of t(r)^2 over the plane (mm^6) for the true light: the variance of a random layout per unit density."""
    R, a = p / 2, d / 2
    total = 0.0
    for lo, hi in ((0.0, abs(R - a)), (abs(R - a), R + a)):
        phi, w = _nodes(n)
        r = lo + (hi - lo) * (1 - np.cos(phi)) / 2
        total += float(np.sum(w * hole_light(r, p, d, rho_sce) ** 2 * 2 * np.pi * r * (hi - lo) / 2 * np.sin(phi)))
    return total


# ----------------------------------------------------------------------------------------------- lattices

def hexagonal(s):
    return np.array([s, 0.0]), np.array([s / 2, s * np.sqrt(3) / 2])


def square(s):
    return np.array([s, 0.0]), np.array([0.0, s])


def cell_area(a1, a2):
    return float(abs(a1[0] * a2[1] - a1[1] * a2[0]))


def reciprocal(a1, a2, kmax):
    """Reciprocal vectors G != 0 with |G| <= kmax (1/mm) of the lattice spanned by a1 and a2 (mm)."""
    A = np.column_stack([a1, a2]).astype(float)
    B = 2 * np.pi * np.linalg.inv(A).T
    n1, n2 = (int(kmax * np.hypot(*v) / (2 * np.pi)) + 1 for v in (a1, a2))  # G . a_i = 2 pi m_i
    m1, m2 = np.meshgrid(np.arange(-n1, n1 + 1), np.arange(-n2, n2 + 1))
    m = np.column_stack([m1.ravel(), m2.ravel()])
    G = m[(m != 0).any(axis=1)] @ B.T
    return G[np.hypot(G[:, 0], G[:, 1]) <= kmax]


def ripple_from_norms(kernel, q, density):
    """Ripple of a lattice of this density whose reciprocal vectors G != 0 have norms q (all within kmax)."""
    return float(np.sqrt(np.sum(kernel(q) ** 2) + kernel.tail / density) / kernel.F0)


def lattice_ripple(kernel, a1, a2):
    """SD / mean of the total light over all pupil positions on the lattice spanned by a1 and a2."""
    G = reciprocal(a1, a2, kernel.kmax)
    return ripple_from_norms(kernel, np.hypot(G[:, 0], G[:, 1]), 1 / cell_area(a1, a2))


def jitter_ripple(kernel, a1, a2, sigma, t2):
    """Ripple of the lattice with independent Gaussian shifts of SD sigma per coordinate (`film.lattice` jitter).

    The shift turns part of each Bragg term into a diffuse term: the structure factor is
    1 - exp(-sigma^2 k^2) plus the lattice sum weighted by exp(-sigma^2 G^2). t2 is `square_integral`.
    Without shifts (sigma = 0) this is `lattice_ripple`; with large shifts it is `random_ripple`.
    """
    rho = 1 / cell_area(a1, a2)
    G = reciprocal(a1, a2, kernel.kmax)
    q = np.hypot(G[:, 0], G[:, 1])
    bragg = np.sum(kernel(q) ** 2 * np.exp(-(sigma * q) ** 2)) + kernel.tail / rho
    damped = np.trapezoid(kernel.F**2 * np.exp(-(sigma * kernel.k) ** 2) * kernel.k, kernel.k) / (2 * np.pi)
    return float(np.sqrt(rho * (t2 - damped) + rho * rho * bragg) / (rho * kernel.F0))


def random_ripple(p, d, density, rho_sce=0.05):
    """Ripple of holes placed at random (Poisson) with this density: Var = density * integral of t^2."""
    return float(np.sqrt(density * square_integral(p, d, rho_sce)) / (density * light_integral(p, d, rho_sce)))


# ----------------------------------------------------------------------------------------------- first-shell rule

def first_zero(p, rho_sce=0.05):
    """First zero of W, as x = k p / 2 (the J1 zero 3.8317 for a hard pupil)."""
    if rho_sce == 0:
        return J1_ZERO
    R = p / 2
    xs = np.arange(2.0, 12.0, 0.02)
    v = window_transform(xs / R, p, rho_sce)
    i = int(np.argmax(np.sign(v[1:]) != np.sign(v[:-1])))
    if np.sign(v[i + 1]) == np.sign(v[i]):
        raise ValueError("no zero of the window transform below x = 12")
    return float(brentq(lambda x: window_transform(np.array([x / R]), p, rho_sce)[0], xs[i], xs[i + 1], xtol=1e-13))


def first_shell_hex(p, rho_sce=0.05):
    """Hexagonal spacing / pupil at which the first shell, |G| = 4 pi / (sqrt(3) s), meets the first zero of W."""
    return float(2 * np.pi / (np.sqrt(3) * first_zero(p, rho_sce)))


# ----------------------------------------------------------------------------------------------- direct sums

def lattice_points(a1, a2, extent):
    """All lattice points i a1 + j a2 inside the square |x|, |y| < extent."""
    A = np.column_stack([a1, a2]).astype(float)
    n = int(np.ceil(np.sqrt(2) * extent * np.abs(np.linalg.inv(A)).sum(axis=1).max())) + 2
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    pts = np.column_stack([i.ravel(), j.ravel()]) @ A.T
    return pts[np.all(np.abs(pts) < extent, axis=1)]


def cell_grid(a1, a2, n):
    """The n x n midpoints of the unit cell spanned by a1 and a2."""
    f = (np.arange(n) + 0.5) / n
    i, j = np.meshgrid(f, f, indexing="ij")
    return np.column_stack([i.ravel(), j.ravel()]) @ np.array([a1, a2], float)


def hole_lights(holes, positions, light, reach, chunk=4096):
    """Light of every hole for every position, light(r) for r < reach and 0 beyond. Returns (n_positions, n_holes)."""
    out = np.zeros((len(positions), len(holes)))
    for k in range(0, len(positions), chunk):
        x = positions[k:k + chunk]
        r = np.hypot(holes[None, :, 0] - x[:, None, 0], holes[None, :, 1] - x[:, None, 1])
        near = r < reach
        block = np.zeros_like(r)
        block[near] = light(r[near])
        out[k:k + chunk] = block
    return out
