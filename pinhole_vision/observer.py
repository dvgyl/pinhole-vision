"""Two observers on the retinal image.

The letter observer identifies a tumbling E (4 alternatives) after whitening by Barten's internal noise: photon noise
1/(eta p E) plus lateral-inhibition noise Phi0/(1 - exp(-(u/u0)^2)). One efficiency constant, kappa, turns whitened
signal distance into d'. The sharp-template reader matches letters as they look in focus; the ideal reader knows its
own blur. The grating observer reads the cutoff frequency of the transfer function instead.
"""
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import NamedTuple
import numpy as np
from scipy.ndimage import zoom
from .optics import ARCMIN, STANDARD_GRID, POLY_L, POLY_W, Eye, Grid, psf, retinal_image

BARTEN = MappingProxyType(dict(k=3.0, T=0.1, eta=0.03, p_ph=1.24e6, Phi0=3e-8, u0=7.0, Xmax=12.0, Nmax=15.0, sigma0=0.5))
CRIT = 0.625


def neural_noise(u, E_td, b=BARTEN):
    """Barten's noise spectrum at frequency u (cpd) and retinal illuminance E_td (trolands)."""
    return 1 / (b["eta"] * b["p_ph"] * max(E_td, 1e-9)) + b["Phi0"] / (1 - np.exp(-(u / b["u0"]) ** 2))


# ---------- grating observer (Barten 1999 physical model, optics removed)
def csf_neural(u, E_td, X0=2.0, b=BARTEN):
    u = np.maximum(u, 1e-6)
    spatial = (2 / b["T"]) * (1 / X0**2 + 1 / b["Xmax"] ** 2 + u**2 / b["Nmax"] ** 2)
    return 1 / (b["k"] * np.sqrt(spatial * neural_noise(u, E_td, b)))


def intrinsic_mtf(u, b=BARTEN):
    """Retinal/neural sampling blur of Barten's model (sigma0 in arcmin)."""
    s = b["sigma0"] / 60.0  # degrees
    return np.exp(-2 * np.pi**2 * s**2 * u**2)


def cutoff_cpd(f, mtf, E_td):
    """Lowest frequency where retinal modulation x neural sensitivity drops below threshold (=1)."""
    g = mtf * intrinsic_mtf(f) * csf_neural(f, E_td)
    ok = g >= 1.0
    ok[0] = True
    bad = np.nonzero(~ok)[0]
    if len(bad) == 0:
        return f[-1]
    i = bad[0]
    if i == 0:
        return 0.0
    # linear interpolation in log(g)
    g0, g1 = np.log(g[i - 1]), np.log(max(g[i], 1e-12))
    t = g0 / (g0 - g1) if g0 != g1 else 0
    return f[i - 1] + t * (f[i] - f[i - 1])


LETTER_K = 37.3


def logmar(f_c, k=None):
    k = LETTER_K if k is None else k
    return np.log10(k / max(f_c, 1e-6))


# ---------- letter observer
def tumbling_e(stroke_px, angle_k, canvas):
    g = np.zeros((5, 5))
    g[[0, 2, 4], :] = 1
    g[:, 0] = 1
    g = np.rot90(g, angle_k)
    ss = 8
    hi = np.kron(g, np.ones((ss, ss)))
    img = zoom(hi, stroke_px / ss, order=1)
    out = np.zeros((canvas, canvas))
    h, w = img.shape
    if h > canvas:
        c0 = (h - canvas) // 2
        img = img[c0:c0 + canvas, c0:c0 + canvas]; h, w = img.shape
    y0, x0 = canvas // 2 - h // 2, canvas // 2 - w // 2
    out[y0:y0 + h, x0:x0 + w] = np.clip(img, 0, 1)
    return out


def crop(P, shift_px, canvas):
    """Central canvas x canvas of a PSF after moving the main image to the centre.

    It is not renormalised: light outside the canvas (far double images, blur tails) still dilutes the letter
    contrast, as it does on the retina.
    """
    n = P.shape[0]
    fx = np.fft.fftfreq(n)
    ph = np.exp(2j * np.pi * (fx[None, :] * shift_px[0] + fx[:, None] * shift_px[1]))
    Pc = np.real(np.fft.ifft2(np.fft.fft2(P) * ph))
    a = n // 2 - canvas // 2
    c = np.clip(Pc[a:a + canvas, a:a + canvas], 0, None)
    return c / P.sum()


def whitening(dtheta_rad, E_td, canvas, b=BARTEN):
    f = np.fft.fftfreq(canvas, d=dtheta_rad / (np.pi / 180))  # cycles/deg
    U = np.hypot(f[None, :], f[:, None])
    U = np.maximum(U, 1e-3)
    return intrinsic_mtf(U) / np.sqrt(neural_noise(U, E_td, b))


def signals(psf_c, stroke_px, C, Wf):
    """Whitened retinal contrast images of the 4 orientations (Fourier domain, flattened)."""
    canvas = psf_c.shape[0]
    H = np.fft.fft2(np.fft.ifftshift(psf_c))
    out = []
    for k in range(4):
        obj = -C * tumbling_e(stroke_px, k, canvas)
        out.append((np.fft.fft2(obj) * H * Wf).ravel())
    return np.array(out)


def pcorrect(S, T, kappa, nmc=6000, seed=0, ideal=False):
    """4AFC with fixed templates T (rows) and true signals S; white Gaussian noise of unit variance."""
    rng = np.random.default_rng(seed)
    G = np.real(T @ np.conj(T).T) / S.shape[1]  # template covariance
    Lc = np.linalg.cholesky(G + 1e-12 * np.trace(G) * np.eye(4))
    pc = 0.0
    for k in range(4):
        mu = kappa * np.real(T @ np.conj(S[k])) / S.shape[1] - (0.5 * kappa * np.diag(G) if ideal else 0.0)
        z = mu[None, :] + rng.standard_normal((nmc, 4)) @ Lc.T
        pc += np.mean(np.argmax(z, axis=1) == k)
    return pc / 4


def first_crossing(sizes, pc, crit=CRIT):
    """Smallest letter size (logMAR) at which proportion correct first reaches crit, read up from small letters."""
    pc = np.maximum.accumulate(np.asarray(pc))
    if pc[-1] < crit:
        return sizes[-1]
    if pc[0] >= crit:
        return sizes[0]
    i = int(np.argmax(pc >= crit))
    t = (crit - pc[i - 1]) / max(pc[i] - pc[i - 1], 1e-9)
    return sizes[i - 1] + t * (sizes[i] - sizes[i - 1])


def read_down(sizes, pc, crit=CRIT):
    """Clinical rule: read from the largest letters down and stop at the first size below crit."""
    pc = np.asarray(pc)
    if pc[-1] < crit:
        return sizes[-1]
    i = len(pc) - 1
    while i > 0 and pc[i - 1] >= crit:
        i -= 1
    if i == 0:
        return sizes[0]
    t = (crit - pc[i - 1]) / max(pc[i] - pc[i - 1], 1e-9)
    return sizes[i - 1] + t * (sizes[i] - sizes[i - 1])


@dataclass(frozen=True)
class Settings:
    grid: Grid = STANDARD_GRID
    canvas: int = 768
    lo: float = -0.6
    hi: float = 1.3
    nsize: int = 20
    nmc: int = 6000

    @property
    def sizes(self):
        return np.linspace(self.lo, self.hi, self.nsize)

    @property
    def dtheta(self):
        return self.grid.dtheta()

    def censored(self, logmar):
        return bool(logmar >= self.hi - 1e-9 or logmar <= self.lo + 1e-9)


class Acuity(NamedTuple):
    fixed: float
    ideal: float
    censored: bool


@dataclass(frozen=True)
class Observer:
    """Letter observer with every numerical setting and its sharp-letter templates fixed at construction."""
    settings: Settings
    kappa: float
    reference: np.ndarray = field(repr=False, compare=False)

    @classmethod
    def from_kappa(cls, kappa, settings=Settings()):
        P0, _ = psf(settings.grid, Eye(0.0, 3.0), lams=POLY_L, weights=POLY_W)
        return cls(settings, float(kappa), crop(P0, (0.0, 0.0), settings.canvas))

    @classmethod
    def calibrated(cls, settings=Settings(), target=-0.35, luminance=120.0):
        """Bisect kappa so an emmetropic eye behind a 3 mm hole reads `target` logMAR with sharp templates."""
        img = retinal_image(Eye(0.0, 3.0), np.array([[0.0, 0.0]]), 3.0, grid=settings.grid)
        obs = cls.from_kappa(1.0, settings)
        lo, hi = 1e-6, 1e-1
        for _ in range(30):
            k = np.sqrt(lo * hi)
            v = first_crossing(settings.sizes, replace(obs, kappa=k).curve(img, luminance))
            lo, hi = (k, hi) if v > target else (lo, k)
        return replace(obs, kappa=float(np.sqrt(lo * hi)))

    def curve(self, img, luminance, ideal=False):
        """Proportion correct at each letter size of settings.sizes."""
        st = self.settings
        pc = crop(img.psf, img.main_shift_px, st.canvas)
        Wf = whitening(st.dtheta, luminance * img.throughput_mm2, st.canvas)
        out = []
        for lm in st.sizes:
            stroke = 10**lm * ARCMIN / st.dtheta
            S = signals(pc, stroke, 1.0, Wf)
            T = S if ideal else signals(self.reference, stroke, 1.0, Wf)
            out.append(pcorrect(S, T, self.kappa, nmc=st.nmc, ideal=ideal))
        return out

    def acuity(self, img, luminance):
        """Thresholds (logMAR) of the sharp-template and ideal readers; censored if either hits the size range's edge."""
        sizes = self.settings.sizes
        f = first_crossing(sizes, self.curve(img, luminance))
        i = first_crossing(sizes, self.curve(img, luminance, ideal=True))
        return Acuity(float(f), float(i), self.settings.censored(f) or self.settings.censored(i))
