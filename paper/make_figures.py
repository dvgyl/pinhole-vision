"""Generate all four publication PDF figures and numbers.tex macro registry for Paper 2.

Reads strictly from pinhole-vision/results/edof_bounds.json, results/aperture_law.json,
and pinhole-vision/data/U_*.csv so every plotted value and every LaTeX macro is
guaranteed to match the verified numerical results.

Run from pinhole-vision root:
    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python paper/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from studies import aperture_law as al

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean APS Physical Review Applied typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.1,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_GOLD = "#E69F00"
C_GREY = "#555555"
C_DARK = "#1A1A1A"


def load_all():
    eb = json.loads((RESULTS / "edof_bounds.json").read_text())
    ap = json.loads((RESULTS / "aperture_law.json").read_text())
    return eb, ap


def fig1_sdp_dichotomy(eb):
    """Fig. 1: (a) 1D vs 2D continuum Shor SDP scaling; (b) 2D transmittance phase diagram at dM=2 D."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"wspace": 0.30})

    # Panel (a): 1D vs 2D continuum radial scaling
    r1d = [r for r in eb["section_1d_sdp"] if r["dM_D"] > 0]
    dM1 = np.array([r["dM_D"] for r in r1d])
    sdp1 = np.array([r["SDP_ub"] for r in r1d])
    slit1 = np.array([r["slit_min"] for r in r1d])
    cx1 = np.array([r["complex_min"] for r in r1d])

    r2d = [r for r in eb["section_radial_and_end2end"]["sweep_dM"] if r["dM_D"] > 0]
    dM2 = np.array([r["dM_D"] for r in r2d])
    sdp2 = np.array([r["SDP_ub"] for r in r2d])
    ph2 = np.array([r["phase_un"] for r in r2d])
    cx2 = np.array([r["complex_un"] for r in r2d])

    ax1.loglog(dM1, cx1, "s-", color=C_VERM, ms=4.2, lw=1.4, label=r"1D absorbing complex")
    ax1.loglog(dM1, slit1, "^:", color=C_TEAL, ms=4.2, lw=1.2, label=r"1D binary slit")
    ax1.loglog(dM1, sdp1, "--", color=C_DARK, lw=1.3, label=r"1D phase-only SDP bound")

    ax1.loglog(dM2, sdp2, "-", color=C_BLUE, lw=1.4, label=r"2D radial phase-only SDP")
    ax1.loglog(dM2, ph2, "o", color=C_BLUE, mfc="white", ms=4.3, mew=1.1, label=r"2D radial phase ($T=1$)")
    ax1.loglog(dM2, cx2, "d", color=C_GOLD, ms=4.0, mec=C_DARK, mew=0.5, label=r"2D radial complex")

    # Guide slopes
    xg = np.array([2.2, 7.5])
    ax1.loglog(xg, 0.32 * (xg ** -1.0), "-", color=C_GREY, lw=0.8, alpha=0.7)
    ax1.text(4.6, 0.058, r"$\propto \Delta M^{-1}$", fontsize=7.6, color=C_GREY, rotation=-33)

    # Annotate 1D gap at 12 D
    r12 = r1d[-1]
    ax1.annotate(
        f"{r12['cx_over_SDP']:.2f}$\\times$ above\nphase SDP",
        xy=(12.0, r12["complex_min"]), xytext=(3.6, 0.36),
        fontsize=7.2, color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85, connectionstyle="arc3,rad=-0.15"),
    )

    ax1.set_xlabel(r"Defocus span $\Delta M$ (D)")
    ax1.set_ylabel(r"Worst-case signed SNR $s$")
    ax1.set_xlim(0.85, 14.5)
    ax1.set_ylim(0.025, 0.65)
    ax1.legend(loc="lower left", frameon=False, ncol=1, handlelength=1.8, labelspacing=0.28)
    ax1.text(0.03, 0.94, "(a)", transform=ax1.transAxes, fontweight="bold", va="top")

    # Panel (b): 2D Transmittance Phase Diagram at dM = 2 D (grid_n=18, N=256)
    pd = eb["section_2d_sdp"]["phase_diagram_dM2"]
    Ts = np.array([r["T_target"] for r in pd])
    T_act = np.array([r["T_actual"] for r in pd])
    ub_T = np.array([r["SDP_ub_T"] for r in pd])
    ach_T = np.array([r["achieved_T"] for r in pd])
    sdp_ph = pd[-1]["SDP_ub_T"]  # T=1.0

    ax2.axhline(sdp_ph, color=C_BLUE, ls="--", lw=1.2, label=r"Phase-only SDP ceiling ($T=1$)")
    ax2.plot(Ts, ub_T, "o-", color=C_DARK, ms=3.5, lw=1.3, label=r"Fixed-$T$ SDP bound $s_{\mathrm{SDP}}(T)$")
    ax2.plot(T_act, ach_T, "s-", color=C_VERM, ms=4.2, lw=1.4, label=r"Achieved static pupil $s(T)$")

    # Shade region where static achieved pupil beats global phase-only SDP ceiling
    above = ach_T >= sdp_ph
    if np.any(above):
        ax2.fill_between(
            T_act, sdp_ph, np.maximum(ach_T, sdp_ph),
            color=C_TEAL, alpha=0.22, label=r"Static pupil $>$ all phase-only",
        )

    i_best = int(np.argmax(ach_T))
    ax2.annotate(
        f"Peak {ach_T[i_best]/sdp_ph:.2f}$\\times$ phase SDP\n($T={T_act[i_best]:.2f}$)",
        xy=(T_act[i_best], ach_T[i_best]), xytext=(0.45, ach_T[i_best] + 0.014),
        fontsize=7.1, color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85),
    )

    ax2.set_xlabel(r"Pupil transmittance $T$")
    ax2.set_ylabel(r"Worst-case signed SNR $s$ ($\Delta M = 2\,\mathrm{D}$)")
    ax2.set_xlim(0.05, 1.05)
    ax2.set_ylim(0.02, max(ub_T) * 1.22)
    ax2.legend(loc="lower right", frameon=False, handlelength=1.7, labelspacing=0.30)
    ax2.text(0.03, 0.94, "(b)", transform=ax2.transAxes, fontweight="bold", va="top")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_sdp_dichotomy.{ext}", dpi=300)
    plt.close(fig)


def fig2_dual_maps_and_kkt(eb):
    """Fig. 2: (a) Dual marginal contrast map nu*(r); (b) Optimal amplitude mask a*(r); (c) 20-start KKT & convergence."""
    fig = plt.figure(figsize=(7.2, 2.55))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.58, figure=fig)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    mp = eb["section_2d_sdp"]["maps_dM2"]
    gn = mp["grid_n"]
    mask = np.asarray(mp["mask"], dtype=bool)
    nu_grid = np.full((gn, gn), np.nan)
    a_grid = np.full((gn, gn), np.nan)
    nu_grid[mask] = mp["nu_dual"]
    a_grid[mask] = mp["a_opt"]
    ext = [-2.0, 2.0, -2.0, 2.0]

    im1 = ax1.imshow(nu_grid, origin="lower", extent=ext, cmap="coolwarm", interpolation="nearest")
    cb1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.set_label(r"$\tilde{\nu}^*(\mathbf{r})$", fontsize=7.4, labelpad=2)
    cb1.ax.tick_params(labelsize=6.6)
    ax1.set_xlabel(r"$x$ (mm)")
    ax1.set_ylabel(r"$y$ (mm)")
    ax1.set_xticks([-2, 0, 2])
    ax1.set_yticks([-2, 0, 2])
    ax1.set_title(r"Dual contrast field", fontsize=8.3, pad=4)
    ax1.text(0.04, 0.94, "(a)", transform=ax1.transAxes, fontweight="bold", va="top")

    im2 = ax2.imshow(a_grid, origin="lower", extent=ext, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    cb2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.set_label(r"$a^*(\mathbf{r})$", fontsize=7.4, labelpad=2)
    cb2.ax.tick_params(labelsize=6.6)
    ax2.set_xlabel(r"$x$ (mm)")
    ax2.set_xticks([-2, 0, 2])
    ax2.set_yticks([-2, 0, 2])
    ax2.set_yticklabels([])
    sw2 = {r["dM_D"]: r for r in eb["section_2d_sdp"]["sweep_dM"]}[2.0]
    ax2.set_title(f"Optimal $|P|$ ($r={sw2['corr_nu_a']:+.2f}$)", fontsize=8.3, pad=4)
    ax2.text(0.04, 0.94, "(b)", transform=ax2.transAxes, fontweight="bold", va="top")

    # Panel (c): 20-start paired scatter (phase-only vs absorbing from a=1) + inset grid convergence
    mk = eb["section_multistart_kkt"]
    ph_v = np.asarray(mk["phase_vals"])
    cx_v = np.asarray(mk["complex_vals"])
    cx_T = np.asarray(mk["complex_Ts"])

    lo = min(ph_v.min(), cx_v.min()) * 0.94
    hi = max(ph_v.max(), cx_v.max()) * 1.06
    ax3.plot([lo, hi], [lo, hi], "--", color=C_GREY, lw=1.0, label="No gain ($y=x$)")
    sc = ax3.scatter(ph_v, cx_v, c=cx_T, cmap="plasma", vmin=0.5, vmax=0.95, s=26, edgecolor=C_DARK, linewidth=0.45, zorder=4)
    cb3 = plt.colorbar(sc, ax=ax3, fraction=0.046, pad=0.04)
    cb3.set_label(r"Opt. $T$", fontsize=7.5)
    cb3.ax.tick_params(labelsize=6.8)

    ax3.set_xlabel(r"Phase-only local optimum $s_{\mathrm{ph}}$")
    ax3.set_ylabel(r"Absorbing complex $s_{\mathrm{cx}}$")
    ax3.set_xlim(lo, hi)
    ax3.set_ylim(lo, hi)
    ax3.set_title(r"20-start $64^2$ ($\Delta M=4\,\mathrm{D}$)", fontsize=8.3, pad=4)

    # Concise callout of 20/20 improvement + KKT LP + grid convergence
    gc = eb["section_2d_sdp"]["grid_convergence_dM2"]
    ax3.text(
        0.04, 0.87,
        f"{mk['all_improved_count']}/{mk['n_starts']} improve\n"
        f"KKT LP: $+{mk['kkt_lp_max_deriv']*1e4:.1f}\\times 10^{{-4}}$\n"
        f"Ring-10 off-band: ${mk['narrowband_ring10_broadband']:+.3f}$",
        transform=ax3.transAxes, fontsize=6.8, va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )
    ax3.text(0.03, 0.95, "(c)", transform=ax3.transAxes, fontweight="bold", va="top")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_dual_maps_and_kkt.{ext}", dpi=300)
    plt.close(fig)


def fig3_polychromatic_wiener(eb):
    """Fig. 3: (a) Fabricable radial hybrid lens profile; (b) Polychromatic Wiener MSE three-regime illuminance phase diagram."""
    e2 = eb["section_radial_and_end2end"]["end2end_dM4"]
    hyb = e2["radial_cx_hyb"]
    ph = e2["radial_phase"]
    pin = e2["pinhole_opt"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"wspace": 0.36})

    # Panel (a): Radial amplitude a(r) and unwrapped phase phi(r)
    rr = np.asarray(hyb["profile_r_mm"])
    a_hyb = np.asarray(hyb["profile_a"])
    ph_hyb = np.asarray(hyb["profile_phi"]) - hyb["profile_phi"][0]
    ph_ph = np.asarray(ph["profile_phi"]) - ph["profile_phi"][0]
    a_pin = np.asarray(pin["profile_a"])

    l1, = ax1.plot(rr, a_hyb, "-", color=C_VERM, lw=1.6, label=f"Hybrid $|P(r)|$ ($T={hyb['T']:.2f}$)")
    l2, = ax1.plot(rr, a_pin, ":", color=C_TEAL, lw=1.3, label=f"Pinhole $|P(r)|$ ($T={pin['T']:.2f}$)")
    ax1.fill_between(rr, 0, a_hyb, color=C_VERM, alpha=0.10)
    ax1.set_xlabel(r"Pupil radius $r$ (mm)")
    ax1.set_ylabel(r"Amplitude transmittance $|P(r)|$", color=C_VERM)
    ax1.tick_params(axis="y", labelcolor=C_VERM)
    ax1.set_xlim(0.0, 2.0)
    ax1.set_ylim(-0.04, 1.34)

    ax1r = ax1.twinx()
    l3, = ax1r.plot(rr, ph_hyb / (2 * np.pi), "--", color=C_BLUE, lw=1.25, label=r"Hybrid $\phi(r)/2\pi$")
    l4, = ax1r.plot(rr, ph_ph / (2 * np.pi), "-.", color=C_GREY, lw=1.1, label=r"Phase-only $\phi(r)/2\pi$")
    ax1r.set_ylabel(r"Unwrapped phase $\phi(r) / 2\pi$ (waves)", color=C_BLUE)
    ax1r.tick_params(axis="y", labelcolor=C_BLUE)

    lines = [l1, l2, l3, l4]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", ncol=2, frameon=True,
               facecolor="white", framealpha=0.94, edgecolor="#DDDDDD", fontsize=6.2,
               handlelength=1.4, columnspacing=0.7, bbox_to_anchor=(0.08, 0.99))
    ax1.text(0.02, 0.95, "(a)", transform=ax1.transAxes, fontweight="bold", va="top")

    # Panel (b): Polychromatic (Thibos LCA + dispersive) depth-invariant Wiener MSE vs incident photons
    nphs = np.array(sorted(int(k) for k in hyb["wiener_poly_disp"].keys()), dtype=float)
    def get_curve(mod, kind):
        return np.array([mod["wiener_poly_disp"][str(int(n))][kind] for n in nphs])

    ax2.loglog(nphs, get_curve(ph, "worst"), "o-", color=C_BLUE, ms=3.8, lw=1.4, label=r"Phase-only ($T=1$) worst")
    ax2.loglog(nphs, get_curve(pin, "worst"), "^-", color=C_TEAL, ms=3.8, lw=1.3, label=r"Pinhole worst")
    ax2.loglog(nphs, get_curve(hyb, "worst"), "s-", color=C_VERM, ms=4.0, lw=1.6, label=f"Hybrid ($T={hyb['T']:.2f}$) worst")
    ax2.loglog(nphs, get_curve(ph, "mean"), "--", color=C_BLUE, lw=0.95, alpha=0.65, label=r"Phase-only mean")
    ax2.loglog(nphs, get_curve(hyb, "mean"), "--", color=C_VERM, lw=1.0, alpha=0.75, label=r"Hybrid mean")

    # Shade illuminance regimes
    ax2.axvspan(10.0, 120.0, color=C_BLUE, alpha=0.07)
    ax2.axvspan(120.0, 1e5, color=C_VERM, alpha=0.06)
    ax2.text(30.0, 0.22, "Photon-\nstarved", fontsize=6.8, color=C_BLUE, ha="center")
    ax2.text(5.2e3, 0.66, "Practical & bright:\nhybrid wins", fontsize=6.8, color=C_VERM, ha="center")

    ratio_10k = ph["wiener_poly_disp"]["10000"]["worst"] / hyb["wiener_poly_disp"]["10000"]["worst"]
    ax2.annotate(
        f"{ratio_10k:.2f}$\\times$ lower\nworst MSE",
        xy=(1e4, hyb["wiener_poly_disp"]["10000"]["worst"]),
        xytext=(3.2e3, 0.25),
        fontsize=6.9, color=C_VERM, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )

    ax2.set_xlabel(r"Incident photons $N_{\mathrm{ph}}$ ($\sigma_{\mathrm{read}} = 3\,e^-$)")
    ax2.set_ylabel(r"Polychromatic Wiener MSE")
    ax2.set_xlim(9.0, 1.2e5)
    ax2.set_ylim(0.016, 1.28)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
               fontsize=6.4, handlelength=1.5, labelspacing=0.22)
    ax2.text(0.90, 0.94, "(b)", transform=ax2.transAxes, fontweight="bold", va="top")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_polychromatic_wiener.{ext}", dpi=300)
    plt.close(fig)


def fig4_vision_clinical(eb, ap):
    """Fig. 4: (a) Through-focus polychromatic visual acuity (Barten + 4AFC); (b) Clinical small-aperture anchor."""
    sr = eb["section_radial_and_end2end"]
    e2 = sr["end2end_dM4"]
    Ms = np.asarray(sr["Ms_eval"])
    Ms_l = np.asarray(sr["Ms_letter"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"wspace": 0.30})

    # Panel (a): Through-focus visual acuity across M in [0, 4] D
    ax1.plot(Ms, e2["open_4mm"]["barten_day_disp_curve"], ":", color=C_GREY, lw=1.1, label=r"Open 4 mm ($120\,\mathrm{cd/m}^2$)")
    ax1.plot(Ms, e2["kamra_1p60mm"]["barten_day_disp_curve"], "-.", color=C_PURP, lw=1.15, label=r"KAMRA 1.60 mm")
    ax1.plot(Ms, e2["pinhole_opt"]["barten_day_disp_curve"], "--", color=C_TEAL, lw=1.3, label=e2["pinhole_opt"]["label"])
    ax1.plot(Ms, e2["radial_phase"]["barten_day_disp_curve"], "-", color=C_BLUE, lw=1.35, label=r"Radial phase-only ($T=1$)")
    ax1.plot(Ms, e2["radial_cx_hyb"]["barten_day_disp_curve"], "-", color=C_VERM, lw=1.7, label=f"Hybrid ($T={e2['radial_cx_hyb']['T']:.2f}$)")

    # Dim light (3 cd/m^2) worst comparison for phase-only vs hybrid
    ax1.plot(Ms, e2["radial_phase"]["barten_dim_disp_curve"], ":", color=C_BLUE, lw=0.95, alpha=0.65)
    ax1.plot(Ms, e2["radial_cx_hyb"]["barten_dim_disp_curve"], ":", color=C_VERM, lw=1.05, alpha=0.75)

    # Calibrated 4AFC tumbling-E markers for phase-only and hybrid
    ax1.plot(Ms_l, e2["radial_phase"]["letter_4afc_day_M0_to_4"], "o", color=C_BLUE, mfc="white", ms=4.2, mew=1.0, zorder=5)
    ax1.plot(Ms_l, e2["radial_cx_hyb"]["letter_4afc_day_M0_to_4"], "s", color=C_VERM, ms=4.0, mec=C_DARK, mew=0.45, zorder=6)

    ax1.axhline(0.20, color="#999999", ls="--", lw=0.7)
    ax1.text(0.10, 0.225, "20/32 (0.2 logMAR)", fontsize=6.4, color=C_GREY,
             bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.75))
    ax1.text(2.45, 0.34, "Dotted: dim $3\\,\\mathrm{cd/m}^2$\nMarkers: 4AFC E", fontsize=6.6, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.9))

    ax1.set_xlabel(r"Defocus $M$ (D)")
    ax1.set_ylabel(r"Visual acuity (logMAR; lower is sharper)")
    ax1.set_xlim(-0.08, 4.08)
    ax1.set_ylim(-0.22, 0.85)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=6.5, handlelength=1.7, labelspacing=0.22)
    ax1.text(0.91, 0.06, "(a)", transform=ax1.transAxes, fontweight="bold", va="bottom")

    # Panel (b): Clinical small-aperture validation (aperture_law.json + U_*.csv)
    a_c = ap["inputs"]["a"]
    b_c = ap["inputs"]["b"]

    # Measured datasets: KAMRA inlay (FDA P120023), IC-8 lens (FDA P210005), Holladay 1 mm & 2 mm, AO 2 mm
    inl = al.read_csv("U_inlay.csv")
    lens = al.read_csv("U_lens.csv")
    ao = al.read_csv("U_aopupil.csv")

    M_inl = np.asarray(inl["lens_D"])
    y_inl = np.asarray([r["measured"] for r in ap["tests"]["T35_fixed_constants"]["plan"]["rows"]])
    M_inl_r = np.asarray([r["lens"] for r in ap["tests"]["T35_fixed_constants"]["plan"]["rows"]])

    M_lens = np.asarray(lens["lens_D"]) - ap["sets"]["lens"]["centre_D"]
    y_lens = al.value(lens, "lens_eyes_A", "lens_eyes_B")

    # Holladay 1 mm & 2 mm from _shared
    from studies._shared import HD, HOLLADAY, HP
    M_hol = np.asarray(HD)
    y_hol1 = np.asarray([HOLLADAY[m][HP.index(1.0)] for m in HD])
    y_hol2 = np.asarray([HOLLADAY[m][HP.index(2.0)] for m in HD])

    # Law curves using fixed constants (a, b) from Holladay grid
    M_grid = np.linspace(0.0, 5.0, 200)
    law_1p0 = [float(al.law_logmar(m, 1.0, b_c, 10**(-0.05), a_c)) for m in M_grid]
    law_1p6 = [float(al.law_logmar(m, 1.604, b_c, 10**(0.0114), a_c)) for m in M_grid]
    law_2p0 = [float(al.law_logmar(m, 2.0, b_c, 10**(-0.30), a_c)) for m in M_grid]

    ax2.plot(M_grid, law_1p0, "-", color=C_TEAL, lw=1.2, alpha=0.85)
    ax2.plot(M_grid, law_1p6, "-", color=C_VERM, lw=1.35, alpha=0.9)
    ax2.plot(M_grid, law_2p0, "-", color=C_BLUE, lw=1.2, alpha=0.85)

    ax2.plot(M_hol, y_hol1, "o", color=C_TEAL, ms=4.0, label=r"Holladay 1.0 mm")
    ax2.plot(np.abs(M_lens), y_lens, "s", color=C_VERM, ms=3.6, label=r"IC-8 IOL (FDA P210005)")
    ax2.plot(M_inl_r, y_inl, "^", color=C_GOLD, mec=C_DARK, mew=0.45, ms=4.2, label=r"KAMRA (FDA P120023)")
    ax2.plot(M_hol, y_hol2, "d", color=C_BLUE, mfc="white", ms=4.0, mew=1.0, label=r"Holladay 2.0 mm")

    ax2.text(
        0.52, 0.18,
        f"Fixed-const. law:\n"
        f"IC-8 RMS $= {ap['sets']['lens']['rms_fixed_b']:.3f}$\n"
        f"KAMRA RMS $= {ap['tests']['T35_fixed_constants']['plan']['rms_0p5_to_2p5']:.3f}$\n"
        f"Range: ${ap['tests']['T36_lens_range']['measured_D']:.2f}\\,\\mathrm{{D}}$ vs ${ap['tests']['T36_lens_range']['entrance_pupil']['law_D']:.2f}\\,\\mathrm{{D}}$",
        transform=ax2.transAxes, fontsize=6.6, va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )

    ax2.set_xlabel(r"Defocus magnitude $|M - M_0|$ (D)")
    ax2.set_ylabel(r"Clinical visual acuity (logMAR)")
    ax2.set_xlim(-0.15, 5.15)
    ax2.set_ylim(-0.38, 1.02)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=6.5, handlelength=1.5, labelspacing=0.22)
    ax2.text(0.91, 0.06, "(b)", transform=ax2.transAxes, fontweight="bold", va="bottom")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_vision_clinical.{ext}", dpi=300)
    plt.close(fig)


def write_numbers_tex(eb, ap):
    """Write auto-synced LaTeX macro registry numbers.tex strictly from verified JSON outputs."""
    r1d = {r["dM_D"]: r for r in eb["section_1d_sdp"]}
    s2 = eb["section_2d_sdp"]
    sw2 = {r["dM_D"]: r for r in s2["sweep_dM"]}
    pd2 = s2["phase_diagram_dM2"]
    gc2 = {r["grid_n"]: r for r in s2["grid_convergence_dM2"]}
    sr = eb["section_radial_and_end2end"]
    swr = {r["dM_D"]: r for r in sr["sweep_dM"]}
    nrc = {r["N_r"]: r["SDP_ub"] for r in sr["Nr_convergence_dM4"]}
    e2 = sr["end2end_dM4"]
    mk = eb["section_multistart_kkt"]

    ph = e2["radial_phase"]
    hyb = e2["radial_cx_hyb"]
    pin = e2["pinhole_opt"]
    kam = e2["kamra_1p60mm"]
    ic8 = e2["ic8_1p36mm"]
    opn = e2["open_4mm"]

    peak_pd = max(pd2, key=lambda r: r["achieved_over_SDP_phase"])
    nr_diff_pct = abs(nrc[120] - nrc[80]) / nrc[120] * 100.0
    prods = [dM * swr[dM]["SDP_ub"] for dM in (2.0, 3.0, 4.0, 6.0, 8.0)]
    prod_spread_pct = (max(prods) - min(prods)) / np.mean(prods) * 100.0

    w10k_ratio_ph = ph["wiener_poly_disp"]["10000"]["worst"] / hyb["wiener_poly_disp"]["10000"]["worst"]
    w10k_ratio_pin = pin["wiener_poly_disp"]["10000"]["worst"] / hyb["wiener_poly_disp"]["10000"]["worst"]
    day_gain_logmar = ph["barten_day_disp_worst"] - hyb["barten_day_disp_worst"]
    letter_gain_logmar = ph["letter_4afc_day_worst"] - hyb["letter_4afc_day_worst"]
    dim_advantage_ph = hyb["barten_dim_disp_worst"] - ph["barten_dim_disp_worst"]

    macros = [
        "% Auto-generated by paper/make_figures.py from results/edof_bounds.json and results/aperture_law.json.",
        "% Do not edit by hand.",
        f"\\newcommand{{\\OneDSDPFourD}}{{{r1d[4.0]['SDP_ub']:.4f}}}",
        f"\\newcommand{{\\OneDCxFourD}}{{{r1d[4.0]['complex_min']:.4f}}}",
        f"\\newcommand{{\\OneDRatioFourD}}{{{r1d[4.0]['cx_over_SDP']:.2f}}}",
        f"\\newcommand{{\\OneDRatioTwelveD}}{{{r1d[12.0]['cx_over_SDP']:.2f}}}",
        f"\\newcommand{{\\OneDSnrSqTwelveD}}{{{r1d[12.0]['cx_over_SDP']**2:.2f}}}",
        f"\\newcommand{{\\OneDSlitRatioTwelveD}}{{{r1d[12.0]['slit_over_SDP']:.2f}}}",
        f"\\newcommand{{\\TwoDSDPTwoD}}{{{sw2[2.0]['SDP_ub']:.5f}}}",
        f"\\newcommand{{\\TwoDCxUnseenTwoD}}{{{sw2[2.0]['complex_unseen']:.5f}}}",
        f"\\newcommand{{\\TwoDRatioUnseenTwoD}}{{{sw2[2.0]['cx_unseen_over_SDP']:.3f}}}",
        f"\\newcommand{{\\TwoDRatioUnseenOneD}}{{{sw2[1.0]['cx_unseen_over_SDP']:.3f}}}",
        f"\\newcommand{{\\TwoDCorrNuA}}{{{sw2[2.0]['corr_nu_a']:.2f}}}",
        f"\\newcommand{{\\TwoDPhaseDiagPeakRatio}}{{{peak_pd['achieved_over_SDP_phase']:.3f}}}",
        f"\\newcommand{{\\TwoDPhaseDiagPeakT}}{{{peak_pd['T_actual']:.2f}}}",
        f"\\newcommand{{\\GridConvRatioFourteen}}{{{gc2[14]['cx_over_SDP']:.2f}}}",
        f"\\newcommand{{\\GridConvRatioTwentySix}}{{{gc2[26]['cx_over_SDP']:.2f}}}",
        f"\\newcommand{{\\GridConvNTwentySix}}{{{gc2[26]['N']}}}",
        f"\\newcommand{{\\RadSDPFourD}}{{{swr[4.0]['SDP_ub']:.4f}}}",
        f"\\newcommand{{\\RadPhaseUnFourD}}{{{swr[4.0]['phase_un']:.4f}}}",
        f"\\newcommand{{\\RadPhaseFracFourD}}{{{swr[4.0]['phase_un']/swr[4.0]['SDP_ub']*100:.0f}}}",
        f"\\newcommand{{\\RadCxUnFourD}}{{{swr[4.0]['complex_un']:.4f}}}",
        f"\\newcommand{{\\RadScalingSpreadPct}}{{{prod_spread_pct:.1f}}}",
        f"\\newcommand{{\\RadNrConvPct}}{{{nr_diff_pct:.1f}}}",
        f"\\newcommand{{\\RadCxOverPhOneDPct}}{{{(swr[1.0]['cx_over_ph_snr2_un'] - 1.0)*100:.1f}}}",
        f"\\newcommand{{\\RadCxOverPhFourDPct}}{{{(swr[4.0]['cx_over_ph_snr2_un'] - 1.0)*100:.1f}}}",
        f"\\newcommand{{\\HybTransmittance}}{{{hyb['T']:.3f}}}",
        f"\\newcommand{{\\HybBlockedPct}}{{{(1.0 - hyb['T'])*100:.1f}}}",
        f"\\newcommand{{\\PinTransmittance}}{{{pin['T']:.3f}}}",
        f"\\newcommand{{\\HybDayWorst}}{{{hyb['barten_day_disp_worst']:+.3f}}}",
        f"\\newcommand{{\\HybDayMean}}{{{hyb['barten_day_disp_mean']:+.3f}}}",
        f"\\newcommand{{\\HybDayAchrWorst}}{{{hyb['barten_day_achr_worst']:+.3f}}}",
        f"\\newcommand{{\\PhDayWorst}}{{{ph['barten_day_disp_worst']:+.3f}}}",
        f"\\newcommand{{\\PhDayMean}}{{{ph['barten_day_disp_mean']:+.3f}}}",
        f"\\newcommand{{\\PinDayWorst}}{{{pin['barten_day_disp_worst']:+.3f}}}",
        f"\\newcommand{{\\PinDayMean}}{{{pin['barten_day_disp_mean']:+.3f}}}",
        f"\\newcommand{{\\KamraDayWorst}}{{{kam['barten_day_disp_worst']:+.3f}}}",
        f"\\newcommand{{\\OpenDayWorst}}{{{opn['barten_day_disp_worst']:+.3f}}}",
        f"\\newcommand{{\\DayGainLogMAR}}{{{day_gain_logmar:.3f}}}",
        f"\\newcommand{{\\HybDimWorst}}{{{hyb['barten_dim_disp_worst']:+.3f}}}",
        f"\\newcommand{{\\PhDimWorst}}{{{ph['barten_dim_disp_worst']:+.3f}}}",
        f"\\newcommand{{\\PinDimWorst}}{{{pin['barten_dim_disp_worst']:+.3f}}}",
        f"\\newcommand{{\\DimAdvPhaseLogMAR}}{{{dim_advantage_ph:.3f}}}",
        f"\\newcommand{{\\LetterGainLogMAR}}{{{letter_gain_logmar:.3f}}}",
        f"\\newcommand{{\\HybLetterWorst}}{{{hyb['letter_4afc_day_worst']:+.3f}}}",
        f"\\newcommand{{\\PhLetterWorst}}{{{ph['letter_4afc_day_worst']:+.3f}}}",
        f"\\newcommand{{\\PinLetterWorst}}{{{pin['letter_4afc_day_worst']:+.3f}}}",
        f"\\newcommand{{\\WienerTenPhPhase}}{{{ph['wiener_poly_disp']['10']['mean']:.3f}}}",
        f"\\newcommand{{\\WienerTenPhHyb}}{{{hyb['wiener_poly_disp']['10']['mean']:.3f}}}",
        f"\\newcommand{{\\WienerTenKHybMean}}{{{hyb['wiener_poly_disp']['10000']['mean']:.4f}}}",
        f"\\newcommand{{\\WienerTenKHybWorst}}{{{hyb['wiener_poly_disp']['10000']['worst']:.4f}}}",
        f"\\newcommand{{\\WienerTenKPhMean}}{{{ph['wiener_poly_disp']['10000']['mean']:.4f}}}",
        f"\\newcommand{{\\WienerTenKPhWorst}}{{{ph['wiener_poly_disp']['10000']['worst']:.4f}}}",
        f"\\newcommand{{\\WienerTenKPinWorst}}{{{pin['wiener_poly_disp']['10000']['worst']:.4f}}}",
        f"\\newcommand{{\\WienerTenKRatioPh}}{{{w10k_ratio_ph:.2f}}}",
        f"\\newcommand{{\\WienerTenKRatioPin}}{{{w10k_ratio_pin:.2f}}}",
        f"\\newcommand{{\\MultiStartImproved}}{{{mk['all_improved_count']}}}",
        f"\\newcommand{{\\MultiStartTotal}}{{{mk['n_starts']}}}",
        f"\\newcommand{{\\KKTLPVal}}{{{mk['kkt_lp_max_deriv']*1e4:.2f}}}",
        f"\\newcommand{{\\KKTNActive}}{{{mk['kkt_n_active']}}}",
        f"\\newcommand{{\\RingTenInBand}}{{{mk['narrowband_ring10_inband']:.4f}}}",
        f"\\newcommand{{\\RingTenOffBand}}{{{mk['narrowband_ring10_broadband']:+.4f}}}",
        f"\\newcommand{{\\ClinBestHoleMm}}{{{ap['headline']['grid']['best_hole_mm']:.2f}}}",
        f"\\newcommand{{\\ClinInlayRMS}}{{{ap['tests']['T35_fixed_constants']['plan']['rms_0p5_to_2p5']:.3f}}}",
        f"\\newcommand{{\\ClinLensRMS}}{{{ap['sets']['lens']['rms_fixed_b']:.3f}}}",
        f"\\newcommand{{\\ClinLensRangeMeas}}{{{ap['tests']['T36_lens_range']['measured_D']:.2f}}}",
        f"\\newcommand{{\\ClinLensRangeLaw}}{{{ap['tests']['T36_lens_range']['entrance_pupil']['law_D']:.2f}}}",
        "",
    ]
    (OUT / "numbers.tex").write_text("\n".join(macros))
    print(f"Wrote {len(macros)-3} macros to {OUT / 'numbers.tex'}", flush=True)


def main():
    eb, ap = load_all()
    fig1_sdp_dichotomy(eb)
    fig2_dual_maps_and_kkt(eb)
    fig3_polychromatic_wiener(eb)
    fig4_vision_clinical(eb, ap)
    write_numbers_tex(eb, ap)
    print("Generated all 4 figures (PDF + PNG) and numbers.tex in pinhole-vision/paper/", flush=True)


if __name__ == "__main__":
    main()
