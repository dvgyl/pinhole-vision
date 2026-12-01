"""Certified wave-optics bounds, Shor SDP dual certificates, and end-to-end polychromatic /
visual evaluation for passive extended-depth-of-focus (EDOF) pupils.

Run from the pinhole-vision root:
    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m studies.edof_bounds
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize, linprog

from pinhole_vision.optics import POLY_L, POLY_W, thibos_lca, LAM0_UM, DEG, ARCMIN
from pinhole_vision.observer import (
    cutoff_cpd, logmar as barten_logmar, Observer, Settings, whitening, signals, pcorrect, first_crossing,
)
from ._shared import save_json, load_json

NAME = "edof_bounds"
R_PUPIL = 2.0
LAM0_MM = LAM0_UM * 1e-3
CPD_TO_MM = LAM0_MM / DEG


# ==============================================================================
# 1. 1D Exact Shor SDP (Theorem 1 Dimensional Dichotomy Verification)
# ==============================================================================
def build_1d_problem(N=64, R=R_PUPIL, lam=LAM0_MM, dM=4.0, n_M=17, q_cpd=10.0):
    dx = 2.0 * R / N
    xs = (np.arange(N) - (N - 1) / 2.0) * dx
    r2 = xs ** 2
    dq = max(1, int(round(q_cpd * (lam / DEG) / dx)))
    Ms = np.linspace(0.0, dM, n_M)
    i_idx = np.arange(0, N - dq)
    j_idx = i_idx + dq
    dr2 = r2[i_idx] - r2[j_idx]
    H_list = []
    for M in Ms:
        ph = np.exp(-1j * np.pi * (M * 1e-3) * dr2 / lam)
        H = np.zeros((N, N), dtype=np.complex128)
        H[j_idx, i_idx] += 0.5 * ph
        H[i_idx, j_idx] += 0.5 * np.conj(ph)
        H_list.append(H)
    return np.asarray(H_list), xs, float(dq * dx / (lam / DEG))


def solve_dense_dual_sdp(H_arr, T_target=1.0, schedule=((30.0, 120), (150.0, 160), (700.0, 200), (3000.0, 240))):
    """Zero-solver-trust dual Shor SDP certificate verified by independent eigh."""
    K, N, _ = H_arr.shape
    H_flat = H_arr.reshape(K, N * N)
    scale_z = max(5.0, np.sqrt(K / N) * 6.0)
    x = np.zeros(K + N, dtype=np.float64)
    bounds = ([(None, None)] * (K + N)) if T_target == 1.0 else ([(None, None)] * K + [(0.0, None)] * N)
    inv_sT = 1.0 / np.sqrt(T_target)

    best_cert = np.inf
    best_alpha, best_nu, best_W = None, None, None
    for beta, maxiter in schedule:
        def fg(vec):
            z = vec[:K] * scale_z
            nu = vec[K:]
            ez = np.exp(z - np.max(z))
            al = ez / np.sum(ez)
            M = (al @ H_flat).reshape(N, N)
            M[np.diag_indices(N)] -= nu
            evals, evecs = eigh(M)
            emax = evals[-1]
            s = np.exp(beta * (evals - emax))
            ss = np.sum(s)
            w = s / ss
            lse = emax + np.log(ss) / beta
            W = (evecs * w[None, :]) @ evecs.conj().T
            if T_target == 1.0:
                val = np.mean(nu) + lse
                g_nu = (1.0 / N) - np.real(np.diag(W))
                g_al = np.real(H_flat @ W.T.ravel())
            else:
                val = inv_sT * (np.mean(nu) + T_target * lse)
                g_nu = inv_sT * ((1.0 / N) - T_target * np.real(np.diag(W)))
                g_al = (inv_sT * T_target) * np.real(H_flat @ W.T.ravel())
            g_z = scale_z * al * (g_al - np.dot(al, g_al))
            return val, np.concatenate([g_z, g_nu])
        x = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-14}).x
        z = x[:K] * scale_z
        nu = x[K:] if T_target == 1.0 else np.maximum(0.0, x[K:])
        ez = np.exp(z - np.max(z))
        al = ez / np.sum(ez)
        M = (al @ H_flat).reshape(N, N)
        M[np.diag_indices(N)] -= nu
        evals, evecs = eigh(M)
        emax = float(evals[-1])
        cert = float(np.mean(nu) + emax) if T_target == 1.0 else float(inv_sT * (np.mean(nu) + T_target * emax))
        if cert < best_cert:
            best_cert = cert
            best_alpha = al.copy()
            best_nu = (nu + emax) if T_target == 1.0 else nu.copy()
            s = np.exp(beta * (evals - emax))
            w = s / np.sum(s)
            best_W = (evecs * w[None, :]) @ evecs.conj().T

    # Independent eigh feasibility check
    H_opt = (best_alpha @ H_flat).reshape(N, N)
    if T_target == 1.0:
        min_eig = float(eigh(np.diag(best_nu) - H_opt, eigvals_only=True)[0])
        rigorous = float(np.mean(best_nu) + max(0.0, -min_eig))
    else:
        emax = float(eigh(H_opt - np.diag(best_nu), eigvals_only=True)[-1])
        min_eig = 0.0
        rigorous = float(inv_sT * (np.mean(best_nu) + T_target * emax))
    prim = float(np.min(np.real(H_flat @ best_W.T.ravel()))) * (np.sqrt(T_target) if T_target < 1.0 else 1.0)
    return {"cert": rigorous, "primal_min": prim, "min_slack_eig": min_eig, "nu": best_nu}


def opt_dense_pupil(H_arr, r2, dM, lam=LAM0_MM, mode="phase", n_starts=6, seed=0, init_list=()):
    K, N, _ = H_arr.shape
    rng = np.random.default_rng(seed)
    dc = np.pi * (0.5 * dM * 1e-3) * r2 / lam
    starts = list(init_list) + [np.exp(1j * dc)] + [
        np.exp(1j * (dc + rng.uniform(-np.pi, np.pi, N))) for _ in range(n_starts)
    ]
    best_v, best_P = -np.inf, None
    for idx, P0 in enumerate(starts):
        T0 = float(np.mean(np.abs(P0) ** 2))
        if T0 > 0:
            v0 = float(np.min(np.real(np.einsum("i,kij,j->k", np.conj(P0), H_arr, P0)) / (N * np.sqrt(T0))))
            if (mode == "complex" or abs(T0 - 1.0) < 1e-9) and v0 > best_v:
                best_v, best_P = v0, P0.copy()
        betas = (80.0, 400.0, 2000.0) if idx < len(init_list) else (20.0, 100.0, 500.0, 2500.0)
        if mode == "phase":
            x = np.angle(P0).copy()
            for beta in betas:
                def fg(ph):
                    P = np.exp(1j * ph)
                    HP = np.einsum("kij,j->ki", H_arr, P)
                    vals = np.real(np.einsum("i,ki->k", np.conj(P), HP)) / N
                    vm = np.min(vals)
                    w = np.exp(-beta * (vals - vm))
                    wn = w / np.sum(w)
                    obj = -(vm - np.log(np.sum(w)) / beta)
                    return obj, -(wn @ ((2.0 / N) * np.imag(np.conj(P)[None, :] * HP)))
                x = minimize(fg, x, jac=True, method="L-BFGS-B", options={"maxiter": 160}).x
            P = np.exp(1j * x)
        else:
            x = np.concatenate([np.clip(np.abs(P0), 0.0, 1.0), np.angle(P0)])
            bounds = [(0.0, 1.0)] * N + [(None, None)] * N
            for beta in betas:
                def fg(vec):
                    a, ph = vec[:N], vec[N:]
                    P = a * np.exp(1j * ph)
                    sa2 = float(np.dot(a, a))
                    if sa2 < 1e-12:
                        return 1e6, np.zeros_like(vec)
                    denom = np.sqrt(N * sa2)
                    HP = np.einsum("kij,j->ki", H_arr, P)
                    num = np.real(np.einsum("i,ki->k", np.conj(P), HP))
                    vals = num / denom
                    vm = np.min(vals)
                    w = np.exp(-beta * (vals - vm))
                    wn = w / np.sum(w)
                    obj = -(vm - np.log(np.sum(w)) / beta)
                    wHP = wn @ HP
                    wnum = float(wn @ num)
                    g_a = (2.0 * np.real(np.exp(-1j * ph) * wHP) / denom) - (wnum / denom) * (a / sa2)
                    g_ph = 2.0 * np.imag(np.conj(P) * wHP) / denom
                    return obj, -np.concatenate([g_a, g_ph])
                x = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200}).x
            P = x[:N] * np.exp(1j * x[N:])
        T = float(np.mean(np.abs(P) ** 2))
        v = float(np.min(np.real(np.einsum("i,kij,j->k", np.conj(P), H_arr, P)) / (N * np.sqrt(T))))
        if v > best_v:
            best_v, best_P = v, P.copy()
    return best_v, best_P


def run_1d_section():
    rows = []
    for dM in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0):
        H, xs, q_act = build_1d_problem(N=64, dM=dM, n_M=max(13, int(2 * dM) + 1))
        sdp = solve_dense_dual_sdp(H, T_target=1.0)
        v_ph, P_ph = opt_dense_pupil(H, xs**2, dM, mode="phase", n_starts=6, seed=1)
        # Best refocused 1D binary slit
        dc = np.pi * (0.5 * dM * 1e-3) * (xs**2) / LAM0_MM
        bs_v, bs_T, bs_P = -np.inf, 0.0, None
        for r0 in np.linspace(0.2, R_PUPIL, 40):
            P = (np.abs(xs) <= r0 + 1e-12) * np.exp(1j * dc)
            T = float(np.mean(np.abs(P) ** 2))
            if T == 0:
                continue
            v = float(np.min(np.real(np.einsum("i,kij,j->k", np.conj(P), H, P)) / (len(P) * np.sqrt(T))))
            if v > bs_v:
                bs_v, bs_T, bs_P = v, T, P.copy()
        v_cx, P_cx = opt_dense_pupil(H, xs**2, dM, mode="complex", n_starts=3, seed=2, init_list=[P_ph, bs_P])
        T_cx = float(np.mean(np.abs(P_cx) ** 2))
        rows.append({
            "dM_D": dM, "q_cpd": q_act, "SDP_ub": sdp["cert"], "min_slack_eig": sdp["min_slack_eig"],
            "phase_min": v_ph, "slit_min": bs_v, "slit_T": bs_T,
            "complex_min": v_cx, "complex_T": T_cx,
            "cx_over_SDP": v_cx / sdp["cert"], "slit_over_SDP": bs_v / sdp["cert"],
        })
        print(f"[1D] dM={dM:4.1f}D: SDP={sdp['cert']:.5f} ph={v_ph:.5f} slit={bs_v:.5f} cx={v_cx:.5f} (T={T_cx:.3f}, cx/SDP={v_cx/sdp['cert']:.3f}x)", flush=True)
    return rows


# ==============================================================================
# 2. 2D Continuous-Annulus Exact Sparse Shor SDP (Finite-Pitch & Phase Diagram)
# ==============================================================================
def build_2d_continuous(grid_n=18, R=R_PUPIL, lam=LAM0_MM, dM=2.0, n_M=14,
                        q_cpd_vals=(4.0, 6.0, 8.0, 10.0, 12.0, 14.0), n_angles=8):
    dx = 2.0 * R / grid_n
    coords = (np.arange(grid_n) - (grid_n - 1) / 2.0) * dx
    X, Y = np.meshgrid(coords, coords)
    rr = np.hypot(X, Y)
    mask = rr <= R + 1e-12
    ys, xs = np.nonzero(mask)
    N = len(xs)
    imap = np.full((grid_n, grid_n), -1, dtype=int)
    imap[ys, xs] = np.arange(N)
    xc, yc, r2 = X[mask], Y[mask], rr[mask] ** 2
    cpd_to_mm = lam / DEG
    Ms = np.linspace(0.0, dM, n_M)
    angles = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    lags, lag_weights = [], []

    for q_cpd in q_cpd_vals:
        q_mm = q_cpd * cpd_to_mm
        for th in angles:
            qx, qy = q_mm * np.cos(th), q_mm * np.sin(th)
            ix0, iy0 = int(np.floor(qx / dx)), int(np.floor(qy / dx))
            ii_a, jj_a, wx_a, wy_a, xm_a, ym_a = [], [], [], [], [], []
            for ox in (0, 1):
                dx_off = ix0 + ox
                shx = dx_off * dx - qx
                ax, bx = max(-0.5 * dx, shx - 0.5 * dx), min(0.5 * dx, shx + 0.5 * dx)
                wx = bx - ax
                if wx <= 1e-14:
                    continue
                xrc = 0.5 * (ax + bx)
                for oy in (0, 1):
                    dy_off = iy0 + oy
                    shy = dy_off * dx - qy
                    ay, by = max(-0.5 * dx, shy - 0.5 * dx), min(0.5 * dx, shy + 0.5 * dx)
                    wy = by - ay
                    if wy <= 1e-14:
                        continue
                    yrc = 0.5 * (ay + by)
                    x2, y2 = xs + dx_off, ys + dy_off
                    ok = (x2 >= 0) & (x2 < grid_n) & (y2 >= 0) & (y2 < grid_n)
                    ii = np.nonzero(ok)[0]
                    jj = imap[y2[ok], x2[ok]]
                    ok2 = jj >= 0
                    ii, jj = ii[ok2], jj[ok2]
                    if len(ii) == 0:
                        continue
                    ii_a.append(ii); jj_a.append(jj)
                    wx_a.append(np.full(len(ii), wx)); wy_a.append(np.full(len(ii), wy))
                    xm_a.append(xc[ii] + xrc); ym_a.append(yc[ii] + yrc)
            if not ii_a:
                continue
            ii, jj = np.concatenate(ii_a), np.concatenate(jj_a)
            wx, wy = np.concatenate(wx_a), np.concatenate(wy_a)
            xm, ym = np.concatenate(xm_a), np.concatenate(ym_a)
            M_mm = Ms[:, None] * 1e-3
            W_edge = ((wx * wy) / (dx * dx))[None, :] * np.sinc(M_mm * qx * wx[None, :] / lam) * np.sinc(M_mm * qy * wy[None, :] / lam) * np.exp(
                1j * (np.pi / lam) * M_mm * (2.0 * qx * xm[None, :] + 2.0 * qy * ym[None, :] + qx * qx + qy * qy)
            )
            lags.append((qx, qy, q_cpd, th, ii, jj))
            lag_weights.append(W_edge)
    return {
        "N": N, "grid_n": grid_n, "dx": dx, "R": R, "lam": lam, "dM": dM,
        "xc": xc, "yc": yc, "rr": rr[mask], "r2": r2, "mask": mask,
        "lags": lags, "lag_weights": lag_weights, "Ms": Ms, "n_M": n_M,
        "L": len(lags), "K": len(lags) * n_M,
    }


def _assemble_2d(prob, alpha):
    N, L, n_M = prob["N"], prob["L"], prob["n_M"]
    A = alpha.reshape(L, n_M)
    M = np.zeros((N, N), dtype=np.complex128)
    for l_idx, (_, _, _, _, ii, jj) in enumerate(prob["lags"]):
        we = 0.5 * (A[l_idx] @ prob["lag_weights"][l_idx])
        np.add.at(M, (jj, ii), we)
        np.add.at(M, (ii, jj), np.conj(we))
    return M


def _grad_2d(prob, W):
    L, n_M = prob["L"], prob["n_M"]
    g = np.empty((L, n_M), dtype=np.float64)
    for l_idx, (_, _, _, _, ii, jj) in enumerate(prob["lags"]):
        g[l_idx] = np.real(prob["lag_weights"][l_idx] @ W[ii, jj])
    return g.ravel()


def eval_2d_sparse(P, prob):
    N, L, n_M = prob["N"], prob["L"], prob["n_M"]
    T = float(np.mean(np.abs(P) ** 2))
    if T <= 1e-15:
        return -np.inf, 0.0
    denom = N * np.sqrt(T)
    vals = np.empty((L, n_M), dtype=np.float64)
    for l_idx, (_, _, _, _, ii, jj) in enumerate(prob["lags"]):
        vals[l_idx] = np.real(prob["lag_weights"][l_idx] @ (np.conj(P[jj]) * P[ii])) / denom
    return float(np.min(vals)), T


def solve_2d_dual_sdp(prob, T_target=1.0, schedule=((30.0, 110), (120.0, 140), (450.0, 170), (1600.0, 200))):
    K, N = prob["K"], prob["N"]
    scale_z = max(5.0, np.sqrt(K / N) * 8.0)
    x = np.zeros(K + N, dtype=np.float64)
    bounds = ([(None, None)] * (K + N)) if T_target == 1.0 else ([(None, None)] * K + [(0.0, None)] * N)
    inv_sT = 1.0 / np.sqrt(T_target)
    best_cert = np.inf
    best_alpha, best_nu = None, None
    for beta, maxiter in schedule:
        def fg(vec):
            z = vec[:K] * scale_z
            nu = vec[K:]
            ez = np.exp(z - np.max(z))
            al = ez / np.sum(ez)
            M = _assemble_2d(prob, al)
            M[np.diag_indices(N)] -= nu
            evals, evecs = eigh(M)
            emax = evals[-1]
            s = np.exp(beta * (evals - emax))
            ss = np.sum(s)
            w = s / ss
            lse = emax + np.log(ss) / beta
            W = (evecs * w[None, :]) @ evecs.conj().T
            if T_target == 1.0:
                val = np.mean(nu) + lse
                g_nu = (1.0 / N) - np.real(np.diag(W))
                g_al = _grad_2d(prob, W)
            else:
                val = inv_sT * (np.mean(nu) + T_target * lse)
                g_nu = inv_sT * ((1.0 / N) - T_target * np.real(np.diag(W)))
                g_al = (inv_sT * T_target) * _grad_2d(prob, W)
            g_z = scale_z * al * (g_al - np.dot(al, g_al))
            return val, np.concatenate([g_z, g_nu])
        x = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-13}).x
        z = x[:K] * scale_z
        nu = x[K:] if T_target == 1.0 else np.maximum(0.0, x[K:])
        ez = np.exp(z - np.max(z))
        al = ez / np.sum(ez)
        M = _assemble_2d(prob, al)
        M[np.diag_indices(N)] -= nu
        emax = float(eigh(M, eigvals_only=True)[-1])
        cert = float(np.mean(nu) + emax) if T_target == 1.0 else float(inv_sT * (np.mean(nu) + T_target * emax))
        if cert < best_cert:
            best_cert = cert
            best_alpha = al.copy()
            best_nu = (nu + emax) if T_target == 1.0 else nu.copy()
    H_opt = _assemble_2d(prob, best_alpha)
    if T_target == 1.0:
        min_eig = float(eigh(np.diag(best_nu) - H_opt, eigvals_only=True)[0])
        rigorous = float(np.mean(best_nu) + max(0.0, -min_eig))
    else:
        emax = float(eigh(H_opt - np.diag(best_nu), eigvals_only=True)[-1])
        min_eig = 0.0
        rigorous = float(inv_sT * (np.mean(best_nu) + T_target * emax))
    return {"cert": rigorous, "min_slack_eig": min_eig, "nu": best_nu}


def opt_2d_sparse(prob, mode="phase", T_fixed=None, n_starts=4, seed=0, init_list=()):
    N, L, n_M = prob["N"], prob["L"], prob["n_M"]
    rng = np.random.default_rng(seed)
    dc = np.pi * (0.5 * prob["dM"] * 1e-3) * prob["r2"] / prob["lam"]
    starts = list(init_list) + [np.exp(1j * dc)] + [
        np.exp(1j * (dc + rng.uniform(-np.pi, np.pi, N))) for _ in range(n_starts)
    ]
    best_v, best_P = -np.inf, None
    for idx, P0 in enumerate(starts):
        v0, T0 = eval_2d_sparse(P0, prob)
        if mode == "complex" and T_fixed is None and v0 > best_v:
            best_v, best_P = v0, P0.copy()
        betas = (80.0, 320.0, 1200.0) if idx < len(init_list) else (20.0, 80.0, 320.0, 1200.0)
        if mode == "phase":
            x = np.angle(P0).copy()
            for beta in betas:
                def fg(ph):
                    P = np.exp(1j * ph)
                    vals = np.empty((L, n_M), dtype=np.float64)
                    for l_idx, (_, _, _, _, ii, jj) in enumerate(prob["lags"]):
                        vals[l_idx] = np.real(prob["lag_weights"][l_idx] @ (np.conj(P[jj]) * P[ii])) / N
                    vf = vals.ravel()
                    vm = np.min(vf)
                    w = np.exp(-beta * (vf - vm))
                    wn = (w / np.sum(w)).reshape(L, n_M)
                    obj = -(vm - np.log(np.sum(w)) / beta)
                    wHP = np.zeros(N, dtype=np.complex128)
                    for l_idx, (_, _, _, _, ii, jj) in enumerate(prob["lags"]):
                        we = 0.5 * (wn[l_idx] @ prob["lag_weights"][l_idx])
                        np.add.at(wHP, jj, we * P[ii])
                        np.add.at(wHP, ii, np.conj(we) * P[jj])
                    return obj, -(2.0 / N) * np.imag(np.conj(P) * wHP)
                x = minimize(fg, x, jac=True, method="L-BFGS-B", options={"maxiter": 140}).x
            P = np.exp(1j * x)
        else:
            a0 = np.clip(np.abs(P0), 0.0, 1.0)
            if T_fixed is not None and np.mean(a0**2) > 0:
                a0 = np.clip(a0 * np.sqrt(T_fixed / np.mean(a0**2)), 0.0, 1.0)
            x = np.concatenate([a0, np.angle(P0)])
            bounds = [(0.0, 1.0)] * N + [(None, None)] * N
            pen = 200.0 if T_fixed is not None else 0.0
            for beta in betas:
                def fg(vec):
                    a, ph = vec[:N], vec[N:]
                    P = a * np.exp(1j * ph)
                    sa2 = float(np.dot(a, a))
                    if sa2 < 1e-12:
                        return 1e6, np.zeros_like(vec)
                    denom = np.sqrt(N * sa2)
                    num = np.empty((L, n_M), dtype=np.float64)
                    for l_idx, (_, _, _, _, ii, jj) in enumerate(prob["lags"]):
                        num[l_idx] = np.real(prob["lag_weights"][l_idx] @ (np.conj(P[jj]) * P[ii]))
                    vf = (num / denom).ravel()
                    vm = np.min(vf)
                    w = np.exp(-beta * (vf - vm))
                    wn = (w / np.sum(w)).reshape(L, n_M)
                    obj = -(vm - np.log(np.sum(w)) / beta)
                    wHP = np.zeros(N, dtype=np.complex128)
                    for l_idx, (_, _, _, _, ii, jj) in enumerate(prob["lags"]):
                        we = 0.5 * (wn[l_idx] @ prob["lag_weights"][l_idx])
                        np.add.at(wHP, jj, we * P[ii])
                        np.add.at(wHP, ii, np.conj(we) * P[jj])
                    wnum = float(np.sum(wn * num))
                    g_a = (2.0 * np.real(np.exp(-1j * ph) * wHP) / denom) - (wnum / denom) * (a / sa2)
                    g_ph = 2.0 * np.imag(np.conj(P) * wHP) / denom
                    if T_fixed is not None:
                        diff = sa2 / N - T_fixed
                        obj += 0.5 * pen * diff * diff
                        g_a = g_a - pen * diff * (2.0 * a / N)
                    return obj, -np.concatenate([g_a, g_ph])
                x = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 180}).x
            P = x[:N] * np.exp(1j * x[N:])
        v, _ = eval_2d_sparse(P, prob)
        if v > best_v:
            best_v, best_P = v, P.copy()
    return best_v, best_P


def run_2d_sdp_section():
    # A. Sweep Delta M at grid_n=18 (48-freq SDP vs 132-freq dense complex & unseen 16-angle evaluation!)
    sweep = []
    saved_maps = {}
    for dM in (0.0, 0.5, 1.0, 2.0, 3.0):
        n_M = max(13, int(np.ceil(dM / 0.16)) + 1) if dM > 0 else 1
        prob = build_2d_continuous(grid_n=18, dM=dM, n_M=n_M,
                                   q_cpd_vals=(4.0, 6.0, 8.0, 10.0, 12.0, 14.0), n_angles=8)
        prob_mid = build_2d_continuous(grid_n=18, dM=dM, n_M=n_M,
                                       q_cpd_vals=(4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0), n_angles=12)
        prob_un = build_2d_continuous(grid_n=18, dM=dM, n_M=(3 * n_M - 2 if dM > 0 else 1),
                                      q_cpd_vals=(4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0), n_angles=16)
        sdp = solve_2d_dual_sdp(prob, T_target=1.0)
        v_ph, P_ph = opt_2d_sparse(prob, mode="phase", n_starts=4, seed=11)
        _, P_ph_mid = opt_2d_sparse(prob_mid, mode="phase", n_starts=3, seed=12, init_list=[P_ph])
        # Best pinhole
        dc = np.pi * (0.5 * dM * 1e-3) * prob["r2"] / prob["lam"]
        bp_v, bp_T, bp_P = -np.inf, 0.0, None
        for r0 in np.linspace(0.2 * R_PUPIL, R_PUPIL, 45):
            P = (prob["rr"] <= r0 + 1e-12) * np.exp(1j * dc)
            if np.sum(np.abs(P) ** 2) == 0:
                continue
            v, T = eval_2d_sparse(P, prob_mid)
            if v > bp_v:
                bp_v, bp_T, bp_P = v, T, P.copy()
        inits = [P_ph, bp_P, (prob["rr"] <= 0.55 * R_PUPIL).astype(float) * np.exp(1j * np.angle(P_ph))]
        _, P_cx = opt_2d_sparse(prob_mid, mode="complex", n_starts=2, seed=22, init_list=inits)
        v_cx_tr, T_cx = eval_2d_sparse(P_cx, prob)
        u_ph, _ = eval_2d_sparse(P_ph_mid, prob_un)
        u_cx, _ = eval_2d_sparse(P_cx, prob_un)
        u_pin, _ = eval_2d_sparse(bp_P, prob_un)
        a_cx = np.abs(P_cx)
        corr = float(np.corrcoef(sdp["nu"], a_cx)[0, 1]) if np.std(a_cx) > 1e-4 else 0.0
        sweep.append({
            "dM_D": dM, "N": prob["N"], "K_sdp": prob["K"], "SDP_ub": sdp["cert"],
            "min_slack_eig": sdp["min_slack_eig"], "phase_tr": v_ph, "phase_unseen": u_ph,
            "pinhole_unseen": u_pin, "pinhole_T": bp_T,
            "complex_tr": v_cx_tr, "complex_unseen": u_cx, "complex_T": T_cx,
            "cx_tr_over_SDP": v_cx_tr / sdp["cert"], "cx_unseen_over_SDP": u_cx / sdp["cert"],
            "corr_nu_a": corr,
        })
        if dM == 2.0:
            saved_maps = {
                "grid_n": 18, "mask": prob["mask"].tolist(),
                "nu_dual": sdp["nu"].tolist(), "a_opt": a_cx.tolist(), "phi_opt": np.angle(P_cx).tolist(),
                "SDP_ub": sdp["cert"],
            }
        print(f"[2D-SDP] dM={dM:3.1f}D: SDP={sdp['cert']:.5f} ph_un={u_ph:.5f} cx_un={u_cx:.5f} (T={T_cx:.3f}, un/SDP={u_cx/sdp['cert']:.4f}x, corr={corr:+.3f})", flush=True)

    # B. Transmittance Phase Diagram s_SDP(T) vs achieved s(T) at dM=2.0 D, grid_n=18
    prob2 = build_2d_continuous(grid_n=18, dM=2.0, n_M=14,
                                q_cpd_vals=(4.0, 6.0, 8.0, 10.0, 12.0, 14.0), n_angles=8)
    sdp_ph2 = solve_2d_dual_sdp(prob2, T_target=1.0)["cert"]
    phase_diag = []
    for T_t in (0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00):
        cT = solve_2d_dual_sdp(prob2, T_target=T_t)["cert"]
        vT, PT = opt_2d_sparse(prob2, mode="phase" if T_t == 1.0 else "complex",
                               T_fixed=None if T_t == 1.0 else T_t, n_starts=3, seed=50)
        T_act = float(np.mean(np.abs(PT) ** 2))
        phase_diag.append({
            "T_target": T_t, "T_actual": T_act, "SDP_ub_T": cT, "achieved_T": vT,
            "achieved_over_SDP_phase": vT / sdp_ph2, "SDP_T_over_SDP_phase": cT / sdp_ph2,
        })
        print(f"[PhaseDiag dM=2D] T={T_t:.2f} (act={T_act:.3f}): SDP_ub(T)={cT:.5f} opt={vT:.5f} (opt/SDP_ph={vT/sdp_ph2:.4f}x)", flush=True)

    # C. Grid convergence at dM=2.0 D across grid_n = 14, 18, 22, 26
    grid_conv = []
    for gn in (14, 18, 22, 26):
        pg = build_2d_continuous(grid_n=gn, dM=2.0, n_M=14,
                                 q_cpd_vals=(4.0, 6.0, 8.0, 10.0, 12.0, 14.0), n_angles=8)
        sdpg = solve_2d_dual_sdp(pg, T_target=1.0)
        v_phg, P_phg = opt_2d_sparse(pg, mode="phase", n_starts=3, seed=61)
        dc = np.pi * (1.0e-3) * pg["r2"] / pg["lam"]
        P_ping = (pg["rr"] <= 0.35 * R_PUPIL).astype(float) * np.exp(1j * dc)
        v_cxg, P_cxg = opt_2d_sparse(pg, mode="complex", n_starts=2, seed=62, init_list=[P_phg, P_ping])
        T_cxg = float(np.mean(np.abs(P_cxg) ** 2))
        grid_conv.append({
            "grid_n": gn, "N": pg["N"], "pitch_um": float(pg["dx"] * 1e3),
            "SDP_ub": sdpg["cert"], "phase_tr": v_phg, "complex_tr": v_cxg, "complex_T": T_cxg,
            "cx_over_SDP": v_cxg / sdpg["cert"],
        })
        print(f"[GridConv dM=2D] gn={gn:2d} (N={pg['N']:3d}, dx={pg['dx']*1e3:.0f}um): SDP={sdpg['cert']:.5f} cx={v_cxg:.5f} (T={T_cxg:.3f}, cx/SDP={v_cxg/sdpg['cert']:.4f}x)", flush=True)

    return {"sweep_dM": sweep, "phase_diagram_dM2": phase_diag, "grid_convergence_dM2": grid_conv, "maps_dM2": saved_maps}


# ==============================================================================
# 3. Continuum Radial Shor SDP + True Continuum Champions + End-to-End Physics
# ==============================================================================
def build_radial_continuum(N_r=80, R=R_PUPIL, lam=LAM0_MM, dM=4.0, n_M=17,
                           q_cpd_vals=tuple(np.linspace(4.0, 16.0, 25)), n_quad=220):
    dx = 2.0 * R / n_quad
    c = (np.arange(n_quad) - (n_quad - 1) / 2.0) * dx
    X, Y = np.meshgrid(c, c)
    R2 = X**2 + Y**2
    in_disc = R2 <= R**2
    ring_id = np.full((n_quad, n_quad), -1, dtype=int)
    ring_id[in_disc] = np.clip(((R2[in_disc] / R**2) * N_r).astype(int), 0, N_r - 1)
    n_disc = int(in_disc.sum())
    cpd_to_mm = lam / DEG
    Ms = np.linspace(0.0, dM, n_M)
    H_list = []
    for q_cpd in q_cpd_vals:
        dq_px = int(round(q_cpd * cpd_to_mm / dx))
        if dq_px <= 0 or dq_px >= n_quad:
            continue
        r1, r2 = ring_id[:, :-dq_px], ring_id[:, dq_px:]
        ok = (r1 >= 0) & (r2 >= 0)
        pair_id = r2[ok] * N_r + r1[ok]
        dr2 = R2[:, :-dq_px][ok] - R2[:, dq_px:][ok]
        for M in Ms:
            ph = np.exp(-1j * np.pi * (M * 1e-3) * dr2 / lam)
            re_m = np.bincount(pair_id, weights=ph.real, minlength=N_r * N_r).reshape(N_r, N_r)
            im_m = np.bincount(pair_id, weights=ph.imag, minlength=N_r * N_r).reshape(N_r, N_r)
            A = (re_m + 1j * im_m) / n_disc
            H_list.append(0.5 * N_r * (A + A.conj().T))
    r2_ring = (np.arange(N_r) + 0.5) / N_r * (R**2)
    return {"N": N_r, "R": R, "lam": lam, "dM": dM, "Ms": Ms, "r2": r2_ring, "rr": np.sqrt(r2_ring), "H": np.asarray(H_list)}


def eval_radial_on_prob(P, prob):
    T = float(np.mean(np.abs(P) ** 2))
    return float(np.min(np.real(np.einsum("i,kij,j->k", np.conj(P), prob["H"], P)) / (prob["N"] * np.sqrt(T)))), T


def run_radial_and_end2end():
    q_dense = tuple(np.linspace(4.0, 16.0, 25))
    q_unseen = tuple(np.linspace(4.0, 16.0, 49))
    sweep = []
    champ_4D = {}
    for dM in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        n_M = max(13, int(round(4 * dM)) + 1) if dM > 0 else 1
        prob = build_radial_continuum(N_r=80, dM=dM, n_M=n_M, q_cpd_vals=q_dense, n_quad=220)
        prob_un = build_radial_continuum(N_r=80, dM=dM, n_M=(2 * n_M - 1 if dM > 0 else 1), q_cpd_vals=q_unseen, n_quad=220)
        sdp = solve_dense_dual_sdp(prob["H"], T_target=1.0)
        v_ph, P_ph = opt_dense_pupil(prob["H"], prob["r2"], dM, mode="phase", n_starts=6, seed=1)
        dc = np.pi * (0.5 * dM * 1e-3) * prob["r2"] / LAM0_MM
        bp_v, bp_T, bp_P = -np.inf, 0.0, None
        for k in range(2, prob["N"] + 1):
            P = np.zeros(prob["N"], complex); P[:k] = np.exp(1j * dc[:k])
            v, T = eval_radial_on_prob(P, prob)
            if v > bp_v:
                bp_v, bp_T, bp_P = v, T, P.copy()
        v_cx1, P_cx1 = opt_dense_pupil(prob["H"], prob["r2"], dM, mode="complex", n_starts=3, seed=2, init_list=[P_ph])
        v_cx2, P_cx2 = opt_dense_pupil(prob["H"], prob["r2"], dM, mode="complex", n_starts=2, seed=3, init_list=[bp_P])
        v_cx, P_cx = (v_cx1, P_cx1) if v_cx1 >= v_cx2 else (v_cx2, P_cx2)
        u_ph, _ = eval_radial_on_prob(P_ph, prob_un)
        u_pin, _ = eval_radial_on_prob(bp_P, prob_un)
        u_cx, T_cx = eval_radial_on_prob(P_cx, prob_un)
        sweep.append({
            "dM_D": dM, "SDP_ub": sdp["cert"], "min_slack_eig": sdp["min_slack_eig"],
            "phase_tr": v_ph, "phase_un": u_ph, "pin_un": u_pin, "pin_T": bp_T,
            "complex_tr": v_cx, "complex_un": u_cx, "complex_T": T_cx,
            "cx_over_ph_snr2_un": (u_cx / max(u_ph, 1e-9)) ** 2 if u_ph > 0 else None,
        })
        if dM == 4.0:
            champ_4D = {
                "prob": prob, "P_open": np.exp(1j * dc), "P_pin": bp_P, "pin_d_mm": float(2.0 * R_PUPIL * np.sqrt(bp_T)),
                "P_ic8": (prob["rr"] <= 0.68).astype(complex) * np.exp(1j * dc),
                "P_kamra": (prob["rr"] <= 0.80).astype(complex) * np.exp(1j * dc),
                "P_ph": P_ph, "P_cx_hiT": P_cx1, "P_cx_hyb": P_cx2,
                "nu_dual": sdp["nu"],
            }
        print(f"[Radial-Cont] dM={dM:3.1f}D: SDP={sdp['cert']:.5f} ph_un={u_ph:.5f} cx_un={u_cx:.5f} (T={T_cx:.3f}) pin={u_pin:.5f}", flush=True)

    # Continuum convergence check at dM=4.0 D across N_r = 40, 80, 120
    nr_conv = []
    for nr in (40, 80, 120):
        pr = build_radial_continuum(N_r=nr, dM=4.0, n_M=17, q_cpd_vals=(4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0), n_quad=220)
        sr = solve_dense_dual_sdp(pr["H"], T_target=1.0)
        nr_conv.append({"N_r": nr, "SDP_ub": sr["cert"], "min_slack_eig": sr["min_slack_eig"]})

    # End-to-end 256x256 evaluation of 4 D champions: monochromatic, 5-lam Thibos LCA (dispersive & achromatic),
    # depth-invariant Wiener MSE across illuminance, Barten through-focus visual acuity, AND calibrated tumbling-E 4AFC!
    Ms_eval = np.linspace(0.0, 4.0, 25)
    Ms_letter = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

    N_grid = 128
    NPAD = 256
    L_box = 4.4
    dx = L_box / N_grid
    c = (np.arange(N_grid) - (N_grid - 1) / 2.0) * dx
    X, Y = np.meshgrid(c, c)
    R2 = X**2 + Y**2
    in_disc = R2 <= R_PUPIL**2
    qx = np.fft.fftshift(np.fft.fftfreq(NPAD, d=1.0 / (NPAD * dx)))
    QX, QY = np.meshgrid(qx, qx)
    FQ_un = np.fft.ifftshift(np.hypot(QX, QY) / CPD_TO_MM)
    band = (FQ_un >= 4.0) & (FQ_un <= 16.0)
    f_bins = np.arange(0.0, 42.0, 1.0)
    bin_idx = np.clip(np.round(FQ_un.ravel()).astype(int), 0, len(f_bins) - 1)
    bin_cnt = np.maximum(np.bincount(bin_idx, minlength=len(f_bins)), 1)
    w_norm = np.array(POLY_W) / np.sum(POLY_W)
    q_b = FQ_un[band]
    S_o = 1.0 / (q_b ** 2); S_o /= np.sum(S_o)
    nph_grid = [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0]

    # Reference sharp letter template and self-consistent kappa calibration on this 256x256 grid
    # (matching Observer.calibrated: emmetropic 3 mm eye reads -0.35 logMAR at 120 cd/m^2)
    dtheta_rad = LAM0_MM / (NPAD * dx)
    Wf_day = lambda E_td: whitening(dtheta_rad, E_td, NPAD)
    psf_ref = np.zeros((NPAD, NPAD), dtype=np.float64)
    for lam_um, wl in zip(POLY_L, w_norm):
        sc = lam_um / LAM0_UM
        M_lca = -(thibos_lca(lam_um) - thibos_lca(LAM0_UM))
        lam_mm = lam_um * 1e-3
        R2_s = R2 * (sc**2)
        Pr = np.zeros((NPAD, NPAD), dtype=np.complex128)
        Pr[:N_grid, :N_grid] = (R2_s <= 1.5**2).astype(float) * np.exp(-1j * np.pi * (M_lca * 1e-3) * R2_s / lam_mm)
        Ir = np.abs(np.fft.fft2(Pr)) ** 2
        psf_ref += wl * (np.fft.fftshift(Ir) / (Ir.sum() + 1e-30))
    sizes_e = np.linspace(-0.5, 1.0, 16)
    Wf_ref = Wf_day(120.0 * np.pi * 1.5**2)
    T_ref_cache = [signals(psf_ref, (10.0 ** lm) * ARCMIN / dtheta_rad, 1.0, Wf_ref) for lm in sizes_e]
    lo_k, hi_k = 1e-6, 1e-1
    for _ in range(25):
        kk = np.sqrt(lo_k * hi_k)
        pcs_k = [float(pcorrect(T_s, T_s, kk, nmc=1500, seed=42, ideal=False)) for T_s in T_ref_cache]
        v_k = float(first_crossing(sizes_e, pcs_k))
        lo_k, hi_k = (kk, hi_k) if v_k > -0.35 else (lo_k, kk)
    kappa_cal = float(np.sqrt(lo_k * hi_k))
    print(f"[4AFC Calibration] 256x256 grid kappa_cal={kappa_cal:.6e} (target -0.35 logMAR at 3 mm, 120 cd/m^2)", flush=True)

    models = [
        ("open_4mm", "Open 4 mm", champ_4D["P_open"]),
        ("pinhole_opt", f"Pinhole ({champ_4D['pin_d_mm']:.2f} mm)", champ_4D["P_pin"]),
        ("ic8_1p36mm", "IC-8 IOL (1.36 mm)", champ_4D["P_ic8"]),
        ("kamra_1p60mm", "KAMRA inlay (1.60 mm)", champ_4D["P_kamra"]),
        ("radial_phase", "Radial phase-only (T=1)", champ_4D["P_ph"]),
        ("radial_cx_hiT", "Radial complex (high T)", champ_4D["P_cx_hiT"]),
        ("radial_cx_hyb", "Radial hybrid (mid T)", champ_4D["P_cx_hyb"]),
    ]

    end2end = {}
    for key, label, P_rings in models:
        N_r = len(P_rings)
        a_r = np.abs(P_rings)
        ph_r = np.unwrap(np.angle(P_rings))
        r_idx = np.clip(((R2[in_disc] / R_PUPIL**2) * N_r).astype(int), 0, N_r - 1)
        A2d = np.zeros((N_grid, N_grid)); PH2d = np.zeros((N_grid, N_grid))
        A2d[in_disc] = a_r[r_idx]; PH2d[in_disc] = ph_r[r_idx]
        T = float(np.sum(A2d**2) / np.sum(in_disc))
        area_mm2 = T * np.pi * R_PUPIL**2

        otf_mono, otf_disp, otf_achr = [], [], []
        day_disp, dim_disp, day_achr = [], [], []
        letter_day = []
        for M in Ms_eval:
            Pp = np.zeros((NPAD, NPAD), dtype=np.complex128)
            Pp[:N_grid, :N_grid] = A2d * np.exp(1j * (PH2d - np.pi * (M * 1e-3) * R2 / LAM0_MM))
            om = np.fft.ifft2(np.abs(np.fft.fft2(Pp)) ** 2)
            otf_mono.append(om[band] / (om[0, 0].real + 1e-30))

            od_sum = np.zeros((NPAD, NPAD), dtype=np.complex128)
            oa_sum = np.zeros((NPAD, NPAD), dtype=np.complex128)
            psf_disp = np.zeros((NPAD, NPAD), dtype=np.float64)
            for lam_um, wl in zip(POLY_L, w_norm):
                sc = lam_um / LAM0_UM
                M_eff = M - (thibos_lca(lam_um) - thibos_lca(LAM0_UM))
                lam_mm = lam_um * 1e-3
                R2_s = R2 * (sc**2)
                in_s = R2_s <= R_PUPIL**2
                ri_s = np.clip(((R2_s[in_s] / R_PUPIL**2) * N_r).astype(int), 0, N_r - 1)
                As = np.zeros((N_grid, N_grid)); PHs = np.zeros((N_grid, N_grid))
                As[in_s] = a_r[ri_s]; PHs[in_s] = ph_r[ri_s]
                Pd = np.zeros((NPAD, NPAD), dtype=np.complex128)
                Pd[:N_grid, :N_grid] = As * np.exp(1j * (PHs * (LAM0_UM / lam_um) - np.pi * (M_eff * 1e-3) * R2_s / lam_mm))
                Id = np.abs(np.fft.fft2(Pd)) ** 2
                od = np.fft.ifft2(Id)
                od_sum += wl * (od / (od[0, 0].real + 1e-30))
                psf_disp += wl * (np.fft.fftshift(Id) / (Id.sum() + 1e-30))

                Pa = np.zeros((NPAD, NPAD), dtype=np.complex128)
                Pa[:N_grid, :N_grid] = As * np.exp(1j * (PHs - np.pi * (M_eff * 1e-3) * R2_s / lam_mm))
                oa = np.fft.ifft2(np.abs(np.fft.fft2(Pa)) ** 2)
                oa_sum += wl * (oa / (oa[0, 0].real + 1e-30))

            otf_disp.append(od_sum[band])
            otf_achr.append(oa_sum[band])
            for o_cur, lst_d, lst_n in [(od_sum, day_disp, dim_disp), (oa_sum, day_achr, None)]:
                rmtf = np.maximum(np.bincount(bin_idx, weights=np.real(o_cur).ravel(), minlength=len(f_bins)) / bin_cnt, 0.0)
                lst_d.append(float(barten_logmar(cutoff_cpd(f_bins, rmtf, 120.0 * area_mm2))))
                if lst_n is not None:
                    lst_n.append(float(barten_logmar(cutoff_cpd(f_bins, rmtf, 3.0 * area_mm2))))

            # Tumbling-E 4AFC sharp-template acuity at integer dioptres M in {0, 1, 2, 3, 4}
            if np.any(np.isclose(M, Ms_letter, atol=1e-6)):
                Wf = Wf_day(120.0 * area_mm2)
                pcs = []
                for lm in sizes_e:
                    stroke = (10.0 ** lm) * ARCMIN / dtheta_rad
                    S_sig = signals(psf_disp, stroke, 1.0, Wf)
                    T_sig = signals(psf_ref, stroke, 1.0, Wf)
                    pcs.append(float(pcorrect(S_sig, T_sig, kappa_cal, nmc=1500, seed=42, ideal=False)))
                letter_day.append(float(first_crossing(sizes_e, pcs)))

        otf_mono, otf_disp, otf_achr = np.asarray(otf_mono), np.asarray(otf_disp), np.asarray(otf_achr)
        def wiener(stack):
            mH, mH2 = np.mean(stack, axis=0), np.mean(np.abs(stack) ** 2, axis=0)
            out = {}
            for N_ph in nph_grid:
                nv = (1.0 / (N_ph * T) + 9.0 / ((N_ph * T) ** 2)) / len(q_b)
                W = np.conj(mH) / (mH2 + nv / S_o)
                err = np.sum(S_o[None, :] * np.abs(1.0 - W[None, :] * stack) ** 2, axis=1) + float(np.sum(np.abs(W) ** 2 * nv))
                out[str(int(N_ph))] = {"mean": float(np.mean(err)), "worst": float(np.max(err))}
            return out

        end2end[key] = {
            "label": label, "T": T,
            "mono_min_signed": float(np.sqrt(T) * np.min(np.real(otf_mono))),
            "poly_disp_min_signed": float(np.sqrt(T) * np.min(np.real(otf_disp))),
            "poly_achr_min_signed": float(np.sqrt(T) * np.min(np.real(otf_achr))),
            "barten_day_disp_curve": day_disp, "barten_dim_disp_curve": dim_disp,
            "barten_day_achr_curve": day_achr,
            "barten_day_disp_worst": float(np.max(day_disp)), "barten_day_disp_mean": float(np.mean(day_disp)),
            "barten_dim_disp_worst": float(np.max(dim_disp)),
            "barten_day_achr_worst": float(np.max(day_achr)),
            "letter_4afc_day_M0_to_4": letter_day,
            "letter_4afc_day_worst": float(np.max(letter_day)),
            "wiener_mono": wiener(otf_mono), "wiener_poly_disp": wiener(otf_disp),
            "profile_r_mm": champ_4D["prob"]["rr"].tolist(),
            "profile_a": a_r.tolist(), "profile_phi": ph_r.tolist(),
        }
        print(f"[End2End 4D] {label:24s} T={T:.3f} | poly_disp={end2end[key]['poly_disp_min_signed']:+.4f} | "
              f"Barten day={end2end[key]['barten_day_disp_worst']:+.3f} (mean={end2end[key]['barten_day_disp_mean']:+.3f}) dim={end2end[key]['barten_dim_disp_worst']:+.3f} | "
              f"4AFC E worst={end2end[key]['letter_4afc_day_worst']:+.3f} | W_poly(10k)={end2end[key]['wiener_poly_disp']['10000']['mean']:.4f}/{end2end[key]['wiener_poly_disp']['10000']['worst']:.4f}", flush=True)

    return {
        "sweep_dM": sweep, "Nr_convergence_dM4": nr_conv,
        "Ms_eval": Ms_eval.tolist(), "Ms_letter": Ms_letter.tolist(),
        "end2end_dM4": end2end, "dual_nu_dM4": champ_4D["nu_dual"].tolist(),
    }


# ==============================================================================
# 4. 20-Start Distribution, KKT LP Certificate (P4a) & Narrowband Fragility
# ==============================================================================
def run_multistart_kkt_fragility():
    N, NPAD, L_BOX = 64, 128, 4.8
    dx = L_BOX / N
    c = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(c, c, indexing="xy")
    RR = np.hypot(X, Y)
    MASK = RR <= R_PUPIL
    N_PIX = int(MASK.sum())
    DEF_BASE = np.pi * 1e-3 * RR**2 / LAM0_MM
    qx = np.fft.fftshift(np.fft.fftfreq(NPAD, d=1.0 / (NPAD * dx)))
    QX, QY = np.meshgrid(qx, qx, indexing="xy")
    FQ = np.hypot(QX, QY) / CPD_TO_MM
    band_all = np.fft.ifftshift((FQ >= 4.0) & (FQ <= 16.0))
    ring10 = np.fft.ifftshift(np.abs(FQ - 10.0) <= 1.2)
    Mt = np.linspace(0.0, 4.0, 21)
    dc = 2.0 * DEF_BASE[MASK]

    def v2g(v):
        g = np.zeros((N, N), dtype=np.complex128); g[MASK] = v; return g

    def fg(Pv, bmask, beta):
        P = v2g(Pv); E = float(np.sum(np.abs(Pv) ** 2))
        if E < 1e-12: return 1e6, np.zeros_like(Pv), -1e6
        sc = 1.0 / np.sqrt(N_PIX * E)
        Fs, vals = [], []
        for M in Mt:
            Pp = np.zeros((NPAD, NPAD), dtype=np.complex128)
            Pp[:N, :N] = P * np.exp(-1j * M * DEF_BASE)
            F = np.fft.fft2(Pp); Or = np.fft.ifft2(np.abs(F) ** 2)[bmask]
            Fs.append(F); vals.append(np.real(Or) * sc)
        vals = np.asarray(vals); vm = float(vals.min())
        ex = np.exp(-beta * (vals - vm)); w = ex / ex.sum()
        score = vm - np.log(ex.mean()) / beta
        g = 2.0 * (-0.5 * float(np.sum(w * vals)) / E) * P
        for i, M in enumerate(Mt):
            G = np.zeros((NPAD, NPAD), dtype=np.complex128); G[bmask] = w[i] * sc
            dI = np.real(np.fft.fft2(G)) / (NPAD**2)
            g += (NPAD**2 * np.fft.ifft2(2.0 * dI * Fs[i]))[:N, :N] * np.exp(1j * M * DEF_BASE)
        return -score, -g[MASK], vm

    # 20 random starts for broadband phase-only & complex (from a=1 at each phase optimum!)
    rng = np.random.default_rng(2026)
    ph_vals, cx_vals, cx_Ts = [], [], []
    best_ph_v, best_ph = -1e9, None
    for s in range(20):
        ph0 = dc + rng.uniform(-np.pi, np.pi, N_PIX)
        ph = ph0.copy()
        for b in (20.0, 80.0, 250.0):
            ph = minimize(lambda x: (lambda r: (r[0], np.imag(r[1] * np.conj(np.exp(1j * x)))))(fg(np.exp(1j * x), band_all, b)),
                          ph, jac=True, method="L-BFGS-B", options={"maxiter": 60}).x
        _, _, vph = fg(np.exp(1j * ph), band_all, 250.0)
        ph_vals.append(float(vph))
        if vph > best_ph_v:
            best_ph_v, best_ph = float(vph), ph.copy()
        # Complex strictly from a=1 at this phase optimum
        z = np.concatenate([np.ones(N_PIX), ph])
        bnds = [(0.0, 1.0)] * N_PIX + [(None, None)] * N_PIX
        for b in (80.0, 250.0):
            def fcx(x):
                a, p = x[:N_PIX], x[N_PIX:]; Pv = a * np.exp(1j * p)
                v, g, _ = fg(Pv, band_all, b)
                return v, np.concatenate([np.real(g * np.conj(np.exp(1j * p))), np.imag(g * np.conj(Pv))])
            z = minimize(fcx, z, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 60}).x
        a_opt, p_opt = z[:N_PIX], z[N_PIX:]
        _, _, vcx = fg(a_opt * np.exp(1j * p_opt), band_all, 250.0)
        cx_vals.append(float(vcx))
        cx_Ts.append(float(np.mean(a_opt ** 2)))

    # KKT LP certificate (P4a) on best phase-only optimum
    Pv = np.exp(1j * best_ph); P = v2g(Pv); sc = 1.0 / N_PIX
    vals_all = []
    for M in Mt:
        Pp = np.zeros((NPAD, NPAD), dtype=np.complex128); Pp[:N, :N] = P * np.exp(-1j * M * DEF_BASE)
        vals_all.append(np.real(np.fft.ifft2(np.abs(np.fft.fft2(Pp)) ** 2)[band_all]) * sc)
    vals_all = np.asarray(vals_all); vmin = float(vals_all.min())
    am, aq = np.nonzero(vals_all <= vmin + 2e-3)
    if len(am) > 80:
        ord_i = np.argsort(vals_all[am, aq])[:80]; am, aq = am[ord_i], aq[ord_i]
    b_idx = np.flatnonzero(band_all)
    G_act = np.zeros((len(am), N_PIX))
    for k, (mi, qi) in enumerate(zip(am, aq)):
        M = Mt[mi]
        Pp = np.zeros((NPAD, NPAD), dtype=np.complex128); Pp[:N, :N] = P * np.exp(-1j * M * DEF_BASE)
        F = np.fft.fft2(Pp); G = np.zeros((NPAD, NPAD), dtype=np.complex128); G.ravel()[b_idx[qi]] = sc
        dI = np.real(np.fft.fft2(G)) / (NPAD**2)
        gP = (NPAD**2 * np.fft.ifft2(2.0 * dI * F))[:N, :N] * np.exp(1j * M * DEF_BASE)
        G_act[k] = np.real(gP[MASK] * np.conj(Pv)) - (vals_all[mi, qi] / N_PIX)
    c_lp = np.zeros(N_PIX + 1); c_lp[-1] = -1.0
    A_ub = np.vstack([np.hstack([G_act, np.ones((len(am), 1))]), np.hstack([np.ones((1, N_PIX)), np.zeros((1, 1))])])
    b_ub = np.concatenate([np.zeros(len(am)), [1.0]])
    res_lp = linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, 1.0)] * N_PIX + [(None, None)], method="highs")

    # Narrowband-ring fragility demo (train ONLY on 10 cpd ring, evaluate on full [4, 16] cpd!)
    ph_ring = dc + rng.uniform(-0.5, 0.5, N_PIX)
    for b in (20.0, 80.0, 300.0):
        ph_ring = minimize(lambda x: (lambda r: (r[0], np.imag(r[1] * np.conj(np.exp(1j * x)))))(fg(np.exp(1j * x), ring10, b)),
                           ph_ring, jac=True, method="L-BFGS-B", options={"maxiter": 80}).x
    _, _, ring_in = fg(np.exp(1j * ph_ring), ring10, 300.0)
    _, _, ring_off = fg(np.exp(1j * ph_ring), band_all, 300.0)

    print(f"[20-Start + KKT] phase median={np.median(ph_vals):.5f} max={np.max(ph_vals):.5f} | "
          f"cx median={np.median(cx_vals):.5f} max={np.max(cx_vals):.5f} (T range {np.min(cx_Ts):.3f}..{np.max(cx_Ts):.3f}) | "
          f"KKT_LP={-res_lp.fun:+.3e} (n_act={len(am)}) | ring10 in={ring_in:.4f} -> off={ring_off:+.4f}", flush=True)
    return {
        "n_starts": 20, "phase_vals": ph_vals, "complex_vals": cx_vals, "complex_Ts": cx_Ts,
        "all_improved_count": int(sum(c > p for c, p in zip(cx_vals, ph_vals))),
        "kkt_lp_max_deriv": float(-res_lp.fun), "kkt_n_active": int(len(am)),
        "narrowband_ring10_inband": float(ring_in), "narrowband_ring10_broadband": float(ring_off),
    }


def run():
    for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise RuntimeError(f"Set {name}=1 before running.")
    t0 = time.time()
    ap = load_json("aperture_law.json")
    out = {
        "meta": {"study": NAME, "lam0_um": LAM0_UM, "pupil_diam_mm": 2.0 * R_PUPIL, "runtime_s": 0.0},
        "section_1d_sdp": run_1d_section(),
        "section_2d_sdp": run_2d_sdp_section(),
        "section_radial_and_end2end": run_radial_and_end2end(),
        "section_multistart_kkt": run_multistart_kkt_fragility(),
        "clinical_anchor": {
            "source": "results/aperture_law.json (6 clinical small-aperture datasets)",
            "headline": ap["headline"],
            "T35_inlay_rms_limit": ap["tests"]["T35_fixed_constants"],
            "T36_ic8_range": ap["tests"]["T36_lens_range"],
        },
    }
    out["meta"]["runtime_s"] = round(time.time() - t0, 1)
    save_json(f"{NAME}.json", out)
    print(f"Completed {NAME}.json in {out['meta']['runtime_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run()
