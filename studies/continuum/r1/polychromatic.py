"""Optimize physical ring phases at five wavelengths using exact pupil shifts."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from pinhole_vision.optics import POLY_L, POLY_W, thibos_lca

LAM = 0.555
R = 2.0
WEIGHTS = np.array(POLY_W) / sum(POLY_W)


def projection(n, q, order):
    """Integrate y exactly. Split x at every ring crossing and tangent."""
    r = R * np.sqrt(np.arange(n + 1) / n)
    end = R - q / 2
    cross = np.arange(n + 1) * R**2 / (2 * n * q)
    breaks = np.unique(np.clip(np.r_[0, end, r + q/2, r - q/2, q/2 - r, cross], 0, end))
    z, w = np.polynomial.legendre.leggauss(order)
    half = np.diff(breaks) / 2
    x = ((breaks[:-1] + half)[:, None] + half[:, None] * z).ravel()
    wx = (half[:, None] * w).ravel()
    l, h = (x - q / 2)**2, (x + q / 2)**2
    y2 = np.maximum(0, np.concatenate([r[None, :]**2 - l[:, None], r[None, :]**2 - h[:, None]], axis=1))
    y = np.sqrt(np.sort(np.minimum(y2, np.maximum(0, R**2 - h[:, None])), axis=1))
    iy, ix = np.nonzero(np.diff(y, axis=1) > 0)
    mid2 = ((y[iy, ix + 1] + y[iy, ix]) / 2)**2
    i = np.minimum(n - 1, ((mid2 + l[iy]) * n / R**2).astype(int))
    j = np.minimum(n - 1, ((mid2 + h[iy]) * n / R**2).astype(int))
    area = 4 / (np.pi * R**2) * wx[iy] * (y[iy, ix+1] - y[iy, ix])
    return x[iy], area, i*n+j


def matrices(n, freq, depths, order):
    data = []
    for lam, weight in zip(POLY_L, WEIGHTS):
        rows = []
        for f in freq:
            cycles = f * 180 / np.pi
            q = lam * 1e-3 * cycles
            x, area, pair = projection(n, q, order)
            t = (depths - thibos_lca(lam) + thibos_lca(LAM)) * 2*np.pi*cycles*1e-3
            for k in t:
                coef = area * np.exp(1j*k*x)
                rows.append(np.bincount(pair, coef.real, minlength=n*n) + 1j*np.bincount(pair, coef.imag, minlength=n*n))
        H = np.array(rows)
        cols = np.flatnonzero(np.any(H != 0, axis=0))
        data.append((LAM/lam, cols//n, cols%n, np.ascontiguousarray(H[:,cols]*weight)))
    return data


def objective(v, n, data, beta, hybrid, only_values=False):
    a = v[:n] if hybrid else np.ones(n)
    phi = v[n:] if hybrid else v
    norm = np.sqrt(np.mean(a*a))
    if norm < 1e-9:
        return 1e4, np.zeros_like(v)
    cache, vals = [], 0.0
    for scale, i, j, mat in data:
        phase = np.exp(1j*scale*(phi[i]-phi[j]))
        z = phase*a[i]*a[j]
        vals = vals + (mat @ z).real / norm
        cache.append((phase,z))
    if only_values:
        return vals
    m = vals.min()
    weight = np.exp(-beta*(vals - m))
    loss = -m + np.log(weight.sum())/beta
    weight /= weight.sum()
    gp, ga = np.zeros(n), -(weight @ vals) * a / (n*norm**2)
    for (scale,i,j,mat),(phase,z) in zip(data,cache):
        coef = (weight @ mat) / norm
        p = -scale*(coef*z).imag
        gp += np.bincount(i, p, minlength=n) - np.bincount(j, p, minlength=n)
        if hybrid:
            g = (coef*phase).real
            ga += np.bincount(i,g*a[j],minlength=n) + np.bincount(j,g*a[i],minlength=n)
    return loss, -np.r_[ga,gp] if hybrid else -gp


def run(n, nf, nm, order, refine, tag=""):
    freq, depths = np.linspace(4,16,nf), np.linspace(0,4,nm)
    data = matrices(n, freq, depths, order)
    base = json.loads((REPO/"results/edof_bounds.json").read_text())["section_radial_and_end2end"]["end2end_dM4"]
    def resample(values):
        return np.interp((np.arange(n)+0.5)/n,(np.arange(len(values))+0.5)/len(values),values)
    def old(k):
        return resample(base[k]["profile_a"]),resample(base[k]["profile_phi"])
    focus = 2*np.pi*R**2*(np.arange(n)+0.5)/n/LAM
    ph = old("radial_phase")[1]
    hx = old("radial_cx_hyb")
    rng = np.random.default_rng(23)
    seeds = [(False,np.ones(n),ph),(False,np.ones(n),focus),
             (False,np.ones(n),focus+rng.normal(0,0.8,n)),(True,*hx),
             (True,*old("radial_cx_hiT"))]
    if refine:
        saved = json.loads((HERE/refine).read_text())
        seeds = [(k != "phase",resample(d["a"]),resample(d["phase"])) for k,d in saved["best"].items()]
    best, history = {}, []
    for hybrid,a,p in seeds:
        key = "hybrid" if hybrid else "phase"
        if hybrid and not any(t[0] == "hybrid" for t in history):
            seeds.append((True,np.ones(n),np.array(best["phase"]["phase"])))
        v = np.r_[a,p] if hybrid else p
        bounds = [(0,1)]*n + [(None,None)]*n if hybrid else None
        if not history:
            direction = rng.normal(size=len(v))
            loss,g = objective(v,n,data,53,hybrid)
            fd = (objective(v+1e-6*direction,n,data,53,hybrid)[0]-objective(v-1e-6*direction,n,data,53,hybrid)[0])/2e-6
            assert abs(g @ direction-fd) < 1e-7
        for beta, nit in [(70,100),(300,160),(1200,180),(5000,220)]:
            res = minimize(objective,v,args=(n,data,beta,hybrid),jac=True,bounds=bounds,
                           method="L-BFGS-B",options={"ftol":1e-13,"gtol":2e-8,"maxiter":nit,"maxcor":14})
            v = res.x
        value = objective(v,n,data,1,hybrid,True).min()
        a = v[:n] if hybrid else np.ones(n)
        p = v[n:] if hybrid else v
        history.append((key,float(value),float(np.mean(a*a))))
        print(history[-1], flush=True)
        if key not in best or value > best[key]["train"]:
            best[key] = dict(train=float(value),a=a.tolist(),phase=p.tolist(),T=float(np.mean(a*a)))
        output = dict(rings=n,frequencies=nf,depths=nm,quadrature=order,history=history,best=best)
        (HERE/f"poly_{n}{tag}.json").write_text(json.dumps(output,indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rings",type=int,default=32)
    ap.add_argument("--freq",type=int,default=13)
    ap.add_argument("--depth",type=int,default=17)
    ap.add_argument("--order",type=int,default=5)
    ap.add_argument("--refine")
    ap.add_argument("--tag",default="")
    args = ap.parse_args()
    run(args.rings,args.freq,args.depth,args.order,args.refine,args.tag)

