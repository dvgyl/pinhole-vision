"""Continuum one-shift phase bounds, exact slit optimum, and a split slit."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize_scalar

HERE = Path(__file__).resolve().parent
A = .004
Q = .0003125
L = 555e-9
F = Q/L
B = (A-Q)/2


def phase_bounds(span, n=280, nm=105, witness=False):
    k = np.pi * F * span
    width = B/n
    x = (np.arange(n)+.5)*width
    t = np.linspace(0,k,nm)
    tt = np.linspace(0,k,8001)
    fine = np.cos(tt[:,None]*x)*(2*width/A)*np.sinc(tt[:,None]*width/(2*np.pi))
    for _ in range(8):
        mat = (2*width/A)*np.cos(t[:,None]*x)*np.sinc(t[:,None]*width/(2*np.pi))
        res = linprog(np.r_[np.zeros(n),-1.],A_ub=np.c_[-mat,np.ones(len(t))],b_ub=np.zeros(len(t)),
                      bounds=[(-1,1)]*n+[(None,None)],method="highs")
        assert res.success
        h = np.clip(res.x[:-1],-1,1)
        vv = fine@h
        bad = np.flatnonzero((vv[1:-1]<=vv[:-2])&(vv[1:-1]<=vv[2:])&(vv[1:-1]<res.x[-1]-3e-8))+1
        if not len(bad) or _ == 7:
            break
        t = np.unique(np.r_[t,tt[bad]])
    alpha = np.maximum(0.,-res.ineqlin.marginals)
    alpha /= alpha.sum()
    t,alpha = t[alpha>0],alpha[alpha>0]
    nfine = 28000
    dw = B/nfine
    xx = (np.arange(nfine)+.5)*dw
    cos = np.cos(xx[:,None]*t)
    dual = (2*dw/A)*(cos @ (alpha*np.sinc(t*dw/(2*np.pi))))
    kernel = cos@alpha
    lip = t@alpha
    uncertain = np.abs(kernel) <= lip*dw/2 + 1e-12
    upper = np.sum(abs(dual)) + uncertain.sum()*(2*dw/A)*(lip*dw/2 + 1e-12)
    lower = vv.min() - (tt[1]*B)**2*(2*B/A)/24
    err = 1e-11
    if witness:
        return h,t,alpha
    return dict(lower=float(lower-err),upper=float(upper+err),active=int((alpha>0).sum()),
                n=n,nm=nm,phase_grid=float(res.x[-1]))


def slits(span):
    k = np.pi*F*span
    limit = min(A-Q,2*np.pi/k)
    def val(w):
        return (w/A)/np.sqrt((Q+w)/A)*np.sinc(k*w/(2*np.pi))
    opt = minimize_scalar(lambda w:-val(w),bounds=(0,limit),method="bounded",options={"xatol":1e-17})
    # Window centers differ by Q. For w <= Q/2 only one directed overlap exists.
    limit2 = min(Q/2,A-Q,2*np.pi/k)
    def split(w):
        return np.sqrt(w/(2*A))*np.sinc(k*w/(2*np.pi))
    opt2 = minimize_scalar(lambda w:-split(w),bounds=(0,limit2),method="bounded",options={"xatol":1e-17})
    return dict(slit=float(val(opt.x)),slit_overlap_m=float(opt.x),split=float(split(opt2.x)),
                split_width_m=float(opt2.x),split_T=float(2*opt2.x/A))


if __name__ == "__main__":
    rows = []
    for span in [1,2,4,6,8,12,24,48,96]:
        row = dict(span=span,**phase_bounds(span,n=max(280,round(span*11)),nm=max(105,round(span*2.3))),**slits(span),
                   triangle_upper=2/(A*F*span),passive_upper=np.sqrt(2/(A*F*span)))
        print(row,flush=True)
        rows.append(row)
    (HERE/"one_dimensional.json").write_text(json.dumps(rows,indent=2))

