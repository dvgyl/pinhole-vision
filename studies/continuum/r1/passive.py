"""Bound the global absorbing optimum on the continuous slit at 12 D."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack
from one_dimensional import A,Q,L,F,B,phase_bounds
HERE = Path(__file__).resolve().parent
SPAN = 12.


def fixed_energy(T,n=256, nm=110):
    dx, shift = A/n, round(n*Q/A)
    assert abs(shift*dx-Q)<1e-14 and (n-shift)%2==0
    ne, ni = (n-shift)//2,n//2
    # The positive edge midpoints locate the right half of the ordered edge list.
    x = dx*(np.arange(ne)+.5)
    left = ne+np.arange(ne)
    right = left + shift
    i = np.abs(left-(n-1)/2).astype(int)
    j = np.abs(right-(n-1)/2).astype(int)
    kmax = np.pi*F*SPAN
    t = np.linspace(0,kmax,nm)
    tt = np.linspace(0,kmax,6001)
    def cosmat(ts):
        return (2*dx/A)*np.cos(ts[:,None]*x)*np.sinc(ts[:,None]*dx/(2*np.pi))
    fine = cosmat(tt)
    ratios = [np.full(ne,r) for r in (.025,.12,.4,1,2.5,8.33,40.)]
    energy = np.r_[np.ones(ni)/ni,np.zeros(ne+1)]
    for iteration in range(8):
        m = len(t)
        freq = np.c_[np.zeros((m,ni)),-cosmat(t),np.ones(m)]
        rr,cc,dd = [],[],[]
        e = np.arange(ne)
        for idx,r in enumerate(ratios):
            for signidx,sgn in enumerate((1,-1)):
                row = (idx*2+signidx)*ne+e
                rr.extend([row,row,row])
                cc.extend([i,j,ni+e])
                dd.extend([-.5*r,-.5/r,np.full(ne,sgn)])
        tang = coo_matrix((np.concatenate(dd),(np.concatenate(rr),np.concatenate(cc))),
                          shape=(len(ratios)*2*ne,ni+ne+1)).tocsr()
        total = vstack((csr_matrix(freq),csr_matrix(energy[None,:]),tang),format="csr")
        res = linprog(np.r_[np.zeros(ni+ne),-1.],A_ub=total,b_ub=np.r_[np.zeros(m),T,np.zeros(tang.shape[0])],
                      bounds=[(0,1)]*ni+[(-1,1)]*ne+[(None,None)],method="highs")
        assert res.success
        I = np.clip(res.x[:ni],0,1)
        cap = np.sqrt(I[i]*I[j])
        h = np.clip(res.x[ni:-1],-cap,cap)
        vals = fine@h
        bad = np.flatnonzero((vals[1:-1]<=vals[:-2])&(vals[1:-1]<=vals[2:])&(vals[1:-1]<res.x[-1]-3e-8))+1
        err = np.max(abs(res.x[ni:-1])-cap)
        if iteration == 7 or (not len(bad) and err<2e-7):
            break
        t = np.unique(np.r_[t,tt[bad]])
        ratios.append(np.sqrt((I[j]+1e-12)/(I[i]+1e-12)).clip(1e-5,1e5))
    eta = max(0.,-res.ineqlin.marginals[len(t)])
    alpha = np.maximum(0.,-res.ineqlin.marginals[:len(t)])
    alpha /= alpha.sum()
    lower=(vals.min()-(tt[1]*B)**2*(2*B/A)/24)/np.sqrt(I.mean())
    return lower,t[alpha>0],alpha[alpha>0],eta,I,h


def supporting_line(t,alpha,eta,n=32768,return_test=False):
    shift = round(n*Q/A)
    assert abs(A*shift/n-Q)<1e-14
    dx = A/n
    x = (np.arange(n-shift)+.5)*dx-B
    K = np.cos(x[:,None]*t)@alpha
    Kp = np.sin(x[:,None]*t)@(alpha*t)
    w = abs(K)+abs(Kp)*dx/2+np.dot(alpha,t*t)*dx*dx/8+1e-12
    v = np.ones(n)
    def action(v):
        g = np.zeros_like(v)
        g[:-shift] += .5*w*v[shift:]
        g[shift:] += .5*w*v[:-shift]
        return g
    if eta>0:
        for it in range(1100):
            vn = np.clip(action(v)/eta,1e-18,1.)
            if np.max(abs(v-vn))<1e-13:
                break
            v = vn
    # Any strictly positive v proves the bound, even before convergence.
    if return_test:
        return v
    intercept = np.maximum(0,action(v)/v-eta).mean()+1e-11
    return float(intercept)


def envelope(lines,phase_upper):
    lines = [(0.,1.),(phase_upper,0.)]+lines
    pts=[1.]
    for i,(a,b) in enumerate(lines):
        for c,d in lines[:i]:
            if abs(d-b)>1e-15 and 0<(a-c)/(d-b)<1:
                pts.append((a-c)/(d-b))
    pts = np.array(pts)
    score = np.min([a/np.sqrt(pts)+b*np.sqrt(pts) for a,b in lines],axis=0)
    idx = np.argmax(score)
    return float(pts[idx]),float(score[idx])


if __name__ == "__main__":
    upper_p = phase_bounds(12,n=360)["upper"]
    lines, hist, best = [], [], 0.
    trials=[.04,.065,.09,.125,.17,.22,.3,.10,.145]
    for iteration in range(19):
        T = trials.pop(0) if trials else loc
        if any(abs(T-r["trial_T"]) < .00008 for r in hist):
            break
        lower,t,alpha,eta,I,h = fixed_energy(T)
        intercept = supporting_line(t,alpha,eta)
        lines.append((intercept,eta))
        loc,upper = envelope(lines,upper_p)
        if lower>best:
            best = lower
            pupil=dict(I_half_center_to_edge=I.tolist(),h_positive=h.tolist())
        hist.append(dict(trial_T=T,actual_T=float(I.mean()),lower=float(lower),intercept=intercept,
                         slope=float(eta),mu_k=t.tolist(),mu_w=alpha.tolist()))
        print(iteration,T,lower,loc,upper,flush=True)
    assert best<=upper
    (HERE/"passive.json").write_text(json.dumps(dict(span=SPAN,n=256,upper=float(upper),lower=float(best),
        phase_upper=upper_p,history=hist,pupil=pupil),indent=2))

