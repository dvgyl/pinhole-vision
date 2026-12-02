"""Compute the shared-phase ring relaxation and a disc orientation upper bound."""
import json
import numpy as np
from polychromatic import HERE,REPO,matrices,WEIGHTS,POLY_L
from scipy.optimize import linprog
from studies.edof_bounds import solve_dense_dual_sdp, opt_dense_pupil, eval_radial_on_prob

def one_direction():
    n=900
    f=16*180/np.pi
    t=np.linspace(0,np.pi*4*f*1e-3,100)
    xmax=2-min(POLY_L)*1e-3*f/2
    dx=xmax/n
    x=(np.arange(n)+.5)*dx
    def chord(x):
        return sum(w*4*np.sqrt(np.maximum(0,4-(x+lam*1e-3*f/2)**2))/(4*np.pi) for lam,w in zip(POLY_L,WEIGHTS))
    rows=np.cos(t[:,None]*x)*chord(x)*dx
    res=linprog(np.r_[np.zeros(n),-1],A_ub=np.c_[-rows,np.ones(len(t))],b_ub=np.zeros(len(t)),bounds=[(-1,1)]*n+[(None,None)],method="highs")
    assert res.success
    al=np.maximum(0.,-res.ineqlin.marginals)
    al/=al.sum()
    t,al=t[al>0],al[al>0]
    dx=xmax/60000
    xx=(np.arange(60000)+.5)*dx
    sup=abs(np.cos(xx[:,None]*t)@al)+dx*(t@al)/2
    return float(np.dot(chord(xx-dx/2),sup)*dx+1e-10)

def ring(n):
    freq=np.linspace(4,16,13); depths=np.linspace(0,4,17)
    K=len(freq)*len(depths)
    H=np.zeros((K,n,n),dtype=complex)
    for _,i,j,mat in matrices(n,freq,depths,8):
        H[:,j,i]+=mat*n/2
        H[:,i,j]+=mat.conj()*n/2
    r2=4*(np.arange(n)+.5)/n
    dual=solve_dense_dual_sdp(H,schedule=((35.,75),(150.,85),(700.,100),(3000.,130)))
    val,ph=opt_dense_pupil(H,r2,4,n_starts=2,seed=51)
    vc,pc=opt_dense_pupil(H,r2,4,mode="complex",n_starts=1,seed=56,init_list=[ph])
    return dict(n=n,sampled_shor=dual["cert"],slack=dual["min_slack_eig"],phase=val,hybrid=vc,T=float(np.mean(abs(pc)**2)))

if __name__=="__main__":
    output=dict(any_phase_disc_upper=one_direction(),achromatic=[ring(n) for n in (40,80)])
    print(output)
    (HERE/"chromatic_bound.json").write_text(json.dumps(output,indent=2))

