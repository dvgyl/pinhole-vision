"""Replay the 12 D continuum primal and dual certificates in decimal arithmetic."""
import json
from decimal import Decimal as D, getcontext
import numpy as np
from one_dimensional import HERE,phase_bounds
from passive import supporting_line

getcontext().prec=56
A=D(".004"); Q=D(".0003125"); B=(A-Q)/2
PI_LO=D("3.14159265358979323846264338327950288419716939937510")
K_LO=PI_LO*12*Q/D(".000000555")
K_HI=K_LO+D("1e-44")
TOL=D("1e-30")
def dec(x): return D(str(x))

def sincos(x):
    # Only small initial angles are passed. The next omitted term bounds the error.
    assert abs(x)<1
    s,st,c,ct=x,x,D(1),D(1)
    for j in range(1,27):
        st*=-x*x/(2*j*(2*j+1))
        ct*=-x*x/(2*j*(2*j-1))
        s+=st; c+=ct
    return s,c

def field(ts,weights,n):
    # Nonnegative midpoints of [0,B]. Use a rotation recurrence for each depth.
    grid=[D(0)]*n; deriv=[D(0)]*n
    ts=[min(K_LO,max(D(0),dec(t))) for t in ts]
    weights=list(map(dec,weights)); sw=sum(weights)
    mean2=D(0)
    for t,w in zip(ts,weights):
        w=w/sw
        step=t*B/n
        ss,cc=sincos(step)
        s,c=sincos(step/2)
        for j in range(n):
            grid[j]+=w*c; deriv[j]-=w*t*s
            s,c=s*cc+c*ss,c*cc-s*ss
        mean2+=w*t*t
    return grid,deriv,mean2

def verify_phase():
    h,t,alpha=phase_bounds(12,n=280,nm=105,witness=True)
    n=16384
    g,gp,m2=field(t,alpha,n)
    dx=B/n
    total=D(0)
    for y,yp in zip(g,gp):
        variation=abs(yp)*dx/2+m2*dx*dx/8+TOL
        term=variation if abs(y)<=variation+TOL else m2*dx*dx/24
        total+=abs(y)+term+TOL
    lower=verify_lower(list(map(dec,h)),B/len(h))
    return 2*dx/A*total,lower

def verify_primal(I,h):
    I=list(map(dec,I)); h=list(map(dec,h))
    ni=len(I); ne=len(h)
    dx=A/(2*ni)
    shift=int(Q/dx)
    for e in range(ne):
        l=ne+e
        i=int(abs(D(l)-ni+D(".5"))); j=int(abs(D(l+shift)-ni+D(".5")))
        cap=max(D(0),(I[i]*I[j]).sqrt()-TOL)
        h[e]=max(-cap,min(cap,h[e]))
    return verify_lower(h,dx)/(sum(I)/ni).sqrt()

def verify_lower(h,dx):
    m=8500
    v=2*dx/A*sum(h)
    for i in range(1,m+1):
        t=K_HI*i/m
        ss,cc=sincos(t*dx)
        s,c=D(0),D(1)
        num=D(0)
        for he in h:
            sn=s*cc+c*ss
            num+=he*(sn-s)
            c,s=c*cc-s*ss,sn
        v=min(v,2*num/(A*t))
    return v-(K_HI/m*B)**2*(2*B/A)/24-TOL

def verify_line(row,n=32768):
    ts,alpha=row["mu_k"],row["mu_w"]
    eta=row["slope"]
    vf=supporting_line(np.array(ts),np.array(alpha),eta,n=n,return_test=True)
    v=list(map(dec,vf))
    lag=int(Q*n/A); ne=n-lag
    g,gp,m2=field(ts,alpha,ne//2)
    dx=A/n
    w=[abs(y)+abs(yp)*dx/2+m2*dx*dx/8+TOL for y,yp in zip(g,gp)]
    weights=w[::-1]+w
    eta=dec(eta); intercept=D(0)
    for i in range(n):
        h=D(0)
        if i>=lag: h+=weights[i-lag]*v[i-lag]
        if i<ne: h+=weights[i]*v[i+lag]
        intercept+=max(D(0),h/(2*v[i])-eta)
    return intercept/n+D("1e-20"),eta

if __name__=="__main__":
    data=json.loads((HERE/"passive.json").read_text())
    phase,phase_lower=verify_phase()
    pp=data["pupil"]
    lower=verify_primal(pp["I_half_center_to_edge"],pp["h_positive"])
    print("phase",phase,"passive lower",lower,flush=True)
    lines=[(D(0),D(1)),(phase,D(0))]
    for r in data["history"]:
        lines.append(verify_line(r))
        print(lines[-1],flush=True)
    pts=[D(1)]
    for i,(a,b) in enumerate(lines):
        for c,d in lines[:i]:
            if b!=d:
                x=(a-c)/(d-b)
                if 0<x<1: pts.append(x)
    upper=max(min((a+b*t)/t.sqrt() for a,b in lines) for t in pts)+D("1e-20")
    assert lower/phase>D("1.91") and upper<D(".11968")
    out=dict(phase_upper=str(phase),phase_lower=str(phase_lower),passive_lower=str(lower),passive_upper=str(upper),ratio_lower=str(lower/phase))
    print(out,flush=True)
    (HERE/"decimal_slit.json").write_text(json.dumps(out,indent=2))

