"""Find a physical lossless time mixture across the original 4 D band."""
import json
import numpy as np
from scipy.optimize import linprog
from polychromatic import HERE
R=.002; L=555e-9
z,w=np.polynomial.legendre.leggauss(96)

def curve(f, d):
    fr=f*180/np.pi
    x=L*fr/(2*R)
    end=np.arccos(x)
    theta=(1+z)*end/2
    co=np.cos(theta)-x
    weight=4/np.pi*np.sin(theta)**2*w*end/2
    return np.cos(2*np.pi*R*fr*np.asarray(d)[:,None]*co)@weight

def make(f,d,p):
    v=np.r_[np.add.outer(d,p).ravel(),np.subtract.outer(d,p).ravel()]
    offsets,ind=np.unique(np.round(abs(v),12),return_inverse=True)
    out=[]
    for ff in f:
        y=curve(ff,offsets)[ind].reshape(2,len(d),len(p)).mean(axis=0)
        out.append(y)
    return np.array(out)

if __name__=="__main__":
    freq=np.linspace(4,16,37); depth=np.linspace(0,2,81); plane=np.linspace(0,3,151)
    arr=make(freq,depth,plane).reshape(-1,len(plane))
    res=linprog(np.r_[np.zeros(len(plane)),-1],A_ub=np.c_[-arr,np.ones(len(arr))],b_ub=np.zeros(len(arr)),
        A_eq=[np.r_[np.ones(len(plane)),0]],b_eq=[1],bounds=[(0,1)]*len(plane)+[(None,None)],method="highs")
    assert res.success
    wt=np.maximum(0.,res.x[:-1])
    idx=wt>1e-10
    plane,wt=plane[idx],wt[idx]; wt/=wt.sum()
    # A tensor interpolation remainder establishes a lower bound on the continuous band.
    ff=np.linspace(4,16,721); dd=np.linspace(0,2,1601)
    scores=[]
    for part in np.array_split(ff,12):
        scores.append(make(part,dd,plane)@wt)
    vals=np.vstack(scores)
    fd=180/np.pi
    # Each derivative is taken under the u integral in the report, with its moving endpoint.
    dx=L*fd/(2*R)
    b=2*np.pi*R*fd*(max(plane)+2)
    xmax=L*16*fd/(2*R)
    # u integral from x to 1 of sqrt(1-u^2)*cos(b*f*(u-x)).
    # theta at u=x is always 0, so boundary derivatives contribute just x''=0 and the derivative of height.
    bound_f=4/np.pi*(dx*dx*xmax/np.sqrt(1-xmax*xmax)+2*b*dx+(b*(1+2*xmax))**2)
    bound_d=(2*np.pi*16*fd*R)**2
    err=(bound_f*(ff[1]-ff[0])**2+bound_d*(dd[1]-dd[0])**2)/8
    out=dict(train=float(res.x[-1]),holdout=float(vals.min()),continuous_lower=float(vals.min()-err),
             error=float(err),planes_from_midpoint=plane.tolist(),pair_weights=wt.tolist())
    print(out,flush=True)
    (HERE/"focal_sweep.json").write_text(json.dumps(out,indent=2))

