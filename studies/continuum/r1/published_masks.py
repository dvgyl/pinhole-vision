"""Check each published radial hybrid at a physical off-grid condition."""
import json
import numpy as np
from polychromatic import HERE, REPO, projection
L=.000555; R=2.
def find_bad(p):
    n=len(p); T=np.mean(abs(p)**2)
    d=np.linspace(0,4,65); best=np.inf
    for f in np.linspace(4,16,49):
        fr=f*180/np.pi
        x,area,e=projection(n,L*fr,10)
        xx,ii=np.unique(x,return_inverse=True)
        edge=area*p[e//n]*p[e%n].conj()
        weights=np.bincount(ii,edge.real)+1j*np.bincount(ii,edge.imag)
        vals=(np.exp(2j*np.pi*fr*1e-3*d[:,None]*xx)@weights).real/np.sqrt(T)
        idx=vals.argmin()
        if vals[idx]<best:
            best=vals[idx]; point=(f,d[idx])
    return point,float(best)

def verify(p,f,m,count=370000):
    # Geometry in radius units. Integrate all vertical ring interfaces exactly.
    n=len(p); T=np.mean(abs(p)**2)
    q=L/R*f*180/np.pi
    k=2*np.pi*f*180/np.pi*R*1e-3*m
    end=1-q/2; dx=end/count; r2=np.arange(n+1)/n; total=0.
    for block in np.array_split(np.arange(count),max(1,count//2000)):
        x=((block+.5)*dx)[:,None]
        l=(x-q/2)**2; h=(x+q/2)**2
        y=np.sqrt(np.sort(np.clip(np.c_[r2-l,r2-h],0,np.maximum(0,1-h)),axis=1))
        mid=((y[:,1:]+y[:,:-1])/2)**2
        i=np.clip(((mid+l)*n).astype(int),0,n-1)
        j=np.clip(((mid+h)*n).astype(int),0,n-1)
        amp=(np.diff(y,axis=1)*p[i]*p[j].conj()).sum(axis=1)
        total+=np.sum((amp*np.exp(1j*k*x.ravel())).real)
    score=4*dx*total/(np.pi*np.sqrt(T))
    variation=8*np.dot(np.sqrt(r2[1:]),abs(np.diff(np.r_[p,0])))+abs(k)*np.pi
    err=dx*variation/(np.pi*np.sqrt(T))+1e-9
    return dict(score=score,upper=score+err,spatial_error=err,T=T)

if __name__=="__main__":
    data=json.loads((REPO/"results/edof_bounds.json").read_text())["section_radial_and_end2end"]["end2end_dM4"]
    out={}
    for name in ["radial_phase","radial_cx_hiT","radial_cx_hyb"]:
        model=data[name]
        p=np.array(model["profile_a"])*np.exp(1j*np.array(model["profile_phi"]))
        (f,d),grid=find_bad(p)
        out[name]=dict(freq=f,depth=d,gauss=grid,**verify(p,f,d))
        print(name,out[name],flush=True)
    (HERE/"published_masks.json").write_text(json.dumps(out,indent=2))

