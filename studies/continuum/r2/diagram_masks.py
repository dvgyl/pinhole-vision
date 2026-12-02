"""Search for passive masks, including annuli and rim tapers, at practical spans."""
from common import *
from radial import coefficients
from diagram_search import upper
from scipy.optimize import minimize
def run():
    rows=[]
    for D,fsmax in [(.5,[8,9,10,12,16,30,50,60,80,100,110,120]),(1.,[4.2,4.5,5,8,16,30,50,60,100,110,120]),(2.,[4.1,8,16,30,50,60,100,110,120])]:
        for F in fsmax:
            n=20;fs=np.linspace(4,F,18);ms=np.linspace(0,D/2,13)
            C,i,j=coefficients(n,fs,ms,5)
            X=[(1.,i,j,C)]
            best=0
            for seed in [np.ones(n),np.r_[np.full(n-4,.08),np.ones(4)],np.exp(-np.arange(n)/3)]:
                def obj(a,b):
                    return optical.objective(np.r_[a,np.zeros(n)],n,X,b,True)[:1]+(optical.objective(np.r_[a,np.zeros(n)],n,X,b,True)[1][:n],)
                a=seed
                for b in [200,3000,40000]:
                    res=minimize(obj,a,args=(b,),method='L-BFGS-B',jac=True,bounds=[(0,1)]*n,options={'maxiter':100,'ftol':1e-13})
                    a=res.x
                if np.mean(a*a)<1e-6:continue
                s=min(optical.objective(np.r_[a,np.zeros(n)],n,X,1,True,True))
                if s>best:best=s;aa=a.copy()
            ub,t,w=upper(F,D)
            row=dict(D=D,F=F,grid_min=float(best),upper=ub,ratio=float(best/ub),a=aa.tolist(),t=t,weights=w)
            rows.append(row);print(D,F,round(row['ratio'],5),flush=True);save('diagram_masks.json',rows)
if __name__=='__main__':run()
