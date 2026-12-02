"""Use commensurate planar test shifts to bound arbitrary continuous pupils."""
from common import *
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize
from math import pi,sqrt
Q=.000555*16*180/(np.pi*2)
def make(den,ratio,offset=(0.,0.),expand=0.):
    d=Q/np.sqrt(den);n=int(np.ceil((1+expand)/d))+2
    z=np.arange(-n,n+1);xx,yy=np.meshgrid(z,z);r2=((xx+offset[0])*d)**2+((yy+offset[1])*d)**2;live=r2<=(1+expand)**2;ids=np.full(live.shape,-1);ids[live]=np.arange(live.sum());r2p=r2[live]
    shifts=[(i,j) for i in range(1+int(sqrt(den))) for j in range(-int(sqrt(den)),1+int(sqrt(den))) if (i or j>0) and den*ratio**2<=i*i+j*j<=den]
    data=json.load(open('tight_dual.json'));wt=np.array(data['weights']);ms=np.array(data['ms']);sel=wt>1e-9;wt=wt[sel]/sum(wt[sel]);ms=ms[sel]
    ii=[];jj=[];vv=[]
    for a,b in shifts:
        u=ids[max(0,-a):min(2*n+1,2*n+1-a),max(0,-b):min(2*n+1,2*n+1-b)].ravel()
        v=ids[max(0,a):min(2*n+1,2*n+1+a),max(0,b):min(2*n+1,2*n+1+b)].ravel()
        ok=(u>=0)&(v>=0);u=u[ok];v=v[ok]
        val=np.cos((np.pi*4/.555*(r2p[u]-r2p[v]))[:,None]*ms)@wt/(2*len(shifts))
        ii.append(u);jj.append(v);vv.append(val)
    S=coo_matrix((np.concatenate(vv),(np.concatenate(ii),np.concatenate(jj))),shape=(len(r2p),len(r2p))).tocsr()
    return S+S.T,r2p,d,shifts
def check(den,ratio):
    H,r,d,vec=make(den,ratio)
    nu0=np.array(json.load(open('tight_dual.json'))['nu']);nu=np.interp(r,(np.arange(len(nu0))+.5)/len(nu0),nu0)
    l=eigsh(H-diags(nu),k=1,which='LA',tol=1e-6,v0=np.random.default_rng(5).normal(size=len(r)))[0][0]
    return dict(den=den,ratio=ratio,shifts=len(vec),size=len(r),upper_point=(sum(nu)+len(r)*l)*d*d/pi,top=l)
if __name__=='__main__':
    rows=[]
    for den,rat in [(25,1.),(25,.9),(65,1.),(65,.93),(85,1.),(85,.95),(125,.95),(169,.96),(221,.965),(325,.97)]:
        a=check(den,rat);rows.append(a);save('planar_search.json',rows);print(a,flush=True)
