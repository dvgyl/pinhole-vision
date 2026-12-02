"""Prove a continuum Shor upper bound with an exact lattice disintegration."""
from common import *
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import eigsh,splu
from math import pi,sqrt
from arithmetic import sincos
from diagonal_fit import improve
import argparse
Q=.000555*16*180/(pi*2)
def run(den,ratio,parts,fit=False):
    d=Q/sqrt(den);n=int(np.ceil(1/d))+3
    xx,yy=np.meshgrid(np.arange(-n,n+1),np.arange(-n,n+1));points=np.stack([xx,yy],axis=-1)
    dirs=[(a,b) for a in range(1+int(sqrt(den))) for b in range(-int(sqrt(den)),1+int(sqrt(den))) if (a or b>0) and den*ratio**2<=a*a+b*b<=den]
    sol=json.load(open('tight_dual.json'));ws=np.array(sol['weights']);ms=np.array(sol['ms'])
    # Rational weights form the exact depth measure used in this bound.
    iw=np.rint(ws*10**8).astype(int);iw[np.argmax(iw)]+=10**8-sum(iw)
    use=iw>0;ms=ms[use];w=iw[use]/1e8
    nu0=np.array(sol['nu']);span=.5/parts
    curv=(2*pi*4/.555*d*Q)**2*sum(w*ms**2)
    rows=[]
    for a in range(parts):
        for b in range(a+1):
            center=(np.array([a,b])+.5)*span;rad=1+d*span/np.sqrt(2)+1e-11
            live=np.sum(((points+center)*d)**2,axis=-1)<=rad**2
            ids=np.full(live.shape,-1);ids[live]=np.arange(live.sum());pts=points[live]
            lookup={tuple(v):i for i,v in enumerate(pts)}
            ii=[];jj=[]
            for dx,dy in dirs:
                for u,(x,y) in enumerate(pts):
                    v=lookup.get((x+dx,y+dy))
                    if v is not None:ii.append(u);jj.append(v)
            ii,jj=np.array(ii),np.array(jj);N=len(pts);vals=[];residuals=[]
            correction=None
            for h,k in [(0,0),(0,1),(1,0),(1,1)]:
                off=np.array([a+h,b+k])*span
                r2=np.sum(((pts+off)*d)**2,axis=1)
                arg=(pi*4/.555)*(r2[ii]-r2[jj])
                arg=arg[:,None]*ms
                ck=np.cos(arg)
                if fit:
                    assert np.max(abs(ck-sincos(arg)[1]))<3e-13
                edge=ck@w/(2*len(dirs))
                A=coo_matrix((edge,(ii,jj)),shape=(N,N)).tocsc();A=A+A.T
                nu=np.interp(r2,(np.arange(len(nu0))+.5)/len(nu0),nu0)
                if fit:
                    if correction is None:correction=improve(A,nu,iterations=7)[0]-nu
                    nu=nu+correction
                S=diags(nu)-A
                top=eigsh(-S,k=1,which='LA',v0=np.random.default_rng(19).normal(size=N),tol=2e-6,return_eigenvectors=False)[0]
                assert np.min(nu+top+.00002)>0
                slack=S+diags(np.full(N,top+.00002))
                lu=splu(slack.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True,'Equil':False})
                assert np.array_equal(lu.perm_r,lu.perm_c)
                ix=np.argsort(lu.perm_r);L=lu.L.tocsr();dv=lu.U.diagonal();assert min(dv)>0
                target=slack.tocsr()[ix][:,ix]
                F=L@diags(dv)
                res=target-F@L.T
                err=float(np.max(np.asarray(abs(res).sum(axis=1))))
                # Absolute row error from sparse dot products, diagonal scaling and subtraction.
                prod=float(np.max(abs(F)@(abs(L).T@np.ones(N))))
                guard=8*N*np.finfo(float).eps*(1+prod)+1e-9
                vals.append((sum(nu)+N*(top+.00002+err+guard))*d*d/pi)
                residuals.append([err,guard,float(min(dv))])
            bound=np.mean(vals)+N*d*d/pi*curv*span**2/8
            rows.append(dict(a=a,b=b,n=N,corner=vals,residual=residuals,ub=bound,weight=(1 if a==b else 2)/parts**2))
            print(a,b,round(bound,7),flush=True)
    save('planar_cert'+('_fitted' if fit else '')+(f'_{den}' if den!=65 else '')+'.json',dict(upper=sum(r['weight']*r['ub'] for r in rows)+1e-9,den=den,parts=parts,dirs=dirs,depths=ms.tolist(),integer_weights=iw[use].tolist(),curvature=curv,tiles=rows))
if __name__=='__main__':
    import sys
    fit='--fit' in sys.argv
    run(125,.95,1,True) if "--fine" in sys.argv else run(65,.93,2 if fit else 3,fit)
