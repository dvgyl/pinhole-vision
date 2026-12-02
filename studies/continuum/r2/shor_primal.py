"""Optimize a unit-vector field in the radial Shor relaxation."""
from common import *
from radial import coefficients
from scipy.optimize import minimize
import argparse
def run(n):
    fs=np.array([4.,7.,10.,12.,13.,14.,14.75,15.25,15.65,16.]);ms=np.linspace(0,2,45)
    C,i,j=coefficients(n,fs,ms,5)
    mix=json.load(open('mixture.json'));r=(np.arange(n)+.5)/n
    pp=np.array([np.interp(r,(np.arange(len(z))+.5)/len(z),np.unwrap(z)) for z in mix['phases'][:4]]).T
    w=np.sqrt(np.array(mix['weights'][:4]))
    X=np.c_[np.cos(pp)*w,np.sin(pp)*w]
    def fun(flat,beta,detail=False):
        x=flat.reshape(n,-1);norm=np.linalg.norm(x,axis=1);u=x/norm[:,None]
        gram=u@u.T;v=C@gram[i,j];low=min(v)
        if detail:return dict(n=n,train=float(low),u=u.tolist(),fs=fs.tolist(),ms=ms.tolist())
        a=np.exp(-beta*(v-low));sm=sum(a);a/=sm;B=np.zeros((n,n));B[i,j]=a@C;g=-(B+B.T)@u
        return -low+np.log(sm)/beta,((g-u*np.sum(u*g,axis=1)[:,None])/norm[:,None]).ravel()
    x=X.ravel()
    for beta,nit in [(500,150),(3000,170),(16000,240),(60000,260),(250000,250)]:
        res=minimize(fun,x,args=(beta,),jac=True,method='L-BFGS-B',options={'maxiter':nit,'ftol':1e-15,'maxcor':20});x=res.x
        v=fun(x,1,True);print(beta,v['train'],flush=True);save('shor_primal.json',v)
if __name__=='__main__':run(144)
