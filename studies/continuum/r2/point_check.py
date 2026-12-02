"""Check the selected static pupil at a single in-band frequency and depth."""
from arithmetic import sincos,gauss_check
from common import *
def run():
    z=json.load(open('static.json'));a=np.array(z['a']);phase=np.array(z['phase']);n=len(a);T=a@a/n
    sp,cp=sincos(phase);p=a*(cp+1j*sp);d=p-np.r_[p[1:],0]
    f=8.73;M=1.295;Q=f*.000555*180/(np.pi*2);k=.72*f*(M-2)
    r=np.sqrt(np.arange(1,n+1)/n);g,w,_,_=gauss_check(96)
    c=np.clip((Q*Q+(r[:,None]-r)*(r[:,None]+r))/(2*Q*r[:,None]),-1,1)
    alpha=np.arccos(c);assert np.max(abs(sincos(alpha)[1]-c))<3e-14
    th=alpha[:,:,None]*(g+1)/2;s,ct=sincos(th)
    sn,co=sincos(k*(r[:,None,None]*ct-Q/2))
    cap=(4/np.pi)*r[:,None]**2*alpha/2*np.sum(w*s*s*(co+1j*sn),axis=2)
    val=np.sum((np.outer(d,d.conj())*cap).real)/np.sqrt(T)
    err=1e-7+8e-11*sum(abs(d))**2/np.sqrt(T)
    save('static_point.json',dict(f=f,M=M,score=val,allowance=err,upper=val+err))
if __name__=='__main__':run()
