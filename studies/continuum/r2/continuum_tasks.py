"""Evaluate the final visual and reconstruction tasks by radial integration."""
from common import *
from scipy.special import roots_legendre
from pinhole_vision.observer import cutoff_cpd,logmar
from validate_poly import sweep
def run():
    depths=np.linspace(0,4,161);g,w=roots_legendre(4)
    cuts=np.unique(np.r_[np.arange(.5,40.6,1),4,16])
    left=cuts[:-1,None];length=np.diff(cuts)[:,None]
    f=(left+length*(1+g)/2).ravel();weight=(w*length/2).ravel()*f
    byring={}
    for src in ['selected_wiener','selected_acuity','task_barten_40','task_acuity_64']:
        for cls,v in json.load(open(src+'.json'))['best'].items():
            byring.setdefault(len(v['a']),{})[src+'_'+cls]=v
    result={}
    for n,models in byring.items():
        curves=sweep(models,f,depths,12);idx=np.rint(f).astype(int)
        for name,values in curves.items():
            T=float(np.mean(np.array(models[name]['a'])**2));H=values/np.sqrt(T)
            bins=np.asarray([np.ones(len(depths))]+[np.average(H[idx==k],axis=0,weights=weight[idx==k]) for k in range(1,41)])
            acu=np.array([logmar(cutoff_cpd(np.arange(41),np.maximum(0,v),120*np.pi*4*T)) for v in bins.T])
            band=(f>=4)&(f<=16);ph=H[band].T;mu=weight[band]/sum(weight[band]);S=1/f[band]**2;S/=mu@S
            nv=1/(10000*T)+9/(10000*T)**2;W=ph.mean(0)/((ph*ph).mean(0)+nv/S)
            mse=((1-ph*W)**2)@(mu*S)+nv*(mu@(W*W))
            result[name]=dict(T=T,barten=max(acu),mse=max(mse),worst_barten_M=depths[acu.argmax()],worst_mse_M=depths[mse.argmax()])
            print(name,result[name],flush=True);save('continuum_tasks.json',dict(depths=depths.tolist(),results=result))
if __name__=='__main__':run()
