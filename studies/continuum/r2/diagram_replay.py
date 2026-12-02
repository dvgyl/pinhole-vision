"""Replay the separation cases and verify the upper-bound cosine evaluations."""
from common import *
from replay import replay,trig
def run():
    rows=[]
    for r in json.load(open('diagram_cert.json')):
        if r['lower'] is None or r['lower']<=r['upper']:continue
        name=f"{r['D']}_{r['F']}";vpath='band_'+name+'.json'
        better=HERE/('tight_band_'+name+'.json')
        if better.exists() and json.load(open(better))['certified']>r['lower']:vpath=better.name
        F,D=r['F'],r['D'];x=.000555*F*180/(4*np.pi);h=(1-x)/250000
        k=.36*D*F*np.array(r['t_over_64'])/64;w=np.array(r['weights_over_1e9'])/1e9;u=0
        for j in np.array_split(np.arange(250000),24):
            z=(j+.5)*h;wl=np.sqrt(np.maximum(0,1-(z-h/2+x)**2))
            u+=sum(wl*(abs(trig(z[:,None]*k).real@w)+h*(w@k)/2))
        ub=u*4*h/np.pi+1e-8
        replay(name,vpath);v=json.load(open('replay_'+name+'.json'))
        rows.append(dict(D=D,F=F,upper=ub,lower=v['lower'],ratio=v['lower']/ub))
        save('separations_replay.json',rows)
if __name__=='__main__':run()
