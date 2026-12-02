"""Convert band certificates into explicit separation regions."""
from common import *
from annulus import Qfactor
from math import pi,ceil
def run():
    rows=[]
    for D,F in [(.5,120),(1.,120),(2.,125.5)]:
        if F==120:
            name=f'{D}_{int(F)}'
            lower=json.load(open('tight_band_'+name+'.json'))['certified']-3e-6
        else:lower=next(r['lower'] for r in json.load(open('cutoff.json')) if r['F']==F and r['D']==D)
        minimum=(2-(lower*3*pi/4)**(2/3))/Qfactor
        safe=ceil(minimum*1000)/1000
        assert 4<safe<F and 4/(3*pi)*(2-Qfactor*safe)**1.5<lower
        rows.append(dict(D_min=0,D_max=D,F_min=safe,F_max=F,passive_lower=lower,open_upper_at_F_min=4/(3*pi)*(2-Qfactor*safe)**1.5))
    save('rectangles.json',rows);print(rows)
if __name__=='__main__':run()
