"""Enclose the two-endpoint support bound by decimal arithmetic and bounded variation."""
import argparse
import json
from pathlib import Path
from decimal import Decimal as D,getcontext

getcontext().prec=64
PI=D('3.14159265358979323846264338327950288419716939937510582097494459')
PAD=D('1e-36')


def trig(v):
    # |v|<2 for these four cases. Both Taylor remainders are below 2^62/62!.
    assert abs(v)<2
    s,st,c,ct=v,v,D(1),D(1)
    for j in range(1,32):
        st*=-v*v/(2*j*(2*j+1))
        ct*=-v*v/(2*j*(2*j-1))
        s+=st
        c+=ct
    return s,c


def endpoints(F,span,explicit_x=None,n=16384):
    x=explicit_x if explicit_x is not None else D('.000555')*180*F/(4*PI)
    b=D('.36')*span*F
    h=2*(1-x)/n
    end=1-x
    # D>0 terms after the constant are negative in the expansion of sqrt(1-t/2).
    # Integrate the truncated binomial series on 0<=t<=1-x.
    coef=D(1)
    area=D(1)/D('1.5')
    for j in range(1,24):
        coef*=-(D('1.5')-j)*end/(2*j)
        area+=coef/(D('1.5')+j)
    area*=4*(2*end).sqrt()*end/PI
    lmax=2/PI*(1-x*x).sqrt()
    ax,ay=D(0),D(0)
    events=[]
    for j in range(n):
        z=-end+(j+D('.5'))*h
        v=b*z
        weight=2/PI*(1-(x+abs(z))**2).sqrt()*h
        s,c=trig(v)
        assert abs(c)>PAD
        sign=1 if c>0 else -1
        cx,cy=sign*weight*c,-sign*weight*s
        ax+=cx
        ay+=cy
        t=(3*PI/2-v)%PI
        assert PAD<t<PI-PAD
        events.append((t,cx,cy))
    best=ax*ax+ay*ay
    last=-PI
    for angle,cx,cy in sorted(events):
        assert angle-last>PAD
        last=angle
        ax-=2*cx
        ay-=2*cy
        best=max(best,ax*ax+ay*ay)
    # The total variation of L(z)|cos(bz+d)| is at most 2 Lmax + b * area.
    error=h*(2*lmax+b*area)
    # All partial sums are <10. The nearest midpoint is >1e-10 from the lens tip.
    # At 64 digits the roundoff totals <1e-48, including both square roots.
    return dict(x_lower=str(x-PAD),x_upper=str(x+PAD),open_upper=str(area+PAD),
                endpoint_upper=str(best.sqrt()+error+PAD),quadrature_error_upper=str(error+PAD),
                midpoint_polygon_upper=str(best.sqrt()+PAD),cells=n)


def run(repo):
    rows=json.loads((repo/'results/continuum/r2_separations_replay.json').read_text())
    rect=json.loads((repo/'results/continuum/r2_rectangles.json').read_text())
    edge=json.loads((repo/'results/continuum/r1_extras.json').read_text())['high_cutoff']
    out=[]
    for freq,span,lo in [(120,.5,rows[-2]['lower']),(120,1,rows[-1]['lower']),
                   (125.5,2,rect[-1]['passive_lower']),(None,4,edge['hybrid_lower'])]:
        F=D(str(freq)) if freq else D('.9999')*4*PI/(D('.000555')*180)
        record=endpoints(F,D(str(span)),D('.9999') if span==4 else None)
        ub=min(D(record['open_upper']),D(record['endpoint_upper']))
        if span==.5:
            ub=min(ub,D(str(rows[-2]['upper'])))
        record.update(F=str(F),D=span,witness_lower=str(lo),chosen_upper=str(ub),
                      ratio_lower=str(D(str(lo))/ub-PAD))
        out.append(record)
        print(span,ub,record['ratio_lower'],flush=True)
    x=D('.000555')*180*16/(4*PI)
    clear=8*(1-x)**2*(2+x)/3
    u2=(PI/(180*16))*clear/(PI**2*D('.002'))
    out2=dict(x=str(x+PAD),phase_U2_D_upper=str(u2+PAD),
              simple_ratio_upper=str(2*(1-x*x).sqrt()*PI/clear+PAD),
              signed_ratio_upper=str(1/(1-x*x).sqrt()+PAD))
    Path('bounds.json').write_text(json.dumps(dict(wide=out,energy16=out2),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    run(parser.parse_args().repo)
