"""Enclose a three-zone radial energy by a midpoint rule with a variation bound."""
from decimal import Decimal as D,getcontext
import json
from pathlib import Path

getcontext().prec=54
pi=D('3.14159265358979323846264338327950288419716939937510582')
x=D('.000555')*180*16/(4*pi)
n=131072
h=(1-x)/n
amp=[D(1),D('.916'),D('.828'),D(0)]
rs=[D(30)/32,D(31)/32,D(1)]
ds=[amp[i]-amp[i+1] for i in range(3)]
T=sum((r-l)*a*a for r,l,a in zip(rs,[D(0)]+rs[:-1],amp))
value=D(0)
for k in range(n):
    z=(k+D('.5'))*h
    l=(z-x)**2
    r=(z+x)**2
    F=sum(2*ds[i]*ds[j]*max(D(0),min(rs[i]-l,rs[j]-r)).sqrt() for i in range(3) for j in range(3))
    value+=F*F
clear=8*(1-x)**2*(2+x)/3
# A cap chord is nonnegative, unimodal, and at most 2. Its variation is at most 4.
# The jumps are positive and sum to one. Thus TV(F^2)<=16 on the positive half.
low=(2*h*value-32*h-D('1e-35'))/(T*clear)-D('1e-35')
out=dict(witness_ratio_lower=str(low),T=str(T),midpoint_ratio=str(2*h*value/(T*clear)),cells=n)
Path('angular_lower.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
