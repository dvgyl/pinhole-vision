"""Check the continuum endpoint bound and the two-zone absorbing pupil."""
import json
from decimal import Decimal as D, localcontext, ROUND_FLOOR, ROUND_CEILING
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import differential_evolution, brentq

HERE = Path(__file__).resolve().parent
R = .002
L = 555e-9
F = 16 * 180/np.pi
X = L*F/(2*R)


def kernel(a, b, x, k):
    lo, hi = max(x-a, -x-b), min(x+a, -x+b)
    if hi <= lo:
        return 0.
    zc = (b*b-a*a)/(4*x) if x else 0.
    def height(z):
        return np.sqrt(max(0., min(a*a-(z-x)**2,b*b-(z+x)**2)))
    return 2/np.pi*quad(lambda z: height(z)*np.cos(k*z),lo,hi,points=[z for z in [zc] if lo < z < hi],epsabs=2e-12)[0]


def score(radius, amp, x, k):
    t = radius**2 + amp**2*(1-radius**2)
    return (amp**2*kernel(1,1,x,k)+2*amp*(1-amp)*kernel(1,radius,x,k)
            +(1-amp)**2*kernel(radius,radius,x,k))/np.sqrt(t)


def threshold(d):
    k = np.pi*d*F*R
    c = quad(lambda t: np.cos(k*(np.cos(t)-X)),0,np.arccos(X))[0]/np.pi
    return c-kernel(1,1,X,k)/2


def verified(delta="0.30", radius="0.85", amplitude="0.70", count=120000):
    """Rational midpoint grid. Use a decimal error allowance proved in the report."""
    with localcontext() as ctx:
        ctx.prec = 55
        pi = D("3.1415926535897932384626433832795028841971693993751")
        x = D("0.000000555")*16*180/(2*D(".002")*pi)
        k = D(delta)*16*180*D(".002")
        a, b = D(radius), D(amplitude)
        zero, one = D(0), D(1)
        n = D(count)
        step = 2/n
        clear, cross, small = zero,zero,zero
        for i in range(count):
            z = -one+(D(i)+D(".5"))*step
            v = (k*z)**2
            term, co = one,one
            for j in range(1,15):
                term *= -v/(2*j*(2*j-1))
                co += term
            u, w = (z-x)**2, (z+x)**2
            clear += max(zero, min(one-u,one-w)).sqrt()*co
            cross += max(zero, min(one-u,a*a-w)).sqrt()*co
            small += max(zero, min(a*a-u,a*a-w)).sqrt()*co
        cf = 2*step/pi
        error = 2/pi*4*step+D("1e-20")
        t = a*a+b*b*(1-a*a)
        upper = cf*clear+error
        lower = (cf*(b*b*clear+2*b*(1-b)*cross+(1-b)**2*small)-error)/t.sqrt()
        assert lower>upper
        return dict(delta=delta,radius=radius,amplitude=amplitude,T=str(t),
                    phase_upper=str(upper),hybrid_lower=str(lower),ratio_lower=str(lower/upper),
                    samples=count,kernel_error=str(error))


if __name__ == "__main__":
    out = []
    for d in [.18,.2,.24,.28,.30,.31]:
        k = np.pi*d*F*R
        opt = differential_evolution(lambda v: -score(*v,X,k),[(.5,1),(.05,1)],seed=33,tol=1e-9)
        row = dict(D=d,phase=kernel(1,1,X,k),radius=float(opt.x[0]),amplitude=float(opt.x[1]),score=-opt.fun)
        print(row,flush=True)
        out.append(row)
    chosen = out[-2]
    cert = verified(radius=f"{chosen['radius']:.2f}",amplitude=f"{chosen['amplitude']:.2f}")
    print(cert,flush=True)
    (HERE/"disc.json").write_text(json.dumps(dict(witnesses=out,certificate=cert,
        rim_root=brentq(threshold,0,.30),positive_limit=1/(2*F*R*(1-X))),indent=2))

