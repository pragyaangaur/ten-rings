"""Check ideal limits independently with Decimal arithmetic and field integrals."""
import csv
from decimal import Decimal as D, localcontext
from math import pi
from pathlib import Path

import numpy as np
from scipy.special import eval_jacobi


def nodes(n):
    """Refine positive Legendre roots by Newton iteration at working precision."""
    for a in np.polynomial.legendre.leggauss(n)[0][n//2:]:
        x = D(str(a))
        for _ in range(5):
            p,q = D(1),x
            for j in range(2,n+1):
                p,q = q, ((2*j-1)*x*q-(j-1)*p)/j
            slope = n*(x*q-p)/(x*x-1)
            x -= q/slope
        w = 2/((1-x*x)*slope*slope)
        yield 3+x,w
        yield 3-x,w


def ideal():
    # Work is calculated from the squared multipole increments, never from
    # the closed form or the trajectory solver. Integrate the two times separately.
    with localcontext() as ctx:
        ctx.prec = 55
        P = D('3.141592653589793238462643383279502884197169399375105821')
        R, M, G = D('6371008.4'), D('5.97217e24'), D('6.67430e-11')
        T = (R**3/(2*G*M)).sqrt()
        B = (4*P*D('1e-7')*G*M*M/R**4).sqrt()
        radii = (D(3480000)/R, D(1), 1+D(110000)/R)
        with open('results/bounds.csv') as src:
            rows = list(csv.DictReader(src))
        for a,row in zip(radii,rows,strict=True):
            def energy(x):
                b = (a/x)**3
                c = (a/4)**3
                total = D(0)
                for j in range(1,111):
                    total += j*(j+1)*(b-c)**2
                    b *= a/x
                    c *= a/4
                return total*P/(2*a**3)
            for n in (48,96):
                tab = [(x,w,energy(x)) for x,w in nodes(n)]
                def duration(b):
                    f = 2*(b/B)**2
                    return T*sum(w/(2/x-f*e).sqrt() for x,w,e in tab)
                base = duration(D(0))
                assert abs(base - T*D(2).sqrt()*(8-D(8).sqrt())/3) < D('1e-47')
                weak = duration(D('0.00005')) - base
                minute = duration(D(row['minute_T'])) - base
                grazing = B/(2*energy(D(2))).sqrt()
                two = duration(D(2000)) - base
                assert abs(weak/D(row['weak_s'])-1) < D('1e-13')
                assert abs(minute-60) < D('1e-10')
                assert abs(grazing-D(row['grazing_T'])) < D('1e-9')
                assert abs(two-D(row['delay_2000T_s'])) < D('1e-10')
            print(f'a={float(a):.9f}   weak={weak:.12E} s   minute={minute:.12f} s   grazing={grazing:.8f} T')


def fields():
    """Integrate the Biot-Savart law and project the result onto zonal harmonics."""
    cos_t,w = np.polynomial.legendre.leggauss(160)
    sin_t = np.sqrt(1-cos_t*cos_t)
    phi = np.linspace(0,2*pi,512,endpoint=False)
    cp = np.cos(phi)
    ell = np.arange(1,33)[:,None]
    pl_prime = .5*(ell+1)*eval_jacobi(ell-1,1,1,cos_t)
    y = sin_t*pl_prime
    with open('results/scales.csv') as src:
        rows = list(csv.DictReader(src))
    for row in rows:
        b = .5 if row['case']=='facing' else 0.
        h = np.sqrt(.75) if b else 0.
        B,R,mu = float(row['field_T']),6371008.4,4*pi*1e-7
        moment = float(row['moment_Am2'])
        assert abs(mu*moment/(2*pi*R**3*B)-1) < 1e-13
        if b:
            I = float(row['ten_turn_current_A'])
            assert np.isclose(moment,10*I*pi*(b*R)**2,rtol=1e-13)
            pole = mu*10*I*(b*R)**2/(2*((b*R)**2+((1-h)*R)**2)**1.5)
        else:
            pole = mu*moment/(2*pi*R**3)
        assert abs(pole/float(row['near_pole_T'])-1)<1e-13
        assert abs(pole**2/(2*mu*float(row['magnetic_pressure_Pa']))-1)<1e-13
        exterior = mu*moment**2/(12*pi*R**3)
        assert abs(exterior/float(row['exterior_dipole_J'])-1)<1e-13
        binding = .6*6.67430e-11*(5.97217e24)**2/R
        assert abs(exterior/binding-float(row['exterior_over_uniform_binding']))<1e-12
        for x in (2.,2.7,4.):
            d = x-h
            if b:
                dist2 = (cos_t[:,None]-d)**2+sin_t[:,None]**2+b*b-2*b*sin_t[:,None]*cp
                # A_phi and cylindrical B_rho evaluated at a unit-radius sheet.
                pot = np.mean(cp/np.sqrt(dist2),axis=1)/b
                radial = (cos_t-d)*np.mean(cp/dist2**1.5,axis=1)/b
            else:
                dist = np.hypot(sin_t,cos_t-d)
                pot = .5*sin_t/dist**3
                radial = 1.5*sin_t*(cos_t-d)/dist**5
            D0 = np.hypot(b,d)
            coeff = eval_jacobi(ell-1,1,1,d/D0)/(2*ell*D0**(ell+2))
            grad = -eval_jacobi(ell,1,1,d/D0)*(ell+2)/(2*(ell+1)*D0**(ell+3))
            norm = 2*ell*(ell+1)/(2*ell+1)
            assert np.max(abs((y@(w*pot))[:,None]/norm-coeff)) < 5e-14
            assert np.max(abs((y@(w*radial))[:,None]/norm-grad)) < 5e-14
    print('Biot-Savart projections, 32 degrees at 3 separations per geometry, passed.')


if __name__ == '__main__':
    ideal()
    fields()
