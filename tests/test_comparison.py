"""Test comparisons with switching resistances without modal diagonalization."""

import numpy as np
from scipy.linalg import expm
from scipy.special import eval_jacobi


def test_switching_sheet_resistance_order():
    rng = np.random.default_rng(67)
    for n in (1, 2, 5, 10):
        r = np.sort(rng.uniform(.2,1,n))
        for degree in (1, 3, 8, 20):
            l = degree + .5
            C = np.exp(-l*np.abs(np.subtract.outer(np.log(r),np.log(r))))
            p = r**l
            # Uniform rates of growth of the applied polynomial during each
            # interval. The actual drive is identical for all three stacks.
            states = np.zeros((3,n))
            change = 0.
            for _ in range(24):
                resist = rng.uniform(.01,4.,n)
                better = resist*rng.uniform(.02,1,n)
                perfect = better.copy()
                perfect[-1] = 0.
                length, drive = rng.uniform(.01,1.,2)
                change += length*drive
                for i,d in enumerate([resist, better, perfect]):
                    generator = np.zeros((n+1,n+1))
                    generator[:-1,:-1] = -np.linalg.solve(C,np.diag(d))
                    generator[:-1,-1] = -np.linalg.solve(C,p*drive)
                    states[i] = (expm(length*generator) @ np.r_[states[i],1.])[:-1]
                response = -states@p / p[-1]**2
                assert np.min(np.diff(np.r_[0.,response])) >= -1.e-11
                assert abs(response[-1]-change) < 2.e-10


def test_image_force_by_surface_integral():
    # Unit dipole strength. Compute the current needed for perfect shielding
    # and integrate K_phi B_rho over the actual surface of the target.
    xi,wt = np.polynomial.legendre.leggauss(160)
    l = np.arange(1,60)[:,None]
    sint = np.sqrt(1-xi**2)
    y = .5*(l+1)*eval_jacobi(l-1,1,1,xi)*sint
    x0 = 4.
    for a in (.55,1.,1.018):
        for x in (2.,2.32,3.7,4.):
            rise = .5*(x**(-l-2)-x0**(-l-2))
            current = -np.sum((2*l+1)*a**(l-1)*rise*y,axis=0)
            rho,z = a*sint, a*xi-x
            brho = 1.5*rho*z/(rho**2+z**2)**2.5
            force = 2*np.pi*a*a*(wt @ (current*brho))
            mobile = (a/x)**3/(x-a*a/x)**4
            fixed = (a/x0)**3/(x-a*a/x0)**4
            np.testing.assert_allclose(force,6*np.pi*(mobile-fixed),rtol=2.e-12)
