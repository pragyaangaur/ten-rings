"""Dimensionless spherical current sheets in an axial source field.

All radii are fractions of R. Conductances are in siemens. The normalization
makes 0.5 * z @ z the induced field energy in units of Bp**2 R**3 / mu0.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_gegenbauer

G = 6.67430e-11
M = 5.97217e24
R = 6_371_008.4
MU0 = 4e-7 * np.pi
TIME = np.sqrt(R**3 / (2 * G * M))
ENERGY = G * M**2 / R
SPEED = R / TIME
FIELD = np.sqrt(MU0 * ENERGY / R**3)


@dataclass(frozen=True)
class Sheet:
    radius: float
    conductance: float
    name: str = "sheet"

    def __post_init__(self):
        if not (self.radius > 0 and self.conductance > 0):
            raise ValueError("Radius and conductance must be positive.")


CORE = Sheet(3_480_000 / R, np.inf, "core")
OCEAN = Sheet(1, 3.31 * 3700, "ocean")
ION = Sheet(1 + 110_000 / R, 10, "ionosphere")
IDEAL = Sheet(1, np.inf, "ideal")
REFERENCE = (CORE, OCEAN, ION)


def slab(top_m, thickness_m, sigma, n, name):
    """Midpoint quadrature for a volume conductor, with top measured from centre."""
    dr = thickness_m / n
    return tuple(Sheet((top_m - (i + .5) * dr) / R, dr * sigma, name)
                 for i in range(n))


@dataclass(frozen=True)
class Source:
    radius: float = 0.0
    offset: float = 0.0

    def coefficients(self, x, degrees):
        """Coefficients c_l of A_phi/(Bp R), including the dipole limit."""
        distance = x - self.offset
        if self.radius == 0:
            return 0.5 * distance ** (-degrees - 2.)
        hyp = np.hypot(distance, self.radius)
        return (eval_gegenbauer(degrees - 1, 1.5, distance / hyp)
                / (degrees * (degrees + 1)) / hyp ** (degrees + 2))


DIPOLE = Source()
LOOP = Source(.5, np.sqrt(.75))


class Modes:
    """Diagonalize resistive decay in the inductive energy metric."""

    def __init__(self, sheets, degree, source):
        if degree < 1 or not sheets:
            raise ValueError("Include at least one sheet and one multipole.")
        r = np.array([s.radius for s in sheets])
        if len(np.unique(r)) < len(r):
            raise ValueError("Merge coincident sheets by adding conductances.")
        if np.hypot(2 - source.offset, source.radius) <= r.max():
            raise ValueError("The source expansion must converge through contact.")
        self.sheets, self.source = sheets, source
        self.n = len(sheets)
        self.ell = np.arange(1, degree + 1)
        self.extra = np.arange(1, degree + 3)
        ratio = np.minimum.outer(r, r) / np.maximum.outer(r, r)
        sigma = np.array([s.conductance for s in sheets])
        self.resistance = ((2 * self.ell[:, None] + 1) * TIME / (MU0 * R * r * sigma))
        rates, vectors, weights = [], [], []
        for l, resistance in zip(self.ell, self.resistance):
            C = ratio ** (l + .5)
            lam, V = eigh(np.diag(resistance), C)
            # A perfect boundary has an exactly zero decay rate.
            lam[:np.count_nonzero(resistance == 0)] = 0
            if np.any(lam < 0):
                raise ArithmeticError("Negative dissipation in the eigensystem.")
            rates.append(lam)
            vectors.append(V)
            weights.append(np.sqrt(4 * np.pi * l * (l + 1)) * r ** (l + .5) @ V)
        self.rate = np.array(rates).ravel()
        self.vectors = np.array(vectors)
        self.weights = np.array(weights)

    def project(self, coeff):
        return (self.weights * coeff[:, None]).ravel()

    def flux(self, x):
        return self.project(self.source.coefficients(x, self.ell))

    def gradient(self, x):
        if self.source.radius == 0:
            return self.project(-.5 * (self.ell + 2) *
                                (x - self.source.offset) ** (-self.ell - 3.))
        c = self.source.coefficients(x, self.extra)
        return self.project(-(self.ell + 2) * c[1:-1])

    def curvature(self, x):
        c = self.source.coefficients(x, self.extra)
        return self.project((self.ell + 2) * (self.ell + 3) * c[2:])

    def power_by_sheet(self, z):
        currents = np.einsum("lij,lj->li", self.vectors, z.reshape(-1, self.n))
        return np.sum(self.resistance * currents**2, axis=0)


@lru_cache(maxsize=48)
def modes(sheets=REFERENCE, degree=24, source=DIPOLE):
    return Modes(sheets, degree, source)


def image_energy(x, x0=4., a=1.):
    """Closed form for a relaxed perfect sheet and a centred point dipole."""
    return np.pi * a**3 * ((x*x-a*a)**-3 - 2*(x*x0-a*a)**-3 + (x0*x0-a*a)**-3)


def image_force(x, x0=4., a=1.):
    return 6*np.pi * a**3 * (x/(x*x-a*a)**4 - x0/(x*x0-a*a)**4)
