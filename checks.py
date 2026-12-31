"""Independent quadrature bounds and physical scales for the paper."""

import csv

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from rings.induction import (CORE, DIPOLE, ENERGY, FIELD, ION, LOOP, MU0, R,
                             TIME, image_energy)
from study import save


def ideal_delay(field, radius):
    """Parabolic first contact, restricted to a subcritical perfect sheet."""
    gamma = (field/FIELD)**2

    def kernel(x):
        v = np.sqrt(2/x)
        h = image_energy(x, a=radius)
        u = np.sqrt(v*v-2*gamma*h)
        return 2*h/(v*u*(v+u))

    return TIME*gamma*quad(kernel, 2, 4, epsabs=1e-13, epsrel=1e-11)[0]


def bounds():
    rows = []
    for radius in (CORE.radius, 1., ION.radius):
        critical = FIELD*np.sqrt(.5/image_energy(2, a=radius))
        b = brentq(lambda field: ideal_delay(field, radius)-60, 0, .999*critical)
        rows.append(dict(radius_R=radius, grazing_T=critical, minute_T=b,
                         weak_s=ideal_delay(5e-5, radius), delay_2000T_s=ideal_delay(2000, radius)))
    save("bounds", rows)


def scales():
    with open("results/thresholds.csv") as stream:
        rows = list(csv.DictReader(stream))
    out = []
    for case, src in (("centred", DIPOLE), ("facing", LOOP)):
        row = next(r for r in rows if r["case"] == case and r["target"] == "60s")
        b = float(row["field_T"])
        moment = 2*np.pi*R**3*b/MU0
        exterior = np.pi/3*b**2*R**3/MU0
        near = b/np.hypot(1-src.offset, src.radius)**3
        current = moment/(10*np.pi*(src.radius*R)**2) if src.radius else np.nan
        heat = float(row["heat_J"])
        out.append(dict(case=case, field_T=b, moment_Am2=moment, ten_turn_current_A=current,
                        near_pole_T=near, magnetic_pressure_Pa=near**2/(2*MU0),
                        exterior_dipole_J=exterior, exterior_over_uniform_binding=exterior/(.6*ENERGY),
                        heat_over_work=heat/(heat+float(row["stored_J"]))))
    save("scales", out)


if __name__ == "__main__":
    bounds()
    scales()
