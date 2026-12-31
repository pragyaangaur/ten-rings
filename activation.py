"""Separate turn-on experiment. Here the prescribed source can exchange energy."""

import csv

import numpy as np
from scipy.integrate import solve_ivp

from rings.dynamics import Encounter
from rings.induction import DIPOLE, LOOP, ENERGY, FIELD, REFERENCE, SPEED, TIME, modes
from study import save


def switched(field, x0, ramp_s, source, degree, sheets=REFERENCE, tol=2e-9):
    """Raise the current from zero and track the work due to the changing source."""
    if ramp_s <= 0:
        raise ValueError("Use a positive ramp duration.")
    orbit = Encounter(x0)
    m = modes(sheets, degree, source)
    gamma = (field/FIELD)**2
    duration = ramp_s/TIME

    def rhs(t, y):
        x, u = y[:2]
        z = y[4:]
        phase = min(1., t/duration)*np.pi
        amplitude = .5*(1 - np.cos(phase))
        slope = .5*np.pi*np.sin(phase)/duration if t < duration else 0.
        grad = amplitude*m.gradient(x)
        drive = slope*m.flux(x)
        out = np.empty_like(y)
        out[0] = u
        out[1] = -1/x**2 + gamma * (z @ grad)
        out[2] = z @ (m.rate*z)
        out[3] = -z @ drive
        out[4:] = -m.rate*z - u*grad - drive
        return out

    def contact(t, y):
        return y[0]-2

    def turn(t, y):
        return y[1]

    contact.terminal = turn.terminal = True
    contact.direction, turn.direction = -1, 1
    initial = np.zeros(len(m.rate)+4)
    initial[:2] = x0, -orbit.v0
    sol = solve_ivp(rhs, (0, 4*orbit.fall_time/TIME), initial, method="BDF",
                    rtol=tol, atol=tol*1e-4, max_step=.03, events=(contact, turn))
    if sol.status != 1:
        raise RuntimeError(sol.message)
    event = "contact" if len(sol.t_events[0]) else "turn"
    times = sol.t*TIME
    x, u, q, w = sol.y[:4]
    stored = .5*np.sum(sol.y[4:]**2, axis=0)
    balance = .5*u*u-1/x + gamma*(q + stored - w)
    return dict(x0_R=x0, ramp_s=ramp_s, field_T=field, event=event,
                elapsed_s=times[-1], distance_R=x[-1], velocity_m_s=u[-1]*SPEED,
                delay_s=times[-1]-orbit.fall_time if event == "contact" else np.nan,
                heat_J=q[-1]*gamma*ENERGY, stored_J=stored[-1]*gamma*ENERGY,
                drive_term_J=w[-1]*gamma*ENERGY, max_abs_residual_E=max(abs(balance)))


if __name__ == "__main__":
    with open("results/thresholds.csv") as stream:
        fields = {r["case"]: float(r["field_T"]) for r in csv.DictReader(stream)
                  if r["target"] == "60s"}
    cases = []
    for name, source, order in (("centred", DIPOLE, 24), ("facing", LOOP, 64)):
        for x0, ramp_s in [(4., 60), (4., 600), (2.2, 10), (2.2, 60)]:
            row = switched(fields[name], x0, ramp_s, source, order)
            assert row["max_abs_residual_E"] < 1e-6
            cases.append(dict(case=name, **row))
    save("activation", cases)
