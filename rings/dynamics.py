"""First approach with equal and opposite reaction forces on the two bodies."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.sparse import diags

from .induction import DIPOLE, ENERGY, FIELD, R, REFERENCE, SPEED, TIME, modes


@dataclass(frozen=True)
class Encounter:
    x0: float = 4.
    speed_ratio: float = 1.  # Relative to parabolic speed at x0.

    def __post_init__(self):
        if self.x0 <= 2 or self.speed_ratio < 0:
            raise ValueError("Start outside contact with an inward speed or at rest.")

    @property
    def v0(self):
        return self.speed_ratio * np.sqrt(2 / self.x0)

    def free_speed(self, x):
        return np.sqrt(self.v0**2 + 2 * (self.x0 - x) / (x * self.x0))

    @property
    def fall_time(self):
        if self.speed_ratio == 1:
            return TIME * np.sqrt(2) / 3 * (self.x0**1.5 - 2**1.5)
        if self.speed_ratio == 0:
            a = 2 / self.x0
            return TIME * np.sqrt(self.x0**3 / 2) * (np.arccos(np.sqrt(a)) + np.sqrt(a*(1-a)))
        return TIME * quad(lambda x: 1 / self.free_speed(x), 2, self.x0)[0]


BASE = Encounter()


@dataclass
class Flight:
    field: float
    orbit: Encounter
    system: object
    sol: object
    end: float
    event: str

    @property
    def state(self):
        return self.sol.sol(self.end)

    @property
    def gamma(self):
        return (self.field / FIELD)**2

    @property
    def delay(self):
        if self.event != "contact":
            return np.nan
        # Rationalize 1 + u/v_free with the energy integral to retain tiny delays.
        # Integrate the normalized delay over the solver's dense interpolant.
        t = (self.end / 2) * (NODES + 1)
        x, u, q, *unused = self.sol.sol(t)
        z = np.asarray(unused)
        v = self.orbit.free_speed(x)
        h = q + .5 * np.sum(z*z, axis=0)
        return TIME * self.end * self.gamma * (WEIGHTS @ (h / (v * (v - u))))

    def diagnostics(self, t):
        x, u, q, *currents = self.sol.sol(t)
        z = np.asarray(currents)
        stored = .5 * self.gamma * (z @ z)
        heat = self.gamma * q
        force = self.gamma * z @ self.system.gradient(x)
        return dict(time_s=t*TIME, distance_R=x, velocity_m_s=u*SPEED,
                    force_N=force*ENERGY/R, force_over_gravity=force*x*x,
                    stored_J=stored*ENERGY, heat_J=heat*ENERGY,
                    residual_E=.5*(u*u-self.orbit.v0**2) + 1/self.orbit.x0 - 1/x + stored + heat)

    def summary(self):
        stats = self.diagnostics(self.end)
        x, u, q, *currents = self.sol.y
        balance = (.5*(u*u-self.orbit.v0**2) + 1/self.orbit.x0 - 1/x
                   + self.gamma * (q + .5 * np.sum(np.square(currents), axis=0)))
        return dict(field_T=self.field, event=self.event, delay_s=self.delay,
                    **stats, max_abs_residual_E=np.max(np.abs(balance)))

    def heat_by_sheet(self):
        # Integrate in physical sheet coordinates as a check on modal dissipation.
        t = (self.end / 2) * (NODES + 1)
        powers = [self.system.power_by_sheet(z) for z in self.sol.sol(t)[3:].T]
        return ENERGY * self.gamma * self.end/2 * (WEIGHTS @ np.asarray(powers))


NODES, WEIGHTS = np.polynomial.legendre.leggauss(128)


def simulate(field, sheets=REFERENCE, degree=24, source=DIPOLE, orbit=BASE,
             tol=2e-9, max_step=.12, method="Radau"):
    """Stop at contact or at the first change from inward to outward motion."""
    system = modes(sheets, degree, source)
    rate = system.rate
    gamma = (field / FIELD)**2

    def rhs(t, y):
        x, u = y[:2]
        z = y[3:]
        grad = system.gradient(x)
        out = np.empty_like(y)
        out[0] = u
        out[1] = -1/x**2 + gamma * (z @ grad)
        out[2] = z @ (rate*z)
        out[3:] = -rate*z - u*grad
        return out

    def jac(t, y):
        x, u = y[:2]
        z = y[3:]
        grad = system.gradient(x)
        second = system.curvature(x)
        J = diags(np.r_[0., 0., 0., -rate], format="lil")
        J[0, 1] = 1
        J[1, 0] = 2/x**3 + gamma * (z @ second)
        J[1, 3:] = gamma*grad
        J[2, 3:] = 2*rate*z
        J[3:, 0] = (-u*second)[:, None]
        J[3:, 1] = -grad[:, None]
        return J.tocsc() if len(y) > 96 else J.toarray()

    def contact(t, y):
        return y[0] - 2

    def turn(t, y):
        return y[1]

    contact.terminal = turn.terminal = True
    contact.direction, turn.direction = -1, 1
    initial = np.zeros(3+len(rate))
    initial[:2] = orbit.x0, -orbit.v0
    options = dict(jac=jac) if method in ("Radau", "BDF") else {}
    sol = solve_ivp(rhs, (0, 8 * orbit.fall_time/TIME), initial, method=method,
                    dense_output=True, events=(contact, turn), rtol=tol,
                    atol=tol*1e-3, max_step=max_step, **options)
    if sol.status != 1:
        raise RuntimeError(f"No terminal event for B={field}. {sol.message}")
    end = sol.t[-1]
    event = "contact" if len(sol.t_events[0]) else "turn"
    # A very shallow crossing can enter and leave contact inside the same step.
    if event == "turn" and sol.y[0, -1] < 2:
        end = brentq(lambda t: sol.sol(t)[0]-2, 0, end)
        event = "contact"
    return Flight(field, orbit, system, sol, end, event)
