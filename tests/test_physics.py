import numpy as np
import pytest
from scipy.integrate import quad

from rings.dynamics import BASE, Encounter, simulate
from rings.induction import (CORE, FIELD, IDEAL, ION, LOOP, MU0,
                             OCEAN, R, REFERENCE, SPEED, TIME, image_energy,
                             image_force, modes)


@pytest.mark.parametrize("s", [CORE, IDEAL])
def test_image_solution(s):
    m = modes((s,), 42)
    for x in (3.7, 2.5, 2.):
        z = m.flux(4) - m.flux(x)
        assert .5*z@z == pytest.approx(image_energy(x, a=s.radius), rel=1e-12)
        assert z@m.gradient(x) == pytest.approx(image_force(x, a=s.radius), rel=1e-12)


def test_loop_axis_field_and_reciprocity():
    m = modes(REFERENCE, 90, LOOP)
    ell = m.ell
    x = 2.1
    c = LOOP.coefficients(x, ell)
    for z in (-.8, 0., .6, 1.):
        bz = np.sum(ell * (ell+1) * c * z**(ell-1))
        assert bz == pytest.approx(((x-LOOP.offset-z)**2 + LOOP.radius**2)**(-1.5),
                                   rel=1e-9)
    h = 1e-5
    np.testing.assert_allclose((m.flux(x+h)-m.flux(x-h))/(2*h), m.gradient(x),
                               atol=2e-8, rtol=1e-7)


def test_sheet_decay_time_and_heating():
    single = modes((OCEAN,), 8)
    np.testing.assert_allclose(TIME / single.rate, MU0*R*OCEAN.conductance / (2*single.ell+1))
    m = modes()
    z = np.random.default_rng(12).normal(size=len(m.rate))
    assert m.power_by_sheet(z).sum() == pytest.approx(z@(m.rate*z), rel=1e-12)
    # The squared drive amplitudes sum to those of the outermost sheet.
    np.testing.assert_allclose(np.sum(m.weights**2, axis=1),
                               modes((ION,)).weights.ravel()**2, rtol=1e-12)


@pytest.mark.parametrize("ratio", [0., 1., 1.5])
def test_free_fall(ratio):
    orbit = Encounter(speed_ratio=ratio)
    f = simulate(0, orbit=orbit)
    assert f.end*TIME == pytest.approx(orbit.fall_time, rel=1e-10)
    assert -f.state[1] == pytest.approx(orbit.free_speed(2), rel=1e-10)
    assert f.delay == 0


def test_independent_quadrature_for_weak_and_strong_fields():
    for field in [5e-5, 2200.]:
        gamma = (field / FIELD)**2

        def excess(x):
            v = BASE.free_speed(x)
            h = image_energy(x)
            u = np.sqrt(v**2 - 2*gamma*h)
            return 2*h/(v*u*(v+u))

        expected = gamma*TIME*quad(excess, 2, 4, epsabs=1e-13)[0]
        assert simulate(field, sheets=(IDEAL,)).delay == pytest.approx(expected, rel=2e-8, abs=0)


def test_event_bracket():
    critical = FIELD * np.sqrt(.5/image_energy(2))
    for ratio, event in [(1-1e-7, "contact"), (1+1e-7, "turn")]:
        f = simulate(critical*ratio, sheets=(IDEAL,))
        assert f.event == event
        assert (f.state[0] > 2) if event == "turn" else (f.state[1] < 0)


def test_coupled_energy_and_delay():
    f = simulate(2000.)
    assert f.summary()["max_abs_residual_E"] < 2e-9
    assert f.heat_by_sheet().sum() == pytest.approx(f.summary()["heat_J"], rel=1e-6)
    assert f.delay == pytest.approx(f.end*TIME - BASE.fall_time, rel=1e-8)
    assert 0 < f.delay < simulate(2000., sheets=(IDEAL,)).delay
    assert -f.state[1]*SPEED < SPEED


def test_independent_time_integrator():
    a = simulate(2000., sheets=(CORE, OCEAN), method="DOP853")
    b = simulate(2000., sheets=(CORE, OCEAN))
    assert a.delay == pytest.approx(b.delay, rel=1e-8)


@pytest.mark.parametrize("induction_number", [1., 10., 100.])
def test_volume_discretization(induction_number):
    """Recover the complex response of a uniform solid sphere driven at 1/T."""
    from rings.induction import slab

    sigma = induction_number*TIME/(MU0*R**2)
    k = np.sqrt(-1j*induction_number)
    exact = 1 - 3/k**2 + 3/k/np.tan(k)
    errors = []
    for n in (32, 64, 128):
        m = modes(slab(R, R, sigma, n, "test"), 1)
        resp = (m.weights**2 @ (1j/(m.rate+1j)))[0]/(8*np.pi)
        errors.append(abs(resp-exact))
    assert errors[-1] < .0002
    assert np.allclose(np.array(errors[:-1])/errors[1:], 4, rtol=.01)


def test_driven_perfect_conductor():
    from activation import switched
    from rings.induction import DIPOLE

    result = switched(1200, 4, 60, DIPOLE, 24, (IDEAL,))
    # Zero flux is conserved following activation from an unmagnetized state.
    assert result["stored_J"] == pytest.approx(
        np.pi/27 * 1200**2 * R**3/MU0, rel=2e-6)
    assert result["heat_J"] == 0.
    assert result["drive_term_J"] > 0.
    assert result["max_abs_residual_E"] < 1e-6
