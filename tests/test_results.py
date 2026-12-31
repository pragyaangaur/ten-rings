"""Check published values against independent limits and a different integrator."""

import csv
from pathlib import Path

import numpy as np
import pytest

from rings.dynamics import simulate
from rings.induction import DIPOLE, LOOP

DATA = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with open(DATA/f"{name}.csv") as src:
        return list(csv.DictReader(src))


@pytest.mark.parametrize("name,source,order", [("centred", DIPOLE, 30), ("facing", LOOP, 80)])
def test_minute_and_weak_signal(name, source, order):
    minute = next(r for r in rows("thresholds") if r["case"] == name and r["target"] == "60s")
    weak = next(r for r in rows("fields") if r["case"] == name and float(r["field_T"]) == 5e-5)
    for row in (minute, weak):
        f = simulate(float(row["field_T"]), source=source, degree=order,
                     method="DOP853", tol=5e-10)
        assert f.event == "contact"
        assert f.delay == pytest.approx(float(row["delay_s"]), rel=1e-7, abs=0)
        assert f.summary()["heat_J"] == pytest.approx(float(row["heat_J"]), rel=1e-7)
    assert float(minute["delay_s"]) == pytest.approx(60., abs=1e-5)


def test_all_archived_balances():
    for name in ("fields", "layers", "activation", "thresholds", "conductance",
                 "radial", "convergence"):
        for row in rows(name):
            assert float(row["heat_J"]) >= 0
            assert float(row["max_abs_residual_E"]) < (2e-8 if name == "activation" else 2e-9)
            if row["event"] == "contact":
                assert abs(float(row["distance_R"])-2) < 1e-9
                assert float(row["delay_s"]) >= 0
            else:
                assert row["event"] == "turn" and row["delay_s"] == ""
                assert float(row["distance_R"]) > 2
    for row in rows("fields"):
        heat = float(row["ocean_J"]) + float(row["ionosphere_J"])
        assert heat == pytest.approx(float(row["heat_J"]), rel=1e-7)


def test_conductance_sweep_is_bounded():
    surface, high = rows("bounds")[1:]
    for row in rows("conductance"):
        bound = surface if row["case"] == "isolated" else high
        assert float(row["delay_s"]) <= float(bound["delay_2000T_s"])
    for row in rows("layers"):
        if row["case"] in ("ideal", "ideal_ion_radius"):
            analytic = surface if row["case"] == "ideal" else high
            np.testing.assert_allclose(float(row["delay_s"]), float(analytic["delay_2000T_s"]),
                                       rtol=1e-8)
