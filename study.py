"""Rebuild all numerical tables. Run from the project root with python study.py."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from rings.dynamics import BASE, Encounter, simulate
from rings.induction import (CORE, DIPOLE, FIELD, IDEAL, ION, LOOP, OCEAN, R,
                             REFERENCE, Sheet, image_energy, slab)

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def save(name, rows):
    with (OUT/f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if isinstance(v, float) and np.isnan(v) else v
                             for k, v in row.items()})
    print(name, len(rows), flush=True)


def record(label, f):
    return dict(case=label, **f.summary())


def thresholds(label, bracket, source=DIPOLE, orbit=BASE, degree=24, sheets=REFERENCE):
    """Use signed distance or inward kinetic energy to locate grazing.

    Only the sign matters. The scale factor keeps the two slopes comparable.
    Verify both sides of the crossing with fresh runs at tighter tolerance.
    """
    def fly(b, tol=2e-9):
        return simulate(b, sheets, degree, source, orbit, tol=tol)

    def residual(b):
        f = fly(b)
        if f.event == "turn":
            return f.state[0] - 2
        return -.25*f.state[1]**2

    critical = brentq(residual, *bracket, xtol=1e-5)
    low, high = critical*(1-2e-6), critical*(1+2e-6)
    below, above = fly(low, 2e-10), fly(high, 2e-10)
    assert below.event == "contact" and above.event == "turn"
    out = []
    for delay in (1, 60):
        if below.delay < delay:
            continue
        def objective(b):
            return fly(b).delay - delay
        b = brentq(objective, 0., low, xtol=1e-6)
        f = fly(b, 2e-10)
        assert abs(f.delay-delay) < 1e-4
        out.append(dict(target=f"{delay}s", **record(label, f)))
    for target, f in (("below", below), ("above", above)):
        out.append(dict(target=target, **record(label, f)))
    print(label, [(r["target"], r["field_T"], r["delay_s"]) for r in out], flush=True)
    return out


def inverse():
    rows = []
    for name, bracket, options in (
        ("centred", (2700, 3500), {}),
        ("facing", (350, 500), dict(source=LOOP, degree=64)),
        ("rest", (1600, 2800), dict(orbit=Encounter(4, 0))),
        ("fast", (3100, 5000), dict(orbit=Encounter(4, 1.5))),
        ("late", (3200, 15000), dict(orbit=Encounter(2.2))),
        ("degree1", (3500, 7500), dict(degree=1)),
        ("core", (5000, 18000), dict(sheets=(CORE,))),
    ):
        rows.extend(thresholds(name, bracket, **options))
        save("thresholds", rows)


def field_scan():
    rows, tracks = [], []
    for label, source, degree, top, extra in (
        ("centred", DIPOLE, 24, 3000., [0., 5e-5, 1., 10., 100., 3050., 3100., 4000.]),
        ("facing", LOOP, 64, 400., [0., 5e-5, 1., 10., 405., 410., 420., 480.]),
    ):
        for field in sorted(set(np.linspace(0, top, 25)).union(extra)):
            f = simulate(field, degree=degree, source=source)
            rows.append(dict(**record(label, f), ocean_J=f.heat_by_sheet()[1],
                             ionosphere_J=f.heat_by_sheet()[2]))
            if (label == "centred" and field in [0, 2000, 3000, 4000]) or (
                    label == "facing" and field in [400, 480]):
                for t in np.linspace(0, f.end, 201):
                    tracks.append(dict(case=label, field_T=field, **f.diagnostics(t)))
    save("fields", rows)
    save("tracks", tracks)


def media():
    rows = []
    for name, sheets in (
        ("core", (CORE,)), ("ion", (ION,)), ("ocean", (OCEAN,)),
        ("core_ion", (CORE, ION)), ("core_ocean", (CORE, OCEAN)),
        ("ocean_ion", (OCEAN, ION)), ("reference", REFERENCE),
        ("ideal", (IDEAL,)), ("ideal_ion_radius", (Sheet(ION.radius, np.inf),))
    ):
        rows.append(record(name, simulate(2000, sheets=sheets)))
    save("layers", rows)

    sweep = []
    for s in np.logspace(-1, 6, 57):
        for label, sheets in (
            ("isolated", (Sheet(1, s),)),
            ("enhanced", (CORE, OCEAN, Sheet(ION.radius, s))),
        ):
            f = simulate(2000, sheets=sheets, tol=1e-8)
            sweep.append(dict(siemens=s, **record(label, f)))
    save("conductance", sweep)


def convergence():
    rows = []
    for name, src, b, orders in (
        ("centred", DIPOLE, 2000, (1, 4, 8, 12, 16, 24, 36)),
        ("facing", LOOP, 400, (1, 8, 16, 24, 32, 48, 64, 96)),
    ):
        for degree in orders:
            f = simulate(b, degree=degree, source=src)
            rows.append(dict(degree=degree, tol=2e-9, step=.12, **record(name, f)))
        f = simulate(b, degree=orders[-2], source=src, tol=2e-11, max_step=.03)
        rows.append(dict(degree=orders[-2], tol=2e-11, step=.03, **record(name, f)))
    save("convergence", rows)

    checks = []
    for n in (1, 2, 4, 8, 16):
        ocean = slab(R, 3700., 3.31, n, "ocean")
        mantle = (slab(R-3700., 656300., .01, 2*n, "upper") +
                  slab(R-660000., R-660000.-CORE.radius*R, .5, 2*n, "lower"))
        for label, layers in (("ocean", ocean), ("mantle", ocean+mantle)):
            f = simulate(2000, sheets=(CORE, *layers, ION))
            checks.append(dict(n=n, **record(label, f)))
    save("radial", checks)


if __name__ == "__main__":
    print("Reference free fall in seconds", BASE.fall_time)
    print("Analytic grazing field in tesla", FIELD*np.sqrt(.5/image_energy(2)))
    inverse()
    field_scan()
    media()
    convergence()
