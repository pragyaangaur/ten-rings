# Ten Rings

**[A sharp bound on magnetic braking by concentric conducting sheets](output/pdf/ten-rings.pdf)**

[Mayank Ratre](https://github.com/Mayank300) and [Pragyaan Gaur](https://github.com/pragyaangaur) · Department of Physics, NIT Agartala · [LaTeX source](paper/ten-rings.tex)

How much time could eddy currents buy before two Earths collide? Inspired by Shang-Chi's Ten Rings in *Avengers: Doomsday*, we model the rings as a magnetic source attached to one planet. We calculate how the currents induced in the other planet change the time to first contact.

## Main result

Two rigid spheres start four Earth radii apart, centre to centre, at their mutual escape speed. Gravity alone brings them into contact in 1,388.50 seconds. The rings maintain a prescribed current and transfer the entire reaction force to one planet. A global ocean and an upper conducting sheet respond on the other planet, along with a perfectly conducting boundary at the core.

| Measurement | Centred dipole | Loop on the facing hemisphere |
| --- | ---: | ---: |
| Delay for a moment equivalent to a 50 µT dipole | 23.3 fs | 801 fs |
| Dipole-equivalent strength for 1 s of delay | 327 T | 55.7 T |
| Dipole-equivalent strength for 60 s of delay | 2,246 T | 355 T |
| Applied field at the near pole at contact for 60 s of delay | 2,246 T | 2,561 T |
| Speed at contact for 60 s of delay | 7.58 km/s | 5.62 km/s |
| Dipole-equivalent strength at the onset of reversal | 3,056 T | 411 T |

The loop radius is half an Earth radius. The dipole-equivalent strength measures the total magnetic moment of the source. For the loop the field near the facing pole is much larger. Making ten turns carry equal currents would require about 1.44 quadrillion amperes per turn to gain one minute.

For a steady, centred dipole approaching initially current-free concentric sheets, a perfect outer sheet maximises the outward force and the work removed during first approach. Even if the passive resistances vary with time, a dipole of 50 µT buys at most 25.6 femtoseconds when every conductor lies at or below 110 km altitude on the reference orbit. The delay bound requires the perfect sheet to keep a positive closing speed through contact. The theorem does not cover the offset loop or the switch-on experiment.

## How we model the scene

- **Shang-Chi** sets the magnetic moment and geometry. Spinning a steady circular current about its own symmetry axis leaves the flux unchanged. The switch-on experiment varies the current in time.
- **Magneto** changes the conductance of a sheet at 110 km altitude. At a centred field of 2,000 T, adding the 10 S sheet to the core and ocean gives another 0.028 s. Even a perfect sheet at that altitude limits the total delay to 50.40 s in this experiment.
- **Namor** supplies a continuous seawater path in the model. The global ocean by itself gives a delay of 44.65 s at 2,000 T and screens the interior. Real ocean basins have boundaries and a vortex would require a fluid calculation.

These fields imply extreme stresses. The calculation holds the conductivities and shapes fixed and stops at first contact or the first reversal. A reversal says nothing about whether another encounter follows. A plasma simulation and a model of planetary failure would be needed to predict the subsequent evolution.

## Reproduce the calculation

The saved numerical output is in [results](results). The original run used CPython 3.14.6 with the versions in [requirements.txt](requirements.txt), plus Tectonic 0.17.0 for LaTeX. The simulations run on a CPU. The tests use the archived tables and also rerun selected cases with a second integrator.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make test
make reproduce
make verify
```

The full run rewrites the tables and figures. It builds the paper under `output/pdf` and packs the TeX file and vector figures into `output/ten-rings-source.tar.gz`. The bibliography is embedded. On a system with a populated Tectonic cache, `make paper TECTONIC_FLAGS=-C` compiles offline. The separate targets `make data` and `make figures` work without TeX.

`make verify` uses a separate implementation that works with physical sheet currents. It reads the archived settings and checks all 249 outcomes and 1,206 trajectory samples. It also checks the field thresholds and recomputes the perfect-sheet limits with 55-digit arithmetic. The [verification directory](verification) contains the scripts and the recorded comparisons.

The following example compares a centred dipole with a loop on the facing hemisphere. The field argument is in tesla. The signs of the returned velocities follow the separation coordinate, so an inward velocity is negative.

```python
from rings.dynamics import simulate
from rings.induction import LOOP

print(simulate(2000).summary())
print(simulate(355.182254, source=LOOP, degree=64).summary())
```

## Guide to the archived runs

| File | Contents |
| --- | --- |
| [thresholds.csv](results/thresholds.csv) | Each 1 s or 60 s row is a solved target. The rows marked below and above bracket a reversal. The late start omits 60 s because the last sampled contact falls short. |
| [fields.csv](results/fields.csv) and [tracks.csv](results/tracks.csv) | The field scan has 64 endpoints. Six trajectories have 201 samples each. |
| [layers.csv](results/layers.csv) and [conductance.csv](results/conductance.csv) | These runs remove layers and sweep the conductance of one sheet while fixing the other parameters. |
| [activation.csv](results/activation.csv) | Eight runs turn on the source with a half-cosine ramp at the moment required for one minute in the steady case. |
| [convergence.csv](results/convergence.csv) and [radial.csv](results/radial.csv) | These tables test numerical error and the representation of the ocean and mantle. |
| [bounds.csv](results/bounds.csv) and [scales.csv](results/scales.csv) | These give the analytic limits and the source requirements. |

`time_s` is elapsed time to the terminal event. A blank `delay_s` means that the bodies turned before contact. The code integrates the small delay directly using the energy identity because subtracting elapsed times loses the weak-field signal. Energies are in joules except for residuals ending in `_E`, which are relative to the scale GM²/R. The full equations and parameter choices appear in the paper.

The source model and current modes are in [induction.py](rings/induction.py). The event solver is in [dynamics.py](rings/dynamics.py). The scripts [study.py](study.py) and [activation.py](activation.py) define the experiment grid and ramp protocol. [checks.py](checks.py) evaluates the analytic limits, and [figures.py](figures.py) generates the figures.
