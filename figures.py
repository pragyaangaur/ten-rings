"""Generate the vector figures in the manuscript from the archived tables."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.ticker import FixedLocator, ScalarFormatter
from scipy.special import ellipk, ellipe

from rings.induction import CORE, LOOP, OCEAN, ION

OUT = Path("paper/figures")
OUT.mkdir(exist_ok=True, parents=True)
INK = "#152d43"
BLUE = "#166190"
RED = "#b6481e"
TEAL = "#087663"
GREY = "#5b6b7a"
plt.rcParams.update({"font.size": 9.4, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": INK, "ytick.color": INK, "xtick.color": INK,
                     "text.color": INK, "axes.edgecolor": "#899ba6", "axes.titlepad": 8,
                     "legend.frameon": False, "legend.fontsize": 8.2, "lines.linewidth": 1.9,
                     "pdf.fonttype": 42, "axes.titleweight": "bold"})


def load(name, **filters):
    with open(f"results/{name}.csv") as src:
        return [r for r in csv.DictReader(src)
                if all(r[k] == str(v) for k, v in filters.items())]


def col(rows, key):
    return np.array([float(row[key]) for row in rows])


def save(fig, name):
    fig.savefig(OUT/f"{name}.pdf", bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def pair():
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.72), layout="constrained")
    for ax in axes:
        ax.grid(axis="y", color="#d9e1e6", lw=.7)
        ax.set_axisbelow(True)
    return fig, axes


def geometry():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.24), layout="constrained")
    x, y = np.meshgrid(np.linspace(-1.15, 3.5, 860), np.linspace(-1.18, 1.18, 440))
    rho = abs(y)
    for i, ax in enumerate(axes):
        ax.set_title(["a   Centred dipole", "b   Facing loop"][i], loc="left", fontsize=10)
        ax.axis("off")
        ax.set_aspect("equal")
        ax.set(xlim=(-1.13, 3.48), ylim=(-1.25, 1.2))
        ax.add_patch(Circle((0,0), 1, fc="#f9ede7", ec=RED, lw=1))
        target = 2.35
        ax.add_patch(Circle((target,0), 1, fc="#e4f2f0", ec=TEAL, lw=1.4))
        ax.add_patch(Circle((target,0), CORE.radius, fc="#c0dadb", ec=BLUE, lw=.8))
        ax.plot([-1.1, 3.45], [0, 0], color=GREY, ls=":", lw=.6)
        if i == 0:
            flux = .5*rho**2 / (x*x+rho**2)**1.5
            ax.annotate("", (.3,0), (-.3,0), arrowprops=dict(arrowstyle="-|>", lw=2, color=RED))
        else:
            b, h = LOOP.radius, LOOP.offset
            p = 4*b*rho/((b+rho)**2+(x-h)**2)
            flux = 2*np.sqrt(rho*b/p)/b**2/np.pi*((1-p/2)*ellipk(p)-ellipe(p))
            ax.plot([h,h], [-b,b], "o-", color=RED, ms=4.6, lw=1.8)
        ax.contour(x, y, flux, levels=[.006, .014, .032, .066, .123, .24, .45, .83, 1.4],
                   linewidths=.7, colors=[BLUE], alpha=.53)
        for center, label in [(0, "Source"), (target, "Target")]:
            ax.text(center, -.35, label, ha="center", va="center", fontsize=8.4,
                    weight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=.88, pad=1.5))
        ax.annotate("", (0,-1.11), (target,-1.11), arrowprops=dict(arrowstyle="<->", lw=.8, color=INK))
        ax.text(target/2, -1.11, r"$2.35\,R$", ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.4))
    save(fig, "geometry")


def dynamics():
    fig, (left, right) = pair()
    left.set_title("a   Time gained before contact", loc="left", fontsize=10)
    right.set_title("b   Speed on approach", loc="left", fontsize=10)
    for name, label, colour, style in (("centred", "Centred dipole", BLUE, "-"),
                                       ("facing", "Facing loop", RED, "--")):
        rows = load("fields", case=name, event="contact")
        rows += [r for r in load("thresholds", case=name) if r["event"] == "contact"]
        rows = sorted((r for r in rows if float(r["field_T"]) >= 10), key=lambda r: float(r["field_T"]))
        left.semilogx(col(rows, "field_T"), col(rows, "delay_s"), style, label=label, color=colour)
        for r in rows:
            if r.get("target") in ("60s", "below"):
                left.scatter(float(r["field_T"]), float(r["delay_s"]), s=19, color=colour, zorder=4)
    left.set(xlabel=r"Dipole-equivalent strength $B_p$ (T)", ylabel="Delay (s)",
             ylim=(-3,235), xlim=(40,4000), yticks=[0,60,120,180,220])
    left.xaxis.set_major_locator(FixedLocator([50,100,300,1000,3000]))
    left.xaxis.set_major_formatter(ScalarFormatter())
    left.legend(loc="upper left")
    for b, colour, ls in [(0,GREY,":"), (2000,TEAL,"-."), (3000,BLUE,"-"), (4000,RED,"--")]:
        rows = load("tracks", case="centred", field_T=float(b))
        right.plot(col(rows,"distance_R")-2, -col(rows,"velocity_m_s")/1000,
                   ls, color=colour, label=f"{b:,} T" if b else "Gravity only")
        if b == 4000:
            right.scatter(float(rows[-1]["distance_R"])-2, 0, s=24, color=colour, zorder=3)
    right.set(xlabel=r"Surface gap / $R$", ylabel="Closing speed (km/s)",
              xlim=(1.2,-.03), ylim=(-.35,12))
    right.legend(loc="lower left")
    save(fig, "dynamics")


def conductivity():
    fig, axes = pair()
    for ax, key, norm, title, ylabel in zip(
        axes, ("delay_s", "heat_J"), (1, 1e30),
        ("a   Delay saturates", "b   Heating peaks at finite conductance"),
        ("Delay (s)", r"Joule heat ($10^{30}$ J)")):
        ax.set_title(title, fontsize=9.6, loc="left")
        for data, label, c, style in (("isolated", "Single sheet at R", BLUE, "-"),
                                      ("enhanced", "Ionosphere over ocean and core", RED, "--")):
            rows = load("conductance", case=data)
            ax.semilogx(col(rows,"siemens"), col(rows,key)/norm, style, color=c, label=label)
        ax.set(xlabel=r"Conductance of varied sheet (S)", ylabel=ylabel, xlim=(.1,1e6))
        for s in (ION.conductance, OCEAN.conductance):
            ax.axvline(s, color=GREY, alpha=.6, lw=.8, ls=":")
    axes[0].set_ylim(-2,54)
    axes[1].set_ylim(-.7,21)
    axes[0].legend(loc="center right", bbox_to_anchor=(1,.4), fontsize=7.7, frameon=True, edgecolor="none", framealpha=.95)
    save(fig,"conductance")


if __name__ == "__main__":
    geometry()
    dynamics()
    conductivity()
