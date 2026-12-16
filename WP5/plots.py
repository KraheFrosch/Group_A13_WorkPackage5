import csv

import matplotlib.pyplot as plt
import numpy as np

from designs import DESIGNS
from geometry import ROOT, ribs

OUT = ROOT / "WP5" / "output"
OUT.mkdir(exist_ok=True)


def style(label):
    color = "tab:blue" if "n = 2.5" in label else "tab:orange" if "n = -1" in label else "0.5"
    return {"color": color, "ls": "--" if "rear" in label else "-"}


def design_panels(ylabel):
    cols = 2 if len(DESIGNS) == 4 else min(3, len(DESIGNS))
    rows = int(np.ceil(len(DESIGNS) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.5 * rows), sharex=True, sharey=True, squeeze=False)
    axes = axes.flat
    for ax in axes[len(DESIGNS):]:
        ax.axis("off")
    for ax, d in zip(axes, DESIGNS):
        ax.set(title=d["name"], xlabel="y [m]", ylabel=ylabel, xlim=(0, ribs(d)[-1]))
        ax.grid(alpha=0.3)
        ax.tick_params(labelbottom=True, labelleft=True)
    return fig, axes[:len(DESIGNS)]


def save_panels(fig, axes, name):
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / f"{name}.png", dpi=200)


def plot_ms(name, mode, results):
    fig, axes = design_panels(f"MS {mode} [-]")
    for ax, d, ms in zip(axes, DESIGNS, results):
        for label, v in ms.items():
            ax.stairs(np.where(np.isfinite(v), v, np.nan), ribs(d), baseline=None, lw=1.6, label=label, **style(label))
        ax.axhline(1, color="k", ls=":", label="MS = 1")
        ax.set_ylim(0, 5)
        if np.isinf(list(ms.values())).all():
            ax.text(0.5, 0.5, "no stringers", transform=ax.transAxes, ha="center")
    save_panels(fig, axes, name)


def save_csv(name, results):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design", "y_in_m", "y_out_m", *results[0]])
        for d, ms in zip(DESIGNS, results):
            r = ribs(d)
            for i in range(len(r) - 1):
                w.writerow([d["name"], f"{r[i]:.3f}", f"{r[i + 1]:.3f}", *(f"{v[i]:.4g}" for v in ms.values())])


def print_lowest(results):
    for d, ms in zip(DESIGNS, results):
        label = min(ms, key=lambda k: ms[k].min())
        i = ms[label].argmin()
        r = ribs(d)
        if np.isinf(ms[label][i]):
            print(f"{d['name']:<28} -")
        else:
            print(f"{d['name']:<28} min MS = {ms[label][i]:.2f}  ({label}, {r[i]:.2f}-{r[i + 1]:.2f} m)")
