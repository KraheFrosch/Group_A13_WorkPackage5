import matplotlib.pyplot as plt
import numpy as np

from designs import DESIGNS
from geometry import K_PLATE, LOADS, bay_points, con, empty_ms, ribs, section, take_min, value_at
from plots import OUT, design_panels, plot_ms, print_lowest, save_csv

K_V = 1.5  # max / average shear
TAU_Y = con.sigma_y / np.sqrt(3)


def k_s(r):  # Fig. 16, hinged edges
    return 5.35 + 4 / r**2


def tau_cr(L, h, t):
    b = min(L, h)
    return K_PLATE * k_s(max(L, h) / b) * (t / b)**2


def web_ms(design):
    labels = [f"{spar} spar, {case}" for spar in ("front", "rear") for case in LOADS]
    ms = empty_ms(design, labels + ["shear yield"])
    for i, case, p in bay_points(design):
        tau_v = K_V * abs(p["S"]) / (p["h_f"] * p["t_f"] + p["h_r"] * p["t_r"])
        q_t = abs(p["T"]) / (2 * p["A_enc"])
        for spar, h, t in (("front", p["h_f_rib"], p["t_f"]), ("rear", p["h_r_rib"], p["t_r"])):
            tau = tau_v + q_t / t
            take_min(ms[f"{spar} spar, {case}"], i, tau_cr(p["L"], h, t), tau)
            take_min(ms["shear yield"], i, TAU_Y, tau)
    return ms


def shear_flow(S, T, p):
    return K_V * abs(S) / (p["h_f"] + p["h_r"]) + abs(T) / (2 * p["A_enc"])


def t_buckling(q, L, h):
    return (q / tau_cr(L, h, 1))**(1 / 3)


def t_required(design):  # t_front = t_rear
    n = len(ribs(design)) - 1
    t = {"front spar": np.zeros(n), "rear spar": np.zeros(n), "shear yield": np.zeros(n)}
    for i, _, p in bay_points(design):
        q = shear_flow(p["S"], p["T"], p)
        t["front spar"][i] = max(t["front spar"][i], t_buckling(q, p["L"], p["h_f_rib"]))
        t["rear spar"][i] = max(t["rear spar"][i], t_buckling(q, p["L"], p["h_r_rib"]))
        t["shear yield"][i] = max(t["shear yield"][i], q / TAU_Y)
    return t


def plot_thickness():
    fig, axes = design_panels("Web thickness [mm]")
    for ax, d in zip(axes, DESIGNS):
        r = ribs(d)
        for (label, t), color in zip(t_required(d).items(), ("tab:blue", "tab:orange", "0.5")):
            ax.stairs(t * 1e3, r, baseline=None, color=color, label=f"needed, {label}")
        t = [value_at(d, "t_spar_front", y) * 1e3 for y in r[:-1]]
        ax.stairs(t, r, baseline=None, color="k", lw=2, label="design")
        ax.set_ylim(0, 10)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "web_thickness.png", dpi=200)


def plot_rib_pitch():
    root = section(DESIGNS[0], 0)
    q = max(shear_flow(S[0], T[0], root) for _, S, _, T in LOADS.values())
    pitch = np.linspace(0.1, 1.2, 200)
    t = [t_buckling(q, L, root["h_f"]) * 1e3 for L in pitch]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(pitch, t, label="shear buckling, MS = 1")
    ax.axhline(q / TAU_Y * 1e3, color="0.5", ls="--", label="shear yield, MS = 1")
    ax.axvline(root["h_f"], color="0.7", ls=":", label="pitch = spar height")
    for L in (0.3, 0.6):
        t_L = t_buckling(q, L, root["h_f"]) * 1e3
        ax.plot(L, t_L, "o", color="tab:blue")
        ax.annotate(f"{t_L:.1f} mm", (L, t_L), xytext=(8, -14), textcoords="offset points")
    ax.set(xlabel="Rib pitch at the root [m]", ylabel="Web thickness needed [mm]", xlim=(0.1, 1.2), ylim=(0, 10))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "rib_pitch.png", dpi=200)


if __name__ == "__main__":
    results = [web_ms(d) for d in DESIGNS]
    print_lowest(results)
    save_csv("web_MS", results)
    plot_ms("web_MS", "web buckling", results)
    plot_thickness()
    plot_rib_pitch()
