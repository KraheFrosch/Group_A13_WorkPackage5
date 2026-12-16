import matplotlib.pyplot as plt
import numpy as np

import Column_buckling
import Skin_buckling
from design_check import mass
from geometry import EPS, LOADS, con, loads_at, ribs, section
from plots import OUT
from spar_web_buckling import TAU_Y, tau_applied, tau_cr

Y_START = [0.0, 3.34, 5.177, 8.3, 11.45]
STEP = 0.0005  # [m]
GAP = 0.010  # between stringers [m]
MARGIN = 1.005
TIP = (0.035, 0.0045)  # fits tip depth
TIP_PITCH = 0.65  # [m]
SKIN = ("n_up", "n_low", "t_skin_up", "t_skin_low")
WEB = ("t_spar_front", "t_spar_rear")


def thickness(t_min, t_max):
    return np.arange(t_min, t_max + STEP / 2, STEP)


def size_webs(d, bays):
    t_f, t_r = (x.ravel() for x in np.meshgrid(thickness(0.002, 0.014), thickness(0.002, 0.014)))
    for y0, y1 in bays:
        rib = section(d, y0)
        for y in np.linspace(y0, y1 - EPS, 5):
            for case in LOADS:
                p = section({**d, "t_spar_front": t_f, "t_spar_rear": t_r}, y)
                p["S"], _, p["T"] = loads_at(case, y)
                ok = t_r <= t_f
                for t, h in ((t_f, rib["h_f"]), (t_r, rib["h_r"])):
                    ok &= np.minimum(tau_cr(y1 - y0, h, t), TAU_Y) >= MARGIN * tau_applied(p, t)
                t_f, t_r = t_f[ok], t_r[ok]
    i = (t_f * rib["h_f"] + t_r * rib["h_r"]).argmin()
    return t_f[i], t_r[i]


def size_skins(d, bays, low, n_max, t_max):
    n_up, n_low, t_up, t_low = low
    combos = np.meshgrid(range(n_up, n_max + 1), range(n_low, n_max + 1), thickness(t_up, t_max), thickness(t_low, t_max))
    combos = [x.ravel() for x in combos]
    for y0, y1 in bays:
        s_col = Column_buckling.sigma_cr(y1 - y0, d["w_str"], d["t_str"])
        for y in (y0, y1 - EPS):
            for case in LOADS:
                p = section({**d, **dict(zip(SKIN, combos))}, y)
                M = MARGIN * loads_at(case, y)[1]
                s_top = M * (p["z_top"] - p["z_c"]) / p["I_xx"]
                s_bot = M * (p["z_bot"] - p["z_c"]) / p["I_xx"]
                s_up = np.minimum(Skin_buckling.sigma_cr(y1 - y0, p["b_up"], p["t_up"]), min(s_col, con.sigma_y))
                s_low = np.minimum(Skin_buckling.sigma_cr(y1 - y0, p["b_low"], p["t_low"]), min(s_col, con.sigma_y))
                ok = (-s_top <= s_up) & (-s_bot <= s_low) & (np.maximum(s_top, s_bot) <= con.sigma_y)
                combos = [x[ok] for x in combos]
    if len(combos[0]) == 0:
        return None
    A = section({**d, **dict(zip(SKIN, combos))}, (bays[0][0] + bays[-1][1]) / 2)["A"]
    return [x[A.argmin()].item() for x in combos]


def size(name, stringer, pitch, n_max=20, t_max=0.014):
    sizes = [stringer] * 4 + [min(stringer, TIP)]
    d = {"name": name, "y_start": Y_START, "rib_pitch": [pitch] * 4 + [min(pitch, TIP_PITCH)]}
    d["w_str"], d["t_str"] = (list(x) for x in zip(*sizes))
    r = ribs(d)
    low = [1, 1, 0.002, 0.002]
    zones = []
    # tip to root
    for y0, y1, (w, t) in list(zip(Y_START, Y_START[1:] + [con.Half_span], sizes))[::-1]:
        bays = [(a, b) for a, b in zip(r, r[1:]) if y0 <= a < y1]
        zone = {**d, "w_str": w, "t_str": t, **dict.fromkeys(SKIN + WEB, 1)}
        web = size_webs(zone, bays)
        zone.update(zip(WEB, web))
        width = (con.Spar_TE_pos - con.Spar_LE_pos) * (con.C_r - (con.C_r - con.C_t) * y1 / con.Half_span)
        low = size_skins(zone, bays, low, min(n_max, int(width / (w + GAP)) - 1), t_max)
        if low is None:
            return None
        zones.insert(0, [*low, *web])
    for k, v in zip(SKIN + WEB, zip(*zones)):
        d[k] = [round(float(x), 4) if k.startswith("t") else x for x in v]
    return d


def plot_rib_spacing():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for w, t, marker in ((0.030, 0.004, "o"), (0.040, 0.005, "s"), (0.050, 0.0065, "^"), (0.060, 0.0075, "D")):
        pitch = np.arange(0.30, 1.01, 0.05)
        designs = [size("", (w, t), p) for p in pitch]
        m = [mass(d) if d else np.nan for d in designs]
        ax.plot(pitch, m, marker=marker, ms=5, label=f"L {w * 1e3:g}x{w * 1e3:g}x{t * 1e3:g} mm")
    ax.set(xlabel="Maximum rib spacing [m]", ylabel="Wing box mass, half wing [kg]", ylim=(1200, 1600))
    ax.grid(alpha=0.3)
    ax.legend(title="stringers", loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "rib_spacing.png", dpi=200)


if __name__ == "__main__":
    options = [
        size("Option 1 (close ribs)", (0.030, 0.004), 0.35),
        size("Option 2 (balanced)", (0.050, 0.0065), 0.65),
        size("Option 3 (many stringers)", (0.045, 0.006), 0.60, n_max=40, t_max=0.006),
        size("Option 4 (few ribs)", (0.060, 0.0075), 0.90),
    ]
    for d in options:
        print(f"{mass(d):.0f} kg, {len(ribs(d))} ribs")
        for k, v in d.items():
            print(f"    {k!r}: {v!r},")
    plot_rib_spacing()
