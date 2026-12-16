"""WP5.2 - Tensile strength check of the three wing box designs.

For every design and both critical load cases:
    sigma(y) = M(y) * (z - z_c) / Ixx(y)

The maximum positive stress is the tensile stress.
For n = 2.5, the lower skin is in tension.
For n = -1, the upper skin is in tension.

Margin of safety:
    MS = sigma_failure / sigma_applied

WP4 loads are already ultimate loads (SF = 1.75).
No additional safety factor is applied.
"""

import sys
import importlib
import importlib.util
import math as m
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Paths and imports
# ---------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
WP4 = HERE.parent / "WP4"
MOI = WP4 / "Moment_of_Inertia"
DESIGNS = HERE / "designs"

sys.path.insert(0, str(MOI))
sys.path.insert(1, str(HERE.parent))

from WP5 import constants_wingbox as con_wb


# ---------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------

SIGMA_FAIL = con_wb.sigma_y_tens  # [Pa] tensile failure stress

LOAD_FILES = {
    "n = 2.5": WP4 / "loads_n=2.5.csv",
    "n = -1": WP4 / "loads_n=-1.csv"
}

EPS = 1e-9

PROJECT_MODS = [
    "variables", "Stringer", "centroid", "Intertia", "Chord",
    "constants2", "Vertices_calculator", "Stringer_count", "mass"
]

STRINGER_T = 0.005
L_SHAPE = True


# ---------------------------------------------------------------------
# L-stringer properties
# ---------------------------------------------------------------------

def l_section(A, t=STRINGER_T):
    """Return centroid offset and own Ixx of an equal-leg L-stringer."""

    if A <= 0:
        return 0.0, 0.0

    w = (A + t**2) / (2 * t)

    a1, d1 = w * t, t / 2
    a2, d2 = t * (w - t), (w + t) / 2

    d_bar = (a1 * d1 + a2 * d2) / (a1 + a2)

    I_own = (
        w * t**3 / 12
        + a1 * (d1 - d_bar)**2
        + t * (w - t)**3 / 12
        + a2 * (d2 - d_bar)**2
    )

    return d_bar, I_own


# ---------------------------------------------------------------------
# Cross-section properties
# ---------------------------------------------------------------------

def section(y, var, con, Chord, string, l_shape=L_SHAPE):
    """Calculate Ixx, centroid and extreme fibres at spanwise position y."""

    c = Chord.get_local_chord(y)

    n_up = int(string.f_str_count_up(y))
    n_low = int(string.f_str_count_low(y))

    up, low = string.stringer_coords(n_up, n_low)

    hLE = con.Spar_LE_height * c
    hTE = con.Spar_TE_height * c

    zLE = (con.Spar_LE_up + con.Spar_LE_low) / 2 * c
    zTE = (con.Spar_TE_up + con.Spar_TE_low) / 2 * c

    z_up = (con.Spar_LE_up + con.Spar_TE_up) / 2 * c
    z_low = (con.Spar_LE_low + con.Spar_TE_low) / 2 * c

    A_LE = var.LE_spar_thickness * hLE
    A_TE = var.TE_spar_thickness * hTE

    A_up = var.upper_skin_thickness * m.hypot(
        (con.Spar_LE_up - con.Spar_TE_up) * c,
        (con.Spar_TE_pos - con.Spar_LE_pos) * c
    )

    A_low = var.lower_skin_thickenss * m.hypot(
        (con.Spar_LE_low - con.Spar_TE_low) * c,
        (con.Spar_TE_pos - con.Spar_LE_pos) * c
    )

    d_bar, I_own = (
        l_section(var.area_stringer) if l_shape else (0.0, 0.0)
    )

    # L-stringer centroids lie inside the wing box.
    zs = (
        [p[1] * c - d_bar for p in up]
        + [p[1] * c + d_bar for p in low]
    )

    A_s = var.area_stringer

    zc = (
        A_LE * zLE
        + A_TE * zTE
        + A_up * z_up
        + A_low * z_low
        + A_s * sum(zs)
    ) / (
        A_LE + A_TE + A_up + A_low + A_s * len(zs)
    )

    dx = (con.Spar_TE_pos - con.Spar_LE_pos) * c

    L_up = dx / m.cos(con.Angle_up_line)
    L_low = dx / m.cos(con.Angle_low_line)

    I = (
        var.LE_spar_thickness * hLE**3 / 12
        + A_LE * (zc - zLE)**2
    )

    I += (
        var.TE_spar_thickness * hTE**3 / 12
        + A_TE * (zc - zTE)**2
    )

    I += (
        var.upper_skin_thickness * L_up**3
        * m.sin(con.Angle_up_line)**2 / 12
        + var.upper_skin_thickness * L_up * (zc - z_up)**2
    )

    I += (
        var.lower_skin_thickenss * L_low**3
        * m.sin(con.Angle_low_line)**2 / 12
        + var.lower_skin_thickenss * L_low * (zc - z_low)**2
    )

    I += sum(
        I_own + A_s * (zc - z)**2 for z in zs
    )

    z_top = max(con.Spar_LE_up, con.Spar_TE_up) * c
    z_bot = min(con.Spar_LE_low, con.Spar_TE_low) * c

    return I, zc, z_top, z_bot, n_up + n_low


# ---------------------------------------------------------------------
# Design loading
# ---------------------------------------------------------------------

def design_label(d, var):

    skin = f"{var.upper_skin_thickness * 1e3:g} mm skin"

    n_root = (
        var.upper_stringer_counts[0]
        + var.lower_stringer_counts[0]
    )

    n_tip = (
        var.upper_stringer_counts[-1]
        + var.lower_stringer_counts[-1]
    )

    if var.area_stringer <= 0 or n_root + n_tip == 0:
        return f"Design {d} ({skin}, no stringers)"

    return (
        f"Design {d} ({skin}, {n_root}->{n_tip} stringers, "
        f"{var.area_stringer * 1e6:.0f} mm²)"
    )


def load_design(d):

    for name in PROJECT_MODS:
        sys.modules.pop(name, None)

    spec = importlib.util.spec_from_file_location(
        "variables",
        DESIGNS / f"variables_design{d}.py"
    )

    var = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(var)

    sys.modules["variables"] = var

    inertia = importlib.import_module("Intertia")

    return var, inertia


def read_M(path):

    data = np.loadtxt(path, delimiter=",", skiprows=1)

    return data[:, 0], data[:, 2]


# ---------------------------------------------------------------------
# Load cases
# ---------------------------------------------------------------------

loads = {
    name: read_M(path)
    for name, path in LOAD_FILES.items()
}


# ---------------------------------------------------------------------
# Tensile strength analysis
# ---------------------------------------------------------------------

rows = []
plot_data = {}
summary = []

for d in (1, 2, 3):

    var, inertia = load_design(d)

    cent = sys.modules["centroid"]
    con = sys.modules["constants2"]
    Chord = sys.modules["Chord"]
    string = sys.modules["Stringer"]

    # Verify section properties against the original Intertia.py.
    # The original implementation treats stringers as point areas.
    ys_code = np.array(cent.y_location_lst)

    I_check = np.array([
        section(y, var, con, Chord, string, l_shape=False)[0]
        for y in ys_code
    ])

    assert np.allclose(
        I_check, inertia.I_xx_lst, rtol=1e-10
    ), f"section() != Intertia.py for design {d}"

    # Add stations just outboard of stringer drop-offs.
    drops = [
        y for y in var.stringer_y_start[1:]
        if section(y - EPS, var, con, Chord, string)[4]
        != section(y, var, con, Chord, string)[4]
    ]

    ys = np.sort(np.concatenate([ys_code, drops]))
    is_drop = np.isin(ys, drops)

    plot_data[d] = {
        "drops": drops,
        "label": design_label(d, var),
        "span": con.Half_span
    }

    for case, (y_load, M_load) in loads.items():

        M = np.interp(ys, y_load, M_load)
        MS = np.full_like(ys, np.inf)

        for i, y in enumerate(ys):

            I, zc, z_top, z_bot, n = section(
                y, var, con, Chord, string
            )

            # Normal stress at the upper and lower extreme fibres.
            sigma_top = M[i] * (z_top - zc) / I
            sigma_bot = M[i] * (z_bot - zc) / I

            # Tensile stress is positive.
            sigma_tens = max(sigma_top, sigma_bot)

            side = (
                "top" if sigma_top >= sigma_bot
                else "bottom"
            )

            # MS is infinite if no tensile stress occurs.
            ms = (
                SIGMA_FAIL / sigma_tens
                if sigma_tens > 0 else np.inf
            )

            MS[i] = ms

            rows.append([
                d,
                case,
                y,
                "yes" if is_drop[i] else "",
                n,
                M[i],
                I,
                zc,
                z_top - zc,
                zc - z_bot,
                side,
                sigma_tens / 1e6,
                ms
            ])

        sides = [r[10] for r in rows[-len(ys):]]

        plot_data[d][case] = (
            ys,
            MS,
            is_drop,
            sides[int(np.argmin(MS))]
        )

        k = int(np.argmin(MS))

        summary.append((
            d,
            case,
            MS[k],
            ys[k],
            "drop-off" if is_drop[k] else ""
        ))


# ---------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------

print(
    f"Tensile failure stress: {SIGMA_FAIL / 1e6:.0f} MPa "
    "(loads are ultimate, SF = 1.75)"
)

print(
    f"\n{'Design':>6} {'Case':>8} {'min MS':>8} "
    f"{'at y [m]':>9}  note"
)

for d, case, ms, y, note in summary:

    flag = "  <-- FAILS (MS < 1)" if ms < 1 else ""

    print(
        f"{d:>6} {case:>8} {ms:8.3f} "
        f"{y:9.3f}  {note}{flag}"
    )


print("\nValues at root and just outboard of each drop-off:")

print(
    f"{'Des':>3} {'Case':>7} {'y [m]':>7} "
    f"{'n_str':>5} {'M [kNm]':>10} {'Ixx [m4]':>10} "
    f"{'dz_top':>7} {'dz_bot':>7} {'side':>6} "
    f"{'sigma [MPa]':>11} {'MS':>7}"
)

for r in rows:

    if r[2] == 0 or r[3] == "yes":

        print(
            f"{r[0]:>3} {r[1]:>7} {r[2]:7.3f} "
            f"{r[4]:5d} {r[5]/1e3:10.1f} "
            f"{r[6]:10.3e} {r[8]:7.4f} "
            f"{r[9]:7.4f} {r[10]:>6} "
            f"{r[11]:11.1f} {r[12]:7.3f}"
        )


# ---------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------

csv_path = HERE / "tensile_MS.csv"

with open(csv_path, "w", encoding="utf-8") as f:

    f.write(
        "design,load_case,y_m,just_outboard_of_dropoff,"
        "n_stringers,M_Nm,Ixx_m4,z_centroid_m,"
        "dz_top_m,dz_bottom_m,tensile_side,"
        "sigma_tens_MPa,MS\n"
    )

    for r in rows:

        f.write(
            ",".join(
                f"{v:.6g}" if isinstance(v, float) else str(v)
                for v in r
            ) + "\n"
        )

print(f"\nSaved {csv_path}")


# ---------------------------------------------------------------------
# Plot output
# ---------------------------------------------------------------------

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4.5),
    sharey=True
)

for ax, d in zip(axes, (1, 2, 3)):

    for case, color in zip(
        loads,
        ("tab:blue", "tab:orange")
    ):

        ys, MS, is_drop, side = plot_data[d][case]

        ax.plot(
            ys, MS,
            "-o",
            ms=3,
            color=color,
            label=f"{case} ({side} skin)"
        )

        ax.plot(
            ys[is_drop],
            MS[is_drop],
            "s",
            ms=6,
            mfc="none",
            color=color
        )

        k = int(np.argmin(MS))

        ax.annotate(
            f"min {MS[k]:.2f}",
            (ys[k], MS[k]),
            textcoords="offset points",
            xytext=(5, 8),
            fontsize=8,
            color=color
        )

    for y_d in plot_data[d]["drops"]:

        ax.axvline(
            y_d,
            color="0.6",
            ls=":",
            lw=1
        )

    ax.axhline(
        1,
        color="r",
        ls="--",
        lw=1.2,
        label="MS = 1"
    )

    ax.set(
        title=plot_data[d]["label"],
        xlabel="Spanwise location y [m]",
        ylim=(0, 10),
        xlim=(0, plot_data[d]["span"])
    )

    ax.grid(alpha=0.3)


axes[0].set_ylabel(
    "Margin of safety, tensile strength [-]"
)

axes[0].legend(
    fontsize=8,
    loc="upper left"
)

fig.suptitle(
    f"WP5.2 tensile strength: MS = sigma_fail / sigma_applied "
    f"(sigma_fail = {SIGMA_FAIL/1e6:.0f} MPa, "
    "ultimate loads SF = 1.75; squares = just outboard of drop-off)",
    fontsize=10
)

fig.tight_layout()

png_path = HERE / "tensile_MS.png"

fig.savefig(
    png_path,
    dpi=200
)

print(f"Saved {png_path}")