"""Ixx distribution along the span for the three WP4 wing box designs.

Runs the existing Intertia.py once per design file in designs/ (without
editing variables.py) and prints Ixx at the 30 stations, plus the values just
before and just after each stringer drop-off station.
Ixx uses equal-leg L-stringers when L_SHAPE = True (own Ixx + centroid offset).
Writes Ixx_designs.csv and Ixx_designs.png next to this script.

Run (from the project root): python WP5/Ixx_designs.py
"""
import sys
import importlib
import importlib.util
import math as m
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Intertia.py imports pyplot; no windows needed

HERE = Path(__file__).resolve().parent                 # WP5
MOI = HERE.parent / "WP4" / "Moment_of_Inertia"        # Intertia.py, centroid.py, ...
DESIGNS = HERE / "designs"                             # WP5/designs/variables_design{1,2,3}.py
sys.path.insert(0, str(MOI))

# Modules that read variables.py and must be reloaded for every design
PROJECT_MODS = ["variables", "Stringer", "centroid", "Intertia", "Chord", "constants2",
                "Vertices_calculator", "Stringer_count", "mass"]

# ---------------- L-stringers (equal legs) ----------------
STRINGER_T = 0.005   # [m] wall thickness of the equal-leg L-stringers (45x45x5 and 30x30x5 mm)
L_SHAPE = True       # True: L-section (own Ixx + centroid offset); False: point areas on the skin (= Intertia.py)


def l_section(A, t=STRINGER_T):
    """Equal-leg L-stringer with area A [m^2] and thickness t [m].

    Leg length from A = 2wt - t^2. Returns d_bar [m], the distance from the skin
    to the L's centroid, and I_own [m^4], its Ixx about its own centroid.
    """
    if A <= 0:
        return 0.0, 0.0
    w = (A + t**2) / (2 * t)
    a1, d1 = w * t, t / 2                 # flange lying on the skin
    a2, d2 = t * (w - t), (w + t) / 2     # leg standing up from the skin
    d_bar = (a1 * d1 + a2 * d2) / (a1 + a2)
    I_own = w * t**3 / 12 + a1 * (d1 - d_bar)**2 + t * (w - t)**3 / 12 + a2 * (d2 - d_bar)**2
    return d_bar, I_own


def ixx_at(y, var, con, Chord, string, l_shape=L_SHAPE):
    """Same formulas as centroid.py + Intertia.py, evaluated at an arbitrary y.

    Used to get Ixx exactly on both sides of a stringer drop-off, which the
    30 evenly spaced stations of centroid.py do not land on.
    Returns (Ixx, total number of stringers).
    """
    c = Chord.get_local_chord(y)
    n_up, n_low = int(string.f_str_count_up(y)), int(string.f_str_count_low(y))
    up, low = string.stringer_coords(n_up, n_low)

    # Spars (vertical) and skins (straight lines between spar ends)
    hLE, hTE = con.Spar_LE_height * c, con.Spar_TE_height * c
    zLE = (con.Spar_LE_up + con.Spar_LE_low) / 2 * c
    zTE = (con.Spar_TE_up + con.Spar_TE_low) / 2 * c
    z_up = (con.Spar_LE_up + con.Spar_TE_up) / 2 * c
    z_low = (con.Spar_LE_low + con.Spar_TE_low) / 2 * c
    A_LE, A_TE = var.LE_spar_thickness * hLE, var.TE_spar_thickness * hTE
    A_up = var.upper_skin_thickness * m.hypot((con.Spar_LE_up - con.Spar_TE_up) * c,
                                              (con.Spar_TE_pos - con.Spar_LE_pos) * c)
    A_low = var.lower_skin_thickenss * m.hypot((con.Spar_LE_low - con.Spar_TE_low) * c,
                                               (con.Spar_TE_pos - con.Spar_LE_pos) * c)
    d_bar, I_own = l_section(var.area_stringer) if l_shape else (0.0, 0.0)
    zs = [p[1] * c - d_bar for p in up] + [p[1] * c + d_bar for p in low]   # L centroid sits inside the skin
    A_s = var.area_stringer

    # Vertical centroid
    zc = (A_LE * zLE + A_TE * zTE + A_up * z_up + A_low * z_low + A_s * sum(zs)) / \
         (A_LE + A_TE + A_up + A_low + A_s * len(zs))

    # Ixx: own term + Steiner term per element (stringers: L-section if l_shape, else point areas)
    dx = (con.Spar_TE_pos - con.Spar_LE_pos) * c
    L_up, L_low = dx / m.cos(con.Angle_up_line), dx / m.cos(con.Angle_low_line)
    I = var.LE_spar_thickness * hLE**3 / 12 + A_LE * (zc - zLE)**2
    I += var.TE_spar_thickness * hTE**3 / 12 + A_TE * (zc - zTE)**2
    I += var.upper_skin_thickness * L_up**3 * m.sin(con.Angle_up_line)**2 / 12 \
        + var.upper_skin_thickness * L_up * (zc - z_up)**2
    I += var.lower_skin_thickenss * L_low**3 * m.sin(con.Angle_low_line)**2 / 12 \
        + var.lower_skin_thickenss * L_low * (zc - z_low)**2
    I += sum(I_own + A_s * (zc - z)**2 for z in zs)
    return I, n_up + n_low


def load_design(d):
    """Import Intertia.py with designs/variables_design{d}.py as 'variables'."""
    for name in PROJECT_MODS:
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("variables", DESIGNS / f"variables_design{d}.py")
    var = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(var)
    sys.modules["variables"] = var
    inertia = importlib.import_module("Intertia")
    return var, inertia


results = {}
dense = {}
labels = {}
for d in (1, 2, 3):
    var, inertia = load_design(d)
    cent = sys.modules["centroid"]
    con, Chord, string = sys.modules["constants2"], sys.modules["Chord"], sys.modules["Stringer"]

    ys = np.array(cent.y_location_lst)
    code_I = np.array(inertia.I_xx_lst)

    # Check that ixx_at reproduces Intertia.py exactly at its own stations. Intertia.py uses
    # point-area stringers, so the check runs with l_shape=False; the reported Ixx uses L_SHAPE,
    # so it is intentionally a bit lower than Intertia.py when L_SHAPE = True.
    mine = np.array([ixx_at(y, var, con, Chord, string, l_shape=False)[0] for y in ys])
    assert np.allclose(code_I, mine, rtol=1e-10), f"ixx_at does not match Intertia.py for design {d}"
    code_I = np.array([ixx_at(y, var, con, Chord, string)[0] for y in ys])   # L-section if L_SHAPE

    n_root = var.upper_stringer_counts[0] + var.lower_stringer_counts[0]
    n_tip = var.upper_stringer_counts[-1] + var.lower_stringer_counts[-1]
    labels[d] = (f"Design {d} ({var.upper_skin_thickness * 1e3:g} mm skin, no stringers)"
                 if var.area_stringer <= 0 or n_root + n_tip == 0 else
                 f"Design {d} ({var.upper_skin_thickness * 1e3:g} mm skin, {n_root}→{n_tip} str, "
                 f"{var.area_stringer * 1e6:.0f} mm²)")

    print(f"\n===== Design {d} =====  (ixx_at matches Intertia.py at all {len(ys)} stations)")
    print(f"{'y [m]':>8} {'c [m]':>7} {'n_str':>6} {'Ixx [m^4]':>12}")
    for y, I in zip(ys, code_I):
        n = ixx_at(y, var, con, Chord, string)[1]
        print(f"{y:8.3f} {Chord.get_local_chord(y):7.3f} {n:6d} {I:12.4e}")

    print("Steps at stringer drop-off stations:")
    for y_step in var.stringer_y_start[1:]:
        Ib, nb = ixx_at(y_step - 1e-9, var, con, Chord, string)
        Ia, na = ixx_at(y_step, var, con, Chord, string)
        print(f"  y = {y_step:4.1f} m: before {Ib:.4e} ({nb} str) -> after {Ia:.4e} ({na} str)"
              f"  [{100 * (Ia / Ib - 1):+.1f}%]")
    results[d] = (ys, code_I)

    # Dense curve with exact steps for the plot (points on both sides of each drop-off)
    y_dense = np.linspace(0, con.Half_span, 1500)
    y_steps = np.array(var.stringer_y_start[1:], dtype=float)
    y_dense = np.sort(np.concatenate([y_dense, y_steps - 1e-9, y_steps]))
    dense[d] = (y_dense, np.array([ixx_at(y, var, con, Chord, string)[0] for y in y_dense]), y_steps)

out = HERE / "Ixx_designs.csv"
np.savetxt(out, np.column_stack([results[1][0]] + [results[d][1] for d in (1, 2, 3)]),
           delimiter=",", header="y_m,Ixx_design1_m4,Ixx_design2_m4,Ixx_design3_m4", comments="")
print(f"\nSaved {out}")

# ---------------- Plot ----------------
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 4.5))
for d in (1, 2, 3):
    y_dense, I_dense, _ = dense[d]
    line, = ax.plot(y_dense, I_dense, lw=1.8, label=f"{labels[d]} — root {I_dense[0]:.2e} m⁴")
    ax.plot(*results[d], "o", ms=3, color=line.get_color())   # the 30 stations of Intertia.py
for y_step in sorted({y for d in (1, 2, 3) for y in dense[d][2]}):
    ax.axvline(y_step, color="0.6", ls=":", lw=1)
ax.set(xlabel="Spanwise location y [m]", ylabel=r"Second moment of area $I_{xx}$ [m$^4$]",
       yscale="log", xlim=(0, dense[1][0][-1]),
       title=r"Spanwise $I_{xx}$ of the three wing box designs")
ax.grid(which="both", alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
ax.text(0.99, 0.97, "dots: 30 stations of Intertia.py\ndotted lines: stringer drop-offs\n" + ("stringers: equal-leg L-sections" if L_SHAPE else "stringers: point areas"),
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color="0.35")
fig.tight_layout()
png = HERE / "Ixx_designs.png"
fig.savefig(png, dpi=200)
print(f"Saved {png}")
