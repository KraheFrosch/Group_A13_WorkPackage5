"""WP5.1 - Compressive strength check of the three wing box designs.

For every design in designs/ and both critical load cases (n = 2.5, n = -1):

    sigma(y) = M(y) * (z - z_c) / Ixx(y)

evaluated at the top-most and bottom-most fibre of the box. z_top and z_bot are
the highest and lowest spar ends, computed from the spar positions in
constants2.py (section()). The centroid z_c is computed per station, so
dz_top = z_top - z_c and dz_bot = z_c - z_bot are not equal.
Ixx uses equal-leg L-stringers when L_SHAPE = True (own Ixx + centroid offset).

Sign convention (report, Sec. 2.2): M < 0 is upward bending (n = 2.5), which
puts the top skin in compression; with sigma = M (z - z_c) / Ixx a negative
sigma is compression. The compressed side is therefore picked automatically:
top for n = 2.5, bottom for n = -1.

Margin of safety (WP5 reader): MS = sigma_failure / |sigma_applied|.
M from WP4 is already ultimate (SF = 1.75), so no extra factor is applied.

Stations: the 30 stations of centroid.py, plus a point just outboard of each
stringer drop-off in stringer_y_start (where Ixx steps down).

Outputs (next to this script): compressive_MS.csv, compressive_MS.png
Run (from the project root): python WP5/Compression.py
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

HERE = Path(__file__).resolve().parent              # WP5
WP4 = HERE.parent / "WP4"                           # load CSVs live here
MOI = WP4 / "Moment_of_Inertia"                     # Intertia.py, centroid.py, ...
DESIGNS = HERE / "designs"                          # WP5/designs/variables_design{1,2,3}.py
ROOT = WP4
sys.path.insert(0, str(MOI))
sys.path.insert(1, str(HERE.parent))

from WP5 import constants_wingbox as con_wb         # noqa: E402

# ---------------- Inputs ----------------
SIGMA_FAIL = con_wb.sigma_y_comp   # [Pa] compressive failure stress AL2024-T81 (450 MPa)
LOAD_FILES = {"n = 2.5": ROOT / "loads_n=2.5.csv",
              "n = -1": ROOT / "loads_n=-1.csv"}
EPS = 1e-9           # [m] offset used to sit just outboard of a drop-off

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


def section(y, var, con, Chord, string, l_shape=L_SHAPE):
    """Same formulas as centroid.py + Intertia.py at an arbitrary y.

    Returns Ixx [m^4], z_c [m], z_top [m], z_bot [m], number of stringers.
    """
    c = Chord.get_local_chord(y)
    n_up, n_low = int(string.f_str_count_up(y)), int(string.f_str_count_low(y))
    up, low = string.stringer_coords(n_up, n_low)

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

    zc = (A_LE * zLE + A_TE * zTE + A_up * z_up + A_low * z_low + A_s * sum(zs)) / \
         (A_LE + A_TE + A_up + A_low + A_s * len(zs))

    dx = (con.Spar_TE_pos - con.Spar_LE_pos) * c
    L_up, L_low = dx / m.cos(con.Angle_up_line), dx / m.cos(con.Angle_low_line)
    I = var.LE_spar_thickness * hLE**3 / 12 + A_LE * (zc - zLE)**2
    I += var.TE_spar_thickness * hTE**3 / 12 + A_TE * (zc - zTE)**2
    I += var.upper_skin_thickness * L_up**3 * m.sin(con.Angle_up_line)**2 / 12 \
        + var.upper_skin_thickness * L_up * (zc - z_up)**2
    I += var.lower_skin_thickenss * L_low**3 * m.sin(con.Angle_low_line)**2 / 12 \
        + var.lower_skin_thickenss * L_low * (zc - z_low)**2
    I += sum(I_own + A_s * (zc - z)**2 for z in zs)

    # Extreme fibres: highest and lowest point of the trapezoidal box (spar ends)
    z_top = max(con.Spar_LE_up, con.Spar_TE_up) * c
    z_bot = min(con.Spar_LE_low, con.Spar_TE_low) * c
    return I, zc, z_top, z_bot, n_up + n_low


def design_label(d, var):
    """Short plot label built from the design file, e.g. 'Design 2 (3 mm skin, 50→6 stringers, 425 mm²)'."""
    skin = f"{var.upper_skin_thickness * 1e3:g} mm skin"
    n_root = var.upper_stringer_counts[0] + var.lower_stringer_counts[0]
    n_tip = var.upper_stringer_counts[-1] + var.lower_stringer_counts[-1]
    if var.area_stringer <= 0 or n_root + n_tip == 0:
        return f"Design {d} ({skin}, no stringers)"
    return f"Design {d} ({skin}, {n_root}→{n_tip} stringers, {var.area_stringer * 1e6:.0f} mm²)"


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


def read_M(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 2]          # y, M  (ultimate, SF = 1.75)


loads = {name: read_M(p) for name, p in LOAD_FILES.items()}

rows = []          # for CSV
plot_data = {}     # design -> case -> (y, MS)
summary = []

for d in (1, 2, 3):
    var, inertia = load_design(d)
    cent = sys.modules["centroid"]
    con, Chord, string = sys.modules["constants2"], sys.modules["Chord"], sys.modules["Stringer"]

    # Check the replica against Intertia.py at its own stations. Intertia.py uses point-area
    # stringers, so the check runs with l_shape=False; the results below use L_SHAPE, so the
    # Ixx reported here is intentionally a bit lower than Intertia.py when L_SHAPE = True.
    ys_code = np.array(cent.y_location_lst)
    I_check = np.array([section(y, var, con, Chord, string, l_shape=False)[0] for y in ys_code])
    assert np.allclose(I_check, inertia.I_xx_lst, rtol=1e-10), f"section() != Intertia.py for design {d}"

    # 30 stations + just outboard of each drop-off (only where the count actually changes)
    drops = [y for y in var.stringer_y_start[1:]
             if section(y - EPS, var, con, Chord, string)[4] != section(y, var, con, Chord, string)[4]]
    ys = np.sort(np.concatenate([ys_code, drops]))
    is_drop = np.isin(ys, drops)

    plot_data[d] = {"drops": drops, "label": design_label(d, var), "span": con.Half_span}
    for case, (y_load, M_load) in loads.items():
        M = np.interp(ys, y_load, M_load)
        MS = np.full_like(ys, np.inf)
        for i, y in enumerate(ys):
            I, zc, z_top, z_bot, n = section(y, var, con, Chord, string)
            s_top = M[i] * (z_top - zc) / I
            s_bot = M[i] * (z_bot - zc) / I
            s_comp = min(s_top, s_bot)          # most compressive (negative) fibre stress
            side = "top" if s_top <= s_bot else "bottom"
            ms = SIGMA_FAIL / -s_comp if s_comp < 0 else np.inf
            MS[i] = ms
            rows.append([d, case, y, "yes" if is_drop[i] else "", n, M[i], I, zc,
                         z_top - zc, zc - z_bot, side, s_comp / 1e6, ms])
        sides = [r[10] for r in rows[-len(ys):]]
        plot_data[d][case] = (ys, MS, is_drop, sides[int(np.argmin(MS))])
        k = int(np.argmin(MS))
        summary.append((d, case, MS[k], ys[k], "drop-off" if is_drop[k] else ""))

# ---------------- Output: table ----------------
print(f"Compressive failure stress: {SIGMA_FAIL/1e6:.0f} MPa   (loads are ultimate, SF = 1.75)")
print(f"\n{'Design':>6} {'Case':>8} {'min MS':>8} {'at y [m]':>9}  note")
for d, case, ms, y, note in summary:
    flag = "  <-- FAILS (MS < 1)" if ms < 1 else ""
    print(f"{d:>6} {case:>8} {ms:8.3f} {y:9.3f}  {note}{flag}")

print("\nValues at root and just outboard of each drop-off:")
print(f"{'Des':>3} {'Case':>7} {'y [m]':>7} {'n_str':>5} {'M [kNm]':>10} {'Ixx [m4]':>10} "
      f"{'dz_top':>7} {'dz_bot':>7} {'side':>6} {'sigma [MPa]':>11} {'MS':>7}")
for r in rows:
    if r[2] == 0 or r[3] == "yes":
        print(f"{r[0]:>3} {r[1]:>7} {r[2]:7.3f} {r[4]:5d} {r[5]/1e3:10.1f} {r[6]:10.3e} "
              f"{r[8]:7.4f} {r[9]:7.4f} {r[10]:>6} {r[11]:11.1f} {r[12]:7.3f}")

csv_path = HERE / "compressive_MS.csv"
with open(csv_path, "w", encoding="utf-8") as f:
    f.write("design,load_case,y_m,just_outboard_of_dropoff,n_stringers,M_Nm,Ixx_m4,z_centroid_m,"
            "dz_top_m,dz_bottom_m,compressed_side,sigma_comp_MPa,MS\n")
    for r in rows:
        f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")
print(f"\nSaved {csv_path}")

# ---------------- Output: plot ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
for ax, d in zip(axes, (1, 2, 3)):
    for case, color in zip(loads, ("tab:blue", "tab:orange")):
        ys, MS, is_drop, side = plot_data[d][case]
        ax.plot(ys, MS, "-o", ms=3, color=color, label=f"{case} ({side} skin)")
        ax.plot(ys[is_drop], MS[is_drop], "s", ms=6, mfc="none", color=color)
        k = int(np.argmin(MS))
        ax.annotate(f"min {MS[k]:.2f}", (ys[k], MS[k]), textcoords="offset points",
                    xytext=(5, 8), fontsize=8, color=color)
    for y_d in plot_data[d]["drops"]:
        ax.axvline(y_d, color="0.6", ls=":", lw=1)
    ax.axhline(1, color="r", ls="--", lw=1.2, label="MS = 1")
    ax.set(title=plot_data[d]["label"], xlabel="Spanwise location y [m]", ylim=(0, 10),
           xlim=(0, plot_data[d]["span"]))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Margin of safety, compressive strength [-]")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle(f"WP5.1 compressive strength: MS = σ_fail / σ_applied  (σ_fail = {SIGMA_FAIL/1e6:.0f} MPa, "
             "ultimate loads SF = 1.75; squares = just outboard of drop-off)", fontsize=10)
fig.tight_layout()
png_path = HERE / "compressive_MS.png"
fig.savefig(png_path, dpi=200)
print(f"Saved {png_path}")
