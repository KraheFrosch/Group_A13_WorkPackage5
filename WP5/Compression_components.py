"""WP5.1 - Compressive strength failure per wing box component.

For each of the three designs in designs/ and both critical load cases
(n = 2.5 and n = -1), the bending stress

    sigma(y) = M(y) * (z - z_c) / Ixx(y)

is evaluated at the most compressed fibre of every component:

    upper / lower skin       highest / lowest spar corner of that skin
    front / rear spar        top or bottom end of that spar web
    upper / lower stringers  outer face of the L flange on the skin, at the
                             stringer closest to the corner

All components are AL2024-T81, so MS = sigma_fail / |sigma_applied| with
sigma_fail = 450 MPa. M from WP4 is already ultimate (SF = 1.75), so MS >= 1
is the requirement. Ixx and z_c use equal-leg L-stringers (own Ixx + centroid
offset), the same model as Compression.py and Ixx_designs.py.

Bays (WP5.1, footnote 3): the ribs split the half wing into bays. Within each
bay the stress is evaluated on a fine spanwise grid (every DY m, plus the rib
stations and a point just outboard of each stringer drop-off), and the smallest
MS in the bay is reported for that bay: per component, and over all components
(the "bay MS"). Rib positions: rib_y_locations in the design file if it defines
one, otherwise WP5/variables.py (the same ribs as Skin_buckling.py).

Needs (same folder layout as Compression.py):
    WP5/designs/variables_design{1,2,3}.py
    WP5/constants_wingbox.py
    WP4/loads_n=2.5.csv, WP4/loads_n=-1.csv
    WP4/Moment_of_Inertia/ (Intertia.py, centroid.py, Stringer.py, Chord.py, constants2.py)

Outputs (next to this script):
    compressive_MS_components.csv   every station, every component
    compressive_MS_bays.csv         per bay: min MS per component, bay MS, critical component
    compressive_MS_components.png   per-bay MS of each component (2 x 3 plot)
    compressive_MS_bays.png         per-bay MS of the bay (all designs, both load cases)
Run (from the project root): python WP5/Compression_components.py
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
sys.path.insert(0, str(MOI))
sys.path.insert(1, str(HERE.parent))

from WP5 import constants_wingbox as con_wb         # noqa: E402
from WP5 import variables as var_wp5                # default rib positions

# ---------------- Inputs ----------------
SIGMA_FAIL = con_wb.sigma_y_comp   # [Pa] compressive failure stress AL2024-T81 (450 MPa)
LOAD_FILES = {"n = 2.5": WP4 / "loads_n=2.5.csv",
              "n = -1": WP4 / "loads_n=-1.csv"}
EPS = 1e-9           # [m] offset used to sit just outboard of a drop-off
DY = 0.01            # [m] spanwise step of the evaluation grid inside each bay
STRINGER_T = 0.005   # [m] wall thickness of the equal-leg L-stringers
COMPONENTS = ["upper skin", "lower skin", "front spar", "rear spar",
              "upper stringers", "lower stringers"]

PROJECT_MODS = ["variables", "Stringer", "centroid", "Intertia", "Chord", "constants2",
                "Vertices_calculator", "Stringer_count", "mass"]


def l_section(A, t=STRINGER_T):
    """Equal-leg L-stringer of area A: (d_bar skin -> centroid [m], own Ixx [m^4])."""
    if A <= 0:
        return 0.0, 0.0
    w = (A + t**2) / (2 * t)              # leg length from A = 2wt - t^2
    a1, d1 = w * t, t / 2                 # flange lying on the skin
    a2, d2 = t * (w - t), (w + t) / 2     # leg standing up from the skin
    d_bar = (a1 * d1 + a2 * d2) / (a1 + a2)
    I_own = w * t**3 / 12 + a1 * (d1 - d_bar)**2 + t * (w - t)**3 / 12 + a2 * (d2 - d_bar)**2
    return d_bar, I_own


def section(y, var, con, Chord, string, l_shape=True):
    """Ixx [m^4], z_c [m] and number of stringers at y (same formulas as Intertia.py)."""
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
    zs = [p[1] * c - d_bar for p in up] + [p[1] * c + d_bar for p in low]   # L centroid inside the skin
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
    return I, zc, n_up + n_low


def component_fibres(y, con, Chord, string):
    """{component: (z_max, z_min)} [m] of its extreme fibres at y (None if absent)."""
    c = Chord.get_local_chord(y)
    up, low = string.stringer_coords(int(string.f_str_count_up(y)), int(string.f_str_count_low(y)))
    z_up = [p[1] * c for p in up]
    z_low = [p[1] * c for p in low]
    return {
        "upper skin": (max(con.Spar_LE_up, con.Spar_TE_up) * c, min(con.Spar_LE_up, con.Spar_TE_up) * c),
        "lower skin": (max(con.Spar_LE_low, con.Spar_TE_low) * c, min(con.Spar_LE_low, con.Spar_TE_low) * c),
        "front spar": (con.Spar_LE_up * c, con.Spar_LE_low * c),
        "rear spar": (con.Spar_TE_up * c, con.Spar_TE_low * c),
        "upper stringers": (max(z_up), min(z_up)) if z_up else None,
        "lower stringers": (max(z_low), min(z_low)) if z_low else None,
    }


def design_label(d, var):
    """Plot label built from the design file."""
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

rows = []        # CSV rows
plot = {}        # (design, case) -> {component: (ys, MS)}
summary = []     # (design, case, component, min MS, y)
info = {}        # design -> (label, drop-off stations, half span, ribs)
bays = {}        # (design, case, component, bay) -> (min MS in bay, y where it occurs)
for d in (1, 2, 3):
    var, inertia = load_design(d)
    cent = sys.modules["centroid"]
    con, Chord, string = sys.modules["constants2"], sys.modules["Chord"], sys.modules["Stringer"]

    # The replica must reproduce Intertia.py (point-area stringers) at its own stations
    ys_code = np.array(cent.y_location_lst)
    I_check = np.array([section(y, var, con, Chord, string, l_shape=False)[0] for y in ys_code])
    assert np.allclose(I_check, inertia.I_xx_lst, rtol=1e-10), f"section() != Intertia.py for design {d}"

    drops = [y for y in var.stringer_y_start[1:]
             if section(y - EPS, var, con, Chord, string)[2] != section(y, var, con, Chord, string)[2]]
    ribs = np.asarray(getattr(var, "rib_y_locations", var_wp5.rib_y_locations), dtype=float)
    assert ribs[0] <= 0 and ribs[-1] >= con.Half_span - 1e-6, f"ribs must span the half wing (design {d})"
    ys = np.unique(np.concatenate([np.arange(0.0, con.Half_span, DY), [con.Half_span],
                                   ribs, drops, ys_code]))
    ys = ys[(ys >= 0) & (ys <= con.Half_span)]
    info[d] = (design_label(d, var), drops, con.Half_span, ribs)

    secs = [section(y, var, con, Chord, string) for y in ys]
    fibres = [component_fibres(y, con, Chord, string) for y in ys]
    for case, (y_load, M_load) in loads.items():
        M = np.interp(ys, y_load, M_load)
        plot[(d, case)] = {}
        for comp in COMPONENTS:
            MS = np.full(len(ys), np.nan)
            for i, y in enumerate(ys):
                if fibres[i][comp] is None:
                    continue                          # no stringers at this station
                I, zc = secs[i][0], secs[i][1]
                s_comp = min(M[i] * (z - zc) / I for z in fibres[i][comp])   # most compressive
                MS[i] = SIGMA_FAIL / -s_comp if s_comp < 0 else np.inf
                rows.append([d, case, comp, y, M[i], I, zc, s_comp / 1e6, MS[i]])
            plot[(d, case)][comp] = (ys, MS)
            # Most critical location in each bay [rib_k, rib_k+1): a rib station belongs to the
            # bay outboard of it, the tip station to the last bay.
            bay_of = np.clip(np.searchsorted(ribs, ys, side="right") - 1, 0, len(ribs) - 2)
            for k in range(len(ribs) - 1):
                sel = (bay_of == k) & np.isfinite(MS)
                if np.any(sel):
                    j = np.flatnonzero(sel)[np.argmin(MS[sel])]
                    bays[(d, case, comp, k)] = (MS[j], ys[j])
            if not np.all(np.isnan(MS)):
                k = int(np.nanargmin(MS))
                summary.append((d, case, comp, MS[k], ys[k]))

# ---------------- Output: table ----------------
print(f"Compressive strength per component  (sigma_fail = {SIGMA_FAIL/1e6:.0f} MPa, "
      "ultimate loads SF = 1.75, L-stringers)")
print(f"\n{'Des':>3} {'Case':>7}  {'component':<16} {'min MS':>8} {'at y [m]':>9}")
for d, case, comp, ms, y in summary:
    if np.isfinite(ms):
        flag = "  <-- FAILS (MS < 1)" if ms < 1 else ""
        print(f"{d:>3} {case:>7}  {comp:<16} {ms:8.3f} {y:9.3f}{flag}")
    else:
        print(f"{d:>3} {case:>7}  {comp:<16} {'tension':>8}")

csv_path = HERE / "compressive_MS_components.csv"
with open(csv_path, "w", encoding="utf-8") as f:
    f.write("design,load_case,component,y_m,M_Nm,Ixx_m4,z_centroid_m,sigma_comp_MPa,MS\n")
    for r in rows:
        f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")
print(f"\nSaved {csv_path}")

# ---------------- Output: per bay ----------------
bay_rows = []
bay_ms = {}      # (design, case) -> array of bay MS (min over components)
for d in (1, 2, 3):
    ribs = info[d][3]
    for case in loads:
        ms_bay = np.full(len(ribs) - 1, np.inf)
        for k in range(len(ribs) - 1):
            per = {c: bays[(d, case, c, k)] for c in COMPONENTS if (d, case, c, k) in bays}
            crit = min(per, key=lambda c: per[c][0]) if per else ""
            if crit:
                ms_bay[k] = per[crit][0]
            bay_rows.append([d, case, k + 1, ribs[k], ribs[k + 1]]
                            + [per[c][0] if c in per else float("nan") for c in COMPONENTS]
                            + [ms_bay[k], crit, per[crit][1] if crit else float("nan")])
        bay_ms[(d, case)] = ms_bay

bay_csv = HERE / "compressive_MS_bays.csv"
with open(bay_csv, "w", encoding="utf-8") as f:
    f.write("design,load_case,bay,y_inboard_rib_m,y_outboard_rib_m,"
            + ",".join("MS_" + c.replace(" ", "_") for c in COMPONENTS)
            + ",MS_bay,critical_component,y_critical_m\n")
    for r in bay_rows:
        f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")
print(f"Saved {bay_csv}")

print("\nBay MS (lowest MS over all compressed components in the bay)")
for d in (1, 2, 3):
    ribs = info[d][3]
    for case in loads:
        ms_bay = bay_ms[(d, case)]
        k = int(np.argmin(ms_bay))
        n_fail = int(np.sum(ms_bay < 1))
        status = f"FAILS in {n_fail} of {len(ms_bay)} bays" if n_fail else "passes in every bay"
        print(f"  Design {d}, {case:>7}: critical bay {k + 1} ({ribs[k]:.2f}-{ribs[k + 1]:.2f} m), "
              f"MS = {ms_bay[k]:.3f} -> {status}")

# ---------------- Output: plot ----------------
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
colors = dict(zip(COMPONENTS, plt.get_cmap("tab10").colors))
styles = {"upper skin": "-", "lower skin": "-", "front spar": "--", "rear spar": "--",
          "upper stringers": ":", "lower stringers": ":"}
for row, case in enumerate(loads):
    for col, d in enumerate((1, 2, 3)):
        ax = axes[row, col]
        label, drops, span, ribs = info[d]
        for comp in COMPONENTS:
            ms_b = np.array([bays[(d, case, comp, k)][0] if (d, case, comp, k) in bays else np.nan
                             for k in range(len(ribs) - 1)])
            if np.all(~np.isfinite(ms_b)):
                continue                              # absent or fully in tension
            ax.stairs(np.where(np.isfinite(ms_b), ms_b, np.nan), ribs, baseline=None, ls=styles[comp], lw=1.6,
                      color=colors[comp], label=comp)
        for y_d in drops:
            ax.axvline(y_d, color="0.6", ls=":", lw=1)
        ax.axhline(1, color="r", ls="--", lw=1.2)
        ax.set(ylim=(0, 6), xlim=(0, span))
        ax.grid(alpha=0.3)
        if row == 0:
            ax.set_title(label, fontsize=10)
        if row == 1:
            ax.set_xlabel("Spanwise location y [m]")
        if col == 0:
            ax.set_ylabel(f"{case}\nMS compressive strength [-]")
        ax.legend(fontsize=7, loc="upper left")
fig.suptitle(f"Compressive strength per component, lowest MS in each bay (σ_fail = {SIGMA_FAIL/1e6:.0f} MPa, "
             "ultimate loads); components in tension are not shown", fontsize=10)
fig.tight_layout()
png_path = HERE / "compressive_MS_components.png"
fig.savefig(png_path, dpi=200)
print(f"Saved {png_path}")

# ---------------- Output: bay MS plot (for the report) ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, case in zip(axes, loads):
    for d, ls in zip((1, 2, 3), ("-", "--", "-.")):
        label, drops, span, ribs = info[d]
        ax.stairs(bay_ms[(d, case)], ribs, baseline=None, ls=ls, lw=1.8, label=label)
    for y_r in info[1][3]:
        ax.axvline(y_r, color="0.85", lw=0.6, zorder=0)
    ax.axhline(1, color="r", ls="--", lw=1.2, label="MS = 1")
    ax.set(ylim=(0, 6), xlim=(0, info[1][2]), xlabel="Spanwise location y [m]",
           title=f"{case}: lowest compressive-strength MS per bay")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("Margin of safety [-]")
fig.tight_layout()
png_path = HERE / "compressive_MS_bays.png"
fig.savefig(png_path, dpi=200)
print(f"Saved {png_path}")
