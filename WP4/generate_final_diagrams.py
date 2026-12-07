
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

ROOT_DIR = Path(__file__).resolve().parent
FORCE_DIR = ROOT_DIR / "Force_distribution"
MOI_DIR = ROOT_DIR / "Moment_of_Inertia"

for _p in (ROOT_DIR, FORCE_DIR, MOI_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import constants as const  # noqa: E402
import Chord  # noqa: E402
import Stringer as string  # noqa: E402
import constants2 as con  # noqa: E402
from deflection import bending_deflection, twist  # noqa: E402
from generate_graphs import (  # noqa: E402
    CASE_COLORS,
    CONTRIB_COLORS,
    DEFAULT_DPI,
    DEFAULT_SAFETY_FACTOR,
    compute_load_case_breakdown,
    save_figure,
    setup_style,
)

DEFAULT_FINAL_DIR = ROOT_DIR / "final_diagrams"

# ---------------------------------------------------------------------------
# Preliminary Wing Box Designs (Report Section 4.4, Tables 4.2 - 4.9)
# ---------------------------------------------------------------------------
DESIGNS: list[dict[str, Any]] = [
    {
        "id": "Design 1",
        "name": "Design 1: Thick skin, no stringers",
        "short": "Design 1 (Thick skin, 0 str)",
        "color": "#00529B",
        "t_le": 0.003,
        "t_te": 0.003,
        "t_u": 0.008,
        "t_l": 0.008,
        "a_s": 0.0,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [0, 0, 0, 0],
        "n_low": [0, 0, 0, 0],
    },
    {
        "id": "Design 2",
        "name": "Design 2: Fewer, thicker stringers",
        "short": "Design 2 (25->3 str, 425 mm²)",
        "color": "#EF6C00",
        "t_le": 0.003,
        "t_te": 0.003,
        "t_u": 0.003,
        "t_l": 0.003,
        "a_s": 0.000425,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [25, 18, 9, 3],
        "n_low": [25, 18, 9, 3],
    },
    {
        "id": "Design 3",
        "name": "Design 3: Many thin stringers",
        "short": "Design 3 (50->10 str, 275 mm²)",
        "color": "#2E7D32",
        "t_le": 0.003,
        "t_te": 0.003,
        "t_u": 0.002,
        "t_l": 0.002,
        "a_s": 0.000275,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [50, 30, 17, 10],
        "n_low": [50, 30, 17, 10],
    },
]


def _add_engine_marker(ax: plt.Axes, zero_line: bool = True, include_label: bool = True) -> None:
    if zero_line:
        ax.axhline(0.0, color="#444444", linewidth=0.8, zorder=1)
    lbl = f"Engine (y = {const.y_engine:.2f} m)" if include_label else None
    ax.axvline(const.y_engine, color="#666666", linestyle=":", linewidth=1.15, zorder=1, label=lbl)


def evaluate_wingbox_design(design: dict[str, Any], y_grid: np.ndarray) -> dict[str, Any]:
    """Compute spanwise I_xx, J, centroid, and half-wing mass for a wing box design."""
    y = np.asarray(y_grid, dtype=float)
    y_start = np.asarray(design["y_start"], dtype=float)
    n_up_sec = np.asarray(design["n_up"], dtype=int)
    n_low_sec = np.asarray(design["n_low"], dtype=int)

    t_le = design["t_le"]
    t_te = design["t_te"]
    t_u = design["t_u"]
    t_l = design["t_l"]
    a_s = design["a_s"]

    c = np.array([Chord.get_local_chord(float(yi)) for yi in y])
    sec = np.searchsorted(y_start, y, side="right") - 1
    n_up_arr = n_up_sec[sec]
    n_low_arr = n_low_sec[sec]

    # Cache stringer z/c arrays for all unique counts present in this design
    unique_counts = set(n_up_sec.tolist()) | set(n_low_sec.tolist())
    str_z_up = {
        k: np.array([p[1] for p in string.stringer_coords(k, 0)[0]], dtype=float)
        for k in unique_counts
    }
    str_z_low = {
        k: np.array([p[1] for p in string.stringer_coords(0, k)[1]], dtype=float)
        for k in unique_counts
    }

    h_le = con.Spar_LE_height * c
    h_te = con.Spar_TE_height * c
    dx = (con.Spar_TE_pos - con.Spar_LE_pos) * c
    L_u = dx / np.cos(con.Angle_up_line)
    L_l = dx / np.cos(con.Angle_low_line)

    A_le = t_le * h_le
    A_te = t_te * h_te
    A_u = t_u * L_u
    A_l = t_l * L_l

    z_le = 0.5 * (con.Spar_LE_up + con.Spar_LE_low) * c
    z_te = 0.5 * (con.Spar_TE_up + con.Spar_TE_low) * c
    z_u = 0.5 * (con.Spar_LE_up + con.Spar_TE_up) * c
    z_l = 0.5 * (con.Spar_LE_low + con.Spar_TE_low) * c

    x_le = con.Spar_LE_pos * c
    x_te = con.Spar_TE_pos * c
    x_u = 0.5 * (con.Spar_LE_pos + con.Spar_TE_pos) * c
    x_l = x_u

    A_tot = A_le + A_te + A_u + A_l + (n_up_arr + n_low_arr) * a_s
    x_c = np.zeros_like(y)
    z_c = np.zeros_like(y)
    I_xx = np.zeros_like(y)

    for i, yi in enumerate(y):
        nu = int(n_up_arr[i])
        nl = int(n_low_arr[i])
        ci = c[i]

        coords_up, coords_low = string.stringer_coords(nu, nl)
        sum_xz_x = sum(p[0] * ci for p in coords_up) + sum(p[0] * ci for p in coords_low)
        sum_z_c = str_z_up[nu].sum() + str_z_low[nl].sum()

        xci = (A_le[i] * x_le[i] + A_te[i] * x_te[i] + A_u[i] * x_u[i] + A_l[i] * x_l[i] + a_s * sum_xz_x) / A_tot[i]
        zci = (A_le[i] * z_le[i] + A_te[i] * z_te[i] + A_u[i] * z_u[i] + A_l[i] * z_l[i] + a_s * ci * sum_z_c) / A_tot[i]
        x_c[i] = xci
        z_c[i] = zci

        i_str = 0.0
        if a_s > 0.0:
            if nu > 0:
                i_str += a_s * np.sum((zci - str_z_up[nu] * ci) ** 2)
            if nl > 0:
                i_str += a_s * np.sum((zci - str_z_low[nl] * ci) ** 2)

        I_xx[i] = (
            t_le * h_le[i] ** 3 / 12.0 + A_le[i] * (zci - z_le[i]) ** 2
            + t_te * h_te[i] ** 3 / 12.0 + A_te[i] * (zci - z_te[i]) ** 2
            + t_u * L_u[i] ** 3 * np.sin(con.Angle_up_line) ** 2 / 12.0 + A_u[i] * (zci - z_u[i]) ** 2
            + t_l * L_l[i] ** 3 * np.sin(con.Angle_low_line) ** 2 / 12.0 + A_l[i] * (zci - z_l[i]) ** 2
            + i_str
        )

    J = 4.0 * (0.5 * (h_le + h_te) * dx) ** 2 / (h_le / t_le + h_te / t_te + L_u / t_u + L_l / t_l)

    # Half-wing mass on N=2000 grid (consistent with Moment_of_Inertia/mass.py & opt.py)
    y_m = np.linspace(0.0, con.Half_span, 2000)
    c_m = con.C_r - (con.C_r - con.C_t) * (y_m / con.Half_span)
    sec_m = np.searchsorted(y_start, y_m, side="right") - 1
    n_tot_m = n_up_sec[sec_m] + n_low_sec[sec_m]
    masses = {
        "Front spar": float(con.rho * trapezoid(t_le * con.Spar_LE_height * c_m, y_m)),
        "Rear spar": float(con.rho * trapezoid(t_te * con.Spar_TE_height * c_m, y_m)),
        "Upper skin": float(con.rho * trapezoid(t_u * con.Skin_Up_length * c_m, y_m)),
        "Lower skin": float(con.rho * trapezoid(t_l * con.Skin_Low_length * c_m, y_m)),
        "Stringers": float(con.rho * trapezoid(n_tot_m * a_s, y_m)),
    }
    masses["Total"] = sum(masses.values())

    return {
        "y": y,
        "chord": c,
        "x_c": x_c,
        "z_c": z_c,
        "I_xx": I_xx,
        "J": J,
        "masses": masses,
    }


def compute_design_responses(
    design: dict[str, Any],
    case_pos: dict[str, Any],
    case_neg: dict[str, Any],
    y_defl: np.ndarray,
) -> dict[str, Any]:
    """Compute bending deflection and twist on y_defl for n = +2.5 and n = -1.0."""
    props = evaluate_wingbox_design(design, y_defl)
    out: dict[str, Any] = {"props": props}
    for key, c_data in [("pos", case_pos), ("neg", case_neg)]:
        M_i = np.interp(y_defl, c_data["y"], c_data["bending"]["total"])
        T_i = np.interp(y_defl, c_data["y"], c_data["torque"]["total"])
        _, v = bending_deflection(y_defl, M_i, con.E, props["I_xx"])
        phi = np.degrees(twist(y_defl, T_i, con.G, props["J"]))
        out[key] = {"v": v, "phi": phi}
    return out


def plot_01_aerodynamic_loads(
    out_dir: Path,
    case_pos: dict[str, Any],
    case_cruise: dict[str, Any],
    case_neg: dict[str, Any],
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), sharex=True)
    cases = [
        ("n = +2.5", case_pos, CASE_COLORS["pos"]),
        ("n = +1.0 (cruise)", case_cruise, CASE_COLORS["cruise"]),
        ("n = -1.0", case_neg, CASE_COLORS["neg"]),
    ]
    for lbl, c_data, col in cases:
        a = c_data["aero_plot"]
        axes[0].plot(c_data["y"], a["L_prime"] / 1e3, color=col, lw=2.0, label=lbl)
        axes[1].plot(c_data["y"], a["D_prime"] / 1e3, color=col, lw=2.0, label=lbl)
        axes[2].plot(c_data["y"], a["M_prime"] / 1e3, color=col, lw=2.0, label=lbl)

    titles = [
        ("Lift Distribution L'(y)", "Lift L' [kN/m]"),
        ("Induced Drag Distribution D'(y)", "Induced Drag D' [kN/m]"),
        ("Pitching Moment M'(y) about c/4", "Moment M' [kN·m/m]"),
    ]
    for ax, (title, ylabel) in zip(axes, titles):
        ax.axhline(0.0, color="#444444", lw=0.8)
        ax.set(xlabel="Spanwise Location y [m]", ylabel=ylabel, title=title)
        ax.grid(True)
        ax.legend(loc="best", fontsize=8.5)

    fig.suptitle("Aerodynamic Load Distributions (Limit Load, SF = 1.0)", y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "01_sec2_3_aerodynamic_loads.png", dpi)


def plot_02_applied_loads(
    out_dir: Path,
    case_pos: dict[str, Any],
    case_neg: dict[str, Any],
    sf: float,
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharex=True)
    y = case_pos["y"]
    for ax, c_data, tag in [
        (axes[0], case_pos, "n = +2.5"),
        (axes[1], case_neg, "n = -1.0"),
    ]:
        d = c_data["dist"]
        eng_kn = d["engine_point_N"] / 1e3
        ax.plot(y, d["net"] / 1e3, color=CONTRIB_COLORS["total"], lw=2.3, label=f"Net distributed load (root: {d['net'][0]/1e3:+.1f} kN/m)")
        ax.plot(y, d["N_prime"] / 1e3, color=CONTRIB_COLORS["aero"], lw=1.9, label=f"Aerodynamic N' (root: {d['N_prime'][0]/1e3:+.1f} kN/m)")
        ax.plot(y, d["wing_fuel"] / 1e3, color=CONTRIB_COLORS["wing_fuel"], lw=1.9, ls="--", label=f"Wing & fuel weight (root: {d['wing_fuel'][0]/1e3:+.1f} kN/m)")
        _add_engine_marker(ax, zero_line=True, include_label=True)
        handles, labels = ax.get_legend_handles_labels()
        labels[-1] = f"Engine point load: {eng_kn:+.1f} kN @ y = {const.y_engine:.2f} m"
        ax.legend(handles, labels, loc="best", fontsize=8.2)
        ax.set(xlabel="Spanwise Location y [m]", ylabel="Distributed Load [kN/m]", title=f"Applied Loads — {tag}")
        ax.grid(True)

    fig.suptitle(f"Applied Aerodynamic & Inertial Loads (Ultimate, SF = {sf:g})", y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "02_sec2_4_applied_loads.png", dpi)


def plot_03_shear_combined(
    out_dir: Path,
    case_pos: dict[str, Any],
    case_neg: dict[str, Any],
    sf: float,
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharex=True)
    y = case_pos["y"]

    # Left: Final Shear for n=+2.5 and n=-1.0
    axes[0].plot(y, case_pos["shear"]["total"] / 1e3, color=CASE_COLORS["pos"], lw=2.2, label=f"n = +2.5 (root: {case_pos['shear']['total'][0]/1e3:+.1f} kN)")
    axes[0].plot(y, case_neg["shear"]["total"] / 1e3, color=CASE_COLORS["neg"], lw=2.2, label=f"n = -1.0 (root: {case_neg['shear']['total'][0]/1e3:+.1f} kN)")
    _add_engine_marker(axes[0], zero_line=True)
    axes[0].set(xlabel="Spanwise Location y [m]", ylabel="Shear Force S [kN]", title="Final Shear Force Distribution")
    axes[0].grid(True); axes[0].legend(loc="best", fontsize=8.5)

    # Right: Key shear contributions for n=+2.5
    s = case_pos["shear"]
    axes[1].plot(y, s["total"] / 1e3, color=CONTRIB_COLORS["total"], lw=2.4, label=f"Total S(y) (root: {s['total'][0]/1e3:+.1f} kN)")
    axes[1].plot(y, s["aero"] / 1e3, color=CONTRIB_COLORS["aero"], lw=1.9, label=f"Aerodynamic N' (root: {s['aero'][0]/1e3:+.1f} kN)")
    axes[1].plot(y, s["wing_fuel"] / 1e3, color=CONTRIB_COLORS["wing_fuel"], lw=1.9, ls="--", label=f"Wing & fuel weight (root: {s['wing_fuel'][0]/1e3:+.1f} kN)")
    axes[1].plot(y, s["engine"] / 1e3, color=CONTRIB_COLORS["engine_weight"], lw=1.9, ls="-.", label=f"Engine weight (root: {s['engine'][0]/1e3:+.1f} kN)")
    _add_engine_marker(axes[1], zero_line=True)
    axes[1].set(xlabel="Spanwise Location y [m]", ylabel="Shear Force S [kN]", title="Shear Contributions (n = +2.5)")
    axes[1].grid(True); axes[1].legend(loc="best", fontsize=8.2)

    fig.suptitle(f"Shear Force Distribution & Contributions (Ultimate, SF = {sf:g})", y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "03_sec2_5_1_shear_final_and_contributions.png", dpi)


def plot_04_moment_combined(
    out_dir: Path,
    case_pos: dict[str, Any],
    case_neg: dict[str, Any],
    sf: float,
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharex=True)
    y = case_pos["y"]

    # Left: Final Bending Moment for n=+2.5 and n=-1.0
    axes[0].plot(y, case_pos["bending"]["total"] / 1e6, color=CASE_COLORS["pos"], lw=2.2, label=f"n = +2.5 (root: {case_pos['bending']['total'][0]/1e6:+.3f} MN·m)")
    axes[0].plot(y, case_neg["bending"]["total"] / 1e6, color=CASE_COLORS["neg"], lw=2.2, label=f"n = -1.0 (root: {case_neg['bending']['total'][0]/1e6:+.3f} MN·m)")
    _add_engine_marker(axes[0], zero_line=True)
    axes[0].set(xlabel="Spanwise Location y [m]", ylabel="Bending Moment M [MN·m]", title="Final Bending Moment Distribution")
    axes[0].grid(True); axes[0].legend(loc="best", fontsize=8.5)

    # Right: Key bending moment contributions for n=+2.5
    m = case_pos["bending"]
    axes[1].plot(y, m["total"] / 1e6, color=CONTRIB_COLORS["total"], lw=2.4, label=f"Total M(y) (root: {m['total'][0]/1e6:+.2f} MN·m)")
    axes[1].plot(y, m["aero"] / 1e6, color=CONTRIB_COLORS["aero"], lw=1.9, label=f"Aerodynamic N' (root: {m['aero'][0]/1e6:+.2f} MN·m)")
    axes[1].plot(y, m["wing_fuel"] / 1e6, color=CONTRIB_COLORS["wing_fuel"], lw=1.9, ls="--", label=f"Wing & fuel weight (root: {m['wing_fuel'][0]/1e6:+.2f} MN·m)")
    axes[1].plot(y, m["engine_weight"] / 1e6, color=CONTRIB_COLORS["engine_weight"], lw=1.9, ls="-.", label=f"Engine weight (root: {m['engine_weight'][0]/1e6:+.2f} MN·m)")
    axes[1].plot(y, m["engine_thrust"] / 1e6, color=CONTRIB_COLORS["engine_thrust"], lw=2.0, ls=":", label=f"Engine thrust (root: {m['engine_thrust'][0]/1e6:+.3f} MN·m)")
    _add_engine_marker(axes[1], zero_line=True)
    axes[1].set(xlabel="Spanwise Location y [m]", ylabel="Bending Moment M [MN·m]", title="Bending Moment Contributions (n = +2.5)")
    axes[1].grid(True); axes[1].legend(loc="best", fontsize=8.0)

    fig.suptitle(f"Bending Moment Distribution & Contributions (Ultimate, SF = {sf:g})", y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "04_sec2_5_2_bending_moment_final_and_contributions.png", dpi)


def plot_05_torque_combined(
    out_dir: Path,
    case_pos: dict[str, Any],
    case_neg: dict[str, Any],
    sf: float,
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharex=True)
    y = case_pos["y"]

    # Left: Final Torque for n=+2.5 and n=-1.0
    axes[0].plot(y, case_pos["torque"]["total"] / 1e3, color=CASE_COLORS["pos"], lw=2.2, label=f"n = +2.5 (root: {case_pos['torque']['total'][0]/1e3:+.1f} kN·m)")
    axes[0].plot(y, case_neg["torque"]["total"] / 1e3, color=CASE_COLORS["neg"], lw=2.2, label=f"n = -1.0 (root: {case_neg['torque']['total'][0]/1e3:+.1f} kN·m)")
    _add_engine_marker(axes[0], zero_line=True)
    axes[0].set(xlabel="Spanwise Location y [m]", ylabel="Torque T [kN·m]", title="Final Torque Distribution")
    axes[0].grid(True); axes[0].legend(loc="best", fontsize=8.5)

    # Right: Key torque contributions for n=+2.5
    t = case_pos["torque"]
    axes[1].plot(y, t["total"] / 1e3, color=CONTRIB_COLORS["total"], lw=2.4, label=f"Total T(y) (root: {t['total'][0]/1e3:+.1f} kN·m)")
    axes[1].plot(y, t["aero_normal"] / 1e3, color=CONTRIB_COLORS["aero"], lw=1.9, label=f"Aero N'·d (root: {t['aero_normal'][0]/1e3:+.1f} kN·m)")
    axes[1].plot(y, t["aero_pitch"] / 1e3, color=CONTRIB_COLORS["aero_pitch"], lw=1.9, ls="--", label=f"Aero M'_ac (root: {t['aero_pitch'][0]/1e3:+.1f} kN·m)")
    axes[1].plot(y, t["engine_thrust"] / 1e3, color=CONTRIB_COLORS["engine_thrust"], lw=1.9, ls="-.", label=f"Engine thrust (root: {t['engine_thrust'][0]/1e3:+.1f} kN·m)")
    axes[1].plot(y, t["engine_weight"] / 1e3, color=CONTRIB_COLORS["engine_weight"], lw=2.0, ls=":", label=f"Engine weight (root: {t['engine_weight'][0]/1e3:+.1f} kN·m)")
    _add_engine_marker(axes[1], zero_line=True)
    axes[1].set(xlabel="Spanwise Location y [m]", ylabel="Torque T [kN·m]", title="Torque Contributions (n = +2.5)")
    axes[1].grid(True); axes[1].legend(loc="best", fontsize=8.0)

    fig.suptitle(f"Torque Distribution & Contributions (Ultimate, SF = {sf:g})", y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "05_sec2_5_3_torque_final_and_contributions.png", dpi)


def plot_06_final_smt(
    out_dir: Path,
    case_pos: dict[str, Any],
    case_neg: dict[str, Any],
    sf: float,
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 9.6), sharex=True)
    y = case_pos["y"]
    for lbl, c_data, col in [
        ("n = +2.5", case_pos, CASE_COLORS["pos"]),
        ("n = -1.0", case_neg, CASE_COLORS["neg"]),
    ]:
        axes[0].plot(y, c_data["shear"]["total"] / 1e3, color=col, lw=2.1, label=f"{lbl} (root: {c_data['shear']['total'][0]/1e3:+.1f} kN)")
        axes[1].plot(y, c_data["bending"]["total"] / 1e6, color=col, lw=2.1, label=f"{lbl} (root: {c_data['bending']['total'][0]/1e6:+.3f} MN·m)")
        axes[2].plot(y, c_data["torque"]["total"] / 1e3, color=col, lw=2.1, label=f"{lbl} (root: {c_data['torque']['total'][0]/1e3:+.1f} kN·m)")

    for ax in axes:
        _add_engine_marker(ax, zero_line=True)
        ax.grid(True)
        ax.legend(loc="best", fontsize=8.5)
    axes[0].set(ylabel="Shear Force S [kN]", title=f"Shear Force S(y) — Ultimate, SF = {sf:g}")
    axes[1].set(ylabel="Bending Moment M [MN·m]", title=f"Bending Moment M(y) — Ultimate, SF = {sf:g}")
    axes[2].set(xlabel="Spanwise Location y [m]", ylabel="Torque T [kN·m]", title=f"Torque T(y) — Ultimate, SF = {sf:g}")
    fig.tight_layout()
    return save_figure(fig, out_dir / "06_sec2_5_4_final_smt_diagrams.png", dpi)


def plot_07_stiffness_all_designs(
    out_dir: Path,
    stiffness_results: list[tuple[dict[str, Any], dict[str, Any]]],
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharex=True)
    for design, props in stiffness_results:
        y = props["y"]
        col = design["color"]
        axes[0].plot(y, props["I_xx"], color=col, lw=2.1, label=f"{design['short']} (root: {props['I_xx'][0]:.2e})")
        axes[1].plot(y, props["J"], color=col, lw=2.1, label=f"{design['short']} (root: {props['J'][0]:.2e})")

    axes[0].set(xlabel="Spanwise Location y [m]", ylabel=r"Moment of Inertia $I_{xx}$ [m$^4$]", yscale="log", title="Second Moment of Area $I_{xx}(y)$")
    axes[1].set(xlabel="Spanwise Location y [m]", ylabel=r"Torsional Constant $J$ [m$^4$]", yscale="log", title="Torsional Constant $J(y)$")
    for ax in axes:
        ax.grid(True, which="both")
        ax.legend(loc="best", fontsize=8.2)
    fig.suptitle("Wing Box Stiffness Distributions Across Design Options", y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "07_sec3_stiffness_all_designs.png", dpi)


def plot_08_design3_deflection_twist(
    out_dir: Path,
    design3: dict[str, Any],
    resp3: dict[str, Any],
    y_defl: np.ndarray,
    sf: float,
    dpi: int,
) -> Path:
    v_lim = 0.15 * 2.0 * con.Half_span
    phi_lim = 10.0

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharex=True)
    axes[0].plot(y_defl, resp3["pos"]["v"], color=CASE_COLORS["pos"], lw=2.2, label=f"n = +2.5 (tip: {resp3['pos']['v'][-1]:+.3f} m)")
    axes[0].plot(y_defl, resp3["neg"]["v"], color=CASE_COLORS["neg"], lw=2.2, label=f"n = -1.0 (tip: {resp3['neg']['v'][-1]:+.3f} m)")
    axes[0].axhline(v_lim, color="#D32F2F", ls="--", lw=1.4, label=f"Limit (±{v_lim:.3f} m)")
    axes[0].axhline(-v_lim, color="#D32F2F", ls="--", lw=1.4)
    axes[0].axhline(0.0, color="#444444", lw=0.8)
    axes[0].set(xlabel="Spanwise Location y [m]", ylabel="Bending Deflection v [m]", title="Bending Deflection")
    axes[0].grid(True); axes[0].legend(loc="best", fontsize=8.5)

    axes[1].plot(y_defl, resp3["pos"]["phi"], color=CASE_COLORS["pos"], lw=2.2, label=f"n = +2.5 (tip: {resp3['pos']['phi'][-1]:+.2f}°)")
    axes[1].plot(y_defl, resp3["neg"]["phi"], color=CASE_COLORS["neg"], lw=2.2, label=f"n = -1.0 (tip: {resp3['neg']['phi'][-1]:+.2f}°)")
    axes[1].axhline(phi_lim, color="#D32F2F", ls="--", lw=1.4, label=f"Limit (±{phi_lim:.0f}°)")
    axes[1].axhline(-phi_lim, color="#D32F2F", ls="--", lw=1.4)
    axes[1].axhline(0.0, color="#444444", lw=0.8)
    axes[1].set(xlabel="Spanwise Location y [m]", ylabel=r"Twist $\varphi$ [deg]", title="Torsional Twist")
    axes[1].grid(True); axes[1].legend(loc="best", fontsize=8.5)

    fig.suptitle(f"{design3['name']} — Deflection & Twist (Ultimate, SF = {sf:g})", y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "08_sec4_4_6_design3_deflection_and_twist.png", dpi)


def plot_09_all_designs_deflection_twist(
    out_dir: Path,
    design_resps: list[tuple[dict[str, Any], dict[str, Any]]],
    y_defl: np.ndarray,
    sf: float,
    dpi: int,
) -> Path:
    v_lim = 0.15 * 2.0 * con.Half_span
    phi_lim = 10.0

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), sharex=True)
    for design, resp in design_resps:
        col = design["color"]
        did = design["id"]
        axes[0].plot(y_defl, resp["pos"]["v"], color=col, lw=2.1, ls="-", label=f"{did}, n=+2.5 ({resp['pos']['v'][-1]:+.3f} m)")
        axes[0].plot(y_defl, resp["neg"]["v"], color=col, lw=1.7, ls="--", label=f"{did}, n=-1.0 ({resp['neg']['v'][-1]:+.3f} m)")
        axes[1].plot(y_defl, resp["pos"]["phi"], color=col, lw=2.1, ls="-", label=f"{did}, n=+2.5 ({resp['pos']['phi'][-1]:+.2f}°)")
        axes[1].plot(y_defl, resp["neg"]["phi"], color=col, lw=1.7, ls="--", label=f"{did}, n=-1.0 ({resp['neg']['phi'][-1]:+.2f}°)")

    axes[0].axhline(v_lim, color="#D32F2F", ls=":", lw=1.5, label=f"Limit (±{v_lim:.3f} m)")
    axes[0].axhline(-v_lim, color="#D32F2F", ls=":", lw=1.5)
    axes[0].axhline(0.0, color="#444444", lw=0.8)
    axes[0].set(xlabel="Spanwise Location y [m]", ylabel="Bending Deflection v [m]", title="Bending Deflection Compliance")
    axes[0].grid(True); axes[0].legend(loc="best", fontsize=7.6)

    axes[1].axhline(phi_lim, color="#D32F2F", ls=":", lw=1.5, label=f"Limit (±{phi_lim:.0f}°)")
    axes[1].axhline(-phi_lim, color="#D32F2F", ls=":", lw=1.5)
    axes[1].axhline(0.0, color="#444444", lw=0.8)
    axes[1].set(xlabel="Spanwise Location y [m]", ylabel=r"Twist $\varphi$ [deg]", title="Torsional Twist Compliance")
    axes[1].grid(True); axes[1].legend(loc="best", fontsize=7.6)

    fig.suptitle(f"Deflection & Twist Comparison — All 3 Preliminary Designs (Ultimate, SF = {sf:g})", y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "09_sec4_4_7_all_designs_deflection_and_twist.png", dpi)


def plot_10_wingbox_cross_sections(
    out_dir: Path,
    design_resps: list[tuple[dict[str, Any], dict[str, Any]]],
    dpi: int,
) -> Path:
    airfoil = np.loadtxt(MOI_DIR / "Airfoil_coordinates.dat", skiprows=1)
    c_r = Chord.get_local_chord(0.0)
    x_le, x_te = con.Spar_LE_pos * c_r, con.Spar_TE_pos * c_r
    z_le_u, z_le_l = con.Spar_LE_up * c_r, con.Spar_LE_low * c_r
    z_te_u, z_te_l = con.Spar_TE_up * c_r, con.Spar_TE_low * c_r

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.6), sharex=True, sharey=True)
    for ax, (design, resp) in zip(axes, design_resps):
        props = resp["props"]
        m_tot = props["masses"]["Total"]
        ax.plot(airfoil[:, 0] * c_r, airfoil[:, 1] * c_r, color="#666666", lw=1.4, label="Airfoil NASA SC(3)-0712(B)")
        ax.plot([x_le, x_le], [z_le_l, z_le_u], color="#00529B", lw=2.8, label=f"Spars (t = {design['t_le']*1e3:.0f} mm)")
        ax.plot([x_te, x_te], [z_te_l, z_te_u], color="#00529B", lw=2.8)
        ax.plot([x_le, x_te], [z_le_u, z_te_u], color="#2E7D32", lw=2.8, label=f"Skins (t = {design['t_u']*1e3:.0f} mm)")
        ax.plot([x_le, x_te], [z_le_l, z_te_l], color="#2E7D32", lw=2.8)

        n_up, n_low = design["n_up"][0], design["n_low"][0]
        if n_up + n_low > 0 and design["a_s"] > 0:
            cu, cl = string.stringer_coords(n_up, n_low)
            pts = np.array(cu + cl) * c_r
            ax.scatter(pts[:, 0], pts[:, 1], color="#EF6C00", s=20, zorder=5, label=f"Stringers ({n_up} up, {n_low} low, A={design['a_s']*1e6:.0f} mm²)")

        ax.scatter([props["x_c"][0]], [props["z_c"][0]], color="#111111", marker="x", s=65, linewidths=2.0, zorder=6, label="Centroid")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-0.15, c_r + 0.15)
        ax.set_ylim(-0.42, 0.68)
        ax.set_ylabel("z [m]")
        ax.set_title(f"{design['name']} — Half-wing mass: {m_tot:.1f} kg")
        ax.grid(True)
        ax.legend(loc="upper right", ncol=2, fontsize=8.0)

    axes[-1].set_xlabel("Chordwise Location x [m]")
    fig.suptitle(f"Wing Box Cross-Section Concepts at Root (c_root = {c_r:.2f} m)", y=1.005, fontsize=12.5, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, out_dir / "10_sec4_4_7_wingbox_cross_sections.png", dpi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate curated final diagrams for the WP4 report.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FINAL_DIR, help=f"Output folder (default: {DEFAULT_FINAL_DIR})")
    parser.add_argument("--sf", type=float, default=DEFAULT_SAFETY_FACTOR, help=f"Safety factor (default: {DEFAULT_SAFETY_FACTOR})")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help=f"PNG resolution in DPI (default: {DEFAULT_DPI})")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_style()

    out_dir = args.output_dir.resolve()
    sf = float(args.sf)
    dpi = int(args.dpi)

    print(f"Generating 10 curated final diagrams in: {out_dir}")

    case_pos = compute_load_case_breakdown(n=const.n_max, safety_factor=sf, verify=True)
    case_neg = compute_load_case_breakdown(n=const.n_min, safety_factor=sf, verify=True)
    case_cruise = compute_load_case_breakdown(n=1.0, safety_factor=1.0, verify=True)

    # Fine grid with step brackets around stringer drop-offs for crisp I_xx(y) plots
    y_base = np.linspace(0.0, con.Half_span, 200)
    steps = []
    for ys in (5.0, 8.0, 11.0):
        steps.extend([ys - 1e-6, ys + 1e-6])
    y_stiff = np.unique(np.concatenate([y_base, steps]))
    stiffness_results = [(d, evaluate_wingbox_design(d, y_stiff)) for d in DESIGNS]

    # 30-station grid matching Moment_of_Inertia/main.py & opt.py for exact deflection/twist verification
    y_defl = np.linspace(0.0, con.Half_span, 30)
    design_resps = [(d, compute_design_responses(d, case_pos, case_neg, y_defl)) for d in DESIGNS]

    saved = [
        plot_01_aerodynamic_loads(out_dir, case_pos, case_cruise, case_neg, dpi),
        plot_02_applied_loads(out_dir, case_pos, case_neg, sf, dpi),
        plot_03_shear_combined(out_dir, case_pos, case_neg, sf, dpi),
        plot_04_moment_combined(out_dir, case_pos, case_neg, sf, dpi),
        plot_05_torque_combined(out_dir, case_pos, case_neg, sf, dpi),
        plot_06_final_smt(out_dir, case_pos, case_neg, sf, dpi),
        plot_07_stiffness_all_designs(out_dir, stiffness_results, dpi),
        plot_08_design3_deflection_twist(out_dir, DESIGNS[2], design_resps[2][1], y_defl, sf, dpi),
        plot_09_all_designs_deflection_twist(out_dir, design_resps, y_defl, sf, dpi),
        plot_10_wingbox_cross_sections(out_dir, design_resps, dpi),
    ]

    print("\n--- Preliminary Designs Summary ---")
    for d, resp in design_resps:
        m_tot = resp["props"]["masses"]["Total"]
        print(
            f"{d['id']} | mass={m_tot:.1f} kg | "
            f"n=+2.5: v_tip={resp['pos']['v'][-1]:+.3f} m, phi_tip={resp['pos']['phi'][-1]:+.2f} deg | "
            f"n=-1.0: v_tip={resp['neg']['v'][-1]:+.3f} m, phi_tip={resp['neg']['phi'][-1]:+.2f} deg"
        )
    print(f"\nSaved {len(saved)} diagrams successfully.")


if __name__ == "__main__":
    main()
