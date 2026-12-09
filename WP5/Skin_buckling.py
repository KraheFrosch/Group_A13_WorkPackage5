import sys
from pathlib import Path
import numpy as np
import scipy.interpolate as interp
from scipy.integrate import trapezoid
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "WP5" else HERE
sys.path[0:0] = [str(ROOT / "WP4" / "Moment_of_Inertia"), str(ROOT)]

from WP5 import constants_wingbox as con
from WP5 import variables as var
from Chord import get_local_chord
from Stringer import stringer_coords

# Derived normalized cross-section constants from WP5/constants_wingbox.py
SPAR_LE_H = abs(con.Spar_LE_up) + abs(con.Spar_LE_low)
SPAR_TE_H = abs(con.Spar_TE_up) + abs(con.Spar_TE_low)
DX_C = con.Spar_TE_pos - con.Spar_LE_pos
SKIN_UP_LEN = float(np.hypot(con.Spar_TE_up - con.Spar_LE_up, DX_C))
SKIN_LOW_LEN = float(np.hypot(con.Spar_TE_low - con.Spar_LE_low, DX_C))
ANGLE_UP = float(np.arctan2(con.Spar_TE_up - con.Spar_LE_up, DX_C))
ANGLE_LOW = float(np.arctan2(con.Spar_TE_low - con.Spar_LE_low, DX_C))

LOADS_POS_CSV = ROOT / "WP4" / "loads_n=2.5.csv"
LOADS_NEG_CSV = ROOT / "WP4" / "loads_n=-1.csv"
MIN_MS = 1.0


def read_bending_moment(csv_path):
    """Return an interpolant M(y) [N*m] from a WP4 loads CSV."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    return lambda y: np.interp(y, data[:, 0], data[:, 2])


def get_kc(a, b):
    """Compressive buckling coefficient kc (Bruhn Fig. 17, Curve C: simply supported)."""
    r = a / b
    m1 = max(1, int(np.floor(r)))
    m2 = m1 + 1
    return min((m1 / r + r / m1) ** 2, (m2 / r + r / m2) ** 2)


def l_stringer_area(w_str, t_str):
    """Cross-sectional area [m^2] of an equal-leg L-stringer."""
    return 2.0 * w_str * t_str - t_str**2 if w_str > t_str > 0 else 0.0


def section_properties(y, t_up, t_low, n_up, n_low, t_le, t_te, a_str, w_str, t_str):
    """Compute local chord c [m], vertical centroid z_c [m], and I_xx [m^4] at span y."""
    c = get_local_chord(float(y))
    coords_up, coords_low = stringer_coords(n_up, n_low)

    h_le, h_te = SPAR_LE_H * c, SPAR_TE_H * c
    L_up, L_low = SKIN_UP_LEN * c, SKIN_LOW_LEN * c
    a_le, a_te = t_le * h_le, t_te * h_te
    a_u, a_l = t_up * L_up, t_low * L_low

    z_le = 0.5 * (con.Spar_LE_up + con.Spar_LE_low) * c
    z_te = 0.5 * (con.Spar_TE_up + con.Spar_TE_low) * c
    z_u = 0.5 * (con.Spar_LE_up + con.Spar_TE_up) * c
    z_l = 0.5 * (con.Spar_LE_low + con.Spar_TE_low) * c

    if w_str > t_str > 0:
        a1, d1 = w_str * t_str, 0.5 * t_str
        a2, d2 = t_str * (w_str - t_str), 0.5 * (w_str + t_str)
        d_bar = (a1 * d1 + a2 * d2) / (a1 + a2)   # distance skin -> L-stringer centroid
        i_str_own = (
            w_str * t_str**3 / 12.0 + a1 * (d1 - d_bar) ** 2
            + t_str * (w_str - t_str) ** 3 / 12.0 + a2 * (d2 - d_bar) ** 2
        )
    else:
        d_bar, i_str_own = 0.0, 0.0

    # L centroid sits d_bar inside the skin: down for upper stringers, up for lower stringers
    z_str = np.array([p[1] * c - d_bar for p in coords_up] + [p[1] * c + d_bar for p in coords_low])
    a_tot = a_le + a_te + a_u + a_l + (n_up + n_low) * a_str
    z_c = (a_le * z_le + a_te * z_te + a_u * z_u + a_l * z_l + a_str * z_str.sum()) / a_tot

    i_str = len(z_str) * i_str_own + a_str * np.sum((z_c - z_str) ** 2)
    i_xx = (
        t_le * h_le**3 / 12.0 + a_le * (z_c - z_le) ** 2
        + t_te * h_te**3 / 12.0 + a_te * (z_c - z_te) ** 2
        + t_up * L_up**3 * np.sin(ANGLE_UP) ** 2 / 12.0 + a_u * (z_c - z_u) ** 2
        + t_low * L_low**3 * np.sin(ANGLE_LOW) ** 2 / 12.0 + a_l * (z_c - z_l) ** 2
        + i_str
    )
    return c, z_c, i_xx


def compute_skin_buckling(
    ribs=None, t_up=None, t_low=None, y_start=None, n_up=None, n_low=None,
    t_le=None, t_te=None, a_str=None, w_str=None, t_str=None,
):
    """Evaluate per-bay skin buckling stresses, Margins of Safety, and half-wing mass."""
    ribs = np.asarray(var.rib_y_locations if ribs is None else ribs, dtype=float)
    t_up = var.t_skin_up if t_up is None else t_up
    t_low = var.t_skin_low if t_low is None else t_low
    y_start = var.stringer_y_start if y_start is None else y_start
    n_up = var.n_stringers_up if n_up is None else n_up
    n_low = var.n_stringers_low if n_low is None else n_low
    t_le = var.t_spar_LE if t_le is None else t_le
    t_te = var.t_spar_TE if t_te is None else t_te
    w_str = var.stringer_leg_width if w_str is None else w_str
    t_str = var.stringer_thickness if t_str is None else t_str
    a_str = l_stringer_area(w_str, t_str) if a_str is None else a_str

    f_nup = interp.interp1d(y_start, n_up, kind="previous", fill_value="extrapolate")
    f_nlow = interp.interp1d(y_start, n_low, kind="previous", fill_value="extrapolate")
    f_tup = (lambda y: float(t_up)) if np.ndim(t_up) == 0 else interp.interp1d(y_start, t_up, kind="previous", fill_value="extrapolate")
    f_tlow = (lambda y: float(t_low)) if np.ndim(t_low) == 0 else interp.interp1d(y_start, t_low, kind="previous", fill_value="extrapolate")

    m_pos = read_bending_moment(LOADS_POS_CSV)  # n = +2.5: upper skin in compression
    m_neg = read_bending_moment(LOADS_NEG_CSV)  # n = -1.0: lower skin in compression
    k_mat = np.pi**2 * con.E / (12.0 * (1.0 - con.nu**2))

    n_bays = len(ribs) - 1
    sig_cr_up, sig_app_up, ms_up = np.zeros(n_bays), np.zeros(n_bays), np.zeros(n_bays)
    sig_cr_low, sig_app_low, ms_low = np.zeros(n_bays), np.zeros(n_bays), np.zeros(n_bays)

    for i in range(n_bays):
        a = ribs[i + 1] - ribs[i]
        ys = np.linspace(ribs[i], ribs[i + 1] - 1e-9, 10)
        best_u, best_l = (np.inf, 0.0, 0.0), (np.inf, 0.0, 0.0)
        for y in ys:
            nu_y, nl_y = int(f_nup(y)), int(f_nlow(y))
            tu_y, tl_y = float(f_tup(y)), float(f_tlow(y))
            c, z_c, i_xx = section_properties(y, tu_y, tl_y, nu_y, nl_y, t_le, t_te, a_str, w_str, t_str)

            b_u = (SKIN_UP_LEN * c) / (nu_y + 1)
            scr_u = k_mat * get_kc(a, b_u) * (tu_y / b_u) ** 2
            sapp_u = abs(m_pos(y)) * max(abs(con.Spar_LE_up * c - z_c), abs(con.Spar_TE_up * c - z_c)) / i_xx
            ms_u = scr_u / sapp_u if sapp_u > 0 else np.inf
            if ms_u < best_u[0]:
                best_u = (ms_u, scr_u, sapp_u)

            b_l = (SKIN_LOW_LEN * c) / (nl_y + 1)
            scr_l = k_mat * get_kc(a, b_l) * (tl_y / b_l) ** 2
            sapp_l = abs(m_neg(y)) * max(abs(con.Spar_LE_low * c - z_c), abs(con.Spar_TE_low * c - z_c)) / i_xx
            ms_l = scr_l / sapp_l if sapp_l > 0 else np.inf
            if ms_l < best_l[0]:
                best_l = (ms_l, scr_l, sapp_l)

        ms_up[i], sig_cr_up[i], sig_app_up[i] = best_u
        ms_low[i], sig_cr_low[i], sig_app_low[i] = best_l

    y_m = np.linspace(0.0, con.Half_span, 1000)
    c_m = np.array([get_local_chord(float(yi)) for yi in y_m])
    area_m = (
        t_le * SPAR_LE_H * c_m + t_te * SPAR_TE_H * c_m
        + np.array([float(f_tup(yi)) for yi in y_m]) * SKIN_UP_LEN * c_m
        + np.array([float(f_tlow(yi)) for yi in y_m]) * SKIN_LOW_LEN * c_m
        + (np.array([int(f_nup(yi)) + int(f_nlow(yi)) for yi in y_m])) * a_str
    )
    mass_half_kg = float(con.rho * trapezoid(area_m, y_m))

    return {
        "ribs": ribs, "sigma_cr_up": sig_cr_up, "sigma_app_up": sig_app_up, "ms_up": ms_up,
        "sigma_cr_low": sig_cr_low, "sigma_app_low": sig_app_low, "ms_low": ms_low,
        "ms_min": np.minimum(ms_up, ms_low), "mass_half_kg": mass_half_kg,
    }


if __name__ == "__main__":
    res = compute_skin_buckling()
    ribs = res["ribs"]
    print(f"Half-wing structural mass: {res['mass_half_kg']:.1f} kg")
    print(f"{'Bay':>3} {'y_in-y_out [m]':>15} {'sig_cr_up [MPa]':>16} {'sig_app_up [MPa]':>17} {'MS_up':>8} {'MS_low':>8} {'MS_min':>8}")
    for i in range(len(ribs) - 1):
        print(
            f"{i+1:3d} {ribs[i]:6.2f}-{ribs[i+1]:6.2f} "
            f"{res['sigma_cr_up'][i]/1e6:16.1f} {res['sigma_app_up'][i]/1e6:17.1f} "
            f"{res['ms_up'][i]:8.2f} {res['ms_low'][i]:8.2f} {res['ms_min'][i]:8.2f}"
        )

    idx = int(np.argmin(res["ms_min"]))
    status = "PASS" if res["ms_min"][idx] >= MIN_MS else "FAIL"
    print(f"\nMin MS = {res['ms_min'][idx]:.2f} in bay {idx+1} ({ribs[idx]:.2f}-{ribs[idx+1]:.2f} m) -> {status}")

    plt.figure(figsize=(9, 4.5))
    plt.stairs(res["ms_up"], ribs, lw=2, label="Upper skin (n = +2.5)")
    plt.stairs(res["ms_low"], ribs, lw=2, ls="--", label="Lower skin (n = -1.0)")
    plt.axhline(MIN_MS, color="r", ls=":", lw=1.5, label="Failure limit (MS = 1.0)")
    plt.ylim(0, 8)
    plt.xlabel("Spanwise location y [m]")
    plt.ylabel("Margin of Safety [-]")
    plt.title("WP5.1 Wing Skin Buckling Margin of Safety")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "WP5" / "skin_buckling_ms.png", dpi=150)
    plt.show()
