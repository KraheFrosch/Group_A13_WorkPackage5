import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from WP4.Force_distribution.constants import y_engine
from WP4.Moment_of_Inertia import constants2 as con
from designs import FORCED_RIBS

K_PLATE = np.pi**2 * con.E / (12 * (1 - con.nu**2))
EPS = 1e-6


def load_case(n):
    y, *loads = np.loadtxt(ROOT / "WP4" / f"loads_n={n}.csv", delimiter=",", skiprows=1).T
    i = np.searchsorted(y, y_engine)
    table = [np.insert(y, i, [y_engine - EPS, y_engine])]
    for q in loads:
        # engine step
        inboard = interp1d(y[:i], q[:i], fill_value="extrapolate")(y_engine)
        outboard = interp1d(y[i:], q[i:], fill_value="extrapolate")(y_engine)
        table.append(np.insert(q, i, [inboard, outboard]))
    return table


# y, S, M, T (SF = 1.75)
LOADS = {"n = 2.5": load_case(2.5), "n = -1": load_case(-1)}


def ribs(design):
    stops = sorted({*design["y_start"], *FORCED_RIBS, con.Half_span})
    y = [0.0]
    for y0, y1 in zip(stops, stops[1:]):
        n = int(np.ceil((y1 - y0) / design["rib_pitch"] - 1e-9))
        y.extend(np.linspace(y0, y1, n + 1)[1:])
    return np.array(y)


def value_at(design, key, y):
    v = design[key]
    if isinstance(v, list):
        return v[np.searchsorted(design["y_start"], y, side="right") - 1]
    return v


def l_stringer(w, t):
    if w == 0:
        return 0.0, 0.0, 0.0
    A1, z1 = w * t, t / 2  # flange
    A2, z2 = (w - t) * t, (w + t) / 2  # web
    A = A1 + A2
    z = (A1 * z1 + A2 * z2) / A
    I = w * t**3 / 12 + A1 * (z1 - z)**2 + t * (w - t)**3 / 12 + A2 * (z2 - z)**2
    return A, z, I


def section(design, y):
    keys = ("t_skin_up", "t_skin_low", "t_spar_front", "t_spar_rear", "n_up", "n_low")
    t_up, t_low, t_f, t_r, n_up, n_low = (value_at(design, k, y) for k in keys)
    A_str, d_str, I_str = l_stringer(design["w_str"], design["t_str"])

    # box corners
    c = con.C_r - (con.C_r - con.C_t) * y / con.Half_span
    z_fu, z_fl = con.Spar_LE_up * c, con.Spar_LE_low * c
    z_ru, z_rl = con.Spar_TE_up * c, con.Spar_TE_low * c
    dx = (con.Spar_TE_pos - con.Spar_LE_pos) * c
    h_f, h_r = z_fu - z_fl, z_ru - z_rl
    L_up, L_low = np.hypot(dx, z_ru - z_fu), np.hypot(dx, z_rl - z_fl)

    # stringers at skin
    z_up = z_fu + (z_ru - z_fu) * np.arange(1, n_up + 1) / (n_up + 1)
    z_low = z_fl + (z_rl - z_fl) * np.arange(1, n_low + 1) / (n_low + 1)
    n = n_up + n_low

    A = np.array([t_f * h_f, t_r * h_r, t_up * L_up, t_low * L_low] + [A_str] * n)
    z = np.array([z_fu + z_fl, z_ru + z_rl, z_fu + z_ru, z_fl + z_rl]) / 2
    z = np.concatenate([z, z_up - d_str, z_low + d_str])
    I = A[:4] * np.array([h_f, h_r, z_ru - z_fu, z_rl - z_fl])**2 / 12
    I = np.append(I, [I_str] * n)

    z_c = (A * z).sum() / A.sum()
    I_xx = (I + A * (z - z_c)**2).sum()
    A_enc = (h_f + h_r) / 2 * dx
    J = 4 * A_enc**2 / (h_f / t_f + h_r / t_r + L_up / t_up + L_low / t_low)

    edges = {
        "upper skin": [z_fu, z_ru],
        "lower skin": [z_fl, z_rl],
        "front spar": [z_fu, z_fl],
        "rear spar": [z_ru, z_rl],
    }
    if n_up:
        edges["upper stringers"] = [z_up[0], z_up[-1]]
    if n_low:
        edges["lower stringers"] = [z_low[0], z_low[-1]]

    return {
        "A": A.sum(), "A_enc": A_enc, "I_xx": I_xx, "J": J, "z_c": z_c,
        "z_top": max(z_fu, z_ru), "z_bot": min(z_fl, z_rl), "edges": edges,
        "h_f": h_f, "h_r": h_r, "t_f": t_f, "t_r": t_r, "t_up": t_up, "t_low": t_low,
        "b_up": L_up / (n_up + 1), "b_low": L_low / (n_low + 1), "n_up": n_up, "n_low": n_low,
    }


def bay_points(design):
    r = ribs(design)
    for i, (y0, y1) in enumerate(zip(r, r[1:])):
        rib = section(design, y0)
        for y in np.linspace(y0, y1 - EPS, 20):
            p = section(design, y)
            p["L"] = y1 - y0
            p["h_f_rib"], p["h_r_rib"] = rib["h_f"], rib["h_r"]
            for case, (y_tab, S, M, T) in LOADS.items():
                p["S"] = np.interp(y, y_tab, S)
                p["M"] = np.interp(y, y_tab, M)
                p["T"] = np.interp(y, y_tab, T)
                p["s_top"] = p["M"] * (p["z_top"] - p["z_c"]) / p["I_xx"]
                p["s_bot"] = p["M"] * (p["z_bot"] - p["z_c"]) / p["I_xx"]
                yield i, case, p


def empty_ms(design, labels):
    n = len(ribs(design)) - 1
    return {label: np.full(n, np.inf) for label in labels}


def take_min(ms, i, s_fail, s_applied):
    if s_applied > 0:
        ms[i] = min(ms[i], s_fail / s_applied)
