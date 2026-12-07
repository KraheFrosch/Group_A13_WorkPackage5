import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import trapezoid

# Automatyczne wykrycie ścieżek (działa zarówno w Moment_of_Inertia/, jak i w głównym folderze)
HERE = Path(__file__).resolve().parent
MOI_DIR = HERE if (HERE / "constants2.py").exists() else HERE / "Moment_of_Inertia"
ROOT_DIR = MOI_DIR.parent
sys.path.insert(0, str(MOI_DIR))

import constants2 as con
import variables as var
import Stringer as string
from deflection import bending_deflection, twist

# --- 1. OGRANICZENIA PROJEKTOWE (łatwa edycja) ---
MIN_SKIN_THICKNESS, MAX_SKIN_THICKNESS = 0.001, 0.030  # [m] min 1 mm dla skin!
MIN_SPAR_THICKNESS, MAX_SPAR_THICKNESS = 0.002, 0.050  # [m] dźwigary
MIN_STRINGER_AREA,  MAX_STRINGER_AREA  = 1e-4,  5e-3   # [m^2] pole przekroju 1 podłużnicy
MIN_STRINGERS,      MAX_STRINGERS      = 2,     45     # [-] liczba podłużnic w sekcji

# --- 2. SIATKI I OBCIĄŻENIA (zgodne z mass.py oraz centroid.py/main.py) ---
y_start = np.asarray(var.stringer_y_start, dtype=float)
n_sec = len(y_start)

# Gęsta siatka do masy (identycznie jak w mass.py: N = 2000)
y_m = np.linspace(0, con.Half_span, 2000)
c_m = con.C_r - (con.C_r - con.C_t) * (y_m / con.Half_span)
sec_m = np.searchsorted(y_start, y_m, "right") - 1

# Siatka stacji do sztywności i ugięcia (identycznie jak w centroid.py: N = 30)
y = np.linspace(0, con.Half_span, 30)
c = con.C_r - (con.C_r - con.C_t) * (y / con.Half_span)
sec = np.searchsorted(y_start, y, "right") - 1

loads = {
    f: (np.interp(y, d[:, 0], d[:, 2]), np.interp(y, d[:, 0], d[:, 3]))
    for f in ("loads_n=2.5.csv", "loads_n=-1.csv")
    for d in [np.loadtxt(ROOT_DIR / f, delimiter=",", skiprows=1)]
}

# Współrzędne z/c podłużnic pobrane bezpośrednio ze Stringer.py
STR_Z_UP  = {n: np.array([p[1] for p in string.stringer_coords(n, 0)[0]]) for n in range(MAX_STRINGERS + 1)}
STR_Z_LOW = {n: np.array([p[1] for p in string.stringer_coords(0, n)[1]]) for n in range(MAX_STRINGERS + 1)}


def _str_stats(n_val, table):
    n0 = int(np.clip(np.floor(n_val), 0, MAX_STRINGERS))
    n1 = int(np.clip(np.ceil(n_val),  0, MAX_STRINGERS))
    w = n_val - n0
    st = lambda k: (table[k].sum(), ((table[k] - table[k].mean()) ** 2).sum()) if k > 0 else (0.0, 0.0)
    s0, v0 = st(n0)
    if n1 == n0:
        return s0, v0
    s1, v1 = st(n1)
    return (1 - w) * s0 + w * s1, (1 - w) * v0 + w * v1


def mass_breakdown(t_le, t_te, t_u, t_l, a_s, nu_sec, nl_sec):
    """Masa 1 skrzydła z rozbiciem na elementy — 1:1 jak w mass.py."""
    n_tot = np.asarray(nu_sec, dtype=float)[sec_m] + np.asarray(nl_sec, dtype=float)[sec_m]
    parts = {
        "Front spar": con.rho * trapezoid(t_le * con.Spar_LE_height * c_m, y_m),
        "Rear spar":  con.rho * trapezoid(t_te * con.Spar_TE_height * c_m, y_m),
        "Upper skin": con.rho * trapezoid(t_u * con.Skin_Up_length * c_m, y_m),
        "Lower skin": con.rho * trapezoid(t_l * con.Skin_Low_length * c_m, y_m),
        "Stringers":  con.rho * trapezoid(n_tot * a_s, y_m),
    }
    parts["Total"] = sum(parts.values())
    return parts


def cost_mass(t_le, t_te, t_u, t_l, a_s, nu_sec, nl_sec):
    return mass_breakdown(t_le, t_te, t_u, t_l, a_s, nu_sec, nl_sec)["Total"]


def stiffness_props(t_le, t_te, t_u, t_l, a_s, nu_sec, nl_sec):
    h_le, h_te = con.Spar_LE_height * c, con.Spar_TE_height * c
    dx = (con.Spar_TE_pos - con.Spar_LE_pos) * c
    L_u, L_l = dx / np.cos(con.Angle_up_line), dx / np.cos(con.Angle_low_line)
    A_le, A_te, A_u, A_l = t_le * h_le, t_te * h_te, t_u * L_u, t_l * L_l
    z_le, z_te = (con.Spar_LE_up + con.Spar_LE_low) / 2 * c, (con.Spar_TE_up + con.Spar_TE_low) / 2 * c
    z_u, z_l = (con.Spar_LE_up + con.Spar_TE_up) / 2 * c, (con.Spar_LE_low + con.Spar_TE_low) / 2 * c
    A_tot = A_le + A_te + A_u + A_l + (np.asarray(nu_sec, float)[sec] + np.asarray(nl_sec, float)[sec]) * a_s

    I_xx = np.zeros_like(y)
    for idx in range(n_sec):
        m = (sec == idx)
        su, vu = _str_stats(nu_sec[idx], STR_Z_UP)
        sl, vl = _str_stats(nl_sec[idx], STR_Z_LOW)
        cm, nu_m, nl_m = c[m], nu_sec[idx], nl_sec[idx]
        zc = (A_le[m] * z_le[m] + A_te[m] * z_te[m] + A_u[m] * z_u[m] + A_l[m] * z_l[m] + a_s * cm * (su + sl)) / A_tot[m]
        zm_u = (su / nu_m * cm) if nu_m > 0 else 0.0
        zm_l = (sl / nl_m * cm) if nl_m > 0 else 0.0
        I_str = a_s * (nu_m * (zc - zm_u) ** 2 + vu * cm ** 2 + nl_m * (zc - zm_l) ** 2 + vl * cm ** 2)
        I_xx[m] = (
            t_le * h_le[m] ** 3 / 12 + A_le[m] * (zc - z_le[m]) ** 2
            + t_te * h_te[m] ** 3 / 12 + A_te[m] * (zc - z_te[m]) ** 2
            + t_u * L_u[m] ** 3 * np.sin(con.Angle_up_line) ** 2 / 12 + A_u[m] * (zc - z_u[m]) ** 2
            + t_l * L_l[m] ** 3 * np.sin(con.Angle_low_line) ** 2 / 12 + A_l[m] * (zc - z_l[m]) ** 2
            + I_str
        )
    J = 4 * (0.5 * (h_le + h_te) * dx) ** 2 / (h_le / t_le + h_te / t_te + L_u / t_u + L_l / t_l)
    return I_xx, J


# --- 3. OPTYMALIZACJA ---
if __name__ == "__main__":
    scale = np.array([1e-2, 1e-2, 1e-3, 1e-3, 1e-3] + [10.0] * (2 * n_sec))
    bnds = [
        (MIN_SPAR_THICKNESS, MAX_SPAR_THICKNESS),
        (MIN_SPAR_THICKNESS, MAX_SPAR_THICKNESS),
        (MIN_SKIN_THICKNESS, MAX_SKIN_THICKNESS),
        (MIN_SKIN_THICKNESS, MAX_SKIN_THICKNESS),
        (MIN_STRINGER_AREA,  MAX_STRINGER_AREA),
    ] + [(MIN_STRINGERS, MAX_STRINGERS)] * (2 * n_sec)

    unpack = lambda u: (*(u * scale)[:5], (u * scale)[5:5 + n_sec], (u * scale)[5 + n_sec:])

    def constraints_fn(u):
        t_le, t_te, t_u, t_l, a_s, nu_s, nl_s = unpack(u)
        I_xx, J = stiffness_props(t_le, t_te, t_u, t_l, a_s, nu_s, nl_s)
        v_lim = 0.15 * 2 * con.Half_span
        # Wymuszenie nierosnącej liczby podłużnic ku końcówce (n_1 >= n_2 >= ...) + limity ugięcia i skręcenia
        out = list(-np.diff(nu_s)) + list(-np.diff(nl_s))
        for M, T in loads.values():
            out += [
                v_lim - abs(bending_deflection(y, M, con.E, I_xx)[1][-1]),
                10.0 - abs(np.degrees(twist(y, T, con.G, J)[-1])),
            ]
        return np.array(out)

    x0 = np.r_[0.004, 0.004, 0.003, 0.003, 3e-4, np.linspace(30, 6, n_sec), np.linspace(30, 6, n_sec)]
    x0 = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(x0, bnds)])

    # Krok 1: optymalizacja grubości, pola podłużnicy oraz liczby podłużnic w każdej sekcji
    r1 = minimize(
        lambda u: cost_mass(*unpack(u)) / 1e3,
        x0 / scale,
        bounds=[(lo / s, hi / s) for (lo, hi), s in zip(bnds, scale)],
        constraints={"type": "ineq", "fun": constraints_fn},
        method="SLSQP",
        options={"ftol": 1e-9, "maxiter": 400},
    )

    # Zaokrąglenie liczby podłużnic do liczb całkowitych (z zachowaniem n_1 >= n_2 >= ...)
    _, _, _, _, _, nu_f, nl_f = unpack(r1.x)
    nu_opt = np.maximum.accumulate(np.round(nu_f)[::-1])[::-1].astype(int).tolist()
    nl_opt = np.maximum.accumulate(np.round(nl_f)[::-1])[::-1].astype(int).tolist()

    # Krok 2: dokładne dobranie grubości i pola podłużnicy dla całkowitych liczb podłużnic
    s5 = scale[:5]
    r2 = minimize(
        lambda u: cost_mass(*(u * s5), nu_opt, nl_opt) / 1e3,
        (r1.x * scale)[:5] / s5,
        bounds=[(lo / s, hi / s) for (lo, hi), s in zip(bnds[:5], s5)],
        constraints={
            "type": "ineq",
            "fun": lambda u: constraints_fn(np.r_[u, np.array(nu_opt) / 10.0, np.array(nl_opt) / 10.0])[2 * (n_sec - 1):],
        },
        method="SLSQP",
        options={"ftol": 1e-10, "maxiter": 300},
    )

    t_le, t_te, t_u, t_l, a_s = r2.x * s5
    parts = mass_breakdown(t_le, t_te, t_u, t_l, a_s, nu_opt, nl_opt)

    print(f"Status: {r2.message}")
    print(f"Masa 1 skrzydła: {parts['Total']:.1f} kg | Oba skrzydła: {2 * parts['Total']:.1f} kg")
    for k, val in parts.items():
        if k != "Total":
            print(f"  {k:12s}: {val:7.1f} kg")

    print("\n# --- Skopiuj i wklej do variables.py ---")
    print(f"area_stringer = {a_s:.6f} #[m2]")
    print(f"LE_spar_thickness = {t_le:.6f} #[m]")
    print(f"TE_spar_thickness = {t_te:.6f} #[m]")
    print(f"upper_skin_thickness = {t_u:.6f} #[m]")
    print(f"lower_skin_thickenss = {t_l:.6f} #[m]")
    print(f"stringer_y_start      = {var.stringer_y_start}")
    print(f"upper_stringer_counts = {nu_opt}")
    print(f"lower_stringer_counts = {nl_opt}\n")

    I_opt, J_opt = stiffness_props(t_le, t_te, t_u, t_l, a_s, nu_opt, nl_opt)
    for fn, (M, T) in loads.items():
        v_tip = bending_deflection(y, M, con.E, I_opt)[1][-1]
        phi_tip = np.degrees(twist(y, T, con.G, J_opt)[-1])
        print(f"{fn}: ugięcie = {v_tip:.3f} m (limit {0.30 * con.Half_span:.3f} m), "
              f"skręcenie = {phi_tip:.2f} deg (limit 10.00 deg)")
        
    

