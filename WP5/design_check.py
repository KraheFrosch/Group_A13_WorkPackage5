"""
WP5 - Simple wing box design checker (all WP4 + WP5 requirements in one place).

How to use:
    1) Copy a dict in DESIGNS below, give it a new name, and change the numbers.
    2) Run from the project root:   python3 WP5/design_check.py

Checks performed (worst of n = +2.5 and n = -1.0):
    - Tip deflection <= 15% of total span (4.39 m) and tip twist <= 10 deg
    - Compressive strength MS >= 1  (WP5.1)
    - Tensile strength MS >= 1      (WP5.2)
    - Skin buckling MS >= 1         (WP5.1, simply supported panels)
    - Spar web buckling/yield MS >= 1 (WP5.1, hinged webs, k_v = 1.5)
    - Stringer column buckling MS >= 1 (WP5.1, L-stringer bending about skin axis)
    - Half-wing box mass [kg] (skins + spars + stringers + ribs)
"""
import sys
from pathlib import Path

import numpy as np

# Reuse WP4 constants, chord, and deflection integration
WP4_DIR = Path(__file__).resolve().parent.parent / "WP4"
sys.path.append(str(WP4_DIR / "Moment_of_Inertia"))
import constants2 as con                              # noqa: E402
from Chord import get_local_chord                     # noqa: E402
from deflection import bending_deflection, twist      # noqa: E402

# ----------------------------------------------------------------------------
# Settings & limits (edit here if your group changes an assumption)
# ----------------------------------------------------------------------------
SF = 1.75                   # CSV loads have SF = 1.75; set to 1.5 for CS 25.303
LOAD_SCALE = SF / 1.75
K_COL = 1.0                 # Column buckling end factor (1.0 = pinned, 4.0 = clamped)
K_V = 1.5                   # Max-to-average spar web shear stress factor
T_RIB = 0.002               # [m] Assumed rib thickness for mass estimate
NU = 0.33                   # [-] Poisson's ratio (AL2024-T81)
TAU_Y = con.sigma_y / np.sqrt(3.0)
PLATE_C = np.pi**2 * con.E / (12.0 * (1.0 - NU**2))

MAX_TIP_DEFLECTION = 0.15 * 2 * con.Half_span   # [m] 15% of total span
MAX_TIP_TWIST = 10.0                            # [deg]
MIN_MS = 1.0                                    # [-]

# ----------------------------------------------------------------------------
# Designs to test (all lengths in m)
#   Thicknesses can be a single float OR a list matching y_start (root -> tip).
#   w_str, t_str: equal-leg L-stringer leg width and wall thickness (0 = none).
# ----------------------------------------------------------------------------
DESIGNS = [
    {
        "name": "Design 1 (WP4: thick skin)",
        "t_skin_up": 0.008,
        "t_skin_low": 0.008,
        "t_spar_front": 0.003,
        "t_spar_rear": 0.003,
        "w_str": 0.0,
        "t_str": 0.0,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [0, 0, 0, 0],
        "n_low": [0, 0, 0, 0],
        "rib_pitch": 0.6,
    },
    {
        "name": "Design 2 (WP4: 25->3 str)",
        "t_skin_up": 0.003,
        "t_skin_low": 0.003,
        "t_spar_front": 0.003,
        "t_spar_rear": 0.003,
        "w_str": 0.045,
        "t_str": 0.005,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [25, 18, 9, 3],
        "n_low": [25, 18, 9, 3],
        "rib_pitch": 0.6,
    },
    {
        "name": "Design 3 (WP4: 50->10 str)",
        "t_skin_up": 0.002,
        "t_skin_low": 0.002,
        "t_spar_front": 0.003,
        "t_spar_rear": 0.003,
        "w_str": 0.030,
        "t_str": 0.005,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [50, 30, 17, 10],
        "n_low": [50, 30, 17, 10],
        "rib_pitch": 0.6,
    },
    {
        "name": "Test design",
        "t_skin_up": [0.005, 0.004, 0.0035, 0.003],
        "t_skin_low": [0.005, 0.004, 0.003, 0.0025],
        "t_spar_front": [0.0085, 0.007, 0.006, 0.004],
        "t_spar_rear": [0.0085, 0.007, 0.006, 0.004],
        "w_str": 0.055,
        "t_str": 0.006,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [32, 22, 14, 8],
        "n_low": [32, 22, 14, 8],
        "rib_pitch": 0.5,
    },
]

# Loads from WP4: columns y, S, M, T
LOADS = {
    "n = 2.5": np.loadtxt(WP4_DIR / "loads_n=2.5.csv", delimiter=",", skiprows=1),
    "n = -1": np.loadtxt(WP4_DIR / "loads_n=-1.csv", delimiter=",", skiprows=1),
}


def section_value(y, y_start, values):
    """Return the value at span position y (scalar or piecewise-constant list)."""
    if np.ndim(values) == 0:
        return values
    val = values[0]
    for y0, v in zip(y_start, values):
        if y >= y0:
            val = v
    return val


def get_ribs(design):
    """Rib stations [m] from root to tip (forced at drop-offs & engine, pitch <= rib_pitch)."""
    if "ribs" in design:
        return np.asarray(design["ribs"], dtype=float)
    forced = sorted(set([0.0, 5.177, con.Half_span] + list(design["y_start"])))
    ribs = [0.0]
    for y0, y1 in zip(forced[:-1], forced[1:]):
        n = max(1, int(np.ceil((y1 - y0) / design["rib_pitch"] - 1e-9)))
        ribs.extend(np.linspace(y0, y1, n + 1)[1:])
    return np.array(ribs)


def l_stringer(w, t):
    """Equal-leg L-stringer: area [m^2], centroid offset from skin [m], I about skin axis [m^4]."""
    if w <= t or t <= 0:
        return 0.0, 0.0, 0.0
    a1, d1 = w * t, t / 2
    a2, d2 = t * (w - t), (w + t) / 2
    area = a1 + a2
    d_bar = (a1 * d1 + a2 * d2) / area
    i_own = w * t**3 / 12 + a1 * (d1 - d_bar)**2 + t * (w - t)**3 / 12 + a2 * (d2 - d_bar)**2
    return area, d_bar, i_own


def k_c_skin(r):
    """Compressive plate buckling factor k_c (Bruhn Fig. 17 Curve C: simply supported)."""
    m1 = max(1, int(np.floor(r)))
    m2 = m1 + 1
    return min((m1 / r + r / m1)**2, (m2 / r + r / m2)**2)


def section_properties(design, y):
    """Cross-section properties of the wing box at span position y."""
    c = get_local_chord(float(y))
    y_s = design["y_start"]
    t_up = section_value(y, y_s, design["t_skin_up"])
    t_low = section_value(y, y_s, design["t_skin_low"])
    t_f = section_value(y, y_s, design["t_spar_front"])
    t_r = section_value(y, y_s, design["t_spar_rear"])
    n_up = int(section_value(y, y_s, design["n_up"]))
    n_low = int(section_value(y, y_s, design["n_low"]))
    a_str, d_bar, i_str = l_stringer(design["w_str"], design["t_str"])

    # Corner points of the trapezoid [m]
    x_f, x_r = con.Spar_LE_pos * c, con.Spar_TE_pos * c
    z_fu, z_fl = con.Spar_LE_up * c, con.Spar_LE_low * c
    z_ru, z_rl = con.Spar_TE_up * c, con.Spar_TE_low * c

    h_f, h_r = z_fu - z_fl, z_ru - z_rl
    L_up = np.hypot(x_r - x_f, z_ru - z_fu)
    L_low = np.hypot(x_r - x_f, z_rl - z_fl)

    # Every structural part as (area, z centroid, own Ixx)
    parts = [
        (t_f * h_f, (z_fu + z_fl) / 2, t_f * h_f**3 / 12),
        (t_r * h_r, (z_ru + z_rl) / 2, t_r * h_r**3 / 12),
        (t_up * L_up, (z_fu + z_ru) / 2, t_up * L_up * (z_ru - z_fu)**2 / 12),
        (t_low * L_low, (z_fl + z_rl) / 2, t_low * L_low * (z_rl - z_fl)**2 / 12),
    ]
    for i in range(n_up):
        f = (i + 1) / (n_up + 1)
        parts.append((a_str, z_fu + f * (z_ru - z_fu) - d_bar, i_str))
    for i in range(n_low):
        f = (i + 1) / (n_low + 1)
        parts.append((a_str, z_fl + f * (z_rl - z_fl) + d_bar, i_str))

    area = sum(A for A, z, I in parts)
    z_c = sum(A * z for A, z, I in parts) / area
    I_xx = sum(I + A * (z - z_c)**2 for A, z, I in parts)

    A_enc = 0.5 * (h_f + h_r) * (x_r - x_f)
    J = 4 * A_enc**2 / (h_f / t_f + h_r / t_r + L_up / t_up + L_low / t_low)

    return {
        "area": area, "A_enc": A_enc, "I_xx": I_xx, "J": J, "z_c": z_c,
        "z_top": max(z_fu, z_ru), "z_bot": min(z_fl, z_rl),
        "h_f": h_f, "h_r": h_r, "L_up": L_up, "L_low": L_low,
        "t_up": t_up, "t_low": t_low, "t_f": t_f, "t_r": t_r,
        "n_up": n_up, "n_low": n_low, "a_str": a_str, "i_str": i_str,
    }


def wing_mass(design):
    """
    Wing box mass [kg] of ONE half wing.

    Assumptions:
      - AL2024-T81 (rho from constants2) for all parts.
      - Box (skins + spars + stringers): rho * integral of cross-section area over span.
      - Ribs: solid flat plates of thickness T_RIB at each rib station.
      - Fasteners, sealant, leading/trailing edges and control surfaces are omitted.
    """
    y = np.linspace(0.0, con.Half_span, 1000)
    area = [section_properties(design, yi)["area"] for yi in y]
    m_box = con.rho * np.trapezoid(area, y)

    y_ribs = get_ribs(design)
    m_ribs = sum(con.rho * T_RIB * section_properties(design, yr)["A_enc"] for yr in y_ribs)
    return {"box": m_box, "ribs": m_ribs, "total": m_box + m_ribs}


def check_design(design):
    """Check deflection, twist, strength and buckling for both load cases."""
    max_defl, max_twist = 0.0, 0.0
    worst = {k: (np.inf, 0.0) for k in ("Comp", "Tens", "Skin", "Web", "Col")}
    ribs = get_ribs(design)

    def update(mode, ms, y):
        if ms < worst[mode][0]:
            worst[mode] = (ms, y)

    for data in LOADS.values():
        y_csv = data[:, 0]
        S_csv = data[:, 1] * LOAD_SCALE
        M_csv = data[:, 2] * LOAD_SCALE
        T_csv = data[:, 3] * LOAD_SCALE

        # 1) Deflection and twist along the span
        props = [section_properties(design, yi) for yi in y_csv]
        I_xx = np.array([p["I_xx"] for p in props])
        J = np.array([p["J"] for p in props])
        _, v = bending_deflection(y_csv, M_csv, con.E, I_xx)
        phi = np.degrees(twist(y_csv, T_csv, con.G, J))
        max_defl = max(max_defl, float(abs(v[-1])))
        max_twist = max(max_twist, float(abs(phi[-1])))

        # 2) Strength and buckling checked inside every rib bay
        for y0, y1 in zip(ribs[:-1], ribs[1:]):
            L = y1 - y0
            p0 = section_properties(design, y0)  # inboard rib = largest spar heights in bay

            for yi in np.linspace(y0, y1 - 1e-9, 10):
                p = section_properties(design, yi)
                S = float(np.interp(yi, y_csv, S_csv))
                M = float(np.interp(yi, y_csv, M_csv))
                T = float(np.interp(yi, y_csv, T_csv))

                # Bending stress at top and bottom fibres
                s_top = M * (p["z_top"] - p["z_c"]) / p["I_xx"]
                s_bot = M * (p["z_bot"] - p["z_c"]) / p["I_xx"]

                # Compression & tension strength (WP5.1 & WP5.2)
                if min(s_top, s_bot) < 0:
                    update("Comp", con.sigma_y / (-min(s_top, s_bot)), yi)
                if max(s_top, s_bot) > 0:
                    update("Tens", con.sigma_y / max(s_top, s_bot), yi)

                # Skin buckling (WP5.1)
                if s_top < 0:
                    b_up = p["L_up"] / (p["n_up"] + 1)
                    sig_cr = PLATE_C * k_c_skin(L / b_up) * (p["t_up"] / b_up)**2
                    update("Skin", sig_cr / (-s_top), yi)
                if s_bot < 0:
                    b_low = p["L_low"] / (p["n_low"] + 1)
                    sig_cr = PLATE_C * k_c_skin(L / b_low) * (p["t_low"] / b_low)**2
                    update("Skin", sig_cr / (-s_bot), yi)

                # Stringer column buckling (WP5.1)
                if p["a_str"] > 0:
                    sig_cr_col = K_COL * np.pi**2 * con.E * p["i_str"] / (L**2 * p["a_str"])
                    if s_top < 0 and p["n_up"] > 0:
                        update("Col", sig_cr_col / (-s_top), yi)
                    if s_bot < 0 and p["n_low"] > 0:
                        update("Col", sig_cr_col / (-s_bot), yi)

                # Spar web shear buckling & shear yield (WP5.1)
                tau_v = K_V * abs(S) / (p["h_f"] * p["t_f"] + p["h_r"] * p["t_r"])
                q_t = abs(T) / (2.0 * p["A_enc"])
                for h_bay, t_web in ((p0["h_f"], p["t_f"]), (p0["h_r"], p["t_r"])):
                    tau_app = tau_v + q_t / t_web
                    if tau_app > 0:
                        a, b = max(L, h_bay), min(L, h_bay)
                        ks = 5.35 + 4.0 / (a / b)**2
                        tau_cr = PLATE_C * ks * (t_web / b)**2
                        update("Web", min(tau_cr / tau_app, TAU_Y / tau_app), yi)

    crit_mode = min(worst, key=lambda k: worst[k][0])
    ok = (
        max_defl <= MAX_TIP_DEFLECTION
        and max_twist <= MAX_TIP_TWIST
        and worst[crit_mode][0] >= MIN_MS
    )
    return {
        "name": design["name"], "mass": wing_mass(design)["total"],
        "deflection": max_defl, "twist": max_twist,
        "ms_comp": worst["Comp"][0], "ms_tens": worst["Tens"][0],
        "ms_skin": worst["Skin"][0], "ms_web": worst["Web"][0], "ms_col": worst["Col"][0],
        "critical": f"{crit_mode}@{worst[crit_mode][1]:.1f}m",
        "pass": ok,
    }


def compare_designs(designs):
    """Print one comparison row per design."""
    print(f"Settings: SF = {SF:g}, K_col = {K_COL:g} | "
          f"Limits: defl <= {MAX_TIP_DEFLECTION:.2f} m, twist <= {MAX_TIP_TWIST:.0f} deg, all MS >= {MIN_MS:.1f}")
    print(f"{'Design':<29}{'Mass[kg]':>9}{'Defl[m]':>9}{'Tw[deg]':>8}"
          f"{'Comp':>7}{'Tens':>7}{'Skin':>7}{'Web':>7}{'Col':>7}{'Critical':>12}{'Result':>8}")
    print("-" * 110)
    for d in designs:
        r = check_design(d)
        col_txt = f"{r['ms_col']:7.2f}" if np.isfinite(r["ms_col"]) else f"{'n/a':>7}"
        print(f"{r['name']:<29}{r['mass']:9.1f}{r['deflection']:9.2f}{r['twist']:8.2f}"
              f"{r['ms_comp']:7.2f}{r['ms_tens']:7.2f}{r['ms_skin']:7.2f}{r['ms_web']:7.2f}"
              f"{col_txt}{r['critical']:>12}{'PASS' if r['pass'] else 'FAIL':>8}")


if __name__ == "__main__":
    compare_designs(DESIGNS)
