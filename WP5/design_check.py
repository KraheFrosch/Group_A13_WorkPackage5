import csv

import numpy as np
from scipy.integrate import trapezoid

from Column_buckling import column_ms
from Compression import strength_ms
from Skin_buckling import skin_ms
from designs import DESIGNS
from geometry import EPS, LOADS, bay_points, con, ribs, section, value_at
from plots import OUT
from spar_web_buckling import web_ms
from WP4.Moment_of_Inertia.deflection import bending_deflection, twist

T_RIB = 0.002  # [m], assumed
MAX_DEFLECTION = 0.15 * 2 * con.Half_span  # [m]
MAX_TWIST = 10  # [deg]


def mass(design):  # half wing
    y = np.linspace(0, con.Half_span, 1000)
    box = trapezoid([section(design, yi)["A"] for yi in y], y)
    rib = T_RIB * sum(section(design, yi)["A_enc"] for yi in ribs(design))
    return con.rho * (box + rib)


def tip(design):
    v, phi = [], []
    for y, _, M, T in LOADS.values():
        p = [section(design, yi) for yi in y]
        I = np.array([s["I_xx"] for s in p])
        J = np.array([s["J"] for s in p])
        v.append(abs(bending_deflection(y, M, con.E, I)[1][-1]))
        phi.append(abs(np.degrees(twist(y, T, con.G, J)[-1])))
    return max(v), max(phi)


def stringer_gap(design):  # sideways and in depth
    gap = np.inf
    for _, _, p in bay_points(design):
        w = p["w_str"]
        if w > 0:
            gap = min(gap, p["b_up"] - w, p["b_low"] - w, p["h_r"] - 2 * w)
    return gap


def stringers(design, y):
    return value_at(design, "n_up", y) + value_at(design, "n_low", y)


def joints(design):  # rib-stringer crossings
    return sum(stringers(design, max(y - EPS, 0)) for y in ribs(design))


def lowest(ms):
    return min(v.min() for v in ms.values())


def num(x, digits=2):
    return f"{x:.{digits}f}" if np.isfinite(x) else "-"


if __name__ == "__main__":
    header = ["design", "mass [kg]", "ribs", "stringers", "joints", "v tip [m]", "twist [deg]", "compression", "tension",
              "skin", "web", "column", "gap [mm]", "result"]
    rows = []
    for d in DESIGNS:
        v, phi = tip(d)
        gap = stringer_gap(d)
        ms = [lowest(strength_ms(d, -1)), lowest(strength_ms(d, 1)),
              lowest(skin_ms(d)), lowest(web_ms(d)), lowest(column_ms(d))]
        ok = v <= MAX_DEFLECTION and phi <= MAX_TWIST and min(ms) >= 1 and gap >= 0
        rows.append([d["name"], num(mass(d), 0), len(ribs(d)), stringers(d, 0), joints(d), num(v), num(phi), *map(num, ms), num(gap * 1e3, 1),
                     "pass" if ok else "fail"])

    for row in [header] + rows:
        print(f"{row[0]:<28}" + "".join(f"{x:>12}" for x in row[1:]))
    with open(OUT / "design_check.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
