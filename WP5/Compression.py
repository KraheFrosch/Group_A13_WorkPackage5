import numpy as np

from designs import DESIGNS
from geometry import LOADS, bay_points, con, empty_ms, take_min
from plots import plot_ms, print_lowest, save_csv

PARTS = ["upper skin", "lower skin", "front spar", "rear spar", "upper stringers", "lower stringers"]


def edges(p):
    z_fu, z_fl, z_ru, z_rl = p["corners"]
    z = {"upper skin": [z_fu, z_ru], "lower skin": [z_fl, z_rl], "front spar": [z_fu, z_fl], "rear spar": [z_ru, z_rl]}
    for part, n, z1, z2 in (("upper stringers", p["n_up"], z_fu, z_ru), ("lower stringers", p["n_low"], z_fl, z_rl)):
        if n:
            dz = (z2 - z1) / (n + 1)
            z[part] = [z1 + dz, z2 - dz]
    return z


def strength_ms(design, sign):  # -1 compression, 1 tension
    ms = empty_ms(design, [f"{part}, {case}" for case in LOADS for part in PARTS])
    for i, case, p in bay_points(design):
        for part, z in edges(p).items():
            s = p["M"] * (np.array(z) - p["z_c"]) / p["I_xx"]
            take_min(ms[f"{part}, {case}"], i, con.sigma_y, max(sign * s))
    return ms


def lowest_part(ms):
    return {case: np.min([ms[f"{part}, {case}"] for part in PARTS], axis=0) for case in LOADS}


if __name__ == "__main__":
    results = [strength_ms(d, -1) for d in DESIGNS]
    print_lowest(results)
    save_csv("compression_MS", results)
    plot_ms("compression_MS", "compressive strength", [lowest_part(ms) for ms in results])
