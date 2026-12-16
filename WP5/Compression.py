import numpy as np

from designs import DESIGNS
from geometry import LOADS, bay_points, con, empty_ms, take_min
from plots import plot_ms, print_lowest, save_csv

PARTS = ["upper skin", "lower skin", "front spar", "rear spar", "upper stringers", "lower stringers"]


def strength_ms(design, sign):  # -1 compression, 1 tension
    ms = empty_ms(design, [f"{part}, {case}" for case in LOADS for part in PARTS])
    for i, case, p in bay_points(design):
        for part, z in p["edges"].items():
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
