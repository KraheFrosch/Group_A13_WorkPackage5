import numpy as np

from designs import DESIGNS
from geometry import bay_points, con, empty_ms, l_stringer, take_min
from plots import plot_ms, print_lowest, save_csv

K = 1  # pinned at the ribs


def sigma_cr(L, w, t):
    A, _, I = l_stringer(w, t)
    return K * np.pi**2 * con.E * I / (L**2 * A)


def column_ms(design):
    ms = empty_ms(design, ["upper stringers, n = 2.5", "lower stringers, n = -1"])
    up, low = ms.values()
    for i, _, p in bay_points(design):
        if p["w_str"] == 0:
            continue
        s_cr = sigma_cr(p["L"], p["w_str"], p["t_str"])
        if p["n_up"]:
            take_min(up, i, s_cr, -p["s_top"])
        if p["n_low"]:
            take_min(low, i, s_cr, -p["s_bot"])
    return ms


if __name__ == "__main__":
    results = [column_ms(d) for d in DESIGNS]
    print_lowest(results)
    save_csv("column_MS", results)
    plot_ms("column_MS", "column buckling", results)
