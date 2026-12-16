import numpy as np

from designs import DESIGNS
from geometry import K_PLATE, bay_points, empty_ms, take_min
from plots import plot_ms, print_lowest, save_csv


def k_c(r):  # Fig. 17, curve C
    m = np.maximum(1, np.floor(r))
    return np.minimum((m / r + r / m)**2, ((m + 1) / r + r / (m + 1))**2)


def sigma_cr(L, b, t):
    return K_PLATE * k_c(L / b) * (t / b)**2


def skin_ms(design):
    ms = empty_ms(design, ["upper skin, n = 2.5", "lower skin, n = -1"])
    up, low = ms.values()
    for i, _, p in bay_points(design):
        take_min(up, i, sigma_cr(p["L"], p["b_up"], p["t_up"]), -p["s_top"])
        take_min(low, i, sigma_cr(p["L"], p["b_low"], p["t_low"]), -p["s_bot"])
    return ms


if __name__ == "__main__":
    results = [skin_ms(d) for d in DESIGNS]
    print_lowest(results)
    save_csv("skin_MS", results)
    plot_ms("skin_MS", "skin buckling", results)
