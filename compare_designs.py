"""Define and compare multiple wingbox configurations for WP5.1 skin buckling."""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "WP5" else HERE
sys.path[0:0] = [str(ROOT)]

from WP5.Skin_buckling import MIN_MS, compute_skin_buckling
from WP5 import variables as var
DEFAULT_RIBS = list(var.rib_y_locations)

# =============================================================================
# DEFINE CONFIGURATIONS HERE (copy a dict and edit any parameter to test)
# - t_skin_up / t_skin_low can be a single float [m] or a list matching stringer_y_start
# =============================================================================
CONFIGURATIONS = [
    {
        "name": "Design 1: Thick skin (0 str)",
        "t_skin_up": 0.008,
        "t_skin_low": 0.008,
        "t_spar_LE": 0.003,
        "t_spar_TE": 0.003,
        "stringer_leg_width": 0.0,
        "stringer_thickness": 0.0,
        "stringer_y_start": [0.0, 5.0, 8.0, 11.0],
        "n_stringers_up": [0, 0, 0, 0],
        "n_stringers_low": [0, 0, 0, 0],
        "rib_y_locations": DEFAULT_RIBS,
    },
    {
        "name": "Design 2: WP4 base (25->3 str)",
        "t_skin_up": 0.003,
        "t_skin_low": 0.003,
        "t_spar_LE": 0.003,
        "t_spar_TE": 0.003,
        "stringer_leg_width": 0.045,   # 45 x 45 x 5 mm L-section -> 425 mm^2
        "stringer_thickness": 0.005,
        "stringer_y_start": [0.0, 5.0, 8.0, 11.0],
        "n_stringers_up": [25, 18, 9, 3],
        "n_stringers_low": [25, 18, 9, 3],
        "rib_y_locations": DEFAULT_RIBS,
    },
    {
        "name": "Design 3: WP4 base (50->10 str)",
        "t_skin_up": 0.002,
        "t_skin_low": 0.002,
        "t_spar_LE": 0.003,
        "t_spar_TE": 0.003,
        "stringer_leg_width": 0.030,   # 30 x 30 x 5 mm L-section -> 275 mm^2
        "stringer_thickness": 0.005,
        "stringer_y_start": [0.0, 5.0, 8.0, 11.0],
        "n_stringers_up": [50, 30, 17, 10],
        "n_stringers_low": [50, 30, 17, 10],
        "rib_y_locations": DEFAULT_RIBS,
    },
    {
        "name": "Design 4: WP5 sized (PASS)",
        "t_skin_up": [0.0040, 0.0036, 0.0032, 0.0030],
        "t_skin_low": [0.0035, 0.0032, 0.0028, 0.0025],
        "t_spar_LE": 0.006,
        "t_spar_TE": 0.006,
        "stringer_leg_width": 0.045,   # 45 x 45 x 5 mm L-section -> 425 mm^2
        "stringer_thickness": 0.005,
        "stringer_y_start": [0.0, 5.0, 8.0, 11.0],
        "n_stringers_up": [28, 22, 16, 10],
        "n_stringers_low": [24, 18, 13, 8],
        "rib_y_locations": DEFAULT_RIBS,
    },
]

if __name__ == "__main__":
    results = []
    print(f"{'Configuration':<31} {'Mass [kg]':>9} {'Min MS_up':>10} {'Min MS_low':>11} {'Min MS':>8} {'Crit Bay [m]':>15} {'Status':>7}")
    print("-" * 97)

    for cfg in CONFIGURATIONS:
        res = compute_skin_buckling(
            ribs=cfg["rib_y_locations"],
            t_up=cfg["t_skin_up"],
            t_low=cfg["t_skin_low"],
            y_start=cfg["stringer_y_start"],
            n_up=cfg["n_stringers_up"],
            n_low=cfg["n_stringers_low"],
            t_le=cfg["t_spar_LE"],
            t_te=cfg["t_spar_TE"],
            w_str=cfg["stringer_leg_width"],
            t_str=cfg["stringer_thickness"],
        )
        results.append((cfg["name"], res))

        idx = int(np.argmin(res["ms_min"]))
        ribs = res["ribs"]
        ms_u, ms_l, ms_c = float(np.min(res["ms_up"])), float(np.min(res["ms_low"])), float(res["ms_min"][idx])
        bay = f"{ribs[idx]:5.2f}-{ribs[idx+1]:5.2f}"
        status = "PASS" if ms_c >= MIN_MS else "FAIL"
        print(f"{cfg['name']:<31} {res['mass_half_kg']:9.1f} {ms_u:10.2f} {ms_l:11.2f} {ms_c:8.2f} {bay:>15} {status:>7}")

    fig, (ax_u, ax_l) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for name, res in results:
        ax_u.stairs(res["ms_up"], res["ribs"], lw=1.8, label=name)
        ax_l.stairs(res["ms_low"], res["ribs"], lw=1.8, label=name)

    for ax, title in [(ax_u, "Upper Skin (n = +2.5)"), (ax_l, "Lower Skin (n = -1.0)")]:
        ax.axhline(MIN_MS, color="r", ls=":", lw=1.5, label="Limit (MS = 1.0)")
        ax.set_ylim(0, 6)
        ax.set_xlabel("Spanwise location y [m]")
        ax.set_title(title)
        ax.grid(alpha=0.4)
        ax.legend(fontsize=8)

    ax_u.set_ylabel("Margin of Safety [-]")
    fig.suptitle("WP5.1 Wing Skin Buckling Comparison")
    plt.tight_layout()
    plt.savefig(ROOT / "WP5" / "skin_buckling_comparison.png", dpi=150)
    plt.show()
