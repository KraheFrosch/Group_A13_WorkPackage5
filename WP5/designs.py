"""
WP5 wing box design definitions, shared by all WP5 failure-mode scripts.

The three designs are copied from DESIGNS in generate_final_diagrams.py
(Report Section 4.4). That module cannot be imported in a fresh clone because
it depends on generate_graphs, which only exists as a .pyc.

WP5 additions per design:
  t_le, t_te : front / rear spar thickness [m] PER SECTION (aligned with y_start),
               instead of one constant. Start values = WP4 (3 mm everywhere).
  ribs       : rib stations [m], root to tip.
  k_v        : ratio of maximum to average web shear stress due to V [-].
  edge       : spar web edge condition for k_s, "hinged" or "clamped".
"""
from __future__ import annotations

import copy
from typing import Any

from geometry import rib_layout

# Default WP5 inputs (same for all designs unless overridden below)
DEFAULT_RIB_PITCH = 0.6       # [m] maximum rib pitch
DEFAULT_FORCED_RIBS = (5.0, 5.177, 8.0, 11.0)  # stringer run-outs + engine
DEFAULT_K_V = 1.5             # parabolic shear distribution, conservative
DEFAULT_EDGE = "hinged"       # simply supported web edges, conservative

_WP4_DESIGNS: list[dict[str, Any]] = [
    {
        "id": "Design 1",
        "name": "Design 1: Thick skin, no stringers",
        "short": "Design 1 (Thick skin, 0 str)",
        "t_le": 0.003,
        "t_te": 0.003,
        "t_u": 0.008,
        "t_l": 0.008,
        "a_s": 0.0,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [0, 0, 0, 0],
        "n_low": [0, 0, 0, 0],
    },
    {
        "id": "Design 2",
        "name": "Design 2: Fewer, thicker stringers",
        "short": "Design 2 (25->3 str, 425 mm²)",
        "t_le": 0.003,
        "t_te": 0.003,
        "t_u": 0.003,
        "t_l": 0.003,
        "a_s": 0.000425,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [25, 18, 9, 3],
        "n_low": [25, 18, 9, 3],
    },
    {
        "id": "Design 3",
        "name": "Design 3: Many thin stringers",
        "short": "Design 3 (50->10 str, 275 mm²)",
        "t_le": 0.003,
        "t_te": 0.003,
        "t_u": 0.002,
        "t_l": 0.002,
        "a_s": 0.000275,
        "y_start": [0.0, 5.0, 8.0, 11.0],
        "n_up": [50, 30, 17, 10],
        "n_low": [50, 30, 17, 10],
    },
]


def get_designs() -> list[dict[str, Any]]:
    """Fresh copies of the three designs, extended with the WP5 inputs."""
    designs = copy.deepcopy(_WP4_DESIGNS)
    for d in designs:
        n_sec = len(d["y_start"])
        d["t_le"] = [d["t_le"]] * n_sec   # per-section front spar thickness [m]
        d["t_te"] = [d["t_te"]] * n_sec   # per-section rear spar thickness [m]
        d["ribs"] = rib_layout(DEFAULT_RIB_PITCH, DEFAULT_FORCED_RIBS)
        d["k_v"] = DEFAULT_K_V
        d["edge"] = DEFAULT_EDGE
    return designs
