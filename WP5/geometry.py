"""
WP5 shared geometry helpers: chord, spar heights, enclosed area, rib bays, and
piecewise-constant section properties.

All lengths in metres. The wing box is the trapezoid of WP4 (Reader Fig. 1):
front spar at x/c = 0.15, rear spar at x/c = 0.65, spar heights from the
z/c values in Moment_of_Inertia/constants2.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# ROOT_DIR is the folder holding Moment_of_Inertia/ and the load CSVs: WP4/ next to
# WP5/ in the group workspace, or the repository root if there is no WP4/ folder.
_REPO_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = _REPO_DIR / "WP4" if (_REPO_DIR / "WP4").is_dir() else _REPO_DIR
MOI_DIR = ROOT_DIR / "Moment_of_Inertia"
if str(MOI_DIR) not in sys.path:
    sys.path.append(str(MOI_DIR))  # append: WP5 modules keep priority over WP4 names

# The editor cannot follow the sys.path change above, hence the pyright comments.
import constants2 as con  # noqa: E402  # pyright: ignore[reportMissingImports]
import Chord  # noqa: E402  # pyright: ignore[reportMissingImports]

HALF_SPAN = con.Half_span


def chord(y: np.ndarray | float) -> np.ndarray:
    """Local chord c(y) [m], via Chord.get_local_chord (linear taper)."""
    y_arr = np.atleast_1d(np.asarray(y, dtype=float))
    return np.array([Chord.get_local_chord(float(yi)) for yi in y_arr])


def spar_heights(y: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Front and rear spar web heights h_f, h_r [m] at y."""
    c = chord(y)
    return con.Spar_LE_height * c, con.Spar_TE_height * c


def enclosed_area(y: np.ndarray | float) -> np.ndarray:
    """Enclosed area A_i [m^2] of the single-cell trapezoidal box at y."""
    c = chord(y)
    h_f = con.Spar_LE_height * c
    h_r = con.Spar_TE_height * c
    dx = (con.Spar_TE_pos - con.Spar_LE_pos) * c
    return 0.5 * (h_f + h_r) * dx


def section_index(y: np.ndarray, y_start: list[float]) -> np.ndarray:
    """Index of the piecewise-constant section each y lies in (same scheme as WP4 code)."""
    return np.searchsorted(np.asarray(y_start, dtype=float), np.asarray(y, dtype=float), side="right") - 1


def section_value(y: np.ndarray, y_start: list[float], values: list[float]) -> np.ndarray:
    """Evaluate a piecewise-constant per-section property (e.g. spar thickness) at y."""
    return np.asarray(values, dtype=float)[section_index(y, y_start)]


def rib_layout(
    pitch: float = 0.6,
    forced: tuple[float, ...] = (5.0, 5.177, 8.0, 11.0),
    half_span: float = HALF_SPAN,
) -> np.ndarray:
    """
    Rib stations [m] from root (y = 0) to tip.

    Ribs are forced at the given stations (engine, stringer run-outs). Each
    interval between consecutive forced stations is split into the fewest equal
    bays whose pitch does not exceed `pitch`.
    """
    anchors = np.unique(np.concatenate([[0.0], np.asarray(forced, float), [half_span]]))
    anchors = anchors[(anchors >= 0.0) & (anchors <= half_span)]
    ribs = [anchors[0]]
    for y0, y1 in zip(anchors[:-1], anchors[1:]):
        n = max(1, int(np.ceil((y1 - y0) / pitch - 1e-9)))
        ribs.extend(np.linspace(y0, y1, n + 1)[1:])
    return np.array(ribs)


def bays(ribs: np.ndarray) -> list[tuple[float, float]]:
    """List of (y_in, y_out) bays between consecutive ribs."""
    r = np.asarray(ribs, dtype=float)
    return list(zip(r[:-1], r[1:]))
