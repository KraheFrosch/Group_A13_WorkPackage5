"""
WP5.1 - Shear buckling of the spar webs (Reader Appendix F.1).

Per design, per load case, per spar and per rib bay:

    tau_cr  = pi^2 k_s E / (12 (1 - nu^2)) * (t / b)^2        b = short side of web panel
    tau_app = k_v |V| / (h_f t_f + h_r t_r) + |T| / (2 A_i t_spar)
    MS      = tau_cr / tau_app                                 (failure / applied, not SF)

The applied stress is the maximum inside the bay; tau_cr uses the most
unfavourable bay geometry (largest spar height = inboard rib, thinnest section).

Run:  python WP5/spar_web_buckling.py [--target-sf 1.5]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import geometry as geo  # noqa: E402
from designs import get_designs  # noqa: E402
from geometry import con  # noqa: E402

WP5_DIR = Path(__file__).resolve().parent
OUT_DIR = WP5_DIR / "output"

# ---------------------------------------------------------------------------
# Loads
# ---------------------------------------------------------------------------
# The load CSVs were written by Force_distribution/force_diagrams.py with
# safety_factor = 1.75 (its __main__). They are ULTIMATE loads; no extra SF here.
LOADS_FILE_SF = 1.75
Y_ENGINE = 5.177  # [m], Force_distribution/constants.py: y_engine (shear/torque step)
LOAD_CASES = {
    "n=+2.5": geo.ROOT_DIR / "loads_n=2.5.csv",
    "n=-1.0": geo.ROOT_DIR / "loads_n=-1.csv",
}

# Material (constants2.py)
E, NU, RHO, SIGMA_Y = con.E, con.nu, con.rho, con.sigma_y
TAU_Y = SIGMA_Y / np.sqrt(3.0)              # von Mises shear yield [Pa]
C_PLATE = np.pi**2 * E / (12.0 * (1.0 - NU**2))  # tau_cr = C * k_s * (t/b)^2

N_PER_BAY = 60  # evaluation points per bay for the in-bay maximum


class StepLoad:
    """
    Linear interpolant of a load column that keeps the engine step sharp.

    The CSV grid (dy = 0.073 m) brackets the engine at 5.143 / 5.217 m, so plain
    np.interp would smear the jump over that interval. Here the inboard and
    outboard branches are each extrapolated linearly up to y_engine; a bay
    inboard of the engine reads the inboard branch, a bay outboard the outboard one.
    """

    def __init__(self, y: np.ndarray, v: np.ndarray, y_step: float):
        def extend(ys, vs, at_end: bool):
            if at_end:
                slope = (vs[-1] - vs[-2]) / (ys[-1] - ys[-2])
                return np.append(ys, y_step), np.append(vs, vs[-1] + slope * (y_step - ys[-1]))
            slope = (vs[1] - vs[0]) / (ys[1] - ys[0])
            return np.insert(ys, 0, y_step), np.insert(vs, 0, vs[0] + slope * (y_step - ys[0]))

        inb, outb = y < y_step, y > y_step
        self.y_step = y_step
        self.inboard = extend(y[inb], v[inb], at_end=True)
        self.outboard = extend(y[outb], v[outb], at_end=False)

    def __call__(self, yq: np.ndarray, side: str) -> np.ndarray:
        ys, vs = self.inboard if side == "in" else self.outboard
        return np.interp(yq, ys, vs)


def load_case(path: Path, scale: float = 1.0) -> dict[str, Any]:
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    y, S, T = data[:, 0], data[:, 1] * scale, data[:, 3] * scale
    return {"y": y, "S": StepLoad(y, S, Y_ENGINE), "T": StepLoad(y, T, Y_ENGINE), "S_raw": S, "T_raw": T}


def load_all_cases(scale: float = 1.0) -> dict[str, dict[str, Any]]:
    return {name: load_case(p, scale) for name, p in LOAD_CASES.items()}


# ---------------------------------------------------------------------------
# Buckling formulas
# ---------------------------------------------------------------------------
def k_s(a_over_b: np.ndarray | float, edge: str = "hinged") -> np.ndarray:
    """Shear buckling coefficient, closed-form fit of Reader Fig. 16 (Bruhn). a/b >= 1."""
    r = np.maximum(np.asarray(a_over_b, dtype=float), 1.0)
    if edge == "hinged":
        return 5.35 + 4.00 / r**2
    if edge == "clamped":
        return 8.98 + 5.60 / r**2
    raise ValueError(f"Unknown edge condition '{edge}' (use 'hinged' or 'clamped').")


def tau_critical(t: float, b: float, ks: float) -> float:
    return C_PLATE * ks * (t / b) ** 2


def web_stresses(V, T, h_f, h_r, A_i, t_f, t_r, k_v):
    """Applied shear stress in front and rear web [Pa] (|V|, |T|, torsion added to both)."""
    tau_shear = k_v * np.abs(V) / (h_f * t_f + h_r * t_r)
    q_T = np.abs(T) / (2.0 * A_i)
    return tau_shear + q_T / t_f, tau_shear + q_T / t_r


# ---------------------------------------------------------------------------
# Per-bay analysis
# ---------------------------------------------------------------------------
def _bay_side(y_in: float, y_out: float) -> str:
    return "in" if 0.5 * (y_in + y_out) < Y_ENGINE else "out"


def analyse_design(design: dict[str, Any], cases: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per (bay, load case, spar)."""
    rows: list[dict[str, Any]] = []
    edge, k_v = design["edge"], design["k_v"]
    for i_bay, (y_in, y_out) in enumerate(geo.bays(design["ribs"])):
        yb = np.linspace(y_in, y_out, N_PER_BAY)
        h_f, h_r = geo.spar_heights(yb)
        A_i = geo.enclosed_area(yb)
        # thickness from the bay interior: a rib on a section boundary belongs to both bays
        y_sec = np.clip(yb, y_in + 1e-9, y_out - 1e-9)
        t_f = geo.section_value(y_sec, design["y_start"], design["t_le"])
        t_r = geo.section_value(y_sec, design["y_start"], design["t_te"])
        pitch = y_out - y_in
        side = _bay_side(y_in, y_out)

        for case_name, case in cases.items():
            V = case["S"](yb, side)
            T = case["T"](yb, side)
            tau = dict(zip(("front", "rear"), web_stresses(V, T, h_f, h_r, A_i, t_f, t_r, k_v)))
            for spar, h, t in (("front", h_f, t_f), ("rear", h_r, t_r)):
                h_max, t_min = float(h.max()), float(t.min())
                a, b = max(pitch, h_max), min(pitch, h_max)
                ks = float(k_s(a / b, edge))
                tcr = tau_critical(t_min, b, ks)
                i_crit = int(np.argmax(tau[spar]))
                tapp = float(tau[spar][i_crit])
                rows.append({
                    "bay": i_bay, "y_in": y_in, "y_out": y_out, "case": case_name, "spar": spar,
                    "t": t_min, "h_max": h_max, "a": a, "b": b, "a_over_b": a / b, "k_s": ks,
                    "tau_cr": tcr, "tau_app": tapp, "y_crit": float(yb[i_crit]),
                    "MS": tcr / tapp, "MS_yield": TAU_Y / tapp,
                })
    return rows


# ---------------------------------------------------------------------------
# Sizing helper
# ---------------------------------------------------------------------------
def bay_thickness_requirements(design: dict[str, Any], cases: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Per bay, the web thickness (t_f = t_r = t) at which each criterion is exactly met.

    With t_f = t_r = t:  tau_app = q / t,  q = k_v|V|/(h_f+h_r) + |T|/(2 A_i)
    buckling MS = 1  ->  t = (q_max b^2 / (C k_s))^(1/3)   (a, b, k_s do not depend on t)
    shear yield      ->  t = q_max / tau_y
    q_max is the largest q in the bay over both load cases.
    """
    reqs = []
    for y_in, y_out in geo.bays(design["ribs"]):
        yb = np.linspace(y_in, y_out, N_PER_BAY)
        h_f, h_r = geo.spar_heights(yb)
        A_i = geo.enclosed_area(yb)
        side = _bay_side(y_in, y_out)
        q_max = max(
            float(np.max(design["k_v"] * np.abs(c["S"](yb, side)) / (h_f + h_r)
                         + np.abs(c["T"](yb, side)) / (2.0 * A_i)))
            for c in cases.values()
        )
        rec = {"y_in": y_in, "y_out": y_out, "q_max": q_max, "t_yield": q_max / TAU_Y}
        pitch = y_out - y_in
        for spar, h in (("front", float(h_f.max())), ("rear", float(h_r.max()))):
            a, b = max(pitch, h), min(pitch, h)
            rec[f"t_buck_{spar}"] = (q_max * b**2 / (C_PLATE * float(k_s(a / b, design["edge"])))) ** (1 / 3)
        reqs.append(rec)
    return reqs


def size_spars(
    design: dict[str, Any],
    cases: dict[str, dict[str, Any]],
    t_min: float = 0.002,
    t_round: float = 0.0005,
    include_yield: bool = True,
) -> tuple[list[float], list[float]]:
    """
    Minimum spar web thickness per section (t_f = t_r) such that MS >= 1 in every bay.
    Each bay's requirement applies to every section the bay overlaps; then the
    minimum gauge is applied and the result is rounded up to t_round.
    """
    y_start = list(design["y_start"]) + [geo.HALF_SPAN]
    t_req = np.zeros(len(design["y_start"]))
    for r in bay_thickness_requirements(design, cases):
        t_bay = max(r["t_buck_front"], r["t_buck_rear"], r["t_yield"] if include_yield else 0.0)
        for s in range(len(t_req)):
            if r["y_in"] < y_start[s + 1] and r["y_out"] > y_start[s]:
                t_req[s] = max(t_req[s], t_bay)

    t_req = np.maximum(t_req, t_min)
    if t_round > 0:
        t_req = np.ceil(t_req / t_round - 1e-9) * t_round
    return t_req.tolist(), t_req.tolist()


def spar_mass(design: dict[str, Any]) -> float:
    """Half-wing mass of both spar webs [kg], exact for linear chord and piecewise t."""
    edges = list(design["y_start"]) + [geo.HALF_SPAN]
    m = 0.0
    for s, (y0, y1) in enumerate(zip(edges[:-1], edges[1:])):
        c_int = 0.5 * (geo.chord(y0)[0] + geo.chord(y1)[0]) * (y1 - y0)  # integral of c dy
        m += RHO * c_int * (design["t_le"][s] * con.Spar_LE_height + design["t_te"][s] * con.Spar_TE_height)
    return m


# ---------------------------------------------------------------------------
# Verification against handover section 7 (root, k_v = 1.5, hinged, t = 3 mm)
# ---------------------------------------------------------------------------
def verify_root(cases: dict[str, dict[str, Any]]) -> None:
    y0 = np.array([0.0])
    c = geo.chord(y0)[0]
    h_f, h_r = (h[0] for h in geo.spar_heights(y0))
    A_i = geo.enclosed_area(y0)[0]
    t, k_v = 0.003, 1.5
    V = cases["n=+2.5"]["S"](y0, "in")[0]
    T = cases["n=+2.5"]["T"](y0, "in")[0]
    tau_ave = V / (h_f * t + h_r * t)
    tau_tor = T / (2 * A_i * t)
    tau_app = web_stresses(V, T, h_f, h_r, A_i, t, t, k_v)[0]
    ab = 0.6 / h_f
    ks = float(k_s(ab))
    tcr = tau_critical(t, h_f, ks)
    Vn = cases["n=-1.0"]["S"](y0, "in")[0]
    Tn = cases["n=-1.0"]["T"](y0, "in")[0]
    tau_app_neg = web_stresses(Vn, Tn, h_f, h_r, A_i, t, t, k_v)[0]
    q = k_v * V / (h_f + h_r) + T / (2 * A_i)
    t_req = {p: (q * min(p, h_f) ** 2 / (C_PLATE * float(k_s(max(p, h_f) / min(p, h_f))))) ** (1 / 3)
             for p in (0.6, 0.3)}

    checks = [
        ("chord c [m]", c, 4.64),
        ("h_f [m]", h_f, 0.4464),
        ("h_r [m]", h_r, 0.4065),
        ("A_i [m^2]", A_i, 0.9893),
        ("V [kN]", V / 1e3, 753.8),
        ("T [kN m]", T / 1e3, 320.5),
        ("tau_ave [MPa]", tau_ave / 1e6, 294.6),
        ("torsion part [MPa]", tau_tor / 1e6, 54.0),
        ("tau_app n=+2.5 [MPa]", tau_app / 1e6, 495.9),
        ("a/b (pitch 0.6 m)", ab, 1.34),
        ("k_s", ks, 7.56),
        ("tau_cr [MPa]", tcr / 1e6, 22.7),
        ("MS", tcr / tau_app, 0.05),
        ("tau_app n=-1.0 [MPa]", tau_app_neg / 1e6, 215.0),
        ("t for MS=1, pitch 0.6 m [mm]", t_req[0.6] * 1e3, 8.4),
        ("t for MS=1, pitch 0.3 m [mm]", t_req[0.3] * 1e3, 6.6),
    ]
    print("Root verification vs handover section 7 (front spar, t = 3 mm, k_v = 1.5, hinged)")
    print(f"  {'quantity':32s} {'code':>10s} {'handover':>10s}  rel.diff")
    ok = True
    for name, got, ref in checks:
        rel = abs(got - ref) / abs(ref)
        # handover values are rounded to the printed digits; allow that rounding
        tol = max(0.005, 0.5 * 10 ** -(len(str(ref).split(".")[-1])) / abs(ref) * 1.01)
        flag = "ok" if rel <= tol else "MISMATCH"
        ok &= rel <= tol
        print(f"  {name:32s} {got:10.4g} {ref:10.4g}  {rel*100:5.2f}%  {flag}")
    if not ok:
        raise AssertionError("Root values do not match handover section 7.")
    print("  -> all root values match.\n")


# ---------------------------------------------------------------------------
# Output: tables
# ---------------------------------------------------------------------------
CSV_FIELDS = [
    ("bay", "bay", "{:d}"), ("y_in_m", "y_in", "{:.4f}"), ("y_out_m", "y_out", "{:.4f}"),
    ("load_case", "case", "{}"), ("spar", "spar", "{}"), ("t_mm", "t", "mm"),
    ("h_max_m", "h_max", "{:.4f}"), ("a_m", "a", "{:.4f}"), ("b_m", "b", "{:.4f}"),
    ("a_over_b", "a_over_b", "{:.3f}"), ("k_s", "k_s", "{:.3f}"), ("tau_cr_MPa", "tau_cr", "MPa"),
    ("tau_app_MPa", "tau_app", "MPa"), ("y_crit_m", "y_crit", "{:.4f}"),
    ("MS", "MS", "{:.4f}"), ("MS_yield", "MS_yield", "{:.4f}"),
]


def write_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([h for h, _, _ in CSV_FIELDS])
        for r in rows:
            out = []
            for _, key, fmt in CSV_FIELDS:
                v = r[key]
                out.append(f"{v*1e3:.2f}" if fmt == "mm" else f"{v/1e6:.3f}" if fmt == "MPa" else fmt.format(v))
            w.writerow(out)
    return path


def write_requirements_csv(reqs: list[dict[str, Any]], sized: dict[str, Any], path: Path) -> Path:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bay", "y_in_m", "y_out_m", "q_max_kN_per_m", "t_req_buckling_front_mm",
                    "t_req_buckling_rear_mm", "t_req_shear_yield_mm", "t_chosen_mm"])
        for i, r in enumerate(reqs):
            y_mid = np.array([0.5 * (r["y_in"] + r["y_out"])])
            t_ch = geo.section_value(y_mid, sized["y_start"], sized["t_le"])[0]
            w.writerow([i, f"{r['y_in']:.4f}", f"{r['y_out']:.4f}", f"{r['q_max']/1e3:.2f}",
                        f"{r['t_buck_front']*1e3:.3f}", f"{r['t_buck_rear']*1e3:.3f}",
                        f"{r['t_yield']*1e3:.3f}", f"{t_ch*1e3:.2f}"])
    return path


SUMMARY_FIELDS = ["design", "spars", "t_front_mm", "t_rear_mm", "min_MS", "critical_spar", "critical_case",
                  "critical_bay_y_in_m", "critical_bay_y_out_m", "min_MS_shear_yield", "bays_MS_below_1",
                  "n_bays", "spar_web_mass_kg"]


def write_summary_csv(summary: list[dict[str, Any]], path: Path) -> Path:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)
    return path


# ---------------------------------------------------------------------------
# Output: figures
# ---------------------------------------------------------------------------
SPAR_COLORS = {"front": "#257de0", "rear": "#f47230"}   # categorical slots 1, 2
DESIGN_COLORS = ["#257de0", "#f47230", "#00b894"]        # categorical slots 1, 2, 3
DESIGN_LINES = [("-", 3.4), ("--", 2.2), (":", 1.6)]     # so coinciding designs stay visible
CASE_STYLES = {"n=+2.5": "-", "n=-1.0": "--"}
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
MS_CAP = 100.0


def _style_axes(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)


def _ribs_and_engine(ax: plt.Axes, ribs: np.ndarray) -> None:
    for r in ribs[1:-1]:
        ax.axvline(r, color=GRID, linewidth=0.6, zorder=0)
    ax.axvline(Y_ENGINE, color=INK_2, linewidth=1.0, linestyle=":", zorder=1)
    ax.set_xlim(0.0, ribs[-1])


def _engine_legend_entry() -> tuple[Any, str]:
    return plt.Line2D([], [], color=INK_2, linestyle=":", linewidth=1.0), f"Engine rib (y = {Y_ENGINE:.3f} m)"


def _ms_axis(ax: plt.Axes, ms_min: float, ribs: np.ndarray) -> None:
    ax.axhline(1.0, color=INK, linewidth=1.2, linestyle=(0, (6, 3)), zorder=1)
    ax.text(ribs[-1], 1.0, "  MS = 1", va="center", ha="left", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(min(0.5, 10 ** np.floor(np.log10(ms_min))), MS_CAP)
    ax.set_ylabel("Margin of safety  τ_cr / τ_applied  [-]", color=INK)


def _finish(fig: plt.Figure, path: Path, dpi: int, note: str = "") -> Path:
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=INK_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_ms(design: dict[str, Any], rows: list[dict[str, Any]], path: Path, subtitle: str, dpi: int) -> Path:
    """Deliverable WP5.1 c: spanwise MS per bay, both spars, both load cases."""
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    edges = np.asarray(design["ribs"])
    for spar in ("front", "rear"):
        for case in CASE_STYLES:
            ms = np.array([r["MS"] for r in rows if r["spar"] == spar and r["case"] == case])
            ax.stairs(np.minimum(ms, MS_CAP * 1.5), edges, color=SPAR_COLORS[spar], linestyle=CASE_STYLES[case],
                      linewidth=2.0, label=f"{spar.capitalize()} spar, {case}", baseline=None)
    _ribs_and_engine(ax, edges)
    ms_all = np.array([r["MS"] for r in rows])
    _ms_axis(ax, ms_all.min(), edges)

    crit = min(rows, key=lambda r: r["MS"])
    ax.annotate(
        f"min MS = {crit['MS']:.2f}\n{crit['spar']} spar, {crit['case']}\nbay {crit['y_in']:.2f}–{crit['y_out']:.2f} m",
        xy=(0.5 * (crit["y_in"] + crit["y_out"]), crit["MS"]), xytext=(18, -6), textcoords="offset points",
        fontsize=8.5, color=INK, va="top", arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8),
    )
    ax.set_xlabel("Spanwise location y [m]", color=INK)
    ax.set_title(f"Spar web shear buckling — {design['name']}\n{subtitle}", fontsize=11, color=INK, loc="left")
    _style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    h, l = _engine_legend_entry()
    ax.legend(handles + [h], labels + [l], loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    note = "Thin grey verticals: ribs. "
    if ms_all.max() > MS_CAP:
        note += f"Bays with MS > {MS_CAP:g} (near tip) drawn at the top edge."
    return _finish(fig, path, dpi, note)


def plot_stress(design: dict[str, Any], rows: list[dict[str, Any]], path: Path, subtitle: str, dpi: int) -> Path:
    """Applied vs critical (and yield) web shear stress per bay, one panel per spar."""
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.0), sharex=True)
    edges = np.asarray(design["ribs"])
    y_top = 0.0
    for ax, spar in zip(axes, ("front", "rear")):
        for case, ls in CASE_STYLES.items():
            tapp = np.array([r["tau_app"] for r in rows if r["spar"] == spar and r["case"] == case]) / 1e6
            y_top = max(y_top, tapp.max())
            ax.stairs(tapp, edges, color=SPAR_COLORS[spar], linestyle=ls, linewidth=2.0,
                      label=f"Applied τ, {case}", baseline=None)
        tcr = np.array([r["tau_cr"] for r in rows if r["spar"] == spar and r["case"] == "n=+2.5"]) / 1e6
        ax.stairs(tcr, edges, color=INK, linewidth=2.2, label="Critical buckling stress τ_cr", baseline=None)
        ax.axhline(TAU_Y / 1e6, color=INK_2, linestyle="-.", linewidth=1.2,
                   label=f"Shear yield τ_y = σ_y/√3 = {TAU_Y/1e6:.0f} MPa")
        _ribs_and_engine(ax, edges)
        _style_axes(ax)
        ax.set_ylabel(f"{spar.capitalize()} spar web\nshear stress [MPa]", color=INK)
    ylim = 1.2 * max(y_top, TAU_Y / 1e6)
    for ax in axes:
        ax.set_ylim(0.0, ylim)
    axes[0].set_title(f"Spar web shear stress per bay — {design['name']}\n{subtitle}",
                      fontsize=11, color=INK, loc="left")
    axes[1].set_xlabel("Spanwise location y [m]", color=INK)
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        h, l = _engine_legend_entry()
        ax.legend(handles + [h], labels + [l], loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5,
                  frameon=False)
    return _finish(fig, path, dpi,
                   "MS = τ_cr / τ_applied: the web buckles where an applied line rises above τ_cr. "
                   f"τ_cr above {ylim:.0f} MPa (outboard bays) runs off the top.")


def plot_thickness(design: dict[str, Any], sized: dict[str, Any], reqs: list[dict[str, Any]], path: Path,
                   subtitle: str, dpi: int) -> Path:
    """Required web thickness per bay vs the chosen per-section thickness."""
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    edges = np.asarray(design["ribs"])
    t = {k: np.array([r[k] for r in reqs]) * 1e3 for k in ("t_buck_front", "t_buck_rear", "t_yield")}
    ax.stairs(t["t_buck_front"], edges, color=SPAR_COLORS["front"], linewidth=2.0,
              label="Required for buckling, front spar (MS = 1)", baseline=None)
    ax.stairs(t["t_buck_rear"], edges, color=SPAR_COLORS["rear"], linewidth=2.0,
              label="Required for buckling, rear spar (MS = 1)", baseline=None)
    ax.stairs(t["t_yield"], edges, color=INK_2, linestyle="-.", linewidth=1.4,
              label="Required for shear yield", baseline=None)
    sec_edges = np.array(list(sized["y_start"]) + [geo.HALF_SPAN])
    ax.stairs(np.array(sized["t_le"]) * 1e3, sec_edges, color=INK, linewidth=2.8,
              label="Chosen thickness, front = rear (per section)", baseline=None)
    for y0, y1, tt in zip(sec_edges[:-1], sec_edges[1:], sized["t_le"]):
        ax.text(0.5 * (y0 + y1), tt * 1e3, f"{tt*1e3:.1f} mm", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.axhline(design["t_le"][0] * 1e3, color=INK_2, linestyle=(0, (2, 2)), linewidth=1.0,
               label=f"WP4 thickness ({design['t_le'][0]*1e3:.0f} mm)")
    _ribs_and_engine(ax, edges)
    _style_axes(ax)
    ax.set_ylim(0.0, 1.2 * max(np.max(sized["t_le"]) * 1e3, t["t_buck_front"].max()))
    ax.set_xlabel("Spanwise location y [m]", color=INK)
    ax.set_ylabel("Spar web thickness [mm]", color=INK)
    ax.set_title(f"Spar web sizing — {design['name']}\n{subtitle}", fontsize=11, color=INK, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    h, l = _engine_legend_entry()
    ax.legend(handles + [h], labels + [l], loc="upper right", fontsize=8, frameon=False)
    return _finish(fig, path, dpi, "Per bay: thickness at which MS = 1 (both load cases). "
                                   "Chosen = max over the section's bays, min gauge, rounded up.")


def plot_ms_overview(results: list[tuple[dict[str, Any], list[dict[str, Any]]]], path: Path, subtitle: str,
                     dpi: int) -> Path:
    """Governing MS per bay (lowest over spars and load cases), all designs on one axis."""
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    gov = []
    for i, (design, rows) in enumerate(results):
        n_bay = len(design["ribs"]) - 1
        ms = np.array([min(r["MS"] for r in rows if r["bay"] == b) for b in range(n_bay)])
        gov.append((np.asarray(design["ribs"]), ms))
        ls, lw = DESIGN_LINES[i % len(DESIGN_LINES)]
        ax.stairs(np.minimum(ms, MS_CAP * 1.5), design["ribs"], color=DESIGN_COLORS[i % len(DESIGN_COLORS)],
                  linestyle=ls, linewidth=lw, label=f"{design['short']} (min {ms.min():.2f})", baseline=None)
    ribs0 = gov[0][0]
    _ribs_and_engine(ax, ribs0)
    _ms_axis(ax, min(g[1].min() for g in gov), ribs0)
    ax.set_xlabel("Spanwise location y [m]", color=INK)
    ax.set_title(f"Spar web shear buckling — governing MS per bay, all designs\n{subtitle}",
                 fontsize=11, color=INK, loc="left")
    _style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    h, l = _engine_legend_entry()
    ax.legend(handles + [h], labels + [l], loc="upper left", fontsize=8.5, frameon=False)
    same = all(np.array_equal(g[0], ribs0) and np.allclose(g[1], gov[0][1]) for g in gov)
    note = "Governing = lowest MS over front/rear spar and both load cases. "
    if same:
        note += "All designs have the same spar webs and ribs here, so their curves coincide."
    return _finish(fig, path, dpi, note)


def plot_ks(results: list[tuple[dict[str, Any], list[dict[str, Any]]]], path: Path, dpi: int) -> Path:
    """k_s(a/b) fit used for Reader Fig. 16, with the operating point of every bay."""
    pts = {(r["spar"], round(r["a_over_b"], 6), round(r["k_s"], 6)) for _, rows in results for r in rows}
    ar_max = max(6.0, max(p[1] for p in pts) * 1.05)
    ar = np.linspace(1.0, ar_max, 400)
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.axvspan(5.0, ar_max, color="#f4f4f4", zorder=0)
    ax.text(5.08, 14.6, "Beyond Reader Fig. 16 (a/b > 5):\nfit extrapolated", fontsize=8, color=INK_2, va="top")
    ax.plot(ar, k_s(ar, "clamped"), color=INK_2, linestyle="--", linewidth=1.6, label="Clamped edges: 8.98 + 5.60/(a/b)²")
    ax.plot(ar, k_s(ar, "hinged"), color=INK, linewidth=2.0, label="Hinged edges: 5.35 + 4.00/(a/b)²  (used)")
    for spar, marker in (("front", "o"), ("rear", "s")):
        xs = [p[1] for p in pts if p[0] == spar]
        ys = [p[2] for p in pts if p[0] == spar]
        ax.scatter(xs, ys, s=42, marker=marker, color=SPAR_COLORS[spar], edgecolors="white", linewidths=1.0,
                   zorder=3, label=f"Bays, {spar} spar web")
    ax.set_xlim(1.0, ar_max)
    ax.set_ylim(4.5, 15.5)
    ax.set_xlabel("Panel aspect ratio a/b [-]  (a = long side, b = short side)", color=INK)
    ax.set_ylabel("Shear buckling coefficient k_s [-]", color=INK)
    ax.set_title("Shear buckling coefficient — fit of Reader Fig. 16 (Bruhn) and the bays analysed",
                 fontsize=11, color=INK, loc="left")
    _style_axes(ax)
    ax.legend(loc="upper right", bbox_to_anchor=(0.62, 1.0), fontsize=8.5, frameon=False)
    return _finish(fig, path, dpi, "Each marker is one rib bay: its a/b follows from the rib pitch and the spar height.")


def root_pitch_sweep(design: dict[str, Any], cases: dict[str, dict[str, Any]],
                     pitches: np.ndarray) -> list[dict[str, Any]]:
    """Required web thickness in the root bay (y = 0 to pitch) for a range of rib pitches."""
    rows = []
    for p in pitches:
        trial = dict(design, ribs=np.array([0.0, float(p)]))
        rec = bay_thickness_requirements(trial, cases)[0]
        rows.append({"pitch_m": float(p), "t_buck_front": rec["t_buck_front"], "t_buck_rear": rec["t_buck_rear"],
                     "t_yield": rec["t_yield"]})
    return rows


def write_pitch_sweep_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rib_pitch_m", "t_buckling_front_mm", "t_buckling_rear_mm", "t_shear_yield_mm", "t_required_mm"])
        for r in rows:
            t_req = max(r["t_buck_front"], r["t_buck_rear"], r["t_yield"])
            w.writerow([f"{r['pitch_m']:.3f}", f"{r['t_buck_front']*1e3:.3f}", f"{r['t_buck_rear']*1e3:.3f}",
                        f"{r['t_yield']*1e3:.3f}", f"{t_req*1e3:.3f}"])
    return path


def plot_pitch_tradeoff(design: dict[str, Any], rows: list[dict[str, Any]], path: Path, subtitle: str,
                        dpi: int) -> Path:
    """Rib pitch vs required root web thickness (MS = 1): the rib spacing trade-off."""
    p = np.array([r["pitch_m"] for r in rows])
    t_b = np.array([max(r["t_buck_front"], r["t_buck_rear"]) for r in rows]) * 1e3
    t_y = rows[0]["t_yield"] * 1e3
    h_f = float(geo.spar_heights(np.array([0.0]))[0][0])
    p_design = float(np.diff(design["ribs"])[0])

    def t_at(x: float) -> float:
        return float(np.interp(x, p, t_b))

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(p, t_b, color=SPAR_COLORS["front"], linewidth=2.0, label="Shear buckling, MS = 1 (front spar governs)")
    ax.axhline(t_y, color=INK_2, linewidth=1.4, linestyle="--",
               label=f"Shear yield, MS = 1: {t_y:.1f} mm (independent of rib pitch)")
    ax.axvline(h_f, color=GRID, linewidth=1.2, zorder=0)
    ax.text(h_f, 0.25, f"rib pitch = spar height ({h_f:.3f} m)", fontsize=8, color=INK_2, va="bottom",
            ha="center", backgroundcolor="white")
    ax.text(h_f - 0.015, 1.0, "← short side b = rib pitch", fontsize=8, color=INK_2, va="bottom", ha="right")
    ax.text(h_f + 0.015, 1.0, "short side b = spar height →", fontsize=8, color=INK_2, va="bottom", ha="left")

    for x in (0.3, 0.6):
        ax.scatter([x], [t_at(x)], s=48, color=SPAR_COLORS["front"], edgecolors="white", linewidths=1.5, zorder=4)
        ax.annotate(f"{x:.1f} m → {t_at(x):.1f} mm", (x, t_at(x)), xytext=(10, -14), textcoords="offset points",
                    ha="left", fontsize=8.5, color=INK)
    ax.scatter([p_design], [t_at(p_design)], s=60, marker="D", color=INK, edgecolors="white", linewidths=1.5,
               zorder=5, label=f"Chosen layout: root bay {p_design:.3f} m → {t_at(p_design):.1f} mm")

    ax.set_xlim(p[0], p[-1])
    ax.set_ylim(0.0, float(t_b.max()) * 1.08)
    ax.set_xlabel("Rib pitch at the root [m]", color=INK)
    ax.set_ylabel("Web thickness needed at the root [mm]", color=INK)
    ax.set_title("Rib spacing trade-off: closer ribs allow a thinner spar web", fontsize=11, color=INK, loc="left", pad=20)
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom")
    _style_axes(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.16), fontsize=8.5, frameon=False)
    return _finish(fig, path, dpi, "Required thickness = the higher of the two lines. Below the crossing, shear yield "
                                   "governs and closer ribs no longer save web material.")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _fmt_t(ts: list[float]) -> str:
    return "/".join(f"{t*1e3:.1f}" for t in ts) + " mm"


def summarise(label: str, design: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    crit = min(rows, key=lambda r: r["MS"])
    crit_y = min(rows, key=lambda r: r["MS_yield"])
    n_fail = len({r["bay"] for r in rows if r["MS"] < 1.0})
    n_bays = len(design["ribs"]) - 1
    mass = spar_mass(design)
    print(f"  [{label}] t_front = {_fmt_t(design['t_le'])}, t_rear = {_fmt_t(design['t_te'])} "
          f"(sections from y = {design['y_start']} m)")
    print(f"      min MS buckling = {crit['MS']:.3f}  ({crit['spar']} spar, {crit['case']}, "
          f"bay {crit['y_in']:.3f}-{crit['y_out']:.3f} m, tau_app = {crit['tau_app']/1e6:.1f} MPa, "
          f"tau_cr = {crit['tau_cr']/1e6:.1f} MPa)")
    print(f"      min MS shear yield = {crit_y['MS_yield']:.3f}  (tau_y = {TAU_Y/1e6:.1f} MPa)")
    print(f"      bays with MS < 1: {n_fail} of {n_bays}")
    print(f"      spar web mass (half wing) = {mass:.1f} kg")
    return {
        "design": design["id"], "spars": label,
        "t_front_mm": "/".join(f"{t*1e3:.1f}" for t in design["t_le"]),
        "t_rear_mm": "/".join(f"{t*1e3:.1f}" for t in design["t_te"]),
        "min_MS": f"{crit['MS']:.3f}", "critical_spar": crit["spar"], "critical_case": crit["case"],
        "critical_bay_y_in_m": f"{crit['y_in']:.3f}", "critical_bay_y_out_m": f"{crit['y_out']:.3f}",
        "min_MS_shear_yield": f"{crit_y['MS_yield']:.3f}", "bays_MS_below_1": n_fail, "n_bays": n_bays,
        "spar_web_mass_kg": f"{mass:.1f}",
    }


def write_readme(out: Path, manifest: list[tuple[str, Path, str, str]], summary: list[dict[str, Any]],
                 settings: dict[str, str]) -> Path:
    """Generated index of this run's outputs."""
    lines = [
        "# WP5.1 Spar web shear buckling: outputs",
        "",
        "Generated by `WP5/spar_web_buckling.py`; rerun the script to refresh. "
        "Method and assumptions are in `WP5/README.md`.",
        "",
        "## Run settings",
        "",
        *[f"- {k}: {v}" for k, v in settings.items()],
        "",
        "## Results",
        "",
        "| Design | Spars | t front, root to tip [mm] | t rear [mm] | min MS | where | min MS yield | bays MS < 1 | spar web mass [kg] |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['design']} | {s['spars']} | {s['t_front_mm']} | {s['t_rear_mm']} | {s['min_MS']} | "
            f"{s['critical_spar']} spar, {s['critical_case']}, bay {s['critical_bay_y_in_m']}-{s['critical_bay_y_out_m']} m | "
            f"{s['min_MS_shear_yield']} | {s['bays_MS_below_1']} of {s['n_bays']} | {s['spar_web_mass_kg']} |"
        )
    lines += ["", "## Files", ""]
    for group in dict.fromkeys(g for g, *_ in manifest):
        lines += [f"### {group}", "", "| File | What it shows | Reader deliverable |", "|---|---|---|"]
        for g, p, what, deliv in manifest:
            if g == group:
                lines.append(f"| [{p.relative_to(out).as_posix()}]({p.relative_to(out).as_posix()}) | {what} | {deliv} |")
        lines.append("")
    path = out / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WP5.1 spar web shear buckling.")
    p.add_argument("--target-sf", type=float, default=None,
                   help=f"Rescale the CSV loads from SF = {LOADS_FILE_SF:g} to this SF (default: use CSV as-is).")
    p.add_argument("--t-min", type=float, default=2.0, help="Minimum gauge for sizing [mm] (default 2.0).")
    p.add_argument("--t-round", type=float, default=0.5, help="Round sized thickness up to this step [mm] (default 0.5).")
    p.add_argument("--no-yield", action="store_true", help="Size for buckling only (ignore shear yield).")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(errors="replace")  # Windows cp1252 console
    scale = 1.0 if args.target_sf is None else args.target_sf / LOADS_FILE_SF
    sf_used = LOADS_FILE_SF * scale
    print(f"Loads: {', '.join(p.name for p in LOAD_CASES.values())} - ultimate, written with SF = {LOADS_FILE_SF:g}"
          + (f"; rescaled x{scale:.4f} to SF = {sf_used:g}" if scale != 1.0 else " (used as-is)"))
    print(f"Material: E = {E/1e9:g} GPa, nu = {NU:g}, tau_y = sigma_y/sqrt(3) = {TAU_Y/1e6:.1f} MPa\n")

    verify_root(load_all_cases(1.0))  # handover numbers are for the CSV as-is
    cases = load_all_cases(scale)

    sf_tag = "" if scale == 1.0 else f"_SF{sf_used:g}"
    out = OUT_DIR / f"spar_web_buckling{sf_tag}"
    fig_dir, tab_dir = out / "figures", out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    loads_txt = f"ultimate, SF = {sf_used:g}"
    manifest: list[tuple[str, Path, str, str]] = []
    summary: list[dict[str, Any]] = []
    res_sized, res_wp4 = [], []
    D_MS = "WP5.1 c (spanwise MS plot per design)"
    D_METHOD = "WP5.1 b (how the failure stress is computed)"
    D_TRADE = "WP5.3 d (sizing / trade-off input)"

    for design in get_designs():
        tag = design["id"].lower().replace(" ", "")
        print(f"{design['name']}  (k_v = {design['k_v']}, {design['edge']} edges, "
              f"{len(design['ribs']) - 1} bays, max pitch {np.diff(design['ribs']).max():.3f} m)")

        rows_wp4 = analyse_design(design, cases)
        summary.append(summarise("WP4 (3 mm)", design, rows_wp4))
        res_wp4.append((design, rows_wp4))

        sized = dict(design)
        sized["t_le"], sized["t_te"] = size_spars(design, cases, args.t_min / 1e3, args.t_round / 1e3,
                                                  include_yield=not args.no_yield)
        rows = analyse_design(sized, cases)
        summary.append(summarise("sized", sized, rows))
        print(f"      mass change vs WP4 spars = {spar_mass(sized) - spar_mass(design):+.1f} kg\n")
        res_sized.append((sized, rows))
        reqs = bay_thickness_requirements(design, cases)

        sub = f"Sized spars t = {_fmt_t(sized['t_le'])} (root→tip sections), {loads_txt}"
        manifest += [
            ("Report figures", plot_ms(sized, rows, fig_dir / f"fig1_MS_per_bay_{tag}.png", sub, args.dpi),
             f"{design['id']}, sized spars: MS per bay for front/rear spar and both load cases", D_MS),
            ("Report figures", plot_stress(sized, rows, fig_dir / f"fig2_stress_per_bay_{tag}.png", sub, args.dpi),
             f"{design['id']}, sized spars: applied vs critical buckling stress vs shear yield per bay", D_METHOD),
            ("Report figures", plot_thickness(design, sized, reqs, fig_dir / f"fig3_thickness_sizing_{tag}.png",
                                              f"Rib pitch ≤ {np.diff(design['ribs']).max():.2f} m, min gauge "
                                              f"{args.t_min:g} mm, rounded up to {args.t_round:g} mm, {loads_txt}",
                                              args.dpi),
             f"{design['id']}: required web thickness per bay and the chosen per-section thickness", D_TRADE),
            ("Supporting figures", plot_ms(design, rows_wp4, fig_dir / f"fig6_MS_per_bay_{tag}_WP4_spars.png",
                                           f"WP4 spars (t = 3 mm), {loads_txt}", args.dpi),
             f"{design['id']}, WP4 spars (3 mm): why the spars had to be resized", "WP5.3 d (motivation for resizing)"),
            ("Tables", write_csv(rows, tab_dir / f"MS_per_bay_{tag}.csv"),
             f"{design['id']}, sized spars: per bay, spar and load case: a, b, a/b, k_s, τ_cr, τ_app, MS, MS_yield",
             "data behind fig1/fig2"),
            ("Tables", write_csv(rows_wp4, tab_dir / f"MS_per_bay_{tag}_WP4_spars.csv"),
             f"{design['id']}, WP4 spars: same columns", "data behind fig6"),
            ("Tables", write_requirements_csv(reqs, sized, tab_dir / f"thickness_requirements_{tag}.csv"),
             f"{design['id']}: required thickness per bay (buckling front/rear, yield) and chosen thickness",
             "data behind fig3"),
        ]

    manifest += [
        ("Report figures", plot_ms_overview(res_sized, fig_dir / "fig4_MS_all_designs.png",
                                            f"Sized spars, {loads_txt}", args.dpi),
         "All designs: governing (lowest) MS per bay, sized spars", "WP5.3 d (trade-off comparison)"),
        ("Report figures", plot_ks(res_sized, fig_dir / "fig5_ks_vs_aspect_ratio.png", args.dpi),
         "k_s(a/b) fit of Reader Fig. 16 and where every bay sits on it", D_METHOD),
    ]
    sweep = root_pitch_sweep(get_designs()[0], cases, np.round(np.arange(0.10, 1.2001, 0.01), 3))
    manifest += [
        ("Report figures", plot_pitch_tradeoff(get_designs()[0], sweep, fig_dir / "fig7_rib_pitch_tradeoff.png",
                                               f"Root bay, k_v = {get_designs()[0]['k_v']}, "
                                               f"{get_designs()[0]['edge']} edges, {loads_txt}", args.dpi),
         "Rib pitch vs web thickness needed at the root (MS = 1): justification of the rib spacing",
         "WP5.3 (rib spacing justification)"),
        ("Tables", write_pitch_sweep_csv(sweep, tab_dir / "rib_pitch_sweep_root.csv"),
         "Root bay: required thickness for buckling (front/rear) and yield vs rib pitch", "data behind fig7"),
        ("Tables", write_summary_csv(summary, tab_dir / "summary.csv"),
         "Per design, WP4 and sized: thickness, min MS and where, min yield MS, failing bays, spar web mass",
         "WP5.3 d / e (trade-off, compliance)"),
    ]
    order = {"Report figures": 0, "Supporting figures": 1, "Tables": 2}
    manifest.sort(key=lambda m: (order[m[0]], m[1].name))
    settings = {
        "Loads": f"`loads_n=2.5.csv`, `loads_n=-1.csv`, {loads_txt}"
                 + ("" if scale == 1.0 else f" (CSV SF {LOADS_FILE_SF:g} rescaled x{scale:.4f})"),
        "k_v": f"{get_designs()[0]['k_v']}", "Web edges": get_designs()[0]["edge"],
        "Ribs": f"{len(get_designs()[0]['ribs'])} ribs, pitch ≤ {np.diff(get_designs()[0]['ribs']).max():.3f} m, "
                f"forced at 5.0, 5.177, 8.0, 11.0 m",
        "Sizing": f"front = rear thickness per section, min gauge {args.t_min:g} mm, rounded up to {args.t_round:g} mm, "
                  f"{'buckling only' if args.no_yield else 'buckling and shear yield'}",
        "Material": f"E = {E/1e9:g} GPa, ν = {NU:g}, τ_y = σ_y/√3 = {TAU_Y/1e6:.1f} MPa",
    }
    readme = write_readme(out, manifest, summary, settings)

    print(f"Outputs in {out}")
    print(f"  index of all files: {readme.relative_to(out)}")
    for group in order:
        print(f"  {group}:")
        for g, p, what, _ in manifest:
            if g == group:
                print(f"    {p.relative_to(out).as_posix():45s} {what.replace('τ', 'tau')}")


if __name__ == "__main__":
    main()
