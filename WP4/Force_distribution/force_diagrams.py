import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

import data_processing as dat
import constants as const


def get_normal_force(L_prime, D_prime, alpha_deg):

    alpha_rad = np.radians(alpha_deg)
    # N'(y) = cos(alpha)*L'(y) + sin(alpha)*D'(y)
    N_prime = np.cos(alpha_rad) * L_prime + np.sin(alpha_rad) * D_prime
    return N_prime


def shear_force_distribution(w_func, y, b, n=1, fuel_fraction=1.0):

    # S(x) = int_x^L w(x) dx
    integral_lift, err1 = sp.integrate.quad(w_func, y, b)

    # Work around the combined hardcoded wing + fuel weight distribution in constants.py
    weight_scale = (const.m_wing_half + fuel_fraction * const.m_fuel_half) / (
        const.m_wing_half + const.m_fuel_half
    )
    w_inertial = lambda x: -n * weight_scale * const.dist_function_weight(x)
    integral_weight, err2 = sp.integrate.quad(w_inertial, y, b)

    integral_val = integral_lift + integral_weight

    # point load from engine
    if y < const.y_engine:
        integral_val -= n * const.f_down_engine

    return integral_val


def bending_moment_distribution(
    S_func, y, b, thrust_N=0.0, z_engine=0.0, sweep_deg=None
):

    integral_val, err1 = sp.integrate.quad(
        S_func, y, b, points=[const.y_engine] if y < const.y_engine else None
    )

    # M(x) = -int_x^L S(x) dx
    Moment = -integral_val

    # Point bending couple from inboard spanwise thrust component (Appendix A.3 & C.4)
    if y < const.y_engine and thrust_N != 0.0 and z_engine != 0.0:
        if sweep_deg is None:
            sweep_deg = const.wing_geometry["sweep_c4_deg"]
        Moment += thrust_N * np.sin(np.radians(sweep_deg)) * z_engine

    return Moment


def torque_distribution(
    q_func, d_func, t_func, y, b, n, thrust_N, z_engine, sweep_deg
):

    # tau(x) = int_x^L [q(x)*d(x) + t(x)] dx
    integrand = lambda x: q_func(x) * d_func(x) + t_func(x)
    integral_val, error = sp.integrate.quad(integrand, y, b)

    if y < const.y_engine:
        integral_val -= n * const.f_down_engine * const.x_engine_c
        if thrust_N != 0.0 and z_engine != 0.0:
            # if sweep_deg is None:
            #     sweep_deg = const.wing_geometry["sweep_c4_deg"]
            integral_val += thrust_N * np.cos(np.radians(sweep_deg)) * z_engine

    return integral_val


def _make_step_interpolant(y_eval, vals, jump, safety_factor=1.0):

    smooth_vals = [
        v - (jump if y < const.y_engine else 0.0) for v, y in zip(vals, y_eval)
    ]
    smooth_interp = sp.interpolate.interp1d(
        y_eval, smooth_vals, kind="cubic", fill_value="extrapolate"
    )

    def func(x):
        x_arr = np.asarray(x)
        val = safety_factor * (
            smooth_interp(x_arr) + np.where(x_arr < const.y_engine, jump, 0.0)
        )
        return float(val) if np.ndim(x) == 0 else val

    return func


def compute_force_diagrams(
    n=1.0,
    CL_desired = None,
    q = const.q_real_flight,
    fuel_fraction=1.0,
    safety_factor=1.5,
    x_sc_c_func = lambda x: 0.40,
    thrust_N=120.44 * 10**3,  
    z_engine=1.112,
    sweep_deg=31.5, 
    y_eval=dat.y_eval, 
):

    half_span = const.wing_geometry["b"] / 2
    y_eval = dat.y_eval if y_eval is None else np.asarray(y_eval, dtype=float)
    q = const.q_real_flight if q is None else q
    CL_desired = n * const.CL_desired if CL_desired is None else CL_desired
    if x_sc_c_func is None:
        x_sc_c_func = lambda x: const.wing_geometry["x_sc_c"]
    if thrust_N is None:
        thrust_N = const.thrust_per_engine * 1000.0
    if z_engine is None:
        z_engine = getattr(const, "z_engine", 1.112)
    if sweep_deg is None:
        sweep_deg = const.wing_geometry["sweep_c4_deg"]

    # Recompute aerodynamic distributions for this specific load case (Appendix B.3.3 & C.2)
    aero = dat.compute_aerodynamic_loads(CL_desired, q, y_eval)
    N_prime = get_normal_force(aero["L_prime"], aero["D_prime"], aero["alpha_deg"])

    w_func = sp.interpolate.interp1d(y_eval, N_prime, kind="cubic", fill_value="extrapolate")
    t_func = sp.interpolate.interp1d(y_eval, aero["M_prime"], kind="cubic", fill_value="extrapolate")
    d_func = lambda x: (x_sc_c_func(x) - const.wing_geometry["x_ac_c"]) * dat.chord_func(x)

    shear_limit = [
        shear_force_distribution(w_func, y, half_span, n=n, fuel_fraction=fuel_fraction)
        for y in y_eval
    ]
    S_jump = -n * const.f_down_engine
    S_limit_func = _make_step_interpolant(y_eval, shear_limit, S_jump, safety_factor=1.0)

    bending_limit = [
        bending_moment_distribution(
            S_limit_func,
            y,
            half_span,
            thrust_N=thrust_N,
            z_engine=z_engine,
            sweep_deg=sweep_deg,
        )
        for y in y_eval
    ]
    torque_limit = [
        torque_distribution(
            w_func,
            d_func,
            t_func,
            y,
            half_span,
            n=n,
            thrust_N=thrust_N,
            z_engine=z_engine,
            sweep_deg=sweep_deg,
        )
        for y in y_eval
    ]

    sweep_rad = np.radians(sweep_deg)
    M_jump = thrust_N * np.sin(sweep_rad) * z_engine
    T_jump = -n * const.f_down_engine * const.x_engine_c + thrust_N * np.cos(sweep_rad) * z_engine

    shear_vals = np.array(shear_limit) * safety_factor
    bending_vals = np.array(bending_limit) * safety_factor
    torque_vals = np.array(torque_limit) * safety_factor

    S_func = _make_step_interpolant(y_eval, shear_limit, S_jump, safety_factor=safety_factor)
    M_func = _make_step_interpolant(y_eval, bending_limit, M_jump, safety_factor=safety_factor)
    T_func = _make_step_interpolant(y_eval, torque_limit, T_jump, safety_factor=safety_factor)

    return {
        "y": y_eval,
        "shear": shear_vals,
        "bending": bending_vals,
        "torque": torque_vals,
        "S_func": S_func,
        "M_func": M_func,
        "T_func": T_func,
        "alpha_deg": aero["alpha_deg"],
        "CL_desired": CL_desired,
        "q": q,
        "n": n,
        "fuel_fraction": fuel_fraction,
        "safety_factor": safety_factor,
    }


if __name__ == "__main__":
    safety_factor = 1.75  # CS 25.303 ultimate factor (use 1.0 for limit loads)
    load_type_label = (
        f"Ultimate Loads, SF = {safety_factor:g}"
        if safety_factor != 1.0
        else "Limit Loads, SF = 1.0"
    )

    # Critical positive and negative load cases (WP4.1 Deliverable b).
    # Replace or extend CL_desired, q, fuel_fraction, and z_engine once WP4.3 V-n
    # load cases and engine vertical offset are finalized.
    load_cases = [
        {
            "label": f"Positive critical (n = {const.n_max})",
            "n": const.n_max,
            "fuel_fraction": 1.0,
        },
        {
            "label": f"Negative critical (n = {const.n_min})",
            "n": const.n_min,
            "fuel_fraction": 1.0,
        },
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 12), sharex=True)

    for case in load_cases:
        res = compute_force_diagrams(
            n=case["n"],
            CL_desired=case.get("CL_desired"),
            fuel_fraction=case.get("fuel_fraction", 1.0),
            safety_factor=safety_factor,
        )

        print(
            f"{case['label']} | SF={safety_factor:g} | fuel={res['fuel_fraction']:.2f} | "
            f"CL={res['CL_desired']:.3f} | alpha={res['alpha_deg']:.2f} deg | "
            f"Root: S={res['shear'][0]:.1f} N, M={res['bending'][0]:.1f} N*m, T={res['torque'][0]:.1f} N*m | "
            f"Tip: S={res['shear'][-1]:.1f}, M={res['bending'][-1]:.1f}, T={res['torque'][-1]:.1f}"
        )

        ax1.plot(res["y"], res["shear"], linewidth=2, label=case["label"])
        ax2.plot(res["y"], res["bending"], linewidth=2, label=case["label"])
        ax3.plot(res["y"], res["torque"], linewidth=2, label=case["label"])

        
        np.savetxt(
            f"loads_n={case['n']}.csv",
            np.column_stack([res["y"], res["shear"], res["bending"], res["torque"]]),
            delimiter=",",
            header="y,S,M,T",
            comments="",
        )  


    ax1.set_ylabel('Shear Force [N]')
    ax1.set_title(f'Shear Force Distribution ({load_type_label})')
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()

    ax2.set_ylabel('Bending Moment [N·m]')
    ax2.set_title(f'Bending Moment Distribution ({load_type_label})')
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()

    ax3.set_ylabel('Torque [N·m]')
    ax3.set_xlabel('Spanwise Location, y [m]')
    ax3.set_title(f'Torque Distribution ({load_type_label})')
    ax3.grid(True, linestyle='--', alpha=0.7)
    ax3.legend()

    plt.tight_layout()
    plt.show()