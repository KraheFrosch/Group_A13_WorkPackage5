def dist_function_weight(y):
    return 8162.63 - 446.592 * y

wing_geometry = {
    "b": 29.244,              # span [m]
    "S": 81.45,             # area [m^2]
    "c_root": 4.642,          # root chord [m]
    "c_tip": 0.928,           # tip chord [m]
    "sweep_LE_deg": 34.08,   # [deg]
    "sweep_c4_deg": 31.51,   # [deg]
    "x_ac_c": 0.25,           # aerodynamic centre
    "x_sc_c": 0.40,           # shear centre
    "MAC": 3.86
}

flight_data = {
    "V_cr" : 256.555,
    "density_cr": 0.4417
}

CL_desired = 0.494 
g = 9.80665 
# wing mass [kg]
m_wing_total = 4478.362
m_wing_half = m_wing_total / 2

# fuel mass [kg]
m_fuel_total = 10126.58
m_fuel_half = m_fuel_total/2    


# engine
f_down_engine = 34694.16091 # [N]
y_engine = 5.177           # [m]
x_engine_c = 0.25 * wing_geometry["MAC"]  # [m]
thrust_per_engine = 120.44 # [kN]

# dynamic pressure [Pa]
q_sim = 0.5 * 1.225 * 10**2 
q_real_flight = 0.5 * flight_data["density_cr"] * flight_data["V_cr"]**2   


n_max = 2.5
n_min = -1