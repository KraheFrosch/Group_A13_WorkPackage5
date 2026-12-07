### WING DATA ###

def dist_function_weight(y):
    return 8162.63 - 446.592 * y

wing_geometry = {
    "b": 29.244,              # Total wingspan [m] (half-span L = b / 2)
    "S": 81.45,             # Wing reference surface area [m^2]
    "c_root": 4.642,          # Root chord [m]
    "c_tip": 0.928,           # Tip chord [m]
    # Leading-edge sweep angle [deg] (used for thrust rotation)
    "sweep_LE_deg": 34.08,
    "sweep_c4_deg": 31.51,   # Quarter-chord sweep angle [deg]
    # Aerodynamic center location as fraction of chord [-]
    "x_ac_c": 0.25,
    # Shear center / centroid location as fraction of chord [-] (Update from WP4.2!)
    "x_sc_c": 0.40,
    "MAC": 3.86
}

flight_data = {
    "V_cr" : 256.555,
    "density_cr": 0.4417
}

CL_desired = 0.494 
g = 9.80665 
# Wing mass (kg)
m_wing_total = 4478.362
m_wing_half = m_wing_total / 2

# Fuel mass (kg)
m_fuel_total = 10126.58
m_fuel_half = m_fuel_total/2    


# Fuel distribution (m)

#VARIABLES! 

# Engine specifications
f_down_engine = 34694.16091 # Newtons 
y_engine = 5.177           # Lateral distance from centerline (m)
x_engine_c = 0.25 * wing_geometry["MAC"]  # Longitudinal position in local wing frame (m) 
thrust_per_engine = 120.44 # Thrust per engine (kN)

# q in the simulation 
q_sim = 0.5 * 1.225 * 10**2 
q_real_flight = 0.5 * flight_data["density_cr"] * flight_data["V_cr"]**2   


n_max = 2.5
n_min = -1