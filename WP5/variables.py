# 2. DESIGN VARIABLES 

# --- Skin thicknesses [m] ---
t_skin_up = 0.003           # [m] Upper skin thickness (t)
t_skin_low = 0.003          # [m] Lower skin thickness (t)

# --- Spar thicknesses [m] (affect centroid z_c and moment of inertia I_xx) ---
t_spar_LE = 0.003           # [m] Front spar web thickness
t_spar_TE = 0.003           # [m] Rear spar web thickness

# --- L-shaped stringer dimensions [m] (Reader p. 12: equal-leg L-section) ---
stringer_leg_width = 0.035  # [m] Leg length of L-stringer
stringer_thickness = 0.0065 # [m] Wall thickness of L-stringer

# --- Stringer count distribution along the span (piecewise constant) ---
stringer_y_start = [0.0, 5.177, 8.0, 11.0]  # [m] Where each stringer zone starts
n_stringers_up = [25, 18, 9, 3]             # [-] Number of upper skin stringers per zone
n_stringers_low = [25, 18, 9, 3]            # [-] Number of lower skin stringers per zone

# --- Rib spanwise positions [m] (defines bay lengths a_i = y_rib[i+1] - y_rib[i]) ---
rib_y_locations = [
    0.0, 0.65, 1.30, 1.95, 2.60, 3.25, 3.90, 4.55,
    5.177, 5.85, 6.55, 7.25, 8.0, 8.75, 9.50, 10.25,
    11.0, 11.75, 12.50, 13.25, 14.0, 14.63,
]