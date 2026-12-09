# 2. DESIGN VARIABLES (aligned with WP5/designs/variables_design2.py & Ixx_designs.py)

# --- Skin thicknesses [m] ---
t_skin_up = 0.003           # [m] Upper skin thickness (t)
t_skin_low = 0.003          # [m] Lower skin thickness (t)

# --- Spar thicknesses [m] (affect centroid z_c and moment of inertia I_xx) ---
t_spar_LE = 0.003           # [m] Front spar web thickness
t_spar_TE = 0.003           # [m] Rear spar web thickness

# --- L-shaped stringer dimensions [m] (45 x 45 x 5 mm equal-leg L -> 425 mm^2) ---
stringer_leg_width = 0.045  # [m] Leg length of L-stringer
stringer_thickness = 0.005  # [m] Wall thickness of L-stringer (matches STRINGER_T)

# --- Stringer count distribution along the span (piecewise constant) ---
stringer_y_start = [0.0, 5.0, 8.0, 11.0]    # [m] Where each stringer zone starts
n_stringers_up = [25, 18, 9, 3]             # [-] Number of upper skin stringers per zone
n_stringers_low = [25, 18, 9, 3]            # [-] Number of lower skin stringers per zone

# --- Rib spanwise positions [m] (defines bay lengths a_i = y_rib[i+1] - y_rib[i]) ---
# Includes exact ribs at stringer drop-offs (5.0, 8.0, 11.0 m) and engine pylon (5.177 m).
# TODO: Replace with finalised WP5.3 rib stations (all subsystem loads, column & web buckling).
rib_y_locations = [
    0.0, 0.625, 1.25, 1.875, 2.50, 3.125, 3.75, 4.375,
    5.0, 5.177, 5.88, 6.59, 7.29, 8.0, 8.75, 9.50, 10.25,
    11.0, 11.75, 12.50, 13.25, 14.0, 14.63,
]
