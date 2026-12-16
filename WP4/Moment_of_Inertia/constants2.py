import math as m

C_r = 4.64  # [m], Root chord lenght
C_t = 0.928  # [m], Tip chord lenght
taper = C_t/C_r # [-], Taper ratio
Spar_LE_pos = 0.15  # Chord-wise position fraction of LE spar
Spar_TE_pos = 0.65  # Chord-wise position fraction of TE spar
Sweep = 0.55  # [rad], Sweep angle at quarter chord
Half_span = 14.63  # [m], Half span
Spar_LE_up = 0.0504 # [-], z coordinate of top of LE spar
Spar_LE_low = -0.0458 # [-], z coordinate of bottom of LE spar
Spar_TE_up = 0.05 # [-], z coordinate of top of TE spar
Spar_TE_low = -0.0376 # [-], z coordinate of bottom of TE spar
Spar_LE_height = abs(Spar_LE_up) + abs(Spar_LE_low)
Spar_TE_height = abs(Spar_TE_up) + abs(Spar_TE_low)
Skin_Up_length = m.sqrt((Spar_TE_up-Spar_LE_up)**2 + (Spar_LE_pos-Spar_TE_pos)**2)
Skin_Low_length = m.sqrt((Spar_LE_low-Spar_TE_low)**2 + (Spar_LE_pos-Spar_TE_pos)**2)

Angle_up_line = m.atan(-0.0008)
Angle_low_line = m.atan(0.0164)


E = 72.0e9        # [Pa] Young's modulus
G = 27.0e9        # [Pa] shear modulus
rho = 2780        # [kg/m^3] density
sigma_y = 450e6   # [Pa] yield strength (for WP5)
nu = 0.33 # [-] Poisson's ratio (aluminium, for WP5 plate buckling)