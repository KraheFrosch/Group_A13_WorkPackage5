
import math as m


# ---------------------------------------------------------------------------
# 1. Material Constants — AL2024-T81 (Reader p. 9)
# ---------------------------------------------------------------------------
E = 72.0e9           # [Pa] Young's modulus
G = 27.0e9           # [Pa] Shear modulus
nu = 0.33            # [-] Poisson's ratio for AL2024-T81 (required for skin buckling)
rho = 2780.0         # [kg/m^3] Density
sigma_y_comp = 450.0e6  # [Pa] Compressive yield strength (reference cutoff)
sigma_y_tens = 450.0e6  # [Pa] Tensile yield strength (reference)
# ---------------------------------------------------------------------------
# 2. Fixed Wing Planform & Wing Box Geometry Constants
# ---------------------------------------------------------------------------
# Note: WP4/Force_distribution/constants.py uses c_root = 4.642 m; Moment_of_Inertia uses 4.64 m.
C_r = 4.64           # [m] Root chord length
C_t = 0.928          # [m] Tip chord length
taper = C_t / C_r    # [-] Taper ratio (0.20)
Half_span = 14.63    # [m] Wing half-span b/2
Sweep = 0.55         # [rad] Quarter-chord sweep angle
y_engine = 5.177     # [m] Engine spanwise coordinate (key rib station)

# Normalized wing box spar/skin corner coordinates (fractions of local chord c(y))
Spar_LE_pos = 0.15       # [-] Front (LE) spar chordwise position x/c
Spar_TE_pos = 0.65       # [-] Rear (TE) spar chordwise position x/c
Spar_LE_up = 0.0504      # [-] Upper edge z/c at LE spar (max |z/c| on upper skin)
Spar_LE_low = -0.0458    # [-] Lower edge z/c at LE spar (max |z/c| on lower skin)
Spar_TE_up = 0.0500      # [-] Upper edge z/c at TE spar
Spar_TE_low = -0.0376    # [-] Lower edge z/c at TE spar
# Derived normalized cross-section dimensions (multiply by local chord c(y) for [m])
Spar_LE_height = abs(Spar_LE_up) + abs(Spar_LE_low)  # [-] 0.0962
