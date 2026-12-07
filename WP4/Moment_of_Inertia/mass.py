import numpy as np
from scipy.integrate import trapezoid
import constants2 as con
import variables as var
import Stringer as string
import Chord

# Mass of the wing box: spars + skins + stringers.
# Ribs, fasteners, sealant etc. are NOT included.
# Fine grid so the stringer drops are captured accurately.
N_mass = 2000


def wingbox_mass(N=N_mass):
    y = np.linspace(0, con.Half_span, N)
    chord = np.array([Chord.get_local_chord(yi) for yi in y])

    # Cross-sectional area of each component at every station [m^2]
    A_LE = var.LE_spar_thickness * con.Spar_LE_height * chord
    A_TE = var.TE_spar_thickness * con.Spar_TE_height * chord
    A_up = var.upper_skin_thickness * con.Skin_Up_length * chord
    A_low = var.lower_skin_thickenss * con.Skin_Low_length * chord

    n_str = np.array([int(string.f_str_count_up(yi)) + int(string.f_str_count_low(yi)) for yi in y])
    A_str = n_str * var.area_stringer

    # Mass = density * integral of area over the span
    masses = {
        "Front spar": con.rho * trapezoid(A_LE, y),
        "Rear spar": con.rho * trapezoid(A_TE, y),
        "Upper skin": con.rho * trapezoid(A_up, y),
        "Lower skin": con.rho * trapezoid(A_low, y),
        "Stringers": con.rho * trapezoid(A_str, y),
    }
    masses["Total"] = sum(masses.values())
    return masses


masses = wingbox_mass()

if __name__ == "__main__":
    print("Wing box mass (one half-wing):")
    for name, value in masses.items():
        if name == "Total":
            print("-" * 32)
        print(f"  {name:12s} {value:8.1f} kg")
    print(f"\nBoth wings: {2 * masses['Total']:.1f} kg")