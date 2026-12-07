import math as m
import constants2 as const
import variables as var
import scipy as sp

# Skin lines (x/c, z/c):
# upper: z = -0.0008*(x-0.15) + 0.0504
# lower: z =  0.0164*(x-0.15) - 0.0458
Angle_up_line = m.atan(-0.0008)
Angle_low_line = m.atan(0.0164)
Length_up_line = m.sqrt((const.Spar_LE_up-const.Spar_TE_up)**2 + (const.Spar_TE_pos-const.Spar_LE_pos)**2)
Length_low_line = m.sqrt((const.Spar_LE_low-const.Spar_TE_low)**2 + (const.Spar_TE_pos-const.Spar_LE_pos)**2)

# Number of stringers along the span (Appendix D, kind="previous")
f_str_count_up = sp.interpolate.interp1d(var.stringer_y_start, var.upper_stringer_counts, kind="previous", fill_value="extrapolate")
f_str_count_low = sp.interpolate.interp1d(var.stringer_y_start, var.lower_stringer_counts, kind="previous", fill_value="extrapolate")


def stringer_coords(n_up, n_low):
    dx_up = (Length_up_line / (n_up + 1)) * m.cos(Angle_up_line)
    dx_low = (Length_low_line / (n_low + 1)) * m.cos(Angle_low_line)
    up, low = [], []
    for i in range(n_up):
        x = (i + 1) * dx_up + 0.15
        up.append([x, -0.0008 * (x - 0.15) + 0.0504])
    for i in range(n_low):
        x = (i + 1) * dx_low + 0.15
        low.append([x, 0.0164 * (x - 0.15) - 0.0458])
    return up, low