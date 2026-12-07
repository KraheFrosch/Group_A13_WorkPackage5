import scipy as sp
import variables as var

f_str_count_up = sp.interpolate.interp1d(var.stringer_y_start,var.upper_stringer_count,kind="previous",fill_value="extrapolate")
f_str_count_low = sp.interpolate.interp1d(var.stringer_y_start,var.lower_stringer_count,kind="previous",fill_value="extrapolate")
