import math as m
import constants2 as con
import Stringer as string
import variables as var
import Chord 
import matplotlib.pyplot as plt
import centroid as cent
import scipy as sp



beta_up = con.Angle_up_line
beta_low = con.Angle_low_line


t_LE = var.LE_spar_thickness
t_TE = var.TE_spar_thickness
t_up = var.upper_skin_thickness
t_low = var.lower_skin_thickenss
A_str = var.area_stringer

I_xx_lst = []
I_zz_lst = []
J_lst = []

for i, y in enumerate(cent.y_location_lst):
    chord = Chord.get_local_chord(y)
    n_up = int(string.f_str_count_up(y))
    n_low = int(string.f_str_count_low(y))
    Coords_up, Coords_low = string.stringer_coords(n_up, n_low)
    x_c = cent.centroid_x_lst[i]   # [m]
    z_c = cent.centroid_z_lst[i]   # [m]
    #Spars
    Area_LE_spar = var.LE_spar_thickness*con.Spar_LE_height * chord
    Area_TE_spar = var.TE_spar_thickness*con.Spar_TE_height * chord
    I_xx_LE_spar = ((var.LE_spar_thickness)*(con.Spar_LE_height*chord)**3)/12 + Area_LE_spar*(cent.centroid_z_lst[i]-(cent.Spar_LE_cent_lst[i][1]))**2
    I_zz_LE_spar = (((var.LE_spar_thickness)**3)*(con.Spar_LE_height*chord))/12 + Area_LE_spar*(cent.centroid_x_lst[i]-(cent.Spar_LE_cent_lst[i][0]))**2
    I_xx_TE_spar = ((var.TE_spar_thickness)*(con.Spar_TE_height*chord)**3)/12 + Area_TE_spar*(cent.centroid_z_lst[i]-(cent.Spar_TE_cent_lst[i][1]))**2
    I_zz_TE_spar = (((var.TE_spar_thickness)**3)*(con.Spar_TE_height*chord))/12 + Area_TE_spar*(cent.centroid_x_lst[i]-(cent.Spar_TE_cent_lst[i][0]))**2
    
    #Skin 

    dx = (con.Spar_TE_pos - con.Spar_LE_pos) * chord
    L_up = dx / m.cos(beta_up)
    L_low = dx / m.cos(beta_low)
    A_up = t_up * L_up
    A_low = t_low * L_low

    x_up = (con.Spar_LE_pos + con.Spar_TE_pos) / 2 * chord
    z_up = (con.Spar_LE_up + con.Spar_TE_up) / 2 * chord
    x_low = x_up
    z_low = (con.Spar_LE_low + con.Spar_TE_low) / 2 * chord

    I_xx_up = t_up * L_up**3 * m.sin(beta_up)**2 / 12 + A_up * (z_c - z_up)**2
    I_zz_up = t_up * L_up**3 * m.cos(beta_up)**2 / 12 + A_up * (x_c - x_up)**2
    I_xx_low = t_low * L_low**3 * m.sin(beta_low)**2 / 12 + A_low * (z_c - z_low)**2
    I_zz_low = t_low * L_low**3 * m.cos(beta_low)**2 / 12 + A_low * (x_c - x_low)**2
    
    #Stringers
    I_xx_stringer_sum = 0
    I_zz_stringer_sum = 0
    for j in range(n_up):
        z_dist_stringer = cent.centroid_z_lst[i] - Coords_up[j][1]*chord
        I_xx_stringer_sum += var.area_stringer*z_dist_stringer**2
        x_dist_stringer = cent.centroid_x_lst[i] - Coords_up[j][0]*chord
        I_zz_stringer_sum += var.area_stringer*x_dist_stringer**2
    
    for k in range(n_low):
        z_dist_stringer = cent.centroid_z_lst[i] - Coords_low[k][1]*chord
        I_xx_stringer_sum += var.area_stringer*z_dist_stringer**2
        x_dist_stringer = cent.centroid_x_lst[i] - Coords_low[k][0]*chord
        I_zz_stringer_sum += var.area_stringer*x_dist_stringer**2

    #J
    A_enc = 0.5 * (con.Spar_LE_height + con.Spar_TE_height) * chord * dx
    line_int = (con.Spar_LE_height*chord)/t_LE + (con.Spar_TE_height*chord)/t_TE + L_up/t_up + L_low/t_low
    J_lst.append(4 * A_enc**2 / line_int)

    #Total
    I_xx_lst.append(I_xx_LE_spar + I_xx_TE_spar + I_xx_stringer_sum + I_xx_up + I_xx_low)
    I_zz_lst.append(I_zz_LE_spar + I_zz_TE_spar + I_zz_stringer_sum + I_zz_up + I_zz_low)
        

if __name__ == "__main__":
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(cent.y_location_lst, I_xx_lst); ax[0].set(xlabel="y [m]", ylabel=r"$I_{xx}$ [m$^4$]", yscale="log")
    ax[1].plot(cent.y_location_lst, J_lst);    ax[1].set(xlabel="y [m]", ylabel=r"$J$ [m$^4$]", yscale="log")
    plt.tight_layout(); plt.show()


#Interpolation
f_I_xx=sp.interpolate.interp1d(cent.y_location_lst, I_xx_lst, kind = 'linear', bounds_error=True)
f_J=sp.interpolate.interp1d(cent.y_location_lst, J_lst, kind = 'cubic', bounds_error=True)

