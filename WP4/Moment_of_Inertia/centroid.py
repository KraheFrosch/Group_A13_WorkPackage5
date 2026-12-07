import math as m
import constants2 as con
import Stringer as string
import variables as var
import Chord 
import matplotlib.pyplot as plt
import numpy as np
import scipy as sp



#MOI front spar:
#Spar_LE_00MOI = (1/12)*(Spar_LE_height^3)*(Spar_LE_Thick)+(Spar_LE_height)*(Spar_LE_Thick)*(m.sqrt((LE_spar_x)^2+(LE_spar_z)^2))^2
t_up = var.upper_skin_thickness  
t_low = var.lower_skin_thickenss 

t_LE = var.LE_spar_thickness
t_TE = var.TE_spar_thickness


A_string = var.area_stringer


centroid_x_lst = []
centroid_z_lst = []
y_location_lst = []

Spar_LE_cent_lst = []
Spar_TE_cent_lst = []

N_stations = 30
for y in np.linspace(0, con.Half_span, N_stations):
    cent_str_x_up = 0
    cent_str_x_low = 0
    cent_str_z_up = 0
    cent_str_z_low = 0

    chord =  Chord.get_local_chord(y)
    n_up = int(string.f_str_count_up(y))
    n_low = int(string.f_str_count_low(y))
    Coords_up, Coords_low = string.stringer_coords(n_up, n_low)
    Spar_LE_height = con.Spar_LE_height * chord
    Spar_TE_height = con.Spar_TE_height * chord
    Spar_LE_up = con.Spar_LE_up * chord
    Spar_TE_up = con.Spar_TE_up * chord
    Spar_LE_pos = con.Spar_LE_pos * chord
    Spar_TE_pos = con.Spar_TE_pos * chord
    Spar_LE_low = con.Spar_LE_low * chord
    Spar_TE_low = con.Spar_TE_low * chord
    
    #Centroid
    cent_LE_x = Spar_LE_pos
    cent_LE_z = (Spar_LE_up+Spar_LE_low)/2

    cent_TE_x = Spar_TE_pos
    cent_TE_z = (Spar_TE_up+Spar_TE_low)/2

    Spar_LE_cent_lst.append([cent_LE_x, cent_LE_z])
    Spar_TE_cent_lst.append([cent_TE_x, cent_TE_z])

    cent_low_x = (Spar_LE_pos+Spar_TE_pos)/2
    cent_low_z = (Spar_TE_low + Spar_LE_low)/2

    cent_up_x = (Spar_LE_pos+Spar_TE_pos)/2
    cent_up_z = (Spar_TE_up + Spar_LE_up)/2

    #Areas:
    A_LE = t_LE*Spar_LE_height
    A_TE = t_TE*Spar_TE_height
    A_up = t_up*m.sqrt((Spar_LE_up-Spar_TE_up)**2 + (Spar_LE_pos-Spar_TE_pos)**2)
    A_low = t_low*m.sqrt((Spar_LE_low-Spar_TE_low)**2 + (Spar_LE_pos-Spar_TE_pos)**2)

    for i in range(n_up): #import coordinates of upper stringers and multiply by area
        Xloc_str_up = Coords_up[i][0] * chord
        valtime_x_up = A_string*Xloc_str_up
        cent_str_x_up += valtime_x_up

        zloc_str_up = Coords_up[i][1] * chord
        valtime_z_up = A_string*zloc_str_up
        cent_str_z_up += valtime_z_up


    for i in range(n_low): #import coordinates of lower stringers and multiply by area
        Xloc_str_low = Coords_low[i][0] * chord
        valtime_x_low = A_string*Xloc_str_low
        cent_str_x_low += valtime_x_low

        zloc_str_low = Coords_low[i][1] * chord
        valtime_z_low = A_string*zloc_str_low
        cent_str_z_low += valtime_z_low


    cent_x = (cent_str_x_low + cent_str_x_up + cent_LE_x*A_LE + cent_TE_x*A_TE+ cent_low_x*A_low + cent_up_x*A_up) /(A_LE+A_low+A_TE+A_up+(n_low+n_up)*A_string)
    cent_z = (cent_str_z_low + cent_str_z_up + cent_LE_z*A_LE + cent_TE_z*A_TE + cent_low_z*A_low + cent_up_z*A_up) / (A_LE+A_low+A_TE+A_up+(n_low+n_up)*A_string)

    centroid_x_lst.append(cent_x)
    centroid_z_lst.append(cent_z)
    y_location_lst.append(y)
   
f_c_x=sp.interpolate.interp1d(y_location_lst, centroid_x_lst, kind = 'linear', bounds_error=True)
f_c_z=sp.interpolate.interp1d(y_location_lst, centroid_z_lst, kind = 'linear', bounds_error=True)


#print(centroid_x_lst[0],centroid_x_lst[-1])
#print(centroid_z_lst[0],centroid_z_lst[-1])
#plt.plot(centroid_x_lst, y_location_lst, label="x")
#plt.plot(centroid_z_lst, y_location_lst, label="z")
#plt.legend()
#plt.show()
