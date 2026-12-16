import math as m
Modulus = 73.1*10**9
Stringer_thickness = 
Stringer_Height = 
Stringer_base = 
Stringer_cross_area = Stringer_Height*Stringer_thickness + Stringer_base*Stringer_thickness 
Ribs_spacing = #maybe holes in rib!
Kfac = 
Centroid_y = (Stringer_thickness*Stringer_Height*Stringer_Height/2)/(Stringer_Height*Stringer_thickness + Stringer_base*Stringer_thickness)
Centroid_x = (Stringer_base*Stringer_thickness*Stringer_base/2)/(Stringer_Height*Stringer_thickness + Stringer_base*Stringer_thickness)
Ixx = (1/12)*Stringer_thickness*Stringer_Height**3+Stringer_thickness*Stringer_Height*(Centroid_y-Stringer_Height/2)**2 + (Stringer_base*Stringer_thickness)*(Centroid_y**2)
Iyy = (1/12)*Stringer_thickness*Stringer_base**3 + Stringer_Height*Stringer_thickness*(Centroid_x**2)+(Stringer_base*Stringer_thickness)*(Centroid_x-Stringer_base/2)**2
Ixy = Stringer_Height*Stringer_thickness*Centroid_x*(Centroid_y-Stringer_Height/2)+ Stringer_base*Stringer_thickness*Centroid_y*(Centroid_x-Stringer_base/2)
Imin = (Ixx+Iyy)/2 - m.sqrt(((Ixx-Iyy)/2)**2 + Ixy**2)
#Pcr = ((m.pi**2)*Modulus*Imin)/(Kfac*Ribs_spacing)**2
Stress_cr = (Kfac*(m.pi**2)*Modulus*Imin)/((Stringer_cross_area)*(Ribs_spacing)**2)


