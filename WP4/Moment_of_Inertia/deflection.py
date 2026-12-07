import numpy as np
from scipy.integrate import cumulative_trapezoid


def bending_deflection(y, M, E, I):
    curvature = -M / (E * I)
    slope = cumulative_trapezoid(curvature, y, initial=0.0)
    v = cumulative_trapezoid(slope, y, initial=0.0)
    return slope, v


def twist(y, T, G, J):
    rate = T / (G * J)
    return cumulative_trapezoid(rate, y, initial=0.0)
    
    
