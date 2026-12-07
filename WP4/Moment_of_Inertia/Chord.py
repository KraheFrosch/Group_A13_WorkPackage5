import constants2 as const

def get_local_chord(y):
    """
    Calculates the local chord length c(y) [m] at a spanwise location y [m],
    assuming linear taper from root (y=0) to tip (y=Half_span).
    """
    if not (0 <= y <= const.Half_span):
        raise ValueError(f"Spanwise location y={y} must be between 0 and {const.Half_span} m.")

    return (const.C_r - (const.C_r - const.C_t) * (y / const.Half_span))