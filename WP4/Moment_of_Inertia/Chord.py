import constants2 as const

def get_local_chord(y):
    if not (0 <= y <= const.Half_span):
        raise ValueError(f"Spanwise location y={y} must be between 0 and {const.Half_span} m.")

    return (const.C_r - (const.C_r - const.C_t) * (y / const.Half_span))