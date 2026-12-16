from Compression import lowest_part, strength_ms
from designs import DESIGNS
from plots import plot_ms, print_lowest, save_csv

results = [strength_ms(d, 1) for d in DESIGNS]
print_lowest(results)
save_csv("tension_MS", results)
plot_ms("tension_MS", "tensile strength", [lowest_part(ms) for ms in results])
