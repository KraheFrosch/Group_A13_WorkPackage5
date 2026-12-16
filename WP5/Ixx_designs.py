import matplotlib.pyplot as plt
import numpy as np

from designs import DESIGNS
from geometry import con, section
from plots import OUT

y = np.linspace(0, con.Half_span, 1500)
I_xx = [[section(d, yi)["I_xx"] for yi in y] for d in DESIGNS]

fig, ax = plt.subplots(figsize=(8, 4.5))
for d, I in zip(DESIGNS, I_xx):
    ax.plot(y, I, label=d["name"])
ax.set(xlabel="y [m]", ylabel="$I_{xx}$ [m$^4$]", yscale="log", xlim=(0, con.Half_span))
ax.grid(which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "Ixx.png", dpi=200)
