# Group A13 - WP4 and WP5

Wing box analysis for AE2111-I. WP4 gives the loads and stiffness, WP5 the strength and buckling checks.

## WP5

The designs and rib stations are in `WP5/designs.py`. Every script runs all of them and writes to `WP5/output/`.

| Script | Reader | Output |
|---|---|---|
| `spar_web_buckling.py` | WP5.1 spar web shear buckling | `web_MS`, `web_thickness`, `rib_pitch` |
| `Skin_buckling.py` | WP5.1 skin buckling | `skin_MS` |
| `Column_buckling.py` | WP5.1 stringer column buckling | `column_MS` |
| `Compression.py` | WP5.1 compressive strength | `compression_MS` |
| `Tension.py` | WP5.2 tensile strength | `tension_MS` |
| `Sizing.py` | WP5.3 lightest design per stringer size and rib spacing | `rib_spacing` |
| `design_check.py` | WP5.3 mass, stiffness and lowest MS per design | `design_check.csv` |
| `Ixx_designs.py` | second moment of area | `Ixx` |

Run from this folder, for example `python WP5/Skin_buckling.py`. Needs numpy, scipy and matplotlib.

MS = failure stress / applied stress, so it has to stay above 1. Loads are ultimate (SF = 1.75) and come from `WP4/loads_n=2.5.csv` and `WP4/loads_n=-1.csv`.
