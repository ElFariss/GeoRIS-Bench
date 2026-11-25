"""Plot the GeoRIS-Bench NEC-2 RIS impedance matrices (Z_RIS) for 64/128/256 elements.

Usage: python plot_nec_zris.py <physics_dir> <out.png>
Read-only: it only reads impedance.h5 and geometry.json.
"""
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

phys = Path(sys.argv[1])
out = Path(sys.argv[2])
arrays = [64, 128, 256]

fig, axes = plt.subplots(4, 3, figsize=(16, 19))
for col, n in enumerate(arrays):
    geo = json.loads((phys / f"array_{n}" / "geometry.json").read_text())
    c = np.array(geo["centers_m"])  # (n, 3); y horizontal, z vertical
    with h5py.File(phys / f"array_{n}" / "impedance.h5") as f:
        Z = f["segments_81/Z_RIS_ohm"][()]
        Z161 = f["segments_161/Z_RIS_ohm"][()] if "segments_161" in f else None
    absZ = np.abs(Z)

    # 1. layout, coloured by coupling to the element nearest the centre
    y, z = c[:, 1], c[:, 2]
    ref = int(np.argmin((y - y.mean()) ** 2 + (z - z.mean()) ** 2))
    coup = absZ[ref].copy()
    coup[ref] = np.nan
    ax = axes[0, col]
    sc = ax.scatter(y * 100, z * 100, c=np.log10(coup), cmap="viridis", s=900 / np.sqrt(n), marker="s")
    ax.scatter(y[ref] * 100, z[ref] * 100, c="red", s=900 / np.sqrt(n), marker="s")
    L = geo["wire"]["length_m"] * 100
    for yi, zi in zip(y, z):
        ax.plot([yi * 100, yi * 100], [zi * 100 - L / 2, zi * 100 + L / 2], color="k", lw=0.4)
    ax.set_aspect("equal")
    ax.set_title(f"{n} wires ({geo['array_rows']}x{geo['array_columns']}), {geo['frequency_hz']/1e9:.2f} GHz\n"
                 f"colour = log10|Z_ref,j| to red wire")
    ax.set_xlabel("y (cm)")
    ax.set_ylabel("z (cm)")
    fig.colorbar(sc, ax=ax, shrink=0.8)

    # 2. |Z| matrix
    ax = axes[1, col]
    im = ax.imshow(np.log10(absZ), cmap="viridis")
    ax.set_title(f"log10 |Z_RIS| (ohm), 81 segments\ndiag (self) median {np.median(np.diag(absZ)):.0f} ohm")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # 3. coupling vs distance, split by direction
    iu = np.triu_indices(n, 1)
    d = np.linalg.norm(c[:, None] - c[None], axis=-1)[iu] * 100
    dy = np.abs(y[:, None] - y[None])[iu]
    dz = np.abs(z[:, None] - z[None])[iu]
    same_col = dy < 1e-6
    same_row = dz < 1e-6
    other = ~(same_col | same_row)
    ax = axes[2, col]
    ax.loglog(d[other], absZ[iu][other], ".", ms=2, alpha=0.3, color="0.5", label="diagonal")
    ax.loglog(d[same_row], absZ[iu][same_row], ".", ms=4, label="same row (side by side)")
    ax.loglog(d[same_col], absZ[iu][same_col], ".", ms=4, label="same column (end to end)")
    ax.set_xlabel("distance between wire centres (cm)")
    ax.set_ylabel("|Z_ij| (ohm)")
    ax.set_title("mutual coupling vs distance")
    ax.legend(fontsize=8)

    # 4. mesh convergence 81 vs 161, or Re/Im of nearest neighbours
    ax = axes[3, col]
    if Z161 is not None:
        rel = np.abs(Z161 - Z) / np.abs(Z161).max()
        im = ax.imshow(np.log10(rel + 1e-16), cmap="magma")
        ax.set_title(f"mesh check: log10 |Z161 - Z81| / max|Z161|\nmax {rel.max():.1e}")
        fig.colorbar(im, ax=ax, shrink=0.8)
    else:
        zz = Z[iu]
        ax.scatter(zz.real, zz.imag, c=np.log10(d), s=3, cmap="plasma")
        ax.set_xlabel("Re Z_ij (ohm)")
        ax.set_ylabel("Im Z_ij (ohm)")
        ax.set_title("mutual terms in the complex plane\n(colour = log10 distance; no 161-segment run)")

fig.suptitle("GeoRIS-Bench NEC-2 RIS impedance (PEC thin wires, unloaded, free space)", fontsize=15)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("wrote", out)
