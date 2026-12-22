"""The still figures of the README.

    python docs/make_figures.py

Writes slice_t2000.png, slice3d_t2000.png, anchored_t4000.png, boundary_kretschmann.png,
boundary_sigma.png and orders.png next to this file (a quarter of an hour).  The animations of the README are made by examples/movie.py.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hades

out = Path(__file__).parent
run = hades.collapse(amp=1.0, rm=15)
bulk = hades.BulkGeometry(run, order="NLO")

# one slice, in two and in three dimensions
t = 2000
eh, ah = hades.event_horizon(bulk, t), hades.apparent_horizon(bulk, t)
hades.plot_slice(bulk, t, eh, ah).figure.savefig(out / "slice_t2000.png", dpi=130)
hades.plot_slice_3d(bulk, t, eh, ah, cut=100).figure.savefig(out / "slice3d_t2000.png", dpi=130)

# trapped surfaces anchored on the boundary, after the trapped shell has formed
t = 4000
ah4 = hades.apparent_horizon(bulk, t, dr=0.02)
family = hades.anchored_horizon(bulk, t, np.arange(10, 150, 10), ah=ah4)
hades.plot_slice(bulk, t, hades.event_horizon(bulk, t), ah4, anchored=family).figure.savefig(out / "anchored_t4000.png", dpi=130)

# curvature and gradients on the boundary
for quantity, name in (("kretschmann", "boundary_kretschmann.png"), ("sigma_tilde", "boundary_sigma.png")):
    ax = hades.plot_boundary(run, quantity=quantity, rmax=100, boundary=bulk.boundary)
    ax.figure.savefig(out / name, dpi=130, bbox_inches="tight")

# how well the bulk metric solves the Einstein equations, at leading and at first order
r, z = np.linspace(0, 160, 161), np.linspace(1, 60, 60)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained", sharey=True)
for a, order in zip(axs, ("LO", "NLO")):
    err = np.abs(bulk.with_order(order).ricci_error(500.0, r[None, :], z[:, None]))
    im = a.pcolormesh(r, z, np.log10(np.maximum(err, 1e-6)), vmin=-4, vmax=1, cmap="magma", shading="auto", rasterized=True)
    a.set_title({"LO": "leading order", "NLO": "first order"}[order]); a.set_xlabel(hades.plotting.LABEL_R)
axs[0].set_ylabel(hades.plotting.LABEL_Z); axs[0].set_ylim(z[-1], 0)
fig.colorbar(im, ax=axs, label=r"$\log_{10}\,|\Delta_R|$ (per cent)")
fig.savefig(out / "orders.png", dpi=130)
