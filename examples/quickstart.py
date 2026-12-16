"""From a perturbation amplitude to the horizons of the bulk dual.

    python examples/quickstart.py [output folder]

Takes a quarter of an hour on a laptop, of which twelve minutes are the collapse (the first call
compiles the numerical kernels).
"""
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hades

out = Path(sys.argv[1] if len(sys.argv) > 1 else "quickstart_output")
out.mkdir(parents=True, exist_ok=True)
clock = time.time()

# 1. boundary: collapse of an overdensity of width 15 Hubble radii with the reference amplitude
run = hades.collapse(amp=1.0, rm=15)
print(run)

# 2. bulk: first-order fluid/gravity metric built on the boundary solution
bulk = hades.BulkGeometry(run, order="NLO")
b = bulk.boundary
print("boundary black hole: event horizon forms at t = %.1f, trapped shell at t = %.1f (r = %.1f)" % (b.t_EH, b.t_AH, b.r_AH))
print("Einstein equations at (t, r, z) = (500, 40, 30): Delta_R = %.3f %% at first order, %.2f %% at leading order"
      % (bulk.ricci_error(500, 40, 30), bulk.with_order("LO").ricci_error(500, 40, 30)))

# 3. horizons on one slice
t = 2000
eh = hades.event_horizon(bulk, t)
ah = hades.apparent_horizon(bulk, t)
print(eh, "| funnel edge at r = %.2f" % eh.funnel_edge)
print(ah)
ax = hades.plot_slice(bulk, t, eh, ah)
ax.figure.savefig(out / "slice_t2000.png", dpi=150, bbox_inches="tight")
ax = hades.plot_slice_3d(bulk, t, eh, ah, cut=100)                                # the same slice as a surface, a wedge removed
ax.figure.savefig(out / "slice3d_t2000.png", dpi=150)

# 4. marginally trapped surfaces anchored on the boundary, after the trapped shell has formed
t = 4000
ah4 = hades.apparent_horizon(bulk, t, dr=0.02)
family = hades.anchored_horizon(bulk, t, np.arange(10, 150, 10), ah=ah4)
ax = hades.plot_slice(bulk, t, hades.event_horizon(bulk, t), ah4, anchored=family)
ax.figure.savefig(out / "anchored_t4000.png", dpi=150, bbox_inches="tight")

# 5. boundary spacetime diagram and a movie of the bulk horizons
ax = hades.plot_boundary(run, rmax=100, boundary=b)
ax.figure.savefig(out / "boundary.png", dpi=150, bbox_inches="tight")
times = np.round(np.geomspace(40, 4000, 24))
ehs = hades.event_horizon(bulk, times, np.arange(0, 161, 4.0), refine=True)       # coarse radii, refined at the tip and the funnel wall
ahs = hades.apparent_horizon(bulk, times)
hades.save_horizons(out / "event_horizons.h5", ehs)                               # hades.load_horizons reads them back
print("wrote", hades.movie(out / "horizons.mp4", bulk, ehs, ahs, fps=6))          # examples/movie.py makes a smooth one
print("total %.0f s" % (time.time() - clock))
