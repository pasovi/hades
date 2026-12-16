"""Smooth movies of the bulk horizons through the collapse, in two and in three dimensions.

    python examples/movie.py [output folder] [time between frames, default 32]

The frames are equally spaced in time, so the movie runs at constant speed, from before the
funnel opens to 97 % of the run; one of them falls just before the event horizon reaches the
boundary.  On the last slices the event horizon far from the black hole is limited by the end
of the data (deciding that a point is outside the horizon needs the future of the boundary,
which the run does not have): there it is dotted (pale in 3D) and held at the deepest value
found so far, a lower bound of the true depth.

The horizons are saved in the output folder and read back by a later run, so that the movies
can be drawn again (other speed, size, view, format) without repeating the search, and other
times only cost the new slices.

Twelve minutes for the collapse, then about 10 s per slice and 2 s per 3D frame on a laptop: one
hour with the default 177 frames, 20 minutes when the slices are read back.
"""
import sys
import time
from pathlib import Path

import numpy as np

import hades

out = Path(sys.argv[1] if len(sys.argv) > 1 else "movie_output")
dt = float(sys.argv[2]) if len(sys.argv) > 2 else 32.0
out.mkdir(parents=True, exist_ok=True)
clock = time.time()

run = hades.collapse(amp=1.0, rm=15)
bulk = hades.BulkGeometry(run, order="NLO")
b = bulk.boundary

t_tip = 0.98 * b.t_EH                                  # the tip of the event horizon is about to reach the boundary
k = np.arange(-int((t_tip - 0.2 * b.t_EH) // dt), int((0.97 * run.t[-1] - t_tip) // dt) + 1)
times = t_tip + dt * k

files = out / "event_horizons.h5", out / "apparent_horizons.h5"
old = [hades.load_horizons(f) if f.exists() else [] for f in files]
ehs, ahs = [], []
for i, t in enumerate(times):
    saved = [[h for h in hs if abs(h.t - t) < 1e-6 * t] for hs in old]
    ehs.append(saved[0][0] if saved[0] else hades.event_horizon(bulk, t))       # default radii, refined at the tip and the funnel wall
    ahs.append(saved[1][0] if saved[1] else hades.apparent_horizon(bulk, t))
    print("slice %3d/%d   t = %7.1f   %4.0f s%s" % (i + 1, times.size, t, time.time() - clock, "   (saved)" if saved[0] else ""), flush=True)
hades.save_horizons(files[0], ehs)
hades.save_horizons(files[1], ahs)

movies = [hades.movie(out / "horizons.mp4", bulk, ehs, ahs, fps=10),
          hades.movie_3d(out / "horizons_3d.mp4", bulk, ehs, fps=10),
          hades.movie_3d(out / "horizons_3d_cut.mp4", bulk, ehs, ahs, fps=10, cut=100)]      # a wedge removed: the apparent horizon inside
for m in movies:
    print("wrote", m, "and", hades.to_gif(m, width=640))
print("total %.0f s" % (time.time() - clock))
