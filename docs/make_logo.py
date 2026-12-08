"""The logo of HAdES (Horizons in AdS from Evolving boundary Spacetimes).

    python docs/make_logo.py [time of the slice, default 3243]

A medallion in the colours of Greek pottery, drawn from the horizons of the reference run (the slices saved by
examples/movie.py in movie_output/*.h5); writes logo.png next to this file.  The line across the disc is the boundary.  Black is the region behind the bulk event
horizon: the underworld, with the funnel as its shaft up to the black hole on the boundary.  The
dashed arch is the apparent horizon inside the funnel.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Polygon, Rectangle

import hades

here = Path(__file__).resolve().parent
data = here.parent / "movie_output"
t0 = float(sys.argv[1]) if len(sys.argv) > 1 else 3243.0
pick = lambda hs: min(hs, key=lambda h: abs(h.t - t0))
eh, ah = pick(hades.load_horizons(data / "event_horizons.h5")), pick(hades.load_horizons(data / "apparent_horizons.h5"))

out = (eh.r > 0) & (eh.z > 0)
r_foot = float(eh.r[out][0])
rw, zw = np.r_[r_foot, eh.r[out]], np.r_[0.0, eh.z[out]]           # funnel wall and plasma horizon, r > 0
ins = ah.r <= r_foot
ra, za = ah.r[ins], ah.z[ins]                                      # the apparent horizon inside the funnel
zfar = float(zw[-1])

CLAY, SKY, INK, PAPER = "#c9603a", "#ecc9a0", "#1b1512", "#f5ecdc"
CX, CY, R_IN, R_KEY0, R_KEY1, R_OUT = 0.5, 0.605, 0.262, 0.279, 0.318, 0.335     # the medallion, in figure units
Y_BDY = CY + 0.118                                                  # height of the boundary in the disc
SX, SZ = 0.262 / 150.0, 0.225 / zfar                                # figure units per unit of r and of z
X = lambda r: CX + SX * np.asarray(r)
Y = lambda z: Y_BDY - SZ * np.asarray(z)

fig = plt.figure(figsize=(8, 8), facecolor=PAPER)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# rim with a Greek key
ax.add_patch(Circle((CX, CY), R_OUT, color=INK, zorder=1))
ax.add_patch(Circle((CX, CY), R_OUT - 0.008, color=CLAY, zorder=2))
ax.add_patch(Circle((CX, CY), R_IN + 0.008, color=INK, zorder=3))
N = 36                                                               # hooks around the rim
hook = np.array([(0, 0), (0, 1), (0.68, 1), (0.68, 0.36), (0.34, 0.36), (0.34, 0.68)])
def ring(u, v, k):
    th = np.pi / 2 - 2 * np.pi * (k + np.asarray(u)) / N
    rr = R_KEY0 + np.asarray(v) * (R_KEY1 - R_KEY0)
    return CX + rr * np.cos(th), CY + rr * np.sin(th)
for k in range(N):
    us, vs = [], []
    for (u0, v0), (u1, v1) in zip(hook[:-1], hook[1:]):              # straight in (u, v), so arcs on the rim
        s = np.linspace(0, 1, 12)
        us += list(u0 + s * (u1 - u0)); vs += list(v0 + s * (v1 - v0))
    ax.plot(*ring(us, vs, k), color=INK, lw=3.3, solid_joinstyle="miter", solid_capstyle="butt", zorder=4)
th = np.linspace(0, 2 * np.pi, 400)
ax.plot(CX + R_KEY0 * np.cos(th), CY + R_KEY0 * np.sin(th), color=INK, lw=3.3, zorder=4)

# the disc: sky above the boundary, clay below, black behind the event horizon
disc = Circle((CX, CY), R_IN, transform=ax.transData)
def clipped(artist):
    artist.set_clip_path(disc); return artist
clipped(ax.add_patch(Rectangle((0, 0), 1, 1, color=CLAY, zorder=5)))
clipped(ax.add_patch(Rectangle((0, Y_BDY), 1, 1, color=SKY, zorder=6)))
far = 400.0
rr, zz = np.r_[rw, far], np.r_[zw, zfar]
under = np.c_[np.r_[X(-rr[::-1]), X(rr), X(far), X(-far)], np.r_[Y(zz[::-1]), Y(zz), 0.0, 0.0]]
clipped(ax.add_patch(Polygon(under, closed=True, color=INK, lw=0, zorder=7)))
clipped(ax.plot([0, 1], [Y_BDY, Y_BDY], color=INK, lw=3.0, zorder=8)[0])
clipped(ax.plot(X(np.r_[-ra[::-1], ra]), Y(np.r_[za[::-1], za]), color=SKY, lw=2.6, dashes=(3.2, 2.2), zorder=9)[0])

ax.add_patch(Circle((CX, CY), R_IN + 0.004, fill=False, ec=INK, lw=5.0, zorder=10))     # clean inner edge

# the name, with AdS inside it
fp = FontProperties(family=["Optima", "Gill Sans", "DejaVu Sans"], weight="bold", size=86)
parts = [("H", INK), ("A", CLAY), ("d", CLAY), ("E", INK), ("S", CLAY)]
fig.canvas.draw()
rend = fig.canvas.get_renderer()
gap, widths = 0.022, []
for txt, c in parts:
    tt = fig.text(0, 0, txt, fontproperties=fp); widths.append(tt.get_window_extent(rend).width / fig.bbox.width); tt.remove()
x = 0.5 - (sum(widths) + gap * (len(parts) - 1)) / 2
for (txt, c), w in zip(parts, widths):
    fig.text(x, 0.142, txt, color=c, fontproperties=fp, ha="left", va="baseline"); x += w + gap

sub = FontProperties(family=["Optima", "Gill Sans", "DejaVu Sans"], size=14.5)
spaced = lambda words: "   ".join(" ".join(w) for w in words.split())
fig.text(0.5, 0.088, spaced("HORIZONS IN AdS FROM EVOLVING"), color=INK, fontproperties=sub, ha="center")
fig.text(0.5, 0.050, spaced("BOUNDARY SPACETIMES"), color=INK, fontproperties=sub, ha="center")
fig.savefig(here / "logo.png", dpi=150, facecolor=PAPER)
print("slice t = %.1f, wrote" % eh.t, here / "logo.png")
