"""Figures and movies (needs matplotlib).

Bulk slices are drawn with the AdS boundary z = 0 as the top edge of the frame and z increasing
downwards, by default on both sides of the axis of symmetry (-r_max < r < r_max).  Where the
event horizon has reached the boundary (the funnel) nothing is drawn along the boundary: the
walls end on the boundary event horizon and the funnel is left open.  The horizons of the
boundary black hole are markers standing on the top edge, outside the frame, and the legend is
a row underneath the frame.
"""
import numpy as np

LABEL_R = r"$r/\ell_{\rm sp}$"
LABEL_Z = r"$z/\ell_{\rm sp}$"
LABEL_T = r"$t/\ell_{\rm sp}$"
COLORS = dict(event="#b3262b", apparent="black", anchored="#3b6fb6", planar="0.55", shell="0.4")
LABELS = dict(event="event horizon", limited="event horizon (limited by end of data)", held="event horizon (held: limited by end of data)", apparent="apparent horizon", anchored="anchored trapped surfaces", planar=r"$1/\pi T$",
              bnd_event="boundary event horizon", shell="boundary trapped shell")
# the boundary diagnostics of the paper: label, top of the colour range, bottom (None: linear from 0; a number: logarithmic)
BOUNDARY_MAPS = dict(sigma_tilde=(r"$\tilde\sigma\ [\%]$", 10.0, None), theta_tilde=(r"$\tilde\theta\ [\%]$", 50.0, None),
                     a_tilde=(r"$\tilde a\ [\%]$", 5.0, None), kretschmann=(r"$\ell_{\rm sp}^4\,K$", 1.0, 1e-15))
RAINBOW = ["#6549A3", "#5969C3", "#3F8AD1", "#37A9CA", "#29C1B3", "#6ACD84", "#B8CB52", "#E5B52B", "#EF912A", "#E26D35", "#C94E3D", "#A8353A"]
MS_EH, LW_SHELL = 13.0, 3.0                        # boundary markers (points): size of the triangle, thickness of the bar


def _triangle():
    """Marker: a triangle pointing down whose tip is the anchor point, so that it stands on the
    top edge of the frame with its tip on the boundary z = 0 (height MS/2, width 0.6 MS)."""
    from matplotlib.path import Path
    return Path([[-0.6, 1.0], [0.6, 1.0], [0.0, 0.0], [-0.6, 1.0]], closed=True)


def _on_top_edge(ax, lift=0.0):
    """Transform for markers on the boundary: r in data units, the top edge of the frame, lifted
    by `lift` points."""
    from matplotlib.transforms import ScaledTranslation
    return ax.get_xaxis_transform() + ScaledTranslation(0.0, lift / 72.0, ax.figure.dpi_scale_trans)


def _shell_bar(b, t, rmax, sides):
    """(r, 1) arrays of the bar that marks the trapped shell r_in(t) < r < r_out(t) of the boundary
    on the top edge (one piece per side, separated by NaN); None if there is no trapped shell."""
    r1, r2 = float(b.r_in(t)), min(float(b.r_out(t)), rmax)
    if not (np.isfinite(r1) and np.isfinite(r2) and r1 < r2):
        return None
    x = np.concatenate([[s * r1, s * r2, np.nan] for s in sides])[:-1]
    return x, np.ones(x.size)


def both_sides(r, z, mirror=True):
    """A curve z(r) on r >= 0 as one array pair covering -r and r.  A curve that reaches the axis
    in the bulk (its smallest radius is within two grid spacings of r = 0, at z > 0) becomes one
    curve through r = 0.  Otherwise (a funnel wall or an anchored surface, which end on the
    boundary z = 0 at a finite radius) the two halves are separated by a NaN, so that nothing is
    drawn between them."""
    r, z = np.asarray(r, float), np.asarray(z, float)
    if not mirror or r.size == 0:
        return r, z
    if r[0] > r[-1]:
        r, z = r[::-1], z[::-1]
    step = np.median(np.abs(np.diff(r))) if r.size > 1 else 0.0
    if r[0] == r.min() and r[0] <= 2 * step and z[0] > 0:
        k = 1 if r[0] == 0 else 0
        return np.concatenate([-r[::-1], r[k:]]), np.concatenate([z[::-1], z[k:]])
    return np.concatenate([-r[::-1], [np.nan], r]), np.concatenate([z[::-1], [np.nan], z])


def _legend_below(ax, handles, pad_points=34.0):
    """Legend in a row underneath the frame (below the tick and axis labels)."""
    if handles:
        from matplotlib.transforms import ScaledTranslation
        tr = ax.transAxes + ScaledTranslation(0.0, -pad_points / 72.0, ax.figure.dpi_scale_trans)
        return ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=tr,
                         ncol=3 if len(handles) in (3, 5, 6) else 2, frameon=False, handlelength=2.2, columnspacing=1.4,
                         borderaxespad=0.0, fontsize=9 if len(handles) > 4 else None)


def _hold(eh):
    from .horizon import hold_limited
    return hold_limited(eh)


def _as_list(x):
    return [] if x is None else (list(x) if isinstance(x, (list, tuple)) else [x])


def _pick(horizons, t):
    """The horizon of a list whose time is closest to t (None for an empty list)."""
    hs = _as_list(horizons)
    return min(hs, key=lambda h: abs(h.t - t)) if hs else None


def eh_curve(bulk, eh, part="all"):
    """(r, z) of an event horizon ready to draw: the points in the bulk, preceded by the point
    where the horizon meets the boundary event horizon when there is a funnel.

    part = "reliable": NaN at the points limited by the end of the boundary data (status
    "data_end"); part = "data_end": only those points and their neighbours, NaN elsewhere."""
    ok = np.isfinite(eh.z) & (eh.z > 0)
    r, z, good = eh.r[ok], eh.z[ok], eh.reliable[ok]
    if eh.funnel_edge is not None and eh.info.get("restricted", True):
        rb = float(bulk.boundary.r_EH(eh.t))
        if np.isfinite(rb) and r.size:
            r = np.concatenate([[min(rb, r[0] - 1e-9)], r]); z = np.concatenate([[0.0], z]); good = np.concatenate([[True], good])
    if part == "reliable":
        z = np.where(good, z, np.nan)
    elif part == "data_end":
        near = ~good
        near[:-1] |= ~good[1:]; near[1:] |= ~good[:-1]          # with the neighbours, so that the two parts join
        z = np.where(near, z, np.nan)
    return r, z


def plot_slice(bulk, t, eh=None, ah=None, anchored=None, ax=None, rmax=None, zmax=None, planar=False, legend=True,
               mirror=True, title=True):
    """Bulk slice of constant boundary time t: event horizon (solid), apparent horizon (dashed),
    boundary-anchored surfaces (thin) and, with `planar`, the depth 1/(pi T) of the local black brane
    (dotted; at first order it coincides with the apparent horizon wherever the fluid is homogeneous).
    The part of the event horizon that is limited by the end of the boundary data (status
    "data_end", on slices close to the end of the run) is dotted: the true horizon is deeper there.
    The boundary black hole is marked on the top edge of the frame, outside it: black triangles
    with their tips on the event horizon r_EH(t), and a grey bar over the trapped shell (the
    region between the two marginally trapped spheres of the boundary).

    `mirror` draws both sides of the axis, -rmax < r < rmax, which shows the whole funnel
    (`mirror=False`: 0 < r < rmax).  The legend is a row underneath the frame (`legend=False`
    for none) and the title is the time (`title=False` for none).  `eh`, `ah` may be single
    Horizon objects or lists, from which the one closest to t is taken.  Returns the axes."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if ax is None:
        _, ax = plt.subplots(figsize=(7.4, 4.9) if mirror else (6.4, 4.9), layout="constrained")
    rmax = bulk.rmax if rmax is None else rmax
    eh, ah = _pick(eh, t), _pick(ah, t)
    rr = np.linspace(0, rmax, 400)
    zs, handles = [], []
    if planar:
        zp = bulk.z_planar(t, rr)
        handles += ax.plot(*both_sides(rr, zp, mirror), ":", color=COLORS["planar"], lw=1.2, label=LABELS["planar"])
        zs.append(zp[rr > 0.6 * rmax].max())
    for k, s in enumerate(_as_list(anchored)):
        l = ax.plot(*both_sides(s.r, s.z, mirror), color=COLORS["anchored"], lw=0.9, alpha=0.8, label=LABELS["anchored"])
        handles += l if k == 0 else []
    if ah is not None:
        handles += ax.plot(*both_sides(ah.r, ah.z, mirror), "--", color=COLORS["apparent"], lw=1.6, label=LABELS["apparent"])
        zs.append(ah.z[ah.r <= rmax].max())
    if eh is not None:
        r, z = eh_curve(bulk, eh)
        handles += ax.plot(*both_sides(*eh_curve(bulk, eh, "reliable"), mirror), color=COLORS["event"], lw=2.0, label=LABELS["event"])
        if not eh.reliable.all():
            handles += ax.plot(*both_sides(*eh_curve(bulk, eh, "data_end"), mirror), ":", color=COLORS["event"], lw=2.0, label=LABELS["limited"])
        if z.size:
            zs.append(z[r <= rmax].max())
    b = bulk.boundary
    zmax = 1.12 * max(zs) if zmax is None and zs else (zmax or 1.0)
    sides = np.array([-1.0, 1.0]) if mirror else np.array([1.0])
    lifted = 0.0
    if np.isfinite(b.r_EH(t)) and b.r_EH(t) <= rmax:
        ax.plot(sides * float(b.r_EH(t)), 0 * sides + 1.0, marker=_triangle(), color="black", mew=0, ms=MS_EH, ls="none",
                clip_on=False, zorder=6, transform=_on_top_edge(ax))
        handles.append(Line2D([], [], marker="v", color="black", ms=7, ls="none", label=LABELS["bnd_event"]))
        lifted = MS_EH / 2
    bar = _shell_bar(b, t, rmax, sides)
    if bar is not None:
        ax.plot(*bar, color=COLORS["shell"], lw=LW_SHELL, solid_capstyle="butt", clip_on=False, zorder=5,
                transform=_on_top_edge(ax, LW_SHELL / 2 + 0.4))
        handles.append(Line2D([], [], color=COLORS["shell"], lw=LW_SHELL, solid_capstyle="butt", label=LABELS["shell"]))
        lifted = max(lifted, LW_SHELL + 0.4)
    ax.set_xlim(-rmax if mirror else 0, rmax); ax.set_ylim(zmax, 0)
    ax.set_xlabel(LABEL_R); ax.set_ylabel(LABEL_Z)
    ax.xaxis.set_label_position("bottom")
    if title:
        ax.set_title(r"$t/\ell_{\rm sp} = %.4g$" % t, pad=6 + lifted)
    if legend:
        _legend_below(ax, handles)
    return ax


def plot_boundary(run, ax=None, quantity="eps", rmax=None, boundary=None, vmax=None, vmin=None):
    """Boundary spacetime diagram: a field over (r, t) with the horizons of the boundary black
    hole.  Returns the axes.

    quantity   "kretschmann": l_sp^4 K, the curvature invariant R_abcd R^abcd of the boundary
               metric, on a logarithmic colour scale from vmin = 1e-15 to vmax = 1;
               "sigma_tilde", "theta_tilde", "a_tilde": shear, expansion and acceleration of the
               fluid in units of the temperature, in per cent, from 0 to vmax = 10, 50 and 5;
               "eps" (default): log10 of the energy density over its value at the outer edge;
               "A": the lapse.
    vmax, vmin the colour range of the first four, if not the one above (vmin: kretschmann only).

    The first four are drawn as in the paper: values above the range are white, the event
    horizon is the solid black curve, the apparent horizon the dashed one and the inner
    marginally trapped surface the dotted one.
    """
    import matplotlib.pyplot as plt
    from .boundary import BoundaryHorizons
    if quantity not in ("eps", "A") and quantity not in BOUNDARY_MAPS:
        raise ValueError(f"quantity must be one of {['eps', 'A', *BOUNDARY_MAPS]}, not {quantity!r}")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.6))
    b = BoundaryHorizons(run) if boundary is None else boundary
    rmax = run.r[-1] if rmax is None else rmax
    k = run.r <= rmax
    ok = np.isfinite(b._r_out)
    if quantity in BOUNDARY_MAPS:
        from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
        lab, top, bottom = BOUNDARY_MAPS[quantity]
        top = top if vmax is None else vmax
        norm = Normalize(0.0, top) if bottom is None else LogNorm(bottom if vmin is None else vmin, top, clip=False)
        cmap = LinearSegmentedColormap.from_list("hades_rainbow", RAINBOW); cmap.set_over("white")
        im = ax.pcolormesh(run.r[k], run.t, run.derived[quantity][:, k], shading="auto", cmap=cmap, norm=norm, rasterized=True)
        ax.figure.colorbar(im, ax=ax, label=lab, extend="max")
        if ok.any():
            ax.plot(b._r_out[ok], run.t[ok], "k--", lw=1.8); ax.plot(b._r_in[ok], run.t[ok], "k:", lw=1.8)
        if b.exists:
            ax.plot(b.eh_r, b.eh_t, "k-", lw=2.4)
        ax.set_ylim(0, run.t[-1])
    else:
        if quantity == "A":
            data, lab = run.derived["A"][:, k], r"$A$"
        else:
            data, lab = np.log10(run.eps[:, k] / run.eps[:, -1:]), r"$\log_{10}\,\epsilon/\epsilon_\infty$"
        im = ax.pcolormesh(run.r[k], run.t, data, shading="auto", cmap="viridis", rasterized=True)
        ax.figure.colorbar(im, ax=ax, label=lab)
        if ok.any():
            ax.plot(b._r_out[ok], run.t[ok], "w--", lw=1.3); ax.plot(b._r_in[ok], run.t[ok], "w--", lw=1.3)
        if b.exists:
            ax.plot(b.eh_r, b.eh_t, "w-", lw=1.6)
    ax.set_xlim(0, rmax); ax.set_xlabel(LABEL_R); ax.set_ylabel(LABEL_T)
    return ax


def to_gif(movie, path=None, width=None, fps=None):
    """Convert a movie file (.mp4) to an animated GIF with ffmpeg, with a palette computed from
    the whole movie and dithering, which keeps smooth shading smooth.  `width` in pixels and
    `fps` reduce the size of the file (default: those of the movie).  Returns the path of the GIF
    (default: the name of the movie with the extension .gif)."""
    import os
    import subprocess
    from matplotlib import animation, rcParams
    if not animation.writers.is_available("ffmpeg"):
        raise RuntimeError("to_gif needs ffmpeg")
    path = os.path.splitext(str(movie))[0] + ".gif" if path is None else str(path)
    pre = ("fps=%g," % fps if fps else "") + ("scale=%d:-1:flags=lanczos," % width if width else "")
    flt = pre + "split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=sierra2_4a"
    subprocess.run([rcParams["animation.ffmpeg_path"], "-y", "-loglevel", "error", "-i", str(movie), "-vf", flt, path], check=True)
    return path


def _write(path, fig, draw, n, fps, hold, dpi):
    """Save the animation of the frames draw(0), ..., draw(n - 1), holding the last one: .mp4
    with H.264 at high quality; .gif through `to_gif` if there is ffmpeg, else with the plain
    GIF writer of Pillow."""
    import os
    import tempfile
    from matplotlib import animation
    frames = list(range(n)) + [n - 1] * int(round(hold * fps))
    anim = animation.FuncAnimation(fig, draw, frames=frames, blit=False)
    even = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    x264 = lambda crf: animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-crf", str(crf), "-pix_fmt", "yuv420p", "-vf", even])
    have = animation.writers.is_available("ffmpeg")
    if str(path).lower().endswith(".gif"):
        if not have:
            anim.save(str(path), writer=animation.PillowWriter(fps=fps), dpi=dpi)
            return path
        with tempfile.TemporaryDirectory() as tmp:
            raw = os.path.join(tmp, "frames.mp4")
            anim.save(raw, writer=x264(8), dpi=dpi)
            to_gif(raw, path)
        return path
    if not have:
        raise RuntimeError("writing %s needs ffmpeg; use a .gif file name instead" % path)
    anim.save(str(path), writer=x264(17), dpi=dpi)
    return path


def movie(path, bulk, eh, ah=None, fps=10, rmax=None, zmax=None, dpi=110, mirror=True, hold=1.5, hold_limited=True):
    """Movie of the bulk horizons, one frame per event horizon in the list `eh` (in the order
    given); `ah` is an optional list of apparent horizons, matched to the frames by time.  The
    upper panel shows the boundary energy density eps/eps_infinity with the trapped shell shaded
    and the boundary event horizon; the lower panel the bulk slice in the style of `plot_slice`
    (`mirror=False` for r > 0 only).

    The part of the event horizon that is limited by the end of the data (status "data_end",
    on the last slices of a run) is dotted and, with `hold_limited`, stays at the deepest value
    found so far instead of coming up towards the boundary (see `hold_limited` in horizon.py;
    `hold_limited=False` draws the depth found).

    The movie lasts len(eh)/fps seconds plus `hold` seconds on the last frame: for a smooth and
    slow movie compute many slices (a hundred or more, closely spaced in time) rather than
    lowering `fps`.  The slices can be kept with `save_horizons` to draw the movie again.

    The file type follows the extension: .mp4 needs ffmpeg, .gif works without it.  Returns `path`."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    eh = _as_list(eh)
    if not eh:
        raise ValueError("need at least one event horizon")
    if hold_limited:
        eh = _hold(eh)
    rmax = bulk.rmax if rmax is None else rmax
    b = bulk.boundary
    curves = [eh_curve(bulk, e) for e in eh]
    ahs = [_pick(ah, e.t) for e in eh]
    if zmax is None:
        zmax = 1.12 * max([z[r <= rmax].max() for r, z in curves if z.size] + [a.z[a.r <= rmax].max() for a in ahs if a is not None])
    rr = np.linspace(-rmax if mirror else 0, rmax, 1000 if mirror else 500)
    prof = [bulk.eps(e.t, np.abs(rr)) / bulk.eps(e.t, bulk.rmax) for e in eh]
    sides = np.array([-1.0, 1.0]) if mirror else np.array([1.0])
    fig = Figure(figsize=(7.4, 7.0))               # drawn off screen, whatever the interactive backend
    FigureCanvasAgg(fig)
    a1, a2 = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[1, 2.2], hspace=0.11,
                                                               left=0.11, right=0.97, top=0.94, bottom=0.17))
    l_eps, = a1.plot([], [], color="black", lw=1.6)
    a1.set_yscale("log"); a1.set_xlim(rr[0], rmax)
    a1.set_ylim(0.5 * min(p.min() for p in prof), 2 * max(p.max() for p in prof))
    a1.set_ylabel(r"$\epsilon/\epsilon_\infty$")
    handles = []
    if any(a is not None for a in ahs):
        l_ah, = a2.plot([], [], "--", color=COLORS["apparent"], lw=1.6, label=LABELS["apparent"]); handles.append(l_ah)
    l_eh, = a2.plot([], [], color=COLORS["event"], lw=2.0, label=LABELS["event"]); handles.append(l_eh)
    l_lim, = a2.plot([], [], ":", color=COLORS["event"], lw=2.0, label=LABELS["held" if hold_limited else "limited"])
    if not all(e.reliable.all() for e in eh):
        handles.append(l_lim)
    m_sh, = a2.plot([], [], color=COLORS["shell"], lw=LW_SHELL, solid_capstyle="butt", clip_on=False, zorder=5,
                    transform=_on_top_edge(a2, LW_SHELL / 2 + 0.4))
    m_eh, = a2.plot([], [], marker=_triangle(), color="black", mew=0, ms=MS_EH, ls="none", clip_on=False, zorder=6,
                    transform=_on_top_edge(a2))
    bars = [_shell_bar(b, e.t, rmax, sides) for e in eh]
    if any(np.isfinite(b.r_EH(e.t)) for e in eh):
        handles.append(Line2D([], [], marker="v", color="black", ms=7, ls="none", label=LABELS["bnd_event"]))
    if any(bar is not None for bar in bars):
        handles.append(Line2D([], [], color=COLORS["shell"], lw=LW_SHELL, solid_capstyle="butt", label=LABELS["shell"]))
    a2.set_xlim(rr[0], rmax); a2.set_ylim(zmax, 0); a2.set_xlabel(LABEL_R); a2.set_ylabel(LABEL_Z)
    _legend_below(a2, handles, pad_points=40.0)
    state = dict(artists=[])

    def draw(i):
        t = eh[i].t
        l_eps.set_data(rr, prof[i])
        for art in state["artists"]:
            art.remove()
        state["artists"] = []
        if bars[i] is not None:
            r1, r2 = float(b.r_in(t)), float(b.r_out(t))
            state["artists"] += [a1.axvspan(s * r1, s * r2, color="0.82", lw=0) for s in sides]
            m_sh.set_data(*bars[i])
        else:
            m_sh.set_data([], [])
        if np.isfinite(b.r_EH(t)):
            rb = float(b.r_EH(t))
            state["artists"] += [a1.axvline(s * rb, color=COLORS["event"], lw=1.0) for s in sides]
            m_eh.set_data(sides * rb, np.ones(sides.size))
        else:
            m_eh.set_data([], [])
        l_eh.set_data(*both_sides(*eh_curve(bulk, eh[i], "reliable"), mirror))
        l_lim.set_data(*both_sides(*eh_curve(bulk, eh[i], "data_end"), mirror))
        if ahs[i] is not None:
            l_ah.set_data(*both_sides(ahs[i].r, ahs[i].z, mirror))
        a1.set_title(r"$t/\ell_{\rm sp} = %.4g$" % t)
        return ()

    return _write(path, fig, draw, len(eh), fps, hold, dpi)


# ------------------------------------------------------------------ three dimensions ----

def _depth_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("depth", [(0.0, "#f1e6d0"), (0.35, "#edc59c"), (0.65, "#e08a6a"), (0.9, "#b9303a"), (1.0, "#8c1c2c")])


def _resample(r, z, good, rmax, zmax, n):
    """n points equally spaced in arc length along the curve (r, z) (lengths in units of the frame),
    so that a vertical wall gets as many rings as a flat part.  Returns r, z, good."""
    k = np.isfinite(z) & (r <= rmax)
    r, z, good = r[k], z[k], good[k]
    if r.size < 2:
        return r, z, good
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r) / rmax, np.diff(z) / zmax))])
    u = np.linspace(0, s[-1], n)
    return np.interp(u, s, r), np.interp(u, s, z), np.interp(u, s, good.astype(float)) > 0.5


def _revolve(r, z, phi):
    """Quadrilaterals (n, 4, 3) of the surface of revolution of the curve (r, z) about the axis
    r = 0, over the angles phi, and for each the mean depth and the index along the curve."""
    R, P = np.meshgrid(r, phi, indexing="ij")
    X, Y, Z = R * np.cos(P), R * np.sin(P), np.repeat(z[:, None], phi.size, 1)
    V = np.stack([X, Y, Z], -1)
    quads = np.stack([V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]], 2).reshape(-1, 4, 3)
    index = np.repeat(np.arange(r.size - 1), phi.size - 1)
    return quads, quads[:, :, 2].mean(1), index


def _shade(quads, rgba, rmax, zmax, light=(-0.45, -0.55, 0.7), ambient=0.42):
    """Lambert shading of the faces, as seen in the frame (z = 0 on top)."""
    q = quads / np.array([rmax, rmax, -zmax])
    nrm = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    l = np.array(light) / np.linalg.norm(light)
    out = rgba.copy()
    rim = 1 - 0.25 * (np.hypot(q[:, :, 0], q[:, :, 1]).mean(1)) ** 2          # a little darker towards the rim of the frame
    out[:, :3] *= ((ambient + (1 - ambient) * np.abs(nrm @ l)) * rim)[:, None]
    return out


def _surfaces_3d(bulk, eh, ah, rmax, zmax, cut, azim, nphi=181, nring=260):
    """Faces and colours of the event horizon (and of the apparent horizon) of one slice."""
    c0 = np.radians(azim)
    phi = np.linspace(c0 + np.radians(cut) / 2, c0 + 2 * np.pi - np.radians(cut) / 2, nphi)
    cmap = _depth_cmap()
    quads, cols = [], []
    r, z = eh_curve(bulk, eh)
    if ah is not None and cut > 0:
        # the apparent horizon where it is not the event horizon: inside the funnel, and under the tip
        apart = ah.r < r[0] if r.size else np.ones(ah.r.size, bool)
        if r.size:
            apart |= ah.z < np.interp(ah.r, r, z) - 0.004 * zmax
        last = int(np.nonzero(apart)[0].max()) + 2 if apart.any() else 0
        if last > 2:
            ra, za, _ = _resample(ah.r[:last], ah.z[:last], np.ones(last, bool), rmax, zmax, nring // 2)
            q, d, _ = _revolve(ra, za, phi)
            c = np.tile(np.array([0.36, 0.38, 0.42, 1.0]), (q.shape[0], 1))
            quads.append(q); cols.append(_shade(q, c, rmax, zmax))
    good = np.ones(r.size, bool); good[-eh.reliable[np.isfinite(eh.z) & (eh.z > 0)].size:] = eh.reliable[np.isfinite(eh.z) & (eh.z > 0)]
    r, z, good = _resample(r, z, good, rmax, zmax, nring)
    if r.size > 1:
        q, d, k = _revolve(r, z, phi)
        c = cmap(np.clip(d / zmax, 0, 1))
        c = _shade(q, c, rmax, zmax)
        lim = ~(good[k] & good[k + 1])                           # limited by the end of the data: pale
        c[lim, :3] = 0.3 * c[lim, :3] + 0.7
        quads.append(q); cols.append(c)
    if not quads:
        return np.zeros((0, 4, 3)), np.zeros((0, 4))
    return np.concatenate(quads), np.concatenate(cols)


def _draw_3d(ax, bulk, t, eh, ah, rmax, zmax, cut, azim, nphi=181, nring=260):
    """Add one slice to 3D axes; returns the artists."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    quads, cols = _surfaces_3d(bulk, eh, ah, rmax, zmax, cut, azim, nphi, nring)
    # faces with antialiasing, and edges of the colour of the face to close the hairlines between them
    arts = [ax.add_collection3d(Poly3DCollection(quads, facecolors=cols, edgecolors=cols, linewidths=0.25, antialiaseds=True))]
    b = bulk.boundary
    th = np.linspace(0, 2 * np.pi, 181)
    if eh.info.get("restricted", True) and np.isfinite(b.r_EH(t)) and b.r_EH(t) <= rmax:
        rb = float(b.r_EH(t))
        arts += ax.plot(rb * np.cos(th), rb * np.sin(th), 0 * th, color="black", lw=1.8, zorder=10)
    if np.isfinite(b.r_out(t)):
        for rs in (float(b.r_in(t)), float(b.r_out(t))):
            if rs <= rmax:
                arts += ax.plot(rs * np.cos(th), rs * np.sin(th), 0 * th, color=COLORS["shell"], lw=1.2, zorder=9)
    return arts


def _axes_3d(fig, rmax, zmax, elev, azim, ax=None):
    ax = fig.add_subplot(111, projection="3d") if ax is None else ax
    ax.set_xlim(-rmax, rmax); ax.set_ylim(-rmax, rmax); ax.set_zlim(zmax, 0)          # z = 0 on top
    ax.set_box_aspect((1, 1, 0.72), zoom=1.08)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel(LABEL_R, labelpad=6); ax.set_ylabel(LABEL_R, labelpad=6); ax.set_zlabel(LABEL_Z, labelpad=4)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0)); axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1); axis._axinfo["grid"]["linewidth"] = 0.5
    return ax


def plot_slice_3d(bulk, t, eh, ah=None, ax=None, rmax=None, zmax=None, cut=0.0, elev=24.0, azim=-58.0, title=True, mesh=(181, 260)):
    """The event horizon of the slice t as a surface in (x, y, z): the curve z_EH(r) revolved
    about the axis of symmetry, with the boundary z = 0 on top.  A funnel is an open tube that
    ends on the boundary event horizon (black circle); the grey circles are the edges of the
    trapped shell of the boundary.  The surface is coloured by depth; where it is limited by the
    end of the data (status "data_end") it is pale.

    cut : opening angle in degrees of a wedge removed on the side of the viewer, to look inside;
        with `ah` the apparent horizon is then drawn (grey) where it differs from the event
        horizon, that is inside the funnel.
    elev, azim : direction of view in degrees.
    mesh : number of angles and of rings of the surface; (73, 120) draws four times faster.
    ax : 3D axes to draw in (made with projection="3d"); limits and view are set here.
    Returns the axes.  Save with dpi of 200 or more for print."""
    import matplotlib.pyplot as plt
    eh, ah = _pick(eh, t), _pick(ah, t)
    rmax = bulk.rmax if rmax is None else rmax
    if zmax is None:
        r, z = eh_curve(bulk, eh)
        zmax = 1.12 * max([z[r <= rmax].max()] + ([ah.z[ah.r <= rmax].max()] if ah is not None else []))
    if ax is None:
        fig = plt.figure(figsize=(7.0, 6.0))
        ax = _axes_3d(fig, rmax, zmax, elev, azim)
        fig.subplots_adjust(left=0.0, right=0.94, bottom=0.02, top=0.98)
    else:                                                  # axes of the caller, made with projection="3d"
        if not hasattr(ax, "set_zlim"):
            raise ValueError('ax must be a 3D axes: fig.add_subplot(..., projection="3d")')
        _axes_3d(None, rmax, zmax, elev, azim, ax)
    _draw_3d(ax, bulk, t, eh, ah, rmax, zmax, cut, azim, *mesh)
    if title:
        ax.set_title(r"$t/\ell_{\rm sp} = %.4g$" % t, y=0.95)
    return ax


def movie_3d(path, bulk, eh, ah=None, fps=10, rmax=None, zmax=None, dpi=150, hold=1.5, cut=0.0, elev=24.0, azim=-58.0, rotate=0.0,
             hold_limited=True, mesh=(181, 260)):
    """Movie of the event horizon as a surface of revolution (see `plot_slice_3d`), one frame per
    event horizon of the list `eh`; `ah` is an optional list of apparent horizons, visible inside
    the funnel when a wedge is removed (`cut`, in degrees).  `rotate` turns the view by that many
    degrees in total over the movie.  `hold_limited` and the file types are as in `movie`;
    `mesh` and `dpi` set the quality (a frame takes about a second with the defaults)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    eh = _as_list(eh)
    if not eh:
        raise ValueError("need at least one event horizon")
    if hold_limited:
        eh = _hold(eh)
    rmax = bulk.rmax if rmax is None else rmax
    ahs = [_pick(ah, e.t) for e in eh]
    if zmax is None:
        curves = [eh_curve(bulk, e) for e in eh]
        zmax = 1.12 * max([z[r <= rmax].max() for r, z in curves if z.size] + [a.z[a.r <= rmax].max() for a in ahs if a is not None])
    fig = Figure(figsize=(7.0, 6.0))
    FigureCanvasAgg(fig)
    ax = _axes_3d(fig, rmax, zmax, elev, azim)
    fig.subplots_adjust(left=0.0, right=0.94, bottom=0.02, top=0.98)
    state = dict(artists=[])

    def draw(i):
        for art in state["artists"]:
            art.remove()
        az = azim + rotate * i / max(len(eh) - 1, 1)
        ax.view_init(elev=elev, azim=az)
        state["artists"] = _draw_3d(ax, bulk, eh[i].t, eh[i], ahs[i], rmax, zmax, cut, az, *mesh)
        ax.set_title(r"$t/\ell_{\rm sp} = %.4g$" % eh[i].t, y=0.95)
        return ()

    return _write(path, fig, draw, len(eh), fps, hold, dpi)
