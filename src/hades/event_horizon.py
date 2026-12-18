"""Bulk event horizon by shooting null geodesics.

A bulk point (t, r, z) is outside the event horizon if some future-directed null ray from it
reaches the AdS boundary outside the boundary black hole before the end of the boundary data.
z_EH(t, r) is the largest depth from which this is possible, found by bisection in z.

For every starting point the search over directions (the coordinate velocity dr/dt) is: a scan
of the window +-3 A/B (A/B is the boundary light speed); refinement of every transition between
rays that fall into the bulk and rays that reach the boundary inside the boundary black hole
(on the wall of the funnel the escaping directions sit at such a transition, in a slot only
~1e-4 A/B wide); and refinement around the directions that survive longest (away from the
funnel the escaping directions are the peak of the survival time).

The boundary data end at a finite time, so this is the event horizon of the simulated region:
a ray that is still in the bulk at the end of the data counts as trapped.  On slices close to
the end of the data this makes the horizon found shallower than the true one; the points where
the search depended on such rays are labelled "data_end".

On the wall of the funnel the slot of escaping directions closes as the horizon is approached,
so the depth found there depends on the resolution of the search (dir_tol, n_sub); the value
is a lower bound.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .geodesics import shoot, ESCAPED, INSIDE_BH, DEEP, TMAX
from .horizon import Horizon


def escapes(bulk, t0, r0, z0, restricted=True, v_scale=3.0, n_scan=61, n_refine=3, dir_tol=1e-4, n_sub=9, **kw):
    """Is there a future-directed null ray from (t0, r0, z0) that escapes?  Returns
    (escaped, number of rays, undecided): `undecided` is True if nothing escaped but some ray was
    still in the bulk when the data ended, so that "trapped" rests on the end of the data.  Rays
    that end next to the boundary black hole (within 2 % of the radius of its event horizon) do
    not count: they are the rays that skim the boundary horizon from a point on the wall of the
    funnel, at any time, and their fate is that of the boundary horizon itself."""
    if n_sub < 2:
        raise ValueError("n_sub must be at least 2")
    fv = bulk.scalars(t0, r0)
    v = float(v_scale * fv[0, 0, 0] / fv[2, 0, 0])
    lo, hi = -v, v
    n = 0
    late = False
    b = bulk.boundary
    r_bh = 1.02 * float(b.r_EH(bulk.tmax)) if restricted and b.exists else -1.0
    r_bh = r_bh if np.isfinite(r_bh) else -1.0
    for _ in range(3):                       # widen the window if the best direction is on its edge
        xs = np.linspace(lo, hi, n_scan)
        o, tf, rf = shoot(bulk, t0, r0, z0, xs, restricted, stop_on_escape=True, **kw); n += xs.size
        if (o == ESCAPED).any():
            return True, n, False
        late = late or bool(((o == TMAX) & (np.abs(rf) > r_bh)).any())
        score = tf - t0
        ib = int(np.argmax(score))
        if 0 < ib < n_scan - 1:
            break
        lo -= v; hi += v
    trans = [(xs[k], xs[k + 1], o[k], o[k + 1]) for k in range(n_scan - 1) if {o[k], o[k + 1]} == {DEEP, INSIDE_BH}]
    maxima = [k for k in range(1, n_scan - 1) if score[k] >= score[k - 1] and score[k] >= score[k + 1]] or [ib]
    maxima = sorted(maxima, key=lambda k: -score[k])[:n_refine]
    peaks = [(xs[max(k - 1, 0)], xs[min(k + 1, n_scan - 1)]) for k in maxima]
    while trans or peaks:
        pts = np.concatenate([np.linspace(a, b, n_sub + 2)[1:-1] for a, b, *_ in trans + peaks])
        o2, tf2, rf2 = shoot(bulk, t0, r0, z0, pts, restricted, stop_on_escape=True, **kw); n += pts.size
        if (o2 == ESCAPED).any():
            return True, n, False
        late = late or bool(((o2 == TMAX) & (np.abs(rf2) > r_bh)).any())
        new_trans, new_peaks, j = [], [], 0
        for a, b, oa, ob in trans:
            grid = np.linspace(a, b, n_sub + 2); types = np.r_[oa, o2[j:j + n_sub], ob]; j += n_sub
            k = int(np.argmax(types != oa))
            if b - a > dir_tol * v:
                new_trans.append((grid[k - 1], grid[k], types[k - 1], types[k]))
        for a, b in peaks:
            grid = np.linspace(a, b, n_sub + 2); k = int(np.argmax(tf2[j:j + n_sub])) + 1; j += n_sub
            if b - a > dir_tol * v:
                new_peaks.append((grid[k - 1], grid[k + 1]))
        trans, peaks = new_trans, new_peaks
    return False, n, late


def horizon_z(bulk, t0, r0, restricted=True, z_lo=None, z_hi=None, rel_tol=1e-4, z_deep=500.0, **kw):
    """z_EH(t0, r0) by bisection in the starting depth, between z_lo (default: twice the depth z_cut
    at which a ray is taken to have reached the boundary, 2e-6) and z_hi (default: 2.5 eps^(-1/4),
    increased until nothing escapes).  Returns (z, status, rays) with status

    "ok"        the horizon is at z;
    "data_end"  as "ok", but the last point found to be trapped (within rel_tol of z) had rays that
                were still in the bulk, away from the boundary black hole, when the data ended:
                the horizon of the full spacetime may be deeper, by an amount that grows as t0
                approaches the end of the data;
    "funnel"    nothing escapes even from z_lo: the horizon is on the boundary, z = 0;
    "noEH"      everything escapes down to z_deep, z = inf."""
    if z_lo is None:
        z_lo = 2.0 * kw.get("z_cut", 1e-6)
    if z_hi is None:
        z_hi = 2.5 * float(bulk.eps(t0, r0)) ** -0.25
    n = 0
    e, k, _ = escapes(bulk, t0, r0, z_lo, restricted, z_deep=z_deep, **kw); n += k
    if not e:
        return 0.0, "funnel", n
    e, k, late = escapes(bulk, t0, r0, z_hi, restricted, z_deep=z_deep, **kw); n += k
    while e:
        z_hi *= 1.5
        if z_hi > 0.9 * z_deep:
            return np.inf, "noEH", n
        e, k, late = escapes(bulk, t0, r0, z_hi, restricted, z_deep=z_deep, **kw); n += k
    while z_hi - z_lo > rel_tol * z_hi:
        zm = 0.5 * (z_lo + z_hi)
        e, k, l = escapes(bulk, t0, r0, zm, restricted, z_deep=z_deep, **kw); n += k
        if e:
            z_lo = zm
        else:
            z_hi, late = zm, l
    return 0.5 * (z_lo + z_hi), ("data_end" if late else "ok"), n


def _to_refine(r, z, rb, dr_min, jump=0.04, bend=0.004):
    """Radii to add to the scan (r, z) of one slice: the midpoints of the intervals wider than
    dr_min across which the horizon is not resolved, i.e. z changes by more than `jump` or
    departs from the straight line through the neighbouring points by more than `bend` (both in
    units of the typical depth of the slice).  With a funnel (rb = radius of the boundary event
    horizon, where the wall meets the boundary) only r > rb is considered."""
    ok = np.isfinite(z)
    x, y = r[ok], z[ok]
    if np.isfinite(rb):
        keep = x > rb
        x, y = np.r_[rb, x[keep]], np.r_[0.0, y[keep]]
    if x.size < 2 or not (y > 0).any():
        return np.zeros(0)
    zref = float(np.median(y[y > 0]))
    dev = np.zeros(x.size)                                    # departure from the chord of the neighbours
    dev[1:-1] = np.abs(y[1:-1] - (y[:-2] + (y[2:] - y[:-2]) * (x[1:-1] - x[:-2]) / (x[2:] - x[:-2])))
    if x[0] == 0:
        dev[0] = abs(y[0] - y[1])                             # the curve is even in r
    bad = (np.abs(np.diff(y)) > jump * zref) | (np.maximum(dev[:-1], dev[1:]) > bend * zref)
    bad &= np.diff(x) > dr_min * (1 + 1e-9)
    return 0.5 * (x[:-1] + x[1:])[bad]


def event_horizon(bulk, t, r=None, restricted=True, workers=None, refine=None, dr_min=0.25, **kw):
    """Event horizon z_EH(r) on the slice t.

    Parameters
    ----------
    bulk : BulkGeometry
    t : boundary time, or a sequence of times (a list of Horizon is then returned)
    r : radii of the scan (default: 0, 2, ..., r_max)
    restricted : True (default): a ray must reach the boundary outside the boundary black hole
        to escape, so the horizon ends on the boundary event horizon and opens into a funnel.
        False: reaching the boundary anywhere counts.
    workers : number of threads (default: all cores)
    refine : add radii where the scan does not resolve the horizon (the wall of the funnel, the
        tip that rises towards the boundary before the funnel opens), halving the spacing there
        until it is `dr_min`.  Default: True for the default radii, False if `r` is given, so
        that a scan on given radii returns exactly those radii.
    dr_min : smallest spacing of the refinement (0.25)
    kw : rel_tol (1e-4), z_lo (2 z_cut), dir_tol (1e-4), n_scan (61), z_cut (1e-6), z_deep (500), ...

    Returns
    -------
    Horizon with z = 0 at the radii inside the funnel and status "ok" / "funnel" / "noEH" /
    "data_end" per radius.  "data_end" marks the radii where the horizon found is limited by the
    end of the boundary data (see `horizon_z`): this happens on slices close to the end of the
    run, first by a part in a thousand and then growing; `Horizon.reliable` is False there.
    """
    if np.ndim(t) > 0:
        return [event_horizon(bulk, ti, r, restricted, workers, refine, dr_min, **kw) for ti in t]
    refine = r is None if refine is None else refine
    r = np.arange(0.0, bulk.rmax + 1e-9, 2.0) if r is None else np.atleast_1d(np.asarray(r, float))
    workers = workers or os.cpu_count() or 1
    job = lambda r0: horizon_z(bulk, float(t), float(r0), restricted, **kw)

    def scan(radii):
        if workers > 1 and radii.size > 1:
            with ThreadPoolExecutor(workers) as pool:
                return list(pool.map(job, radii))
        return [job(r0) for r0 in radii]

    res = scan(r)
    z, status, rays = np.array([x[0] for x in res]), np.array([x[1] for x in res]), int(sum(x[2] for x in res))
    added = 0
    if refine and r.size > 1:
        o = np.argsort(r); r, z, status = r[o], z[o], status[o]
        b = bulk.boundary
        rb = float(b.r_EH(t)) if restricted and b.exists and (z == 0).any() else np.nan
        for _ in range(12):
            new = _to_refine(r, z, rb, dr_min)
            if new.size == 0:
                break
            res = scan(new); added += new.size; rays += int(sum(x[2] for x in res))
            r = np.r_[r, new]; z = np.r_[z, [x[0] for x in res]]; status = np.r_[status, [x[1] for x in res]]
            o = np.argsort(r); r, z, status = r[o], z[o], status[o]
    return Horizon("event", float(t), r, z, status=status,
                   info=dict(order=bulk.order, restricted=bool(restricted and bulk.boundary.exists), rays=rays, refined=added))
