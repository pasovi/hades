"""Result container for horizon curves, and files of them."""
import json
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Horizon:
    """A horizon z(r) on the slice of constant boundary time t.

    kind : "event", "apparent" or "anchored"
    t : boundary time of the slice
    r, z : the curve.  For an event horizon z = 0 where the horizon has reached the boundary
        (the points of the slice inside the funnel) and inf where nothing is trapped.
    status : per-point labels for event horizons ("ok", "funnel", "noEH", "data_end"), else None
    info : solver details (order, convergence, residual, anchor, ...)
    """
    kind: str
    t: float
    r: np.ndarray
    z: np.ndarray
    status: object = None
    info: dict = field(default_factory=dict)

    def __call__(self, r):
        """z at radius r (linear interpolation)."""
        return np.interp(r, self.r, self.z)

    @property
    def funnel_edge(self):
        """First radius of an event-horizon scan at which the horizon is in the bulk (z > 0), or
        None if the horizon does not reach the boundary on this slice."""
        if self.kind != "event" or not (self.z == 0).any() or not (self.z > 0).any():
            return None
        return float(self.r[np.argmax(self.z > 0)])

    @property
    def reliable(self):
        """Per point: False where an event horizon is limited by the end of the boundary data
        (status "data_end"), True elsewhere."""
        if self.status is None:
            return np.ones(np.shape(self.r), bool)
        return np.asarray(self.status) != "data_end"

    def __repr__(self):
        ok = np.isfinite(self.z) & (self.z > 0)
        return "Horizon(%s, t = %g, %d points, z in [%.4g, %.4g])" % (
            self.kind, self.t, self.r.size, self.z[ok].min() if ok.any() else 0.0, self.z[ok].max() if ok.any() else 0.0)


def hold_limited(horizons):
    """Event horizons with the points limited by the end of the boundary data (status "data_end")
    kept from coming back up towards the boundary.

    Close to the end of a run the horizon found away from the boundary black hole is too shallow,
    and more so on each later slice, only because the rays run out of data.  The depth found is a
    lower bound of the true one, and the true horizon away from the black hole deepens with time
    (the plasma cools).  So in a sequence of slices the best lower bound at a radius is the
    deepest value found there so far: this replaces the depth of a limited point by the depth of
    the same radius on the previous slice whenever that is deeper.  The horizon then follows the
    search while it still deepens and stays put afterwards.  The status is unchanged, so the held
    part is still drawn dotted; `info["held"]` counts the points moved.  Returns a new list in
    the order given; slices are processed in order of time."""
    hs = list(horizons)
    out, last = [None] * len(hs), None
    for i in np.argsort([h.t for h in hs], kind="stable"):
        h = hs[i]
        if h.kind != "event" or h.status is None:
            out[i] = h
            continue
        z, bad, held = np.array(h.z, float), ~h.reliable, 0
        if bad.any() and last is not None:
            before = np.interp(h.r[bad], last[0], last[1])
            held = int(np.sum(~(z[bad] >= before)))
            z[bad] = np.fmax(z[bad], before)
        out[i] = Horizon(h.kind, h.t, h.r, z, h.status, dict(h.info, held=held))
        known = np.isfinite(z) & (z > 0)
        if known.any():
            last = (np.asarray(h.r, float)[known], z[known])
    return out


def save_horizons(path, horizons):
    """Write a Horizon or a list of them to an HDF5 file (to draw figures and movies again without
    repeating the search).  Returns `path`."""
    import h5py
    hs = [horizons] if isinstance(horizons, Horizon) else list(horizons)
    plain = lambda o: o.tolist() if isinstance(o, (np.ndarray, np.generic)) else str(o)
    with h5py.File(path, "w") as f:
        for k, h in enumerate(hs):
            g = f.create_group("%05d" % k)
            g.attrs["kind"], g.attrs["t"], g.attrs["info"] = h.kind, float(h.t), json.dumps(h.info, default=plain)
            g["r"], g["z"] = np.asarray(h.r, float), np.asarray(h.z, float)
            if h.status is not None:
                g["status"] = np.asarray(h.status, dtype="S")
    return path


def load_horizons(path):
    """The list of Horizon written by `save_horizons`."""
    import h5py
    out = []
    with h5py.File(path, "r") as f:
        for k in sorted(f.keys()):
            g = f[k]
            status = g["status"][:].astype(str) if "status" in g else None
            out.append(Horizon(str(g.attrs["kind"]), float(g.attrs["t"]), g["r"][:], g["z"][:], status, json.loads(g.attrs["info"])))
    return out
