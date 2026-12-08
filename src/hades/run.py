"""Container for the output of a boundary collapse simulation."""
import numpy as np
import h5py

FIELDS = ("R", "U", "M", "eps")
DERIVS = ("Rp", "Up", "epsp")


class Run:
    """Snapshots of a Misner-Sharp run on the grid (t, r).

    Attributes
    ----------
    t : (Nt,) times of the stored snapshots
    r : (Nr,) comoving radius
    R, U, M, eps : (Nt, Nr) areal radius, velocity, Misner-Sharp mass, energy density
    Rp, Up, epsp : (Nt, Nr) radial derivatives R', U', eps' (None for data read from files
        that do not store them; they are then recomputed on the stored grid)
    params, summary : dicts with the solver settings and the outcome of the run
    diag : dict of time series (lapse at the origin, min of U + Gamma, apparent horizon, ...)
    final : dict with the last state on the full solver grid (to continue the run)
    """

    def __init__(self, t, r, R, U, M, eps, Rp=None, Up=None, epsp=None, params=None, diag=None, summary=None, final=None):
        self.t = np.asarray(t, float); self.r = np.asarray(r, float)
        self.R, self.U, self.M, self.eps = (np.asarray(a, float) for a in (R, U, M, eps))
        self.Rp, self.Up, self.epsp = Rp, Up, epsp
        self.params = dict(params or {}); self.diag = dict(diag or {}); self.summary = dict(summary or {})
        self.final = final
        self._derived = None
        for a in (self.R, self.U, self.M, self.eps):
            if a.shape != (self.t.size, self.r.size):
                raise ValueError("fields must have shape (len(t), len(r))")

    # ------------------------------------------------------------------
    @classmethod
    def from_solver(cls, out):
        return cls(out["t"], out["r"], out["R"], out["U"], out["M"], out["eps"], out["Rp"], out["Up"], out["epsp"],
                   params=out["params"], diag=out["diag"], summary=out["summary"], final=out["final"])

    @property
    def outcome(self):
        return self.summary.get("outcome", "unknown")

    @property
    def dr(self):
        return float(self.r[1] - self.r[0])

    def __repr__(self):
        return "Run(%d x %d snapshots, t in [%g, %g], r in [0, %g], outcome: %s)" % (
            self.t.size, self.r.size, self.t[0], self.t[-1], self.r[-1], self.outcome)

    @property
    def derived(self):
        """Derived boundary fields (see hades.boundary.derived_fields), computed once."""
        if self._derived is None:
            from .boundary import derived_fields
            self._derived = derived_fields(self)
        return self._derived

    # ------------------------------------------------------------------
    def save(self, path, compression="gzip"):
        """Write the run to an HDF5 file (readable with `Run.load`)."""
        with h5py.File(path, "w") as f:
            f["t"] = self.t; f["r"] = self.r
            for k in FIELDS + DERIVS:
                a = getattr(self, k)
                if a is not None:
                    f.create_dataset(k, data=a, compression=compression, shuffle=True)
            for name, d in (("params", self.params), ("summary", self.summary), ("diag", self.diag)):
                g = f.create_group(name)
                for k, v in d.items():
                    g[k] = v
            if self.final is not None:
                g = f.create_group("final")
                for k, v in self.final.items():
                    g[k] = v
        return path

    @classmethod
    def load(cls, path):
        """Read a file written by `Run.save`."""
        def val(x):
            x = x[()]
            return x.decode() if isinstance(x, bytes) else (x.item() if np.ndim(x) == 0 else x)
        with h5py.File(path, "r") as f:
            kw = {k: f[k][()] for k in FIELDS}
            kw.update({k: (f[k][()] if k in f else None) for k in DERIVS})
            groups = {name: ({k: val(v) for k, v in f[name].items()} if name in f else None)
                      for name in ("params", "summary", "diag", "final")}
            return cls(f["t"][()], f["r"][()], **kw, **groups)

    @classmethod
    def from_reference(cls, path, t_stride=1, r_stride=1):
        """Read the raw output of the reference solvers: the Mathematica export (one compound
        dataset `Dataset1` with ER, EU, EM, Eeps, Et, xgrid) or the files written by the Julia
        `MisnerSharp.jl` (the same arrays as plain datasets).  Radial derivatives are not
        stored there; they are recomputed on the stored grid."""
        with h5py.File(path, "r") as f:
            if "Dataset1" in f:
                rec = f["Dataset1"][()]
                get = lambda k: np.asarray(rec[k])
            else:
                get = lambda k: f[k][()]
            t = get("Et")[::t_stride]; r = get("xgrid")[::r_stride]
            a = {k: np.ascontiguousarray(get(src)[::t_stride, ::r_stride]) for k, src in zip(FIELDS, ("ER", "EU", "EM", "Eeps"))}
            summary = {}
            if "summary" in f:
                for k, v in f["summary"].items():
                    v = v[()]
                    summary[k] = v.decode() if isinstance(v, bytes) else v
        return cls(t, r, **a, summary=summary)
