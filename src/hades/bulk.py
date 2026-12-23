"""First-order fluid/gravity geometry dual to a boundary collapse.

Coordinates (t, r, rho) with the AdS boundary at rho -> infinity; z = 1/rho.  The metric is

    ds^2 = 2A dt drho + g_tt dt^2 + 2 g_tr dt dr + g_rr dr^2 + g_O dOmega^2

    g_tt = -A^2 rho^2 + eps A^2/rho^2 + (2/3) rho A^2 theta
    g_tr = rho A a
    g_rr = rho^2 B^2 [1 + (4/3) b F(b rho) xi]
    g_O  = rho^2 R^2 [1 - (2/3) b F(b rho) xi],      b = eps^(-1/4) = 1/(pi T)

    F(x) = (1/4) [ ln((1+x)^2 (1+x^2)/x^4) - 2 arctan x + pi ]

where A, B, R are the boundary metric functions, eps the energy density, theta the expansion,
xi the shear scalar and a = A'/A the acceleration of the fluid.  The terms with theta, a and
xi are of first order in boundary derivatives; `order="LO"` drops them.

The seven boundary scalars are interpolated with bicubic splines in (t, r), and every derivative
of the metric is taken from those splines, so the metric is an exactly differentiable function
and the null geodesic flow is exactly Hamiltonian.
"""
import numpy as np
from scipy.interpolate import RectBivariateSpline, NdBSpline

from . import _generated as gen
from .boundary import BoundaryHorizons

NAMES = ("A", "eps", "B", "theta", "shear", "acc", "R")
ODD = ("acc", "R")                       # odd under r -> -r; the others are even
COMPS = ("gtt", "gtr", "grr", "gO")
SUF1 = ("", "_t", "_r", "_p")
SUF2 = SUF1 + ("_tt", "_tr", "_tp", "_rr", "_rp", "_pp")


def F(x):
    """F(x) = int_x^inf (y^3 - 1)/(y (y^4 - 1)) dy;  F -> 1/x for large x."""
    return 0.25 * (np.log((1 + x) ** 2 * (1 + x ** 2) / x ** 4) - 2 * np.arctan(x) + np.pi)


def _order(order):
    if isinstance(order, str):
        o = order.upper()
        if o not in ("LO", "NLO"):
            raise ValueError("order must be 'LO' or 'NLO'")
        return 1.0 if o == "NLO" else 0.0
    return float(order)


class BulkGeometry:
    """Bulk geometry dual to a `Run`.

    Parameters
    ----------
    run : Run
    order : "NLO" (first order in boundary derivatives, default) or "LO"
    tmin, tmax : restrict the splines to this time window (saves memory for long runs)

    Attributes
    ----------
    boundary : BoundaryHorizons of the run (apparent and event horizon of the boundary black hole)
    t, r : the grid of the underlying data;  tmin, tmax, rmax : its extent
    """

    def __init__(self, run, order="NLO", tmin=None, tmax=None):
        self.run = run
        self.nlo = _order(order)
        k = np.ones(run.t.size, bool)
        if tmin is not None:
            k &= run.t >= tmin
        if tmax is not None:
            k &= run.t <= tmax
        self.t, self.r = run.t[k], run.r
        if self.t.size < 4:
            raise ValueError("need at least four snapshots in the time window")
        f = run.derived
        data = {n: (f[n] if n in f else getattr(run, n))[k] for n in NAMES}
        for n, a in data.items():
            if not np.isfinite(a).all():
                raise ValueError("the boundary field %s is not finite everywhere" % n)
        coef = []
        for n in NAMES:
            s = RectBivariateSpline(self.t, self.r, data[n], kx=3, ky=3, s=0)
            tx, ty, c = s.tck[:3]
            coef.append(c.reshape(tx.size - 4, ty.size - 4))
        self.spl = NdBSpline((tx, ty), np.stack(coef, -1), k=3)
        self.tmin, self.tmax, self.rmax = float(self.t[0]), float(self.t[-1]), float(self.r[-1])
        self.boundary = BoundaryHorizons(run)
        self._kernel_args = None

    @property
    def order(self):
        return "NLO" if self.nlo else "LO"

    def with_order(self, order):
        """The same geometry at another order (shares the splines)."""
        import copy
        g = copy.copy(self)
        g.nlo = _order(order)
        return g

    def __repr__(self):
        return "BulkGeometry(%s, t in [%g, %g], r in [0, %g])" % (self.order, self.tmin, self.tmax, self.rmax)

    # ------------------------------------------------------------------ boundary scalars
    def scalars(self, t, r, order=1):
        """Values and derivatives of the seven boundary scalars (A, eps, B, theta, shear, acc, R):
        array of shape (7, 3, N) with (X, X_t, X_r), or (7, 6, N) with X_tt, X_tr, X_rr as well
        for order = 2.  r < 0 is continued by parity; t is clipped to the data."""
        t = np.clip(np.asarray(t, float), self.tmin, self.tmax)
        r = np.asarray(r, float)
        t, r = np.broadcast_arrays(t, r)
        sgn = np.where(r.ravel() < 0, -1.0, 1.0)
        xi = np.stack([t.ravel(), np.minimum(np.abs(r).ravel(), self.rmax)], -1)
        nus = [(0, 0), (1, 0), (0, 1)] + ([(2, 0), (1, 1), (0, 2)] if order == 2 else [])
        v = np.stack([self.spl(xi, nu=nu).T for nu in nus], 1)
        for k, n in enumerate(NAMES):
            if n in ODD:
                v[k, 0] *= sgn; v[k, 1] *= sgn
                if order == 2:
                    v[k, 3] *= sgn; v[k, 5] *= sgn
            else:
                v[k, 2] *= sgn
                if order == 2:
                    v[k, 4] *= sgn
        return v

    def scalar(self, name, t, r):
        """One boundary scalar at (t, r)."""
        v = self.scalars(t, r)[NAMES.index(name), 0]
        return float(v[0]) if np.ndim(t) == 0 and np.ndim(r) == 0 else v.reshape(np.broadcast(t, r).shape)

    def eps(self, t, r):
        return self.scalar("eps", t, r)

    def temperature(self, t, r):
        """Local temperature T = eps^(1/4)/pi."""
        return self.eps(t, r) ** 0.25 / np.pi

    def z_planar(self, t, r):
        """Depth 1/(pi T) = eps^(-1/4) of the horizon of the homogeneous black brane with the local
        energy density."""
        return self.eps(t, r) ** -0.25

    # ------------------------------------------------------------------ metric
    def metric_from_scalars(self, fv, rho, second=None):
        """Metric components and derivatives at rho for fv = self.scalars(...): dict with gtt, gtt_t,
        gtt_r, gtt_p (p = rho), ... for gtt, gtr, grr, gO, plus A, A_t, A_r; with `second` also the
        second derivatives (suffixes tt, tr, tp, rr, rp, pp).  If fv has no second derivatives of the
        scalars, only those with at least one p are meaningful."""
        rho = np.asarray(rho, float)
        if second is None:
            second = fv.shape[1] == 6
        shape = np.broadcast_shapes(rho.shape, fv.shape[2:])
        z = np.zeros(fv.shape[2:])
        args = [rho, self.nlo] + [fv[k, j] if j < fv.shape[1] else z for k in range(7) for j in range(6)]
        vals = (gen.metric2 if second else gen.metric1)(*args)
        out = {}
        i = 0
        for c in COMPS:
            for s in (SUF2 if second else SUF1):
                v = np.asarray(vals[i], float)
                out[c + s] = v if v.shape == shape else np.array(np.broadcast_to(v, shape))
                i += 1
        for j, s in enumerate(("", "_t", "_r", "_tt", "_tr", "_rr")):
            a = fv[0, j] if j < fv.shape[1] else z
            out["A" + s] = a if a.shape == shape else np.array(np.broadcast_to(a, shape))
        return out

    def metric(self, t, r, z, second=False):
        """Metric components (and derivatives) at (t, r, z = 1/rho)."""
        r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
        return self.metric_from_scalars(self.scalars(t, r.ravel(), order=2 if second else 1), 1 / z.ravel())

    # ------------------------------------------------------------------ Einstein equations
    def _curvature(self, invariant, t, r, z):
        r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
        m = self.metric_from_scalars(self.scalars(t, r.ravel(), order=2), 1 / z.ravel())
        args = [m[c + s] for c in COMPS for s in SUF2] + [m["A" + s] for s in ("", "_t", "_r", "_tt", "_tr", "_rr")]
        return np.reshape(invariant(*args), r.shape)

    def ricci_scalar(self, t, r, z):
        """Ricci scalar at (t, r, z), vectorised over r and z.  It is -20 for a solution of the
        Einstein equations with unit AdS radius."""
        return self._curvature(gen.ricci, t, r, z)

    def ricci_error(self, t, r, z):
        """Delta_R = 100 (R + 20)/20, the violation of the Einstein equations in per cent."""
        return 100 * (self.ricci_scalar(t, r, z) + 20) / 20

    def ricci_squared(self, t, r, z):
        """R_mn R^mn at (t, r, z), vectorised over r and z.  It is 80 for a solution of the
        Einstein equations with unit AdS radius."""
        return self._curvature(gen.ricci_squared, t, r, z)

    def ricci_squared_error(self, t, r, z):
        """Delta_R2 = 100 |R_mn R^mn - 80|/80, in per cent."""
        return 100 * np.abs(self.ricci_squared(t, r, z) - 80) / 80

    # ------------------------------------------------------------------ for the compiled kernel
    def kernel_args(self):
        if self._kernel_args is None:
            tx, ty = (np.ascontiguousarray(k, float) for k in self.spl.t)
            self._kernel_args = (tx, ty, np.ascontiguousarray(self.spl.c, float), self.tmin, self.tmax, self.rmax)
        return self._kernel_args
