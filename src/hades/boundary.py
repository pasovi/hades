"""Boundary fields and boundary causal structure of a collapse run.

The boundary metric is  ds^2 = -A^2 dt^2 + B^2 dr^2 + R^2 dOmega^2  with the fluid at rest
in these (comoving) coordinates.  Everything below is algebraic in the stored fields
R, U, M, eps and their radial derivatives.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq


# ---- fourth-order radial derivatives, parity-aware at r = 0 (for data without stored derivatives)
def _d4(f, h):
    out = np.empty_like(f)
    out[..., 2:-2] = (-f[..., 4:] + 8 * f[..., 3:-1] - 8 * f[..., 1:-3] + f[..., :-4]) / (12 * h)
    out[..., -2] = (-f[..., -5] + 6 * f[..., -4] - 18 * f[..., -3] + 10 * f[..., -2] + 3 * f[..., -1]) / (12 * h)
    out[..., -1] = (3 * f[..., -5] - 16 * f[..., -4] + 36 * f[..., -3] - 48 * f[..., -2] + 25 * f[..., -1]) / (12 * h)
    return out


def d_odd(f, h):
    """d/dr of a field with f(-r) = -f(r)."""
    out = _d4(f, h)
    out[..., 0] = (16 * f[..., 1] - 2 * f[..., 2]) / (12 * h)
    out[..., 1] = (-f[..., 3] + 8 * f[..., 2] - 8 * f[..., 0] - f[..., 1]) / (12 * h)
    return out


def d_even(f, h):
    """d/dr of a field with f(-r) = +f(r)."""
    out = _d4(f, h)
    out[..., 0] = 0.0
    out[..., 1] = (-f[..., 3] + 8 * f[..., 2] - 8 * f[..., 0] + f[..., 1]) / (12 * h)
    return out


def derived_fields(run):
    """Derived boundary fields on the grid of the run, as a dict of (Nt, Nr) arrays:

        Gamma = sqrt(1 + U^2 - 2M/R)
        A     = (eps(t, r_max)/eps)^(1/4)       lapse, A = 1 at the outer edge
        B     = R'/Gamma
        theta = U'/R' + 2U/R                    expansion of the fluid
        shear = U'/R' - U/R                     shear scalar xi (sigma_rr = (2/3) B^2 xi)
        acc   = A'/A = -eps'/(4 eps)            acceleration a_r
        sigma_tilde, theta_tilde, a_tilde       100 sqrt(2/3)|xi|/eps^(1/4), 100 |theta|/eps^(1/4) and
                                                100 |acc|/(B eps^(1/4)): shear, expansion and acceleration
                                                of the fluid in units of pi T = eps^(1/4), in per cent
        kretschmann = 48 (M/R^3 - 4 pi eps/3)^2 + (8/3)(8 pi eps)^2
                                                R_abcd R^abcd of the boundary metric in units of l_sp^-4
                                                (3/(2 t^4) in the unperturbed universe)
    """
    R, U, M, eps, h = run.R, run.U, run.M, run.eps, run.dr
    Rp = run.Rp if run.Rp is not None else d_odd(R, h)
    Up = run.Up if run.Up is not None else d_odd(U, h)
    epsp = run.epsp if run.epsp is not None else d_even(eps, h)
    Gamma = np.empty_like(R)
    with np.errstate(invalid="ignore"):
        Gamma[:, 1:] = np.sqrt(1 + U[:, 1:] ** 2 - 2 * M[:, 1:] / R[:, 1:])
    Gamma[:, 0] = np.sqrt(1 + U[:, 0] ** 2)
    UoR = np.empty_like(R)
    UoR[:, 1:] = U[:, 1:] / R[:, 1:]
    UoR[:, 0] = Up[:, 0] / Rp[:, 0]                 # U/R -> U'/R' at the origin
    f = dict(Gamma=Gamma, A=(eps[:, -1:] / eps) ** 0.25, B=Rp / Gamma, Rp=Rp, Up=Up, epsp=epsp,
             theta=Up / Rp + 2 * UoR, shear=Up / Rp - UoR, acc=-0.25 * epsp / eps)
    f["sigma_tilde"] = 100 * np.sqrt(2 / 3) * np.abs(f["shear"]) / eps ** 0.25
    f["theta_tilde"] = 100 * np.abs(f["theta"]) / eps ** 0.25
    f["a_tilde"] = 100 * np.abs(f["acc"]) / (f["B"] * eps ** 0.25)
    weyl = np.zeros_like(R)                         # M/R^3 - 4 pi eps/3, which vanishes at the origin
    weyl[:, 1:] = M[:, 1:] / R[:, 1:] ** 3 - 4 * np.pi * eps[:, 1:] / 3
    f["kretschmann"] = 48 * weyl ** 2 + (8 / 3) * (8 * np.pi * eps) ** 2
    return f


# ---- apparent horizon: theta_out = 0  <=>  Gamma + U = 0 --------------------------------------
def trapped_shell(run):
    """Roots of Gamma + U on every snapshot: arrays (r_in, r_out) over t, NaN where there is no
    trapped region.  r_out is the boundary apparent horizon, r_in the inner edge of the shell."""
    g = run.derived["Gamma"] + run.U
    r = run.r
    r_in = np.full(run.t.size, np.nan)
    r_out = np.full(run.t.size, np.nan)
    for k in range(run.t.size):
        s = np.flatnonzero(g[k, :-1] * g[k, 1:] < 0)
        if s.size:
            x = lambda j: r[j] - g[k, j] * (r[j + 1] - r[j]) / (g[k, j + 1] - g[k, j])
            r_in[k], r_out[k] = x(s[0]), x(s[-1])
    return r_in, r_out


def _radial_minimum(r, g, n=12):
    """Minimum over r of the cubic spline through the samples g(r): (position, value, second
    derivative).  The spline uses the n grid points on either side of the smallest sample."""
    j = int(np.clip(np.nanargmin(g), n, r.size - n - 1))
    s = CubicSpline(r[j - n:j + n + 1], g[j - n:j + n + 1])
    x = s.derivative().roots(extrapolate=False)
    x = x[np.isfinite(x) & (s(x, 2) > 0)]
    if x.size == 0:                                   # no interior minimum: keep the grid point
        return r[j], g[j], (g[j - 1] - 2 * g[j] + g[j + 1]) / (r[j + 1] - r[j]) ** 2
    x = x[np.argmin(s(x))]
    return float(x), float(s(x)), float(s(x, 2))


def ah_formation(run, window=12.0):
    """Formation of the trapped shell.  On each snapshot within `window` of the first trapped one
    (at least three snapshots on either side), Gamma + U is interpolated with a cubic spline in r
    and its minimum is located; the trapped shell appears when that minimum crosses zero.
    Returns (t_star, r_star, model) with model(t) -> (r_in, r_out) (NaN before t_star), or
    (nan, nan, None) if nothing is trapped."""
    g = run.derived["Gamma"] + run.U
    t, r = run.t, run.r
    trapped = np.nanmin(g, axis=1) <= 0
    if not trapped.any():
        return np.nan, np.nan, None
    k1 = int(np.argmax(trapped))
    near = np.abs(t - t[k1]) <= window
    near[max(k1 - 3, 0):k1 + 4] = True
    ts = t[near]
    rms, ms, ks = (np.array(v) for v in zip(*(_radial_minimum(r, g[k]) for k in np.flatnonzero(near))))
    i = np.argmax(ms <= 0)
    if i == 0:
        return ts[0], rms[0], None
    in_time = (lambda y: CubicSpline(ts, y)) if ts.size >= 4 else (lambda y: (lambda tt: np.interp(tt, ts, y)))
    m_of_t, r_of_t, k_of_t = in_time(ms), in_time(rms), in_time(ks)
    t_star = brentq(m_of_t, ts[i - 1], ts[i], xtol=1e-12 * ts[i])
    r_star = float(r_of_t(t_star))

    def model(tt):
        tt = np.clip(np.asarray(tt, float), ts[0], ts[-1])
        hw = np.sqrt(np.maximum(-2 * m_of_t(tt) / k_of_t(tt), 0.0))
        hw = np.where(tt < t_star, np.nan, hw)
        return r_of_t(tt) - hw, r_of_t(tt) + hw
    return t_star, r_star, model


# ---- outgoing radial null rays dr/dt = A/B and the event-horizon proxy --------------------------
def light_speed(run):
    """Bicubic spline of A/B, the coordinate speed of radial light rays on the boundary."""
    f = run.derived
    return RectBivariateSpline(run.t, run.r, f["A"] / f["B"], kx=3, ky=3, s=0)


def null_ray(run, t0, r0, t1, n=400, c=None, sign=+1):
    """Radial null ray r(t) from (t0, r0) to t1 (backwards if t1 < t0); sign = +1 outgoing,
    -1 ingoing.  Returns (t, r)."""
    c = light_speed(run) if c is None else c
    rmax = run.r[-1]
    ts = np.linspace(t0, t1, n)
    sol = solve_ivp(lambda t, r: [sign * c.ev(t, min(abs(r[0]), rmax))], (t0, t1), [r0], t_eval=ts, rtol=1e-10, atol=1e-10)
    return sol.t, sol.y[0]


def eh_proxy(run, c=None):
    """Boundary event horizon: the outgoing null ray that ends on the apparent horizon of the last
    snapshot, traced backwards until it reaches r = 0.  Exact only if the run was followed until
    the lapse collapsed.  Returns (t, r_EH(t)), or None if the run has no trapped region."""
    r_in, r_out = trapped_shell(run)
    ok = np.flatnonzero(np.isfinite(r_out))
    if ok.size == 0:
        return None
    c = light_speed(run) if c is None else c
    rmax = run.r[-1]
    k = ok[-1]
    t0, r0 = run.t[k], r_out[k]
    hit = lambda t, r: r[0]
    hit.terminal = True
    sol = solve_ivp(lambda t, r: [c.ev(t, min(abs(r[0]), rmax))], (t0, run.t[0]), [r0], events=hit,
                    rtol=1e-10, atol=1e-10, dense_output=True)
    ts = np.linspace(sol.t[-1], t0, 2000)
    return ts, np.maximum(sol.sol(ts)[0], 0.0)


class BoundaryHorizons:
    """Apparent and event horizon of the boundary black hole.

    t_AH, r_AH   formation of the trapped shell (NaN if none)
    t_EH         time at which the event horizon forms at r = 0 (NaN if none)
    r_in(t), r_out(t)   edges of the trapped shell (r_out = apparent horizon)
    r_EH(t)             event horizon (NaN before t_EH)
    inside(t, r)        True where the boundary point is inside the event horizon
    """

    def __init__(self, run):
        self.t_AH, self.r_AH, self._model = ah_formation(run)
        self._t = run.t
        self._r_in, self._r_out = trapped_shell(run)
        eh = eh_proxy(run)
        if eh is None:
            self.t_EH = np.nan
            self.eh_t = self.eh_r = np.array([])
        else:
            self.eh_t, self.eh_r = eh
            self.t_EH = float(self.eh_t[0])
        self.exists = eh is not None

    def r_EH(self, t):
        t = np.asarray(t, float)
        if not self.exists:
            return np.full(t.shape, np.nan)
        return np.where(t < self.t_EH, np.nan, np.interp(t, self.eh_t, self.eh_r))

    def _edge(self, t, which, switch=2.0):
        t = np.atleast_1d(np.asarray(t, float))
        out = np.full(t.shape, np.nan)
        ok = np.isfinite(self._r_out)
        if not ok.any():
            return out
        grid = self._r_in if which == 0 else self._r_out
        # the formation model up to `switch` after t_AH, or up to the first trapped snapshot if later
        late = t >= max(self.t_AH + switch, self._t[ok][0]) if self._model is not None else np.ones(t.shape, bool)
        out[late] = np.interp(t[late], self._t[ok], grid[ok], left=np.nan)
        if self._model is not None:
            out[~late] = self._model(t[~late])[which]
        return out

    def r_in(self, t):
        v = self._edge(t, 0)
        return v[0] if np.ndim(t) == 0 else v

    def r_out(self, t):
        v = self._edge(t, 1)
        return v[0] if np.ndim(t) == 0 else v

    def inside(self, t, r):
        if not self.exists:
            return np.zeros(np.broadcast(t, r).shape, bool)
        r = np.abs(r)
        return (r < self.eh_r[-1]) & (t > np.interp(r, self.eh_r, self.eh_t))
