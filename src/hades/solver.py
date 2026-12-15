"""Misner-Sharp collapse of a radiation fluid (p = eps/3) on an expanding FLRW background.

Fields on the comoving grid r_q = q dr, q = 0..Nr:

    R    areal radius            (odd under r -> -r)
    U    velocity dR/dt / A      (odd)
    eps  energy density          (even)

and, derived at every Runge-Kutta stage,

    A     = (eps(r_max)/eps)^(1/4)                 lapse, A = 1 at the outer edge
    M     = int_0^r 4 pi R^2 R' eps dr              Misner-Sharp mass
    Gamma = sqrt(1 + U^2 - 2M/R)

Evolution equations:

    dR/dt   = A U
    dU/dt   = -A [ M/R^2 + (4 pi/3) R eps + Gamma^2 eps' / (4 eps R') ]
    deps/dt = -(4/3) A eps [ 2U/R + U'/R' ]

Fourth-order finite differences with parity-aware stencils at the origin, Kreiss-Oliger
dissipation, classical RK4.  With `adaptive=False` the scheme, the stencils and the save
cadence are those of the reference implementation (Julia `MisnerSharp.jl`, itself a port of
the original Mathematica notebook) and the output agrees with it to round-off.

Units: G = 1 and the initial Hubble rate is H0 = 1/2 at t0 = 1, so the initial Hubble radius
is R_H0 = 2 and eps_FLRW = 3/(32 pi t^2).
"""
import math
import time

import numpy as np
from numba import njit

T0, A0_SCALE, H0 = 1.0, 1.0, 0.5

OPTS = dict(cache=True)


# ---------------------------------------------------------------------------------------
#  stencils (N = number of grid points)
# ---------------------------------------------------------------------------------------
@njit(**OPTS)
def derivator_even(d, f, h):
    """Fourth-order d/dr of an even field (f'(0) = 0); one-sided at the outer edge."""
    N = f.shape[0]
    c = 1.0 / (12.0 * h)
    for i in range(2, N - 2):
        d[i] = c * (f[i - 2] - 8.0 * f[i - 1] + 8.0 * f[i + 1] - f[i + 2])
    d[0] = 0.0
    d[1] = c * (f[1] - 8.0 * f[0] + 8.0 * f[2] - f[3])
    d[N - 1] = (25.0 / (12.0 * h) * f[N - 1] - 4.0 / h * f[N - 2] + 3.0 / h * f[N - 3]
                - 4.0 / (3.0 * h) * f[N - 4] + 1.0 / (4.0 * h) * f[N - 5])
    d[N - 2] = (1.0 / (4.0 * h) * f[N - 1] + 5.0 / (6.0 * h) * f[N - 2] - 3.0 / (2.0 * h) * f[N - 3]
                + 1.0 / (2.0 * h) * f[N - 4] - 1.0 / (12.0 * h) * f[N - 5])


@njit(**OPTS)
def derivator_odd(d, f, h):
    """Fourth-order d/dr of an odd field (f(0) = 0); one-sided at the outer edge."""
    N = f.shape[0]
    c = 1.0 / (12.0 * h)
    for i in range(2, N - 2):
        d[i] = c * (f[i - 2] - 8.0 * f[i - 1] + 8.0 * f[i + 1] - f[i + 2])
    d[0] = c * (-f[2] + 8.0 * f[1] + 8.0 * f[1] - f[2])
    d[1] = c * (-f[1] - 8.0 * f[0] + 8.0 * f[2] - f[3])
    d[N - 1] = (25.0 / (12.0 * h) * f[N - 1] - 4.0 / h * f[N - 2] + 3.0 / h * f[N - 3]
                - 4.0 / (3.0 * h) * f[N - 4] + 1.0 / (4.0 * h) * f[N - 5])
    d[N - 2] = (1.0 / (4.0 * h) * f[N - 1] + 5.0 / (6.0 * h) * f[N - 2] - 3.0 / (2.0 * h) * f[N - 3]
                + 1.0 / (2.0 * h) * f[N - 4] - 1.0 / (12.0 * h) * f[N - 5])


@njit(**OPTS)
def _diss_interior_right(g, f):
    N = f.shape[0]
    Nx = N - 1
    for i in range(4, Nx - 3):
        g[i] = (-(f[i + 4] + f[i - 4]) + 8.0 * (f[i + 3] + f[i - 3]) - 28.0 * (f[i + 2] + f[i - 2])
                + 56.0 * (f[i + 1] + f[i - 1]) - 70.0 * f[i])
    g[Nx - 3] = (4.0 * f[Nx] - 22.0 * f[Nx - 1] + 52.0 * f[Nx - 2] - 69.0 * f[Nx - 3]
                 + 56.0 * f[Nx - 4] - 28.0 * f[Nx - 5] + 8.0 * f[Nx - 6] - f[Nx - 7])
    g[Nx - 2] = (-6.0 * f[Nx] + 28.0 * f[Nx - 1] - 53.0 * f[Nx - 2] + 52.0 * f[Nx - 3]
                 - 28.0 * f[Nx - 4] + 8.0 * f[Nx - 5] - f[Nx - 6])
    g[Nx - 1] = (4.0 * f[Nx] - 17.0 * f[Nx - 1] + 28.0 * f[Nx - 2] - 22.0 * f[Nx - 3]
                 + 8.0 * f[Nx - 4] - f[Nx - 5])
    g[Nx] = -f[Nx] + 4.0 * f[Nx - 1] - 6.0 * f[Nx - 2] + 4.0 * f[Nx - 3] - f[Nx - 4]


@njit(**OPTS)
def dissipator_odd(g, f, h):
    """Kreiss-Oliger operator (eighth difference) of an odd field, divided by dr."""
    _diss_interior_right(g, f)
    g[0] = -(f[4] - f[4]) + 8.0 * (f[3] - f[3]) - 28.0 * (f[2] - f[2]) + 56.0 * (f[1] - f[1]) - 70.0 * f[0]
    g[1] = -(f[5] - f[3]) + 8.0 * (f[4] - f[2]) - 28.0 * (f[3] - f[1]) + 56.0 * (f[2] + f[0]) - 70.0 * f[1]
    g[2] = -(f[6] - f[2]) + 8.0 * (f[5] - f[1]) - 28.0 * (f[4] + f[0]) + 56.0 * (f[3] + f[1]) - 70.0 * f[2]
    g[3] = -(f[7] - f[1]) + 8.0 * (f[6] + f[0]) - 28.0 * (f[5] + f[1]) + 56.0 * (f[4] + f[2]) - 70.0 * f[3]
    for i in range(g.shape[0]):
        g[i] = g[i] / h


@njit(**OPTS)
def dissipator_even(g, f, h):
    """Kreiss-Oliger operator (eighth difference) of an even field, divided by dr."""
    _diss_interior_right(g, f)
    g[0] = -(f[4] + f[4]) + 8.0 * (f[3] + f[3]) - 28.0 * (f[2] + f[2]) + 56.0 * (f[1] + f[1]) - 70.0 * f[0]
    g[1] = -(f[5] + f[3]) + 8.0 * (f[4] + f[2]) - 28.0 * (f[3] + f[1]) + 56.0 * (f[2] + f[0]) - 70.0 * f[1]
    g[2] = -(f[6] + f[2]) + 8.0 * (f[5] + f[1]) - 28.0 * (f[4] + f[0]) + 56.0 * (f[3] + f[1]) - 70.0 * f[2]
    g[3] = -(f[7] + f[1]) + 8.0 * (f[6] + f[0]) - 28.0 * (f[5] + f[1]) + 56.0 * (f[4] + f[2]) - 70.0 * f[3]
    for i in range(g.shape[0]):
        g[i] = g[i] / h


@njit(**OPTS)
def integrator_even(out, tmp, f, h):
    """Fourth-order cumulative integral int_0^r f of an even integrand."""
    N = f.shape[0]
    Nx = N - 1
    c = h / 24.0
    for i in range(2, N - 1):
        tmp[i] = c * (-f[i - 2] + 13.0 * f[i - 1] + 13.0 * f[i] - f[i + 1])
    tmp[0] = 0.0
    tmp[1] = c * (-f[1] + 13.0 * f[0] + 13.0 * f[1] - f[2])
    tmp[N - 1] = (h / 24.0) * (f[Nx - 3] - 5.0 * f[Nx - 2] + 19.0 * f[Nx - 1] + 9.0 * f[Nx])
    s = 0.0
    for i in range(N):
        s += tmp[i]
        out[i] = s


@njit(**OPTS)
def asolver(A, e):
    eN = e[e.shape[0] - 1]
    for i in range(A.shape[0]):
        A[i] = math.sqrt(math.sqrt(eN / e[i]))


@njit(**OPTS)
def msolver(M, R, e, Rp, integrand, tmp, h):
    for i in range(M.shape[0]):
        integrand[i] = 4.0 * math.pi * R[i] ** 2 * Rp[i] * e[i]
    integrator_even(M, tmp, integrand, h)


@njit(**OPTS)
def gsolver(G, R, U, M):
    """Gamma; a negative radicand gives NaN, which ends the run with outcome 'nan'."""
    for i in range(1, G.shape[0]):
        g2 = 1.0 + U[i] ** 2 - 2.0 * M[i] / R[i]
        G[i] = math.sqrt(g2) if g2 >= 0.0 else math.nan
    G[0] = math.sqrt(1.0 + U[0] ** 2)


# rows of the work array
(IA, IM, IG, IRP, IUP, IEP, IINT, ITMP, IDIS,
 IKR1, IKR2, IKR3, IKR4, IKE1, IKE2, IKE3, IKE4, IKU1, IKU2, IKU3, IKU4,
 IRAUX, IEAUX, IUAUX, ISENS, ILAM) = range(26)
NWORK = 26


@njit(**OPTS)
def shock_dissipation(ke, kU, A, e, U, G, Rp, s, lam, h, kappa, s0):
    """Localised second-difference dissipation switched on by a normalised second-difference
    sensor (Jameson-Schmidt-Turkel); identically zero where the sensor is below s0."""
    N = e.shape[0]
    for i in range(1, N - 1):
        se = abs(e[i + 1] - 2.0 * e[i] + e[i - 1]) / (e[i + 1] + 2.0 * e[i] + e[i - 1])
        sU = abs(U[i + 1] - 2.0 * U[i] + U[i - 1]) / (abs(U[i + 1]) + 2.0 * abs(U[i]) + abs(U[i - 1]) + 1e-300)
        s[i] = max(se, sU)
    s[0] = abs(e[1] - e[0]) / (e[1] + e[0])
    s[N - 1] = s[N - 2]
    for i in range(N):
        lam[i] = A[i] * G[i] / Rp[i]
    found = False
    for i in range(N):
        if s[i] > s0:
            found = True
            break
    if not found:
        return
    dpe = 0.0
    dpU = 0.0
    for i in range(N - 1):
        sm = max(s[max(i - 1, 0)], s[i], s[i + 1], s[min(i + 2, N - 1)])
        nu = kappa * max(sm - s0, 0.0)
        f = nu * 0.5 * (lam[i] + lam[i + 1]) / h
        de = f * (e[i + 1] - e[i])
        dU = f * (U[i + 1] - U[i])
        if i == 0:
            ke[0] += 2.0 * de
        else:
            ke[i] += de - dpe
            kU[i] += dU - dpU
        dpe = de
        dpU = dU


@njit(**OPTS)
def rhs(kR, ke, kU, R, e, U, W, h, diss, escriva, shock, s0):
    N = R.shape[0]
    A, M, G, Rp, Up, ep, dis = W[IA], W[IM], W[IG], W[IRP], W[IUP], W[IEP], W[IDIS]
    derivator_odd(Up, U, h)
    if shock > 0.0:                       # eps'/eps as d ln(eps)/dr: bounded across a density jump
        ln = W[IINT]
        for i in range(N):
            ln[i] = math.log(e[i])
        derivator_even(ep, ln, h)
        for i in range(N):
            ep[i] = ep[i] * e[i]
    else:
        derivator_even(ep, e, h)
    if escriva:
        ep[N - 1] = 0.0
    gsolver(G, R, U, M)
    dissipator_odd(dis, R, h)
    for i in range(N):
        kR[i] = A[i] * U[i]
    kR[0] = 0.0
    for i in range(N):
        kR[i] = kR[i] + diss * dis[i]
    dissipator_odd(dis, U, h)
    for i in range(1, N):
        t1 = -(A[i] * M[i]) / R[i] ** 2
        t2 = -(4.0 / 3.0) * math.pi * A[i] * R[i] * e[i]
        t3 = -(A[i] * G[i] ** 2 * ep[i]) / (4.0 * e[i] * Rp[i])
        kU[i] = t1 + t2 + t3
    kU[0] = 0.0
    for i in range(N):
        kU[i] = kU[i] + diss * dis[i]
    dissipator_even(dis, e, h)
    for i in range(1, N):
        t1 = -2.0 * (U[i] / R[i])
        t2 = -Up[i] / Rp[i]
        ke[i] = (4.0 / 3.0) * A[i] * e[i] * (t1 + t2)
    t1 = -2.0 * (Up[0] / Rp[0])
    t2 = -Up[0] / Rp[0]
    ke[0] = (4.0 / 3.0) * A[0] * e[0] * (t1 + t2)
    for i in range(N):
        ke[i] = ke[i] + diss * dis[i]
    if shock > 0.0:
        shock_dissipation(ke, kU, A, e, U, G, Rp, W[ISENS], W[ILAM], h, shock, s0)


@njit(**OPTS)
def stage(kR, ke, kU, R, e, U, W, h, diss, escriva, shock, s0):
    asolver(W[IA], e)
    derivator_odd(W[IRP], R, h)
    msolver(W[IM], R, e, W[IRP], W[IINT], W[ITMP], h)
    rhs(kR, ke, kU, R, e, U, W, h, diss, escriva, shock, s0)


@njit(**OPTS)
def rk4_step(R, e, U, W, h, dt, diss, escriva, shock, s0):
    N = R.shape[0]
    Raux, eaux, Uaux = W[IRAUX], W[IEAUX], W[IUAUX]
    stage(W[IKR1], W[IKE1], W[IKU1], R, e, U, W, h, diss, escriva, shock, s0)
    for i in range(N):
        Raux[i] = R[i] + 0.5 * dt * W[IKR1, i]
        eaux[i] = e[i] + 0.5 * dt * W[IKE1, i]
        Uaux[i] = U[i] + 0.5 * dt * W[IKU1, i]
    stage(W[IKR2], W[IKE2], W[IKU2], Raux, eaux, Uaux, W, h, diss, escriva, shock, s0)
    for i in range(N):
        Raux[i] = R[i] + 0.5 * dt * W[IKR2, i]
        eaux[i] = e[i] + 0.5 * dt * W[IKE2, i]
        Uaux[i] = U[i] + 0.5 * dt * W[IKU2, i]
    stage(W[IKR3], W[IKE3], W[IKU3], Raux, eaux, Uaux, W, h, diss, escriva, shock, s0)
    for i in range(N):
        Raux[i] = R[i] + dt * W[IKR3, i]
        eaux[i] = e[i] + dt * W[IKE3, i]
        Uaux[i] = U[i] + dt * W[IKU3, i]
    stage(W[IKR4], W[IKE4], W[IKU4], Raux, eaux, Uaux, W, h, diss, escriva, shock, s0)
    for i in range(N):
        R[i] = R[i] + (1.0 / 6.0) * dt * (W[IKR1, i] + 2.0 * W[IKR2, i] + 2.0 * W[IKR3, i] + W[IKR4, i])
        e[i] = e[i] + (1.0 / 6.0) * dt * (W[IKE1, i] + 2.0 * W[IKE2, i] + 2.0 * W[IKE3, i] + W[IKE4, i])
        U[i] = U[i] + (1.0 / 6.0) * dt * (W[IKU1, i] + 2.0 * W[IKU2, i] + 2.0 * W[IKU3, i] + W[IKU4, i])


@njit(**OPTS)
def advance_fixed(R, e, U, W, h, dt, diss, escriva, shock, s0, nsteps, tol):
    """Up to nsteps steps of fixed size; stops when A(r=0) < tol or a value is not finite."""
    N = R.shape[0]
    control = math.sqrt(math.sqrt(e[N - 1] / e[0]))
    done = 0
    for _ in range(nsteps):
        rk4_step(R, e, U, W, h, dt, diss, escriva, shock, s0)
        done += 1
        control = math.sqrt(math.sqrt(e[N - 1] / e[0]))
        if not (control >= tol) or not (math.isfinite(e[0]) and math.isfinite(U[N - 1])):
            break
    return done, control


@njit(**OPTS)
def _adaptive_dt(W, h, dt_fac, eta, kappa):
    """dt = min(Courant step, eta / max |d ln eps/dt|, kappa min Gamma/|dU/dt|), from the arrays
    left by the last Runge-Kutta stage."""
    N = W.shape[1]
    c = math.inf
    rate = 0.0
    g = math.inf
    for i in range(1, N):
        v = W[IRP, i] / (W[IA, i] * W[IG, i])
        if v < c:
            c = v
        r = abs(W[IKE4, i] / W[IEAUX, i])
        if r > rate:
            rate = r
        q = W[IG, i] / abs(W[IKU4, i])
        if q < g:
            g = q
    return min(h / dt_fac * c, eta / rate, kappa * g)


# reasons for advance_adaptive to return
EVENT, STEP_COLLAPSED, NOT_FINITE, LAPSE_SAVE, PAST_TMAX, COLLAPSED = range(6)


@njit(**OPTS)
def advance_adaptive(R, e, U, W, h, dt0, diss0, dt_fac, eta, kappa, escriva, shock, s0,
                     t, tev, dprev, tmax, tol, lapse_start, lapse_q, lapse_last):
    """Adaptive steps from t until the event time tev is hit exactly, or the run has to stop.
    Returns (reason, t, steps, control, dprev)."""
    N = R.shape[0]
    steps = 0
    control = math.sqrt(math.sqrt(e[N - 1] / e[0]))
    while True:
        da = _adaptive_dt(W, h, dt_fac, eta, kappa)
        if not math.isfinite(da) or da < 1e-6 * dt0:
            return STEP_COLLAPSED, t, steps, control, dprev
        da = min(da, 1.1 * dprev)
        dprev = da
        n = max(1, int(math.ceil((tev - t) / da - 1e-9)))
        hit = n == 1
        dt = tev - t if hit else (tev - t) / n
        rk4_step(R, e, U, W, h, dt, diss0 * min(1.0, dt0 / dt), escriva, shock, s0)
        t = tev if hit else t + dt
        steps += 1
        control = math.sqrt(math.sqrt(e[N - 1] / e[0]))
        if not (math.isfinite(control) and math.isfinite(e[0]) and math.isfinite(U[N - 1])):
            return NOT_FINITE, t, steps, control, dprev
        if hit:
            return EVENT, t, steps, control, dprev
        if control < lapse_start and control < lapse_last * lapse_q:
            return LAPSE_SAVE, t, steps, control, dprev
        if t > tmax:
            return PAST_TMAX, t, steps, control, dprev
        if control < tol:
            return COLLAPSED, t, steps, control, dprev


# ---------------------------------------------------------------------------------------
#  initial data and diagnostics
# ---------------------------------------------------------------------------------------
def grid(Nr=5000, NH=80.0):
    """Comoving grid r_q = q dr on [0, NH R_H0]; returns (r, dr)."""
    dr = (NH / H0) / Nr
    return np.array([dr * q for q in range(Nr + 1)]), dr


def initial_data(r, delta, rm):
    """Gaussian-like perturbation of FLRW at t0 = 1 (width rm in code units, rm = 2 x width in R_H0):

        eps = eps_b [1 + delta e (r/rm)^2 exp(-(r/rm)^2)],   eps_b = 3/(32 pi t0^2)
        R   = a0 r
        U   = H0 R  [1 - delta e (r/rm)^2 exp(-(r/rm)^2)]

    `delta` is the peak relative density contrast, reached at r = rm.  Returns (R, eps, U)."""
    # the order of the operations is that of the reference code: the evolution amplifies a
    # one-ulp change of the initial data to 1e-7 by the end of a collapse
    dU = -delta * math.e / rm ** 2 * r ** 2 * np.exp(-r ** 2 * rm ** -2)
    de = delta * math.e / rm ** 2 * r ** 2 * np.exp(-r ** 2 * rm ** -2)
    eb = 3.0 / (32.0 * math.pi * T0 ** 2)
    e = eb * (1 + de)
    R = A0_SCALE * r
    U = H0 * R * (1.0 + dU)
    return R, e, U


def mass(R, e, h):
    N = R.shape[0]
    Rp = np.empty(N); M = np.empty(N); tmp = np.empty(N); integ = np.empty(N)
    derivator_odd(Rp, R, h)
    msolver(M, R, e, Rp, integ, tmp, h)
    return M


def radial_derivatives(R, U, e, h):
    """R', U', eps' with the solver's own stencils."""
    N = R.shape[0]
    Rp = np.empty(N); Up = np.empty(N); ep = np.empty(N)
    derivator_odd(Rp, R, h); derivator_odd(Up, U, h); derivator_even(ep, e, h)
    return Rp, Up, ep


def min_gamma(delta, rm=30.0, Nr=5000, NH=80.0):
    """Minimum over the grid of Gamma for the initial data of contrast `delta` (NaN if
    1 + U^2 - 2M/R < 0 somewhere)."""
    r, h = grid(Nr, NH)
    R, e, U = initial_data(r, delta, rm)
    G = np.empty_like(R)
    gsolver(G, R, U, mass(R, e, h))
    return float(G.min()) if np.isfinite(G).all() else math.nan


def reference_amplitude(rm=30.0, target=0.3, Nr=5000, NH=80.0, lo=1e-6, hi=1e-2, tol=1e-12):
    """Density contrast for which the initial data has min Gamma = target (bisection).  This is
    the amplitude unit of `collapse`: for rm = 30 (15 R_H0) and target 0.3 it is 8.4317e-4."""
    def f(a):
        g = min_gamma(a, rm, Nr, NH)
        return -math.inf if math.isnan(g) else g - target
    flo, fhi = f(lo), f(hi)
    if not flo * fhi < 0:
        raise ValueError("min Gamma - target does not change sign on [lo, hi]")
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm * flo < 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


DIAG_KEYS = ("t", "A0", "eps0", "max_2MoR", "r_max_2MoR", "min_theta", "r_min_theta",
             "max_C", "r_max_C", "min_Gamma", "Rmax", "epsN", "r_AH", "R_AH", "M_AH")


def apparent_horizon_radius(r, R, U, M):
    """(r_AH, R_AH, M_AH): outermost grid interval where 2M/R crosses 1 downwards with U < 0
    (the outer boundary of the trapped region), linearly interpolated; NaNs if there is none."""
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 2.0 * M[1:] / R[1:] - 1.0
    idx = np.nonzero((g[:-1] >= 0.0) & (g[1:] < 0.0))[0]
    for j in idx[::-1]:
        i = j + 1
        s = g[j] / (g[j] - g[j + 1])
        if (1.0 - s) * U[i] + s * U[i + 1] < 0.0:
            return (r[i] + s * (r[i + 1] - r[i]), (1.0 - s) * R[i] + s * R[i + 1], (1.0 - s) * M[i] + s * M[i + 1])
    return (math.nan, math.nan, math.nan)


def diagnostics(t, r, R, e, U, M):
    """Scalars of one slice: lapse at the origin A0, central density, max 2M/R, min of
    theta_out ~ U + Gamma (a trapped region exists when it is <= 0), max compaction
    C = 2(M - M_FLRW)/R, and the apparent horizon."""
    G = np.empty_like(R)
    gsolver(G, R, U, M)
    N = R.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = 2.0 * M[1:] / R[1:]
        th = U[1:] + G[1:]
        Mb = A0_SCALE ** 3 * r[1:] ** 3 / (8.0 * math.sqrt(t * T0 ** 3))
        C = 2.0 * (M[1:] - Mb) / R[1:]
    i2 = int(np.argmax(v)); ith = int(np.argmin(th)); iC = int(np.argmax(C))
    rAH, RAH, MAH = apparent_horizon_radius(r, R, U, M)
    return dict(t=t, A0=math.sqrt(math.sqrt(e[-1] / e[0])), eps0=e[0], max_2MoR=v[i2], r_max_2MoR=r[i2 + 1],
                min_theta=th[ith], r_min_theta=r[ith + 1], max_C=C[iC], r_max_C=r[iC + 1],
                min_Gamma=G.min(), Rmax=R[N - 1], epsN=e[N - 1], r_AH=rAH, R_AH=RAH, M_AH=MAH)


# ---------------------------------------------------------------------------------------
#  driver
# ---------------------------------------------------------------------------------------
def evolve(delta, rm=30.0, NH=80.0, Nr=5000, diss=0.1, dt_fac=10.0, tmax=1e4, control_tol=1e-4,
           adaptive=True, outer_bc="escriva", eta=0.02, kappa=0.2, shock=0.0, shock_s0=0.01,
           save_dt=4.0, diag_dt=1.0, r_stride=2, save_lapse=None, stop_dispersed=None,
           max_wall=math.inf, init=None, verbose=True, label=""):
    """Evolve the initial data of density contrast `delta` and return a dict with the stored
    snapshots (t, r, R, U, M, eps and the radial derivatives Rp, Up, epsp, all on every
    `r_stride`-th grid point), the diagnostics time series, the final state on the full grid
    and a summary.  See `hades.collapse` for the meaning of the options.

    At the outermost grid point the radial derivative of the energy density is set to zero in
    the Euler equation (no pressure gradient at the outer edge, as in Escriva, arXiv:1907.13065),
    which keeps the edge on the FLRW solution.  `outer_bc="free"` leaves that point free, as in
    the reference run of the paper; it is kept only to reproduce that run.

    The run stops when the lapse at the origin falls below `control_tol` (outcome "collapse":
    the boundary metric becomes null there), when t > tmax ("no_collapse"), when a value is
    not finite ("nan"), after `max_wall` seconds ("timeout"), or, with
    `stop_dispersed = (tmin, Cmax)`, once t > tmin and the maximum compaction is below Cmax
    ("dispersed")."""
    if outer_bc not in ("free", "escriva"):
        raise ValueError("outer_bc must be 'free' or 'escriva'")
    escriva = outer_bc == "escriva"
    r, h = grid(Nr, NH)
    dt0 = h / dt_fac
    N = Nr + 1
    if init is None:
        R, e, U = initial_data(r, delta, rm)
        t = T0
    else:
        t = float(init["t"]); R = np.array(init["R"], float); e = np.array(init["eps"], float); U = np.array(init["U"], float)
    W = np.zeros((NWORK, N))
    M = mass(R, e, h)
    sl = slice(None, None, r_stride)
    snaps = {k: [] for k in ("t", "R", "U", "M", "eps", "Rp", "Up", "epsp")}

    def save_slice(t, R, U, M, e):
        Rp, Up, ep = radial_derivatives(R, U, e, h)
        snaps["t"].append(t)
        for k, v in (("R", R), ("U", U), ("M", M), ("eps", e), ("Rp", Rp), ("Up", Up), ("epsp", ep)):
            snaps[k].append(v[sl].copy())

    diag = {k: [] for k in DIAG_KEYS}

    def record_diag(t, R, e, U, M):
        d = diagnostics(t, r, R, e, U, M)
        for k in DIAG_KEYS:
            diag[k].append(d[k])
        return d

    save_slice(t, R, U, M, e)
    d = record_diag(t, R, e, U, M)
    t_AH = r_AH = math.nan
    outcome = "running"
    control = d["A0"]
    tstart = time.time(); last_print = tstart; nsteps = 0

    def progress():
        nonlocal last_print
        if verbose and time.time() - last_print > 10:
            last_print = time.time()
            print(f"{label} t = {t:9.3f}  A0 = {control:.4e}  eps0 = {e[0]:.4e}  max 2M/R = {d['max_2MoR']:.3f}"
                  f"  min(U+Gamma) = {d['min_theta']:+.3f}  [{nsteps / (time.time() - tstart):.0f} steps/s]", flush=True)

    if adaptive:
        t_run0 = t
        ksave = kdiag = 1
        stage(W[IKR4], W[IKE4], W[IKU4], R, e, U, W, h, diss, escriva, shock, shock_s0)
        W[IEAUX] = e
        dprev = dt0
        lapse_q, lapse_start = save_lapse if save_lapse is not None else (0.0, -1.0)
        lapse_last = math.inf
        while True:
            tsave = t_run0 + ksave * save_dt
            tdiag = t_run0 + kdiag * diag_dt
            tev = min(tsave, tdiag)
            reason, t, n, control, dprev = advance_adaptive(
                R, e, U, W, h, dt0, diss, dt_fac, eta, kappa, escriva, shock, shock_s0,
                t, tev, dprev, tmax, control_tol, lapse_start, lapse_q, lapse_last)
            nsteps += n
            if reason in (STEP_COLLAPSED, NOT_FINITE):
                outcome = "nan"; break
            saved = False
            if reason == EVENT:
                eps_t = 1e-9 * max(1.0, abs(tev))
                M = mass(R, e, h)
                if tsave <= tev + eps_t:
                    save_slice(t, R, U, M, e); ksave += 1; saved = True
                if tdiag <= tev + eps_t:
                    d = record_diag(t, R, e, U, M); kdiag += 1
                    if math.isnan(t_AH) and d["min_theta"] <= 0:
                        t_AH, r_AH = t, d["r_min_theta"]
                    if stop_dispersed is not None and t > stop_dispersed[0] and d["max_C"] < stop_dispersed[1]:
                        outcome = "dispersed"; break
            if save_lapse is not None and not saved and control < lapse_start and control < lapse_last * lapse_q:
                M = mass(R, e, h)
                save_slice(t, R, U, M, e); lapse_last = control
            if t > tmax:
                outcome = "no_collapse"; break
            if control < control_tol:
                outcome = "collapse"; break
            if time.time() - tstart > max_wall:
                outcome = "timeout"; break
            progress()
    else:
        # reference cadence: a snapshot every floor(save_dt/dt) steps, the first one a step early
        save_every = max(1, int(math.floor(save_dt / dt0)))
        diag_every = max(1, int(math.floor(diag_dt / dt0)))
        count = 1
        gstep = math.gcd(save_every, diag_every)
        while True:
            n_to_save = (-count) % save_every or save_every
            n_to_diag = (-count) % diag_every or diag_every
            n_to_tmax = max(1, int(math.floor((tmax - t) / dt0)) + 1)
            n = min(n_to_save, n_to_diag, gstep, n_to_tmax)
            n_done, control = advance_fixed(R, e, U, W, h, dt0, diss, escriva, shock, shock_s0, n, control_tol)
            for _ in range(n_done):
                t = t + dt0
            count += n_done; nsteps += n_done
            if count % save_every == 0 or count % diag_every == 0:
                M = mass(R, e, h)
            if count % save_every == 0:
                save_slice(t, R, U, M, e)
            if count % diag_every == 0:
                d = record_diag(t, R, e, U, M)
                if math.isnan(t_AH) and d["min_theta"] <= 0:
                    t_AH, r_AH = t, d["r_min_theta"]
                if stop_dispersed is not None and t > stop_dispersed[0] and d["max_C"] < stop_dispersed[1]:
                    outcome = "dispersed"; break
            if not (math.isfinite(control) and math.isfinite(e[0]) and math.isfinite(U[-1])):
                outcome = "nan"; break
            if t > tmax:
                outcome = "no_collapse"; break
            if control < control_tol:
                outcome = "collapse"; break
            if time.time() - tstart > max_wall:
                outcome = "timeout"; break
            progress()
    wall = time.time() - tstart
    M = mass(R, e, h)
    if diag["t"] and diag["t"][-1] == t:
        for k in DIAG_KEYS:
            diag[k].pop()
    dfin = record_diag(t, R, e, U, M)
    if math.isnan(t_AH) and dfin["min_theta"] <= 0:
        t_AH, r_AH = t, dfin["r_min_theta"]
    summary = dict(delta=float(delta), outcome=outcome, t_end=t, lapse_end=control, t_AH=t_AH, r_AH=r_AH,
                   nsteps=nsteps, wall=wall, max_2MoR=max(diag["max_2MoR"]), max_C=max(diag["max_C"]), min_A0=min(diag["A0"]))
    if verbose:
        print(f"{label} done: outcome = {outcome}, t_end = {t:.4f}, A0 = {control:.3e}, t_AH = {t_AH:.3f} "
              f"(r = {r_AH:.2f}), {nsteps} steps in {wall:.1f} s ({nsteps / max(wall, 1e-9):.0f} steps/s)", flush=True)
    params = dict(delta=float(delta), rm=rm, NH=NH, Nr=Nr, diss=diss, dt_fac=dt_fac, tmax=float(tmax),
                  control_tol=float(control_tol), adaptive=bool(adaptive), outer_bc=outer_bc, eta=eta, kappa=kappa,
                  shock=shock, shock_s0=shock_s0, save_dt=save_dt, diag_dt=diag_dt, r_stride=int(r_stride),
                  t0=T0, a0=A0_SCALE, H0=H0, dr=h, dt0=dt0)
    out = {k: np.asarray(v) for k, v in snaps.items()}
    out.update(r=r[sl].copy(), diag={k: np.asarray(v) for k, v in diag.items()}, summary=summary, params=params,
               final=dict(t=t, R=R, U=U, M=M, eps=e))
    return out
