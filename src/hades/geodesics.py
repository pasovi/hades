"""Null geodesics of the bulk geometry (compiled kernel).

Rays are integrated with the boundary time t as parameter; the state is (r, z, q_r) with
q_r = p_r/p_rho, and the null condition H = (1/2) g^{AB} p_A p_B = 0 is solved for p_t, so a ray
is exactly null at every step.  Because g^{tt} = 0 every value of the initial coordinate velocity
dr/dt corresponds to exactly one future-directed null ray.

The kernel evaluates the bicubic splines of the boundary scalars, the metric and its r and rho
derivatives, and advances one ray at a time with an adaptive Dormand-Prince 5(4) scheme.
"""
import math
import numpy as np
from numba import njit

ESCAPED, INSIDE_BH, DEEP, TMAX, RMAX, FAIL, STOPPED = range(7)
OUTCOME = ("escaped", "boundary inside black hole", "deep", "end of data", "r_max", "failed", "stopped early")
OPTS = dict(cache=True, error_model="numpy", nogil=True)


@njit(**OPTS)
def _find(knots, n, x):
    """Knot interval i (knots[i] <= x < knots[i+1]) clamped to 3 <= i <= n - 1."""
    i = np.searchsorted(knots, x, side="right") - 1
    if i < 3:
        i = 3
    if i > n - 1:
        i = n - 1
    return i


@njit(**OPTS)
def _basis(U, i, x):
    """The four cubic B-splines that are non-zero on interval i, and their first derivatives."""
    l1 = x - U[i]; r1 = U[i + 1] - x
    l2 = x - U[i - 1]; r2 = U[i + 2] - x
    l3 = x - U[i - 2]; r3 = U[i + 3] - x
    a0 = r1 / (r1 + l1); a1 = l1 / (r1 + l1)
    tmp = a0 / (r1 + l2); b0 = r1 * tmp; s = l2 * tmp
    tmp = a1 / (r2 + l1); b1 = s + r2 * tmp; b2 = l1 * tmp
    q0 = b0 / (r1 + l3); q1 = b1 / (r2 + l2); q2 = b2 / (r3 + l1)
    c0 = r1 * q0
    c1 = l3 * q0 + r2 * q1
    c2 = l2 * q1 + r3 * q2
    c3 = l1 * q2
    return (c0, c1, c2, c3), (-3 * q0, 3 * (q0 - q1), 3 * (q1 - q2), 3 * q2)


@njit(**OPTS)
def _scalars(tx, ty, c, tmin, tmax, rmax, t, r, w):
    """w[0, k], w[1, k]: value and d/dr of A, eps, B, theta, shear, acc at (t, r); parity in r."""
    tt = t
    if tt < tmin:
        tt = tmin
    if tt > tmax:
        tt = tmax
    ra = abs(r)
    if ra > rmax:
        ra = rmax
    i = _find(tx, c.shape[0], tt)
    j = _find(ty, c.shape[1], ra)
    Nt, _ = _basis(tx, i, tt)
    Nr, dNr = _basis(ty, j, ra)
    for k in range(6):
        w[0, k] = 0.0
        w[1, k] = 0.0
    for a in range(4):
        for b in range(4):
            f = Nt[a] * Nr[b]
            g = Nt[a] * dNr[b]
            for k in range(6):
                ck = c[i - 3 + a, j - 3 + b, k]
                w[0, k] += f * ck
                w[1, k] += g * ck
    if r < 0:                       # A, eps, B, theta, shear even; acc odd
        for k in range(5):
            w[1, k] = -w[1, k]
        w[0, 5] = -w[0, 5]


@njit(**OPTS)
def _metric(w, rho, nlo):
    """A, A_r and g_tt, g_tr, g_rr with their r and rho derivatives."""
    A, E, B, Th, S, ac = w[0, 0], w[0, 1], w[0, 2], w[0, 3], w[0, 4], w[0, 5]
    Ar, Er, Br, Thr, Sr, acr = w[1, 0], w[1, 1], w[1, 2], w[1, 3], w[1, 4], w[1, 5]
    b = E ** -0.25
    x = b * rho
    Fx = 0.25 * (np.log((1 + x) ** 2 * (1 + x * x) / x ** 4) - 2 * np.arctan(x) + np.pi)
    dF = -(x * x + x + 1) / (x * (x + 1) * (x * x + 1))
    br = -0.25 * b * Er / E
    W = b * Fx * S
    Wr = br * Fx * S + b * dF * br * rho * S + b * Fx * Sr
    Wp = b * b * dF * S
    r2 = rho * rho
    gtt = -A * A * r2 + E * A * A / r2 + nlo * (2 / 3) * rho * A * A * Th
    gtt_r = -2 * A * Ar * r2 + (Er * A * A + 2 * E * A * Ar) / r2 + nlo * (2 / 3) * rho * (2 * A * Ar * Th + A * A * Thr)
    gtt_p = -2 * A * A * rho - 2 * E * A * A / (r2 * rho) + nlo * (2 / 3) * A * A * Th
    gtr = nlo * rho * A * ac
    gtr_r = nlo * rho * (Ar * ac + A * acr)
    gtr_p = nlo * A * ac
    h = 1 + nlo * (4 / 3) * W
    grr = r2 * B * B * h
    grr_r = r2 * (2 * B * Br * h + B * B * nlo * (4 / 3) * Wr)
    grr_p = 2 * rho * B * B * h + r2 * B * B * nlo * (4 / 3) * Wp
    return A, Ar, gtt, gtt_r, gtt_p, gtr, gtr_r, gtr_p, grr, grr_r, grr_p


@njit(**OPTS)
def _dp(A, gtt, gtr, grr, pt, qr, Am, gttm, gtrm, grrm):
    N = gtr * gtr - gtt * grr
    D = A * A * grr
    ditp = -Am / (A * A)
    dirr = -grrm / (grr * grr)
    dirp = -gtrm / (A * grr) + gtr * Am / (A * A * grr) + gtr * grrm / (A * grr * grr)
    Nm = 2 * gtr * gtrm - gttm * grr - gtt * grrm
    Dm = 2 * A * Am * grr + A * A * grrm
    dipp = (Nm * D - N * Dm) / (D * D)
    return -(ditp * pt + 0.5 * dirr * qr * qr + dirp * qr + 0.5 * dipp)


@njit(**OPTS)
def rhs(tx, ty, c, tmin, tmax, rmax, nlo, t, r, z, qr, w):
    """d(r, z, q_r)/dt from Hamilton's equations with the closed-form inverse metric (p_rho = 1)."""
    rho = 1 / z
    _scalars(tx, ty, c, tmin, tmax, rmax, t, r, w)
    A, Ar, gtt, gtt_r, gtt_p, gtr, gtr_r, gtr_p, grr, grr_r, grr_p = _metric(w, rho, nlo)
    irr = 1 / grr
    irp = -gtr / (A * grr)
    ipp = (gtr * gtr - gtt * grr) / (A * A * grr)
    pt = -A * (0.5 * irr * qr * qr + irp * qr + 0.5 * ipp)
    rdot = irr * qr + irp
    rhodot = pt / A + irp * qr + ipp
    dpr = _dp(A, gtt, gtr, grr, pt, qr, Ar, gtt_r, gtr_r, grr_r)
    dpp = _dp(A, gtt, gtr, grr, pt, qr, 0.0, gtt_p, gtr_p, grr_p)
    return rdot * A, -z * z * rhodot * A, (dpr - qr * dpp) * A


@njit(**OPTS)
def _inside(bh_r, bh_t, t, r):
    r = abs(r)
    if not r < bh_r[-1]:
        return False
    k = np.searchsorted(bh_r, r, side="right") - 1
    if k < 0:
        te = bh_t[0]
    elif k >= bh_r.size - 1:
        te = bh_t[-1]
    else:
        te = bh_t[k] + (bh_t[k + 1] - bh_t[k]) * (r - bh_r[k]) / (bh_r[k + 1] - bh_r[k])
    return t > te


@njit(**OPTS)
def shoot1(tx, ty, c, tmin, tmax, rmax, bh_r, bh_t, nlo, t0, r0, z0, rdot0, z_cut, z_deep, r_max, rtol, atol, max_iter, w, path):
    """One ray from (t0, r0, z0) with dr/dt = rdot0.  Returns (code, t_end, r_end, n_rhs, n_path); the accepted
    steps (t, r, z) are written to `path` while it has room."""
    _scalars(tx, ty, c, tmin, tmax, rmax, t0, r0, w)
    m = _metric(w, 1 / z0, nlo)
    y0 = r0; y1 = z0; y2 = (m[8] * rdot0 + m[5]) / m[0]
    t = t0; h = 1e-3; t_end = tmax
    k10, k11, k12 = rhs(tx, ty, c, tmin, tmax, rmax, nlo, t, y0, y1, y2, w)
    nf = 1
    npath = 0
    if path.shape[0] > 0:
        path[0, 0] = t; path[0, 1] = y0; path[0, 2] = y1
        npath = 1
    for it in range(max_iter):
        ha = min(h, t_end - t)
        if k11 < 0:
            ha = min(ha, (y1 - 0.5 * z_cut) / (-k11))
        k20, k21, k22 = rhs(tx, ty, c, tmin, tmax, rmax, nlo, t + 0.2 * ha, y0 + ha * 0.2 * k10, y1 + ha * 0.2 * k11, y2 + ha * 0.2 * k12, w)
        k30, k31, k32 = rhs(tx, ty, c, tmin, tmax, rmax, nlo, t + 0.3 * ha,
                            y0 + ha * (3 / 40 * k10 + 9 / 40 * k20), y1 + ha * (3 / 40 * k11 + 9 / 40 * k21), y2 + ha * (3 / 40 * k12 + 9 / 40 * k22), w)
        k40, k41, k42 = rhs(tx, ty, c, tmin, tmax, rmax, nlo, t + 0.8 * ha,
                            y0 + ha * (44 / 45 * k10 - 56 / 15 * k20 + 32 / 9 * k30),
                            y1 + ha * (44 / 45 * k11 - 56 / 15 * k21 + 32 / 9 * k31),
                            y2 + ha * (44 / 45 * k12 - 56 / 15 * k22 + 32 / 9 * k32), w)
        k50, k51, k52 = rhs(tx, ty, c, tmin, tmax, rmax, nlo, t + 8 / 9 * ha,
                            y0 + ha * (19372 / 6561 * k10 - 25360 / 2187 * k20 + 64448 / 6561 * k30 - 212 / 729 * k40),
                            y1 + ha * (19372 / 6561 * k11 - 25360 / 2187 * k21 + 64448 / 6561 * k31 - 212 / 729 * k41),
                            y2 + ha * (19372 / 6561 * k12 - 25360 / 2187 * k22 + 64448 / 6561 * k32 - 212 / 729 * k42), w)
        k60, k61, k62 = rhs(tx, ty, c, tmin, tmax, rmax, nlo, t + ha,
                            y0 + ha * (9017 / 3168 * k10 - 355 / 33 * k20 + 46732 / 5247 * k30 + 49 / 176 * k40 - 5103 / 18656 * k50),
                            y1 + ha * (9017 / 3168 * k11 - 355 / 33 * k21 + 46732 / 5247 * k31 + 49 / 176 * k41 - 5103 / 18656 * k51),
                            y2 + ha * (9017 / 3168 * k12 - 355 / 33 * k22 + 46732 / 5247 * k32 + 49 / 176 * k42 - 5103 / 18656 * k52), w)
        n0 = y0 + ha * (35 / 384 * k10 + 500 / 1113 * k30 + 125 / 192 * k40 - 2187 / 6784 * k50 + 11 / 84 * k60)
        n1 = y1 + ha * (35 / 384 * k11 + 500 / 1113 * k31 + 125 / 192 * k41 - 2187 / 6784 * k51 + 11 / 84 * k61)
        n2 = y2 + ha * (35 / 384 * k12 + 500 / 1113 * k32 + 125 / 192 * k42 - 2187 / 6784 * k52 + 11 / 84 * k62)
        k70, k71, k72 = rhs(tx, ty, c, tmin, tmax, rmax, nlo, t + ha, n0, n1, n2, w)
        nf += 6
        e0 = ha * (71 / 57600 * k10 - 71 / 16695 * k30 + 71 / 1920 * k40 - 17253 / 339200 * k50 + 22 / 525 * k60 - 1 / 40 * k70)
        e1 = ha * (71 / 57600 * k11 - 71 / 16695 * k31 + 71 / 1920 * k41 - 17253 / 339200 * k51 + 22 / 525 * k61 - 1 / 40 * k71)
        e2 = ha * (71 / 57600 * k12 - 71 / 16695 * k32 + 71 / 1920 * k42 - 17253 / 339200 * k52 + 22 / 525 * k62 - 1 / 40 * k72)
        e0 /= atol + rtol * max(abs(y0), abs(n0))
        e1 /= atol + rtol * max(abs(y1), abs(n1))
        e2 /= atol + rtol * max(abs(y2), abs(n2))
        enorm = math.sqrt((e0 * e0 + e1 * e1 + e2 * e2) / 3)
        finite = math.isfinite(enorm) and math.isfinite(n0) and math.isfinite(n1) and math.isfinite(n2)
        if finite:
            fac = 5.0 if enorm == 0.0 else min(max(0.9 * enorm ** -0.2, 0.2), 5.0)
        else:
            fac = 0.5
        h = ha * fac
        if finite and enorm <= 1.0:
            tn = t + ha
            code = -1
            if tn >= t_end * (1 - 1e-12):
                code = TMAX
            if abs(n0) >= r_max:
                code = RMAX
            if n1 >= z_deep:
                code = DEEP
            if n1 <= z_cut:
                frac = y1 / max(y1 - n1, 1e-300)
                tb = tn - ha + frac * ha
                rb = y0 + frac * (n0 - y0)
                if npath < path.shape[0]:
                    path[npath, 0] = tb; path[npath, 1] = rb; path[npath, 2] = 0.0
                    npath += 1
                return (INSIDE_BH if _inside(bh_r, bh_t, tb, rb) else ESCAPED), tb, rb, nf, npath
            y0 = n0; y1 = n1; y2 = n2; t = tn
            if npath < path.shape[0]:
                path[npath, 0] = t; path[npath, 1] = y0; path[npath, 2] = y1
                npath += 1
            if code >= 0:
                return code, tn, n0, nf, npath
            k10 = k70; k11 = k71; k12 = k72
        if h < 1e-13:
            return FAIL, t, y0, nf, npath
    return FAIL, t, y0, nf, npath


@njit(**OPTS)
def shoot_many(tx, ty, c, tmin, tmax, rmax, bh_r, bh_t, nlo, t0, r0, z0, rdot0, z_cut, z_deep, r_max, rtol, atol, max_iter, stop_on_escape):
    n = z0.size
    out = np.full(n, STOPPED); tf = np.full(n, t0); rf = np.full(n, r0)
    w = np.empty((2, 6))
    path = np.empty((0, 3))
    nf = 0
    for i in range(n):
        code, a, b, k, _ = shoot1(tx, ty, c, tmin, tmax, rmax, bh_r, bh_t, nlo, t0, r0, z0[i], rdot0[i], z_cut, z_deep, r_max, rtol, atol, max_iter, w, path)
        out[i] = code; tf[i] = a; rf[i] = b; nf += k
        if stop_on_escape and code == ESCAPED:
            break
    return out, tf, rf, nf


# ---------------------------------------------------------------------------------------
#  Python interface
# ---------------------------------------------------------------------------------------
_NO_BH = (np.array([0.0]), np.array([np.inf]))


def _bh_arrays(bulk, restricted):
    """(r, t_EH(r)) of the boundary event horizon, sorted in r, or a dummy that is never inside."""
    b = bulk.boundary
    if not restricted or not b.exists:
        return _NO_BH
    if not hasattr(b, "_sorted"):
        o = np.argsort(b.eh_r, kind="stable")
        b._sorted = (np.ascontiguousarray(b.eh_r[o], float), np.ascontiguousarray(b.eh_t[o], float))
    return b._sorted


def shoot(bulk, t0, r0, z0, rdot0, restricted=True, z_cut=1e-6, z_deep=500.0, r_max=None, rtol=1e-8, atol=1e-10,
          max_iter=200000, stop_on_escape=False):
    """Future-directed null rays from (t0, r0, z0[i]) with coordinate velocity dr/dt = rdot0[i],
    each integrated until it reaches the boundary cutoff z_cut, the depth z_deep, |r| = r_max or
    the end of the data.  Returns (outcome, t_end, r_end) with outcome one of ESCAPED, INSIDE_BH,
    DEEP, TMAX, RMAX, FAIL, STOPPED.

    With `restricted` a ray that reaches the boundary inside the boundary black hole is not in
    causal contact with the asymptotic region and is reported as INSIDE_BH; otherwise reaching
    the boundary anywhere counts as ESCAPED.  With `stop_on_escape` the remaining rays are
    skipped (STOPPED) as soon as one has escaped."""
    z0, rdot0 = np.broadcast_arrays(np.atleast_1d(np.asarray(z0, float)), np.atleast_1d(np.asarray(rdot0, float)))
    bh_r, bh_t = _bh_arrays(bulk, restricted)
    out, tf, rf, _ = shoot_many(*bulk.kernel_args(), bh_r, bh_t, bulk.nlo, float(t0), float(r0),
                                np.array(z0), np.array(rdot0), z_cut, z_deep,
                                bulk.rmax if r_max is None else r_max, rtol, atol, max_iter, stop_on_escape)
    return out, tf, rf


def null_ray(bulk, t0, r0, z0, rdot0, restricted=True, z_cut=1e-6, z_deep=500.0, r_max=None, rtol=1e-8, atol=1e-10,
             max_steps=100000):
    """Trajectory of one null ray: returns (outcome, t, r, z) with the accepted steps."""
    bh_r, bh_t = _bh_arrays(bulk, restricted)
    path = np.empty((max_steps, 3))
    code, _, _, _, n = shoot1(*bulk.kernel_args(), bh_r, bh_t, bulk.nlo, float(t0), float(r0), float(z0), float(rdot0),
                              z_cut, z_deep, bulk.rmax if r_max is None else r_max, rtol, atol, 200000, np.empty((2, 6)), path)
    return OUTCOME[code], path[:n, 0].copy(), path[:n, 1].copy(), path[:n, 2].copy()


def rhs_reference(bulk, t, y):
    """d(r, z, q_r)/dt for a batch y of shape (N, 3), written with numpy from the generated metric.
    Slow; used to test the compiled kernel."""
    r, z, qr = y[:, 0], y[:, 1], y[:, 2]
    m = bulk.metric_from_scalars(bulk.scalars(t, r), 1 / z)
    A, gtt, gtr, grr = m["A"], m["gtt"], m["gtr"], m["grr"]
    irr = 1 / grr
    irp = -gtr / (A * grr)
    N = gtr ** 2 - gtt * grr
    D = A ** 2 * grr
    ipp = N / D
    pt = -A * (0.5 * irr * qr ** 2 + irp * qr + 0.5 * ipp)
    tdot = 1 / A
    rdot = irr * qr + irp
    rhodot = pt / A + irp * qr + ipp
    dp = []
    for Am, gttm, gtrm, grrm in ((m["A_r"], m["gtt_r"], m["gtr_r"], m["grr_r"]), (0.0, m["gtt_p"], m["gtr_p"], m["grr_p"])):
        ditp = -Am / A ** 2
        dirr = -grrm / grr ** 2
        dirp = -gtrm / (A * grr) + gtr * Am / (A ** 2 * grr) + gtr * grrm / (A * grr ** 2)
        Nm = 2 * gtr * gtrm - gttm * grr - gtt * grrm
        Dm = 2 * A * Am * grr + A ** 2 * grrm
        dipp = (Nm * D - N * Dm) / D ** 2
        dp.append(-(ditp * pt + 0.5 * dirr * qr ** 2 + dirp * qr + 0.5 * dipp))
    out = np.empty_like(y)
    out[:, 0] = rdot / tdot
    out[:, 1] = -z ** 2 * rhodot / tdot
    out[:, 2] = (dp[0] - qr * dp[1]) / tdot
    return out
