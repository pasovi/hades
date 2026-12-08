"""Marginally trapped surfaces rho = sigma(r) of the slices of constant boundary time t.

The expansion of the outgoing null normal of the surface {t = const, rho = sigma(r)} vanishes
when

    sigma'' + G(sigma, sigma'; boundary fields) = 0

(`mots` below, generated symbolically; the surface is written z(r) = 1/sigma(r) in the results).
Two families of solutions are computed, both by Newton relaxation with fourth-order finite
differences:

* the apparent horizon: regular at the axis, sigma'(0) = 0, and homogeneous at the outer edge,
  sigma'(r_max) = 0.  It never reaches the AdS boundary.  (`apparent_horizon`)
* boundary-anchored surfaces: z = 0 at a chosen anchor radius.  Near the boundary the equation
  reduces to z'' = (3/2)(z'^2 - B^2)/z, so the surface leaves the boundary along the light cone
  of the anchor sphere, dz/dr = +B if it extends to larger r and -B if it extends to smaller r;
  nothing else can be chosen at an anchor.  Far from the anchor the surface joins the apparent
  horizon.  (`anchored_horizon`)
"""
import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve

from . import _generated as gen
from .bulk import COMPS, SUF2
from .horizon import Horizon

_ZERO2 = ("_tt", "_tr", "_rr")          # second derivatives the residual does not depend on


def mots(bulk, fv, S0, S1, S2=0.0, jac=False):
    """Residual of the marginally-trapped-surface equation, normalised to a unit coefficient of
    sigma'', at the points where fv = bulk.scalars(t, r) was evaluated, for sigma = S0,
    sigma' = S1, sigma'' = S2.  With `jac` also its derivatives with respect to sigma and sigma'."""
    m = bulk.metric_from_scalars(fv, S0, second=True)
    z = np.zeros_like(m["gtt"])
    args = [z if s in _ZERO2 else m[c + s] for c in COMPS for s in SUF2]
    args += [m["A"], m["A_t"], m["A_r"], z, z, z]
    if jac:
        return gen.mots_jac(*args, S1, S2)
    return gen.mots(*args, S1, S2)


def mots_algebraic(bulk, fv):
    """Root of the equation for a homogeneous boundary (sigma' = sigma'' = 0) at every point of fv,
    by bisection.  In FLRW it is sigma = pi T at first order and the root of
    sigma^4 + 2 H sigma^3 = (pi T)^4 at leading order.  Used as the initial guess."""
    e4 = fv[1, 0] ** 0.25
    lo, hi = 0.05 * e4, 20.0 * e4
    flo = mots(bulk, fv, lo, 0.0)
    fhi = mots(bulk, fv, hi, 0.0)
    bracket = np.isfinite(flo) & np.isfinite(fhi) & (flo * fhi < 0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fm = mots(bulk, fv, mid, 0.0)
        same = fm * flo > 0
        lo = np.where(same, mid, lo); flo = np.where(same, fm, flo); hi = np.where(same, hi, mid)
    return np.where(bracket, 0.5 * (lo + hi), e4)


def fd_matrices(N, h, reflect=True):
    """Sparse fourth-order first and second derivative matrices on a uniform grid of N points.
    reflect=True: staggered grid r_i = (i - 1/2) h with even reflection at both ends.
    reflect=False: nodes including both end points, one-sided six-point stencils at the two
    nodes next to each end."""
    c1 = np.array([1, -8, 0, 8, -1]) / (12 * h)
    c2 = np.array([-1, 16, -30, 16, -1]) / (12 * h ** 2)
    rows, cols, v1, v2 = [], [], [], []
    if reflect:
        for i in range(1, N + 1):
            for k, off in enumerate(range(-2, 3)):
                j = i + off
                j = 1 - j if j < 1 else (2 * N + 1 - j if j > N else j)
                rows.append(i - 1); cols.append(j - 1); v1.append(c1[k]); v2.append(c2[k])
    else:
        b1 = {1: np.array([-137 / 60, 5, -5, 10 / 3, -5 / 4, 1 / 5]) / h, 2: np.array([-1 / 5, -13 / 12, 2, -1, 1 / 3, -1 / 20]) / h}
        b2 = {1: np.array([15 / 4, -77 / 6, 107 / 6, -13, 61 / 12, -5 / 6]) / h ** 2, 2: np.array([5 / 6, -5 / 4, -1 / 3, 7 / 6, -1 / 2, 1 / 12]) / h ** 2}
        for i in range(1, N + 1):
            if 3 <= i <= N - 2:
                for k, off in enumerate(range(-2, 3)):
                    rows.append(i - 1); cols.append(i + off - 1); v1.append(c1[k]); v2.append(c2[k])
            else:
                mirror = i > N - 2
                p = N + 1 - i if mirror else i
                for k in range(6):
                    rows.append(i - 1); cols.append(N - k - 1 if mirror else k)
                    v1.append(-b1[p][k] if mirror else b1[p][k]); v2.append(b2[p][k])
    return csc_matrix((v1, (rows, cols)), shape=(N, N)), csc_matrix((v2, (rows, cols)), shape=(N, N))


# =========================================================================================
#  apparent horizon
# =========================================================================================
def _ah_curve(bulk, t, r_max=None, dr=0.1, sigma0=None, tol=1e-10, maxiter=60, verbose=False):
    r_max = bulk.rmax if r_max is None else r_max
    N = int(round(r_max / dr)); rs = (np.arange(N) + 0.5) * dr
    fv = bulk.scalars(t, rs)
    D1, D2 = fd_matrices(N, dr, reflect=True)
    sig = mots_algebraic(bulk, fv) if sigma0 is None else np.array(sigma0, float)
    if not np.isfinite(sig).all():
        raise ValueError("the initial guess is not finite")

    def evaluate(s):
        res, d0, d1 = mots(bulk, fv, s, D1 @ s, D2 @ s, jac=True)
        return res, d0, d1, np.abs(res).max()
    res, d0, d1, rn = evaluate(sig)
    it = 0; conv = rn < tol
    while it < maxiter and not conv:
        it += 1
        J = diags(d0) + diags(d1) @ D1 + D2
        delta = -spsolve(csc_matrix(J), res)
        lam = 1.0
        for _ in range(30):                    # backtracking: sigma > 0 and a smaller residual
            new = sig + lam * delta
            if (new > 0).all():
                out = evaluate(new)
                if np.isfinite(out[3]) and out[3] < rn:
                    break
            lam *= 0.5
        else:
            break
        sig = new; res, d0, d1, rn = out
        conv = rn < tol
        if verbose:
            print("  it %2d  |res| = %.3e  (step %g)" % (it, rn, lam))
    return dict(r=rs, sigma=sig, z=1 / sig, converged=bool(conv), iterations=it, residual=float(rn))


def apparent_horizon(bulk, t, dr=0.1, r_max=None, guess=None, tol=1e-10, maxiter=60, verbose=False):
    """Apparent horizon z_AH(r) on the slice t: the marginally trapped surface that is regular at
    the axis and homogeneous at the outer edge.

    t : boundary time or a sequence of times (a list of Horizon is then returned)
    dr : grid spacing (staggered grid r = dr/2, 3dr/2, ...)
    guess : initial z(r) on that grid (default: the local homogeneous solution)

    The Newton iteration stops when the residual is below `tol`; check `info["converged"]`.
    Close to the end of a collapse the relaxation does not converge on the whole axis.
    """
    if np.ndim(t) > 0:
        return [apparent_horizon(bulk, ti, dr, r_max, guess, tol, maxiter, verbose) for ti in t]
    s = _ah_curve(bulk, float(t), r_max, dr, None if guess is None else 1 / np.asarray(guess, float), tol, maxiter, verbose)
    return Horizon("apparent", float(t), s["r"], s["z"],
                   info=dict(order=bulk.order, converged=s["converged"], iterations=s["iterations"], residual=s["residual"]))


# =========================================================================================
#  boundary-anchored surfaces
# =========================================================================================
def _guess(bulk, t, r1, r2, aL, aR, zL, zR, ah):
    """Initial guess: the apparent horizon clipped (soft minimum) by the light-cone wall profile
    z' = +-B sqrt(1 - (z/z_b)^3) rising from each anchored end."""
    zAH = lambda r: np.interp(r, ah.r, ah.z)
    dL = 0.0 if zL is None else zL - zAH(r1)
    dR = 0.0 if zR is None else zR - zAH(r2)
    lay = 2.0
    B1 = bulk.scalar("B", t, max(r1, 1e-3)); B2 = bulk.scalar("B", t, r2)
    zb = zAH(np.linspace(r1, r2, 401)).max()
    if aL and aR:
        zb = min(zb, (r2 - r1) / (1.4022 * (1 / B1 + 1 / B2)))      # depth of the thin arch of this width
    us = np.linspace(0, 1, 2001); um = 0.5 * (us[1:] + us[:-1])
    cum = np.concatenate([[0.0], np.cumsum(np.diff(us) / np.sqrt(1 - um ** 3 + 1e-12))])
    wall = lambda x, B: np.where(x * B / zb >= cum[-1], zb, zb * np.interp(x * B / zb, cum, us))
    s = 0.03 * zb

    def z0(r):
        r = np.asarray(r, float)
        zl = wall(r - r1, B1) if aL else np.full(r.shape, np.inf)
        zr = wall(r2 - r, B2) if aR else np.full(r.shape, np.inf)
        za = zAH(r) + dL * np.exp(-(r - r1) / lay) + dR * np.exp(-(r2 - r) / lay)
        m = np.minimum(np.minimum(zl, zr), za)
        return -s * np.log(np.exp(-(zl - m) / s) + np.exp(-(zr - m) / s) + np.exp(-(za - m) / s)) + m
    return z0


def anchored_relax(bulk, t, r1, r2, left="anchor", right="anchor", dr=0.005, z0=None, ah=None, tol=1e-8,
                   maxiter=60, verbose=False):
    """Marginally trapped surface z(r) on the interval [r1, r2] of the slice t.

    Each end is "anchor" (z = 0 there; the slope is then +B at r1 and -B at r2) or ("z", value)
    (Dirichlet, used where the surface joins the apparent horizon); the left end can also be
    "axis" with r1 = 0 (regular at the axis).  The surface is written z = X w with
    X = (r - r1)^a1 (r2 - r)^a2, a = 1 at an anchored end and 0 otherwise, and the equation
    z'' = 2 z'^2/z + z^2 G(1/z, -z'/z^2) is solved for w > 0 by Newton relaxation.

    Returns a dict with r, z, w, converged, iterations, residual, the values B1, B2 of B at the
    two ends and the finite-difference slopes slope1, slope2 there."""
    if not r1 < r2:
        raise ValueError("need r1 < r2")
    aL, aR, axis = left == "anchor", right == "anchor", left == "axis"
    zL = None if aL or axis else float(left[1])
    zR = None if aR else float(right[1])
    if axis:
        if r1 != 0:
            raise ValueError("left = 'axis' needs r1 = 0")
        N = max(int(round(r2 / dr)) + 1, 12); h = r2 / (N - 0.5); rs = (np.arange(N) + 0.5) * h
    else:
        N = max(int(round((r2 - r1) / dr)) + 1, 12); rs = np.linspace(r1, r2, N); h = rs[1] - rs[0]
    L = r2 - r1
    X = (rs - r1 if aL else 1.0) * (r2 - rs if aR else 1.0) * np.ones(N)
    Xp = ((r2 - rs) - (rs - r1)) if (aL and aR) else np.full(N, 1.0 if aL else (-1.0 if aR else 0.0))
    Xpp = np.full(N, -2.0 if (aL and aR) else 0.0)
    B1 = bulk.scalar("B", t, r1); B2 = bulk.scalar("B", t, r2)
    wL = B1 / (L if aR else 1.0) if aL else (np.nan if axis else zL / (L if aR else 1.0))
    wR = B2 / (L if aL else 1.0) if aR else zR / (L if aL else 1.0)
    fv = bulk.scalars(t, rs)
    D1, D2 = fd_matrices(N, h, reflect=False)
    if axis:                                   # rows 1, 2: central stencils with even reflection about r = 0
        D1 = D1.tolil(); D2 = D2.tolil()
        c1 = np.array([1, -8, 0, 8, -1]) / (12 * h); c2 = np.array([-1, 16, -30, 16, -1]) / (12 * h ** 2)
        for i in (1, 2):
            D1[i - 1, :] = 0; D2[i - 1, :] = 0
            for k, off in enumerate(range(-2, 3)):
                j = i + off
                j = 1 - j if j < 1 else j
                D1[i - 1, j - 1] += c1[k]; D2[i - 1, j - 1] += c2[k]
        D1 = D1.tocsc(); D2 = D2.tocsc()
    if z0 is None:
        if ah is None:
            ah = apparent_horizon(bulk, t)
        z0 = _guess(bulk, t, r1, r2, aL, aR, zL, zR, ah)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.asarray(z0(rs), float) / X
    if not axis:
        w[0] = wL
    w[-1] = wR
    inner = slice(0 if axis else 1, N - 1)
    if not (np.isfinite(w[inner]).all() and (w[inner] > 0).all()):
        raise ValueError("bad initial guess (w not positive and finite)")
    fvi = fv[:, :, inner]

    def evaluate(w):
        D1w = D1 @ w
        z = X * w; zp = Xp * w + X * D1w; zpp = Xpp * w + 2 * Xp * D1w + X * (D2 @ w)
        zi, zpi = z[inner], zp[inner]
        G, G0, G1 = mots(bulk, fvi, 1 / zi, -zpi / zi ** 2, 0.0, jac=True)
        Fr = np.zeros(N); Fz = np.zeros(N); Fzp = np.zeros(N)
        Fr[inner] = zpp[inner] - 2 * zpi ** 2 / zi - zi ** 2 * G
        Fz[inner] = 2 * zpi ** 2 / zi ** 2 - 2 * zi * G - zi ** 2 * (G0 * (-1 / zi ** 2) + G1 * (2 * zpi / zi ** 3))
        Fzp[inner] = -4 * zpi / zi + G1
        return Fr, Fz, Fzp, np.abs(Fr[inner]).max()

    Fr, Fz, Fzp, rn = evaluate(w)
    it = 0; conv = False
    if verbose:
        print("anchored surface t = %g on [%.4f, %.4f], N = %d: initial |F| = %.3e" % (t, r1, r2, N, rn))
    while it < maxiter:
        it += 1
        J = csc_matrix(diags(Fz * X + Fzp * Xp + Xpp) + diags(Fzp * X + 2 * Xp) @ D1 + diags(X) @ D2)
        delta = np.zeros(N); delta[inner] = -spsolve(J[inner, inner], Fr[inner])
        lam = 1.0; out = None
        for _ in range(40):
            new = w + lam * delta
            if (new[inner] > 0).all():
                out = evaluate(new)
                if np.isfinite(out[3]) and out[3] < rn:
                    break
            lam *= 0.5
        else:
            if verbose:
                print("  line search failed at iteration %d (|F| = %.2e)" % (it, rn))
            break
        w = new; Fr, Fz, Fzp, rn = out
        if verbose:
            print("  it %2d  |F| = %.3e  (step %g)" % (it, rn, lam))
        if rn < tol:
            conv = True
            break
    z = X * w; zp = Xp * w + X * (D1 @ w)
    return dict(r=rs, z=z, w=w, converged=conv, iterations=it, residual=float(rn), B1=float(B1), B2=float(B2),
                slope1=float(zp[0]), slope2=float(zp[-1]))


def anchored_horizon(bulk, t, r_anchor, side=+1, far="apparent", L=None, dr=None, tol=None, ah=None, maxiter=60,
                     verbose=False):
    """Marginally trapped surface of the slice t that reaches the AdS boundary at `r_anchor`.

    side = +1: the surface extends to r > r_anchor and leaves the boundary with dz/dr = +B;
    side = -1: it extends to r < r_anchor with dz/dr = -B.
    far : condition at the other end of the interval, r_anchor + side L: "apparent" (the surface
        has joined the apparent horizon there), a number (z = that number), or
        ("anchor", r2) for a second anchor at r2 (an arch; L is ignored).
    L : length of the interval (default max(20, 10 x_w), x_w = z_AH(r_anchor)/B(r_anchor) being
        the width over which the surface rises);  dr : grid spacing (default min(0.004, x_w/100));
        tol : tolerance on the residual.
    ah : the apparent horizon of the slice (computed with dr = 0.02 if not given).
    r_anchor may be a sequence: a list of Horizon is returned (the family that foliates the slice).

    The surfaces with side = +1 anchored at different radii are nested; the one anchored on the
    boundary apparent horizon continues it into the bulk.
    """
    if ah is None:
        ah = apparent_horizon(bulk, t, dr=0.02)
    if np.ndim(r_anchor) > 0:
        return [anchored_horizon(bulk, t, ra, side, far, L, dr, tol, ah, maxiter, verbose) for ra in r_anchor]
    t = float(t); ra = float(r_anchor)
    # the apparent horizon, extended linearly beyond its grid
    def deep(r):
        r = np.asarray(r, float)
        lo = ah.z[0] + (ah.z[1] - ah.z[0]) / (ah.r[1] - ah.r[0]) * (r - ah.r[0])
        hi = ah.z[-1] + (ah.z[-1] - ah.z[-2]) / (ah.r[-1] - ah.r[-2]) * (r - ah.r[-1])
        return np.where(r < ah.r[0], lo, np.where(r > ah.r[-1], hi, np.interp(r, ah.r, ah.z)))
    xw = float(deep(ra)) / bulk.scalar("B", t, ra)
    dr = min(0.004, xw / 100) if dr is None else dr
    tol = max(1e-7, 4e-15 * float(deep(ra)) / dr ** 2) if tol is None else tol
    kw = dict(dr=dr, tol=tol, ah=ah, maxiter=maxiter, verbose=verbose)
    if isinstance(far, tuple) and far[0] == "anchor":
        r1, r2 = sorted((ra, float(far[1])))
        s = anchored_relax(bulk, t, r1, r2, "anchor", "anchor", **kw)
    else:
        L = max(20.0, 10 * xw) if L is None else L
        re = min(ra + L, bulk.rmax - 0.1) if side == 1 else max(ra - L, 2.0)
        zfar = float(deep(re)) if isinstance(far, str) else float(far)
        if side == 1:
            s = anchored_relax(bulk, t, ra, re, "anchor", ("z", zfar), **kw)
        else:
            s = anchored_relax(bulk, t, re, ra, ("z", zfar), "anchor", **kw)
    info = dict(order=bulk.order, anchor=ra, side=side, converged=s["converged"], iterations=s["iterations"],
                residual=s["residual"], x_w=xw, slope=s["slope1"] if side == 1 else s["slope2"],
                B=s["B1"] if side == 1 else s["B2"])
    return Horizon("anchored", t, s["r"], s["z"], info=info)
