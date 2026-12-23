import numpy as np
import pytest

import hades
from hades import geodesics as geo
from hades.bulk import F


def test_F():
    x = np.array([1e3, 1e4])
    assert np.allclose(F(x) * x, 1.0, rtol=2e-3)
    assert F(1.0) == pytest.approx(0.25 * (np.log(8.0) + np.pi / 2), rel=1e-14)
    x = 0.7; h = 1e-5
    assert (F(x + h) - F(x - h)) / (2 * h) == pytest.approx(-(x ** 2 + x + 1) / (x * (x + 1) * (x ** 2 + 1)), rel=1e-8)


def test_scalars_and_parity(flrw_bulk):
    t, r = 900.0, 37.3
    v = flrw_bulk.scalars(t, [r, -r])
    names = ("A", "eps", "B", "theta", "shear", "acc", "R")
    exact = dict(A=1.0, eps=3 / (32 * np.pi * t ** 2), B=np.sqrt(t), theta=1.5 / t, shear=0.0, acc=0.0, R=np.sqrt(t) * r)
    for k, n in enumerate(names):
        assert v[k, 0, 0] == pytest.approx(exact[n], rel=1e-7, abs=1e-12), n
    assert v[6, 0, 1] == pytest.approx(-v[6, 0, 0])                    # R odd
    assert v[2, 0, 1] == pytest.approx(v[2, 0, 0])                     # B even
    assert flrw_bulk.temperature(t, r) == pytest.approx(exact["eps"] ** 0.25 / np.pi, rel=1e-7)


def test_boundary_diagnostics_in_flrw(flrw_bulk):
    run = flrw_bulk.run; d = run.derived; t = run.t[:, None]
    assert np.allclose(d["kretschmann"] * t ** 4, 1.5, rtol=1e-10)               # K = 3/(2 t^4)
    assert np.allclose(d["theta_tilde"], 150 / t / run.eps ** 0.25, rtol=1e-8)   # theta = 3H = 3/(2t)
    assert max(d["sigma_tilde"].max(), d["a_tilde"].max()) < 1e-8                # no shear, no acceleration


def test_first_order_metric_solves_einstein_in_flrw(flrw_bulk):
    r = np.array([10.0, 60.0, 120.0])[:, None]; z = np.array([5.0, 40.0, 150.0])[None, :]
    t = 1000.0
    assert np.abs(flrw_bulk.ricci_error(t, r, z)).max() < 1e-6          # per cent
    assert flrw_bulk.ricci_squared_error(t, r, z).max() < 1e-6
    lo = flrw_bulk.with_order("LO").ricci_scalar(t, r, z)
    assert np.allclose(lo + 20, -12 * z / t * np.ones_like(r), rtol=1e-5)   # leading order misses the Hubble term


def test_compiled_geodesic_equations(flrw_bulk, collapse_bulk):
    rng = np.random.default_rng(0)
    for bulk in (flrw_bulk, collapse_bulk, collapse_bulk.with_order("LO")):
        n = 200
        t = rng.uniform(bulk.tmin, bulk.tmax, n); r = rng.uniform(-150, 150, n)
        z = rng.uniform(0.05, 200, n); q = rng.normal(0, 30, n)
        ref = geo.rhs_reference(bulk, t, np.stack([r, z, q], 1))
        w = np.empty((2, 6))
        new = np.array([geo.rhs(*bulk.kernel_args(), bulk.nlo, t[i], r[i], z[i], q[i], w) for i in range(n)])
        assert np.allclose(new, ref, rtol=1e-10, atol=1e-13)


def test_null_ray_reaches_the_boundary(flrw_bulk):
    t0, r0 = 500.0, 60.0
    zh = flrw_bulk.z_planar(t0, r0)
    outcome, t, r, z = hades.null_ray(flrw_bulk, t0, r0, 0.5 * zh, 0.0)
    assert outcome == "escaped" and z[-1] == 0.0 and np.all(np.diff(t) > 0)
    outcome, *_ = hades.null_ray(flrw_bulk, t0, r0, 1.5 * zh, 0.0)
    assert outcome == "deep"


def test_horizons_of_the_flrw_brane(flrw_bulk):
    """At first order the FLRW bulk is the exact black brane: both horizons sit at z = 1/(pi T)."""
    t = 500.0
    ah = hades.apparent_horizon(flrw_bulk, t, dr=0.5)
    assert ah.info["converged"]
    assert np.allclose(ah.z, flrw_bulk.z_planar(t, ah.r), rtol=1e-7)
    eh = hades.event_horizon(flrw_bulk, t, [0.0, 50.0], workers=1)
    assert list(eh.status) == ["ok", "ok"] and not eh.info["restricted"]
    assert np.allclose(eh.z, flrw_bulk.z_planar(t, eh.r), rtol=2e-4)
    # leading order: sigma^4 + 2 H sigma^3 = (pi T)^4
    lo = hades.apparent_horizon(flrw_bulk.with_order("LO"), t, dr=0.5)
    s = 1 / lo.z[10]; H = 1 / (2 * t)
    assert s ** 4 + 2 * H * s ** 3 == pytest.approx(flrw_bulk.eps(t, lo.r[10]), rel=1e-7)


def test_anchored_surface_leaves_along_the_light_cone(flrw_bulk):
    t = 500.0
    ah = hades.apparent_horizon(flrw_bulk, t, dr=0.05)
    s = hades.anchored_horizon(flrw_bulk, t, 50.0, ah=ah)
    assert s.info["converged"] and s.z[0] == 0.0
    assert s.info["slope"] == pytest.approx(s.info["B"], rel=1e-5)
    assert s.z[-1] == pytest.approx(float(ah(s.r[-1])), rel=1e-6)
    assert np.all(np.diff(s.z) > -1e-9)                                 # rises monotonically to the horizon
    inward = hades.anchored_horizon(flrw_bulk, t, 50.0, side=-1, ah=ah)
    assert inward.info["converged"] and inward.info["slope"] == pytest.approx(-inward.info["B"], rel=1e-5)
