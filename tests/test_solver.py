import math
from pathlib import Path

import numpy as np
import pytest

import hades
from hades import solver

DATA = Path(__file__).parent / "data" / "reference_slices.npz"


def test_stencils_are_fourth_order():
    x = np.linspace(0.0, 3.0, 61); h = x[1] - x[0]
    d = np.empty_like(x)
    solver.derivator_odd(d, x ** 3 - 2 * x, h)
    assert np.allclose(d, 3 * x ** 2 - 2, atol=1e-10)
    solver.derivator_even(d, x ** 4 + x ** 2, h)
    assert np.allclose(d, 4 * x ** 3 + 2 * x, atol=1e-10)
    out = np.empty_like(x); tmp = np.empty_like(x)
    solver.integrator_even(out, tmp, 1 + x ** 2, h)
    assert np.allclose(out, x + x ** 3 / 3, atol=1e-10)


def test_dissipation_annihilates_smooth_parity_fields():
    x = np.linspace(0.0, 3.0, 61); h = x[1] - x[0]
    g = np.empty_like(x)
    solver.dissipator_even(g, 1 + x ** 2 + x ** 4, h)          # eighth difference of a quartic
    assert np.abs(g[:-4]).max() < 1e-8
    solver.dissipator_odd(g, x + x ** 3, h)
    assert np.abs(g[:-4]).max() < 1e-8


def test_reference_amplitude():
    assert hades.reference_delta(15) == 8.4316906642913818e-4
    assert solver.reference_amplitude(30.0) == pytest.approx(8.4316906642913818e-4, rel=1e-8)
    assert solver.min_gamma(8.4316906642913818e-4) == pytest.approx(0.3, abs=1e-9)
    assert math.isnan(solver.min_gamma(2e-3))                    # beyond the largest admissible amplitude


@pytest.mark.parametrize("adaptive", [False, True])
def test_unperturbed_universe_stays_flrw(adaptive):
    run = hades.collapse(delta=0.0, Nr=1000, tmax=20.0, save_dt=5.0, r_stride=1, adaptive=adaptive)
    t = run.t[:, None]; inner = run.r < 100
    assert run.outcome == "no_collapse"
    assert np.allclose(run.eps[:, inner], 3 / (32 * np.pi * t ** 2), rtol=1e-6)
    assert np.allclose(run.R[:, inner], np.sqrt(t) * run.r[inner], rtol=1e-6)
    assert np.allclose(run.derived["Gamma"][:, inner], 1.0, atol=1e-5)


def test_fixed_step_reproduces_reference_run():
    """First snapshots of the reference run of the paper (original Mathematica output).  The two
    codes agree to round-off, which the outermost grid points amplify to about 1e-9 by t = 12."""
    ref = np.load(DATA)
    run = hades.collapse(amp=1.0, rm=15, adaptive=False, tmax=12.0, save_dt=1.0, r_stride=20)
    for k, t in enumerate(ref["t"]):
        j = int(np.argmin(np.abs(run.t - t)))
        assert run.t[j] == pytest.approx(t, abs=1e-9)
        for name in ("R", "U", "M", "eps"):
            assert np.allclose(getattr(run, name)[j], ref[name][k], rtol=1e-7, atol=1e-13), name


def test_adaptive_agrees_with_fixed_step():
    kw = dict(amp=1.0, rm=15, tmax=30.0, r_stride=10, save_dt=30.0)
    a = hades.collapse(adaptive=True, **kw)
    f = hades.collapse(adaptive=False, tmax=31.0, r_stride=10, save_dt=1.0)
    j = int(np.argmin(np.abs(f.t - a.t[-1])))
    scale = (f.t[j] / a.t[-1]) ** 2                               # eps ~ 1/t^2: remove the small offset in t
    assert np.allclose(a.eps[-1][:-30] / scale, f.eps[j][:-30], rtol=2e-4)


def test_save_and_load(tmp_path):
    run = hades.collapse(amp=1.0, tmax=5.0, Nr=500, save_dt=1.0)
    back = hades.Run.load(run.save(tmp_path / "run.h5"))
    assert np.array_equal(run.eps, back.eps) and np.array_equal(run.Rp, back.Rp)
    assert back.outcome == run.outcome and back.params["rm_hubble"] == 15.0
    assert np.array_equal(back.final["R"], run.final["R"])


def test_amplitude_range_and_scaling_with_width():
    top = hades.largest_amplitude(15.0)
    assert 1.05 < top < 1.15 and abs(hades.largest_amplitude(30.0) / top - 1) < 1e-3     # the same for every width
    with pytest.raises(ValueError, match="too large"):
        hades.collapse(amp=1.2)
    wide = hades.collapse(amp=1.0, rm=30.0, Nr=500, tmax=60.0, save_dt=20.0)             # twice the width: twice the grid
    assert wide.r[-1] == 320.0 and wide.outcome == "no_collapse" and wide.t[-1] <= 60.0
