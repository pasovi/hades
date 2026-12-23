"""End-to-end checks on the reference collapse (adaptive step, no pressure gradient at the outer
edge).  The numbers are those of the fixed-step run of the paper, whose time labels are later by
up to 0.2 % (free outer point); the tolerances cover that."""
import numpy as np
import pytest

import hades

pytestmark = pytest.mark.slow


def test_boundary_black_hole(collapse_run, collapse_bulk):
    assert collapse_run.outcome == "collapse"
    assert collapse_run.summary["t_end"] == pytest.approx(5881.7, rel=3e-3)
    b = collapse_bulk.boundary
    assert b.t_EH == pytest.approx(174.4, rel=5e-3)               # event horizon forms at the centre
    assert b.t_AH == pytest.approx(3438.5, rel=2e-3)              # trapped shell forms
    assert b.r_AH == pytest.approx(40.28, abs=0.1)
    assert b.r_EH(100.0) != b.r_EH(100.0) and b.r_EH(2000.0) == pytest.approx(42.4, abs=0.3)
    assert b.inside(3000.0, 10.0) and not b.inside(3000.0, 80.0)
    assert collapse_run.derived["sigma_tilde"][collapse_run.t < 3000][:, collapse_run.r > 60].max() < 10
    d, t, r = collapse_run.derived, collapse_run.t, collapse_run.r
    assert np.allclose(d["kretschmann"][:3, -1] * t[:3] ** 4, 1.5, rtol=1e-3)       # the unperturbed universe at the outer edge
    i = np.argmin(np.abs(t - 174.0))                                               # curvature when the event horizon forms
    assert d["kretschmann"][i].max() == pytest.approx(3.0e-9, rel=0.05) and r[d["kretschmann"][i].argmax()] == pytest.approx(25.5, abs=0.5)
    i = np.argmin(np.abs(t - 2530.0))                                              # where the acceleration outside the horizon is largest
    assert d["a_tilde"][i, r >= b.r_EH(t[i])].max() == pytest.approx(2.20, abs=0.03)


def test_einstein_equations(collapse_bulk):
    assert collapse_bulk.ricci_error(500.0, 40.0, 30.0) == pytest.approx(0.024, abs=0.005)
    assert collapse_bulk.with_order("LO").ricci_error(500.0, 40.0, 30.0) == pytest.approx(-3.06, abs=0.05)
    assert collapse_bulk.ricci_squared_error(500.0, 40.0, 30.0) == pytest.approx(0.047, abs=0.01)   # twice the above while small
    assert collapse_bulk.with_order("LO").ricci_squared_error(500.0, 40.0, 30.0) == pytest.approx(6.23, abs=0.1)


def test_formation_of_the_trapped_shell(collapse_run, collapse_bulk):
    """The formation point does not depend on how densely the run is stored."""
    run, b = collapse_run, collapse_bulk.boundary
    half = hades.Run(run.t, run.r[::2], run.R[:, ::2], run.U[:, ::2], run.M[:, ::2], run.eps[:, ::2],
                     run.Rp[:, ::2], run.Up[:, ::2], run.epsp[:, ::2])
    c = hades.BoundaryHorizons(half)
    assert c.t_AH == pytest.approx(b.t_AH, abs=1e-3) and c.r_AH == pytest.approx(b.r_AH, abs=1e-4)
    k = np.flatnonzero(np.isfinite(b._r_out))[0]                  # first stored snapshot with a trapped shell
    assert b.r_in(b.t_AH + 0.5) < b.r_AH < b.r_out(b.t_AH + 0.5)
    assert b._model(run.t[k])[1] == pytest.approx(b._r_out[k], abs=0.02)


def test_event_horizon_funnel(collapse_bulk):
    t = 2000.0
    eh = hades.event_horizon(collapse_bulk, t, [0.0, 40.0, 46.0, 100.0])
    assert list(eh.status) == ["funnel", "funnel", "ok", "ok"] and eh.funnel_edge == 46.0
    assert eh.z[2] == pytest.approx(83.69, rel=3e-3)
    assert eh.z[3] == pytest.approx(collapse_bulk.z_planar(t, 100.0), rel=2e-4)
    free = hades.event_horizon(collapse_bulk, t, [0.0], restricted=False)
    ah = hades.apparent_horizon(collapse_bulk, t)
    assert ah.info["converged"]
    assert free.z[0] == pytest.approx(float(ah(0.0)), rel=2e-3)   # without the restriction: EH = AH
    before = hades.event_horizon(collapse_bulk, 100.0, [0.0, 100.0]) # before the funnel opens
    assert list(before.status) == ["ok", "ok"]


def test_anchored_family_is_nested(collapse_bulk):
    t = 4000.0
    ah = hades.apparent_horizon(collapse_bulk, t, dr=0.02)
    fam = hades.anchored_horizon(collapse_bulk, t, [20.0, 50.0, 100.0], ah=ah)
    for s in fam:
        assert s.info["converged"] and s.info["slope"] == pytest.approx(s.info["B"], rel=1e-4)
        assert np.all(s.z <= ah(s.r) * (1 + 1e-6))               # above the apparent horizon everywhere
    assert fam[0](21.0) > 0 and fam[1].r[0] == 50.0


def test_refinement_and_files(collapse_bulk, tmp_path):
    from hades.event_horizon import _to_refine
    r = np.arange(0.0, 9.0, 2.0)
    flat, tip = np.full(5, 30.0), np.array([20.0, 29.0, 30.0, 30.0, 30.0])
    assert _to_refine(r, flat, np.nan, 0.25).size == 0
    assert list(_to_refine(r, tip, np.nan, 0.25)) == [1.0, 3.0, 5.0]          # only next to the tip
    assert list(_to_refine(r, tip, np.nan, 2.0)) == []                        # never below dr_min
    wall = np.array([0.0, 0.0, 25.0, 30.0, 30.0])                             # funnel: boundary horizon at r = 3
    assert list(_to_refine(r, wall, 3.0, 0.25)) == [3.5, 5.0, 7.0]            # wall and corner; nothing inside the funnel
    coarse = np.arange(0.0, 161.0, 20.0)
    t = 150.0                                                                 # the tip is rising at r = 0
    plain = hades.event_horizon(collapse_bulk, t, coarse)
    fine = hades.event_horizon(collapse_bulk, t, coarse, refine=True, dr_min=2.5)
    assert np.array_equal(plain.r, coarse) and plain.info["refined"] == 0     # given radii are kept as they are
    added = np.setdiff1d(fine.r, coarse)
    assert added.size == fine.info["refined"] > 0 and np.all(np.diff(fine.r) > 0)
    assert np.diff(fine.r)[0] == 2.5 and added.max() < 80                     # finest at the tip, nothing where the horizon is flat
    assert np.allclose(fine(coarse), plain.z, rtol=1e-3)
    back = hades.load_horizons(hades.save_horizons(tmp_path / "eh.h5", [plain, fine]))
    assert len(back) == 2 and np.array_equal(back[1].r, fine.r) and np.array_equal(back[1].z, fine.z)
    assert list(back[1].status) == list(fine.status) and back[1].info == fine.info and back[0].t == t


def test_end_of_data_label(collapse_bulk):
    late = hades.event_horizon(collapse_bulk, 5400.0, [45.0, 60.0, 100.0])       # 480 time units before the end of the run
    assert list(late.status) == ["funnel", "data_end", "data_end"] and list(late.reliable) == [True, False, False]
    ah = hades.apparent_horizon(collapse_bulk, 5400.0)
    assert np.all(late.z[1:] < 0.97 * ah(late.r[1:]))                         # the horizon found is too shallow there
    pytest.importorskip("matplotlib")
    from hades.plotting import eh_curve
    r, z = eh_curve(collapse_bulk, late, "reliable")
    assert z[0] == 0 and np.isnan(z[1:]).all()
    r, z = eh_curve(collapse_bulk, late, "data_end")
    assert np.isfinite(z).all()                                               # the limited points and the neighbour they join
    early = hades.event_horizon(collapse_bulk, 2000.0, [43.0, 60.0, 100.0])      # wall point and far points
    assert list(early.status) == ["ok", "ok", "ok"] and early.reliable.all()


def test_hold_limited():
    r = np.array([0.0, 50.0, 60.0, 100.0])
    st = lambda *a: np.array(a)
    hs = [hades.Horizon("event", 1.0, r, np.array([0.0, 0.0, 150.0, 160.0]), st("funnel", "funnel", "ok", "ok"), {}),
          hades.Horizon("event", 2.0, r, np.array([0.0, 0.0, 152.0, 163.0]), st("funnel", "funnel", "ok", "data_end"), {}),   # limited but still deepening
          hades.Horizon("event", 3.0, r, np.array([0.0, 0.0, 120.0, 100.0]), st("funnel", "funnel", "data_end", "data_end"), {}),
          hades.Horizon("event", 4.0, r, np.array([0.0, 0.0, 70.0, 50.0]), st("funnel", "funnel", "data_end", "data_end"), {})]
    held = hades.hold_limited(hs[::-1])[::-1]                                    # any order in, same order out
    assert [h.t for h in held] == [1.0, 2.0, 3.0, 4.0]
    assert np.array_equal(held[1].z, hs[1].z) and held[1].info["held"] == 0   # deeper than before: kept
    assert np.array_equal(held[2].z, [0.0, 0.0, 152.0, 163.0]) and held[2].info["held"] == 2
    assert np.array_equal(held[3].z, [0.0, 0.0, 152.0, 163.0])               # stays at the deepest value found
    assert list(held[3].status) == list(hs[3].status) and np.array_equal(hs[3].z, [0.0, 0.0, 70.0, 50.0])
    ah = hades.Horizon("apparent", 3.0, r, r + 1.0, None, {})
    assert hades.hold_limited([ah])[0] is ah


def test_three_dimensions(collapse_bulk, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    times = [150.0, 1000.0]
    eh = hades.event_horizon(collapse_bulk, times, np.arange(0.0, 161.0, 20.0))
    ah = hades.apparent_horizon(collapse_bulk, times)
    ax = hades.plot_slice_3d(collapse_bulk, 1000.0, eh, ah, cut=90)
    assert ax.get_zlim()[0] > ax.get_zlim()[1] == 0                           # z = 0 on top
    import matplotlib.pyplot as plt
    own = plt.figure().add_subplot(1, 2, 2, projection="3d")                  # axes of the caller get the same limits
    assert hades.plot_slice_3d(collapse_bulk, 1000.0, eh, ah, ax=own, mesh=(13, 40)) is own and own.get_zlim() == ax.get_zlim()
    with pytest.raises(ValueError):
        hades.plot_slice_3d(collapse_bulk, 1000.0, eh, ah, ax=plt.figure().add_subplot(111))
    faces, colours = hades.plotting._surfaces_3d(collapse_bulk, eh[1], None, 160.0, 100.0, 0.0, -58.0, nphi=13, nring=40)
    assert faces.shape == (39 * 12, 4, 3) and colours.shape == (39 * 12, 4)
    rho = np.hypot(faces[:, :, 0], faces[:, :, 1])
    rb = float(collapse_bulk.boundary.r_EH(1000.0))
    assert rho.min() > 0.999 * rb and faces[:, :, 2].min() == 0               # an open tube standing on the boundary horizon
    both, _ = hades.plotting._surfaces_3d(collapse_bulk, eh[1], ah[1], 160.0, 100.0, 90.0, -58.0, nphi=13, nring=40)
    inner = both[: both.shape[0] - faces.shape[0]]                            # the apparent horizon inside the funnel
    assert inner.shape[0] > 0 and np.hypot(inner[:, :, 0], inner[:, :, 1]).min() < 1
    out = hades.movie_3d(tmp_path / "m3.gif", collapse_bulk, eh, ah, cut=90, dpi=40, hold=0)
    assert out.stat().st_size > 1000


def test_figures_and_movie(collapse_run, collapse_bulk, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    times = [500.0, 1000.0]
    eh = hades.event_horizon(collapse_bulk, times, np.arange(0.0, 161.0, 20.0))
    ah = hades.apparent_horizon(collapse_bulk, times)
    ax = hades.plot_slice(collapse_bulk, 500.0, eh, ah)
    assert ax.get_ylim()[0] > ax.get_ylim()[1] == 0               # z = 0 on the top edge
    assert ax.get_xlim()[0] == -ax.get_xlim()[1]                  # both sides of the axis
    assert ax.get_legend().get_window_extent().y1 < ax.get_window_extent().y0      # legend underneath the frame
    walls = [l for l in ax.lines if l.get_label() == "event horizon"][0].get_xdata()
    assert np.isnan(walls).sum() == 1 and np.nanmin(np.abs(walls)) > 10             # open funnel: two walls, nothing between
    half = hades.plot_slice(collapse_bulk, 500.0, eh, ah, mirror=False, legend=False, title=False)
    assert half.get_xlim()[0] == 0 and half.get_legend() is None
    r, z = hades.plotting.both_sides(np.array([0.0, 1.0, 2.0]), np.array([5.0, 6.0, 7.0]))
    assert list(r) == [-2, -1, 0, 1, 2] and list(z) == [7, 6, 5, 6, 7]              # closed curve: joined through r = 0
    hades.plot_boundary(collapse_run)
    for quantity in ("kretschmann", "sigma_tilde", "theta_tilde", "a_tilde"):       # the boundary checks of the paper
        ax = hades.plot_boundary(collapse_run, quantity=quantity, rmax=100)
        assert ax.get_xlim() == (0, 100) and ax.get_ylim() == (0, collapse_run.t[-1]) and len(ax.lines) == 3
        assert ax.collections[0].cmap(2.0)[:3] == (1.0, 1.0, 1.0)                   # white above the colour range
    assert hades.plot_boundary(collapse_run, quantity="sigma_tilde", vmax=25).collections[0].norm.vmax == 25
    with pytest.raises(ValueError):
        hades.plot_boundary(collapse_run, quantity="shear")
    out = hades.movie(tmp_path / "m.gif", collapse_bulk, eh, ah)
    assert out.stat().st_size > 1000
