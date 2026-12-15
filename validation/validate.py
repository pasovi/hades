"""Compare hades with the reference results of the paper (r_m = 15 R_H0, amplitude A_0).

    python validation/validate.py RUN.h5 [--repo DIR] [--parts solver,boundary,bulk,pipeline,adaptive]

RUN.h5 is the fixed-step run written by validation/run_reference.py.  DIR is the research
repository holding the reference data (default: the parent folder of the package):

    15RH0/FIXED amp = 0.000843169/data.h5              boundary run of the paper (Mathematica)
    15RH0/FIXED amp = 0.000843169/collapse_nlo_fields.h5   its boundary event horizon
    misner_sharp/runs/rm15_scan/amp_8.431691e-04.h5    the same run with the Julia solver
    collapse_nlo/results_FIXED/*.h5                    bulk horizons and Ricci maps (Julia)

Parts
    solver    the Python run against the Julia run (same algorithm) and the Mathematica run
    boundary  boundary apparent and event horizon
    bulk      the bulk routines on the boundary data the Julia results were computed from
    pipeline  the bulk routines on the Python run (collapse and bulk both from this package)
    adaptive  the adaptive-step run (the default of hades.collapse)
    controls  the points on the wall of the funnel: boundary horizon curve and search resolution
"""
import argparse
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

import hades

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
ap.add_argument("--parts", default="solver,boundary,bulk,controls,pipeline,adaptive")
args = ap.parse_args()
parts = args.parts.split(",")
root = Path(args.repo)
MMA = root / "15RH0" / "FIXED amp = 0.000843169" / "data.h5"
FIELDS_H5 = root / "15RH0" / "FIXED amp = 0.000843169" / "collapse_nlo_fields.h5"
JULIA_RUN = root / "misner_sharp" / "runs" / "rm15_scan" / "amp_8.431691e-04.h5"
RES = root / "collapse_nlo" / "results_FIXED"
SRC = dict(R="ER", U="EU", M="EM", eps="Eeps")
T0 = time.time()


def head(s):
    print("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100, flush=True)


def rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def boundary_table(name, run):
    b = hades.BoundaryHorizons(run)
    print("%-28s t_AH = %9.3f   r_AH = %7.3f   t_EH(0) = %8.3f   r_EH(end) = %7.3f   last slice %9.3f"
          % (name, b.t_AH, b.r_AH, b.t_EH, b.eh_r[-1], run.t[-1]), flush=True)
    return b


def eh_compare(bulk, file, times=None, restricted=True, per_slice_r=False):
    """Event horizons of `bulk` against a Julia result file; returns the worst differences."""
    worst = dict(all=0.0, away=0.0, status=0, points=0, seconds=0.0)
    with h5py.File(file, "r") as f:
        keys = sorted((k for k in f if k.startswith("t")), key=lambda k: float(k[1:]))
        for key in keys:
            t = float(key[1:])
            if times is not None and t not in times:
                continue
            r = f[key]["r"][()] if per_slice_r else f["r"][()]
            zj = f[key]["z"][()]; sj = f[key]["status"][()]
            t0 = time.time()
            eh = hades.event_horizon(bulk, t, r, restricted=restricted)
            dt = time.time() - t0
            both = (eh.z > 0) & np.isfinite(eh.z) & (zj > 0) & np.isfinite(zj)
            mism = int(np.sum((eh.z > 0) != (zj > 0)))
            d = np.abs(eh.z[both] - zj[both]) / zj[both]
            # the two points next to the funnel depend on the boundary event horizon, which the
            # reference takes from a Mathematica interpolant and this package recomputes
            wall = np.zeros(r.size, bool)
            if (zj == 0).any() and (zj > 0).any():
                k = int(np.argmax(zj > 0)); wall[k:k + 2] = True
            away = np.abs(eh.z[both & ~wall] - zj[both & ~wall]) / zj[both & ~wall]
            edge_j = r[np.argmax(zj > 0)] if (zj == 0).any() else np.nan
            edge_p = eh.funnel_edge if eh.funnel_edge is not None else np.nan
            kmax = np.flatnonzero(both)[int(np.argmax(d))] if d.size else 0
            big = np.flatnonzero(both)[d > 1e-3]
            print("  t = %6g   funnel edge %5.1f (ref %5.1f)   status mismatches %d   max rel diff %.1e (r = %g: %.4f, ref %.4f)   "
                  "differ by more than 1e-3 at r = %s   [%d rays, %.1f s]"
                  % (t, edge_p, edge_j, mism, d.max() if d.size else 0.0, r[kmax], eh.z[kmax], zj[kmax],
                     ", ".join("%g" % x for x in r[big]) or "none", eh.info["rays"], dt), flush=True)
            worst["big"] = worst.get("big", 0) + big.size
            worst["rest"] = max(worst.get("rest", 0.0), float(d[d <= 1e-3].max()) if (d <= 1e-3).any() else 0.0)
            worst["all"] = max(worst["all"], d.max() if d.size else 0.0)
            worst["away"] = max(worst["away"], away.max() if away.size else 0.0)
            worst["status"] += mism; worst["points"] += r.size; worst["seconds"] += dt
    print("  -> %d points: %d status mismatches; %d points differ by more than 1e-3 (max %.1e), the others by at most %.1e;  %.0f s"
          % (worst["points"], worst["status"], worst.get("big", 0), worst["all"], worst.get("rest", 0.0), worst["seconds"]), flush=True)
    return worst


def ah_compare(bulk, times=None):
    worst = 0.0
    with h5py.File(RES / "AH_nlo1.h5", "r") as f:
        r = f["r"][()]
        for key in sorted((k for k in f if k.startswith("t")), key=lambda k: float(k[1:])):
            t = float(key[1:])
            if times is not None and t not in times:
                continue
            ah = hades.apparent_horizon(bulk, t, dr=0.1)
            same = ah.r.size == r.size and np.allclose(ah.r, r)
            z = ah.z if same else np.interp(r, ah.r, ah.z)
            d = rel(z, f[key]["z"][()])
            worst = max(worst, d)
            print("  t = %6g   converged %s   z_AH(0) = %.6f   max rel diff %.1e%s"
                  % (t, ah.info["converged"], ah.z[0], d, "" if same else "  (interpolated)"), flush=True)
    print("  -> max rel diff %.1e" % worst, flush=True)
    return worst


def family_compare(bulk, anchors):
    with h5py.File(RES / "funnel_family_t4000.h5", "r") as f:
        t = float(f.attrs["t"])
        ah = hades.apparent_horizon(bulk, t, dr=0.02)
        rj, zj = f["deepAH/r"][()], f["deepAH/z"][()]
        same = ah.r.size == rj.size and np.allclose(ah.r, rj)
        print("  apparent horizon (dr = 0.02): max rel diff %.1e" % rel(ah.z if same else np.interp(rj, ah.r, ah.z), zj))
        b = bulk.boundary
        print("  boundary horizons at t = %g: trapped shell [%.3f, %.3f] (ref [%.3f, %.3f]),  r_EH = %.3f (ref %.3f)"
              % (t, b.r_in(t), b.r_out(t), *f["boundary/r_AH"][()], b.r_EH(t), f["boundary/r_EH"][()]))
        for a in anchors:
            g = f["ra_%07.3f" % a]
            a = float(g.attrs["anchor"])                       # the name of the group is rounded
            s = hades.anchored_horizon(bulk, t, a, ah=ah)
            r, z = g["r"][()], g["z"][()]
            same = s.r.size == r.size and np.allclose(s.r, r)
            lo, hi = max(r[0], s.r[0]), min(r[-1], s.r[-1])
            k = (r >= lo) & (r <= hi)
            zz = s.z if same else np.interp(r[k], s.r, s.z)
            d = np.abs(zz - (z if same else z[k])).max()
            print("  anchor %7.3f   converged %s   slope/B = %.6f   points %d (ref %d)   max |dz| = %.1e%s   (z up to %.1f)"
                  % (a, s.info["converged"], s.info["slope"] / s.info["B"], s.r.size, r.size, d, "" if same else " (interpolated)", z.max()), flush=True)


def ricci_compare(bulk, stride=10):
    """Delta_R maps (per cent) against the Julia ones, outside the horizon of the local black brane."""
    with h5py.File(RES / "ricci_maps_hires.h5", "r") as f:
        r = f["r"][()][::stride]; z = f["z"][()][::stride]
        for key in sorted((k for k in f if k.startswith("t")), key=lambda k: float(k[1:])):
            t = float(key[1:])
            ref = f[key]["R"][()][::stride, ::stride]                  # (r, z)
            zh = f[key]["zh"][()][::stride]
            mine = bulk.ricci_error(t, r[:, None], z[None, :])
            out = z[None, :] < zh[:, None]
            d = np.where(out, np.abs(mine - ref), 0.0)
            print("  t = %6g   max |Delta_R| = %.4f %% (ref %.4f %%)   |difference| in percentage points: median %.1e,"
                  " max %.1e for r >= 2, max %.1e in the first cell (r = %.2f)"
                  % (t, np.abs(mine[out]).max(), np.abs(ref[out]).max(), np.median(d[out]), d[r >= 2].max(), d[r < 2].max(), r[0]), flush=True)


# ----------------------------------------------------------------------------------------------
run = hades.Run.load(args.run)
print("Python run:", run, " steps:", run.summary.get("nsteps"), " wall: %.0f s" % run.summary.get("wall", np.nan))

if "solver" in parts:
    head("SOLVER 1: Python fixed-step run against the Julia run (same algorithm, same amplitude)")
    with h5py.File(args.run, "r") as f, h5py.File(JULIA_RUN, "r") as g:
        tj = g["Et"][()]
        print("snapshots: %d (Julia %d);  max |t - t_Julia| = %.1e;  steps %d (Julia %d);  t_end %.10f (Julia %.10f)"
              % (run.t.size, tj.size, np.abs(run.t - tj).max() if run.t.size == tj.size else np.nan,
                 run.summary["nsteps"], g["summary/nsteps"][()], run.summary["t_end"], g["summary/t_end"][()]))
        stride = int(round(run.dr / (g["xgrid"][1] - g["xgrid"][0])))
        worst = {k: 0.0 for k in SRC}
        for i in range(0, run.t.size, 400):
            for k, src in SRC.items():
                worst[k] = max(worst[k], float(np.abs(f[k][i:i + 400] - g[src][i:i + 400, ::stride]).max()))
        print("max |difference| over all %d snapshots and all radii:  " % run.t.size + "   ".join("%s %.1e" % kv for kv in worst.items()))
        print("final state (full grid):  " + "   ".join("%s %.1e" % (k, np.abs(run.final[k] - g["final"][k][()]).max()) for k in ("R", "U", "M", "eps")))

    head("SOLVER 2: Python fixed-step run against the Mathematica run of the paper")
    print("The codes agree to round-off at first; round-off then seeds the secular mode of the outer boundary,\n"
          "which shifts the time labels of the whole slice through the normalisation A(r_max) = 1.  `shift` is the\n"
          "change of label that maps one run onto the other (from the areal radius of the shell r = 80) and\n"
          "`after shift` the remaining difference.  Relative differences for r <= 100.")
    with h5py.File(MMA, "r") as g:
        rec = g["Dataset1"][()]
    tm = np.asarray(rec["Et"]); xm = np.asarray(rec["xgrid"])
    stride = int(round(run.dr / (xm[1] - xm[0])))
    inner = run.r <= 100.0; inner[0] = False
    i80 = int(np.argmin(np.abs(run.r - 80.0)))
    print("last snapshot: Python %.3f, Mathematica %.3f" % (run.t[-1], tm[-1]))
    print("      t      same label: eps        R         shift dt     dt/t      after shift: eps        R")
    for tt in (2, 10, 45, 100, 500, 1000, 2000, 3000, 3439, 4000, 5000, 5500, 5800):
        k = int(np.argmin(np.abs(tm - tt))); j = int(np.argmin(np.abs(run.t - tm[k])))
        ref = {n: np.asarray(rec[s][k])[::stride] for n, s in SRC.items()}
        same = [rel(getattr(run, n)[j][inner], ref[n][inner]) for n in ("eps", "R")]
        lo, hi = max(j - 8, 0), min(j + 9, run.t.size)
        tw = run.t[lo:hi]
        cs = CubicSpline(tw, run.R[lo:hi, i80])
        ts = brentq(lambda x: cs(x) - ref["R"][i80], tw[0], tw[-1], xtol=1e-13, rtol=1e-15)
        after = [rel(CubicSpline(tw, getattr(run, n)[lo:hi], axis=0)(ts)[inner], ref[n][inner]) for n in ("eps", "R")]
        print("  %8.2f          %.1e   %.1e    %+9.2e  %+8.1e           %.1e   %.1e"
              % (tm[k], same[0], same[1], ts - tm[k], (ts - tm[k]) / tm[k], after[0], after[1]), flush=True)
    del rec

ref_run = None
if "boundary" in parts or "bulk" in parts or "controls" in parts:
    ref_run = hades.Run.from_reference(MMA, r_stride=2)

if "boundary" in parts:
    head("BOUNDARY: apparent and event horizon of the boundary black hole")
    print("%-28s t_AH = %9s   r_AH = %7s   t_EH(0) = %8s   r_EH(end) = %7s" % ("paper / Julia notebooks", "3439.26", "40.28", "174.37", "52.64"))
    b_ref = boundary_table("hades, paper's data", ref_run)
    b_py = boundary_table("hades, Python run", run)
    with h5py.File(FIELDS_H5, "r") as f:
        rr, te = f["boundary_EH/r"][()], f["boundary_EH/tEH"][()]
    print("boundary event horizon t_EH(r) against the Mathematica curve (solEH):")
    print("      r      Mathematica   hades on the paper's data          hades on the Python run")
    for r0 in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0):
        print("  %6.1f   %10.3f   %10.3f (%+.3f)                %10.3f (%+.3f)"
              % (r0, np.interp(r0, rr, te), np.interp(r0, b_ref.eh_r, b_ref.eh_t), np.interp(r0, b_ref.eh_r, b_ref.eh_t) - np.interp(r0, rr, te),
                 np.interp(r0, b_py.eh_r, b_py.eh_t), np.interp(r0, b_py.eh_r, b_py.eh_t) - np.interp(r0, rr, te)))

if "bulk" in parts:
    head("BULK on the boundary data of the paper (the data the Julia results were computed from)")
    t0 = time.time()
    bulk = hades.BulkGeometry(ref_run)
    lo = bulk.with_order("LO")
    print("BulkGeometry built in %.0f s" % (time.time() - t0))
    print("\nRicci scalar, first order, outside the horizon of the local brane (Julia: ricci_maps_hires.h5, every 10th point of the 801 x 601 maps)")
    ricci_compare(bulk)
    print("  Delta_R at (t, r, z) = (500, 40, 30): LO %.3f %%, NLO %.4f %%   (Julia: -3.1 %%, +0.02 %%)"
          % (lo.ricci_error(500.0, 40.0, 30.0), bulk.ricci_error(500.0, 40.0, 30.0)))
    print("\nEvent horizon, first order, 13 slices x 81 radii (Julia: EH_nlo1.h5)")
    eh_compare(bulk, RES / "EH_nlo1.h5")
    print("\nEvent horizon, leading order (Julia: EH_nlo0.h5)")
    eh_compare(lo, RES / "EH_nlo0.h5")
    print("\nEvent horizon without the restriction to the exterior of the boundary black hole (Julia: EH_nlo1_unrestricted.h5)")
    eh_compare(bulk, RES / "EH_nlo1_unrestricted.h5", times=(250.0, 2000.0), restricted=False, per_slice_r=True)
    print("\nApparent horizon, first order, 13 slices x 1600 radii (Julia: AH_nlo1.h5)")
    ah_compare(bulk)
    print("\nBoundary-anchored marginally trapped surfaces at t = 4000 (Julia: funnel_family_t4000.h5)")
    family_compare(bulk, (2.5, 20.0, 40.0, 47.122, 60.0, 100.0, 145.0))
    del bulk, lo

if "controls" in parts:
    from hades.event_horizon import horizon_z
    head("CONTROLS: the points on the wall of the funnel")
    print("(a) Event horizon with the boundary event horizon of the reference (Mathematica curve) in place of the\n"
          "    one recomputed by this package.")
    bulk = hades.BulkGeometry(ref_run)
    with h5py.File(FIELDS_H5, "r") as f:
        bulk.boundary.eh_r, bulk.boundary.eh_t = f["boundary_EH/r"][()], f["boundary_EH/tEH"][()]
    print("  first order:")
    eh_compare(bulk, RES / "EH_nlo1.h5", times=(200.0, 500.0, 2000.0))
    print("\n(b) Dependence on the resolution of the search over directions (same boundary event horizon as the\n"
          "    reference).  The Julia numbers are the output of validation/julia_dir_tol.jl.")
    julia = {(0, 175.0, 0.0): (2.49227, 3.17095, 4.26820), (0, 150.0, 0.0): (22.09235, 22.50607, 22.67899),
             (0, 500.0, 18.0): (4.50951, 5.04189, 6.13116), (0, 2000.0, 44.0): (77.19656, 77.19656, 77.19656),
             (1, 2000.0, 44.0): (77.22027, 77.23804, 77.23804), (1, 500.0, 18.0): (0.29177, 0.29177, 0.29177),
             (1, 2000.0, 100.0): (108.26794, 108.26794, 108.26794)}
    print("    order      t      r      dir_tol = 1e-4, 1e-5, 1e-6:  hades                             Julia")
    for (nlo, t, r0), zj in julia.items():
        b = bulk if nlo else bulk.with_order("LO")
        zp = [horizon_z(b, t, r0, dir_tol=d)[0] for d in (1e-4, 1e-5, 1e-6)]
        print("    %-5s %6g  %5g      %10.5f %10.5f %10.5f       %10.5f %10.5f %10.5f" % ("NLO" if nlo else "LO", t, r0, *zp, *zj), flush=True)
    del bulk
del ref_run

if "pipeline" in parts:
    head("PIPELINE: collapse and bulk both from this package (Python fixed-step run)")
    bulk = hades.BulkGeometry(run)
    print("Delta_R at (500, 40, 30): LO %.3f %%, NLO %.4f %%   (Julia: -3.1 %%, +0.02 %%)"
          % (bulk.with_order("LO").ricci_error(500.0, 40.0, 30.0), bulk.ricci_error(500.0, 40.0, 30.0)))
    print("\nEvent horizon, first order (Julia: EH_nlo1.h5)")
    eh_compare(bulk, RES / "EH_nlo1.h5", times=(100.0, 500.0, 2000.0, 3000.0))
    print("\nEvent horizon, leading order (Julia: EH_nlo0.h5)")
    eh_compare(bulk.with_order("LO"), RES / "EH_nlo0.h5", times=(500.0, 2000.0))
    print("\nApparent horizon (Julia: AH_nlo1.h5)")
    ah_compare(bulk, times=(100.0, 500.0, 2000.0, 3000.0))
    print("\nBoundary-anchored surfaces at t = 4000 (Julia: funnel_family_t4000.h5)")
    family_compare(bulk, (20.0, 47.122, 100.0))
    del bulk

if "adaptive" in parts:
    head("ADAPTIVE: the adaptive step of hades.collapse (free outer point, as in the paper) against the same references")
    t0 = time.time()
    ad = hades.collapse(amp=1.0, rm=15, outer_bc="free")
    print(ad, " steps: %d, %.0f s (fixed step: %d steps, %.0f s)" % (ad.summary["nsteps"], time.time() - t0, run.summary["nsteps"], run.summary["wall"]))
    print("%-28s t_AH = %9s   r_AH = %7s   t_EH(0) = %8s   r_EH(end) = %7s" % ("paper / Julia notebooks", "3439.26", "40.28", "174.37", "52.64"))
    boundary_table("hades, adaptive run", ad)
    bulk = hades.BulkGeometry(ad)
    print("\nEvent horizon, first order (Julia: EH_nlo1.h5)")
    eh_compare(bulk, RES / "EH_nlo1.h5", times=(500.0, 2000.0))
    print("\nApparent horizon (Julia: AH_nlo1.h5)")
    ah_compare(bulk, times=(500.0, 2000.0))

print("\ntotal %.0f s" % (time.time() - T0))
