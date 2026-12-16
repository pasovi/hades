"""Top-level entry point for the boundary simulation."""
from . import solver
from .run import Run

#: density contrast of the reference run of the paper: r_m = 15 R_H0, min Gamma(t0) = 0.3
REFERENCE_DELTA_RM15 = 8.4316906642913818e-4


def reference_delta(rm=15.0, gamma_min=0.3, domain=80.0, Nr=5000):
    """Peak density contrast A_0 of the initial data whose minimum of Gamma is `gamma_min`
    (rm and domain in units of the initial Hubble radius)."""
    if (rm, gamma_min, domain, Nr) == (15.0, 0.3, 80.0, 5000):
        return REFERENCE_DELTA_RM15            # the exact value used for the paper
    return solver.reference_amplitude(rm / solver.H0, gamma_min, Nr, domain)


def _unit_amplitude(rm, gamma_min):
    """A_0(rm), the unit of `amp`: always that of the standard grid (5000 intervals on 80 R_H0 for
    rm = 15, in proportion to rm), so that `amp` means the same on any grid."""
    return reference_delta(float(rm), gamma_min, 80.0 * float(rm) / 15.0, 5000)


def largest_amplitude(rm=15.0, gamma_min=0.3, domain=None, Nr=5000):
    """Largest `amp` of `collapse` for the width rm: above it Gamma^2 < 0 somewhere on the initial
    slice, that is, the initial data already contain a trapped region."""
    domain = 80.0 * rm / 15.0 if domain is None else domain
    top = solver.reference_amplitude(rm / solver.H0, 1e-4, Nr, domain)
    return top / _unit_amplitude(rm, gamma_min)


def collapse(amp=1.0, rm=15.0, *, delta=None, gamma_min=0.3, domain=None, Nr=5000, adaptive=False,
             outer_bc="free", tmax=None, save_dt=4.0, r_stride=2, verbose=False, **options):
    """Simulate the collapse of a spherical overdensity of radiation fluid in an FLRW universe.

    Parameters
    ----------
    amp : amplitude of the perturbation in units of A_0(rm), the amplitude at which the initial
        data has min Gamma = `gamma_min` (on the standard grid, whatever `domain` and `Nr`).
        For rm = 15 the threshold of black-hole formation is amp = 0.85923, and the largest
        amplitude with regular initial data is amp = 1.10 (`largest_amplitude`); beyond it a
        ValueError is raised.  Close to the threshold the run depends on the amplitude to many
        digits and needs a larger grid, a later `tmax`, `adaptive=True`, `outer_bc="escriva"`
        and `shock` (see below and the README).
    rm : width of the perturbation in units of the initial Hubble radius R_H0.
    delta : peak relative density contrast; overrides `amp` when given.
    domain : outer radius of the grid in units of R_H0 (default: 80 for rm = 15, in proportion
        to rm for other widths);  Nr : number of grid intervals.
    adaptive : False (default) uses the fixed step dr/10 of the paper.  True takes the step
        from the local light-crossing time and from the rate of change of the solution, 36 times
        fewer steps for the reference run.  The fixed step is too long for coarse grids (for
        rm = 15, fewer than about 2000 intervals: the run ends at the first step with outcome
        "nan"); use True there.
    outer_bc : the condition at the outer edge of the grid.  The default, "free", leaves the
        outermost point free, as in the paper; with the fixed step it reproduces the reference
        run of the paper to round-off.  The time labels of that run are ahead of the cosmic
        time of the far region by up to 0.2 %.  "escriva" sets the pressure gradient to zero
        there (Escriva, arXiv:1907.13065), which keeps the edge on the FLRW solution, so that
        t is the cosmic time of the far region.
    tmax : stop here if the lapse has not collapsed (default: 10^4 for rm = 15, in proportion
        to rm^2, the scaling of the collapse time, for other widths).
    save_dt, r_stride : snapshots are stored every `save_dt` in t on every `r_stride`-th point.
    options : passed to `hades.solver.evolve` (diss, dt_fac, control_tol, eta, kappa,
        shock, shock_s0, diag_dt, save_lapse, stop_dispersed, max_wall, init).  `shock=3.0`
        adds dissipation where the solution develops steep fronts (none where it is smooth);
        near-critical runs need it for the outgoing front that forms late in the evolution.

    Returns
    -------
    Run, with `run.outcome` one of

        "collapse"     the run reached the collapse of the lapse at the centre;
        "trapped"      a trapped region formed (a black hole is forming) but the run stopped at
                       tmax before the end: increase tmax to follow it;
        "no_collapse"  tmax was reached without a trapped region: the perturbation dispersed.
    """
    domain = 80.0 * rm / 15.0 if domain is None else domain
    tmax = 1e4 * (rm / 15.0) ** 2 if tmax is None else tmax
    if delta is None:
        delta = amp * _unit_amplitude(rm, gamma_min)
    if not solver.min_gamma(delta, rm / solver.H0, Nr, domain) > 0:
        raise ValueError("the amplitude is too large: Gamma^2 < 0 on the initial slice (the initial data already contain a "
                         "trapped region); the largest amplitude for rm = %g is amp = %.4g" % (rm, largest_amplitude(rm, gamma_min, domain, Nr)))
    out = solver.evolve(delta, rm=rm / solver.H0, NH=domain, Nr=Nr, adaptive=adaptive, outer_bc=outer_bc,
                        tmax=tmax, save_dt=save_dt, r_stride=r_stride, verbose=verbose, **options)
    run = Run.from_solver(out)
    if run.summary.get("outcome") == "no_collapse" and run.summary.get("t_AH", float("nan")) == run.summary.get("t_AH"):
        run.summary["outcome"] = "trapped"
    run.params.update(rm_hubble=float(rm), gamma_min=float(gamma_min))
    return run
