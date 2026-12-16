<p align="center"><img src="docs/logo.png" width="300" alt="HAdES"></p>

# HAdES

**Horizons in AdS from Evolving boundary Spacetimes.** Gravitational collapse of a conformal
fluid in an expanding universe, and the causal structure of its holographic bulk dual constructed using the fluid-gravity correspondence.
Given the boundary overdensity parameters, the numerical simulation and its dual bulk horizons are outputted.

<p align="center">
  <img src="docs/horizons.gif" width="48%" alt="Event and apparent horizon of the bulk through the collapse">
  <img src="docs/horizons_3d_cut.gif" width="48%" alt="The event horizon as a surface, with the apparent horizon inside the funnel">
</p>

A black hole forms on the boundary of anti-de Sitter space. What does the horizon look like in
the bulk? This package can be used to model the procedure:

```
perturbation amplitude ──► collapse on the boundary ──► bulk metric ──► event horizon, apparent horizon,
   (width, amplitude)        (Misner–Sharp, FLRW)       (fluid/gravity)   trapped surfaces, figures, movies
```

1. **Boundary.** A spherical overdensity of an ideal radiation fluid (conformal equation of state: p = ε/3) in a flat expanding
   universe is evolved with the Misner–Sharp equations until either a black hole forms from gravitational collapse or the
   perturbation disperses. A collapse takes about 12 minutes on a laptop with the fixed time step
   of the paper, and 20 seconds with `adaptive=True`.
2. **Bulk.** The boundary evolution is the data of a five-dimensional asymptotically locally AdS
   geometry, built with the fluid/gravity correspondence at leading (`"LO"`) or first (`"NLO"`)
   order in boundary gradients. For a boundary fluid that obeys the ideal-fluid equations, the highest consistent bulk order is first order, "NLO".
3. **Causal structure.** The bulk event horizon is found by shooting null rays, while the bulk apparent
   horizon and trapped surfaces anchored on the boundary are found by relaxation.

This is the Python counterpart of the code behind the paper *Gravitational collapse at the
boundary* (in preparation), and can be used to reproduce its results (see [Validation](#validation)).

## Install

From GitHub:

```bash
pip install "hades-holo[plot] @ git+https://github.com/pasovi/hades.git"
```

or from a copy of the repository, if you want to read or change the code:

```bash
git clone https://github.com/pasovi/hades.git
cd hades
pip install -e ".[plot]"
```

The module is called `hades` (`import hades`); the distribution is called `hades-holo`, because
the name `hades` on PyPI belongs to an unrelated package. It needs Python ≥ 3.9. `pip` brings numpy, scipy, numba and h5py, and with `[plot]` matplotlib.
Movies in `.mp4` and high-quality `.gif` need [ffmpeg](https://ffmpeg.org) on the path; without
it `.gif` still works. The numerical kernels are compiled by numba the first time each routine
is called in a session, which takes a few seconds.

To run the tests, from a copy of the repository (three minutes):

```bash
pip install pytest
pytest
```

## A first run

```python
import numpy as np
import hades

run  = hades.collapse(amp=1.0, rm=15)            # boundary: an overdensity 15 Hubble radii wide (12 min)
bulk = hades.BulkGeometry(run, order="NLO")      # bulk metric g(t, r, z)

b = bulk.boundary                             # the black hole on the boundary
print(b.t_EH, b.t_AH, b.r_AH)                 # 174.4  3438.5  40.3

eh = hades.event_horizon(bulk, t=2000)           # z_EH(r) on the slice t = 2000 (10 s on 8 cores)
ah = hades.apparent_horizon(bulk, t=2000)        # z_AH(r)
hades.plot_slice(bulk, 2000, eh, ah)
hades.plot_slice_3d(bulk, 2000, eh, ah, cut=100)
```

<p align="center">
  <img src="docs/slice_t2000.png" width="50%" alt="Bulk slice at t = 2000">
  <img src="docs/slice3d_t2000.png" width="42%" alt="The same slice in three dimensions">
</p>

The boundary is the top edge, z = 0, and z grows into the bulk. Far from the centre the horizon
is that of a homogeneous plasma. Above the boundary black hole the event horizon (red) reaches
the boundary and opens into a **funnel**, whose mouth is the event horizon of the boundary black
hole (black triangles; the black circle in 3D). The apparent horizon (dashed; grey in 3D) closes
inside the funnel. The 3D picture is the same curve revolved about the axis, with a wedge
removed to look inside.

[examples/quickstart.py](examples/quickstart.py) runs this chain and more in a quarter of an hour.

## What you can do

### Follow the horizons through the collapse

```python
times = np.arange(43, 5700, 32.0)
ehs = hades.event_horizon(bulk, times)           # 9 s per slice
ahs = hades.apparent_horizon(bulk, times)
hades.save_horizons("event_horizons.h5", ehs)    # hades.load_horizons reads them back

hades.movie("horizons.mp4", bulk, ehs, ahs)                  # the first animation above
hades.movie_3d("horizons_3d.mp4", bulk, ehs, ahs, cut=100)   # the second one
hades.to_gif("horizons.mp4", width=640)
```

A movie has one frame per slice: it is as smooth as the slices are many, and `fps` sets its
speed. [examples/movie.py](examples/movie.py) makes the animations of this page (one hour) and
keeps the slices, so that a movie can be drawn again with another speed or view in a few minutes.
Without the wedge the 3D movie shows the funnel alone:

<p align="center"><img src="docs/horizons_3d.gif" width="55%" alt="The event horizon through the collapse"></p>

### Look at the boundary black hole

```python
b = bulk.boundary
b.t_EH, b.t_AH, b.r_AH          # when the event horizon and the first trapped sphere form, and where
b.r_EH(2000.0)                  # radius of the event horizon at a time
b.r_in(4000.0), b.r_out(4000.0) # the two marginally trapped spheres
hades.plot_boundary(run, rmax=100)
```

<p align="center"><img src="docs/boundary.png" width="45%" alt="Boundary spacetime diagram"></p>

Energy density over comoving radius and time, with the event horizon (solid) and the apparent
horizon (dashed) of the boundary.

### Trapped surfaces anchored on the boundary

```python
ah = hades.apparent_horizon(bulk, 4000, dr=0.02)
family = hades.anchored_horizon(bulk, 4000, np.arange(10, 150, 10), ah=ah)
hades.plot_slice(bulk, 4000, hades.event_horizon(bulk, 4000), ah, anchored=family)
```

<p align="center"><img src="docs/anchored_t4000.png" width="55%" alt="Anchored marginally trapped surfaces at t = 4000"></p>

Marginally trapped surfaces that start on the boundary at a chosen radius and join the apparent
horizon. The grey bars on the top edge mark the trapped shell of the boundary black hole.

### Other collapses

```python
run = hades.collapse(amp=0.95, rm=15)            # a smaller amplitude: the black hole forms later
run = hades.collapse(amp=1.0, rm=20)             # a wider perturbation: times and radii grow like rm²
run = hades.collapse(amp=0.5, rm=15)             # too small: run.outcome == "no_collapse"
run.save("run.h5"); run = hades.Run.load("run.h5")

# close to the threshold of black-hole formation (amp = 0.85923 for rm = 15): 2 minutes
run = hades.collapse(amp=0.8592346191406249, rm=15, domain=160, Nr=10000, adaptive=True,
                     outer_bc="escriva", shock=3.0, tmax=8e4, save_dt=10)
```

`amp` is in units of the reference amplitude of the paper (the one for which the smallest value
of Γ on the initial slice is 0.3) and `rm` in initial Hubble radii. The perturbation collapses
for `amp` between about 0.86 and 1.10 (`hades.largest_amplitude(rm)`: above it the initial data
already contain a trapped region, and `collapse` raises an error) and disperses below. The grid
and the length of the run follow `rm`. `run.outcome` is `"collapse"`, `"no_collapse"`, or
`"trapped"` if a black hole was forming when the run reached `tmax`. With the fixed step the
first three runs above take ten minutes or more each; `adaptive=True` takes the step from the
solution and needs 36 times fewer steps for the reference collapse.

### Check the bulk metric

```python
bulk.ricci_error(500, 40, 30)                     # +0.024 %: violation of the Einstein equations at (t, r, z)
bulk.with_order("LO").ricci_error(500, 40, 30)    # -3.06 % at leading order
bulk.metric(500, 40, 30)                          # the metric components
```

<p align="center"><img src="docs/orders.png" width="70%" alt="Error of the Ricci scalar at leading and first order"></p>

The bulk metric is a gradient expansion, and `ricci_error` says how well it solves the Einstein
equations at each point (here on the slice t = 500).

### Single light rays

```python
outcome, t, r, z = hades.null_ray(bulk, t0=2000, r0=60, z0=100, rdot0=0.1)   # "escaped", "inside_bh", "deep", ...
```

## Reference

| | |
|---|---|
| `collapse(amp, rm, ...)` → `Run` | Misner–Sharp evolution with the fixed time step Δt = Δr/10 and the free outermost grid point of the paper. `adaptive=True` uses an adaptive time step (36 times fewer steps). `outer_bc="escriva"` sets the pressure gradient to zero at the outer edge of the grid (∂ᵣp = 0, Escrivà [arXiv:1907.13065](https://arxiv.org/abs/1907.13065)). `shock=3.0` adds dissipation at steep fronts, for near-critical runs. |
| `Run` | Snapshots `t`, `r`, `R`, `U`, `M`, `eps` and radial derivatives; `run.derived` (Γ, lapse A, B = R′/Γ, expansion, shear, acceleration); `run.outcome`; `save` / `load`; `Run.from_reference` reads the output of the Mathematica and Julia reference codes. |
| `BoundaryHorizons(run)` | `t_AH`, `r_AH`, `t_EH`, `r_EH(t)`, `r_in(t)`, `r_out(t)`, `inside(t, r)`; also available as `bulk.boundary`. |
| `BulkGeometry(run, order)` | `metric(t, r, z)`, `ricci_scalar`, `ricci_error`, `eps`, `temperature`, `z_planar`, `with_order("LO")`. |
| `event_horizon(bulk, t, r=None, restricted=True)` → `Horizon` | Shooting and bisection in z. A sequence of times gives a list. With the default radii (0, 2, …, r_max) the scan is refined down to a spacing of 0.25 where the horizon is steep. Given radii are kept as they are unless `refine=True`. `restricted=False` counts escape to anywhere on the boundary, which gives a horizon without funnel. |
| `apparent_horizon(bulk, t, dr=0.1)` → `Horizon` | Marginally outer trapped surface that closes at r = 0. |
| `anchored_horizon(bulk, t, r_anchor, side=+1)` → `Horizon` | Marginally trapped surface anchored on the boundary at `r_anchor`, joining the apparent horizon. |
| `null_ray(bulk, t0, r0, z0, rdot0)` | One null geodesic: outcome and trajectory. |
| `plot_slice(bulk, t, eh, ah, anchored, planar, mirror=True)` | Bulk slice with the horizons. `mirror=False` draws r > 0 only; `planar=True` adds the horizon depth of the local homogeneous plasma. |
| `plot_slice_3d(bulk, t, eh, ah, cut=0)` | The event horizon as a surface of revolution; `cut` removes a wedge and shows the apparent horizon inside. |
| `movie`, `movie_3d(path, bulk, eh, ah, fps=10, ...)` | Animations, one frame per event horizon of the list (`.mp4` or `.gif`). |
| `plot_boundary(run)` | Boundary spacetime diagram. |
| `save_horizons`, `load_horizons`, `hold_limited`, `to_gif` | Files of horizons; keeping the points limited by the end of the data from rising (below); movie to GIF. |

A `Horizon` has `r`, `z`, `t`, `kind`, `status`, `info` and can be called: `eh(100.0)`.
Every function has a docstring: `help(hades.event_horizon)`.

## Things to know

* **Units.** Lengths and times are in units of ℓ_sp, with the initial Hubble radius R_H0 = 2;
  the solver starts at t = 1, and `rm=15` is r_m = 30 in these units. The boundary metric is
  ds² = −A² dt² + B² dr² + R² dΩ², with r the comoving radius and t the proper time of the
  outermost observer. The bulk coordinate is z = 1/ρ, with the boundary at z = 0. The temperature
  is T = ε^{1/4}/π, so the horizon of a homogeneous plasma is at z = ε^{−1/4}.
* **Which event horizon.** A bulk point is outside the horizon if a light ray from it reaches the
  boundary *outside the boundary black hole*. This is what makes the funnel: inside the boundary
  event horizon the bulk horizon is on the boundary itself (`status == "funnel"`, z = 0).
* **The end of the run.** The data end when the boundary black hole collapses, so the horizons
  are those of the simulated region. The apparent horizon needs one slice only and can be
  followed almost to the end (to t ≈ 5700 of 5882 in the reference run). The event horizon
  needs the future: on slices close to the end, rays from just outside the true horizon run out
  of data before they reach the boundary, and the horizon found is too shallow (by 0.05 % at
  t = 5000, 0.5 % at 5200, 5 % at 5400 in the reference run, away from the black hole). Those
  points have `status == "data_end"` and are drawn dotted (pale in 3D). In movies they are held
  at the deepest value found so far (`hold_limited`), a lower bound of the true depth, instead of
  coming back up towards the boundary. The wall of the funnel is not affected.
* **The wall of the funnel.** The event horizon on the wall depends on the resolution of the
  search over ray directions (`dir_tol`). At first order the points checked are converged at
  the default; at leading order the lowest points of the wall are not, and are lower bounds.
  The wall is nearly vertical there, so the curve hardly changes.
* **Where the bulk metric holds.** It is accurate where boundary gradients are small compared
  with the temperature. Close to the collapse of the boundary black hole, inside it, the
  expansion breaks down; `ricci_error` shows where.
* **Scope.** Spherical symmetry, p = ε/3, flat FLRW background, the perturbation profile of the
  paper (δ ∝ r² e^{−r²/r_m²}). Other boundary solutions can be used by filling a `Run` with `R`,
  `U`, `M`, `eps` on a `(t, r)` grid.
* **Close to the threshold.** The closer the amplitude is to the threshold, the later the black
  hole forms and the more digits of `amp` matter: 0.8592346 and 0.8592346191406249 (the most
  finely tuned run of the paper) form their horizons 8 time units apart, at t ≈ 32900. Such
  runs need a larger grid (`domain`, with `Nr` in proportion), a later `tmax`, `adaptive=True`,
  `outer_bc="escriva"` and `shock=3.0`. The last one damps the outgoing front that steepens late
  in the evolution and does nothing where the solution is smooth.

## Validation

The reference is the run of the paper (r_m = 15 R_H0, reference amplitude, 5000 radial points)
and the bulk results obtained from it with the original Julia code.
[VALIDATION.md](VALIDATION.md) has the details.

| quantity | compared with | agreement |
|---|---|---|
| boundary run, fixed step (1.84 million steps) | Julia solver | identical to the last bit |
| | Mathematica run of the paper | 10⁻¹² at first; later a relabelling of time (7 × 10⁻⁴ at the end), after which the fields agree to 10⁻¹¹ |
| boundary horizons: t_AH, r_AH, t_EH(0), r_EH(end) | paper: 3439.26, 40.28, 174.37, 52.64 | 3439.26, 40.28, 174.36, 52.64 |
| Ricci scalar at first order, 4 maps | Julia | 10⁻⁹ percentage points (median) |
| apparent horizon, 13 slices × 1600 radii | Julia | 2 × 10⁻¹¹ |
| anchored trapped surfaces, t = 4000, 7 anchors | Julia | \|Δz\| ≤ 2 × 10⁻⁸ |
| event horizon, first order, 13 slices × 81 radii | Julia | same funnel at every point; 1051 of 1053 points within 3 × 10⁻⁴ (search tolerance 10⁻⁴), 2 wall points within 1.2 % |
| event horizon, leading order, 13 slices × 81 radii | Julia | same funnel at every point; 1030 of 1053 points within 10⁻³, 23 wall points differ by more |
| `adaptive=True` | all of the above | horizon times within 4 × 10⁻⁴, bulk horizons within 6 × 10⁻⁴ away from the wall |
| near-critical run of the paper (amp = 0.8592346191406249, `adaptive=True`, `outer_bc="escriva"`, `shock=3.0`) | Julia | t_AH 32895 (32895), end of the run 34368.42 (34368.45), boundary t_EH 29543.52 (29543.49); bulk apparent horizon at t = 31500 within 5 × 10⁻⁹ for r < 100 |

The rows above the last one are for the default outer condition, which leaves the outermost grid
point free as in the reference run of the paper. Round-off then seeds a numerical mode at the
outer edge that enters the normalisation of the lapse, so that the time labels run ahead of the
cosmic time of the far region (by 2 at t_AH, 12 at the end) and are reproducible between
implementations only to the accuracy quoted. `outer_bc="escriva"` sets the pressure gradient to
zero at the outer edge, which removes the mode: the solution is the same at equal cosmic time
(to 10⁻⁶ or better for r < 100), with t_AH = 3437.1 instead of 3439.3 and the end of the run at
5874 instead of 5886; t_EH and r_AH do not change.

## Layout

| module | content |
|---|---|
| `solver.py`, `api.py`, `run.py` | Misner–Sharp equations (fourth-order finite differences, RK4, fixed or adaptive step), `collapse`, the `Run` container |
| `boundary.py` | derived fields, boundary horizons |
| `bulk.py`, `_generated.py` | bulk metric, Ricci scalar |
| `geodesics.py` | compiled null geodesics |
| `event_horizon.py` | shooting search |
| `apparent_horizon.py` | apparent horizon, anchored surfaces |
| `horizon.py`, `plotting.py` | the `Horizon` container; figures and movies |

`_generated.py` (metric derivatives, Ricci scalar, expansion of the outgoing null normal) is
written by `tools/generate_symbolic.py` from the metric ansatz with sympy; sympy is not needed
to use the package. `tests/` holds the unit tests, `validation/` the scripts and the record of
the comparison with the reference results, `docs/` the figures and the logo of this page and the scripts
that make them.

## Citing

If you use this code please cite the paper (reference to be added) and this repository.

## Licence

MIT, see [LICENSE](LICENSE).
