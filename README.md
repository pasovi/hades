<p align="center"><img src="docs/logo.png" width="400" alt="HAdES"></p>

# HAdES

**Horizons in AdS from Evolving boundary Spacetimes.** Gravitational collapse of a conformal
fluid in an expanding universe, and the causal structure of its holographic bulk dual constructed
using the fluid/gravity correspondence. Given the amplitude and the width of the initial
overdensity, the package evolves the collapse on the boundary and finds the horizons of the bulk.

<p align="center">
  <img src="docs/horizons.gif" width="48%" alt="Event and apparent horizon of the bulk through the collapse">
  <img src="docs/horizons_3d_cut.gif" width="48%" alt="The event horizon as a surface, with the apparent horizon inside the funnel">
</p>

```
perturbation amplitude ──► collapse on the boundary ──► bulk metric ──► event horizon, apparent horizon,
   (width, amplitude)        (Misner–Sharp, FLRW)       (fluid/gravity)   trapped surfaces, figures, movies
```

HAdES is the code of the paper *Gravitational collapse at the boundary* ([arXiv:2612.39745](https://arxiv.org/abs/2612.39745)). The
default settings are those of its reference run.

## Features

- **Boundary collapse.** A spherical overdensity of an ideal radiation fluid (p = ε/3) in a flat
  expanding universe, evolved with the Misner–Sharp equations until a black hole forms or the
  perturbation disperses.
- **Bulk metric.** The dual five-dimensional geometry at leading (`"LO"`) or first (`"NLO"`)
  order in boundary gradients, with a measure of how well it solves the Einstein equations.
- **Boundary horizons.** Event horizon and marginally trapped spheres of the boundary black hole.
- **Bulk horizons.** Event horizon (shooting of null rays), apparent horizon and marginally
  trapped surfaces anchored on the boundary (relaxation).
- **Figures and movies** of the boundary and of the bulk, in two and three dimensions.

## Installation

```bash
pip install "hades-holo[plot] @ git+https://github.com/pasovi/hades.git"
```

or, to read or change the code:

```bash
git clone https://github.com/pasovi/hades.git
cd hades
pip install -e ".[plot]"
```

The module is `hades`; the distribution is called `hades-holo`. It needs Python ≥ 3.9, and `pip`
brings numpy, scipy, numba, h5py and, with `[plot]`, matplotlib. Movies in `.mp4` need
[ffmpeg](https://ffmpeg.org).

## Quick start

```python
import numpy as np
import hades

run  = hades.collapse(amp=1.0, rm=15)            # boundary: the reference run of the paper (12 min)
bulk = hades.BulkGeometry(run, order="NLO")      # bulk metric g(t, r, z)

b = bulk.boundary                                # the black hole on the boundary
print(b.t_EH, b.t_AH, b.r_AH)                    # 174.4  3438.5  40.3

eh = hades.event_horizon(bulk, t=2000)           # z_EH(r) on the slice t = 2000 (10 s on 8 cores)
ah = hades.apparent_horizon(bulk, t=2000)        # z_AH(r)
hades.plot_slice(bulk, 2000, eh, ah)
hades.plot_slice_3d(bulk, 2000, eh, ah, cut=100)
```

<p align="center">
  <img src="docs/slice_t2000.png" width="50%" alt="Bulk slice at t = 2000">
  <img src="docs/slice3d_t2000.png" width="42%" alt="The same slice in three dimensions">
</p>

The boundary is the top edge, z = 0, and z grows into the bulk. Above the boundary black hole
the event horizon (red) reaches the boundary and opens into a funnel, whose mouth is the event
horizon of the boundary black hole (black triangles). The apparent horizon (dashed) closes
inside the funnel.

`amp` is the amplitude in units of the reference amplitude of the paper, and `rm` the width in
units of the initial Hubble radius. `adaptive=True` runs the same collapse in 20 seconds with an
adaptive time step. [examples/quickstart.py](examples/quickstart.py) runs this chain and most
of the examples below; every function has a docstring (`help(hades.event_horizon)`).

## Examples

### Horizons through the collapse

```python
times = np.arange(43, 5700, 32.0)
ehs = hades.event_horizon(bulk, times)           # 9 s per slice
ahs = hades.apparent_horizon(bulk, times)
hades.save_horizons("event_horizons.h5", ehs)    # hades.load_horizons reads them back

hades.movie("horizons.mp4", bulk, ehs, ahs)                  # the first animation above
hades.movie_3d("horizons_3d.mp4", bulk, ehs, ahs, cut=100)   # the second one
```

[examples/movie.py](examples/movie.py) makes the animations of this page. Without the wedge the
3D movie shows the funnel alone:

<p align="center"><img src="docs/horizons_3d.gif" width="55%" alt="The event horizon through the collapse"></p>

### The boundary black hole

```python
b = bulk.boundary
b.t_EH, b.t_AH, b.r_AH          # when the event horizon and the first trapped sphere form, and where
b.r_EH(2000.0)                  # radius of the event horizon at a time
b.r_in(4000.0), b.r_out(4000.0) # the two marginally trapped spheres
```

### Curvature and gradients on the boundary

```python
hades.plot_boundary(run, quantity="kretschmann", rmax=100)   # curvature of the boundary metric, in units of ℓ_sp⁻⁴
hades.plot_boundary(run, quantity="sigma_tilde", rmax=100)   # shear of the fluid in units of the temperature, in per cent
```

<p align="center">
  <img src="docs/boundary_kretschmann.png" width="45%" alt="Kretschmann scalar of the boundary metric">
  <img src="docs/boundary_sigma.png" width="45%" alt="Shear of the fluid in units of the temperature">
</p>

These are the checks of the paper on the boundary solution: the curvature has to be small in
units of the cutoff length ℓ_sp, and the gradients of the fluid small in units of its
temperature. `quantity` can also be `"theta_tilde"` (expansion) or `"a_tilde"` (acceleration);
`vmax` (and `vmin` for the curvature) change the colour range. The solid curve is the event
horizon, the dashed one the apparent horizon and the dotted one the inner marginally trapped
surface; white is above the colour range. The same fields are in `run.derived` as arrays
over `(t, r)`.

Without `quantity`, `plot_boundary(run)` draws the energy density divided by its value at the
outer edge of the grid, on a logarithmic scale; `quantity="A"` draws the lapse.

### Trapped surfaces anchored on the boundary

```python
ah = hades.apparent_horizon(bulk, 4000, dr=0.02)
family = hades.anchored_horizon(bulk, 4000, np.arange(10, 150, 10), ah=ah)
hades.plot_slice(bulk, 4000, hades.event_horizon(bulk, 4000), ah, anchored=family)
```

<p align="center"><img src="docs/anchored_t4000.png" width="55%" alt="Anchored marginally trapped surfaces at t = 4000"></p>

### Accuracy of the bulk metric

```python
bulk.ricci_error(500, 40, 30)                     # +0.024 %: violation of the Einstein equations at (t, r, z)
bulk.with_order("LO").ricci_error(500, 40, 30)    # -3.06 % at leading order
bulk.ricci_squared_error(500, 40, 30)             # 0.047 %: the same for R_mn R^mn, which is 80 for a solution
```

<p align="center"><img src="docs/orders.png" width="70%" alt="Error of the Ricci scalar at leading and first order"></p>

### Other collapses

```python
run = hades.collapse(amp=0.95, rm=15)            # a smaller amplitude: the black hole forms later
run = hades.collapse(amp=1.0, rm=20)             # a wider perturbation: times and radii grow like rm²
run = hades.collapse(amp=0.5, rm=15)             # too small: run.outcome == "no_collapse"
run.save("run.h5"); run = hades.Run.load("run.h5")

# close to the threshold of black-hole formation (amp ≈ 0.85923 for rm = 15)
run = hades.collapse(amp=0.8592346191406249, rm=15, domain=160, Nr=10000, adaptive=True,
                     outer_bc="escriva", shock=3.0, tmax=8e4, save_dt=10)
```

For `rm=15` the perturbation collapses for `amp` between about 0.86 and 1.10 and disperses
below. Runs close to the threshold need the larger grid and the three options of the last
example: the adaptive time step, a vanishing pressure gradient at the outer edge of the grid
([arXiv:1907.13065](https://arxiv.org/abs/1907.13065)) and an artificial viscosity at steep fronts.

## Functions

| Function | Returns |
|---|---|
| `collapse(amp, rm, ...)` | a `Run`: the boundary evolution, with `run.outcome` equal to `"collapse"`, `"no_collapse"` or `"trapped"` (a black hole was forming at `tmax`) |
| `Run` | snapshots `t`, `r`, `R`, `U`, `M`, `eps`; `run.derived` (Γ, A, B, expansion, shear, `sigma_tilde`, `theta_tilde`, `a_tilde`, `kretschmann`); `save`, `load` |
| `BulkGeometry(run, order)` | the bulk metric: `metric(t, r, z)`, `ricci_error`, `ricci_squared_error`, `temperature`, `with_order("LO")`, and the boundary horizons as `bulk.boundary` |
| `BoundaryHorizons(run)` | `t_EH`, `t_AH`, `r_AH`, `r_EH(t)`, `r_in(t)`, `r_out(t)`, `inside(t, r)` |
| `event_horizon(bulk, t, r=None)` | a `Horizon`, z_EH(r) on the slice t; a list for a sequence of times |
| `apparent_horizon(bulk, t, dr=0.1)` | a `Horizon`, the marginally outer trapped surface that closes at r = 0 |
| `anchored_horizon(bulk, t, r_anchor)` | a `Horizon`, the marginally trapped surface anchored on the boundary at `r_anchor` |
| `null_ray(bulk, t0, r0, z0, rdot0)` | the outcome and the trajectory of one null geodesic |
| `plot_slice`, `plot_slice_3d`, `plot_boundary` | figures of a bulk slice and of the boundary |
| `movie`, `movie_3d`, `to_gif` | animations, one frame per slice |
| `save_horizons`, `load_horizons` | files of horizons |

A `Horizon` has `r`, `z`, `t`, `kind` and `status`, and can be called: `eh(100.0)`.

## Parameters of `collapse`

| Parameter | Description | Default |
|---|---|---|
| `amp` | amplitude, in units of the reference amplitude (the one with Γ_min = 0.3 on the initial slice) | 1.0 |
| `rm` | width of the perturbation, in initial Hubble radii | 15 |
| `domain` | outer radius of the grid, in initial Hubble radii | 80 (× `rm`/15) |
| `Nr` | number of grid intervals | 5000 |
| `tmax` | end of the run if the perturbation has not collapsed | 10⁴ (× (`rm`/15)²) |
| `save_dt`, `r_stride` | a snapshot every `save_dt` in t, on every `r_stride`-th grid point | 4.0, 2 |
| `adaptive` | `False`: fixed time step Δt = Δr/10. `True`: adaptive time step, needed on coarse grids | `False` |
| `outer_bc` | `"free"`: the outermost grid point is evolved. `"escriva"`: vanishing pressure gradient there | `"free"` |
| `shock` | strength of the artificial viscosity at steep fronts (3.0 in the near-critical run) | 0.0 |

## Units and conventions

- Lengths and times are in units of ℓ_sp. The initial Hubble radius is 2, so `rm=15` is a width
  of 30.
- The boundary metric is ds² = −A² dt² + B² dr² + R² dΩ², with r the comoving radius.
- The bulk coordinate is z = 1/ρ, with the boundary at z = 0. The temperature is T = ε^{1/4}/π,
  and the horizon of a homogeneous plasma is at z = ε^{−1/4}.
- A bulk point is outside the event horizon if a light ray from it reaches the boundary outside
  the boundary black hole.
- The event horizon needs the future of the boundary. Close to the end of the run some points
  cannot be decided and come out too shallow; they have `status == "data_end"` and are drawn
  dotted.

## Citing

If you use this code please cite the paper (reference to be added) and this repository.

## License

MIT, see [LICENSE](LICENSE).
