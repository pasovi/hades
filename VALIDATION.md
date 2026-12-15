# Validation against the reference results

Date: 2026-12-07. Machine: Apple M3, 8 threads. Full output: [validation/validation_output.txt](validation/validation_output.txt).

The reference is the collapse presented in the paper: width r_m = 15 R_H0, amplitude
A_0 = 8.4316906642913818 × 10⁻⁴ (min Γ = 0.3 on the initial slice), 5000 radial points on
r ∈ [0, 160], fixed step dt = 0.0032. It exists in three implementations:

| | code | file in the research repository |
|---|---|---|
| M | Mathematica notebook (the run used for the paper) | `15RH0/FIXED amp = 0.000843169/data.h5` |
| J | Julia solver `MisnerSharp.jl` | `misner_sharp/runs/rm15_scan/amp_8.431691e-04.h5` |
| P | this package, `collapse(amp=1, rm=15, adaptive=False, outer_bc="free")` | written by `validation/run_reference.py` (12 minutes) |

The bulk results of the paper (event horizons at leading and first order, apparent horizons,
anchored surfaces, Ricci maps: `collapse_nlo/results_FIXED/*.h5`) were computed with the Julia
code from the boundary data M.

All three leave the outermost grid point free. Since 2026-12-14 the package sets the pressure
gradient to zero there by default (section 6); sections 1 to 5 use `outer_bc="free"`, the
setting of the paper.

To repeat:

```bash
python validation/run_reference.py run_fixed.h5      # 12 min
python validation/validate.py run_fixed.h5 --repo DIR     # 5 min
```

The second command needs the reference data of the paper (the files in the table above and the
bulk results below), which are not part of this package: `DIR` is the folder that holds them.
The tests (`pytest`) need nothing but the package; they compare with a small set of reference
slices stored in `tests/data`.

## 1. Boundary solver

**P against J: identical.** Same number of steps (1 837 733), same final time
(5881.7456001593), and zero difference in R, U, M, ε over all 5891 snapshots and in the final
state on the full grid.

**P against M: equal up to a relabelling of time.** The two runs agree to 10⁻¹² after the first
312 steps. Round-off then seeds a slowly growing numerical mode at the free outer edge of the grid,
and because the lapse is normalised there (A(r_max) = 1) the mode shifts the time label of the
whole slice. Comparing slices with the same label shows a growing difference; comparing each slice
of M with the slice of P that has the same areal radius at r = 80 shows none (relative differences
for r ≤ 100):

| t | same label: ε | R | shift δt | δt/t | after the shift: ε | R |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 × 10⁻¹² | 8 × 10⁻¹³ | 3 × 10⁻¹² | 2 × 10⁻¹² | 2 × 10⁻¹² | 2 × 10⁻¹⁴ |
| 100 | 2 × 10⁻⁷ | 4 × 10⁻⁸ | −8 × 10⁻⁶ | −8 × 10⁻⁸ | 9 × 10⁻¹³ | 1 × 10⁻¹³ |
| 1000 | 3 × 10⁻⁵ | 7 × 10⁻⁶ | −0.015 | −1.5 × 10⁻⁵ | 4 × 10⁻¹² | 1 × 10⁻¹² |
| 2000 | 1.4 × 10⁻⁴ | 3 × 10⁻⁵ | −0.14 | −6.9 × 10⁻⁵ | 4 × 10⁻¹¹ | 1 × 10⁻¹¹ |
| 3000 | 5 × 10⁻⁴ | 1.3 × 10⁻⁴ | −0.51 | −1.7 × 10⁻⁴ | 4 × 10⁻¹¹ | 9 × 10⁻¹² |
| 4000 | 2 × 10⁻³ | 6 × 10⁻⁴ | −1.27 | −3.2 × 10⁻⁴ | 6 × 10⁻¹⁰ | 3 × 10⁻¹² |
| 5000 | 1.1 × 10⁻² | 3 × 10⁻³ | −2.59 | −5.2 × 10⁻⁴ | 1 × 10⁻⁶ | 2 × 10⁻⁸ |
| 5800 | 0.21 | 0.05 | −4.15 | −7.2 × 10⁻⁴ | 9 × 10⁻⁶ | 3 × 10⁻⁷ |

The run M ends at t = 5885.57 and P and J at t = 5881.75. This is the reproducibility of the
time labels of the fixed-step run between implementations, and it is the same sensitivity that a
change of one unit in the last place of the initial data produces
(`misner_sharp/validation/roundoff_sensitivity.txt`). The residual that appears after the shift
for t ≥ 5000 was not analysed further; close to the end it is of the size of the error of the
cubic interpolation in time used to apply the shift.

**Adaptive step** (`adaptive=True`, the default of `collapse`): 51 255 steps instead of
1 837 733, 20 s instead of 12 minutes. Its last snapshot is at t = 5877.

## 2. Boundary horizons

| | t_AH | r_AH | t_EH(0) | r_EH(end) |
|---|---:|---:|---:|---:|
| paper | 3439.26 | 40.28 | 174.37 | 52.64 |
| `BoundaryHorizons` on M | 3439.257 | 40.282 | 174.363 | 52.635 |
| on P (fixed step) | 3438.475 | 40.282 | 174.355 | 52.636 |
| on the adaptive run | 3437.827 | 40.282 | 174.382 | 52.634 |

The boundary event horizon t_EH(r) computed on M is within 0.005–0.03 of the Mathematica
curve of the paper for r ≤ 50. On P it is earlier by 0.01 (r = 0) to 1.8 (r = 50), which is the
relabelling of section 1.

## 3. Bulk routines on the boundary data of the paper

Here the package reads the same boundary data as the Julia code did (M, every second radial
point), so the comparison isolates the bulk routines.

| quantity | points | result |
|---|---|---|
| Ricci scalar, first order, Δ_R = 100 (R + 20)/20 outside the horizon of the local brane | 4 maps (t = 50, 250, 750, 1500), 81 × 61 points each | max \|Δ_R\| 0.115, 0.125, 0.163, 0.226 % (Julia: 0.115, 0.125, 0.163, 0.225 %); difference: median 10⁻⁹ percentage points, at most 1.3 × 10⁻⁴ for r ≥ 2 and 1.4 × 10⁻³ in the first radial cell (r = 0.05), where the end condition of the spline matters |
| Δ_R at (t, r, z) = (500, 40, 30) | | −3.062 % at leading order, +0.0236 % at first order (Julia: −3.1 %, +0.02 %) |
| apparent horizon, first order | 13 slices × 1600 radii | max relative difference 1.9 × 10⁻¹¹ |
| apparent horizon at t = 4000, dr = 0.02 | 8000 radii | 4.6 × 10⁻¹¹ |
| anchored trapped surfaces at t = 4000 | anchors 2.5, 20, 40, 47.122 (boundary apparent horizon), 60, 100, 145 | all converge, slope at the anchor = B to 10⁻⁶, max \|Δz\| between 2 × 10⁻⁹ and 1.6 × 10⁻⁸ (z up to 155) |
| event horizon, first order | 13 slices × 81 radii | funnel / bulk classification identical at all 1053 points; 1051 points within 3.2 × 10⁻⁴; 2 points on the funnel wall differ by 0.2 % and 1.2 % |
| event horizon, leading order | 13 slices × 81 radii | classification identical at all 1053 points; 1030 points within 10⁻³; 23 points on the funnel wall differ by more (see below) |
| event horizon without the restriction to the exterior of the boundary black hole | 2 slices × 81 radii | 7.6 × 10⁻⁵ |

The bisection in z stops at a relative width of 10⁻⁴, so two searches that agree can differ by a
few 10⁻⁴; on slices where every decision coincides the horizons agree to 10⁻¹¹.

### The points on the wall of the funnel

All the points that differ by more than 10⁻³ are the first one to three radii outside the funnel
or, on the slices t = 150 and 175 just before the funnel opens, the radii r ≤ 10 above which the
tip of the horizon comes down to the boundary. There the escaping rays skim the boundary event horizon, the escaping directions form a
slot that closes as the horizon is approached, and the depth found depends on how finely the
directions are searched. Two controls:

*(a) The boundary event horizon.* The Julia results use the Mathematica curve t_EH(r), this
package recomputes it (section 2). With the Mathematica curve the two first-order points agree
(the 1.2 % at t = 500, r = 18 becomes 10⁻⁴).

*(b) The resolution of the search over directions* (`dir_tol`, default 10⁻⁴ in units of the
scan window in both codes; this package subdivides every bracket in ten where the Julia code
bisects). Both codes with the same boundary event horizon:

| order | t | r | hades, `dir_tol` = 10⁻⁴ | 10⁻⁵ | 10⁻⁶ | Julia, 10⁻⁴ | 10⁻⁵ | 10⁻⁶ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LO | 175 | 0 | 3.306 | 3.940 | 4.771 | 2.492 | 3.171 | 4.268 |
| LO | 150 | 0 | 22.716 | 22.996 | 22.999 | 22.092 | 22.506 | 22.679 |
| LO | 500 | 18 | 5.216 | 5.859 | 7.405 | 4.510 | 5.042 | 6.131 |
| LO | 2000 | 44 | 77.611 | 77.611 | 77.611 | 77.197 | 77.197 | 77.197 |
| NLO | 2000 | 44 | 77.2380 | 77.2380 | 77.2380 | 77.2203 | 77.2380 | 77.2380 |
| NLO | 500 | 18 | 0.2918 | 0.2918 | 0.2918 | 0.2918 | 0.2918 | 0.2918 |
| NLO | 2000 | 100 | 108.26794 | 108.26794 | 108.26794 | 108.26794 | 108.26794 | 108.26794 |

So at first order the wall points checked are converged, and the two codes agree once Julia is
run with `dir_tol` = 10⁻⁵. At leading order the lowest points of the wall (z of a few units, next to the
edge of the funnel or at the tip before the funnel opens) are not converged in either code: they
move deeper as the search is refined, and the stored values are lower bounds. The wall is nearly
vertical there (z changes by tens of units between neighbouring radii), so this is a small
displacement of the curve in the (r, z) plane, and the position of the funnel edge is unaffected:
it is fixed by the boundary event horizon and agrees on every slice.

### Radial refinement

With the default radii `event_horizon` adds points where the scan does not resolve the horizon
(the wall of the funnel and the tip that rises to the boundary before the funnel opens), halving
the spacing down to 0.25, which is the spacing of the refined scans behind the figures of the
paper (`EH_nlo1_refine.h5`). On the slices t = 150, 175, 300 and 2000 the package adds 14–22
radii; at the 46 radii that coincide with the Julia refinement the two agree within 6 × 10⁻⁴
(adaptive run of this package against the Julia results on M).

### The end of the data

Away from the boundary black hole the event horizon coincides with the apparent horizon as long
as the data decide it, which gives a measure of the effect of the end of the data (t = 5877) on
late slices. Largest |z_EH/z_AH − 1| for r > r_EH + 15, adaptive run of this package:

| t | 100–4600 | 4800 | 5000 | 5100 | 5200 | 5400 | 5600 | 5700 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| | ≤ 10⁻⁴ | 6 × 10⁻⁵ | 5 × 10⁻⁴ | 1.6 × 10⁻³ | 5.6 × 10⁻³ | 4.8 × 10⁻² | 0.30 | 0.53 |
| radii labelled `data_end` | 0 (1 of 93 at 4600) | 57 of 93 | 58 of 91 | | | 59 of 90 | | |

The label is set when the last trapped point of the bisection had a ray that was still in the
bulk at the end of the data and not next to the boundary black hole (rays that skim the boundary
horizon from a wall point are in that situation at any time and do not count). It switches on
before the error is visible. The latest slice of the event horizon in the results of the paper
is t = 5000: there this package agrees with the Julia result within 2.5 × 10⁻³ (median
3.6 × 10⁻⁴, 55 radii), and the apparent horizons within 5 × 10⁻³, a comparison between the adaptive
run of this package and the Julia results on M that includes the relabelling of time (section 1),
which matters more this close to the collapse.

## 4. Whole pipeline from this package

Collapse with the fixed step (P), then the bulk routines, against the same Julia results:

| quantity | result |
|---|---|
| Δ_R at (500, 40, 30) | −3.062 %, +0.0236 % |
| event horizon, first order, t = 100, 500, 2000, 3000 | classification identical at 324 points; within 4.5 × 10⁻⁴ except the wall point (500, 18) |
| event horizon, leading order, t = 500, 2000 | classification identical at 162 points; within 5.3 × 10⁻⁴ except 4 wall points |
| apparent horizon, t = 100, 500, 2000, 3000 | 1.4 × 10⁻⁷, 7 × 10⁻⁶, 1.7 × 10⁻⁴, 4.2 × 10⁻⁴ |
| anchored surfaces at t = 4000, anchors 20, 47.12, 100 | max \|Δz\| 0.015–0.025 on z up to 150 |

The differences grow with t like the relabelling of time of section 1 (δt/t = 1.7 × 10⁻⁴ at
t = 3000).

With the adaptive step: event horizon at t = 500 and 2000 within 6.3 × 10⁻⁴ (except the wall
point), apparent horizon within 3.1 × 10⁻⁴.

## 5. Speed

| | this package | Julia reference |
|---|---|---|
| collapse, fixed step (1.84 M steps) | 12 min | 13 min |
| collapse, adaptive step | 20 s | — |
| event horizon, one slice of 81 radii, first order | 4–9 s on 8 threads (10⁵ rays) | 16 s on 8 threads |

## 6. Outer boundary condition (2026-12-14)

By default `collapse` now sets ∂ᵣε = 0 in the Euler equation at the outermost grid point (no
pressure gradient at the outer edge, Escrivà arXiv:1907.13065). With the free point of the paper
the energy density at the edge drifts below its FLRW value, and because the lapse is normalised
there the time label runs ahead of the cosmic time τ of the far region:

| t (label of M) | 1000 | 2000 | 3439 (t_AH) | 5000 | 5800 |
|---|---:|---:|---:|---:|---:|
| ε(r_max)/ε_FLRW − 1 in M | −4 × 10⁻⁴ | −2 × 10⁻³ | −7 × 10⁻³ | −1.6 × 10⁻² | −2.2 × 10⁻² |
| t − τ in M | 0.04 | 0.36 | 2.07 | 7.0 | 11.5 |
| ε(r_max)/ε_FLRW − 1, default | 2 × 10⁻⁵ | 1 × 10⁻⁴ | 3 × 10⁻⁴ | 1 × 10⁻⁴ | −4 × 10⁻⁴ |
| t − τ, default | −0.002 | −0.02 | −0.10 | −0.22 | −0.21 |

Here τ is obtained from dτ/dt = (ε(t, r_max)/ε_FLRW(τ))^{1/4}. In cosmic time the runs are the
same solution: t_AH is at τ = 3437.19 in M, in the adaptive run with the free point and in the
adaptive run with the default condition, and at equal τ the last two agree in ε and R to
10⁻¹⁰–10⁻⁶ for r < 100, to 3 × 10⁻³ for r < 140 and to 10⁻² at the edge (bulk apparent horizon:
the same figures).

| adaptive step | t_AH | r_AH | t_EH(0) | r_EH(end) | end of the run |
|---|---:|---:|---:|---:|---:|
| free outer point | 3437.827 | 40.282 | 174.382 | 52.634 | 5878.40 |
| default | 3437.093 | 40.282 | 174.370 | 52.635 | 5873.88 |

## 7. Near-critical run (2026-12-14)

The most finely tuned run of the paper, amp = 0.8592346191406249 (δ = 7.244800516643968 × 10⁻⁴),
on r ∈ [0, 320] with 10 000 intervals, adaptive step, the default outer condition and
`shock=3.0`, against the Julia run with the same settings
(`misner_sharp/runs/rm15_crit/amp_7.244800516644e-04.h5` and the bulk results in
`bulk_7.2448005e-04/`):

| | this package | Julia |
|---|---:|---:|
| steps | 134 224 | 134 220 |
| t_AH (diagnostics every unit of t) | 32895 | 32895 |
| end of the run | 34368.418 | 34368.452 |
| boundary t_EH(0) | 29543.52 | 29543.49 |
| bulk apparent horizon, t = 31500 | within 5 × 10⁻⁹ for r < 100, 8 × 10⁻⁴ at the edge of the Julia grid (r = 160) | |
| bulk event horizon, t = 31500, r = 0, 5, 10, 20, 40, 80 | 0, 0, 2.674, 73.410, 272.079, 327.353 | 0, 0, 2.653, 73.410, 272.079, 327.353 |

The run takes 2 minutes. The point at r = 10 is on the wall of the funnel (section 3). With
amp = 0.8592346 instead, 2 × 10⁻⁸ lower, the horizon forms at t_AH = 32903.

## 8. Not covered

The other amplitudes and widths of the paper, the surfaces of the droplet type and the
Kretschmann-type test (R_AB R^AB) are not part of the package or were not compared.
