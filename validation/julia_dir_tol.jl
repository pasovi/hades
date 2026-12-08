# Event horizon of the Julia reference code at a few points, for three resolutions of the search
# over directions (control (b) of validate.py):   julia validation/julia_dir_tol.jl [repository]
using Printf
root = length(ARGS) > 0 ? ARGS[1] : normpath(joinpath(@__DIR__, "..", ".."))      # the research repository
include(joinpath(root, "collapse_nlo", "CollapseNLO.jl")); using .CollapseNLO
include(joinpath(root, "collapse_nlo", "horizon.jl"))
H5 = joinpath(root, "15RH0", "FIXED amp = 0.000843169", "collapse_nlo_fields.h5")
fs = load_prim_fields(H5; rstride = 2, verbose = false)
bnd = boundary_eh_test(H5)
for (nlo, t, r) in [(0, 175.0, 0.0), (0, 150.0, 0.0), (0, 500.0, 18.0), (0, 2000.0, 44.0), (1, 2000.0, 44.0), (1, 500.0, 18.0), (1, 2000.0, 100.0)]
    p = GeoParams(fs; nlo = nlo)
    for dt in (1e-4, 1e-5, 1e-6)
        el = @elapsed h = horizon_z(p, t, r; bnd_eh = bnd, dir_tol = dt)
        @printf("julia nlo=%d t=%6.0f r=%5.1f dir_tol=%.0e  z=%.5f  %s  rays=%d  %.1fs\n", nlo, t, r, dt, h.z, h.status, h.nrays, el); flush(stdout)
    end
end
