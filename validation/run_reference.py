"""Run the reference collapse of the paper (r_m = 15 R_H0, amplitude A_0, fixed step) and save it.

    python validation/run_reference.py OUT.h5 [--adaptive]

With the fixed step and the free outer point (outer_bc="free", not the default of the package)
this is the algorithm of the original Mathematica notebook, step for step
(about 1.8 million steps, ten minutes); snapshots every unit of t on every second grid point.
"""
import sys
import time
import hades

out = sys.argv[1]
adaptive = "--adaptive" in sys.argv
t0 = time.time()
run = hades.collapse(amp=1.0, rm=15, adaptive=adaptive, outer_bc="free", save_dt=1.0, r_stride=2, verbose=True)
print(run, "in %.0f s" % (time.time() - t0))
run.save(out)
print("saved", out)
