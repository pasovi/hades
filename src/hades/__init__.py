"""HAdES (Horizons in AdS from Evolving boundary Spacetimes): gravitational collapse of a conformal
fluid on the boundary and the causal structure of its holographic bulk dual.

    import hades
    run  = hades.collapse(amp=1.0, rm=15)            # boundary Misner-Sharp simulation
    bulk = hades.BulkGeometry(run, order="NLO")      # first-order fluid/gravity metric
    eh   = hades.event_horizon(bulk, t=2000)
    ah   = hades.apparent_horizon(bulk, t=2000)
"""
from .run import Run  # noqa: F401
from .api import collapse, reference_delta, largest_amplitude  # noqa: F401
from .boundary import BoundaryHorizons  # noqa: F401
from .bulk import BulkGeometry  # noqa: F401
from .horizon import Horizon, save_horizons, load_horizons, hold_limited  # noqa: F401
from .event_horizon import event_horizon  # noqa: F401
from .apparent_horizon import apparent_horizon, anchored_horizon  # noqa: F401
from .geodesics import null_ray  # noqa: F401

__version__ = "0.1.0"


def __getattr__(name):                      # plotting needs matplotlib: import it only when asked for
    if name in ("plot_slice", "movie", "plot_boundary", "plot_slice_3d", "movie_3d", "to_gif"):
        from . import plotting
        return getattr(plotting, name)
    raise AttributeError(name)
