import numpy as np
import pytest

import hades


def flrw(t, r):
    """Exact radiation-dominated FLRW solution in the variables of the solver (a = sqrt(t), H = 1/2t)."""
    T, Rr = np.meshgrid(t, r, indexing="ij")
    a = np.sqrt(T)
    return hades.Run(t, r, R=a * Rr, U=Rr / (2 * a), M=Rr ** 3 / (8 * a), eps=3 / (32 * np.pi * T ** 2))


@pytest.fixture(scope="session")
def flrw_bulk():
    return hades.BulkGeometry(flrw(np.linspace(100.0, 4000.0, 400), np.linspace(0.0, 160.0, 321)))


@pytest.fixture(scope="session")
def collapse_run():
    """The reference collapse (r_m = 15, amplitude A_0) with the adaptive step and no pressure
    gradient at the outer edge: about 20 s."""
    return hades.collapse(amp=1.0, rm=15, adaptive=True, outer_bc="escriva")


@pytest.fixture(scope="session")
def collapse_bulk(collapse_run):
    return hades.BulkGeometry(collapse_run)
