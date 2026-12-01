"""A finished fit must not wait for the cyclic garbage collector.

``record_dynesty_genealogy`` hooks the sampler with closures stored on the
sampler that refer back to it, a reference cycle. A finished dynesty sampler
holds every dead point of its run; in a batch of fits in one process the
full collection that would free the cycles ran too rarely, and resident
memory grew by about 1 GB per fit (nlive 2000, five grids) until the workers
were OOM-killed. These tests run with the cyclic collector off, so only
reference counting can free anything.
"""

import gc
import weakref

import dynesty
import numpy as np
import pytest

from lachesis.genealogy import (record_dynesty_genealogy,
                                release_dynesty_genealogy)


def _loglike(x):
    return -0.5 * np.sum(((x - 0.5) / 0.05) ** 2)


def _sampler(seed=0):
    return dynesty.NestedSampler(_loglike, lambda u: u, 3, nlive=60,
                                 bound="multi", sample="rwalk",
                                 rstate=np.random.default_rng(seed))


@pytest.fixture
def no_cyclic_gc():
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()


def test_released_sampler_is_freed_by_refcount(no_cyclic_gc):
    s = _sampler()
    parent_of = record_dynesty_genealogy(s)
    s.run_nested(dlogz=0.5, print_progress=False)
    release_dynesty_genealogy(s)
    parent = parent_of(s.results)       # the genealogy outlives the hooks
    assert parent.size == len(s.results.logl)
    ref = weakref.ref(s)
    del s
    assert ref() is None


def test_hooked_sampler_would_cycle(no_cyclic_gc):
    """Guard on the premise: without release the hooks do form a cycle."""
    s = _sampler()
    record_dynesty_genealogy(s)
    s.run_nested(dlogz=0.5, print_progress=False)
    ref = weakref.ref(s)
    del s
    assert ref() is not None


def _star():
    from lachesis.star import Star
    star = Star("dummy", ra=0.0, dec=0.0,
                magnitudes={"Bessell_V": (10.0, 0.05), "Bessell_B": (10.7, 0.05),
                            "Gaia_G_EDR3": (9.9, 0.02)},
                plx=10.0, plx_e=0.1, Av=0.1, feh=-0.1, feh_e=0.05,
                verbose=False, offline=True)
    star.teff, star.teff_e = 5750.0, 40.0
    return star


def test_bma_fit_leaves_no_sampler_behind(no_cyclic_gc, monkeypatch):
    """After lachesis.fit returns, no dynesty sampler is still alive."""
    import lachesis

    # The first fit compiles the numba kernels, and numba keeps the frames of
    # a compile (hence the sampler of the call that triggered it) in its own
    # cycles. Warm up so that only the steady state is measured.
    try:
        lachesis.fit(_star(), grids=["mist", "parsec"], nlive=40, dlogz=2.0,
                     verbose=False, seed=1)
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"grid data not available: {e}")
    gc.collect()
    gc.disable()

    made = []
    real = dynesty.NestedSampler

    def tracking(*a, **k):
        s = real(*a, **k)
        made.append(weakref.ref(s))
        return s

    monkeypatch.setattr(dynesty, "NestedSampler", tracking)
    res = lachesis.fit(_star(), grids=["mist", "parsec"], nlive=60,
                       dlogz=1.0, verbose=False, seed=0)
    del res
    assert len(made) >= 2
    alive = [r for r in made if r() is not None]
    assert not alive, f"{len(alive)} of {len(made)} samplers outlived the fit"
