"""The shared log-age / [Fe/H] box of a multi-grid BMA: union by default.

Every grid samples the union of the selected grids' axes (clipped to
age_range / feh_range) and has ln L = -inf where it has no models, so its
evidence carries the coverage fraction ln f and the weights compare
evidences on one prior box. The intersection truncated every grid to
log age >= 9.0 whenever dartmouth or basti was selected (HD 216899 lost its
young solutions); it stays reachable as ``prior_box = "intersection"``.
"""
from types import SimpleNamespace

import dynesty
import numpy as np
import pytest

from lachesis.error import InputError
from lachesis.fitter import PRIOR_BOX_MODES, Fitter, _shared_prior_box
from lachesis.genealogy import (dynesty_finite_fraction, genealogy_logz_err,
                                record_dynesty_genealogy)


def _g(age, feh):
    return SimpleNamespace(age_values=np.asarray(age, float),
                           feh_values=np.asarray(feh, float))


MIST = _g([5.0, 10.3], [-4.0, 0.5])
DARTMOUTH = _g([9.0, 10.1761], [-2.0, 0.5])
YAPSI = _g([8.69897, 10.1761], [-0.75, 0.55])
BHAC15 = _g([5.699, 10.0], [0.0])


def test_modes_and_default():
    assert PRIOR_BOX_MODES == ("union", "intersection")
    f = Fitter()
    assert f.prior_box == "union"
    f.prior_box = "intersection"
    assert f.prior_box == "intersection"
    with pytest.raises(InputError, match="prior_box"):
        f.prior_box = "common"


def test_union_keeps_the_young_range():
    age, feh = _shared_prior_box("union", (8.0, 10.1399), (-2.0, 0.5),
                                 [MIST, DARTMOUTH, YAPSI])
    assert age == (8.0, 10.1399)
    assert feh == (-2.0, 0.5)


def test_union_clips_to_what_some_grid_covers():
    age, feh = _shared_prior_box("union", (6.0, 10.1399), (-3.0, 0.8),
                                 [DARTMOUTH, YAPSI])
    assert age == (8.69897, 10.1399)
    assert feh == (-2.0, 0.55)


def test_union_ignores_single_node_feh_axes():
    assert _shared_prior_box("union", (8.0, 10.1399), (-2.0, 0.5),
                             [BHAC15])[1] is None
    assert _shared_prior_box("union", (8.0, 10.1399), (-2.0, 0.5),
                             [MIST, BHAC15])[1] == (-2.0, 0.5)


def test_intersection_is_the_old_box():
    age, feh = _shared_prior_box("intersection", (8.0, 10.1399), (-2.0, 0.5),
                                 [MIST, DARTMOUTH, YAPSI])
    assert age == (9.0, 10.1399)
    assert feh is None


def _fitter(grids, prior_box=None):
    from lachesis.star import Star
    star = Star("dummy", ra=0.0, dec=0.0,
                magnitudes={"Bessell_V": (10.0, 0.05)},
                plx=10.0, plx_e=0.1, Av=0.1, feh=-0.1, feh_e=0.05,
                verbose=False, offline=True)
    star.teff, star.teff_e = 5750.0, 40.0
    f = Fitter()
    f.star = star
    f.grids = grids
    f.bma = True
    f.verbose = False
    if prior_box is not None:
        f.prior_box = prior_box
    try:
        f.initialize()
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"grid data not available: {e}")
    return f


def test_fitter_samples_every_grid_over_the_union_box():
    f = _fitter(["mist", "dartmouth", "yapsi"])
    for name, fit in f._fitters.items():
        p = fit.prior
        assert (p.age_lo, p.age_hi) == (8.0, 10.1399), name
        assert (p.feh_lo, p.feh_hi) == (-2.0, 0.5), name
    # EEP is grid-native and stays on each grid's own range
    assert f._fitters["dartmouth"].prior.eep_hi <= 279
    assert f._fitters["mist"].prior.eep_hi > 279


def test_fitter_intersection_reproduces_the_old_box():
    f = _fitter(["mist", "dartmouth", "yapsi"], "intersection")
    for fit in f._fitters.values():
        assert (fit.prior.age_lo, fit.prior.age_hi) == (9.0, 10.1399)
    p = f._fitters["yapsi"].prior
    assert (p.feh_lo, p.feh_hi) == (-0.75, 0.5)


def test_dartmouth_has_no_model_below_its_age_floor():
    """The union box reaches log age 8.0; dartmouth starts at 9.0. Below it
    the interpolator must return NaN (ln L = -inf), never an extrapolation."""
    f = _fitter(["mist", "dartmouth"])
    interp = f._interpolators["dartmouth"]
    assert np.isnan(interp(eep=150.0, log_age=8.5, feh=0.0)["log_Teff"])
    assert np.isfinite(interp(eep=150.0, log_age=9.6, feh=0.0)["log_Teff"])


# --- ln Z under partial coverage: the estimator IsochroneFitter.fit uses ------
#
# One dynesty run per box, ln Z from dynesty, error = genealogical bootstrap
# (+) the starting-volume term of dynesty_finite_fraction. Union box U(0,1)^2,
# coverage x < c (f = c); a normalised Gaussian 5 sd inside the covered strip
# times exp(A), so ln Z_union = A and ln Z_own = A - ln c.

A = -3.0


def _run(c, own, seed, nlive=300):
    mu, sd = np.array([0.5 * c, 0.5]), 0.1 * c

    def ll(t):
        if t[0] >= c:
            return -np.inf
        return float(-0.5 * np.sum(((t - mu) / sd) ** 2)
                     - np.log(2 * np.pi * sd ** 2) + A)

    def pt(u):
        t = np.array(u, float)
        if own:
            t[0] *= c
        return t

    s = dynesty.NestedSampler(ll, pt, 2, nlive=nlive, sample="rwalk",
                              rstate=np.random.default_rng(seed))
    parent_of = record_dynesty_genealogy(s)
    s.run_nested(dlogz=0.05, print_progress=False)
    r = s.results
    err, _ = genealogy_logz_err(r, parent_of, seed, float(r.logzerr[-1]))
    _, var = dynesty_finite_fraction(r.logl, nlive, s.logvol_init)
    return float(r.logz[-1]), float(np.hypot(err, np.sqrt(var)))


@pytest.mark.parametrize("c", [0.3, 0.08])
def test_union_box_evidence_is_own_box_evidence_plus_ln_f(c):
    z_own, e_own = _run(c, True, 11)
    z_uni, e_uni = _run(c, False, 12)
    assert abs(z_own - (A - np.log(c))) < 3 * e_own + 0.05
    assert abs(z_uni - A) < 3 * e_uni + 0.05
    assert abs((z_uni - z_own) - np.log(c)) < 3 * np.hypot(e_own, e_uni) + 0.07
