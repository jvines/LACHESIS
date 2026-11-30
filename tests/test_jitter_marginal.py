"""Per-band jitter integrated out of the likelihood (port of moirai 118f3bd).

A sampled log-uniform jitter made one funnel per band (the likelihood peaks only
where a band fits to its ~mmag catalogue error), which nested sampling filled
differently on every run: ln Z scattered by 0.4-1.3 nats between seeds. The
jitter is now integrated out by Gauss-Legendre quadrature in ln j. These tests
pin the quadrature to the exact integral, the njit kernel to the Python path,
the prior layout, the post-fit conditional draws, the multi-run evidence and
the provenance record.
"""
import math

import numpy as np
import pytest

from lachesis.likelihood import (
    _KIND_PHOT,
    eval_likelihood_plan,
    jitter_quadrature,
    marginal_band_loglike,
    sample_jitter_conditional,
)
from lachesis.error import InputError
from lachesis.prior import IsochronePrior

JR = (1e-3, 0.5)


def _brute_band(d, s, lo=JR[0], hi=JR[1], n=400001):
    """log of (1/ln(hi/lo)) int N(d|0, s^2+e^{2t}) dt (no 2pi), dense trapezoid."""
    t = np.linspace(math.log(lo), math.log(hi), n)
    s2 = s * s + np.exp(2 * t)
    f = np.exp(-0.5 * d * d / s2 - 0.5 * np.log(s2))
    return math.log(np.trapezoid(f, t) / (math.log(hi) - math.log(lo)))


def test_quadrature_weights_are_prior_normalised():
    j2, logw = jitter_quadrature(*JR)
    assert j2.shape == logw.shape == (32,)
    assert np.isclose(np.exp(logw).sum(), 1.0)
    assert np.all((np.sqrt(j2) > JR[0]) & (np.sqrt(j2) < JR[1]))


@pytest.mark.parametrize("d,s", [(0.0, 1e-3), (0.002, 1e-3), (0.05, 0.01),
                                 (0.3, 0.02), (-0.01, 0.003)])
def test_marginal_matches_exact_integral(d, s):
    j2, logw = jitter_quadrature(*JR)
    assert abs(marginal_band_loglike(d, s, j2, logw) - _brute_band(d, s)) < 1e-3


def test_quadrature_rejects_a_bad_range():
    with pytest.raises(ValueError):
        jitter_quadrature(0.5, 1e-3)


class _StubBC:
    def __init__(self, mags):
        self.mags = mags

    def get_apparent_mag(self, **kw):
        return dict(self.mags)


def test_plan_path_uses_the_marginal_for_every_band():
    obs = {"A": 10.0, "B": 9.5}
    sig = {"A": 1e-3, "B": 0.02}
    pred = {"A": 10.004, "B": 9.43}
    plan = [(k, obs[k], sig[k], math.log(sig[k]), _KIND_PHOT) for k in obs]
    const = -0.5 * 2 * math.log(2 * math.pi)
    predicted = {"Teff": 5700.0, "log_g": 4.4, "Mbol": 4.7}
    q = jitter_quadrature(*JR)
    got = eval_likelihood_plan(plan, True, const, predicted, 0.0,
                               bc_table=_StubBC(pred), distance=10.0, av=0.0,
                               jitter=np.array([9.0, 9.0]), jitter_quad=q)
    want = const + sum(_brute_band(obs[k] - pred[k], sig[k]) for k in obs)
    assert abs(got - want) < 2e-3


def test_binary_path_uses_the_marginal():
    """binary_log_likelihood with jitter_quad == sum of per-band marginals."""
    from lachesis import binary as bmod
    obs = {"A": 10.0, "B": 9.5}
    unc = {"A": 1e-3, "B": 0.02}
    pred = {"A": 10.004, "B": 9.43}

    class _Interp:
        def __call__(self, **kw):
            return {"log_Teff": 3.75, "Teff": 5600.0, "log_g": 4.4, "Mbol": 4.7}

    class _BC(_StubBC):
        bands = ["A", "B"]

    orig = bmod.binary_apparent_mags
    bmod.binary_apparent_mags = lambda *a, **k: dict(pred)
    try:
        q = jitter_quadrature(*JR)
        got = bmod.binary_log_likelihood(
            _Interp(), _BC(pred), eep_primary=400, eep_secondary=300,
            log_age=9.5, feh=0.0, distance=10.0, av=0.0,
            observed=obs, uncertainties=unc, jitter_quad=q)
    finally:
        bmod.binary_apparent_mags = orig
    want = (-0.5 * 2 * math.log(2 * math.pi)
            + sum(_brute_band(obs[k] - pred[k], unc[k]) for k in obs))
    assert abs(got - want) < 2e-3


def _prior(marginal):
    p = IsochronePrior(eep_range=(200, 600), age_range=(8, 10),
                       feh_range=(-1, 0.5), distance_prior=("normal", 50, 1),
                       av_range=(0, 0.1), jitter_range=JR,
                       jitter_marginal=marginal)
    p.set_jitter_bands(["A", "B"])
    return p


def test_marginal_prior_has_no_jitter_dimensions():
    p = _prior(True)
    assert p.param_names == ["eep", "log_age", "feh", "distance", "Av"]
    assert p.ndim == 5
    assert p.jitter_names == ["A_noise", "B_noise"]
    assert p.prior_transform(np.full(5, 0.5)).shape == (5,)


def test_sampled_prior_keeps_the_jitter_dimensions():
    p = _prior(False)
    assert p.param_names[-2:] == ["A_noise", "B_noise"]
    th = p.prior_transform(np.full(7, 0.5))
    assert np.allclose(th[-2:], math.sqrt(JR[0] * JR[1]))


def test_conditional_draws_follow_the_posterior_of_j():
    """Draws of j | d match the exact conditional p(j|d) ~ N(d|0,s^2+j^2)/j."""
    rng = np.random.default_rng(3)
    d, s = 0.05, 0.002
    draws = np.array([sample_jitter_conditional([d], [s], JR, rng)[0]
                      for _ in range(4000)])
    t = np.linspace(math.log(JR[0]), math.log(JR[1]), 20001)
    s2 = s * s + np.exp(2 * t)
    w = np.exp(-0.5 * d * d / s2 - 0.5 * np.log(s2))
    w /= w.sum()
    mean_t = float((w * t).sum())
    sd_t = float(np.sqrt((w * (t - mean_t) ** 2).sum()))
    lt = np.log(draws)
    assert abs(lt.mean() - mean_t) < 4 * sd_t / math.sqrt(draws.size)
    assert abs(lt.std() - sd_t) < 0.1 * sd_t
    assert np.all((draws >= JR[0]) & (draws <= JR[1]))
    assert np.isnan(sample_jitter_conditional([np.nan], [s], JR, rng)[0])


# --- real grid + BC table ----------------------------------------------------

from tests.conftest import mist_h5_path  # noqa: E402

MIST = mist_h5_path()


@pytest.fixture(scope="module")
def mist_phot():
    if MIST is None:
        pytest.skip("MIST grid not available")
    from lachesis.bc import BCTable
    from lachesis.config import BC_DIR
    from lachesis.grid.mist import MISTModelGrid
    from lachesis.interp import make_interpolator
    bc = BCTable(BC_DIR, system="UBVRIplus")
    interp = make_interpolator(MISTModelGrid.from_hdf5(MIST))
    # A solar twin at 50 pc: predicted magnitudes at a known point, perturbed.
    p = interp(eep=420, log_age=9.6, feh=0.0)
    bands = list(bc.bands)[:4]
    mags = bc.get_apparent_mag(mbol=p["Mbol"], teff=p["Teff"], logg=p["log_g"],
                               feh=0.0, av=0.02, distance_pc=50.0)
    offs = [0.004, -0.02, 0.0, 0.05]
    observed = {"log_g": float(p["log_g"])}
    unc = {"log_g": 0.05}
    for b, o in zip(bands, offs):
        observed[b] = float(mags[b] + o)
        unc[b] = 1e-3 if b == bands[0] else 0.01
    return interp, bc, observed, unc, bands


def _fitter(interp, bc, marginal=True):
    from lachesis.sampler import IsochroneFitter
    return IsochroneFitter(
        interp=interp, eep_range=(350, 480), age_range=(9.3, 9.9),
        feh_range=(-0.2, 0.2), bc_table=bc,
        distance_prior=("normal", 50.0, 0.5), av_range=(0.0, 0.05),
        jitter_range=JR, jitter_marginal=marginal)


def test_njit_kernel_matches_python_path_with_marginal_jitter(mist_phot):
    from lachesis.likelihood import build_likelihood_plan
    from lachesis.loglike_njit import build_njit_args, loglike_kernel
    interp, bc, observed, unc, bands = mist_phot
    f = _fitter(interp, bc)
    f.prior.set_jitter_bands(bands)
    plan, has_phot, const = build_likelihood_plan(interp, observed, unc, bc)
    q = jitter_quadrature(*JR)
    args = build_njit_args(interp, bc, f.prior, plan, const, jitter_quad=q)
    assert args is not None
    for eep, la, feh, dist, av in [(420, 9.6, 0.0, 50.0, 0.02),
                                   (400, 9.5, 0.1, 49.5, 0.0),
                                   (440, 9.7, -0.1, 50.6, 0.04)]:
        k = loglike_kernel(*args, eep, la, feh, dist, av,
                           np.zeros(len(bands)))
        pred = interp(eep=eep, log_age=la, feh=feh)
        py = eval_likelihood_plan(plan, has_phot, const, pred, feh,
                                  bc_table=bc, distance=dist, av=av,
                                  jitter_quad=q)
        py += f.prior.log_eep_prior(pred["initial_mass"], pred["dm_deep"])
        assert np.isfinite(k)
        assert abs(k - py) < 1e-8


def test_fit_appends_jitter_draws_and_records_provenance(mist_phot):
    interp, bc, observed, unc, bands = mist_phot
    f = _fitter(interp, bc)
    res = f.fit(observed, unc, nlive=60, dlogz=1.0, verbose=False, seed=7)
    names = res["param_names"]
    assert names[-len(bands):] == [f"{b}_noise" for b in bands]
    assert "A_noise" not in f.prior.param_names
    assert res["samples"].shape[1] == len(names)
    jit = res["samples"][:, -len(bands):]
    assert np.all(np.isfinite(jit))
    assert np.all((jit >= JR[0]) & (jit <= JR[1]))
    # the 0.05-mag outlier band needs a jitter; the 1-mmag exact one does not
    assert np.median(jit[:, 3]) > 0.02
    # ln Z is the single run's; its error the genealogical bootstrap, with
    # dynesty's Skilling error kept in the provenance
    dr = res["dynesty_results"]
    assert res["logz"] == float(dr.logz[-1])
    sp = res["provenance"]["sampler"]
    assert sp["logzerr_skilling"] == float(dr.logzerr[-1])
    if sp["logzerr_method"] == "skilling":
        assert res["logzerr"] == sp["logzerr_skilling"]
    else:
        assert sp["logzerr_method"] == "genealogy_bootstrap"
        assert res["logzerr"] > 0
    assert "run_logz" not in res and "run_logzerr" not in res
    prov = res["provenance"]
    assert prov["lachesis_commit"]
    assert prov["sampler"]["nlive"] == 60
    assert "nruns" not in prov["sampler"]
    assert "run_logz" not in prov["sampler"]
    assert prov["sampler"]["seed"] == 7
    assert prov["jitter"]["treatment"] == "marginalised"
    assert prov["jitter"]["quadrature_nodes"] == 32


def test_same_seed_same_evidence(mist_phot):
    interp, bc, observed, unc, bands = mist_phot
    a = _fitter(interp, bc).fit(observed, unc, nlive=40, dlogz=2.0,
                                verbose=False, seed=11)
    b = _fitter(interp, bc).fit(observed, unc, nlive=40, dlogz=2.0,
                                verbose=False, seed=11)
    assert a["logz"] == b["logz"]
    assert np.array_equal(a["samples"], b["samples"])


def test_marginal_and_sampled_jitter_agree_on_the_evidence(mist_phot):
    """Same model, same prior: integrating j out must not move ln Z beyond
    the (sampled) runs' scatter."""
    interp, bc, observed, unc, bands = mist_phot
    m = _fitter(interp, bc, True).fit(observed, unc, nlive=200, dlogz=0.1,
                                      verbose=False, seed=1)
    s = _fitter(interp, bc, False).fit(observed, unc, nlive=200, dlogz=0.1,
                                       verbose=False, seed=1)
    assert abs(m["logz"] - s["logz"]) < 3 * math.hypot(m["logzerr"],
                                                       s["logzerr"]) + 0.3


def test_setup_grammar_defaults():
    from lachesis.fitter import Fitter
    d = Fitter._parse_setup(["dynesty"])
    assert (d["nlive"], d["dlogz"], d["walks"]) == (2000, 0.01, None)
    assert "nruns" not in d
    d = Fitter._parse_setup(["dynesty", 500, 0.5, "multi", "rwalk", 1, False,
                             60])
    assert (d["nlive"], d["walks"]) == (500, 60)
    with pytest.raises(InputError, match="at most 8"):
        Fitter._parse_setup(["dynesty", 500, 0.5, "multi", "rwalk", 1, False,
                             None, 1])


def test_default_walks_and_facc():
    from lachesis.sampler import DEFAULT_FACC, default_walks
    assert DEFAULT_FACC == 0.25
    assert default_walks(4) == 50 and default_walks(5) == 50
    assert default_walks(8) == 80


def test_fit_runs_with_the_default_walks_and_facc(mist_phot):
    interp, bc, observed, unc, bands = mist_phot
    f = _fitter(interp, bc)
    res = f.fit(observed, unc, nlive=40, dlogz=2.0, verbose=False, seed=3)
    s = res["provenance"]["sampler"]
    assert s["sample"] == "rwalk"
    assert s["walks"] == max(50, 10 * f.prior.ndim) and s["facc"] == 0.25
    assert s["logzerr_method"] == "genealogy_bootstrap"
    assert res["logzerr"] > 0 and s["logzerr_skilling"] > 0
    res = f.fit(observed, unc, nlive=40, dlogz=2.0, verbose=False, seed=3,
                walks=30, facc=0.5)
    s = res["provenance"]["sampler"]
    assert (s["walks"], s["facc"]) == (30, 0.5)


def test_nc_carries_the_provenance(tmp_path):
    import json
    from lachesis.output import to_inference_data
    res = {"samples": np.random.default_rng(0).normal(size=(10, 3)),
           "derived": {}, "logz": -1.0, "param_names": ["eep", "log_age", "feh"],
           "provenance": {"lachesis_commit": "abc", "sampler": {"nlive": 2000}}}
    idata = to_inference_data(res, grid_name="mist")
    assert json.loads(idata.attrs["provenance"])["sampler"]["nlive"] == 2000
    assert idata.attrs["lachesis_commit"]


def test_bma_summary_uses_the_result_columns():
    """The BMA .dat/summary label the appended <band>_noise draws, not just the
    prior's (jitter-free) sampled names."""
    from lachesis.fitter import _result_param_names

    class _P:
        param_names = ["eep", "log_age", "feh"]

    class _F:
        prior = _P()

    res = {"mist": {"param_names": ["eep", "log_age", "feh", "G_noise"]}}
    assert _result_param_names(res, {"mist": _F()})[-1] == "G_noise"
    assert _result_param_names({"mist": {}}, {"mist": _F()}) == _P.param_names
