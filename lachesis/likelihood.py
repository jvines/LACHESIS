"""Log-likelihood for isochrone fitting.

Supports spectroscopic observables (log_Teff, log_g, etc.) and
photometric magnitudes (via BC table integration).

Hot path: ``log_likelihood`` is evaluated O(10^5-10^6) times per fit. All the
work that does NOT depend on the sampled parameters (which observables the grid
can predict, their σ, log σ, the normalisation constant) is invariant across a
fit, so it is precomputed once into a *likelihood plan* via
``build_likelihood_plan`` and reused by ``eval_likelihood_plan``. The
sampler builds the plan once; ``log_likelihood`` keeps the original one-shot
API by building a plan internally (identical result, used by non-hot callers).
"""


import math

import numpy as np

from lachesis.error import InputError
from lachesis.interp import GridInterpolator

# Observables that come from free parameters, not the grid
_PARAM_OBSERVABLES = {"feh"}

_LOG_2PI = math.log(2.0 * math.pi)

# observable "kind" tags (avoid string compares in the hot loop)
_KIND_GRID = 0
_KIND_FEH = 1
_KIND_PHOT = 2


def validate_sigma(key, sigma):
    """Reject an uncertainty that is not a positive, finite width.

    math.log(sigma) raises a bare "math domain error" naming neither the
    observable nor the cause, and the sampler re-raises that as a FittingError
    against the grid. The binary kernel does not even fail: it evaluates
    -inf + inf and returns NaN. A non-positive sigma means the quantity was
    fixed in the upstream fit, so it is a prior, not a measurement of zero
    uncertainty.
    """
    if not (sigma > 0) or not math.isfinite(sigma):
        raise InputError(
            f"Observable '{key}' has a non-positive uncertainty ({sigma!r}). "
            f"A quantity that was FIXED in the upstream fit cannot be used as "
            f"a likelihood constraint here; drop it from the star's "
            f"observables, or supply a real uncertainty."
        )


def validate_uncertainties(observed, uncertainties):
    """Run `validate_sigma` over every observable, once, before a fit."""
    for key in observed:
        if key in uncertainties:
            validate_sigma(key, uncertainties[key])


def build_likelihood_plan(interp, observed, uncertainties, bc_table=None):
    """Precompute the parameter-independent part of the likelihood.

    Returns ``(plan, has_phot, const)`` where ``plan`` is a list of
    ``(key, obs, sigma, log_sigma, kind)`` tuples for every observable the grid
    / BC table can predict (original dict order), and ``const`` is the
    ``-0.5 * N * log(2π)`` normalisation.
    """
    missing_unc = set(observed) - set(uncertainties)
    if missing_unc:
        raise ValueError(
            f"observed keys without matching uncertainties: {sorted(missing_unc)}"
        )

    grid_cols = set(interp._columns)
    phot_bands = set(bc_table.bands) if bc_table is not None else set()
    available = grid_cols | _PARAM_OBSERVABLES | phot_bands

    plan = []
    has_phot = False
    for key, obs in observed.items():
        if key not in available:
            continue
        sigma = uncertainties[key]
        validate_sigma(key, sigma)
        if key == "feh":
            kind = _KIND_FEH
        elif key in phot_bands:
            kind = _KIND_PHOT
            has_phot = True
        else:
            kind = _KIND_GRID
        plan.append((key, obs, sigma, math.log(sigma), kind))

    const = -0.5 * len(plan) * _LOG_2PI
    return plan, has_phot, const


# --- per-band jitter integrated out of the likelihood -----------------------
#
# Each per-band excess-noise term j_k carries a log-uniform (Jeffreys) prior on
# [lo, hi]. Sampling it alongside the physical parameters creates a funnel per
# band: as j_k -> lo the likelihood rises only where band k fits to its
# catalogue error (~1 mmag for Gaia), a thin neck the rwalk sampler fills
# differently on every run, so ln Z scattered by 0.4-1.3 nats between seeds.
# Each band carries one row, so the integral over j_k is one-dimensional and is
# done by Gauss-Legendre quadrature in t = ln j:
#
#   L_k = 1/ln(hi/lo) * int_{ln lo}^{ln hi} N(d_k | 0, s_k^2 + e^{2t}) dt
#
# Same model, same jitter prior, same evidence; only the integration over j
# moves from the sampler to quadrature. Port of moirai.likelihood (118f3bd).

JITTER_QUAD_NODES = 32


def jitter_quadrature(lo, hi, n_nodes=JITTER_QUAD_NODES):
    """Gauss-Legendre nodes for a log-uniform prior on ``[lo, hi]``.

    Returns ``(j2, logw)``: the squared jitter at each node and the log of its
    prior-normalised weight (``sum(exp(logw)) == 1``)."""
    lo, hi = float(lo), float(hi)
    if not (0.0 < lo < hi) or not math.isfinite(hi):
        raise ValueError(f"jitter range must satisfy 0 < lo < hi, got {(lo, hi)}")
    x, w = np.polynomial.legendre.leggauss(int(n_nodes))
    a, b = math.log(lo), math.log(hi)
    t = 0.5 * (b - a) * x + 0.5 * (b + a)
    # (b - a)/2 * w_q * [1/(b - a)] = w_q / 2
    return np.exp(2.0 * t), np.log(0.5 * w)


def marginal_band_loglike(d, sigma, j2, logw):
    """log int N(d | 0, sigma^2 + j^2) p(j) dj over the quadrature nodes,
    without the -0.5 log(2 pi) (the plan's ``const`` carries it)."""
    s2 = sigma * sigma + j2
    a = logw - 0.5 * d * d / s2 - 0.5 * np.log(s2)
    m = float(a.max())
    return m + math.log(float(np.exp(a - m).sum()))


def sample_jitter_conditional(resid, sigma, jitter_range, rng, n_grid=512):
    """Draw each band's ``j_k`` from ``p(j_k | theta, data)``.

    ``resid``/``sigma`` are the per-band residuals (obs - pred) and catalogue
    errors at one posterior point. The sampled-jitter posterior is recovered by
    one such draw per posterior sample. Fine grid in ``ln j`` over the prior
    range, inverse-CDF with uniform placement inside the chosen cell. NaN for a
    band whose residual is non-finite."""
    lo, hi = jitter_range
    t = np.linspace(math.log(lo), math.log(hi), int(n_grid) + 1)
    tc = 0.5 * (t[1:] + t[:-1])
    j2 = np.exp(2.0 * tc)
    resid = np.asarray(resid, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    out = np.full(resid.shape[0], np.nan)
    for k in range(resid.shape[0]):
        if not np.isfinite(resid[k]):
            continue
        s2 = sigma[k] * sigma[k] + j2
        lp = -0.5 * (np.log(s2) + resid[k] * resid[k] / s2)
        p = np.exp(lp - lp.max())
        c = np.cumsum(p)
        i = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
        i = min(i, tc.shape[0] - 1)
        out[k] = math.exp(t[i] + rng.random() * (t[i + 1] - t[i]))
    return out


def eval_likelihood_plan(plan, has_phot, const, predicted, feh,
                          bc_table=None, distance=None, av=None, jitter=None,
                          jitter_quad=None):
    """Evaluate the Gaussian log-likelihood from a precomputed plan.

    ``predicted`` must already be the grid interpolation at the sampled
    (eep, log_age, feh). Math matches the original per-key accumulation.

    ``jitter`` is the per-band photometric excess-noise array (mag), one term
    per photometric band added in quadrature to that band's catalogue
    uncertainty, ordered to match the photometric entries of ``plan`` (i.e.
    observed-dict order). ``None`` recovers the fixed-error likelihood exactly.

    ``jitter_quad = (j2, logw)`` (from ``jitter_quadrature``) integrates each
    band's jitter over its log-uniform prior instead; ``jitter`` is then
    ignored.
    """
    pred_mags = None
    if has_phot:
        if distance is None or distance <= 0:
            return -np.inf
        teff = predicted.get("Teff")
        if teff is None or not np.isfinite(teff):
            log_t = predicted.get("log_Teff", np.nan)
            teff = 10.0 ** log_t if np.isfinite(log_t) else np.nan
        logg = predicted.get("log_g", np.nan)
        mbol = predicted.get("Mbol", np.nan)
        if not (np.isfinite(teff) and np.isfinite(logg) and np.isfinite(mbol)):
            return -np.inf
        pred_mags = bc_table.get_apparent_mag(
            mbol=mbol, teff=teff, logg=logg, feh=feh,
            av=av if av is not None else 0.0, distance_pc=distance,
        )

    lnl = const
    phot_k = 0
    for key, obs, sigma, log_sigma, kind in plan:
        if kind == _KIND_GRID:
            pred = predicted.get(key, np.nan)
        elif kind == _KIND_FEH:
            pred = feh
        else:
            pred = pred_mags.get(key, np.nan)
        if pred != pred:  # NaN, without np.isnan overhead
            return -np.inf
        if kind == _KIND_PHOT and jitter_quad is not None:
            lnl += marginal_band_loglike(obs - pred, sigma, *jitter_quad)
        elif kind == _KIND_PHOT and jitter is not None:
            # ONE jitter term per band: sigma_eff^2 = sigma_cat^2 + jitter[k]^2.
            jk = jitter[phot_k]
            phot_k += 1
            sig2 = sigma * sigma + jk * jk
            d = obs - pred
            lnl += -0.5 * d * d / sig2 - 0.5 * math.log(sig2)
        else:
            d = (obs - pred) / sigma
            lnl += -0.5 * d * d - log_sigma
    return lnl


def log_likelihood(
    interp: GridInterpolator,
    eep: float,
    log_age: float,
    feh: float,
    observed: dict[str, float],
    uncertainties: dict[str, float],
    bc_table=None,
    distance: float | None = None,
    av: float | None = None,
    predicted: dict | None = None,
) -> float:
    """Gaussian log-likelihood comparing predictions to observations.

    One-shot API (builds a likelihood plan internally each call). The sampler's
    hot path instead builds the plan once via ``build_likelihood_plan`` and
    calls ``eval_likelihood_plan`` directly.

    For photometric bands: m_predicted = Mbol - BC(Teff,logg,feh,Av) + 5*log10(d/10)
    """
    if predicted is None:
        predicted = interp(eep=eep, log_age=log_age, feh=feh)

    if not np.isfinite(predicted.get("log_Teff", np.nan)):
        return -np.inf

    plan, has_phot, const = build_likelihood_plan(
        interp, observed, uncertainties, bc_table
    )
    return eval_likelihood_plan(
        plan, has_phot, const, predicted, feh,
        bc_table=bc_table, distance=distance, av=av,
    )
