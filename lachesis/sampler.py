"""Nested sampling for isochrone fitting with dynesty.

The EEP prior P(eep) = IMF(mass) * |dm/dEEP| is data-dependent (requires
grid interpolation). Since dynesty's prior_transform can only encode
analytic priors, the IMF*dm_deep weight is folded into the log-likelihood.
"""

import warnings

import numpy as np

from lachesis.binary import binary_apparent_mags, binary_log_likelihood
from lachesis.interp import GridInterpolator
from lachesis.likelihood import (
    log_likelihood,
    build_likelihood_plan,
    validate_uncertainties,
    eval_likelihood_plan,
    jitter_quadrature,
    sample_jitter_conditional,
)
from lachesis.loglike_njit import loglike_kernel, build_njit_args
from lachesis.prior import IsochronePrior
from lachesis.genealogy import (HOOK_FAILED_WARNING, dynesty_finite_fraction,
                                genealogy_logz_err,
                                record_dynesty_genealogy,
                                release_dynesty_genealogy)

# ln Z and its error come from ONE dynesty run. Two things made a single run's
# ln Z scatter between seeds by more than dynesty's quoted error. (1) rwalk
# proposals that had not decorrelated in the curved age-EEP-[Fe/H] posterior;
# longer, bolder walks fix it: 10 steps per dimension (floor 50) at a target
# acceptance of 0.25 instead of dynesty's 0.5. (2) Every replacement starts
# from a copy of a live point, so the live set is a branching population whose
# shares between separated regions drift; Skilling's sqrt(H/n) (and
# jitter_run/resample_run, which reproduce it) cannot see that. The reported
# error is therefore the genealogical bootstrap over founder families
# (lachesis/genealogy.py), with dynesty's error kept in the provenance. On
# HD 209458 and HD 216899, nlive 2000, 12 seeds per grid, the seed SD over the
# quoted error is 0.77-1.17 on every grid (pooled rms z 0.96) at ~1.2M calls
# per fit, half the cost of the previous four runs;
# tests/benchmarks/evidence_reproducibility.json.
DEFAULT_NLIVE = 2000
DEFAULT_DLOGZ = 0.01
DEFAULT_FACC = 0.25


def default_walks(ndim: int) -> int:
    """rwalk steps per proposal for an ``ndim``-dimensional fit:
    ``max(50, 10 * ndim)``."""
    return max(50, 10 * int(ndim))


class IsochroneFitter:
    """Isochrone fitter using nested sampling.

    Modes:
    - 3D: (EEP, log_age, [Fe/H])
    - 5D: + (distance, Av) for photometry
    - 6D: + (eep_secondary) for binary
    """

    def __init__(
        self,
        interp: GridInterpolator,
        eep_range: tuple[float, float],
        age_range: tuple[float, float],
        feh_range: tuple[float, float],
        feh_prior: tuple[str, ...] | None = None,
        age_prior: str = "log_uniform",
        bc_table=None,
        distance_prior: tuple[float, float] | None = None,
        av_range: tuple[float, float] | None = None,
        vini_range: tuple[float, float] | None = None,
        jitter_range: tuple[float, float] | None = None,
        binary: bool = False,
        imf: str = "chabrier",
        external_kdes: dict | None = None,
        jitter_marginal: bool = True,
    ):
        self.interp = interp
        self.bc_table = bc_table
        self._binary = binary
        self._has_vini = vini_range is not None
        self._external_kdes = external_kdes or {}
        self.prior = IsochronePrior(
            eep_range=eep_range,
            age_range=age_range,
            feh_range=feh_range,
            feh_prior=feh_prior,
            age_prior=age_prior,
            distance_prior=distance_prior,
            av_range=av_range,
            vini_range=vini_range,
            jitter_range=jitter_range,
            binary=binary,
            imf=imf,
            jitter_marginal=jitter_marginal,
        )

    def fit(
        self,
        observed: dict[str, float],
        uncertainties: dict[str, float],
        nlive: int = DEFAULT_NLIVE,
        dlogz: float = DEFAULT_DLOGZ,
        verbose: bool = True,
        seed: int | None = None,
        **dynesty_kwargs,
    ) -> dict:
        """Run nested sampling: one dynesty run. Returns its ln Z and the
        genealogical-bootstrap error (dynesty's own logzerr in the
        provenance, and used when the genealogy is unavailable). rwalk defaults to :func:`default_walks` steps at target
        acceptance :data:`DEFAULT_FACC`; ``walks``/``facc`` in
        ``dynesty_kwargs`` override them. ``seed`` makes the run reproducible.
        """
        import dynesty
        from dynesty.utils import resample_equal

        interp = self.interp
        prior = self.prior
        bc = self.bc_table
        obs = observed
        unc = uncertainties
        self._last_obs, self._last_unc = observed, uncertainties
        is_binary = self._binary
        # ONE jitter term per photometric band (ARIADNE-style). The ordered
        # photometric bands (observed-dict order == the order the plan, the njit
        # phot arrays, and the binary loop consume them) are registered on the
        # prior so param_names carries one jitter_<band> per band.
        _phot_bands = ([k for k in obs if k in set(bc.bands)]
                       if bc is not None else [])
        prior.set_jitter_bands(_phot_bands)
        param_names = prior.param_names
        ext_kdes = self._external_kdes
        # Jitter integrated out of the likelihood (quadrature) when the prior
        # says so and there is photometry to carry it.
        jitter_quad = (jitter_quadrature(*prior.jitter_range)
                       if prior.jitter_marginal and prior.jitter_bands else None)

        # Precompute the parameter-independent part of the likelihood once
        # (single-star path only). The hot loop then skips rebuilding sets /
        # re-filtering the observable dicts on every one of O(10^5) calls.
        like_plan = None
        njit_args = None
        if is_binary:
            # The binary kernel takes the raw dicts rather than a plan, so it
            # misses the plan's uncertainty validation. Run it once here.
            validate_uncertainties(obs, unc)
        else:
            like_plan = build_likelihood_plan(interp, obs, unc, bc)
            # Fully-JIT'd kernel: eligible only without external-KDE priors
            # (the ext_kde loop stays in Python). Fuses interp + EEP prior +
            # likelihood into one njit call, eliminating the predicted-dict.
            if not ext_kdes:
                plan, _hp, _const = like_plan
                try:
                    njit_args = build_njit_args(interp, bc, prior, plan, _const,
                                                jitter_quad=jitter_quad)
                except Exception:
                    njit_args = None

        # Precompute parameter positions once; indexing theta directly avoids
        # building a dict(zip(...)) on every one of O(10^5) loglike calls.
        _pidx = {name: i for i, name in enumerate(param_names)}
        i_eep = _pidx["eep"]
        i_log_age = _pidx["log_age"]
        i_feh = _pidx["feh"]
        i_dist = _pidx.get("distance")
        i_av = _pidx.get("Av")
        i_vini = _pidx.get("vini")
        # Per-band white noise: the trailing "<band>_noise" params (ARIADNE
        # naming) form a contiguous slice of theta, aligned by band order with
        # the phot arrays. Off => a length-n_phot zero vector is used instead.
        _jit_names = [f"{b}_noise" for b in _phot_bands if f"{b}_noise" in _pidx]
        _jit_start = _pidx[_jit_names[0]] if _jit_names else None
        _jit_stop = (_jit_start + len(_jit_names)) if _jit_start is not None else None
        _zero_jit = np.zeros(len(_phot_bands), dtype=np.float64)
        i_eep2 = _pidx.get("eep_secondary")

        def loglike(theta):
            eep = theta[i_eep]
            log_age = theta[i_log_age]
            feh = theta[i_feh]
            distance = theta[i_dist] if i_dist is not None else None
            av = theta[i_av] if i_av is not None else None
            vini = theta[i_vini] if i_vini is not None else None
            jitter = (theta[_jit_start:_jit_stop] if _jit_start is not None
                      else _zero_jit)

            # Fully-JIT'd fast path (interp + EEP prior + likelihood fused).
            if njit_args is not None:
                return loglike_kernel(
                    *njit_args, eep, log_age, feh,
                    distance if distance is not None else np.nan,
                    av if av is not None else 0.0, jitter,
                )

            # Get grid predictions (needed for both likelihood and IMF prior)
            predicted = interp(eep=eep, log_age=log_age, feh=feh, vini=vini)
            if np.isnan(predicted.get("log_Teff", np.nan)):
                return -np.inf

            # IMF * dm_deep prior weight (folded into loglike for dynesty)
            initial_mass = predicted.get("initial_mass")
            dm_deep = predicted.get("dm_deep")
            lnp_eep = prior.log_eep_prior(initial_mass, dm_deep)
            if not np.isfinite(lnp_eep):
                return -np.inf

            # External priors from ARIADNE posteriors.
            # ext_kdes stores (grid, log_pdf) tables for O(1) interp lookup.
            lnp_ext = 0.0
            if ext_kdes:
                for param, (grid_x, log_pdf) in ext_kdes.items():
                    if param == "Teff":
                        val = predicted.get("Teff")
                    elif param == "log_g":
                        val = predicted.get("log_g")
                    elif param == "radius":
                        val = predicted.get("radius")
                    elif param == "luminosity":
                        log_l = predicted.get("log_L")
                        val = 10.0 ** log_l if log_l is not None and not np.isnan(log_l) else None
                    elif param == "distance":
                        val = distance
                    elif param == "Av":
                        val = av
                    else:
                        continue
                    if val is None or np.isnan(val):
                        return -np.inf
                    if val < grid_x[0] or val > grid_x[-1]:
                        return -np.inf
                    lnp_ext += float(np.interp(val, grid_x, log_pdf))

            # Data likelihood (pass predicted to avoid double interpolation)
            if is_binary:
                lnl = binary_log_likelihood(
                    interp, bc=bc,
                    eep_primary=eep,
                    eep_secondary=theta[i_eep2],
                    log_age=log_age, feh=feh,
                    distance=distance, av=av,
                    observed=obs, uncertainties=unc,
                    jitter=jitter, jitter_quad=jitter_quad,
                )
            else:
                plan, has_phot, const = like_plan
                lnl = eval_likelihood_plan(
                    plan, has_phot, const, predicted, feh,
                    bc_table=bc, distance=distance, av=av,
                    jitter=jitter, jitter_quad=jitter_quad,
                )

            if not np.isfinite(lnl):
                return -np.inf

            return lnl + lnp_eep + lnp_ext

        dynesty_kwargs.setdefault("sample", "rwalk")
        if dynesty_kwargs["sample"] == "rwalk":
            if dynesty_kwargs.get("walks") is None:
                dynesty_kwargs["walks"] = default_walks(prior.ndim)
            if dynesty_kwargs.get("facc") is None:
                dynesty_kwargs["facc"] = DEFAULT_FACC

        dynesty_kwargs.pop("rstate", None)
        # One stream for the run, one for the posterior draws.
        streams = np.random.SeedSequence(seed).spawn(2)

        def _run(bound: str | None):
            kw = dict(dynesty_kwargs)
            if bound is not None:
                kw["bound"] = bound
            s = dynesty.NestedSampler(
                loglike,
                prior.prior_transform,
                ndim=prior.ndim,
                nlive=nlive,
                rstate=np.random.default_rng(streams[0]),
                **kw,
            )
            # Copy genealogy for the ln Z error (lachesis/genealogy.py),
            # serial or with a proposal pool; a failed hook leaves
            # Skilling's error, with a warning.
            try:
                parent_of = record_dynesty_genealogy(s)
            except Exception as e:
                warnings.warn(HOOK_FAILED_WARNING.format(e), RuntimeWarning)
                parent_of = None
            try:
                s.run_nested(dlogz=dlogz, print_progress=verbose)
            finally:
                release_dynesty_genealogy(s)
            s._lachesis_parent_of = parent_of
            return s

        # Dynesty's 'multi' bound calls scipy.cluster.vq.kmeans2 which has a
        # known crash on degenerate live-point distributions (empty clusters,
        # see scipy/_vq.pyx ``_update_cluster_means`` IndexError). When the
        # posterior tightens enough, e.g. a star with a sharp external Teff
        # prior, the live points collapse onto a low-rank manifold and
        # kmeans2 buffer-accesses out of bounds. Surface as an
        # IndexError("Out of bounds on buffer access ...") from deep inside
        # scipy.cluster._vq. Workaround: retry with bound='single', which
        # uses a single ellipsoid and never calls kmeans2.
        try:
            sampler = _run(None)
        except IndexError as e:
            if "Out of bounds on buffer access" not in str(e):
                raise
            sampler = _run("single")
        results = sampler.results
        logz = float(results.logz[-1])
        logzerr_skilling = float(results.logzerr[-1])
        logzerr, err_method = genealogy_logz_err(
            results, getattr(sampler, "_lachesis_parent_of", None),
            int(np.random.SeedSequence(seed).generate_state(1)[0]),
            logzerr_skilling)
        # Grid holes (ln L = -inf): dynesty's ln Z is right, but the binomial
        # noise of its starting volume ln f_hat is in neither error.
        ln_f, ln_f_var = dynesty_finite_fraction(
            results.logl, int(nlive), float(getattr(sampler, "logvol_init", 0.0)))
        logzerr = float(np.hypot(logzerr, np.sqrt(ln_f_var)))

        weights = np.exp(results.logwt - results.logz[-1])
        weights /= weights.sum()
        post_rng = np.random.default_rng(streams[1])
        samples = resample_equal(results.samples, weights, rstate=post_rng)

        derived = self._compute_derived(samples)
        param_names = list(param_names)

        if jitter_quad is not None:
            # Restore the per-band ``<band>_noise`` posterior: one draw of
            # j | theta, data per (equal-weight) posterior sample, appended
            # under the sampled-jitter names so every consumer sees the same
            # layout as a sampled-jitter fit.
            draws = self._draw_jitter(samples, param_names, post_rng)
            samples = np.hstack([samples, draws])
            param_names += prior.jitter_names

        from lachesis.provenance import fit_provenance
        settings = {"engine": "dynesty", "version": str(dynesty.__version__),
                    "nlive": int(nlive), "dlogz": float(dlogz),
                    "bound": dynesty_kwargs.get("bound", "multi"),
                    "sample": dynesty_kwargs.get("sample"),
                    "walks": dynesty_kwargs.get("walks"),
                    "facc": dynesty_kwargs.get("facc"),
                    "seed": seed, "ndim": int(prior.ndim),
                    "niter": int(results.niter),
                    "ncall": int(np.sum(results.ncall)),
                    "logzerr_method": err_method,
                    "logzerr_skilling": logzerr_skilling,
                    "ln_finite_fraction": ln_f,
                    "ln_finite_fraction_err": float(np.sqrt(ln_f_var))}
        provenance = fit_provenance(settings, prior)

        return {
            "samples": samples,
            "weights": weights,
            "logz": logz,
            "logzerr": logzerr,
            "derived": derived,
            "param_names": param_names,
            "dynesty_results": results,
            "provenance": provenance,
        }

    def _draw_jitter(self, samples, param_names, rng):
        """``(n, n_band)`` draws of each band's jitter given each sample."""
        prior = self.prior
        bands = prior.jitter_bands
        obs = np.array([self._last_obs[b] for b in bands], dtype=float)
        sig = np.array([self._last_unc[b] for b in bands], dtype=float)
        idx = {n: i for i, n in enumerate(param_names)}
        out = np.full((samples.shape[0], len(bands)), np.nan)
        for n, th in enumerate(samples):
            mags = self._predict_mags(th, idx)
            if mags is None:
                continue
            pred = np.array([mags.get(b, np.nan) for b in bands])
            out[n] = sample_jitter_conditional(obs - pred, sig,
                                               prior.jitter_range, rng)
        return out

    def _predict_mags(self, th, idx):
        """Apparent magnitudes at one parameter vector (None off grid)."""
        bc = self.bc_table
        i_dist, i_av = idx.get("distance"), idx.get("Av")
        if bc is None or i_dist is None:
            return None
        dist = float(th[i_dist])
        av = float(th[i_av]) if i_av is not None else 0.0
        if not (dist > 0):
            return None
        eep, la, feh = float(th[idx["eep"]]), float(th[idx["log_age"]]), float(th[idx["feh"]])
        if self._binary:
            return binary_apparent_mags(
                self.interp, bc=bc, eep_primary=eep,
                eep_secondary=float(th[idx["eep_secondary"]]),
                log_age=la, feh=feh, distance=dist, av=av)
        vini = float(th[idx["vini"]]) if "vini" in idx else None
        p = self.interp(eep=eep, log_age=la, feh=feh, vini=vini)
        teff = p.get("Teff")
        if teff is None or not np.isfinite(teff):
            lt = p.get("log_Teff", np.nan)
            teff = 10.0 ** lt if np.isfinite(lt) else np.nan
        logg, mbol = p.get("log_g", np.nan), p.get("Mbol", np.nan)
        if not (np.isfinite(teff) and np.isfinite(logg) and np.isfinite(mbol)):
            return None
        return bc.get_apparent_mag(mbol=mbol, teff=teff, logg=logg, feh=feh,
                                   av=av, distance_pc=dist)

    def _compute_derived(self, samples: np.ndarray) -> dict[str, np.ndarray]:
        """Evaluate grid at each posterior sample (primary component)."""
        eeps = samples[:, 0]
        ages = samples[:, 1]
        fehs = samples[:, 2]
        vini = None
        if self._has_vini:
            # Vini is the last parameter
            vini_idx = self.prior.param_names.index("vini")
            vini = samples[:, vini_idx]
        return self.interp(eep=eeps, log_age=ages, feh=fehs, vini=vini)
