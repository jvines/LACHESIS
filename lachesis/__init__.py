"""LACHESIS, Isochrone fitting with Bayesian Model Averaging."""

try:
    from importlib.metadata import version as _version

    __version__ = _version("astroLACHESIS")
except Exception:
    __version__ = "1.0.13"

from lachesis.star import Star
from lachesis.fitter import Fitter
from lachesis.plotter import ISOPlotter


def fit(starname, ra=None, dec=None, gaia_id=None,
        grids=None, bma=True, nlive=2000, dlogz=0.01, verbose=True,
        nruns=4, seed=None):
    """One-liner isochrone BMA fit.

    Parameters
    ----------
    starname : str or Star
        Star name (resolved via Simbad if no ra/dec given) or a Star object.
    ra, dec : float, optional
        Coordinates in degrees. If not given, resolved from starname via Simbad.
    gaia_id : int, optional
        Gaia DR3 source_id. Bypasses cone search for high-PM stars.
    grids : list of str, optional
        Grid names. Default: ["mist", "parsec", "dartmouth", "basti", "yapsi",
        "geneva"].
    bma : bool
        Use Bayesian Model Averaging (default True).
    nlive : int
        Number of live points for nested sampling (default 2000).
    dlogz : float
        Stopping criterion for nested sampling.
    verbose : bool
        Print progress.
    nruns : int
        Independent nested-sampling runs per grid (default 4); ln Z is their
        mean, its error the standard error from their scatter.
    seed : int, optional
        Seed for the nested-sampling random streams (reproducible fits).

    Returns
    -------
    result : BMAResult or dict
        BMA result if bma=True, single-grid result dict otherwise.

    Examples
    --------
    >>> import lachesis
    >>> result = lachesis.fit("HD 209458")
    >>> result = lachesis.fit("HD 209458", ra=330.795, dec=18.884)
    >>> result = lachesis.fit("HD 103095", gaia_id=4034171629042489088)
    """
    if isinstance(starname, Star):
        star = starname
    else:
        if ra is None or dec is None:
            # Resolve coordinates from name via Simbad with a hard timeout.
            from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
            from astropy.coordinates import SkyCoord
            from astropy.coordinates.name_resolve import NameResolveError
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    coord = pool.submit(SkyCoord.from_name, starname).result(timeout=30)
                except (FuturesTimeout, NameResolveError) as e:
                    raise ValueError(
                        f"Could not resolve '{starname}' via Simbad: {e}"
                    )
            ra, dec = coord.ra.deg, coord.dec.deg
            # Try to get Gaia DR3 ID from Simbad if not provided
            if gaia_id is None:
                try:
                    import requests
                    from astroquery.simbad import Simbad
                    from .librarian import _cds
                    ids = _cds.simbad("query_objectids", starname, client=Simbad)
                    if ids is not None and "ID" in ids.colnames:
                        for row in ids:
                            rid = str(row["ID"])
                            if "Gaia DR3" in rid:
                                gaia_id = int(rid.split()[-1])
                                break
                except (NameResolveError, ValueError, KeyError,
                        requests.RequestException) as e:
                    # Simbad lookup failed for the Gaia ID; carry on with
                    # ra/dec only.
                    import warnings
                    warnings.warn(f"Simbad ID lookup failed: {e}", stacklevel=2)
        star = Star(starname, ra, dec, g_id=gaia_id, verbose=verbose)

    f = Fitter()
    f.star = star
    if grids is not None:
        f.grids = grids
    f.bma = bma
    f.setup = ["dynesty", nlive, dlogz, "multi", "rwalk", 1, False, None, nruns]
    f.seed = seed
    f.verbose = verbose
    f.initialize()

    if bma:
        return f.fit_bma()
    else:
        return f.fit()


__all__ = ["Star", "Fitter", "ISOPlotter", "fit", "__version__"]
