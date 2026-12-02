"""Librarian, automated photometry and astrometry retrieval.

Queries Gaia DR3 best_neighbour tables for catalog crossmatching,
with VizieR XMatch fallback when Gaia TAP is unavailable.
Uses pyphot filter names internally (ARIADNE-compatible).

Ported from astroARIADNE with cleaner declarative structure.
"""

__all__ = ["Librarian", "dr3_to_dr4_id", "dr4_to_dr3_id"]

import logging
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import numpy.ma as ma
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia
from astroquery.mast import Catalogs
from astroquery.xmatch import XMatch
from regions import CircleSkyRegion

from . import _cds

logger = logging.getLogger(__name__)

# LAMOST DR11 LRS stellar parameters for A, F, G and K stars.
_LAMOST_TABLE = "V/162/dr11sl"

warnings.filterwarnings("ignore", category=UserWarning, append=True)

# Local Vizier instance, never mutate the module-level singleton, which is
# shared across the whole Python process and breaks any other consumer of
# astroquery in the same interpreter.
Vizier = _cds.MirroredVizier(row_limit=-1, columns=["all"], timeout=60)
Gaia.TIMEOUT = 60
XMatch.TIMEOUT = _cds.connect_read(60)
Catalogs.TIMEOUT = 60

# Shared executor used by _with_timeout, avoids per-call pool spawn/teardown.
_TIMEOUT_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="librarian")

# Module-level dustmap caches. Constructing SFDQuery loads ~600 MB of FITS;
# repeating per-Star creation makes catalogue-scale runs unusable.
_DUSTMAP_CACHE: dict = {}

# Schlafly+11 SFD V-band coefficient: A_V = 2.742 * E(B-V).
_AV_PER_EBV_SFD = 2.742


# ── Data structures ──────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class MagSpec:
    """One photometric band within a catalog."""

    col: str
    err_col: str
    pyphot: str


@dataclass(frozen=True, slots=True)
class CatalogDef:
    """Declarative catalog definition."""

    vizier_id: str | None
    bands: tuple[MagSpec, ...]
    xmatch_table: str | None = None
    xmatch_id_cols: tuple[str, ...] | None = None
    qc: Callable | None = None


# ── Helpers ──────────────────────────────────────────────────────

_QUERY_TIMEOUT = 60  # seconds per network query


def _with_timeout(func, *args, timeout=_QUERY_TIMEOUT, **kwargs):
    """Run any callable with a hard timeout. Returns None on timeout or error."""
    from concurrent.futures import TimeoutError as FuturesTimeout

    future = _TIMEOUT_POOL.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=timeout)
    except FuturesTimeout:
        logger.warning("Query timed out after %ds", timeout)
        return None
    except Exception as e:
        logger.warning("Query failed: %s", e)
        return None


def _xmatch(**kw):
    """XMatch.query, reproduced from VizieR cone queries when CDS xMatch is down.

    Looks up the module-level ``XMatch`` at call time so test patches apply.
    """
    return _cds.xmatch(client=XMatch, timeout=60, **kw)


_PRIMARY_VIZIER = Vizier.VIZIER_SERVER


def _mirror_empty(res):
    """True for an empty VizieR answer given while CDS itself is down.

    Such an answer came from a mirror and does not prove absence: the CfA
    mirror answers Source=<id> on I/355/paramp with an empty table even when
    it holds the row (HD 209458 on 2026-11-11: empty every time, while a cone
    on the same table finds Rad-Flame = 1.197). Callers confirm it with the
    ESA archive. With CDS up, an empty answer still means absent.
    """
    if res is None or (len(res) and len(res[0])):
        return False
    return _cds.breaker.is_down(_PRIMARY_VIZIER)


def _tap_query(service, query, timeout=_QUERY_TIMEOUT):
    """Run a TAP async query with a hard timeout. Returns astropy Table or None."""
    def _run():
        job = service.launch_job_async(query)
        return job.get_results()
    return _with_timeout(_run, timeout=timeout)


# ── ESA Gaia archive fallback ───────────────────────────────────
# The Gaia DR3 source row, FLAME parameters and Bailer-Jones distance come from
# VizieR (CDS). When CDS is unreachable the same rows are read from the ESA
# Gaia archive and renamed to the VizieR spellings the parsers expect.

# Gaia DR3 photometric zero-point uncertainties (Riello+21). VizieR's
# I/355/gaiadr3 e_Gmag/e_BPmag/e_RPmag add these in quadrature to the flux
# term, so the fallback does the same.
_GAIA_ZP_ERR = {"G": 0.0027553202, "BP": 0.0027901700, "RP": 0.0037793818}


_ESA_HOST = "gea.esac.esa.int"


class GaiaQueryError(RuntimeError):
    """Gaia could not be queried (every route failed), as opposed to the
    queried source being absent from the catalogue."""


def _esa_attempt(func):
    """Run one ESA query. Returns (table, kind): kind is "ok", "unreachable"
    (timeout or connection failure) or "error" (the service answered badly)."""
    from concurrent.futures import TimeoutError as FuturesTimeout

    future = _TIMEOUT_POOL.submit(func)
    try:
        return future.result(timeout=_QUERY_TIMEOUT), "ok"
    except FuturesTimeout:
        logger.warning("Query timed out after %ds", _QUERY_TIMEOUT)
        return None, "unreachable"
    except Exception as e:
        logger.warning("Query failed: %s", e)
        # ConnectionError and TimeoutError (also requests') are OSErrors, but
        # so is an HTTP error status, which means the archive answered (a full
        # sync queue): that one is "error", so the async retry still runs.
        import urllib.error
        import requests
        if isinstance(e, (requests.HTTPError, urllib.error.HTTPError)):
            return None, "error"
        return None, "unreachable" if isinstance(e, OSError) else "error"


def _esa_table(adql, *, sync_first=True):
    """Run an ADQL query on the ESA Gaia archive behind the circuit breaker.

    Returns an astropy Table, or None on failure. While the host is marked
    down nothing is sent. A timeout or connection error trips the breaker
    for CDS_DOWN_SECONDS and skips the async retry, which exists for a full
    sync queue, not for an unreachable host. Success resets the breaker.
    """
    if _cds.breaker.is_down(_ESA_HOST):
        logger.info("ESA Gaia archive marked down; skipping query")
        return None
    if sync_first:
        res, kind = _esa_attempt(lambda: Gaia.launch_job(adql).get_results())
        if kind == "ok":
            _cds.breaker.reset(_ESA_HOST)
            return res
        if kind == "unreachable":
            _cds.breaker.trip(_ESA_HOST, "timeout or no connection")
            return None
        logger.warning("ESA sync query failed; retrying as an async job")
    res, kind = _esa_attempt(lambda: Gaia.launch_job_async(adql).get_results())
    if kind == "ok":
        _cds.breaker.reset(_ESA_HOST)
    elif kind == "unreachable":
        _cds.breaker.trip(_ESA_HOST, "timeout or no connection")
    return res


def _esa_first_row(adql):
    """First row of an ESA Gaia archive query as a dict.

    Sync first, as it is several times faster than an async job; async is the
    retry, since ESA rejects sync jobs once its sync queue is full. Returns
    None when the archive fails or is marked down, {} when the query returns
    no rows. Masked cells become None, as ``_col`` returns for a masked
    VizieR cell.
    """
    res = _esa_table(adql)
    if res is None:
        return None
    if len(res) == 0:
        return {}
    row = res[0]
    return {c.lower(): (None if ma.is_masked(row[c]) else row[c])
            for c in res.colnames}


def _gaia_mag_err(flux_over_error, zp_err):
    """VizieR-style Gaia magnitude error from a flux_over_error value."""
    if flux_over_error is None or not np.isfinite(flux_over_error) \
            or flux_over_error <= 0:
        return None
    return float(np.hypot(2.5 / np.log(10) / flux_over_error, zp_err))


def _vizier_gaia_main(g, release="DR3"):
    """Gaia source row -> I/355/gaiadr3 column names.

    For DR4 the archive magnitudes are moved onto the official v3.5 passband
    system (``_DR4_PHOT_OFFSET``) and the per-source ``tentative_parallax_bias``
    is carried as ``PlxBias``. The DR3 saturation and 2/6-parameter G
    corrections of Riello+21 do not apply to DR4 and are not made.
    """
    out = {
        "Source": g.get("source_id"),
        "RA_ICRS": g.get("ra"), "DE_ICRS": g.get("dec"),
        "pmRA": g.get("pmra"), "pmDE": g.get("pmdec"),
        "Plx": g.get("parallax"), "e_Plx": g.get("parallax_error"),
        "RUWE": g.get("ruwe"),
    }
    if release == "DR4":
        out["PlxBias"] = g.get("tentative_parallax_bias")
    for band, col in (("G", "g"), ("BP", "bp"), ("RP", "rp")):
        mag = g.get(f"phot_{col}_mean_mag")
        if release == "DR4":
            mag = _dr4_mag(mag, band)
        out[f"{band}mag"] = mag
        out[f"e_{band}mag"] = _gaia_mag_err(
            g.get(f"phot_{col}_mean_flux_over_error"), _GAIA_ZP_ERR[band])
    return out


def _vizier_gaia_flame(ap):
    """gaiadr3.astrophysical_parameters row -> I/355/paramp FLAME names."""
    out = {}
    for name, col in (("Rad", "radius_flame"), ("Lum", "lum_flame"),
                      ("Mass", "mass_flame"), ("Age", "age_flame")):
        out[f"{name}-Flame"] = ap.get(col)
        out[f"b_{name}-Flame"] = ap.get(f"{col}_lower")
        out[f"B_{name}-Flame"] = ap.get(f"{col}_upper")
    return out


def _vizier_bailer_jones(d):
    """external.gaiaedr3_distance row -> I/352/gedr3dis names."""
    return {"rgeo": d.get("r_med_geo"), "b_rgeo": d.get("r_lo_geo"),
            "B_rgeo": d.get("r_hi_geo")}


def _gaia_dr4_main_adql(source_id):
    """ADQL for the DR4 source row.

    ~3.5 M DR4 sources (many bright binaries) have NULL parallax, proper motion
    and RUWE in gaia_source because their astrometry is published only in the
    NSS tables (DR4 known issue, 2 Dec 2026), so those are COALESCEd in. A
    source can have several nss_two_body_orbit rows: TOP 1 keeps one.
    """
    return (
        "SELECT TOP 1 g.source_id, g.ra, g.dec, "
        "COALESCE(g.pmra, a.pmra, o.pmra) AS pmra, "
        "COALESCE(g.pmdec, a.pmdec, o.pmdec) AS pmdec, "
        "COALESCE(g.parallax, a.parallax, o.parallax) AS parallax, "
        "COALESCE(g.parallax_error, a.parallax_error, o.parallax_error) "
        "AS parallax_error, "
        "COALESCE(g.ruwe, a.ruwe) AS ruwe, "
        "g.tentative_parallax_bias, g.astrometry_origin, "
        "g.phot_g_mean_mag, g.phot_g_mean_flux_over_error, "
        "g.phot_bp_mean_mag, g.phot_bp_mean_flux_over_error, "
        "g.phot_rp_mean_mag, g.phot_rp_mean_flux_over_error "
        "FROM gaiadr4.gaia_source AS g "
        "LEFT JOIN gaiadr4.nss_acceleration_astro AS a "
        "ON a.source_id = g.source_id "
        "LEFT JOIN gaiadr4.nss_two_body_orbit AS o "
        "ON o.source_id = g.source_id "
        f"WHERE g.source_id = {int(source_id)}")


def _gaia_dr4_flame_adql(source_id):
    """ADQL for the DR4 FLAME row (gaiadr4.ap_xp)."""
    cols = ", ".join(f"{c}, {c}_lower, {c}_upper" for c in
                     ("radius_flame", "lum_flame", "mass_flame", "age_flame"))
    return (f"SELECT {cols} FROM gaiadr4.ap_xp "
            f"WHERE source_id = {int(source_id)}")


def _dr4_neighbourhood_adql(*, dr4_id=None, dr3_id=None):
    """ADQL on gaiadr4.dr3_neighbourhood keyed on a DR4 or a DR3 id."""
    if (dr4_id is None) == (dr3_id is None):
        raise ValueError("give exactly one of dr4_id, dr3_id")
    key, val = (("source_id", dr4_id) if dr4_id is not None
                else ("dr3_source_id", dr3_id))
    return ("SELECT source_id, dr3_source_id, angular_distance, "
            "magnitude_difference, proper_motion_propagation, probable_match "
            f"FROM gaiadr4.dr3_neighbourhood WHERE {key} = {int(val)}")


def _pick_neighbour(rows, same_id_match):
    """Select a dr3_neighbourhood row (the rule used everywhere).

    ``rows`` are dicts with source_id, dr3_source_id, angular_distance,
    probable_match. 1: probable_match rows, smallest angular_distance;
    2: else the row whose DR3 and DR4 ids are identical (the known issue that
    breaks proper-motion propagation leaves such stars with probable_match
    false); 3: else None. ``same_id_match(row)`` tests rule 2.
    """
    def ang(r):
        v = r.get("angular_distance")
        return float(v) if v is not None and np.isfinite(v) else np.inf
    prob = [r for r in rows if r.get("probable_match") is not None
            and bool(r["probable_match"]) and not ma.is_masked(r["probable_match"])]
    if prob:
        return min(prob, key=ang)
    same = [r for r in rows if same_id_match(r)]
    return same[0] if same else None


def _neighbour_rows(adql):
    """All rows of a dr3_neighbourhood query as dicts. None when the archive
    fails, [] when there are none."""
    res = _esa_table(adql)
    if res is None:
        return None
    return [{c.lower(): (None if ma.is_masked(r[c]) else r[c])
             for c in res.colnames} for r in res]


def dr4_to_dr3_id(dr4_id):
    """DR3 source_id for a DR4 one via gaiadr4.dr3_neighbourhood.

    DR3 and DR4 ids are not guaranteed identical. Returns the id, {} when no
    DR3 counterpart passes the selection rule (``_pick_neighbour``), None when
    the archive fails.
    """
    rows = _neighbour_rows(_dr4_neighbourhood_adql(dr4_id=dr4_id))
    if rows is None:
        return None
    best = _pick_neighbour(
        rows, lambda r: int(r["dr3_source_id"]) == int(dr4_id))
    return int(best["dr3_source_id"]) if best else {}


def dr3_to_dr4_id(dr3_id):
    """DR4 source_id for a DR3 one (reverse of ``dr4_to_dr3_id``, same rule)."""
    rows = _neighbour_rows(_dr4_neighbourhood_adql(dr3_id=dr3_id))
    if rows is None:
        return None
    best = _pick_neighbour(
        rows, lambda r: int(r["source_id"]) == int(dr3_id))
    return int(best["source_id"]) if best else {}


def _esa_gaia_main(source_id, release="DR3"):
    """Gaia source row from ESA, VizieR-named. None on failure, {} if absent."""
    if release == "DR4":
        g = _esa_first_row(_gaia_dr4_main_adql(source_id))
        return _vizier_gaia_main(g, "DR4") if g else g
    g = _esa_first_row(
        "SELECT source_id, ra, dec, pmra, pmdec, parallax, parallax_error, "
        "ruwe, phot_g_mean_mag, phot_g_mean_flux_over_error, "
        "phot_bp_mean_mag, phot_bp_mean_flux_over_error, "
        "phot_rp_mean_mag, phot_rp_mean_flux_over_error "
        f"FROM gaiadr3.gaia_source WHERE source_id = {int(source_id)}")
    return _vizier_gaia_main(g) if g else g


def _esa_gaia_flame(source_id, release="DR3"):
    """FLAME row from ESA, VizieR-named. None on failure, {} if absent."""
    if release == "DR4":
        ap = _esa_first_row(_gaia_dr4_flame_adql(source_id))
        return _vizier_gaia_flame(ap) if ap else ap
    cols = ", ".join(f"{c}, {c}_lower, {c}_upper" for c in
                     ("radius_flame", "lum_flame", "mass_flame", "age_flame"))
    ap = _esa_first_row(
        f"SELECT {cols} FROM gaiadr3.astrophysical_parameters "
        f"WHERE source_id = {int(source_id)}")
    return _vizier_gaia_flame(ap) if ap else ap


def _bj_distance(row):
    """(distance, error) in pc from a Bailer-Jones row, or None when a value
    is masked, missing or not finite. The error is the wider half of the
    16-84 interval."""
    vals = [_col(row, k) for k in ("rgeo", "b_rgeo", "B_rgeo")]
    if any(v is None for v in vals):
        return None
    try:
        dist, lo, hi = (float(v) for v in vals)
    except (TypeError, ValueError):
        return None
    if not (np.all(np.isfinite([dist, lo, hi])) and dist > 0):
        return None
    return dist, max(dist - lo, hi - dist)


def _esa_bailer_jones(source_id):
    """Bailer-Jones EDR3 distance row from ESA, VizieR-named."""
    d = _esa_first_row(
        "SELECT r_med_geo, r_lo_geo, r_hi_geo FROM external.gaiaedr3_distance "
        f"WHERE source_id = {int(source_id)}")
    return _vizier_bailer_jones(d) if d else d


def _esa_cone_source_id(ra, dec, radius_deg, release="DR3"):
    """Nearest Gaia source_id within radius_deg from ESA (gaiadr4.gaia_source
    for DR4, gaiadr3.gaia_source for DR3).

    None on failure, {} when no source is within the radius.
    """
    table = "gaiadr4" if release == "DR4" else "gaiadr3"
    row = _esa_first_row(
        "SELECT source_id, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) "
        f"AS ang_sep FROM {table}.gaia_source "
        "WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) ORDER BY ang_sep ASC")
    return int(row["source_id"]) if row else row


def _resolve_source_id(coord, radius, release="DR3"):
    """Nearest Gaia source_id to ``coord`` within ``radius`` (Quantity).

    ``release`` "DR4" is resolved on the ESA archive only (VizieR has no DR4
    catalogue). For DR3 the single resolver is VizieR first (mirrors and breaker via MirroredVizier,
    cone sorted by separation), the ESA archive only when VizieR fails.
    Returns None when no source lies within the radius. Raises GaiaQueryError
    when VizieR and ESA both fail, so "service down" is never confused with
    "no source here".
    """
    if release == "DR4":
        sid = _esa_cone_source_id(coord.ra.deg, coord.dec.deg,
                                  radius.to(u.deg).value, "DR4")
        if sid is None:
            raise GaiaQueryError(
                f"Gaia DR4 source resolution failed at ({coord.ra.deg:.5f}, "
                f"{coord.dec.deg:.5f}); the ESA archive is unreachable, which "
                f"is not the same as no source being there")
        return sid or None
    cats = _with_timeout(
        _cds.MirroredVizier(columns=["Source", "+_r"]).query_region,
        coord, radius=radius, catalog="I/355/gaiadr3",
    )
    if cats is not None and not _mirror_empty(cats):
        if len(cats) == 0 or len(cats[0]) == 0:
            return None
        cats[0].sort("_r")
        return int(cats[0]["Source"][0])
    logger.warning("VizieR Gaia cone %s; trying the ESA archive",
                   "failed" if cats is None else "was empty on a mirror")
    sid = _esa_cone_source_id(coord.ra.deg, coord.dec.deg,
                              radius.to(u.deg).value)
    if sid is None:
        raise GaiaQueryError(
            f"Gaia source resolution failed on VizieR and the ESA archive "
            f"at ({coord.ra.deg:.5f}, {coord.dec.deg:.5f}); the services are "
            f"unreachable, which is not the same as no source being there")
    return sid or None


from ._qc import (
    _col,
    _qc_2mass_band,
    _qc_galex_band,
    _qc_mag,
    _qc_ps1,
    _qc_sdss,
    _qc_skymapper,
    _qc_wise_band,
    _qc_wise_extended,
)


# ── Band index maps ─────────────────────────────────────────────

_2MASS_BAND_IDX = {"2MASS_J": 0, "2MASS_H": 1, "2MASS_Ks": 2}
_WISE_BAND_IDX = {"WISE_RSR_W1": 0, "WISE_RSR_W2": 1}


# ── Catalog registry ────────────────────────────────────────────

_CATALOGS = {
    "Gaia": CatalogDef(
        vizier_id="I/355/gaiadr3",
        bands=(
            MagSpec("Gmag", "e_Gmag", "Gaia_G"),
            MagSpec("BPmag", "e_BPmag", "Gaia_BP"),
            MagSpec("RPmag", "e_RPmag", "Gaia_RP"),
        ),
    ),
    "2MASS": CatalogDef(
        vizier_id="II/246/out",
        bands=(
            MagSpec("Jmag", "e_Jmag", "2MASS_J"),
            MagSpec("Hmag", "e_Hmag", "2MASS_H"),
            MagSpec("Kmag", "e_Kmag", "2MASS_Ks"),
        ),
        xmatch_table="tmass_psc_xsc",
        xmatch_id_cols=("2MASS", "_2MASS", "_2M"),
    ),
    "Wise": CatalogDef(
        vizier_id="II/328/allwise",
        bands=(
            MagSpec("W1mag", "e_W1mag", "WISE_RSR_W1"),
            MagSpec("W2mag", "e_W2mag", "WISE_RSR_W2"),
        ),
        xmatch_table="allwise",
        xmatch_id_cols=("AllWISE",),
    ),
    "Pan-STARRS": CatalogDef(
        vizier_id="II/349/ps1",
        bands=(
            MagSpec("gmag", "e_gmag", "PS1_g"),
            MagSpec("rmag", "e_rmag", "PS1_r"),
            MagSpec("imag", "e_imag", "PS1_i"),
            MagSpec("zmag", "e_zmag", "PS1_z"),
            MagSpec("ymag", "e_ymag", "PS1_y"),
        ),
        xmatch_table="panstarrs1",
        xmatch_id_cols=("objID",),
        qc=_qc_ps1,
    ),
    "SDSS": CatalogDef(
        vizier_id="V/147/sdss12",
        bands=(
            MagSpec("umag", "e_umag", "SDSS_u"),
            MagSpec("gmag", "e_gmag", "SDSS_g"),
            MagSpec("rmag", "e_rmag", "SDSS_r"),
            MagSpec("imag", "e_imag", "SDSS_i"),
            MagSpec("zmag", "e_zmag", "SDSS_z"),
        ),
        xmatch_table="sdssdr13",
        xmatch_id_cols=("objID",),
        qc=_qc_sdss,
    ),
    "TYCHO2": CatalogDef(
        vizier_id="I/259/tyc2",
        bands=(
            MagSpec("BTmag", "e_BTmag", "TYCHO_B_MvB"),
            MagSpec("VTmag", "e_VTmag", "TYCHO_V_MvB"),
        ),
        xmatch_table="tycho2tdsc_merge",
    ),
    "APASS": CatalogDef(
        vizier_id=None,
        bands=(
            MagSpec("vmag", "e_vmag", "GROUND_JOHNSON_V"),
            MagSpec("bmag", "e_bmag", "GROUND_JOHNSON_B"),
            MagSpec("g_mag", "e_g_mag", "SDSS_g"),
            MagSpec("r_mag", "e_r_mag", "SDSS_r"),
            MagSpec("i_mag", "e_i_mag", "SDSS_i"),
        ),
        xmatch_table="apassdr9",
    ),
    "SkyMapper": CatalogDef(
        vizier_id=None,
        bands=(
            MagSpec("u_psf", "e_u_psf", "SkyMapper_u"),
            MagSpec("v_psf", "e_v_psf", "SkyMapper_v"),
            MagSpec("g_psf", "e_g_psf", "SkyMapper_g"),
            MagSpec("r_psf", "e_r_psf", "SkyMapper_r"),
            MagSpec("i_psf", "e_i_psf", "SkyMapper_i"),
            MagSpec("z_psf", "e_z_psf", "SkyMapper_z"),
        ),
        xmatch_table="skymapperdr2",
        xmatch_id_cols=("ObjectId", "object_id"),
        qc=_qc_skymapper,
    ),
    "TESS": CatalogDef(
        vizier_id=None,
        bands=(MagSpec("Tmag", "e_Tmag", "TESS"),),
    ),
    "GALEX": CatalogDef(
        vizier_id="II/312/ais",
        bands=(
            MagSpec("FUV", "e_FUV", "GALEX_FUV"),
            MagSpec("NUV", "e_NUV", "GALEX_NUV"),
        ),
    ),
    "GLIMPSE": CatalogDef(
        vizier_id="II/293/glimpse",
        bands=(
            MagSpec("_3.6mag", "e_3.6mag", "SPITZER_IRAC_36"),
            MagSpec("_4.5mag", "e_4.5mag", "SPITZER_IRAC_45"),
        ),
        xmatch_id_cols=("2MASS", "_2MASS", "_2M", "Designation"),
    ),
}

# Standard catalogs: VizieR cone search + crossmatched ID match
_STANDARD_CATALOGS = ("2MASS", "Wise", "Pan-STARRS", "SDSS", "TYCHO2", "GLIMPSE")

# VizieR XMatch fallback config: catalog_name -> (vizier_cat, id_cols)
_XMATCH_CONFIG = {
    "2MASS": ("vizier:II/246/out", ("2MASS", "_2MASS", "_2M")),
    "Wise": ("vizier:II/328/allwise", ("AllWISE",)),
    "Pan-STARRS": ("vizier:II/349/ps1", ("objID",)),
    "SDSS": ("vizier:V/147/sdss12", ("objID",)),
    "TYCHO2": ("vizier:I/259/tyc2", None),
    "APASS": ("vizier:II/336/apass9", None),
}

# Catalogs only available via VizieR cone search (not XMatch)
_CONE_ONLY_FALLBACK = {
    "RAVE": ("III/283/madera", ("ObsID",)),
    "SkyMapper": ("II/379", ("ObjectId", "object_id")),
}

# ── Constants ────────────────────────────────────────────────────

_PLX_ZEROPOINT = 0.037  # Lindegren+21 parallax zero-point (mas), DR3 only
# Systematic floor (mas), added in quadrature. DR4 publishes none, so the DR3
# floor is kept for both releases.
_PLX_SYS_ERR = 0.02

_RELEASES = ("DR3", "DR4")

# DR4 archive magnitudes were made with the provisional v3.4 passbands; adding
# these puts them on the official v3.5 DR4 system (DR4 docs 5.4.2.3, eqs
# 5.26-5.28). DR4 publishes no photometric zero-point uncertainties, so the
# DR3 Riello+21 terms in _GAIA_ZP_ERR stay as the error floor. The DR3
# saturation (G < 8) and 2/6-parameter G corrections, and the C* excess-factor
# filter (phot_bp_rp_excess_factor does not exist in DR4), are DR3-calibrated
# and are not applied to DR4.
_DR4_PHOT_OFFSET = {"G": 0.0036, "BP": 0.0060, "RP": 0.0}


def _normalize_release(release):
    """Validate a Gaia data release name; returns "DR3" or "DR4"."""
    rel = str(release).upper()
    if rel not in _RELEASES:
        raise ValueError(f"release must be one of {_RELEASES}, got {release!r}")
    return rel


def _dr4_mag(mag, band):
    """DR4 archive magnitude on the official v3.5 passband system."""
    if mag is None or not np.isfinite(mag):
        return mag
    return float(mag) + _DR4_PHOT_OFFSET[band]


def _corrected_parallax(plx, release="DR3", bias=None):
    """Zero-point corrected parallax (mas), or None.

    DR3: Lindegren+21 global offset, plx + 0.037. DR4: the per-source
    ``tentative_parallax_bias`` is subtracted (Lindegren+26 recipe; DR4 docs:
    "to be subtracted from parallax"). With no bias published for a DR4 source
    the parallax is returned uncorrected and a warning is logged.
    """
    if plx is None:
        return None
    if release == "DR4":
        if bias is None or not np.isfinite(bias):
            logger.warning("Gaia DR4 tentative_parallax_bias missing; "
                           "parallax left uncorrected")
            return float(plx)
        return float(plx) - float(bias)
    return float(plx) + _PLX_ZEROPOINT


# ── Librarian ────────────────────────────────────────────────────


class Librarian:
    """Automated photometry and astrometry retrieval for isochrone fitting.

    Uses Gaia DR3 best_neighbour tables for catalog crossmatching,
    with VizieR XMatch fallback when Gaia TAP is unavailable.

    Parameters
    ----------
    ra, dec : float
        Right ascension and declination in degrees.
    gaia_id : int, optional
        Gaia source_id of ``release`` (skips cone search if provided).
    release : {"DR4", "DR3"}
        Gaia data release for the source row, parallax, photometry and FLAME
        parameters (default "DR4", read from the ESA archive; "DR3" uses
        VizieR with the ESA archive as fallback). Crossmatch tables and
        Bailer-Jones distances exist only for DR3, so a DR4 run maps its id to
        the DR3 one through gaiadr4.dr3_neighbourhood for those lookups.
    radius : float
        Search radius in arcseconds (default 3).
    ignore : sequence of str
        Catalog names to skip (e.g. ["SDSS", "APASS"]).
    verbose : bool
        Print retrieval summary.
    """

    def __init__(
        self,
        ra: float,
        dec: float,
        *,
        gaia_id: int | None = None,
        release: str = "DR4",
        radius: float = 3.0,
        ignore: Sequence[str] = (),
        verbose: bool = True,
        feh_source: str = "hypatia",
        hypatia_statistic: str = "median",
        hypatia_uncertainty: str = "std",
        hypatia_solarnorm: str = "asplund09",
        feh_floor: float = 0.10,
    ):
        self.gaia_release = _normalize_release(release)
        self.ra = ra
        self.dec = dec
        self._search_radius = radius * u.arcsec
        self._coord = SkyCoord(ra=ra, dec=dec, unit="deg")
        self._ignore = set(ignore)
        # [Fe/H] prior configuration.
        #   feh_source: "hypatia" -> Hypatia first (Teff/logg/[Fe/H] if all three,
        #               else its [Fe/H] over the survey chain); "survey" -> surveys only.
        self._feh_source = feh_source
        self._hypatia_statistic = hypatia_statistic
        self._hypatia_uncertainty = hypatia_uncertainty
        self._hypatia_solarnorm = hypatia_solarnorm
        self._feh_floor = feh_floor

        self._magnitudes: dict[str, tuple[float, float]] = {}
        self._gaia_id: int | None = gaia_id
        # DR3 id for the DR3-keyed lookups (best_neighbour, Bailer-Jones,
        # LAMOST/APOGEE/Hypatia, TIC); equal to _gaia_id for release DR3.
        self._dr3_id: int | None = None
        self._plx_bias: float | None = None
        self._ids: dict[str, str | int | None] = {}
        self._parallax: float | None = None
        self._parallax_e: float | None = None
        self._ruwe: float | None = None
        self._teff: float | None = None
        self._teff_e: float | None = None
        self._radius_flame: float | None = None
        self._radius_flame_e: float | None = None
        self._luminosity: float | None = None
        self._luminosity_e: float | None = None
        self._mass: float | None = None
        self._mass_e: float | None = None
        self._age: float | None = None
        self._age_e: float | None = None
        self._distance: float | None = None
        self._distance_e: float | None = None
        self._spectroscopic_params: dict | None = None
        self._tic_id: int | None = None
        self._kic_id: int | None = None
        self.Av: float | None = None
        # Queries that errored or timed out (see _query_failed).
        self.failed_queries: list[str] = []

        self._resolve_gaia_id()
        self._resolve_dr3_id()
        self._query_gaia_params()
        self._query_crossmatches()
        self._query_bailer_jones()
        self._fetch_photometry()
        self._impute_zero_errors()
        self._query_spectroscopic_priors()
        self._query_extinction()

        if verbose:
            self._print_summary()

    # ── Gaia ID resolution ───────────────────────────────────────

    def _resolve_gaia_id(self):
        """Find the Gaia source_id if not provided (see ``_resolve_source_id``).

        Raises GaiaQueryError when VizieR and ESA both fail; a position with
        no Gaia source leaves ``_gaia_id`` None.
        """
        if self._gaia_id is not None:
            return
        rel = self.gaia_release
        self._gaia_id = _resolve_source_id(
            self._coord, self._search_radius, rel)
        if self._gaia_id is None:
            logger.warning("No Gaia %s source within search radius", rel)
        else:
            logger.info("Resolved Gaia %s ID: %d", rel, self._gaia_id)

    def _resolve_dr3_id(self):
        """Set ``_dr3_id``, the id for every DR3-keyed lookup.

        Release DR3: the id itself. Release DR4: gaiadr4.dr3_neighbourhood with
        the selection rule of ``_pick_neighbour``; with no DR3 counterpart (or
        the archive failing) those lookups are skipped.
        """
        if self._gaia_id is None:
            return
        if self.gaia_release == "DR3":
            self._dr3_id = self._gaia_id
            return
        dr3 = dr4_to_dr3_id(self._gaia_id)
        if dr3 is None:
            self._query_failed("Gaia DR3 id (dr3_neighbourhood)")
        elif not dr3:
            logger.warning("Gaia DR4 %d has no DR3 counterpart; DR3-keyed "
                           "lookups (crossmatches, Bailer-Jones, spectroscopic "
                           "catalogues) are skipped", self._gaia_id)
        else:
            self._dr3_id = dr3
            if dr3 != self._gaia_id:
                logger.info("Gaia DR4 %d is DR3 %d", self._gaia_id, dr3)

    # ── Gaia stellar parameters ──────────────────────────────────

    def _query_gaia_params(self):
        """Query Gaia for parallax, photometry, and FLAME params.

        DR4 (the default) is read from the ESA archive only; there is no DR4
        on VizieR and no silent fallback to DR3 values. DR3 reads VizieR with
        the ESA archive as fallback.
        """
        if self._gaia_id is None:
            return
        rel = self.gaia_release

        if rel == "DR4":
            main = _esa_gaia_main(self._gaia_id, "DR4")
            main_cats = None
        else:
            main_cats = _with_timeout(
                Vizier.query_constraints,
                catalog="I/355/gaiadr3", Source=str(self._gaia_id),
            )
        if rel == "DR4":
            pass
        elif main_cats is not None and len(main_cats) and len(main_cats[0]):
            main = main_cats[0][0]
        else:
            # VizieR failed or returned no row for a known source_id: read the
            # row from the ESA Gaia archive instead.
            logger.warning("VizieR Gaia DR3 query failed for %d; trying the "
                           "ESA archive", self._gaia_id)
            main = _esa_gaia_main(self._gaia_id)
        if main is None:
            self._query_failed(f"Gaia {rel}")
            return
        if not main:
            logger.warning("Gaia %s source %d not found", rel, self._gaia_id)
            return

        # FLAME astrophysical parameters table
        if rel == "DR4":
            ap = _esa_gaia_flame(self._gaia_id, "DR4") or None
            ap_cats = None
        else:
            ap_cats = _with_timeout(
                Vizier.query_constraints,
                catalog="I/355/paramp", Source=str(self._gaia_id),
            )
        if rel == "DR4":
            pass
        elif ap_cats is None or _mirror_empty(ap_cats):
            ap = _esa_gaia_flame(self._gaia_id) or None
        else:
            ap = ap_cats[0][0] if len(ap_cats) and len(ap_cats[0]) else None

        # Parallax: DR3 Lindegren+21 offset; DR4 minus tentative_parallax_bias
        plx = _col(main, "Plx")
        plx_e = _col(main, "e_Plx")
        if rel == "DR4":
            self._plx_bias = _col(main, "PlxBias")
        if plx is not None:
            self._parallax = _corrected_parallax(plx, rel, self._plx_bias)
            if plx_e is not None:
                self._parallax_e = np.sqrt(float(plx_e) ** 2 + _PLX_SYS_ERR**2)

        # RUWE > 1.4 flags an astrometric non-single source (unresolved binary or
        # companion). Gaia then blends the combined light, so the photometric
        # luminosity -- and any radius/age inferred from it -- is inflated.
        # LACHESIS fits a single star, so warn loudly.
        ruwe = _col(main, "RUWE")
        if ruwe is not None:
            self._ruwe = float(ruwe)
            if self._ruwe > 1.4:
                from termcolor import colored
                print(colored(
                    f"\t\t\tWARNING: Gaia RUWE = {self._ruwe:.2f} > 1.4 -- likely an "
                    f"unresolved binary; the photometric luminosity (and the radius/"
                    f"age derived from it) may be inflated. LACHESIS fits a single "
                    f"star.", "red"))

        # Gaia GSP-Phot Teff is intentionally NOT extracted as a likelihood
        # prior. The photometric SED already constrains Teff via BC tables;
        # injecting GSP-Phot as a separate observable double-counts the
        # information and pins to the sampler-percentile width (formal σ
        # ≈ 1-5 K) which is ~100x narrower than the actual systematic vs
        # spectroscopy (Andrae+23 quotes ±100-200 K). Spectroscopic priors
        # used by LACHESIS are [Fe/H] (and optionally logg), Teff is
        # output, not input.

        # FLAME radius, 5x error inflation (ARIADNE convention to avoid
        # over-constraining from crude FLAME estimates)
        rad = _col(ap, "Rad-Flame") if ap is not None else None
        if rad is not None:
            self._radius_flame = float(rad)
            lo = _col(ap, "b_Rad-Flame")
            hi = _col(ap, "B_Rad-Flame")
            if lo is not None and hi is not None:
                self._radius_flame_e = 5 * max(
                    abs(float(rad) - float(lo)), abs(float(hi) - float(rad))
                )

        # FLAME luminosity
        lum = _col(ap, "Lum-Flame") if ap is not None else None
        if lum is not None:
            self._luminosity = float(lum)
            lo = _col(ap, "b_Lum-Flame")
            hi = _col(ap, "B_Lum-Flame")
            if lo is not None and hi is not None:
                self._luminosity_e = max(
                    abs(float(lum) - float(lo)), abs(float(hi) - float(lum))
                )

        # FLAME mass
        mass_v = _col(ap, "Mass-Flame") if ap is not None else None
        if mass_v is not None:
            self._mass = float(mass_v)
            lo = _col(ap, "b_Mass-Flame")
            hi = _col(ap, "B_Mass-Flame")
            if lo is not None and hi is not None:
                self._mass_e = max(
                    abs(float(mass_v) - float(lo)), abs(float(hi) - float(mass_v))
                )

        # FLAME age
        age_v = _col(ap, "Age-Flame") if ap is not None else None
        if age_v is not None:
            self._age = float(age_v)
            lo = _col(ap, "b_Age-Flame")
            hi = _col(ap, "B_Age-Flame")
            if lo is not None and hi is not None:
                self._age_e = max(
                    abs(float(age_v) - float(lo)), abs(float(hi) - float(age_v))
                )

        # Gaia photometry
        for band in _CATALOGS["Gaia"].bands:
            mag_v = _col(main, band.col)
            err_v = _col(main, band.err_col)
            if _qc_mag(mag_v, err_v):
                self._add_mag(
                    band.pyphot,
                    float(mag_v),
                    float(err_v) if err_v is not None else 0.0,
                )

    # ── Gaia TAP crossmatch ──────────────────────────────────────

    def _query_crossmatches(self):
        """Query Gaia DR3 best_neighbour tables for external catalog IDs.

        The best_neighbour tables exist only in gaiadr3, so they are keyed on
        the DR3 id (``self._dr3_id``), which for a DR4 run comes from
        gaiadr4.dr3_neighbourhood. Without a DR3 id they are skipped.
        """
        if self._gaia_id is not None:
            self._ids["Gaia"] = self._gaia_id
        if self._dr3_id is None:
            return
        tap_down = _cds.breaker.is_down(_ESA_HOST)
        xmatch_needed = []

        for cat_name, cat_def in _CATALOGS.items():
            if cat_name == "Gaia":
                continue
            if cat_name in self._ignore:
                self._ids[cat_name] = None
                continue
            if cat_def.xmatch_table is None:
                continue

            if tap_down:
                xmatch_needed.append(cat_name)
                continue

            query = (
                f"SELECT xmatch.original_ext_source_id "
                f"FROM gaiadr3.{cat_def.xmatch_table}_best_neighbour AS xmatch "
                f"WHERE xmatch.source_id = {int(self._dr3_id)}"
            )

            result = _esa_table(query, sync_first=False)
            if result is None:
                tap_down = True
                xmatch_needed.append(cat_name)
                self._ids[cat_name] = None
            elif len(result) > 0:
                self._ids[cat_name] = result[0][0]
            else:
                self._ids[cat_name] = None
                logger.info("No %s crossmatch for Gaia %d", cat_name, self._dr3_id)

        if xmatch_needed:
            logger.warning(
                "Gaia TAP down, falling back to VizieR XMatch for: %s", xmatch_needed
            )
            self._xmatch_fallback(xmatch_needed)

    def _xmatch_fallback(self, catalogs_needed):
        """Recover catalog IDs via VizieR XMatch when Gaia TAP is down."""
        region = CircleSkyRegion(self._coord, radius=self._search_radius)

        for cat_name in catalogs_needed:
            if cat_name in self._ignore:
                continue

            # Cone-only fallback (RAVE, SkyMapper, not on XMatch server)
            if cat_name in _CONE_ONLY_FALLBACK:
                viz_cat, id_cols = _CONE_ONLY_FALLBACK[cat_name]
                result = _with_timeout(
                    Vizier.query_region,
                    self._coord, radius=self._search_radius, catalog=viz_cat,
                )
                if result is None:
                    self._ids[cat_name] = None
                    self._query_failed(f"{cat_name} ID")
                    continue
                if not result or len(result[0]) == 0:
                    self._ids[cat_name] = None
                    continue
                result[0].sort("_r")
                row = result[0][0]
                found = next(
                    (_col(row, c) for c in id_cols if c in result[0].colnames),
                    None,
                )
                self._ids[cat_name] = found
                continue

            if cat_name not in _XMATCH_CONFIG:
                # Gaia TAP failed and this catalogue has no other ID route.
                self._query_failed(f"{cat_name} ID")
                continue

            vizier_cat, id_cols = _XMATCH_CONFIG[cat_name]

            xm = _with_timeout(
                _xmatch,
                cat1="vizier:I/355/gaiadr3",
                cat2=vizier_cat,
                max_distance=self._search_radius,
                area=region,
            )
            try:
                if xm is None:
                    # The Gaia TAP lookup already failed; without this ID the
                    # catalogue's photometry is never fetched.
                    self._ids[cat_name] = None
                    self._query_failed(f"{cat_name} ID")
                    continue
                if len(xm) == 0:
                    self._ids[cat_name] = None
                    continue

                xm.sort("angDist")
                row = xm[0]
                if "Source" in xm.colnames:
                    src_mask = xm["Source"] == self._dr3_id
                    if src_mask.sum() > 0:
                        row = xm[src_mask][0]

                # Pattern B: APASS, extract mags directly from XMatch row
                if cat_name == "APASS":
                    self._ids["APASS"] = "xmatch_done"
                    for band in _CATALOGS["APASS"].bands:
                        if band.pyphot in self._magnitudes:
                            continue
                        mag_v = _col(row, band.col)
                        err_v = _col(row, band.err_col)
                        if _qc_mag(mag_v, err_v):
                            err_f = float(err_v) if err_v is not None else 0.0
                            self._add_mag(band.pyphot, float(mag_v), err_f)
                    continue

                # Tycho-2: composite TYC1-TYC2-TYC3 ID
                if cat_name == "TYCHO2":
                    try:
                        tyc_id = (
                            f"{int(row['TYC1'])}-{int(row['TYC2'])}-{int(row['TYC3'])}"
                        )
                        self._ids["TYCHO2"] = tyc_id
                    except (KeyError, ValueError):
                        self._ids["TYCHO2"] = None
                    continue

                # Pattern A: extract ID from first matching column
                if id_cols is not None:
                    found = next(
                        (_col(row, c) for c in id_cols if c in xm.colnames),
                        None,
                    )
                    self._ids[cat_name] = found
                else:
                    self._ids[cat_name] = None

            except Exception as e:
                logger.warning("XMatch fallback failed for %s: %s", cat_name, e)
                self._ids[cat_name] = None
                self._query_failed(f"{cat_name} ID")

    # ── Bailer-Jones distance ────────────────────────────────────

    def _query_bailer_jones(self):
        """Query Bailer-Jones EDR3 geometric distance (ESA archive fallback)."""
        if self._dr3_id is None:
            return
        res = _with_timeout(
            Vizier.query_constraints,
            catalog="I/352/gedr3dis", Source=str(self._dr3_id),
        )
        row = None
        if res is not None and not _mirror_empty(res):
            row = res[0][0] if len(res) and len(res[0]) else {}
        if row is None or (row and _bj_distance(row) is None):
            # VizieR failed, a mirror's empty answer needs confirming, or the
            # row has masked or non-finite values: read it from ESA.
            row = _esa_bailer_jones(self._dr3_id)
        if row is None:
            self._query_failed("Bailer-Jones distance")
            return
        if not row:
            return
        d = _bj_distance(row)
        if d is None:
            logger.warning("Bailer-Jones distance for %d is masked or not "
                           "finite; none used", self._dr3_id)
            return
        self._distance, self._distance_e = d

    def _query_failed(self, what):
        """Record a query that errored or timed out.

        Its data is missing from this star, which is not the same as the
        source being absent from the catalogue. Callers that need complete
        inputs (batch runs) check ``failed_queries`` before fitting.
        """
        self.failed_queries.append(what)
        logger.warning("%s query failed: its data is missing, not absent", what)

    # ── Photometry retrieval ─────────────────────────────────────

    def _fetch_photometry(self):
        """Dispatch photometry retrieval for all catalogs."""
        if self._dr3_id is None:
            return

        # Bulk VizieR cone search for standard catalogs
        viz_ids = [
            _CATALOGS[name].vizier_id
            for name in _STANDARD_CATALOGS
            if name not in self._ignore
            and _CATALOGS[name].vizier_id is not None
            and self._ids.get(name) is not None
        ]
        cats = {}
        if viz_ids:
            result = _with_timeout(
                Vizier.query_region,
                self._coord, radius=self._search_radius, catalog=viz_ids,
            )
            if result is None:
                # One unparseable table fails the whole bulk query (the CfA
                # mirror sent a malformed AllWISE VOTable on 2026-11-13, which
                # silently cost every star its 2MASS, WISE and Tycho bands).
                # Ask per catalogue so the rest survive; record what fails.
                result = {}
                for vid in viz_ids:
                    one = _with_timeout(
                        Vizier.query_region,
                        self._coord, radius=self._search_radius, catalog=vid,
                    )
                    if one is None:
                        self._query_failed(vid)
                        continue
                    for key in one.keys():
                        result[key] = one[key]
            if result:
                cats = result

        for cat_name in _STANDARD_CATALOGS:
            if cat_name in self._ignore:
                continue
            ext_id = self._ids.get(cat_name)
            if ext_id is None:
                continue
            self._fetch_standard(cat_name, _CATALOGS[cat_name], cats, ext_id)

        if "TESS" not in self._ignore:
            self._fetch_tess()
        if "APASS" not in self._ignore:
            self._fetch_apass()
        if "SkyMapper" not in self._ignore:
            self._fetch_skymapper()
        if "GALEX" not in self._ignore:
            self._fetch_galex()
        if "MERMILLIOD" not in self._ignore:
            self._fetch_mermilliod()
        if "STROMGREN" not in self._ignore:
            self._fetch_stromgren()

    def _crossmatched_but_missing(self, cat_name, cat_def):
        """The star has a crossmatched ID in this catalogue but the VizieR
        answer holds no such row.

        From CDS that can be a real positional miss (high proper motion). From
        a mirror it is the mirror's false empty answer (see
        ``_cds._empty_votable``), so it is recorded as a failed query.
        """
        if cat_def.vizier_id in self.failed_queries:
            return  # already recorded by the per-catalogue retry
        if _cds.breaker.is_down(_PRIMARY_VIZIER):
            self._query_failed(f"{cat_def.vizier_id} (mirror answer lacks the "
                               f"crossmatched {cat_name} source)")
        else:
            logger.info("No VizieR data for %s", cat_name)

    def _fetch_standard(self, cat_name, cat_def, cats, ext_id):
        """Fetch photometry from VizieR results, filtered by crossmatched ID."""
        if cat_def.vizier_id is None:
            return

        try:
            cat = cats[cat_def.vizier_id]
            cat.sort("_r")
        except (TypeError, KeyError):
            self._crossmatched_but_missing(cat_name, cat_def)
            return

        # Filter by crossmatched ID
        if cat_name == "TYCHO2":
            try:
                tyc1, tyc2, tyc3 = str(ext_id).split("-")
                mask = (
                    (cat["TYC1"] == int(tyc1))
                    & (cat["TYC2"] == int(tyc2))
                    & (cat["TYC3"] == int(tyc3))
                )
            except (ValueError, KeyError):
                return
        elif cat_name == "GLIMPSE":
            tmass_id = self._ids.get("2MASS")
            if tmass_id is None:
                return
            id_cols = cat_def.xmatch_id_cols or ()
            col_name = next((c for c in id_cols if c in cat.colnames), None)
            if col_name is None:
                return
            mask = cat[col_name] == tmass_id
        else:
            id_cols = cat_def.xmatch_id_cols or ()
            col_name = next((c for c in id_cols if c in cat.colnames), None)
            if col_name is None:
                return
            mask = cat[col_name] == ext_id

        matched = cat[mask]
        if len(matched) == 0:
            self._crossmatched_but_missing(cat_name, cat_def)
            return
        row = matched[0]

        # Catalog-level QC
        if cat_def.qc is not None and not cat_def.qc(row):
            logger.info("%s failed catalog QC", cat_name)
            return

        # WISE extended source check
        if cat_name == "Wise" and not _qc_wise_extended(row):
            logger.info("WISE source is extended, skipping")
            return

        for band in cat_def.bands:
            if band.pyphot in self._magnitudes:
                continue

            # Per-band QC
            if band.pyphot in _2MASS_BAND_IDX:
                if not _qc_2mass_band(row, _2MASS_BAND_IDX[band.pyphot]):
                    continue
            if band.pyphot in _WISE_BAND_IDX:
                if not _qc_wise_band(row, _WISE_BAND_IDX[band.pyphot]):
                    continue

            mag_v = _col(row, band.col)
            err_v = _col(row, band.err_col)
            if not _qc_mag(mag_v, err_v):
                continue

            err_f = float(err_v) if err_v is not None else 0.0
            self._add_mag(band.pyphot, float(mag_v), err_f)

    def _tic_from_vizier(self):
        """The TIC-8 row from VizieR after MAST failed; None when there is
        none. Every Gaia source is in TIC-8, so a miss while CDS is down is
        the mirror's false empty and is recorded as a failed query, like a
        VizieR failure."""
        try:
            row = _cds.tic_from_vizier(self._coord, self._search_radius,
                                       self._dr3_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("TIC failed on MAST and on VizieR: %s", exc)
            self._query_failed("TIC")
            return None
        if row is None:
            if _cds.breaker.is_down(_PRIMARY_VIZIER):
                self._query_failed("TIC")
            return None
        logger.info("TIC served by VizieR %s (MAST failed)", _cds.TIC_VIZIER)
        return row

    def _fetch_tess(self):
        """Query TESS TIC via MAST, crossmatched on Gaia ID; TIC-8 from
        VizieR when MAST fails (see ``_cds.tic_from_vizier``)."""
        result = _with_timeout(
            Catalogs.query_region,
            self._coord, radius=self._search_radius, catalog="TIC",
        )
        if result is None:
            row = self._tic_from_vizier()
            if row is None:
                return
        else:
            if len(result) == 0:
                return
            result.sort("dstArcSec")
            gaia_mask = result["GAIA"] == str(self._dr3_id)
            matched = result[gaia_mask]
            if len(matched) == 0:
                return
            row = matched[0]

        if _col(row, "objType") != "STAR":
            return

        self._tic_id = int(row["ID"])
        kic = _col(row, "KIC")
        if kic is not None:
            self._kic_id = int(kic)

        band = _CATALOGS["TESS"].bands[0]
        if band.pyphot in self._magnitudes:
            return

        mag_v = _col(row, band.col)
        err_v = _col(row, band.err_col)
        if _qc_mag(mag_v, err_v):
            err_f = float(err_v) if err_v is not None else 0.0
            self._add_mag(band.pyphot, float(mag_v), err_f)

    def _fetch_apass(self):
        """Query APASS via Gaia TAP external.apassdr9 table."""
        apass_id = self._ids.get("APASS")
        if apass_id is None or apass_id == "xmatch_done":
            return

        query = (
            "SELECT apass.vmag, apass.e_vmag, "
            "apass.bmag, apass.e_bmag, "
            "apass.g_mag, apass.e_g_mag, "
            "apass.r_mag, apass.e_r_mag, "
            "apass.i_mag, apass.e_i_mag "
            "FROM external.apassdr9 AS apass "
            "INNER JOIN gaiadr3.apassdr9_best_neighbour AS xmatch "
            "ON apass.recno = xmatch.original_ext_source_id "
            f"WHERE xmatch.source_id = {int(self._dr3_id)}"
        )

        result = _esa_table(query, sync_first=False)
        if result is None:
            self._query_failed("APASS")
            return
        if len(result) == 0:
            return

        row = result[0]
        for band in _CATALOGS["APASS"].bands:
            if band.pyphot in self._magnitudes:
                continue
            mag_v = _col(row, band.col)
            err_v = _col(row, band.err_col)
            if _qc_mag(mag_v, err_v):
                err_f = float(err_v) if err_v is not None else 0.0
                self._add_mag(band.pyphot, float(mag_v), err_f)

    def _fetch_skymapper(self):
        """Query SkyMapper DR2 via SkyMapper TAP service."""
        sm_id = self._ids.get("SkyMapper")
        if sm_id is None:
            return

        from astroquery.utils.tap.core import TapPlus

        tap = TapPlus(url="https://api.skymapper.nci.org.au/public/tap/")
        query = (
            "SELECT object_id, u_psf, e_u_psf, v_psf, e_v_psf, "
            "g_psf, e_g_psf, r_psf, e_r_psf, i_psf, e_i_psf, "
            "z_psf, e_z_psf, flags "
            f"FROM dr2.master WHERE object_id = {int(sm_id)}"
        )
        result = _tap_query(tap, query)
        if result is None:
            self._query_failed("SkyMapper")
            return
        if len(result) == 0:
            return

        row = result[0]
        if not _qc_skymapper(row):
            return

        for band in _CATALOGS["SkyMapper"].bands:
            if band.pyphot in self._magnitudes:
                continue
            mag_v = _col(row, band.col)
            err_v = _col(row, band.err_col)
            if _qc_mag(mag_v, err_v):
                err_f = float(err_v) if err_v is not None else 0.0
                self._add_mag(band.pyphot, float(mag_v), err_f)

    def _fetch_galex(self):
        """Query GALEX via VizieR XMatch with Gaia DR3."""
        region = CircleSkyRegion(self._coord, radius=self._search_radius)
        xm = _with_timeout(
            _xmatch,
            cat1="vizier:I/355/gaiadr3",
            cat2="vizier:II/312/ais",
            max_distance=self._search_radius,
            area=region,
        )
        try:
            if xm is None:
                self._query_failed("GALEX")
                return
            if len(xm) == 0:
                return

            xm.sort("angDist")
            src_mask = xm["Source"] == self._dr3_id
            if src_mask.sum() == 0:
                return
            row = xm[src_mask][0]

            for band in _CATALOGS["GALEX"].bands:
                if band.pyphot in self._magnitudes:
                    continue
                if not _qc_galex_band(row, band.pyphot):
                    continue
                mag_v = _col(row, band.col)
                err_v = _col(row, band.err_col)
                if _qc_mag(mag_v, err_v):
                    err_f = float(err_v) if err_v is not None else 0.0
                    self._add_mag(band.pyphot, float(mag_v), err_f)
        except Exception as e:
            logger.warning("GALEX XMatch query failed: %s", e)

    def _fetch_mermilliod(self):
        """Query Mermilliod Johnson UBV via VizieR XMatch.

        Color algebra: V direct, B = (B-V) + V, U = (U-B) + B.
        """
        region = CircleSkyRegion(self._coord, radius=5 * u.arcmin)
        xm = _with_timeout(
            _xmatch,
            cat1="vizier:I/355/gaiadr3",
            cat2="vizier:II/168/ubvmeans",
            max_distance=3 * u.arcmin,
            area=region,
        )
        try:
            if xm is None:
                self._query_failed("Mermilliod UBV")
                return
            if len(xm) == 0:
                return

            xm.sort("angDist")
            src_mask = xm["Source"] == self._dr3_id
            if src_mask.sum() == 0:
                return
            row = xm[src_mask][0]

            v = _col(row, "Vmag")
            v_e = _col(row, "e_Vmag")
            if not _qc_mag(v, v_e):
                return

            v, v_e = float(v), float(v_e) if v_e is not None else 0.0

            if v_e > 0 and "GROUND_JOHNSON_V" not in self._magnitudes:
                self._add_mag("GROUND_JOHNSON_V", v, v_e)

            bv = _col(row, "B-V")
            bv_e = _col(row, "e_B-V")
            if _qc_mag(bv, bv_e):
                bv = float(bv)
                bv_e = float(bv_e) if bv_e is not None else 0.0
                b = bv + v
                b_e = np.sqrt(v_e**2 + bv_e**2)
                if b_e > 0 and "GROUND_JOHNSON_B" not in self._magnitudes:
                    self._add_mag("GROUND_JOHNSON_B", b, b_e)

                ub = _col(row, "U-B")
                ub_e = _col(row, "e_U-B")
                if _qc_mag(ub, ub_e):
                    ub = float(ub)
                    ub_e = float(ub_e) if ub_e is not None else 0.0
                    u_mag = ub + b
                    u_e = np.sqrt(b_e**2 + ub_e**2)
                    if u_e > 0 and "GROUND_JOHNSON_U" not in self._magnitudes:
                        self._add_mag("GROUND_JOHNSON_U", u_mag, u_e)

        except Exception as e:
            logger.warning("Mermilliod XMatch query failed: %s", e)

    def _fetch_stromgren(self):
        """Query Stromgren from Paunzen+15 and Hauck+98 via VizieR XMatch.

        Index algebra: b=(b-y)+y, v=m1+2(b-y)+y, u=c1+2m1+3(b-y)+y.
        """
        xm_configs = [
            ("vizier:J/A+A/580/A23/catalog", self._search_radius),
            ("vizier:II/215/catalog", self._search_radius),
        ]
        region = CircleSkyRegion(self._coord, radius=self._search_radius)

        for cat2, max_dist in xm_configs:
            xm = _with_timeout(
                _xmatch,
                cat1="vizier:I/355/gaiadr3",
                cat2=cat2,
                max_distance=max_dist,
                area=region,
            )
            try:
                if xm is None:
                    # Recorded even if the next catalogue answers: a clean run
                    # would have taken the preferred catalogue's values.
                    self._query_failed(f"Stromgren {cat2}")
                    continue
                if len(xm) == 0:
                    continue

                xm.sort("angDist")
                src_mask = xm["Source"] == self._dr3_id
                if src_mask.sum() == 0:
                    continue
                row = xm[src_mask][0]

                y = _col(row, "Vmag")
                y_e = _col(row, "e_Vmag")
                if not _qc_mag(y, y_e):
                    continue

                y = float(y)
                y_e = float(y_e) if y_e is not None else 0.0

                by = _col(row, "b-y")
                by_e = _col(row, "e_b-y")
                m1 = _col(row, "m1")
                m1_e = _col(row, "e_m1")
                c1 = _col(row, "c1")
                c1_e = _col(row, "e_c1")

                if not all(
                    _qc_mag(x, xe) for x, xe in [(by, by_e), (m1, m1_e), (c1, c1_e)]
                ):
                    continue

                by, by_e = float(by), float(by_e) if by_e is not None else 0.0
                m1, m1_e = float(m1), float(m1_e) if m1_e is not None else 0.0
                c1, c1_e = float(c1), float(c1_e) if c1_e is not None else 0.0

                b_mag = by + y
                v_mag = m1 + 2 * by + y
                u_mag = c1 + 2 * m1 + 3 * by + y

                b_e = np.sqrt(by_e**2 + y_e**2)
                v_e = np.sqrt(m1_e**2 + 4 * by_e**2 + y_e**2)
                u_e = np.sqrt(c1_e**2 + 4 * m1_e**2 + 9 * by_e**2 + y_e**2)

                for name, m, e in [
                    ("STROMGREN_u", u_mag, u_e),
                    ("STROMGREN_v", v_mag, v_e),
                    ("STROMGREN_b", b_mag, b_e),
                    ("STROMGREN_y", y, y_e),
                ]:
                    if name not in self._magnitudes:
                        self._add_mag(name, m, e)

                break  # found in one catalog, skip the other

            except Exception as e:
                logger.warning("Stromgren XMatch failed for %s: %s", cat2, e)

    # ── Spectroscopic parameters ─────────────────────────────────

    def _query_spectroscopic_priors(self):
        """Assemble spectroscopic priors (Teff, logg, [Fe/H]).

        With ``feh_source="hypatia"`` (the default) Hypatia is the first link.
        The composition query runs once per star. If Hypatia also gives Teff
        and logg (``/star/`` endpoint, 150 K and 0.3 dex errors) alongside
        [Fe/H], it is the hit: source "Hypatia". Otherwise the survey chain
        supplies Teff/logg (first match wins):
        PASTEL > APOGEE DR17 > GALAH DR3 > RAVE DR6 > LAMOST DR11,
        and the Hypatia [Fe/H] overrides the chain's.

        ``feh_source="survey"`` never queries Hypatia: the survey chain
        supplies all three parameters.
        """
        hyp = None
        if self._feh_source == "hypatia":
            hyp = self._query_hypatia()

        base = None
        if hyp is not None:
            star = self._query_hypatia_star()
            if (star is not None and star["teff"] is not None
                    and star["logg"] is not None):
                base = {k: star[k] for k in
                        ("teff", "teff_err", "logg", "logg_err")}
                base["source"] = "Hypatia"
                logger.info("Spectroscopic params from Hypatia")

        if base is None:
            for query_fn, source_name in [
                (self._query_pastel, "PASTEL"),
                (self._query_apogee, "APOGEE_DR17"),
                (self._query_galah, "GALAH_DR3"),
                (self._query_rave, "RAVE_DR6"),
                (self._query_lamost, "LAMOST_DR11"),
            ]:
                result = query_fn()
                if result is not None:
                    result["source"] = source_name
                    base = result
                    logger.info("Spectroscopic params from %s", source_name)
                    break

        if hyp is not None:
            if base is None:
                base = {"teff": None, "teff_err": None,
                        "logg": None, "logg_err": None,
                        "source": None}
            base["feh"] = hyp["feh"]
            base["feh_err"] = hyp["feh_err"]
            base["feh_source"] = "Hypatia"
            base["feh_n_meas"] = hyp["n_meas"]
            base["feh_solarnorm"] = hyp["solarnorm"]
            base["feh_statistic"] = hyp["statistic"]
            base["feh_uncertainty"] = hyp["uncertainty"]
            logger.info("[Fe/H] from Hypatia: %.3f ± %.3f (n=%d, %s)",
                        hyp["feh"], hyp["feh_err"], hyp["n_meas"],
                        hyp["matched_name"])

        self._spectroscopic_params = base

    def _hypatia_names(self) -> list[str]:
        names = []
        tmass = self._ids.get("2MASS") if self._ids else None
        if tmass:
            names.append(f"2MASS J{tmass}")
        return names

    def _query_hypatia_star(self) -> dict | None:
        """Query the Hypatia Catalog for Teff and logg."""
        from lachesis.librarian._hypatia import query_hypatia_star
        return query_hypatia_star(self._dr3_id, self._hypatia_names())

    def _query_hypatia(self) -> dict | None:
        """Query the Hypatia Catalog for [Fe/H] using the configured options."""
        from lachesis.librarian._hypatia import query_hypatia_feh
        return query_hypatia_feh(
            self._dr3_id, self._hypatia_names(),
            statistic=self._hypatia_statistic,
            uncertainty=self._hypatia_uncertainty,
            solarnorm=self._hypatia_solarnorm,
            floor=self._feh_floor,
        )

    def _query_apogee(self) -> dict | None:
        """Query APOGEE DR17 via VizieR (III/286/catalog), crossmatched on the
        Gaia DR3 source_id (the ``GaiaEDR3`` column).

        III/286/allstars is not a VizieR table, and a ``2MASS=`` constraint
        names no column, which VizieR silently ignores (unfiltered rows).
        The error and quality columns are non-default and requested here;
        ``SNR`` orders the several ASPCAP entries a star may have.
        """
        if self._dr3_id is None:
            return None

        try:
            v = _cds.MirroredVizier(
                columns=["*", "e_Teff", "e_logg", "[Fe/H]", "e_[Fe/H]",
                         "f_[Fe/H]", "SNR"],
                timeout=60,
            )
            v.ROW_LIMIT = 50
            cat = _with_timeout(
                v.query_constraints,
                catalog="III/286/catalog", GaiaEDR3=str(self._dr3_id),
            )
            if not cat or len(cat[0]) == 0:
                return None

            tbl = cat[0]
            if "SNR" in tbl.colnames:
                tbl.sort("SNR")
                tbl.reverse()
            return self._parse_apogee(tbl[0])
        except Exception as e:
            logger.warning("APOGEE DR17 query failed: %s", e)
            return None

    @staticmethod
    def _parse_apogee(row) -> dict | None:
        """Parse one APOGEE DR17 row (III/286/catalog).

        Returns the direct [Fe/H], gated on ``f_[Fe/H] == 0``. AFlag is not a
        gate: its ASPCAP info bits fire on otherwise good stars.
        """
        fe_flag = _col(row, "f_[Fe/H]")
        if fe_flag is not None:
            try:
                if int(fe_flag) != 0:
                    return None
            except (TypeError, ValueError):
                pass

        teff = _col(row, "Teff")
        teff_e = _col(row, "e_Teff")
        logg = _col(row, "logg")
        logg_e = _col(row, "e_logg")
        feh = _col(row, "[Fe/H]")
        feh_e = _col(row, "e_[Fe/H]")

        if any(v is None or not np.isfinite(float(v)) for v in (teff, logg, feh)):
            return None

        return {
            "teff": float(teff),
            "teff_err": float(teff_e) if teff_e is not None else 100.0,
            "logg": float(logg),
            "logg_err": float(logg_e) if logg_e is not None else 0.2,
            "feh": float(feh),
            "feh_err": float(feh_e) if feh_e is not None else 0.1,
        }

    def _query_galah(self) -> dict | None:
        """Query GALAH DR3 via VizieR (J/MNRAS/506/150/stars), crossmatched on
        the Gaia DR3 source_id (the ``GaiaEDR3`` column).

        The ``.../catalog`` subtable does not exist and ``Source=`` names no
        column. The error and flag columns are non-default for this table and
        must be requested explicitly.
        """
        if self._dr3_id is None:
            return None

        try:
            v = _cds.MirroredVizier(
                columns=["*", "e_Teff", "e_logg", "e_[Fe/H]", "Flagsp",
                         "q_[Fe/H]"],
                timeout=60,
            )
            v.ROW_LIMIT = 50
            cat = _with_timeout(
                v.query_constraints,
                catalog="J/MNRAS/506/150/stars", GaiaEDR3=str(self._dr3_id),
            )
            if not cat or len(cat[0]) == 0:
                return None
            return self._parse_galah(cat[0][0])
        except Exception as e:
            logger.warning("GALAH DR3 query failed: %s", e)
            return None

    @staticmethod
    def _parse_galah(row) -> dict | None:
        """Parse one GALAH DR3 row (J/MNRAS/506/150/stars): reject a flagged
        solution (``Flagsp != 0``) or [Fe/H] (``q_[Fe/H] != 0``)."""
        for flag_col in ("Flagsp", "q_[Fe/H]"):
            flag = _col(row, flag_col)
            if flag is not None:
                try:
                    if int(flag) != 0:
                        return None
                except (TypeError, ValueError):
                    pass

        teff = _col(row, "Teff")
        teff_e = _col(row, "e_Teff")
        logg = _col(row, "logg")
        logg_e = _col(row, "e_logg")
        feh = _col(row, "[Fe/H]")
        feh_e = _col(row, "e_[Fe/H]")

        if any(v is None or not np.isfinite(float(v)) for v in (teff, logg, feh)):
            return None

        return {
            "teff": float(teff),
            "teff_err": float(teff_e) if teff_e is not None else 100.0,
            "logg": float(logg),
            "logg_err": float(logg_e) if logg_e is not None else 0.2,
            "feh": float(feh),
            "feh_err": float(feh_e) if feh_e is not None else 0.1,
        }

    def _query_rave(self) -> dict | None:
        """Query RAVE DR6 for spectroscopic Teff, logg, [Fe/H]."""
        rave_id = self._ids.get("RAVE")
        if rave_id is None:
            return None

        try:
            cat = _with_timeout(
                Vizier.query_constraints,
                catalog="III/283/madera", ObsID=str(rave_id),
            )
            if not cat or len(cat[0]) == 0:
                return None

            row = cat[0][0]
            qual = _col(row, "Qual")
            if qual is not None and int(qual) == 1:
                return None

            return {
                "teff": float(row["TeffmC"]),
                "teff_err": float(row["e_Teffm"]),
                "logg": float(row["loggmC"]),
                "logg_err": float(row["e_loggm"]),
                "feh": float(row["[m/H]mC"]),
                "feh_err": float(row["e_[m/H]m"]),
            }
        except Exception as e:
            logger.warning("RAVE DR6 query failed: %s", e)
            return None

    def _query_lamost(self) -> dict | None:
        """Query LAMOST DR11 LRS AFGK parameters via VizieR (V/162/dr11sl).

        Crossmatches via positional cone search since LAMOST has no
        pre-matched Gaia source_id. Requires SNR_g > 30. Asks for the
        parameter table by name: a cone on all of V/162 answers with the
        general LRS table (dr11l, no Teff/logg/[Fe/H]) first.
        """
        try:
            cats = _with_timeout(
                Vizier.query_region,
                self._coord, radius=self._search_radius, catalog=_LAMOST_TABLE,
            )
            if cats is None:
                return None
            try:
                cat = cats[_LAMOST_TABLE]
            except (TypeError, KeyError):
                return None
            if len(cat) == 0:
                return None

            cat.sort("_r")
            row = cat[0]

            # SNR quality cut
            snrg = _col(row, "snrg")
            if snrg is not None and float(snrg) < 30:
                return None

            teff = _col(row, "Teff")
            teff_e = _col(row, "e_Teff")
            logg = _col(row, "logg")
            logg_e = _col(row, "e_logg")
            feh = _col(row, "[Fe/H]")
            feh_e = _col(row, "e_[Fe/H]")

            if any(v is None for v in (teff, logg, feh)):
                return None

            return {
                "teff": float(teff),
                "teff_err": float(teff_e) if teff_e is not None else 100.0,
                "logg": float(logg),
                "logg_err": float(logg_e) if logg_e is not None else 0.2,
                "feh": float(feh),
                "feh_err": float(feh_e) if feh_e is not None else 0.1,
            }
        except Exception as e:
            logger.warning("LAMOST DR11 query failed: %s", e)
            return None

    def _query_pastel(self) -> dict | None:
        """Query PASTEL catalog via VizieR (B/pastel).

        Literature compilation of spectroscopic parameters. Positional match.
        Uses conservative default errors since many entries lack formal errors.
        """
        try:
            cats = _with_timeout(
                Vizier.query_region,
                self._coord, radius=self._search_radius, catalog="B/pastel/pastel",
            )
            if not cats or len(cats[0]) == 0:
                return None

            cats[0].sort("_r")
            row = cats[0][0]

            teff = _col(row, "Teff")
            logg = _col(row, "logg")
            feh = _col(row, "[Fe/H]")

            if any(v is None or not np.isfinite(float(v)) for v in (teff, logg, feh)):
                return None

            teff_e = _col(row, "e_Teff")
            logg_e = _col(row, "e_logg")
            feh_e = _col(row, "e_[Fe/H]")

            return {
                "teff": float(teff),
                "teff_err": float(teff_e) if teff_e is not None else 150.0,
                "logg": float(logg),
                "logg_err": float(logg_e) if logg_e is not None else 0.3,
                "feh": float(feh),
                "feh_err": float(feh_e) if feh_e is not None else 0.15,
            }
        except Exception as e:
            logger.warning("PASTEL query failed: %s", e)
            return None

    def _query_extinction(self):
        """Query max line-of-sight Av from SFD dustmap.

        SFD is purely 2D (line-of-sight integrated), so the distance kwarg
        is intentionally not passed. The SFDQuery instance is cached at
        module scope to avoid reloading ~600 MB of FITS per Star.
        """
        try:
            sfd = _DUSTMAP_CACHE.get("sfd")
            if sfd is None:
                from lachesis.dustdata import dustmap_query
                sfd = dustmap_query("SFD")
                _DUSTMAP_CACHE["sfd"] = sfd
            coords = SkyCoord(self.ra, self.dec, unit=(u.deg, u.deg), frame='icrs')
            ebv = sfd(coords)
            self.Av = float(ebv) * _AV_PER_EBV_SFD
        except Exception as e:
            logger.warning("SFD extinction query failed: %s", e)
            self.Av = None

    # ── Helpers ──────────────────────────────────────────────────

    def _impute_zero_errors(self):
        """Impute errors for zero-error bands (matching ARIADNE).

        Computes the maximum relative flux error from bands with valid
        errors, adds 0.1, and assigns that relative error to zero-error
        bands. This mirrors ARIADNE's Star.extract_info() logic where
        mx_rel_er = max(flux_er / flux) + 0.1.
        """
        _LN10x04 = 0.4 * np.log(10)  # ≈ 0.9210

        good_rel = []
        for _band, (_mag, err) in self._magnitudes.items():
            if err > 0:
                good_rel.append(_LN10x04 * err)

        if not good_rel:
            return

        mx_rel = max(good_rel) + 0.1
        imputed = mx_rel / _LN10x04

        for band, (mag, err) in list(self._magnitudes.items()):
            if err <= 0:
                self._magnitudes[band] = (mag, imputed)

    def _add_mag(self, pyphot_name, mag, err):
        """Add magnitude. First-write-wins (catalog priority by query order)."""
        if pyphot_name not in self._magnitudes:
            self._magnitudes[pyphot_name] = (mag, err)

    def _print_summary(self):
        import random
        from termcolor import colored
        from lachesis.filters import FILTER_WAVELENGTH
        c = random.choice(['red', 'green', 'blue', 'yellow', 'grey', 'magenta', 'cyan', 'white'])
        t2 = "\t\t"
        t3 = "\t\t\t"

        # Photometry table sorted by wavelength (like ARIADNE)
        bands = sorted(
            self._magnitudes.keys(),
            key=lambda b: FILTER_WAVELENGTH.get(b, 99.0),
        )
        print(colored(f"{t2}--- Retrieved photometry ---", c))
        print(colored(f"{t2}{' Filter':^20s}\t{'Magnitude':>9s}\t{'Uncertainty':>11s}", c))
        print(colored(f"{t2}{'':->20s}\t{'-':->9s}\t{'-':->11s}", c))
        for band in bands:
            mag, err = self._magnitudes[band]
            print(colored(f"{t2}{band:^20s}\t{mag: ^9.4f}\t{err: ^11.4f}", c))

        # Stellar params, new color (matching ARIADNE's display_star_fin)
        c = random.choice(['red', 'green', 'blue', 'yellow', 'grey', 'magenta', 'cyan', 'white'])
        if self._gaia_id:
            print(colored(f"{t3}Gaia {self.gaia_release} ID : {self._gaia_id}", c))
            if self._dr3_id is not None and self._dr3_id != self._gaia_id:
                print(colored(f"{t3}Gaia DR3 ID : {self._dr3_id}", c))
        if self._tic_id:
            print(colored(f"{t3}TIC : {self._tic_id}", c))
        if self._kic_id:
            print(colored(f"{t3}KIC : {self._kic_id}", c))
        if self._teff is not None:
            print(colored(f"{t3}Gaia Effective temperature : ", c), end='')
            print(colored(f"{self._teff:.3f} +/- {self._teff_e:.3f}", c))
        if self._radius_flame is not None:
            print(colored(f"{t3}Gaia Stellar radius : ", c), end='')
            print(colored(f"{self._radius_flame:.3f} +/- {self._radius_flame_e:.3f}", c))
        if self._luminosity is not None:
            print(colored(f"{t3}Gaia Stellar Luminosity : ", c), end='')
            print(colored(f"{self._luminosity:.3f} +/- {self._luminosity_e:.3f}", c))
        if self._parallax is not None:
            print(colored(f"{t3}Gaia Parallax : ", c), end='')
            print(colored(f"{self._parallax:.3f} +/- {self._parallax_e:.3f}", c))
        if self._ruwe is not None:
            print(colored(f"{t3}Gaia RUWE : ", c), end='')
            tag = "  (>1.4: likely unresolved binary)" if self._ruwe > 1.4 else ""
            print(colored(f"{self._ruwe:.2f}{tag}", c))
        if self._distance is not None:
            print(colored(f"{t3}Bailer-Jones distance : ", c), end='')
            print(colored(f"{self._distance:.3f} +/- {self._distance_e:.3f}", c))
        if hasattr(self, 'Av') and self.Av is not None:
            print(colored(f"{t3}Maximum Av : ", c), end='')
            print(colored(f"{self.Av:.3f}", c))
        print()
        print()

    # ── Properties ───────────────────────────────────────────────

    @property
    def parallax(self) -> tuple[float, float] | None:
        """(parallax_mas, error_mas), zero-point corrected: Lindegren+21 for DR3,
        minus the per-source tentative_parallax_bias for DR4."""
        if self._parallax is None:
            return None
        return (self._parallax, self._parallax_e)

    @property
    def ruwe(self) -> float | None:
        """Gaia RUWE (of ``gaia_release``). > 1.4 indicates a likely unresolved binary, whose
        blended light inflates the photometric luminosity (and the inferred
        radius/age)."""
        return self._ruwe

    @property
    def teff(self) -> tuple[float, float] | None:
        """(Teff_K, error_K) from Gaia GSP-Phot."""
        if self._teff is None:
            return None
        return (self._teff, self._teff_e or 100.0)

    @property
    def radius(self) -> tuple[float, float] | None:
        """(R_Rsun, error_Rsun) from FLAME (5x inflated error)."""
        if self._radius_flame is None:
            return None
        return (self._radius_flame, self._radius_flame_e)

    @property
    def luminosity(self) -> tuple[float, float] | None:
        """(L_Lsun, error_Lsun) from FLAME."""
        if self._luminosity is None:
            return None
        return (self._luminosity, self._luminosity_e)

    @property
    def mass(self) -> tuple[float, float] | None:
        """(M_Msun, error_Msun) from FLAME."""
        if self._mass is None:
            return None
        return (self._mass, self._mass_e)

    @property
    def age(self) -> tuple[float, float] | None:
        """(age_Gyr, error_Gyr) from FLAME."""
        if self._age is None:
            return None
        return (self._age, self._age_e)

    @property
    def distance(self) -> tuple[float, float] | None:
        """(distance_pc, error_pc) from Bailer-Jones EDR3."""
        if self._distance is None:
            return None
        return (self._distance, self._distance_e)

    @property
    def magnitudes(self) -> dict[str, tuple[float, float]]:
        """{'pyphot_filter_name': (mag, error)}."""
        return dict(self._magnitudes)

    @property
    def gaia_id(self) -> int | None:
        """Gaia source_id in ``gaia_release``."""
        return self._gaia_id

    @property
    def dr3_id(self) -> int | None:
        """Gaia DR3 source_id used for the DR3-keyed lookups, or None."""
        return self._dr3_id

    @property
    def tic_id(self) -> int | None:
        return self._tic_id

    @property
    def spectroscopic_params(self) -> dict | None:
        """Spectroscopic params dict with source tag, or None.

        Keys: teff, teff_err, logg, logg_err, feh, feh_err, source.
        """
        return dict(self._spectroscopic_params) if self._spectroscopic_params else None

    @property
    def rave_params(self) -> dict | None:
        """RAVE DR6 spectroscopic params, or None. Backward-compatible."""
        if (
            self._spectroscopic_params is not None
            and self._spectroscopic_params.get("source") == "RAVE_DR6"
        ):
            return dict(self._spectroscopic_params)
        return None

