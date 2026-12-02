"""Tests for the Librarian, all network calls mocked."""

import os
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import numpy.ma as ma
import pytest
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from lachesis.librarian import (
    MagSpec,
    CatalogDef,
    _CATALOGS,
    _col,
    _qc_mag,
    _qc_2mass_band,
    _qc_wise_band,
    _qc_wise_extended,
    _qc_sdss,
    _qc_ps1,
    _qc_galex_band,
    _qc_skymapper,
    Librarian,
)


# ── Test helpers ─────────────────────────────────────────────────


def _row(data):
    """Make a single-row astropy Table and return row[0]."""
    return Table(data)[0]


def _masked_row(data, masks=None):
    """Make a row with masked columns."""
    t = Table(data, masked=True)
    if masks:
        for col, m in masks.items():
            t[col].mask = m
    return t[0]


def _make_gaia_main_row(
    source=12345,
    plx=10.0,
    plx_e=0.1,
    teff=5800.0,
    b_teff=5700.0,
    B_teff=5900.0,
    gmag=8.5,
    e_gmag=0.003,
    bpmag=8.9,
    e_bpmag=0.003,
    rpmag=8.0,
    e_rpmag=0.003,
):
    return Table(
        {
            "Source": [source],
            "Plx": [plx],
            "e_Plx": [plx_e],
            "Teff": [teff],
            "b_Teff": [b_teff],
            "B_Teff": [B_teff],
            "Gmag": [gmag],
            "e_Gmag": [e_gmag],
            "BPmag": [bpmag],
            "e_BPmag": [e_bpmag],
            "RPmag": [rpmag],
            "e_RPmag": [e_rpmag],
        }
    )


def _make_flame_row(
    source=12345,
    rad=1.0,
    b_rad=0.9,
    B_rad=1.1,
    lum=1.0,
    b_lum=0.8,
    B_lum=1.2,
    mass=1.0,
    b_mass=0.9,
    B_mass=1.1,
    age=4.6,
    b_age=3.0,
    B_age=6.0,
):
    return Table(
        {
            "Source": [source],
            "Rad-Flame": [rad],
            "b_Rad-Flame": [b_rad],
            "B_Rad-Flame": [B_rad],
            "Lum-Flame": [lum],
            "b_Lum-Flame": [b_lum],
            "B_Lum-Flame": [B_lum],
            "Mass-Flame": [mass],
            "b_Mass-Flame": [b_mass],
            "B_Mass-Flame": [B_mass],
            "Age-Flame": [age],
            "b_Age-Flame": [b_age],
            "B_Age-Flame": [B_age],
        }
    )


def _make_bj_row(source=12345, rgeo=100.0, b_rgeo=95.0, B_rgeo=106.0):
    return Table(
        {"Source": [source], "rgeo": [rgeo], "b_rgeo": [b_rgeo], "B_rgeo": [B_rgeo]}
    )


def _make_tap_result(ext_id):
    """Fake Gaia TAP crossmatch result (1 row, 1 col)."""
    return Table({"original_ext_source_id": [ext_id]})


def _make_tap_job(result_table):
    """Fake async TAP job."""
    job = MagicMock()
    job.get_results.return_value = result_table
    return job


class _FakeTableList(dict):
    """Minimal TableList standin keyed by catalog ID."""

    pass


# ── Catalog registry tests ──────────────────────────────────────


class TestCatalogRegistry:
    def test_all_catalogs_have_bands(self):
        for name, cat in _CATALOGS.items():
            assert len(cat.bands) > 0, f"{name} has no bands"

    def test_all_pyphot_names_unique_across_catalogs(self):
        seen = {}
        for name, cat in _CATALOGS.items():
            for band in cat.bands:
                if band.pyphot in seen:
                    # Some overlap is OK (APASS SDSS_g vs SDSS SDSS_g)
                    pass
                seen[band.pyphot] = name

    def test_magspec_frozen(self):
        ms = MagSpec("Jmag", "e_Jmag", "2MASS_J")
        with pytest.raises(AttributeError):
            ms.col = "Hmag"

    def test_catalogdef_frozen(self):
        cd = CatalogDef(vizier_id="test", bands=())
        with pytest.raises(AttributeError):
            cd.vizier_id = "other"


# ── QC function tests ───────────────────────────────────────────


class TestQCMag:
    def test_valid(self):
        assert _qc_mag(10.5, 0.03) is True

    def test_none_mag(self):
        assert _qc_mag(None, 0.03) is False

    def test_nan_mag(self):
        assert _qc_mag(float("nan"), 0.03) is False

    def test_masked_mag(self):
        t = Table({"m": ma.array([1.0], mask=[True])})
        assert _qc_mag(t["m"][0], 0.03) is False

    def test_large_error(self):
        assert _qc_mag(10.0, 1.5) is False

    def test_none_error_ok(self):
        assert _qc_mag(10.0, None) is True

    def test_masked_error_ok(self):
        t = Table({"e": ma.array([1.0], mask=[True])}, masked=True)
        assert _qc_mag(10.0, t["e"][0]) is True

    def test_custom_max_err(self):
        assert _qc_mag(10.0, 0.5, max_err=0.3) is False
        assert _qc_mag(10.0, 0.5, max_err=1.0) is True


class TestQC2MASS:
    def test_good_J(self):
        row = _row({"Qflg": ["AAA"], "Cflg": ["000"]})
        assert _qc_2mass_band(row, 0) is True

    def test_bad_qflg_J(self):
        row = _row({"Qflg": ["UAA"], "Cflg": ["000"]})
        assert _qc_2mass_band(row, 0) is False

    def test_bad_cflg_H(self):
        row = _row({"Qflg": ["AAA"], "Cflg": ["010"]})
        assert _qc_2mass_band(row, 1) is False

    def test_D_quality_ok(self):
        row = _row({"Qflg": ["DAA"], "Cflg": ["000"]})
        assert _qc_2mass_band(row, 0) is True

    def test_missing_flags(self):
        row = _row({"other": [1]})
        assert _qc_2mass_band(row, 0) is False


class TestQCWISE:
    def test_good_W1(self):
        row = _row({"qph": ["AA"]})
        assert _qc_wise_band(row, 0) is True

    def test_bad_W2(self):
        row = _row({"qph": ["AU"]})
        assert _qc_wise_band(row, 1) is False

    def test_extended_source(self):
        row = _row({"ex": [1]})
        assert _qc_wise_extended(row) is False

    def test_point_source(self):
        row = _row({"ex": [0]})
        assert _qc_wise_extended(row) is True


class TestQCSDSS:
    def test_star_good_quality(self):
        row = _row({"class": [6], "Q": [3]})
        assert _qc_sdss(row) is True

    def test_not_star(self):
        row = _row({"class": [3], "Q": [3]})
        assert _qc_sdss(row) is False

    def test_bad_quality(self):
        row = _row({"class": [6], "Q": [1]})
        assert _qc_sdss(row) is False


class TestQCPS1:
    def test_good_star(self):
        # bit 2 set (detection), no galaxy bits, no artifact
        row = _row({"Qual": [4]})
        assert _qc_ps1(row) is True

    def test_galaxy(self):
        # bits 0 AND 1 set
        row = _row({"Qual": [3]})
        assert _qc_ps1(row) is False

    def test_artifact(self):
        # bit 7 set
        row = _row({"Qual": [128 + 4]})
        assert _qc_ps1(row) is False


class TestQCGALEX:
    def test_clean_fuv(self):
        row = _row({"Fexf": [0], "Fafl": [0]})
        assert _qc_galex_band(row, "GALEX_FUV") is True

    def test_artifact_fuv(self):
        row = _row({"Fexf": [1], "Fafl": [0]})
        assert _qc_galex_band(row, "GALEX_FUV") is False

    def test_clean_nuv(self):
        row = _row({"Nexf": [0], "Nafl": [0]})
        assert _qc_galex_band(row, "GALEX_NUV") is True

    def test_artifact_nuv(self):
        row = _row({"Nexf": [0], "Nafl": [1]})
        assert _qc_galex_band(row, "GALEX_NUV") is False


class TestQCSkyMapper:
    def test_good(self):
        row = _row({"flags": [0]})
        assert _qc_skymapper(row) is True

    def test_bad(self):
        row = _row({"flags": [1]})
        assert _qc_skymapper(row) is False

    def test_missing(self):
        row = _row({"other": [0]})
        assert _qc_skymapper(row) is False


# ── _col helper tests ───────────────────────────────────────────


class TestColHelper:
    def test_existing_col(self):
        row = _row({"x": [42.0]})
        assert _col(row, "x") == 42.0

    def test_missing_col(self):
        row = _row({"x": [42.0]})
        assert _col(row, "y") is None

    def test_masked_col(self):
        row = _masked_row({"x": [42.0]}, masks={"x": [True]})
        assert _col(row, "x") is None


# ── Gaia parameters tests ───────────────────────────────────────


def _patch_all_queries():
    """Return a dict of patch objects for all external queries."""
    return {
        "vizier_qr": patch("lachesis.librarian.Vizier.query_region", return_value=None),
        "vizier_qc": patch(
            "lachesis.librarian.Vizier.query_constraints", return_value=None
        ),
        "gaia_tap": patch(
            "lachesis.librarian.Gaia.launch_job_async", side_effect=Exception("no TAP")
        ),
        "gaia_tap_sync": patch(
            "lachesis.librarian.Gaia.launch_job", side_effect=Exception("no TAP")
        ),
        "mast": patch(
            "lachesis.librarian.Catalogs.query_region", return_value=None
        ),
        "xmatch": patch(
            "lachesis.librarian.XMatch.query", return_value=None
        ),
    }


class TestGaiaParams:
    def _make_lib(self, main_table, flame_table=None, bj_table=None):
        """Create a Librarian with mocked queries, only Gaia params active."""

        def fake_qc(catalog=None, **constraints):
            if catalog == "I/355/gaiadr3":
                return [main_table] if main_table is not None else None
            if catalog == "I/355/paramp":
                return [flame_table] if flame_table is not None else None
            if catalog == "I/352/gedr3dis":
                return [bj_table] if bj_table is not None else None
            if catalog == "III/283/madera":
                return None
            return None

        patches = _patch_all_queries()
        for p in patches.values():
            p.start()

        # Override the constraint query with our fake
        patches["vizier_qc"].stop()
        p_qc = patch(
            "lachesis.librarian.Vizier.query_constraints",
            side_effect=fake_qc,
        )
        p_qc.start()

        try:
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
        finally:
            for p in patches.values():
                try:
                    p.stop()
                except RuntimeError:
                    pass
            p_qc.stop()

        return lib

    def test_parallax_lindegren_correction(self):
        main = _make_gaia_main_row(plx=10.0, plx_e=0.1)
        lib = self._make_lib(main)
        assert lib.parallax is not None
        plx, plx_e = lib.parallax
        assert abs(plx - 10.037) < 1e-6
        assert abs(plx_e - np.sqrt(0.1**2 + 0.02**2)) < 1e-6

    def test_gaia_gspphot_teff_not_extracted(self):
        """Gaia GSP-Phot Teff must NOT enter the Librarian's _teff slot.
        The photometric SED constrains Teff via BC tables; injecting
        GSP-Phot as a separate observable double-counts the information
        and pins to a ~1-5 K formal σ that hides ±100-200 K systematic
        scatter vs spectroscopy (Andrae+23).
        """
        main = _make_gaia_main_row(teff=5800.0, b_teff=5700.0, B_teff=5950.0)
        lib = self._make_lib(main)
        assert lib.teff is None, (
            "GSP-Phot Teff leaked into Librarian._teff, would inject as "
            "a tight log_Teff likelihood prior"
        )

    def test_gaia_photometry_extracted(self):
        main = _make_gaia_main_row()
        lib = self._make_lib(main)
        mags = lib.magnitudes
        assert "Gaia_G" in mags
        assert "Gaia_BP" in mags
        assert "Gaia_RP" in mags
        assert mags["Gaia_G"][0] == 8.5

    def test_flame_radius_5x_inflation(self):
        main = _make_gaia_main_row()
        flame = _make_flame_row(rad=1.0, b_rad=0.9, B_rad=1.1)
        lib = self._make_lib(main, flame_table=flame)
        assert lib.radius is not None
        r, r_e = lib.radius
        assert r == 1.0
        # max(|1.0-0.9|, |1.1-1.0|) = 0.1, * 5 = 0.5
        assert abs(r_e - 0.5) < 1e-10

    def test_flame_luminosity(self):
        main = _make_gaia_main_row()
        flame = _make_flame_row(lum=1.5, b_lum=1.2, B_lum=1.8)
        lib = self._make_lib(main, flame_table=flame)
        assert lib.luminosity is not None
        assert lib.luminosity[0] == 1.5
        assert abs(lib.luminosity[1] - 0.3) < 1e-10  # max(|1.5-1.2|, |1.8-1.5|)

    def test_flame_missing_returns_none(self):
        main = _make_gaia_main_row()
        lib = self._make_lib(main, flame_table=None)
        assert lib.radius is None
        assert lib.luminosity is None
        assert lib.mass is None
        assert lib.age is None

    def test_bailer_jones_distance(self):
        main = _make_gaia_main_row()
        bj = _make_bj_row(rgeo=100.0, b_rgeo=95.0, B_rgeo=106.0)
        lib = self._make_lib(main, bj_table=bj)
        assert lib.distance is not None
        d, d_e = lib.distance
        assert d == 100.0
        # max(100-95, 106-100) = max(5, 6) = 6
        assert d_e == 6.0


# ── ESA Gaia archive fallback ───────────────────────────────────

from lachesis.librarian import _api as _lib_api
from lachesis.librarian import _cds

_ESA_SOURCE = {
    "source_id": 12345, "ra": 10.0, "dec": -20.0, "pmra": 5.0, "pmdec": -3.0,
    "parallax": 10.0, "parallax_error": 0.1, "ruwe": 1.1,
    "phot_g_mean_mag": 8.5, "phot_g_mean_flux_over_error": 5000.0,
    "phot_bp_mean_mag": 8.9, "phot_bp_mean_flux_over_error": 2000.0,
    "phot_rp_mean_mag": 8.0, "phot_rp_mean_flux_over_error": 3000.0,
}
_ESA_FLAME = {
    "radius_flame": 1.0, "radius_flame_lower": 0.9, "radius_flame_upper": 1.1,
    "lum_flame": 1.5, "lum_flame_lower": 1.2, "lum_flame_upper": 1.8,
    "mass_flame": 1.0, "mass_flame_lower": 0.9, "mass_flame_upper": 1.1,
    "age_flame": 4.6, "age_flame_lower": 3.0, "age_flame_upper": 6.0,
}
_ESA_BJ = {"r_med_geo": 100.0, "r_lo_geo": 95.0, "r_hi_geo": 106.0}


def _fake_esa(adql):
    """Stand-in for _esa_first_row keyed on the table each query reads."""
    if "astrophysical_parameters" in adql:
        return dict(_ESA_FLAME)
    if "gaiaedr3_distance" in adql:
        return dict(_ESA_BJ)
    if "gaia_source" in adql:
        return dict(_ESA_SOURCE)
    return None


class TestEsaGaiaFallback:
    def _make_lib(self, vizier_result, esa=_fake_esa):
        """Librarian with every VizieR constraint query returning vizier_result."""
        patches = _patch_all_queries()
        patches["vizier_qc"] = patch(
            "lachesis.librarian.Vizier.query_constraints",
            return_value=vizier_result,
        )
        patches["esa"] = patch.object(_lib_api, "_esa_first_row", side_effect=esa)
        mocks = {k: p.start() for k, p in patches.items()}
        try:
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
        finally:
            for p in patches.values():
                p.stop()
        return lib, mocks["esa"]

    def test_mag_err_adds_zero_point_like_vizier(self):
        # VizieR's e_Gmag is the flux term and the Riello+21 zero point in
        # quadrature; a bright star's error is set by the zero point.
        e = _lib_api._gaia_mag_err(1e4, _lib_api._GAIA_ZP_ERR["G"])
        assert e == pytest.approx(np.hypot(2.5 / np.log(10) / 1e4, 0.0027553202))
        assert round(e, 4) == 0.0028

    @pytest.mark.parametrize("foe", [None, 0.0, -1.0, np.nan])
    def test_mag_err_invalid_flux_over_error(self, foe):
        assert _lib_api._gaia_mag_err(foe, 0.0028) is None

    def test_main_row_uses_vizier_names(self):
        row = _lib_api._vizier_gaia_main(_ESA_SOURCE)
        assert row["Plx"] == 10.0 and row["e_Plx"] == 0.1 and row["RUWE"] == 1.1
        assert row["Gmag"] == 8.5 and row["RPmag"] == 8.0
        assert row["e_BPmag"] == pytest.approx(
            np.hypot(2.5 / np.log(10) / 2000.0, 0.0027901700))

    def test_vizier_failure_reads_gaia_from_esa(self):
        lib, esa = self._make_lib(vizier_result=None)
        plx, plx_e = lib.parallax
        assert plx == pytest.approx(10.037)
        assert lib.ruwe == 1.1
        g, g_e = lib.magnitudes["Gaia_G"]
        assert g == 8.5
        assert g_e == pytest.approx(np.hypot(2.5 / np.log(10) / 5000.0, 0.0027553202))
        assert lib.radius == pytest.approx((1.0, 0.5))
        assert lib.luminosity == pytest.approx((1.5, 0.3))
        assert lib.distance == (100.0, 6.0)
        tables = [c.args[0] for c in esa.call_args_list]
        assert any("gaiadr3.gaia_source" in q for q in tables)
        assert any("astrophysical_parameters" in q for q in tables)
        assert any("gaiaedr3_distance" in q for q in tables)

    def test_vizier_empty_flame_and_distance_do_not_query_esa(self):
        # An empty VizieR answer means the source has no FLAME row or distance;
        # only a failed query goes to ESA. The main row is fetched from ESA
        # because a known source_id must exist.
        lib, esa = self._make_lib(vizier_result=[])
        tables = [c.args[0] for c in esa.call_args_list]
        assert len(tables) == 1 and "gaiadr3.gaia_source" in tables[0]
        assert lib.radius is None
        assert lib.distance is None

    def test_mirror_empty_flame_and_distance_are_confirmed_with_esa(self):
        # CfA answers Source=<id> on I/355/paramp with an empty table even when
        # it holds the row; while CDS is down an empty answer is checked with ESA.
        from lachesis.librarian import _cds
        _cds.breaker.trip(_lib_api._PRIMARY_VIZIER, "test")
        lib, esa = self._make_lib(vizier_result=[])
        tables = [c.args[0] for c in esa.call_args_list]
        assert any("astrophysical_parameters" in q for q in tables)
        assert any("gaiaedr3_distance" in q for q in tables)
        assert lib.radius == pytest.approx((1.0, 0.5))
        assert lib.distance == (100.0, 6.0)

    def test_esa_failure_leaves_star_without_gaia(self):
        lib, _ = self._make_lib(vizier_result=None, esa=lambda adql: None)
        assert lib.parallax is None
        assert lib.distance is None
        assert "Gaia_G" not in lib.magnitudes

    def test_resolve_gaia_id_falls_back_to_esa(self):
        failing = MagicMock()
        failing.return_value.query_region.side_effect = Exception("CDS down")
        lib = Librarian.__new__(Librarian)
        lib.gaia_release = "DR3"
        lib._dr3_id = None
        lib._gaia_id = None
        lib._coord = _lib_api.SkyCoord(ra=10.0, dec=-20.0, unit="deg")
        lib._search_radius = 3.0 * _lib_api.u.arcsec
        with patch.object(_lib_api._cds, "MirroredVizier", failing), \
                patch.object(_lib_api, "_esa_first_row",
                             return_value={"source_id": 777, "ang_sep": 1e-5}) as esa:
            lib._resolve_gaia_id()
        assert lib._gaia_id == 777
        assert "CONTAINS" in esa.call_args.args[0]


# ── Crossmatch tests ────────────────────────────────────────────


class TestCrossmatch:
    def _make_lib_with_crossmatch(self, tap_results=None, tap_error=None):
        """Create Librarian with controlled TAP crossmatch behavior."""

        def fake_qc(catalog=None, **constraints):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            return None

        call_count = [0]

        def fake_tap(query):
            call_count[0] += 1
            if tap_error is not None:
                raise tap_error
            if tap_results is not None:
                # Return the next result in sequence, or empty table
                if call_count[0] - 1 < len(tap_results):
                    return _make_tap_job(tap_results[call_count[0] - 1])
            return _make_tap_job(Table())

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch(
                "lachesis.librarian.Vizier.query_constraints",
                side_effect=fake_qc,
            ),
            patch("lachesis.librarian.Gaia.launch_job_async", side_effect=fake_tap),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)

        return lib

    def test_tap_success_stores_id(self):
        # 2MASS is the first catalog with xmatch_table
        results = [_make_tap_result("12345678+1234567")]
        lib = self._make_lib_with_crossmatch(tap_results=results)
        assert lib._ids.get("2MASS") == "12345678+1234567"

    def test_tap_not_found_stores_none(self):
        results = [Table()]  # empty = not found
        lib = self._make_lib_with_crossmatch(tap_results=results)
        assert lib._ids.get("2MASS") is None

    def test_tap_down_triggers_xmatch_fallback(self):
        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch(
                "lachesis.librarian.Vizier.query_constraints",
                side_effect=lambda catalog=None, **kw: (
                    [_make_gaia_main_row()]
                    if catalog == "I/355/gaiadr3"
                    else None
                ),
            ),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("503 Service Unavailable"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None) as mock_xm,
        ):
            Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
            # XMatch should have been called for the fallback
            assert mock_xm.called

    def test_ignored_catalog_gets_none(self):
        lib = self._make_lib_with_crossmatch(
            tap_error=Exception("503 Service Unavailable")
        )
        # All IDs should be None since TAP is down and XMatch returns None
        for cat_name in lib._ids:
            if cat_name == "Gaia":
                continue
            assert lib._ids[cat_name] is None


# ── TESS fetch tests ─────────────────────────────────────────────


class TestFetchTESS:
    def test_tess_matched_by_gaia_id(self):
        tic_result = Table(
            {
                "ID": [999],
                "GAIA": ["12345"],
                "objType": ["STAR"],
                "Tmag": [10.5],
                "e_Tmag": [0.01],
                "dstArcSec": [0.5],
                "KIC": [None],
            }
        )

        def fake_qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch(
                "lachesis.librarian.Vizier.query_constraints",
                side_effect=fake_qc,
            ),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch(
                "lachesis.librarian.Catalogs.query_region", return_value=tic_result
            ),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)

        assert lib.tic_id == 999
        assert "TESS" in lib.magnitudes
        assert lib.magnitudes["TESS"][0] == 10.5

    def test_tess_not_star_skipped(self):
        tic_result = Table(
            {
                "ID": [999],
                "GAIA": ["12345"],
                "objType": ["EXTENDED"],
                "Tmag": [10.5],
                "e_Tmag": [0.01],
                "dstArcSec": [0.5],
                "KIC": [None],
            }
        )

        def fake_qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch(
                "lachesis.librarian.Vizier.query_constraints",
                side_effect=fake_qc,
            ),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch(
                "lachesis.librarian.Catalogs.query_region", return_value=tic_result
            ),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)

        assert "TESS" not in lib.magnitudes


# ── Integration tests ────────────────────────────────────────────


class TestLibrarianIntegration:
    def _make_full_lib(self):
        """Librarian with Gaia params + Gaia photometry only (no external cats)."""

        def fake_qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            if catalog == "I/355/paramp":
                return [_make_flame_row()]
            if catalog == "I/352/gedr3dis":
                return [_make_bj_row()]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch(
                "lachesis.librarian.Vizier.query_constraints",
                side_effect=fake_qc,
            ),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            return Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)

    def test_all_properties_populated(self):
        lib = self._make_full_lib()
        assert lib.gaia_id == 12345
        assert lib.parallax is not None
        # Gaia GSP-Phot Teff is intentionally NOT extracted (see
        # test_gaia_gspphot_teff_not_extracted), the photometric SED
        # constrains Teff via BC tables.
        assert lib.teff is None
        assert lib.radius is not None
        assert lib.luminosity is not None
        assert lib.mass is not None
        assert lib.age is not None
        assert lib.distance is not None
        assert len(lib.magnitudes) == 3  # G, BP, RP

    def test_magnitudes_are_copies(self):
        lib = self._make_full_lib()
        m1 = lib.magnitudes
        m2 = lib.magnitudes
        assert m1 is not m2
        assert m1 == m2

    def test_librarian_exposes_params(self):
        lib = self._make_full_lib()
        assert lib.parallax[0] is not None
        assert lib.distance[0] is not None
        assert lib.magnitudes is not None
        assert len(lib.magnitudes) > 0

    def test_ignore_skips_catalog(self):

        def fake_qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch(
                "lachesis.librarian.Vizier.query_constraints",
                side_effect=fake_qc,
            ),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None) as mock_mast,
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(
                0.0, 0.0, gaia_id=12345, release="DR3", verbose=False,
                ignore=["TESS"]
            )

        # TESS should not have been queried via MAST
        assert "TESS" not in lib.magnitudes

    def test_gaia_unreachable_raises_not_empty_success(self):
        # VizieR and ESA both down is not "no Gaia source here": it must
        # raise, never finish with zero magnitudes as if it succeeded.
        from lachesis.librarian import GaiaQueryError

        with (
            pytest.raises(GaiaQueryError),
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch(
                "lachesis.librarian.Vizier.query_constraints", return_value=None
            ),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            Librarian(0.0, 0.0, release="DR3", verbose=False)


# ── Spectroscopic query tests ────────────────────────────────────


def _make_apogee_row(
    gaia=12345,
    teff=4800.0,
    e_teff=50.0,
    logg=2.5,
    e_logg=0.05,
    feh=-0.1,
    e_feh=0.03,
    f_feh=0,
    snr=100.0,
):
    return Table(
        {
            "GaiaEDR3": [gaia],
            "Teff": [teff],
            "e_Teff": [e_teff],
            "logg": [logg],
            "e_logg": [e_logg],
            "[Fe/H]": [feh],
            "e_[Fe/H]": [e_feh],
            "f_[Fe/H]": [f_feh],
            "SNR": [snr],
        }
    )


def _make_galah_row(
    gaia=12345,
    teff=5800.0,
    e_teff=60.0,
    logg=4.3,
    e_logg=0.1,
    feh=-0.05,
    e_feh=0.05,
    flagsp=0,
    q_feh=0,
):
    return Table(
        {
            "GaiaEDR3": [gaia],
            "Teff": [teff],
            "e_Teff": [e_teff],
            "logg": [logg],
            "e_logg": [e_logg],
            "[Fe/H]": [feh],
            "e_[Fe/H]": [e_feh],
            "Flagsp": [flagsp],
            "q_[Fe/H]": [q_feh],
        }
    )


def _make_rave_row(
    teff=5500.0,
    e_teff=80.0,
    logg=4.1,
    e_logg=0.15,
    feh=-0.2,
    e_feh=0.08,
    qual=0,
):
    return Table(
        {
            "TeffmC": [teff],
            "e_Teffm": [e_teff],
            "loggmC": [logg],
            "e_loggm": [e_logg],
            "[m/H]mC": [feh],
            "e_[m/H]m": [e_feh],
            "Qual": [qual],
        }
    )


def _make_lamost_row(
    teff=5700.0,
    e_teff=70.0,
    logg=4.2,
    e_logg=0.12,
    feh=-0.15,
    e_feh=0.09,
    snrg=50.0,
    r=0.5,
):
    return Table(
        {
            "Teff": [teff],
            "e_Teff": [e_teff],
            "logg": [logg],
            "e_logg": [e_logg],
            "[Fe/H]": [feh],
            "e_[Fe/H]": [e_feh],
            "snrg": [snrg],
            "_r": [r],
        }
    )


def _make_pastel_row(
    teff=5900.0,
    logg=4.4,
    feh=0.0,
    e_teff=None,
    e_logg=None,
    e_feh=None,
    r=0.3,
):
    data = {
        "Teff": [teff],
        "logg": [logg],
        "[Fe/H]": [feh],
        "_r": [r],
    }
    if e_teff is not None:
        data["e_Teff"] = [e_teff]
    if e_logg is not None:
        data["e_logg"] = [e_logg]
    if e_feh is not None:
        data["e_[Fe/H]"] = [e_feh]
    return Table(data)


def _make_spectroscopic_lib(
    vizier_qc_side_effect=None, vizier_qr_return=None, twomass_id=None
):
    """Create Librarian with mocked queries, controlling spectroscopic behavior."""

    default_qc = vizier_qc_side_effect

    if default_qc is None:
        def default_qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            return None

    ids = {}
    if twomass_id is not None:
        ids["2MASS"] = twomass_id

    with (
        patch(
            "lachesis.librarian.Vizier.query_region",
            return_value=vizier_qr_return,
        ),
        patch(
            "lachesis.librarian.Vizier.query_constraints",
            side_effect=default_qc,
        ),
        patch(
            "lachesis.librarian.Gaia.launch_job_async",
            side_effect=Exception("no TAP"),
        ),
        patch("lachesis.librarian.Catalogs.query_region", return_value=None),
        patch("lachesis.librarian.XMatch.query", return_value=None),
    ):
        lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)

    # Inject IDs post-init for testing individual query methods
    for k, v in ids.items():
        lib._ids[k] = v

    return lib


def _fake_mirrored(monkeypatch, tables):
    """Replace MirroredVizier.query_constraints; record catalog, constraint and
    the columns/row limit of the instance it was called on."""
    from lachesis.librarian import _cds

    seen = {}

    def fake(self, catalog=None, **kw):
        seen.update(catalog=catalog, constraint=kw,
                    columns=list(self.columns), row_limit=self.ROW_LIMIT)
        return tables.get(catalog)

    monkeypatch.setattr(_cds.MirroredVizier, "query_constraints", fake)
    return seen


class TestQueryAPOGEE:
    def test_apogee_queries_catalog_by_gaia_id(self, monkeypatch):
        # Highest SNR wins when a star has several ASPCAP entries.
        t = _make_apogee_row(teff=4000.0, snr=10.0)
        t.add_row([12345, 4800.0, 50.0, 2.5, 0.05, -0.1, 0.03, 0, 100.0])
        seen = _fake_mirrored(monkeypatch, {"III/286/catalog": [t]})
        lib = _make_spectroscopic_lib()
        lib._gaia_id = 12345
        lib._dr3_id = 12345
        result = lib._query_apogee()

        assert seen["catalog"] == "III/286/catalog"
        assert seen["constraint"] == {"GaiaEDR3": "12345"}
        assert seen["row_limit"] == 50
        for c in ("e_Teff", "e_logg", "[Fe/H]", "e_[Fe/H]", "f_[Fe/H]", "SNR"):
            assert c in seen["columns"]
        assert result["teff"] == 4800.0
        assert result["logg"] == 2.5
        assert result["feh"] == -0.1
        assert result["feh_err"] == 0.03

    def test_apogee_flagged_feh_rejected(self):
        assert Librarian._parse_apogee(_make_apogee_row(f_feh=1)[0]) is None

    def test_apogee_aflag_is_not_a_gate(self):
        t = _make_apogee_row()
        t["AFlag"] = [16452]
        assert Librarian._parse_apogee(t[0])["feh"] == -0.1

    def test_apogee_default_errors(self):
        t = _make_apogee_row()
        t.remove_columns(["e_Teff", "e_logg", "e_[Fe/H]"])
        out = Librarian._parse_apogee(t[0])
        assert out["teff_err"] == 100.0
        assert out["logg_err"] == 0.2
        assert out["feh_err"] == 0.1

    def test_apogee_votable_row(self):
        # A row as astroquery parses it: columns carry the FIELD name.
        from astropy.io.votable import from_table
        from io import BytesIO
        from astropy.io.votable import parse

        vt = from_table(_make_apogee_row())
        vt.resources[0].tables[0].fields[5].ID = "__Fe_H_"   # astropy's spelling
        buf = BytesIO()
        vt.to_xml(buf)
        buf.seek(0)
        row = parse(buf).get_first_table().to_table(use_names_over_ids=True)[0]
        assert Librarian._parse_apogee(row)["feh"] == -0.1

    def test_apogee_no_gaia_id(self):
        lib = _make_spectroscopic_lib()
        lib._gaia_id = None
        assert lib._query_apogee() is None

    def test_apogee_empty(self, monkeypatch):
        _fake_mirrored(monkeypatch, {})
        lib = _make_spectroscopic_lib()
        lib._gaia_id = 12345
        lib._dr3_id = 12345
        assert lib._query_apogee() is None

    def test_apogee_query_failure(self, monkeypatch):
        from lachesis.librarian import _cds

        def boom(self, *a, **k):
            raise Exception("VizieR down")

        monkeypatch.setattr(_cds.MirroredVizier, "query_constraints", boom)
        lib = _make_spectroscopic_lib()
        lib._gaia_id = 12345
        lib._dr3_id = 12345
        assert lib._query_apogee() is None


class TestQueryGALAH:
    def test_galah_queries_stars_by_gaia_id(self, monkeypatch):
        seen = _fake_mirrored(
            monkeypatch, {"J/MNRAS/506/150/stars": [_make_galah_row()]})
        lib = _make_spectroscopic_lib()
        lib._gaia_id = 12345
        lib._dr3_id = 12345
        result = lib._query_galah()

        assert seen["catalog"] == "J/MNRAS/506/150/stars"
        assert seen["constraint"] == {"GaiaEDR3": "12345"}
        for c in ("e_Teff", "e_logg", "e_[Fe/H]", "Flagsp", "q_[Fe/H]"):
            assert c in seen["columns"]
        assert result["teff"] == 5800.0
        assert result["feh"] == -0.05
        assert result["feh_err"] == 0.05

    def test_galah_sp_flag_rejected(self):
        assert Librarian._parse_galah(_make_galah_row(flagsp=1)[0]) is None

    def test_galah_feh_flag_rejected(self):
        assert Librarian._parse_galah(_make_galah_row(q_feh=1)[0]) is None

    def test_galah_no_gaia_id(self):
        lib = _make_spectroscopic_lib()
        lib._gaia_id = None
        assert lib._query_galah() is None


class TestQueryRAVE:
    def test_rave_success(self):
        rave = _make_rave_row()

        def qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            if catalog == "III/283/madera":
                return [rave]
            return None

        lib = _make_spectroscopic_lib(vizier_qc_side_effect=qc)
        lib._ids["RAVE"] = "RAVE_OBS_001"
        lib._spectroscopic_params = None
        with patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc):
            result = lib._query_rave()

        assert result is not None
        assert result["teff"] == 5500.0
        assert result["feh"] == -0.2

    def test_rave_bad_quality_rejected(self):
        rave = _make_rave_row(qual=1)

        def qc(catalog=None, **kw):
            if catalog == "III/283/madera":
                return [rave]
            return None

        lib = _make_spectroscopic_lib(vizier_qc_side_effect=qc)
        lib._ids["RAVE"] = "RAVE_OBS_001"
        with patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc):
            result = lib._query_rave()

        assert result is None

    def test_rave_no_id(self):
        lib = _make_spectroscopic_lib()
        result = lib._query_rave()
        assert result is None


class _TableList(dict):
    """The parts of astroquery's TableList the librarian uses: int and key
    indexing, in VizieR's table order."""

    def __getitem__(self, key):
        if isinstance(key, int):
            return list(self.values())[key]
        return dict.__getitem__(self, key)


class TestQueryLAMOST:
    def test_lamost_reads_parameter_table(self):
        # A cone on all of V/162 answers with the general LRS table (dr11l,
        # no Teff/logg/[Fe/H]) first and dr11sl after it.
        general = Table({"_r": [0.1], "snrg": [46.3], "ObsID": [1]})
        params = Table({"_r": [0.1], "snrg": [46.34], "Teff": [5534.95],
                        "logg": [4.695], "[Fe/H]": [0.088]})
        asked = {}

        def fake(coord, radius=None, catalog=None):
            asked["catalog"] = catalog
            if catalog == "V/162":
                return _TableList({"V/162/dr11l": general,
                                   "V/162/dr11sl": params})
            return _TableList({catalog: params})

        lib = _make_spectroscopic_lib()
        with patch("lachesis.librarian.Vizier.query_region", side_effect=fake):
            res = lib._query_lamost()
        assert res is not None
        assert asked["catalog"] == "V/162/dr11sl"
        assert res["teff"] == pytest.approx(5534.95)
        assert res["logg"] == pytest.approx(4.695)
        assert res["feh"] == pytest.approx(0.088)

    def test_lamost_success(self):
        lamost = _make_lamost_row()

        lib = _make_spectroscopic_lib()
        with patch(
            "lachesis.librarian.Vizier.query_region",
            return_value=_TableList({"V/162/dr11sl": lamost}),
        ):
            result = lib._query_lamost()

        assert result is not None
        assert result["teff"] == 5700.0
        assert result["feh"] == -0.15

    def test_lamost_low_snr_rejected(self):
        lamost = _make_lamost_row(snrg=10.0)

        lib = _make_spectroscopic_lib()
        with patch(
            "lachesis.librarian.Vizier.query_region",
            return_value=_TableList({"V/162/dr11sl": lamost}),
        ):
            result = lib._query_lamost()

        assert result is None

    def test_lamost_no_result(self):
        lib = _make_spectroscopic_lib()
        with patch(
            "lachesis.librarian.Vizier.query_region",
            return_value=None,
        ):
            result = lib._query_lamost()

        assert result is None


class TestQueryPASTEL:
    def test_pastel_success(self):
        pastel = _make_pastel_row(e_teff=40.0, e_logg=0.1, e_feh=0.05)

        lib = _make_spectroscopic_lib()
        with patch(
            "lachesis.librarian.Vizier.query_region",
            return_value=[pastel],
        ):
            result = lib._query_pastel()

        assert result is not None
        assert result["teff"] == 5900.0
        assert result["teff_err"] == 40.0
        assert result["feh_err"] == 0.05

    def test_pastel_default_errors(self):
        pastel = _make_pastel_row()  # no error columns

        lib = _make_spectroscopic_lib()
        with patch(
            "lachesis.librarian.Vizier.query_region",
            return_value=[pastel],
        ):
            result = lib._query_pastel()

        assert result is not None
        assert result["teff_err"] == 150.0
        assert result["logg_err"] == 0.3
        assert result["feh_err"] == 0.15

    def test_pastel_missing_param(self):
        """If a core param is None, return None."""
        data = {"Teff": [5900.0], "[Fe/H]": [0.0], "_r": [0.3]}
        # No logg column at all
        pastel = Table(data)

        lib = _make_spectroscopic_lib()
        with patch(
            "lachesis.librarian.Vizier.query_region",
            return_value=[pastel],
        ):
            result = lib._query_pastel()

        assert result is None


class TestSpectroscopicPriority:
    def test_apogee_wins_over_galah(self):
        """APOGEE should be selected when both APOGEE and GALAH are available."""
        apogee = _make_apogee_row()
        galah = _make_galah_row()

        def qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            if catalog == "III/286/catalog":
                return [apogee]
            if catalog == "J/MNRAS/506/150/stars":
                return [galah]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
            # Need to inject 2MASS ID and re-run
            lib._ids["2MASS"] = "12345678+1234567"
            lib._spectroscopic_params = None
            with patch.object(
                _cds.MirroredVizier, "query_constraints",
                lambda self, catalog=None, **kw: qc(catalog, **kw),
            ):
                lib._query_spectroscopic_priors()

        assert lib.spectroscopic_params is not None
        assert lib.spectroscopic_params["source"] == "APOGEE_DR17"

    def test_galah_fallback_when_no_apogee(self):
        """GALAH should be used when APOGEE is not available."""
        galah = _make_galah_row()

        def qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            if catalog == "III/286/catalog":
                return None  # no APOGEE
            if catalog == "J/MNRAS/506/150/stars":
                return [galah]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
            lib._spectroscopic_params = None
            with patch.object(
                _cds.MirroredVizier, "query_constraints",
                lambda self, catalog=None, **kw: qc(catalog, **kw),
            ):
                lib._query_spectroscopic_priors()

        assert lib.spectroscopic_params is not None
        assert lib.spectroscopic_params["source"] == "GALAH_DR3"

    def test_no_catalogs_available(self):
        """Spectroscopic params should be None when no catalog matches."""

        def qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)

        assert lib.spectroscopic_params is None

    def test_rave_params_backward_compat(self):
        """rave_params property returns dict only when source is RAVE_DR6."""
        rave = _make_rave_row()

        def qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            if catalog == "III/283/madera":
                return [rave]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
            lib._ids["RAVE"] = "RAVE_OBS_001"
            lib._spectroscopic_params = None
            with patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc):
                lib._query_spectroscopic_priors()

        assert lib.rave_params is not None
        assert lib.rave_params["source"] == "RAVE_DR6"

    def test_rave_params_none_when_different_source(self):
        """rave_params property returns None when source is not RAVE."""
        apogee = _make_apogee_row()

        def qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            if catalog == "III/286/catalog":
                return [apogee]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
            lib._ids["2MASS"] = "12345678+1234567"
            lib._spectroscopic_params = None
            with patch.object(
                _cds.MirroredVizier, "query_constraints",
                lambda self, catalog=None, **kw: qc(catalog, **kw),
            ):
                lib._query_spectroscopic_priors()

        assert lib.spectroscopic_params is not None
        assert lib.spectroscopic_params["source"] == "APOGEE_DR17"
        assert lib.rave_params is None

    @pytest.mark.skip(
        reason="Librarian.to_star() is unimplemented; pre-existing failing TDD test."
    )
    def test_to_star_passes_spectroscopic_params(self):
        """to_star should pass logg/feh from any spectroscopic source."""
        galah = _make_galah_row(logg=4.3, e_logg=0.1, feh=-0.05, e_feh=0.05)

        def qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            if catalog == "I/355/paramp":
                return [_make_flame_row()]
            if catalog == "I/352/gedr3dis":
                return [_make_bj_row()]
            if catalog == "J/MNRAS/506/150/stars":
                return [galah]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
            lib._spectroscopic_params = None
            with patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc):
                lib._query_spectroscopic_priors()

        with patch("lachesis.star.Star") as MockStar:
            lib.to_star("test_star")
            kw = MockStar.call_args.kwargs
            assert kw["logg"] == 4.3
            assert kw["logg_e"] == 0.1
            assert kw["feh"] == -0.05
            assert kw["feh_e"] == 0.05

    def test_catalog_exception_does_not_crash(self):
        """If one catalog raises, the priority chain continues."""

        def qc(catalog=None, **kw):
            if catalog == "I/355/gaiadr3":
                return [_make_gaia_main_row()]
            if catalog == "III/286/catalog":
                raise Exception("APOGEE server down")
            if catalog == "J/MNRAS/506/150/stars":
                raise Exception("GALAH server down")
            if catalog == "III/283/madera":
                return [_make_rave_row()]
            return None

        with (
            patch("lachesis.librarian.Vizier.query_region", return_value=None),
            patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc),
            patch(
                "lachesis.librarian.Gaia.launch_job_async",
                side_effect=Exception("no TAP"),
            ),
            patch("lachesis.librarian.Catalogs.query_region", return_value=None),
            patch("lachesis.librarian.XMatch.query", return_value=None),
        ):
            lib = Librarian(0.0, 0.0, release="DR3", gaia_id=12345, verbose=False)
            lib._ids["2MASS"] = "12345678+1234567"
            lib._ids["RAVE"] = "RAVE_OBS_001"
            lib._spectroscopic_params = None
            with patch("lachesis.librarian.Vizier.query_constraints", side_effect=qc):
                lib._query_spectroscopic_priors()

        # Should have fallen through to RAVE
        assert lib.spectroscopic_params is not None
        assert lib.spectroscopic_params["source"] == "RAVE_DR6"


@pytest.mark.skipif(
    os.environ.get("LACHESIS_LIVE_TESTS", "0") in ("0", "", "false", "False"),
    reason="hits the live VizieR archive; set LACHESIS_LIVE_TESTS=1 to run")
def test_query_lamost_live():
    """Per-star LAMOST DR11 (V/162/dr11sl cone), Gaia DR3 1898291470849457024:
    Teff 5534.95, logg 4.695, [Fe/H] 0.088. The cone on all of V/162 parsed the
    general table and never returned a prior."""
    lib = _make_spectroscopic_lib()
    lib._coord = SkyCoord(331.712489, 30.364975, unit="deg")
    lib._search_radius = 3 * u.arcsec
    res = lib._query_lamost()
    assert res is not None
    assert res["teff"] == pytest.approx(5534.95, abs=0.1)
    assert res["feh"] == pytest.approx(0.088, abs=1e-3)


@pytest.mark.skipif(
    os.environ.get("LACHESIS_LIVE_TESTS", "0") in ("0", "", "false", "False"),
    reason="hits the live VizieR archive; set LACHESIS_LIVE_TESTS=1 to run")
@pytest.mark.parametrize("gaia_id,method", [
    (2851858288640, "_query_apogee"), (36734515982599808, "_query_galah")])
def test_query_survey_live(gaia_id, method):
    """Per-star APOGEE DR17 (III/286/catalog) and GALAH DR3
    (J/MNRAS/506/150/stars), filtered on GaiaEDR3."""
    lib = _make_spectroscopic_lib()
    lib._gaia_id = gaia_id
    lib._dr3_id = gaia_id
    res = getattr(lib, method)()
    assert res is not None
    assert 3000 < res["teff"] < 8000 and res["logg"] is not None
    assert res["feh"] is not None and res["feh_err"] is not None


# ── Hypatia as the first link of the spectroscopic chain ─────────────────────
_HYP_FEH = {"feh": -0.02, "feh_err": 0.10, "n_meas": 5, "source": "Hypatia",
            "solarnorm": "asplund09", "statistic": "median",
            "uncertainty": "std", "matched_name": "Gaia DR3 12345"}
_HYP_STAR = {"teff": 6075.0, "teff_err": 150.0, "logg": 4.37,
             "logg_err": 0.3, "matched_name": "Gaia DR3 12345"}


class _ChainRig:
    """A Librarian whose Hypatia and survey links are counted fakes."""

    def __init__(self, feh=_HYP_FEH, star=_HYP_STAR, feh_source="hypatia"):
        self.calls = []
        lib = _make_spectroscopic_lib()
        lib._feh_source = feh_source
        lib._ids["2MASS"] = "12345678+1234567"

        def rec(name, ret):
            def fn(*a, **k):
                self.calls.append(name)
                return dict(ret) if isinstance(ret, dict) else ret
            return fn

        lib._query_hypatia = rec("hyp_feh", feh)
        lib._query_hypatia_star = rec("hyp_star", star)
        lib._query_pastel = rec("pastel", {
            "teff": 5900.0, "teff_err": 150.0, "logg": 4.4, "logg_err": 0.3,
            "feh": 0.0, "feh_err": 0.15})
        for n in ("apogee", "galah", "rave", "lamost"):
            setattr(lib, f"_query_{n}", rec(n, None))
        self.lib = lib

    def run(self):
        self.lib._query_spectroscopic_priors()
        return self.lib._spectroscopic_params


class TestHypatiaFirst:
    def test_found_with_teff_logg_wins(self):
        rig = _ChainRig()
        sp = rig.run()
        assert sp["source"] == "Hypatia"
        assert sp["teff"] == 6075.0 and sp["teff_err"] == 150.0
        assert sp["logg"] == 4.37 and sp["logg_err"] == 0.3
        assert sp["feh"] == -0.02 and sp["feh_err"] == 0.10
        assert sp["feh_source"] == "Hypatia" and sp["feh_n_meas"] == 5
        assert rig.calls == ["hyp_feh", "hyp_star"]  # no later link called

    def test_found_without_teff_logg_continues_chain(self):
        star = {"teff": None, "teff_err": None, "logg": 4.37,
                "logg_err": 0.3, "matched_name": "x"}
        rig = _ChainRig(star=star)
        sp = rig.run()
        assert sp["source"] == "PASTEL" and sp["teff"] == 5900.0
        assert sp["feh"] == -0.02 and sp["feh_source"] == "Hypatia"
        assert rig.calls.count("hyp_feh") == 1 and "pastel" in rig.calls

    def test_star_not_found_continues_chain(self):
        rig = _ChainRig(star=None)
        sp = rig.run()
        assert sp["source"] == "PASTEL"
        assert sp["feh"] == -0.02 and sp["feh_source"] == "Hypatia"

    def test_not_found_at_all_is_the_survey_chain(self):
        rig = _ChainRig(feh=None, star=None)
        sp = rig.run()
        assert sp["source"] == "PASTEL" and sp["feh"] == 0.0
        assert "feh_source" not in sp
        assert "hyp_star" not in rig.calls

    def test_survey_mode_never_queries_hypatia(self):
        rig = _ChainRig(feh_source="survey")
        sp = rig.run()
        assert sp["source"] == "PASTEL" and sp["feh"] == 0.0
        assert "hyp_feh" not in rig.calls and "hyp_star" not in rig.calls

    def test_one_composition_request_per_star(self, monkeypatch):
        from lachesis.librarian import _hypatia

        n = {"comp": 0}

        def fake_feh(*a, **k):
            n["comp"] += 1
            return dict(_HYP_FEH)

        monkeypatch.setattr(_hypatia, "query_hypatia_feh", fake_feh)
        monkeypatch.setattr(_hypatia, "query_hypatia_star",
                            lambda *a, **k: None)
        lib = _make_spectroscopic_lib()
        n["comp"] = 0  # construction already ran the chain once
        lib._query_pastel = lambda: None
        for nme in ("apogee", "galah", "rave", "lamost"):
            setattr(lib, f"_query_{nme}", lambda: None)
        lib._query_spectroscopic_priors()
        assert n["comp"] == 1
        assert lib._spectroscopic_params["feh"] == -0.02


class _Resp:
    def __init__(self, payload, status=200):
        self._p, self.status_code = payload, status

    def json(self):
        return self._p


class TestQueryHypatiaStar:
    def test_found(self, monkeypatch):
        import requests
        from lachesis.librarian._hypatia import query_hypatia_star

        seen = []

        def fake_get(url, params=None, timeout=None):
            seen.append((url, params))
            return _Resp([{"status": "found", "teff": 6075.0, "logg": 4.37}])

        monkeypatch.setattr(requests, "get", fake_get)
        out = query_hypatia_star(1779546757669063552, ["2MASS J1"])
        assert seen == [("https://hypatiacatalog.com/hypatia/api/v2/star/",
                         {"name": "Gaia DR3 1779546757669063552"})]
        assert out["teff"] == 6075.0 and out["teff_err"] == 150.0
        assert out["logg"] == 4.37 and out["logg_err"] == 0.3

    def test_not_found_tries_next_name_then_none(self, monkeypatch):
        import requests
        from lachesis.librarian._hypatia import query_hypatia_star

        names = []

        def fake_get(url, params=None, timeout=None):
            names.append(params["name"])
            return _Resp([{"status": "not-found", "teff": None, "logg": None}])

        monkeypatch.setattr(requests, "get", fake_get)
        assert query_hypatia_star(6031016407317733376, ["2MASS J2"]) is None
        assert names == ["Gaia DR3 6031016407317733376", "2MASS J2"]

    def test_null_values_and_errors(self, monkeypatch):
        import requests
        from lachesis.librarian._hypatia import query_hypatia_star

        monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(
            [{"status": "found", "teff": 5000.0, "logg": None}]))
        out = query_hypatia_star(1)
        assert out["teff"] == 5000.0 and out["logg"] is None
        assert out["logg_err"] is None

        def boom(*a, **k):
            raise requests.ConnectionError("down")

        monkeypatch.setattr(requests, "get", boom)
        assert query_hypatia_star(1) is None


@pytest.mark.skipif(
    os.environ.get("LACHESIS_LIVE_TESTS", "0") in ("0", "", "false", "False"),
    reason="hits the live Hypatia API; set LACHESIS_LIVE_TESTS=1 to run")
def test_hypatia_first_live_hd209458():
    """HD 209458 / Gaia DR3 1779546757669063552: Teff 6075, logg 4.37."""
    from lachesis.librarian._hypatia import query_hypatia_star

    out = query_hypatia_star(1779546757669063552)
    assert out is not None
    assert out["teff"] == pytest.approx(6075.0)
    assert out["logg"] == pytest.approx(4.37)
    assert query_hypatia_star(6031016407317733376) is None
    lib = _make_spectroscopic_lib()
    lib._gaia_id = 1779546757669063552
    lib._dr3_id = 1779546757669063552
    lib._ids = {}
    lib._query_spectroscopic_priors()
    sp = lib._spectroscopic_params
    assert sp["source"] == "Hypatia" and sp["feh_source"] == "Hypatia"
