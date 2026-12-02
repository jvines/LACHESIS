"""Gaia DR4 switch: ADQL, zero-point, photometric offsets, id mapping, and one
live smoke test (skipped when the ESA archive is unreachable or overloaded)."""

import time
from unittest.mock import patch

import numpy as np
import pytest

from lachesis.librarian import Librarian, _api
from lachesis.librarian._api import (
    _DR4_PHOT_OFFSET,
    _PLX_ZEROPOINT,
    _corrected_parallax,
    _dr4_mag,
    _dr4_neighbourhood_adql,
    _gaia_dr4_flame_adql,
    _gaia_dr4_main_adql,
    _normalize_release,
    _pick_neighbour,
    _vizier_gaia_main,
    dr3_to_dr4_id,
    dr4_to_dr3_id,
)

SMOKE_ID = 6837758363830179328


# ── ADQL strings ────────────────────────────────────────────────


def test_dr4_main_adql_uses_dr4_tables_and_nss_fallback():
    q = _gaia_dr4_main_adql(SMOKE_ID)
    assert "gaiadr4.gaia_source" in q
    assert "gaiadr3" not in q
    assert "tentative_parallax_bias" in q
    assert "LEFT JOIN gaiadr4.nss_acceleration_astro" in q
    assert "LEFT JOIN gaiadr4.nss_two_body_orbit" in q
    assert "COALESCE(g.parallax, a.parallax, o.parallax)" in q
    assert "COALESCE(g.ruwe, a.ruwe)" in q
    assert f"g.source_id = {SMOKE_ID}" in q
    assert q.startswith("SELECT TOP 1")  # several two-body-orbit rows possible


def test_dr4_main_adql_has_no_columns_missing_in_dr4():
    q = _gaia_dr4_main_adql(1)
    assert "phot_bp_rp_excess_factor" not in q
    assert "astrometric_params_solved" not in q


def test_dr4_flame_adql():
    q = _gaia_dr4_flame_adql(SMOKE_ID)
    assert "gaiadr4.ap_xp" in q
    assert "astrophysical_parameters" not in q
    for c in ("radius_flame", "lum_flame", "mass_flame", "age_flame"):
        assert f"{c}_lower" in q and f"{c}_upper" in q


def test_neighbourhood_adql_both_directions():
    q = _dr4_neighbourhood_adql(dr4_id=5)
    assert "gaiadr4.dr3_neighbourhood" in q and "WHERE source_id = 5" in q
    q = _dr4_neighbourhood_adql(dr3_id=7)
    assert "WHERE dr3_source_id = 7" in q
    with pytest.raises(ValueError):
        _dr4_neighbourhood_adql()
    with pytest.raises(ValueError):
        _dr4_neighbourhood_adql(dr4_id=1, dr3_id=2)


def test_dr4_cone_adql_reads_dr4_gaia_source():
    captured = []
    with patch.object(_api, "_esa_first_row",
                      side_effect=lambda q: captured.append(q) or {}):
        assert _api._esa_cone_source_id(10.0, -20.0, 0.001, "DR4") == {}
        _api._esa_cone_source_id(10.0, -20.0, 0.001)
    assert "gaiadr4.gaia_source" in captured[0]
    assert "gaiadr3.gaia_source" in captured[1]


# ── Zero point and photometry ───────────────────────────────────


def test_parallax_dr4_subtracts_tentative_bias():
    assert _corrected_parallax(13.664063, "DR4", -0.050070) == \
        pytest.approx(13.664063 + 0.050070)
    assert _corrected_parallax(5.0, "DR4", 0.02) == pytest.approx(4.98)


def test_parallax_dr3_keeps_lindegren():
    assert _corrected_parallax(5.0, "DR3") == pytest.approx(5.0 + _PLX_ZEROPOINT)
    # a DR4 bias passed for DR3 is ignored
    assert _corrected_parallax(5.0, "DR3", -0.05) == pytest.approx(5.037)


def test_parallax_dr4_without_bias_is_uncorrected():
    assert _corrected_parallax(5.0, "DR4", None) == 5.0
    assert _corrected_parallax(5.0, "DR4", np.nan) == 5.0
    assert _corrected_parallax(None, "DR4", 0.1) is None


def test_photometric_offsets():
    assert _DR4_PHOT_OFFSET == {"G": 0.0036, "BP": 0.0060, "RP": 0.0}
    assert _dr4_mag(10.0, "G") == pytest.approx(10.0036)
    assert _dr4_mag(10.0, "BP") == pytest.approx(10.0060)
    assert _dr4_mag(10.0, "RP") == pytest.approx(10.0)
    assert _dr4_mag(None, "G") is None


_ROW = {
    "source_id": 1, "ra": 1.0, "dec": 2.0, "pmra": 1.0, "pmdec": 2.0,
    "parallax": 10.0, "parallax_error": 0.1, "ruwe": 1.0,
    "tentative_parallax_bias": -0.05,
    "phot_g_mean_mag": 8.0, "phot_g_mean_flux_over_error": 5000.0,
    "phot_bp_mean_mag": 8.5, "phot_bp_mean_flux_over_error": 2000.0,
    "phot_rp_mean_mag": 7.5, "phot_rp_mean_flux_over_error": 3000.0,
}


def test_vizier_naming_applies_offsets_only_for_dr4():
    d4 = _vizier_gaia_main(dict(_ROW), "DR4")
    d3 = _vizier_gaia_main(dict(_ROW), "DR3")
    assert d4["Gmag"] == pytest.approx(8.0036)
    assert d4["BPmag"] == pytest.approx(8.506)
    assert d4["RPmag"] == pytest.approx(7.5)
    assert d4["PlxBias"] == -0.05
    assert d3["Gmag"] == 8.0 and "PlxBias" not in d3
    # the Riello+21 zero-point floor stays in the errors for both releases
    assert d4["e_Gmag"] == d3["e_Gmag"] > 0.0027


def test_release_validation():
    assert _normalize_release("dr4") == "DR4"
    assert _normalize_release("DR3") == "DR3"
    with pytest.raises(ValueError):
        _normalize_release("DR5")


# ── dr3_neighbourhood selection rule ────────────────────────────


def _r(dr4, dr3, ang, prob):
    return {"source_id": dr4, "dr3_source_id": dr3,
            "angular_distance": ang, "probable_match": prob}


def test_pick_prefers_probable_match_with_smallest_distance():
    rows = [_r(1, 10, 30.0, True), _r(1, 11, 5.0, True),
            _r(1, 1, 1.0, False)]
    best = _pick_neighbour(rows, lambda r: r["dr3_source_id"] == 1)
    assert best["dr3_source_id"] == 11


def test_pick_falls_back_to_identical_id():
    rows = [_r(1, 10, 20.0, False), _r(1, 1, 354.0, False)]
    best = _pick_neighbour(rows, lambda r: r["dr3_source_id"] == 1)
    assert best["dr3_source_id"] == 1


def test_pick_none_when_nothing_qualifies():
    rows = [_r(1, 10, 20.0, False), _r(1, 12, 3.0, False)]
    assert _pick_neighbour(rows, lambda r: r["dr3_source_id"] == 1) is None
    assert _pick_neighbour([], lambda r: True) is None


def test_id_mapping_both_directions():
    rows = [_r(100, 200, 4.0, True), _r(100, 100, 300.0, False)]
    with patch.object(_api, "_neighbour_rows", return_value=rows):
        assert dr4_to_dr3_id(100) == 200
        assert dr3_to_dr4_id(200) == 100
    same = [_r(100, 100, 354.0, False)]
    with patch.object(_api, "_neighbour_rows", return_value=same):
        assert dr4_to_dr3_id(100) == 100
        assert dr3_to_dr4_id(100) == 100
    with patch.object(_api, "_neighbour_rows", return_value=[]):
        assert dr4_to_dr3_id(100) == {}
    with patch.object(_api, "_neighbour_rows", return_value=None):
        assert dr4_to_dr3_id(100) is None


# ── Librarian wiring (offline) ──────────────────────────────────


def _lib_for(release, esa_main=None, dr3=None):
    """A Librarian with every network call stubbed; only Gaia params active."""
    flame = {"Rad-Flame": 1.0, "b_Rad-Flame": 0.9, "B_Rad-Flame": 1.1}
    with patch.object(_api, "_esa_gaia_main", return_value=esa_main), \
            patch.object(_api, "_esa_gaia_flame", return_value=flame), \
            patch.object(_api, "dr4_to_dr3_id", return_value=dr3), \
            patch.object(Librarian, "_query_crossmatches"), \
            patch.object(Librarian, "_query_bailer_jones"), \
            patch.object(Librarian, "_fetch_photometry"), \
            patch.object(Librarian, "_impute_zero_errors"), \
            patch.object(Librarian, "_query_spectroscopic_priors"), \
            patch.object(Librarian, "_query_extinction"):
        return Librarian(0.0, 0.0, gaia_id=SMOKE_ID, release=release,
                         verbose=False)


def test_librarian_dr4_uses_bias_offsets_and_dr3_id():
    main = _vizier_gaia_main(dict(_ROW), "DR4")
    lib = _lib_for("DR4", main, dr3=555)
    assert lib.gaia_release == "DR4"
    assert lib.gaia_id == SMOKE_ID and lib.dr3_id == 555
    assert lib.parallax[0] == pytest.approx(10.0 + 0.05)
    assert lib.magnitudes["Gaia_G"][0] == pytest.approx(8.0036)
    assert lib.magnitudes["Gaia_BP"][0] == pytest.approx(8.506)


def test_librarian_dr4_without_dr3_counterpart_skips_dr3_id():
    lib = _lib_for("DR4", _vizier_gaia_main(dict(_ROW), "DR4"), dr3={})
    assert lib.dr3_id is None


def test_librarian_dr4_archive_failure_is_recorded_not_dr3():
    lib = _lib_for("DR4", None, dr3=1)
    assert "Gaia DR4" in lib.failed_queries
    assert lib.parallax is None


def test_librarian_default_release_is_dr4_and_rejects_unknown():
    with pytest.raises(ValueError):
        Librarian(0.0, 0.0, gaia_id=1, release="DR9", verbose=False)
    import inspect
    assert inspect.signature(Librarian).parameters["release"].default == "DR4"


# ── Live smoke test ─────────────────────────────────────────────


def test_live_dr4_smoke_nss_fallback_gives_parallax():
    """6837758363830179328 (G = 6.95) has NULL parallax in gaia_source (DR4
    known issue); the NSS fallback must supply it."""
    import os
    if os.environ.get("LACHESIS_LIVE_TESTS", "0") in ("0", "", "false", "False"):
        pytest.skip("hits the live ESA archive; set LACHESIS_LIVE_TESTS=1")
    from astroquery.gaia import Gaia
    last = None
    for attempt in range(3):
        try:
            tab = Gaia.launch_job(_gaia_dr4_main_adql(SMOKE_ID)).get_results()
            break
        except Exception as e:  # 429/408/503 under release load, or offline
            last = e
            time.sleep(5 * 2 ** attempt)
    else:
        pytest.skip(f"ESA archive unreachable or overloaded: {last}")
    assert len(tab) == 1
    row = tab[0]
    plx = float(row["parallax"])
    assert np.isfinite(plx) and plx > 0
    assert np.isfinite(float(row["phot_g_mean_mag"]))
    assert _corrected_parallax(plx, "DR4",
                               float(row["tentative_parallax_bias"])) > plx
