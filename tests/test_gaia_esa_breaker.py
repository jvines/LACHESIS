"""Gaia source resolution and the ESA archive circuit breaker (offline)."""

import time
from unittest.mock import MagicMock, patch

import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from lachesis.librarian import Librarian, _api
from lachesis.librarian._api import GaiaQueryError, _ESA_HOST, _cds

COORD = SkyCoord(ra=10.0, dec=-20.0, unit="deg")
RADIUS = 15.0 * u.arcsec


@pytest.fixture(autouse=True)
def _clean_breaker():
    _cds.breaker.clear()
    yield
    _cds.breaker.clear()


@pytest.fixture
def real_esa(monkeypatch):
    """Undo the conftest stub so _esa_first_row runs its real body."""
    monkeypatch.undo()


def _unsorted_cone():
    # Row 0 is a bright neighbour 9" away; the target (1 ") is last.
    return [Table({"Source": [111, 222, 333], "_r": [9.0, 4.0, 1.0]})]


def _vizier_with(result=None, exc=None):
    mv = MagicMock()
    if exc is not None:
        mv.return_value.query_region.side_effect = exc
    else:
        mv.return_value.query_region.return_value = result
    return mv


def test_vizier_cone_returns_nearest_not_row_zero():
    with patch.object(_cds, "MirroredVizier", _vizier_with(_unsorted_cone())), \
            patch.object(_api, "_esa_first_row", return_value=None) as esa:
        assert _api._resolve_source_id(COORD, RADIUS) == 333
    esa.assert_not_called()


def test_esa_timeout_does_not_matter_when_vizier_answers():
    with patch.object(_cds, "MirroredVizier", _vizier_with(_unsorted_cone())), \
            patch.object(_api.Gaia, "launch_job", side_effect=TimeoutError) as lj:
        assert _api._resolve_source_id(COORD, RADIUS) == 333
    lj.assert_not_called()


def test_esa_answers_when_vizier_fails():
    with patch.object(_cds, "MirroredVizier", _vizier_with(exc=Exception("down"))), \
            patch.object(_api, "_esa_first_row",
                         return_value={"source_id": 777, "ang_sep": 1e-5}):
        assert _api._resolve_source_id(COORD, RADIUS) == 777


def test_no_source_is_none_not_an_error():
    with patch.object(_cds, "MirroredVizier", _vizier_with([])):
        assert _api._resolve_source_id(COORD, RADIUS) is None
    with patch.object(_cds, "MirroredVizier", _vizier_with(exc=Exception("x"))), \
            patch.object(_api, "_esa_first_row", return_value={}):
        assert _api._resolve_source_id(COORD, RADIUS) is None


def test_both_failing_raises_gaia_query_error():
    assert issubclass(GaiaQueryError, RuntimeError)
    with patch.object(_cds, "MirroredVizier", _vizier_with(exc=Exception("down"))), \
            patch.object(_api, "_esa_first_row", return_value=None):
        with pytest.raises(GaiaQueryError):
            _api._resolve_source_id(COORD, RADIUS)


def test_librarian_construction_raises_when_gaia_unreachable():
    with patch.object(_cds, "MirroredVizier", _vizier_with(exc=Exception("down"))), \
            patch.object(_api, "_esa_first_row", return_value=None):
        with pytest.raises(GaiaQueryError):
            Librarian(10.0, -20.0, release="DR3", verbose=False)


def test_librarian_method_uses_the_shared_helper():
    lib = Librarian.__new__(Librarian)
    lib.gaia_release = "DR3"
    lib._dr3_id = None
    lib._gaia_id = None
    lib._coord = COORD
    lib._search_radius = RADIUS
    with patch.object(_api, "_resolve_source_id", return_value=42) as helper:
        lib._resolve_gaia_id()
    helper.assert_called_once_with(COORD, RADIUS, "DR3")
    assert lib._gaia_id == 42


def test_open_breaker_skips_esa_without_calling_gaia(real_esa):
    _cds.breaker.trip(_ESA_HOST, "test")
    t0 = time.monotonic()
    with patch.object(_api.Gaia, "launch_job") as lj, \
            patch.object(_api.Gaia, "launch_job_async") as lja:
        assert _api._esa_first_row("SELECT 1") is None
        assert _api._esa_gaia_main(1) is None
        assert _api._esa_gaia_flame(1) is None
        assert _api._esa_bailer_jones(1) is None
        assert _api._esa_cone_source_id(1.0, 2.0, 0.001) is None
    lj.assert_not_called()
    lja.assert_not_called()
    assert time.monotonic() - t0 < 1.0


def test_timeout_trips_breaker_and_skips_async(real_esa):
    with patch.object(_api.Gaia, "launch_job", side_effect=TimeoutError) as lj, \
            patch.object(_api.Gaia, "launch_job_async") as lja:
        assert _api._esa_first_row("SELECT 1") is None
        assert _cds.breaker.is_down(_ESA_HOST)
        assert _api._esa_first_row("SELECT 1") is None
    assert lj.call_count == 1
    lja.assert_not_called()


def test_sync_error_still_retries_async_without_tripping(real_esa):
    job = MagicMock()
    job.get_results.return_value = Table({"source_id": [5]})
    with patch.object(_api.Gaia, "launch_job", side_effect=ValueError("queue full")), \
            patch.object(_api.Gaia, "launch_job_async", return_value=job):
        assert _api._esa_first_row("SELECT 1") == {"source_id": 5}
    assert not _cds.breaker.is_down(_ESA_HOST)


def test_success_resets_breaker(real_esa):
    # A trip whose window has lapsed is cleared by the next success.
    _cds.breaker.trip(_ESA_HOST, "test")
    job = MagicMock()
    job.get_results.return_value = Table({"source_id": [5]})
    launch = MagicMock(return_value=job)
    _cds.breaker._until[_ESA_HOST] = time.monotonic() - 1  # window lapsed
    with patch.object(_api.Gaia, "launch_job", launch):
        assert _api._esa_first_row("SELECT 1") == {"source_id": 5}
    assert _ESA_HOST not in _cds.breaker._until


def test_crossmatch_goes_straight_to_fallback_while_esa_is_down():
    _cds.breaker.trip(_ESA_HOST, "test")
    lib = Librarian.__new__(Librarian)
    lib.gaia_release = "DR3"
    lib._dr3_id = None
    lib._gaia_id = 99
    lib._dr3_id = 99
    lib._ids = {}
    lib._ignore = set()
    with patch.object(_api, "_esa_table") as tq, \
            patch.object(_api.Gaia, "launch_job_async") as lja, \
            patch.object(Librarian, "_xmatch_fallback") as fb:
        lib._query_crossmatches()
    tq.assert_not_called()
    lja.assert_not_called()
    needed = fb.call_args.args[0]
    assert needed and "Gaia" not in needed


def test_http_error_retries_async_without_tripping(real_esa):
    # requests.HTTPError is an OSError, but it means ESA answered (full sync
    # queue), not that the host is unreachable.
    import requests
    job = MagicMock()
    job.get_results.return_value = Table({"source_id": [5]})
    with patch.object(_api.Gaia, "launch_job",
                      side_effect=requests.HTTPError("503")), \
            patch.object(_api.Gaia, "launch_job_async", return_value=job):
        assert _api._esa_first_row("SELECT 1") == {"source_id": 5}
    assert not _cds.breaker.is_down(_ESA_HOST)


def test_empty_mirror_cone_is_confirmed_with_esa():
    # CDS primary down, a mirror answers an empty cone: not proof of absence.
    _cds.breaker.trip(_api._PRIMARY_VIZIER, "test")
    with patch.object(_cds, "MirroredVizier", _vizier_with([Table({"Source": []})])), \
            patch.object(_api, "_esa_first_row",
                         return_value={"source_id": 777, "ang_sep": 1e-5}) as esa:
        assert _api._resolve_source_id(COORD, RADIUS) == 777
    esa.assert_called_once()
