"""Test fixtures for LACHESIS.

Test data lives in `tests/data/` (not shipped). Tests requiring it are
skipped cleanly when the files are absent, failing the assert at fixture
setup would silently break unrelated tests in some pytest configs.
The location can be overridden with the LACHESIS_TEST_DATA env var.
"""

import os
from pathlib import Path

import pytest

_DEFAULT_TEST_DATA = Path(__file__).parent / "data"
TEST_DATA = Path(os.environ.get("LACHESIS_TEST_DATA", _DEFAULT_TEST_DATA))
SAMPLE_ISO = TEST_DATA / "MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.4_basic.iso"
FULL_ISO = TEST_DATA / "MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.4_full.iso"


# The SFD'98 map that Star queries for the line-of-sight Av bound: baked into
# the test image (Dockerfile.test, LACHESIS_DUSTMAPS_DIR) or fetched once
# (lachesis.dustdata, the same path users take).
@pytest.fixture(scope="session", autouse=True)
def _sfd_dustmap():
    """Every Star built without an explicit Av queries SFD; make it present."""
    from lachesis.dustdata import ensure_dustmap

    ensure_dustmap("SFD")


@pytest.fixture(autouse=True)
def _no_live_esa(monkeypatch):
    """Treat the ESA Gaia archive as unavailable unless a test patches it.

    Tests that mock VizieR with None simulate a VizieR failure, which sends
    the Gaia queries to ESA. Without this, those tests would hit the live
    archive, and when its sync queue is full the async retry would consume
    TAP results queued for a different query.
    """
    from lachesis.librarian import _api

    monkeypatch.setattr(_api, "_esa_first_row", lambda adql: None)


@pytest.fixture
def sample_iso_path():
    """Path to a real MIST .iso file (basic 25-col)."""
    if not SAMPLE_ISO.exists():
        pytest.skip(f"Test data not found: {SAMPLE_ISO}")
    return SAMPLE_ISO


@pytest.fixture(scope="session")
def full_iso_path():
    """Path to a real MIST .iso file (full 79-col)."""
    if not FULL_ISO.exists():
        pytest.skip(f"Test data not found: {FULL_ISO}")
    return FULL_ISO


def mist_h5_path() -> Path | None:
    """Locate the MIST HDF5 grid via lachesis-grids or LACHESIS_GRID_DIR.

    Returns None when neither source provides the grid so tests can skip
    cleanly. Replaces the repo-relative `parents[2]/data/...` shortcuts
    that only resolved on the original author's machine.
    """
    try:
        from lachesis_grids import grid_path
        p = grid_path("mist_v2.5_vvcrit0.4.h5")
        if p.exists():
            return p
    except Exception:
        pass
    grid_dir = os.environ.get("LACHESIS_GRID_DIR")
    if grid_dir:
        p = Path(grid_dir) / "mist_v2.5_vvcrit0.4.h5"
        if p.exists():
            return p
    return None


def parsec_raw_dir() -> Path | None:
    """Locate raw PARSEC tables via LACHESIS_PARSEC_DIR env var."""
    raw = os.environ.get("LACHESIS_PARSEC_DIR")
    if raw:
        p = Path(raw)
        if p.exists() and list(p.glob("*.csv")):
            return p
    return None


@pytest.fixture(autouse=True)
def _no_live_cds(monkeypatch):
    """Keep the CDS failovers off the network unless a test says otherwise.

    Tests that mock XMatch as failing would otherwise fall through to the
    local xMatch and cone-query the live VizieR mirror. The failure breaker
    is process-global, so it is reset around every test.
    """
    import requests

    from lachesis.librarian import _api, _cds

    def _always(*args, **kwargs):
        return True

    def _down(*args, **kwargs):
        raise requests.ConnectionError("local xMatch disabled in tests")

    _down.real = _cds.local_xmatch  # tests of the fallback itself restore this
    _cds.breaker.clear()
    monkeypatch.setattr(_cds, "local_xmatch", _down)
    _always.real = _cds._reachable
    monkeypatch.setattr(_cds, "_reachable", _always)
    yield
    _cds.breaker.clear()
