"""tests/sfd.py: the SFD map fetch the suite relies on."""

import pytest

from tests import sfd


def test_present_files_are_not_refetched(tmp_path, monkeypatch):
    d = tmp_path / "sfd"
    d.mkdir()
    for name in sfd.FILES:
        (d / name).write_bytes(b"x")
    monkeypatch.setattr(sfd, "FILES", {n: sfd._md5(d / n) for n in sfd.FILES})
    monkeypatch.setattr(sfd.urllib.request, "urlretrieve",
                        lambda *a: pytest.fail("refetched a valid file"))
    from dustmaps.config import config
    old = config["data_dir"]
    try:
        assert sfd.ensure_sfd(tmp_path) == tmp_path
        assert config["data_dir"] == str(tmp_path)
    finally:
        config["data_dir"] = old


def test_corrupt_download_is_rejected(tmp_path, monkeypatch):
    def fake(url, dest):
        open(dest, "wb").write(b"not a fits file")
    monkeypatch.setattr(sfd.urllib.request, "urlretrieve", fake)
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        sfd.ensure_sfd(tmp_path)
    assert not any((tmp_path / "sfd").iterdir())
