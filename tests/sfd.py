"""Fetch the SFD'98 dust map for the test suite.

Star queries SFD for the line-of-sight Av bound whenever no Av is given, so
the tests need the two 4096^2 polar maps on disk. dustmaps.sfd.fetch() goes
through the Harvard Dataverse API, which refuses python-requests clients
(HTTP 403), so the files are downloaded from Kyle Barbary's sfddata mirror
and checked against their MD5 sums (the same files dustmaps serves).

    python tests/sfd.py [data_dir]     # bake into an image (Dockerfile.test)
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

DEFAULT_DIR = Path(os.environ.get(
    "LACHESIS_DUSTMAPS_DIR", Path.home() / ".cache" / "lachesis" / "dustmaps"))
MIRROR = "https://raw.githubusercontent.com/kbarbary/sfddata/master/"
FILES = {
    "SFD_dust_4096_ngp.fits": "6f3a89528bba7d1b7bd55838da86b639",
    "SFD_dust_4096_sgp.fits": "60f7c43d51bccaff82961de3e9f9e789",
}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_sfd(data_dir: Path = DEFAULT_DIR) -> Path:
    """Download any missing or corrupt SFD file into ``data_dir/sfd`` and
    point dustmaps at ``data_dir``."""
    data_dir = Path(data_dir)
    sfd = data_dir / "sfd"
    sfd.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        dest = sfd / name
        if dest.exists() and _md5(dest) == md5:
            continue
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(MIRROR + name, tmp)
        if _md5(tmp) != md5:
            tmp.unlink()
            raise RuntimeError(f"SFD download {name}: MD5 mismatch")
        tmp.replace(dest)
    from dustmaps.config import config
    config["data_dir"] = str(data_dir)
    return data_dir


if __name__ == "__main__":
    print(ensure_sfd(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR))
