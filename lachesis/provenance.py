"""Provenance of a fit: the LACHESIS code version and the sampler settings.

Every ``IsochroneFitter.fit`` result carries ``result["provenance"]`` and the
``.nc`` output writes it to its attributes, so a stored evidence can always be
traced to the code and the sampler set-up that produced it. Port of
``moirai.provenance`` (moirai 118f3bd).

The commit comes from ``git`` in the source tree LACHESIS was imported from
(with a ``-dirty`` suffix when the tree has uncommitted changes). A copy that is
not a git checkout (an installed wheel, a copied ``lachesis/``) reads
``LACHESIS_COMMIT`` from the environment -- set it when deploying such a copy --
and otherwise records ``"unknown"``.
"""
from __future__ import annotations

import functools
import json
import os
import subprocess

_UNKNOWN = "unknown"


@functools.lru_cache(maxsize=1)
def git_commit() -> str:
    """The LACHESIS commit this process runs (see module docstring)."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        top = subprocess.run(
            ["git", "-C", here, "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        # Only trust git when this package directory is tracked by that repo
        # (a site-packages copy inside some unrelated checkout is not).
        tracked = subprocess.run(
            ["git", "-C", here, "ls-files", "--error-unmatch", "__init__.py"],
            capture_output=True, text=True, timeout=10)
        if top and tracked.returncode == 0:
            sha = subprocess.run(
                ["git", "-C", here, "rev-parse", "HEAD"], capture_output=True,
                text=True, timeout=10, check=True).stdout.strip()
            dirty = subprocess.run(
                ["git", "-C", here, "status", "--porcelain",
                 "--untracked-files=no", "--", "."], capture_output=True,
                text=True, timeout=10, check=True).stdout.strip()
            if sha:
                return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return os.environ.get("LACHESIS_COMMIT", "").strip() or _UNKNOWN


def code_provenance() -> dict:
    """``{lachesis_version, lachesis_commit}``."""
    from lachesis import __version__
    return {"lachesis_version": str(__version__),
            "lachesis_commit": git_commit()}


def _plain(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return v.item()
    except ImportError:                                    # pragma: no cover
        pass
    return repr(v)


def fit_provenance(sampler_settings: dict, prior=None) -> dict:
    """Code provenance + the resolved sampler settings + the likelihood's
    jitter treatment for one fit."""
    out = code_provenance()
    out["sampler"] = {k: _plain(v) for k, v in sampler_settings.items()}
    if prior is not None and getattr(prior, "jitter_bands", None):
        if prior.jitter_marginal:
            from lachesis.likelihood import JITTER_QUAD_NODES
            out["jitter"] = {"treatment": "marginalised",
                             "range": [float(x) for x in prior.jitter_range],
                             "quadrature_nodes": JITTER_QUAD_NODES}
        else:
            out["jitter"] = {"treatment": "sampled",
                             "range": [float(x) for x in prior.jitter_range]}
    return out


def to_attr(prov: dict) -> str:
    """A provenance dict as a JSON string (netCDF attributes are scalars)."""
    return json.dumps(prov, sort_keys=True, default=_plain)
