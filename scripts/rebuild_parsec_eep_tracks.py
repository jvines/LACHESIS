"""Rebuild PARSEC v1.2S EEPs anchored on the real evolutionary tracks.

WHY THIS REPLACES THE LABEL ANCHORS. rebuild_parsec_eep.py takes PARSEC's phase
label as giving "the exact primary-EEP anchors (ZAMS = label 0->1)". That is
false in the raw isochrones: the label is non-monotonic in mass. At log t = 9.0
the runs are 0: 0.090-0.170, 1: 0.200 (a single point), 0: 0.239-0.600,
1: 0.650-2.009; at log t = 6.7 there are four separate label-0 runs, the last
reaching 38.7 Msun. Measured against MIST's PMS mass ceiling the resulting
boundary is 1.3x too massive at log t = 7, 2.0x at log t = 8 and 4.8x at
log t = 9.

The isochrones cannot fix this themselves -- they carry no central hydrogen
(`X` is surface, `Xc` is carbon) -- so the anchors come from the PARSEC v1.2S
evolutionary tracks (CAF09_V1.2S_M36_LT), which do. ZAMS is taken where
gravitational contraction ceases, |L_GRAV| < 0.01; equivalently LX > 0.99, and
the two agree exactly since the luminosity fractions sum to one. A fixed
central-hydrogen depletion threshold is NOT used: it jumps 0.8 dex across the
fully-convective boundary (0.30 -> 0.35 Msun), where those stars burn hydrogen
globally and deplete the centre slowly.

The track metallicities do not line up with the isochrone [M/H] axis -- four
nodes sit more than 0.11 dex from the nearest track set -- so the EEP-vs-mass
curve is interpolated in [M/H] between the bracketing track sets rather than
snapped to the nearest, consistent with PARSEC's own isochrone generator
interpolating in Z.

Post-MS is untouched: it uses per-isochrone metric distance, which the label
defect does not affect (labels >= 2 stay monotonic).

MASS CONTINUITY ALONG EEP (2026-11 fix). The first track-anchored cube
(lachesis-grids 0.0.8) jumped in initial mass between single neighbouring EEPs
on the low-mass main sequence: at [Fe/H] = 0, log t = 9.6, EEP 354 -> 355 went
0.498 -> 0.623 Msun and 345 -> 346 0.400 -> 0.455, against ~0.02 for the
neighbouring steps, so trilinear cells there blended unrelated stars. Cause:
the track EEP-vs-mass curve at fixed age is not monotonic in the pure Dotter
metric -- across the seam between PARSEC's two low-mass track sets (mixing
length 1.77 up to 0.70 Msun, 1.74 above), around the fully convective
boundary, and near the turn-off hook -- and ``lookup_at`` flattened it with
``np.maximum.accumulate``, collapsing a whole mass range onto one EEP (at
Z = 0.014, log t = 9.6 the metric EEP is 357.5 at 0.55 Msun and does not
exceed that again until 0.80). A second contributor was the ZAMS detector
taking the first model with |L_GRAV| < 0.01: L_GRAV overshoots below zero and
on the sparsely sampled 0.60 Msun track that model came 1.2e8 yr late, after
the 0.55 Msun ZAMS. parsec_track_eep.py now interpolates the L_GRAV crossing
and measures MS progress as the log-age fraction between a strictly
mass-monotone ZAMS clock and the TAMS, which is strictly monotonic in mass at
fixed age (see its module doc); ``lookup_at`` no longer flattens anything and
drops (and reports) any residual non-monotonic track node instead (33 of
them). Post-MS is unchanged except at EEP 455-476 of 11 young isochrones of
> 100 Msun stars (log t 6.45-6.95), where the TAMS hand-off moved.

RAW DATA. Canonical, read-only: akane
``/mnt/user/jvnas/astronomy/models/isochrones/parsec/`` -- ``raw/`` holds the
isochrones ``parsec_v1.2S_MH_{m2.00..p0.50}.csv`` (CMD, PARSEC v1.2S +
COLIBRI S_37 + S_35 + PR16, [M/H] -2.00..+0.50 step 0.25, log t 5.00..10.25
step 0.05, columns as written by CMD) and ``tracks/`` the v1.2S evolutionary
tracks, one ``Z*Y*`` directory per set. Work copy on predator
``/data2/jvines/isochrone-raw/parsec/{isochrones,tracks}/``.
Tracks recipe (all 15 sets, 265 MB):
    curl -LO https://stev.oapd.inaf.it/PARSEC/Database/PARSECv1.2/all_tracks_Pv1.2s.zip
    unzip all_tracks_Pv1.2s.zip && for z in Z*.zip; do unzip -q $z; done
Isochrones recipe: CMD form https://stev.oapd.inaf.it/cgi-bin/cmd (v3.9 at
the time), track_parsec=parsec_CAF09_v1.2S, track_colibri=
parsec_CAF09_v1.2S_S_LMC_08_web, isoc_isagelog=1 with the age range above,
isoc_ismetlog=1 one [M/H] per request, output_kind=0; save each as CSV. The
server omits its intermediate certificate (ZeroSSL RSA DV SSL CA 2), so
OpenSSL clients need it appended to their CA bundle.

Run: PYTHONPATH=$PWD uv run --no-project --with pandas --with h5py python \
     scripts/rebuild_parsec_eep_tracks.py --raw DIR --tracks DIR --out FILE
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rebuild_parsec_eep import (  # noqa: E402
    BASE, COLUMNS, ISO_PHASES, RAW_OF, TRACK_PHASES,
    _phase_metric_eep, assign_isochrone_eeps, load_raw, regrid_isochrone,
)
from lachesis.grid.derived import (  # noqa: E402
    compute_density, compute_dm_deep, compute_mbol, compute_teff,
)

RAW = Path("/data2/jvines/isochrone-raw/parsec/isochrones")
TRACKS = Path("/data2/jvines/isochrone-raw/parsec/tracks")
OUT = Path("/data2/jvines/isochrone-raw/rebuilt/parsec_v1.25.h5")

# Residual non-monotonic track nodes dropped by lookup_at, for the build log.
DROPPED: list = []


def _track_module():
    import parsec_track_eep
    return parsec_track_eep


def monotone_nodes(m: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Mask keeping the longest strictly increasing run of EEP over mass.

    Replaces ``np.maximum.accumulate``: flattening a dip assigns one EEP to a
    whole mass range and the regridded isochrone jumps in mass across a single
    EEP step. Dropping the offending nodes leaves a strictly increasing,
    piecewise-linear curve through the remaining track nodes instead, so the
    interpolated mass stays continuous along EEP.
    """
    n = len(e)
    if n == 0:
        return np.zeros(0, bool)
    best = np.ones(n, int)
    prev = np.full(n, -1)
    for j in range(n):
        for i in range(j):
            if e[i] < e[j] and best[i] + 1 > best[j]:
                best[j], prev[j] = best[i] + 1, i
    keep = np.zeros(n, bool)
    j = int(np.argmax(best))
    while j >= 0:
        keep[j] = True
        j = prev[j]
    return keep


def build_lookups(T, age_axis: np.ndarray) -> tuple:
    """Per track metallicity: {log_age: (masses, eeps)}. Returns (mhs, lookups)."""
    dirs = sorted((d for d in TRACKS.iterdir() if d.is_dir()
                   and d.name.startswith("Z")),
                  key=lambda d: T.dir_mh(d.name))
    mhs, lookups = [], []
    for d in dirs:
        mhs.append(T.dir_mh(d.name))
        lookups.append(T.mass_eep_curve(d, age_axis))
        print(f"  tracks [M/H] {mhs[-1]:+.3f} ({d.name}): "
              f"{len(lookups[-1])} ages", flush=True)
    return np.array(mhs), lookups


def lookup_at(mh: float, age: float, mhs: np.ndarray, lookups: list):
    """EEP-vs-mass curve at an arbitrary [M/H], linear between track sets.

    Both bracketing curves are resampled onto a common mass grid (their
    intersection) before blending, since the two track sets do not share a mass
    axis exactly.
    """
    j = int(np.clip(np.searchsorted(mhs, mh), 1, len(mhs) - 1))
    lo, hi = j - 1, j
    a, b = lookups[lo].get(age), lookups[hi].get(age)
    if a is None and b is None:
        return None
    if a is None:
        return _monotone(mh, age, *b)
    if b is None:
        return _monotone(mh, age, *a)
    w = 0.0 if mhs[hi] == mhs[lo] else (mh - mhs[lo]) / (mhs[hi] - mhs[lo])
    w = float(np.clip(w, 0.0, 1.0))
    m_lo, e_lo = a
    m_hi, e_hi = b
    m0, m1 = max(m_lo[0], m_hi[0]), min(m_lo[-1], m_hi[-1])
    if not (m1 > m0):
        return _monotone(mh, age, *(a if w < 0.5 else b))
    grid = np.unique(np.concatenate([m_lo, m_hi]))
    grid = grid[(grid >= m0) & (grid <= m1)]
    if len(grid) < 2:
        return _monotone(mh, age, *(a if w < 0.5 else b))
    e = (1 - w) * np.interp(grid, m_lo, e_lo) + w * np.interp(grid, m_hi, e_hi)
    return _monotone(mh, age, grid, e)


def _monotone(mh, age, m, e):
    keep = monotone_nodes(m, e)
    if not keep.all():
        DROPPED.append((mh, age, m[~keep].tolist(), e[~keep].tolist()))
    return m[keep], e[keep]


def build_cube():
    T = _track_module()
    print(f"raw isochrones: {RAW}\ntracks: {TRACKS}", flush=True)
    files = sorted(RAW.glob("parsec_v1.2S_MH_*.csv"),
                   key=lambda p: float(p.stem.split("_MH_")[-1].replace("m", "-")
                                       .replace("p", "")))
    feh_vals, per_file, all_ages = [], [], set()
    for f in files:
        df = load_raw(f)
        mh = round(float(df["MH"].iloc[0]), 2)
        feh_vals.append(mh)
        all_ages.update(np.round(df["logAge"].unique(), 2).tolist())
        per_file.append((mh, df))
    order = np.argsort(feh_vals)
    feh_axis = np.array(feh_vals)[order]
    per_file = [per_file[i] for i in order]

    age_axis = np.array(sorted(all_ages))
    eep_axis = np.arange(1, 1201, dtype=float)
    ci = {c: i for i, c in enumerate(COLUMNS)}
    cube = np.full((len(feh_axis), len(age_axis), len(eep_axis), len(COLUMNS)),
                   np.nan, dtype=np.float64)

    print("Building track EEP lookups...", flush=True)
    mhs, lookups = build_lookups(T, age_axis)

    print("Assembling cube...", flush=True)
    for fi, (mh, df) in enumerate(per_file):
        n = 0
        for ai, a in enumerate(age_axis):
            iso = df[df["logAge"] == a].sort_values("Mini").reset_index(drop=True)
            if len(iso) < 4:
                continue
            cur = lookup_at(mh, a, mhs, lookups)
            eeps = assign_isochrone_eeps(iso, {a: cur} if cur is not None
                                         else {})
            res = regrid_isochrone(iso, eeps, eep_axis)
            if res is None:
                continue
            idx, out = res
            cube[fi, ai, idx, ci["eep"]] = out["eep"]
            cube[fi, ai, idx, ci["age"]] = a
            for c in BASE:
                cube[fi, ai, idx, ci[c]] = out[c]
            n += len(idx)
        print(f"  [{mh:+.2f}] filled {n} cells", flush=True)

    log_l, log_te = cube[..., ci["log_L"]], cube[..., ci["log_Teff"]]
    cube[..., ci["log_R"]] = 0.5 * log_l + 2.0 * (np.log10(5772.0) - log_te)
    cube[..., ci["Teff"]] = compute_teff(log_te)
    cube[..., ci["Mbol"]] = compute_mbol(log_l)
    cube[..., ci["radius"]] = 10.0 ** cube[..., ci["log_R"]]
    cube[..., ci["density"]] = compute_density(cube[..., ci["star_mass"]],
                                               cube[..., ci["radius"]])
    cube[..., ci["dm_deep"]] = compute_dm_deep(cube[..., ci["initial_mass"]],
                                               eep_axis=2)
    return cube, feh_axis, age_axis, eep_axis


if __name__ == "__main__":
    import argparse

    import h5py
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--tracks", type=Path, default=TRACKS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--ms-mode", choices=["hybrid", "metric"], default="hybrid",
                    help="metric reproduces the pre-fix defect (diagnostics)")
    ap.add_argument("--pms-mode", choices=["max", "age"], default="max")
    args = ap.parse_args()
    RAW, TRACKS, OUT = args.raw, args.tracks, args.out
    _track_module().MS_MODE = args.ms_mode
    _track_module().PMS_MODE = args.pms_mode
    cube, feh, age, eep = build_cube()
    print(f"non-monotonic track nodes dropped in {len(DROPPED)} "
          f"(feh, age) curves; {sum(len(d[2]) for d in DROPPED)} nodes")
    ee_ = np.concatenate([d[3] for d in DROPPED]) if DROPPED else np.zeros(0)
    print(f"  of which PMS (EEP < 202): {(ee_ < 202).sum()}, MS: {(ee_ >= 202).sum()}")
    for mh_, a_, ms_, es_ in DROPPED[:40]:
        print(f"  [M/H] {mh_:+.2f} log t {a_:.2f}: dropped M = "
              + ", ".join(f"{x:.3f}@{y:.1f}" for x, y in zip(ms_, es_)))
    finite = np.isfinite(cube[..., 0])
    print(f"cube {cube.shape}, {finite.sum()} filled cells")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # sparse_v1: per (feh, age) slice the filled EEP cells are one contiguous
    # run, so store (offset, length) per slice and the values back to back.
    n_feh, n_age, n_eep, n_col = cube.shape
    flat = cube.reshape(n_feh * n_age, n_eep, n_col)
    offsets = np.zeros(len(flat), dtype=np.int64)
    lengths = np.zeros(len(flat), dtype=np.int64)
    chunks = []
    for i, sl in enumerate(flat):
        good = np.where(np.isfinite(sl[:, 0]))[0]
        if not len(good):
            continue
        lo, hi = int(good[0]), int(good[-1]) + 1
        offsets[i], lengths[i] = lo, hi - lo
        chunks.append(sl[lo:hi])
    values = (np.concatenate(chunks) if chunks
              else np.zeros((0, n_col))).astype(np.float32)
    with h5py.File(OUT, "w") as f:
        f.create_dataset("values", data=values, compression="gzip",
                         compression_opts=9, shuffle=True)
        f.create_dataset("offsets", data=offsets)
        f.create_dataset("lengths", data=lengths)
        f.create_dataset("feh_values", data=feh)
        f.create_dataset("age_values", data=age)
        f.create_dataset("eep_values", data=eep)
        f.attrs["columns"] = np.array(COLUMNS, dtype=object)
        f.attrs["grid_name"] = "PARSEC"
        f.attrs["shape"] = np.array(cube.shape)
        f.attrs["storage"] = "sparse_v1"
    print("wrote", OUT, f"({OUT.stat().st_size/1e6:.1f} MB)")
