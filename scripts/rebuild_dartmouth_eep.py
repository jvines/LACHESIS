"""Rebuild the Dartmouth (DSEP) cube with a homologous low-mass main sequence.

THE DEFECT. The shipped ``dartmouth_dsep.h5`` stores each web isochrone on its
own row index ("EEP" column of the .iso files, 2-279). On the lower main
sequence that index is neither continuous in mass nor homologous:

  * the isochrones have holes in mass between consecutive rows -- at
    [Fe/H] = 0, 4 Gyr, row 25 -> 26 is 0.337 -> 0.458 Msun (1 Gyr: row
    29 -> 30 is 0.646 -> 0.883; 10 Gyr: 32 -> 33 is 0.348 -> 0.428), against
    ~0.01-0.02 Msun between the neighbouring rows, and a few rows step
    backwards in mass (4 Gyr row 23 -> 24: 0.3296 -> 0.3271);
  * the same row index is a different star at different ages: the first row
    moves from index 3 at 1 Gyr to 14 at 15 Gyr, so index 26 is 0.589 Msun at
    1 Gyr, 0.458 at 4 Gyr and ~0.36 at 10 Gyr.

Trilinear cells there blend unrelated stars: 1.7% of the cube's cells have
corner initial masses differing by more than 30%, all of them on the main
sequence. At 1 Gyr a further hole (1.22 -> 1.40 Msun at [Fe/H] = 0) shifts
every later main-sequence row against the 1.5 Gyr isochrone.

THE FIX. Each isochrone's main sequence -- lightest star up to the turn-off
row n_TO -- is re-sampled on EEPs 2..n_TO, uniformly in the path length

    d^2 = (dlog M)^2 + 2 dlogTe^2 + 0.125 dlogL^2

(Dotter's surface metric plus a log-mass term), with EEP 2 placed at
M_FLOOR = 0.1 Msun through a virtual pure-mass segment below the lightest
star. On the unevolved MS Teff and L follow mass, so a fixed EEP is the same
star to within a few per cent across neighbouring ages and [Fe/H]; the surface
terms still give the turn-off hook its share of EEPs. Teff, log g and log L
are interpolated linearly along the path through the original rows (rows
that step backwards in mass are dropped first); nothing is extrapolated, so
EEPs whose mass lies below the isochrone's lightest star stay empty, as
before. The turn-off is the last local Teff maximum within 0.02 dex of the
hottest point: with a convective-core hook the two maxima either side of it
trade places as the hottest point from one age to the next (1.5 vs 2 Gyr at
[Fe/H] = -1), and always taking the later one keeps it at the same phase.
Rows after the turn-off keep their DSEP index and values (bit-identical; the
builder checks this against the shipped cube with --reference). The raw holes
cannot be filled without the DSEP tracks (the Dartmouth server was unreachable
when this was built); the fix spreads each hole over several EEPs of the same
linear interpolation instead of one cell, and keeps the EEPs homologous.

RAW DATA. Canonical, read-only: akane
``/mnt/user/jvnas/astronomy/models/isochrones/dartmouth/raw/
dartmouth_feh{-2.00..+0.50}.iso`` (8 files, [Fe/H] -2, -1.5, -1, -0.5,
-0.25, 0, +0.25, +0.5; ages 1.0-15.0 Gyr in 0.5 Gyr steps; solar-scaled
[a/Fe], Y = 0.245 + 1.5 Z, UBVRIJHKsKp). Work copy on predator
``/data2/jvines/isochrone-raw/dsep/``. Recipe: the web isochrone generator
https://rcweb.dartmouth.edu/stellar/isolf_new.php with int=1, out=1,
age="1.0 1.5 ... 15.0", feh=<value>, hel=1, afe=2, clr=1; the response links
the .iso under tmp/ (git history: python/src/lachesis/grid/dartmouth_download.py
in b058dfc).

Run: LACHESIS_GRID_DIR=<any grid dir> PYTHONPATH=$PWD uv run --no-project \
     --with numpy --with scipy --with h5py python \
     scripts/rebuild_dartmouth_eep.py --raw DIR --out FILE [--reference FILE]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lachesis.grid.dartmouth import _COLUMNS, _parse_iso_file
from lachesis.grid.derived import (
    compute_density, compute_dm_deep, compute_mbol, compute_teff,
)

RAW = Path("/data2/jvines/isochrone-raw/dsep")
OUT = Path("/data2/jvines/isochrone-raw/rebuilt/dartmouth_dsep.h5")
M_FLOOR = 0.1
# Path metric along the isochrone's main sequence: Dotter's surface terms plus
# a log-mass term, which dominates on the unevolved MS (where Teff and L follow
# mass) and keeps a fixed EEP the same star across ages; the surface terms
# still give the turn-off hook its share of EEPs.
W_MASS, TEFF_W, LOGL_W = 1.0, 2.0, 0.125
TO_WINDOW = 0.02
EEP_AXIS = np.arange(2, 280, dtype=float)
_LOG_TSUN = np.log10(5772.0)


def increasing_rows(m: np.ndarray) -> np.ndarray:
    """Mask of the longest strictly increasing run of masses that ends at the
    last row (the turn-off is always kept; the few rows that step backwards
    are dropped)."""
    n = len(m)
    best, prev = np.ones(n, int), np.full(n, -1)
    for j in range(n):
        for i in range(j):
            if m[i] < m[j] and best[i] + 1 > best[j]:
                best[j], prev[j] = best[i] + 1, i
    keep = np.zeros(n, bool)
    j = n - 1
    while j >= 0:
        keep[j] = True
        j = prev[j]
    return keep


def turnoff_row(data: np.ndarray) -> int:
    """Index of the turn-off: the LAST local maximum of Teff within 0.02 dex
    of the hottest point (all DSEP ages are >= 1 Gyr, so the giants are
    cooler). With a convective-core hook the two Teff maxima either side of
    it trade places as the hottest point from one age to the next; always
    taking the later one keeps the turn-off at the same phase."""
    lt = data[:, 2]
    top = lt.max() - TO_WINDOW
    peaks = [i for i in range(len(lt))
             if lt[i] >= top and (i == 0 or lt[i] >= lt[i - 1])
             and (i == len(lt) - 1 or lt[i] >= lt[i + 1])]
    return int(peaks[-1])


def homologous_rows(data: np.ndarray, fix: bool = True) -> np.ndarray:
    """One isochrone [EEP, M, logTe, logg, logL] -> rows on integer EEPs.

    Rows after the turn-off are returned unchanged. The main sequence (lowest
    mass up to the turn-off row n_TO) is re-sampled on EEPs 2..n_TO uniformly
    in the path length (see module doc), with EEP 2 at M_FLOOR.
    """
    if not fix:
        return data
    ito = turnoff_row(data)
    n_to = int(data[ito, 0])
    ms, post = data[:ito + 1], data[ito + 1:]
    ms = ms[increasing_rows(ms[:, 1])]
    if len(ms) < 3 or ms[-1, 0] != n_to:
        return data
    lm, lt, ll = np.log10(ms[:, 1]), ms[:, 2], ms[:, 4]
    step = np.sqrt(W_MASS * np.diff(lm) ** 2 + TEFF_W * np.diff(lt) ** 2
                   + LOGL_W * np.diff(ll) ** 2)
    # virtual leading segment from M_FLOOR to the lightest star, pure mass term
    lead = np.sqrt(W_MASS) * max(lm[0] - np.log10(M_FLOOR), 0.0)
    path = lead + np.concatenate([[0.0], np.cumsum(step)])
    k = np.arange(2, n_to + 1)
    s_k = path[-1] * (k - 2) / (n_to - 2)
    ok = s_k >= path[0]
    k, s_k = k[ok], s_k[ok]
    new = np.column_stack([k] + [np.interp(s_k, path, col) for col in
                                 (lm, lt, ms[:, 3], ll)])
    new[:, 1] = 10.0 ** new[:, 1]
    new[-1] = ms[-1]          # the turn-off row itself, exactly
    return np.vstack([new, post])


def build_cube(raw: Path, fix: bool = True):
    files = sorted(raw.glob("dartmouth_feh*.iso"))
    parsed = [_parse_iso_file(f) for f in files]
    feh_axis = np.array(sorted({p["feh"] for p in parsed}))
    ages = sorted({round(np.log10(a * 1e9), 4)
                   for p in parsed for a, _ in p["isochrones"]})
    age_axis = np.array(ages)
    ci = {c: i for i, c in enumerate(_COLUMNS)}
    cube = np.full((len(feh_axis), len(age_axis), len(EEP_AXIS), len(_COLUMNS)),
                   np.nan)
    for p in parsed:
        fi = int(np.flatnonzero(np.isclose(feh_axis, p["feh"]))[0])
        for age_gyr, data in p["isochrones"]:
            ai = ages.index(round(np.log10(age_gyr * 1e9), 4))
            rows = homologous_rows(data, fix)
            for r in rows:
                ei = int(r[0]) - 2
                if not 0 <= ei < len(EEP_AXIS):
                    continue
                cube[fi, ai, ei, ci["eep"]] = int(r[0])
                cube[fi, ai, ei, ci["age"]] = age_axis[ai]
                cube[fi, ai, ei, ci["initial_mass"]] = r[1]
                cube[fi, ai, ei, ci["star_mass"]] = r[1]
                cube[fi, ai, ei, ci["log_Teff"]] = r[2]
                cube[fi, ai, ei, ci["log_g"]] = r[3]
                cube[fi, ai, ei, ci["log_L"]] = r[4]
    log_l, log_te = cube[..., ci["log_L"]], cube[..., ci["log_Teff"]]
    cube[..., ci["log_R"]] = 0.5 * log_l + 2.0 * (_LOG_TSUN - log_te)
    cube[..., ci["Teff"]] = compute_teff(log_te)
    cube[..., ci["Mbol"]] = compute_mbol(log_l)
    cube[..., ci["radius"]] = 10.0 ** cube[..., ci["log_R"]]
    cube[..., ci["density"]] = compute_density(cube[..., ci["star_mass"]],
                                               cube[..., ci["radius"]])
    cube[..., ci["dm_deep"]] = compute_dm_deep(cube[..., ci["initial_mass"]],
                                               eep_axis=2)
    return cube, feh_axis, age_axis


def save_sparse_v1(path: Path, cube, feh_axis, age_axis):
    """Same layout as the shipped file: int32 offsets/lengths, float32 values
    (gzip-9 + shuffle), float64 axes, object ``columns`` attr."""
    import h5py
    n_feh, n_age, n_eep, n_col = cube.shape
    flat = cube.reshape(n_feh * n_age, n_eep, n_col)
    offsets = np.zeros(len(flat), np.int32)
    lengths = np.zeros(len(flat), np.int32)
    chunks = []
    for i, sl in enumerate(flat):
        good = np.flatnonzero(np.isfinite(sl[:, 0]))
        if not len(good):
            continue
        lo, hi = int(good[0]), int(good[-1]) + 1
        offsets[i], lengths[i] = lo, hi - lo
        chunks.append(sl[lo:hi])
    values = np.concatenate(chunks).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("age_values", data=age_axis)
        f.create_dataset("eep_values", data=EEP_AXIS)
        f.create_dataset("feh_values", data=feh_axis)
        f.create_dataset("lengths", data=lengths)
        f.create_dataset("offsets", data=offsets)
        f.create_dataset("values", data=values, compression="gzip",
                         compression_opts=9, shuffle=True)
        f.attrs["columns"] = np.array(_COLUMNS, dtype=object)
        f.attrs["grid_name"] = "Dartmouth"
        f.attrs["shape"] = np.array(cube.shape, dtype=np.int64)
        f.attrs["storage"] = "sparse_v1"
    print(f"wrote {path} ({values.shape[0]} rows, {path.stat().st_size/1e6:.2f} MB)")


def _dense(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as f:
        shape = tuple(f.attrs["shape"])
        n_eep, n_col = shape[-2], shape[-1]
        vals, off, ln = f["values"][:], f["offsets"][:], f["lengths"][:]
    out = np.full((int(np.prod(shape[:-2])), n_eep, n_col), np.nan, np.float32)
    pos = 0
    for i, (o, n) in enumerate(zip(off, ln)):
        out[i, o:o + n] = vals[pos:pos + n]
        pos += n
    return out.reshape(shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--reference", type=Path, default=None,
                    help="shipped cube: check the unfixed rebuild reproduces "
                         "it and the fixed one leaves post-turn-off rows unchanged")
    ap.add_argument("--no-fix", action="store_true")
    a = ap.parse_args()
    if a.reference is not None:
        ref = _dense(a.reference)
        old, *_ = build_cube(a.raw, fix=False)
        old = old.astype(np.float32)
        # dm_deep is excluded: the loaders recompute it on load and the
        # shipped file was written with an older compute_dm_deep.
        cols = [i for i, c in enumerate(_COLUMNS) if c != "dm_deep"]
        same = np.allclose(old[..., cols], ref[..., cols], rtol=0, atol=0,
                           equal_nan=True)
        print(f"unfixed rebuild reproduces {a.reference.name} "
              f"(all columns but dm_deep): {same}")
    cube, feh, age = build_cube(a.raw, fix=not a.no_fix)
    if a.reference is not None:
        cols = [i for i, c in enumerate(_COLUMNS) if c != "dm_deep"]
        new = cube.astype(np.float32)
        # post-turn-off rows (turn-off as defined by turnoff_row): must be
        # bit-identical
        n_diff = n_post = 0
        for fi in range(new.shape[0]):
            for ai in range(new.shape[1]):
                lt = ref[fi, ai, :, _COLUMNS.index("log_Teff")]
                if not np.isfinite(lt).any():
                    continue
                fin = np.flatnonzero(np.isfinite(lt))
                rows = ref[fi, ai][fin][:, [_COLUMNS.index(c) for c in
                       ("eep", "initial_mass", "log_Teff", "log_g", "log_L")]]
                post = np.arange(len(lt)) > fin[turnoff_row(rows)]
                a_, b_ = new[fi, ai][post][:, cols], ref[fi, ai][post][:, cols]
                n_post += np.isfinite(b_).sum()
                n_diff += (~np.isclose(a_, b_, rtol=0, atol=0,
                                       equal_nan=True)).sum()
        print(f"post-turn-off values changed: {n_diff} of {n_post}")
    save_sparse_v1(a.out, cube, feh, age)
