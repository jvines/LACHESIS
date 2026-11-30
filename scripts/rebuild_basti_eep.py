"""Rebuild the BaSTI isochrone cube with homologous main-sequence rows.

THE DEFECT. BaSTI-IAC web isochrones have 2100 points with key points at
fixed rows (segment boundaries at rows 300, 360, 420, 490, 860, ...), and the
cube uses the row index as EEP. Rows 0..299 are uniform in initial mass from
0.1 Msun to the star at key row 300. At 1 Gyr that key point is a different
phase from every older isochrone: at [Fe/H] = -1.5 it is 1.699 Msun, right
at the 1.714 Msun turn-off (rows 300-359 then span 0.015 Msun), while at
1.5 Gyr it is 1.252 Msun against a 1.441 turn-off. Every main-sequence row
of the 1 Gyr isochrone is therefore stretched against the 1.5 Gyr one: at
row 193 the mass drops 1.132 -> 0.844 Msun (34%) over the first age step,
where a homologous phase moves ~15%. 460 trilinear cells (0.1%) across the
1.0 -> 1.5 Gyr step had corner masses differing by more than 30%.

THE FIX. In every isochrone the rows 0..K_END (the key point that closes the
turn-off segments, row 419, Teff ~ 3.75-3.92 at the end of the hook) are
re-sampled on the same rows uniformly in the path length

    d^2 = (dlog M)^2 + 2 dlogTe^2 + 0.125 dlogL^2

(Dotter's surface metric plus a log-mass term). On the unevolved main
sequence Teff and L follow mass, so a row is the same star to within a few
per cent across neighbouring ages; the surface terms give the turn-off hook
its share of rows. log L, log Teff and log M_ini, log M_fin are interpolated
linearly along the path through the original points; rows 0 (0.1 Msun) and
K_END are kept exactly, and rows after K_END keep their BaSTI values
bit-for-bit (the builder checks this against the shipped cube with
--reference). All other columns are derived as in lachesis/grid/basti.py.

RAW DATA. Canonical, read-only: akane
``/mnt/user/jvnas/astronomy/models/isochrones/basti/raw/basti_feh{-2.00..+0.30}.dat``
(9 [Fe/H], ages 1-15 Gyr step 0.5 Gyr, 2100 points each, columns log L,
log Teff, M_ini, M_fin; combined by lachesis' basti_download.py from the
BaSTI-IAC web interface, http://basti-iac.oa-abruzzo.inaf.it/isocs.html,
solar-scaled, overshooting, diffusion, no mass loss eta=0.3).
Work copy on predator ``/data2/jvines/isochrone-raw/basti/``.

Run: PYTHONPATH=$PWD LACHESIS_GRID_DIR=... uv run --no-project --with numpy \\
     --with scipy --with h5py --with pandas python scripts/rebuild_basti_eep.py \\
     --raw DIR --out FILE [--reference SHIPPED.h5]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import lachesis.grid.basti as basti

RAW = Path("/data2/jvines/isochrone-raw/basti")
OUT = Path("/data2/jvines/isochrone-raw/rebuilt/basti.h5")
K_END = 419
W_MASS, TEFF_W, LOGL_W = 1.0, 2.0, 0.125


def homologous_rows(d: np.ndarray, k_end: int = K_END) -> np.ndarray:
    """One isochrone [log L, log Teff, M_ini, M_fin] -> same rows, with rows
    0..k_end re-sampled uniformly in path length (module doc)."""
    if len(d) <= k_end:
        return d
    ms = d[:k_end + 1]
    lm = np.log10(ms[:, 2])
    if np.any(np.diff(lm) <= 0):
        raise ValueError("BaSTI main sequence not increasing in mass")
    step = np.sqrt(W_MASS * np.diff(lm) ** 2
                   + TEFF_W * np.diff(ms[:, 1]) ** 2
                   + LOGL_W * np.diff(ms[:, 0]) ** 2)
    path = np.concatenate([[0.0], np.cumsum(step)])
    s_k = np.linspace(0.0, path[-1], k_end + 1)
    new = np.column_stack([
        np.interp(s_k, path, ms[:, 0]),
        np.interp(s_k, path, ms[:, 1]),
        10.0 ** np.interp(s_k, path, lm),
        10.0 ** np.interp(s_k, path, np.log10(ms[:, 3])),
    ])
    new[0], new[-1] = ms[0], ms[-1]
    out = d.copy()
    out[:k_end + 1] = new
    return out


def build(raw: Path, fix: bool = True) -> "basti.BaSTIModelGrid":
    orig = basti._parse_basti_file

    def parse(path):
        p = orig(path)
        if fix:
            p["isochrones"] = [(a, homologous_rows(d)) for a, d in
                               p["isochrones"]]
        return p

    basti._parse_basti_file = parse
    try:
        return basti.BaSTIModelGrid(raw)
    finally:
        basti._parse_basti_file = orig


def save_sparse_v1(path: Path, grid) -> None:
    """Same layout as the shipped file: int32 offsets/lengths, float32 values
    (gzip-9 + shuffle), float64 axes, object ``columns`` attr."""
    import h5py
    cube = grid._data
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
        f.create_dataset("age_values", data=grid.age_values)
        f.create_dataset("eep_values", data=grid.eep_values)
        f.create_dataset("feh_values", data=grid.feh_values)
        f.create_dataset("lengths", data=lengths)
        f.create_dataset("offsets", data=offsets)
        f.create_dataset("values", data=values, compression="gzip",
                         compression_opts=9, shuffle=True)
        f.attrs["columns"] = np.array(grid.columns, dtype=object)
        f.attrs["grid_name"] = "BaSTI"
        f.attrs["shape"] = np.array(cube.shape, dtype=np.int64)
        f.attrs["storage"] = "sparse_v1"
    print(f"wrote {path} ({values.shape[0]} rows, "
          f"{path.stat().st_size / 1e6:.2f} MB)")


def _dense(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as f:
        shape = tuple(f.attrs["shape"])
        out = np.full(shape, np.nan, np.float32)
        v, off, ln = f["values"][:], f["offsets"][:], f["lengths"][:]
        flat = out.reshape(shape[0] * shape[1], shape[2], shape[3])
        pos = 0
        for i, (o, n) in enumerate(zip(off, ln)):
            flat[i, o:o + n] = v[pos:pos + n]
            pos += n
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--reference", type=Path,
                    help="shipped basti.h5: check the unfixed build reproduces "
                         "it and the fixed one leaves rows > K_END unchanged")
    ap.add_argument("--no-fix", action="store_true")
    a = ap.parse_args()
    grid = build(a.raw, fix=not a.no_fix)
    if a.reference:
        ref = _dense(a.reference)
        cols = [i for i, c in enumerate(basti._COLUMNS) if c != "dm_deep"]
        old = build(a.raw, fix=False)._data.astype(np.float32)
        same = np.allclose(old[..., cols], ref[..., cols], rtol=0, atol=0,
                           equal_nan=True)
        print(f"unfixed rebuild reproduces {a.reference.name} "
              f"(all columns but dm_deep): {same}")
        new = grid._data.astype(np.float32)[:, :, K_END + 1:][..., cols]
        n_diff = (~np.isclose(new, ref[:, :, K_END + 1:][..., cols], rtol=0,
                              atol=0, equal_nan=True)).sum()
        print(f"rows > {K_END} values changed: {n_diff}")
    save_sparse_v1(a.out, grid)
