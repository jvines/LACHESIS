"""Rebuild PARSEC with track-anchored homologous EEPs (Dotter 2016 style).

PROBLEM. The shipped PARSEC grid assigns EEPs per-isochrone by linspace over
mass-rank within each phase. That is NON-homologous: at fixed EEP the mass
changes with age, so the trilinear interpolator blends a young high-mass PMS
star with an old low-mass MS star and fabricates spurious young-massive
solutions (the DEBcat spec-only mass bias: PARSEC +6.6% on the MS, +54% at
sub-solar [Fe/H]). The current code papers over this by NaN-masking the whole
pre-main-sequence; this rebuild removes the need for that band-aid.

KEY GEOMETRIC FACT. On an isochrone (fixed age) the main sequence spans a WIDE
mass range -> mass-rank EEP is non-homologous there. But the post-MS phases are
NEARLY VERTICAL in mass (e.g. at log_age 9.9 the whole RGB spans Mini
1.085->1.101): an isochrone post-MS segment is effectively a single fast track,
so metric distance ALONG THE ISOCHRONE there IS homologous and keeps the giants'
native fine sampling. So we use a HYBRID per-node EEP assignment:

  * PMS + MS (labels 0,1): EEP from reconstructed fixed-mass TRACKS. The MS is
    slow vs the Dlog_age=0.05 grid, so tracks resolve it; the track metric
    distance is homologous by construction (EEP rises monotonically with age
    along every fixed-mass track).
  * SGB/RGB/CHeB/AGB (labels >=2): EEP per-isochrone by Dotter metric distance
    within the phase. Homologous because the phase is near-vertical in mass, and
    it preserves the giant branch's fine luminosity sampling.

METRIC. Dotter (iso_eep_support.f90): dist += sqrt(2.0*dlogTe^2 + 0.125*dlogL^2
+ 0.05*dlog_age^2). The full metric also has central-T/rho terms weighted by
Xc/max(Xc), but those vanish post-MS (so giants use the exact surface metric)
and PARSEC isochrone output carries no central hydrogen (its `Xc` column is
central CARBON); the age term substitutes on the MS, and the phase LABELS -
which PARSEC computed from the central abundances - give the exact primary-EEP
anchors (ZAMS = label 0->1, TAMS = 1->2, ...).

OUTPUT. A drop-in sparse_v1 HDF5 cube (feh, age, eep, col) byte-compatible with
the production loader, written first to parsec_v1.2S_eeprebuild.h5 for
validation before swapping.

Run: LACHESIS_GRID_DIR=... PYTHONPATH=$PWD uv run --no-project python \
     scripts/rebuild_parsec_eep.py [--validate-only | --build]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lachesis.grid.derived import (
    compute_density,
    compute_dm_deep,
    compute_mbol,
    compute_teff,
)

RAW = Path("/Volumes/jvnas/astronomy/models/isochrones/parsec/raw")
OUT = Path("lachesis-grids/lachesis_grids/grids/parsec_v1.2S_eeprebuild.h5")
PROD = Path("lachesis-grids/lachesis_grids/grids/parsec_v1.2S.h5")

# Dotter metric weights (iso/src/iso_eep_support.f90 distance_along_track)
TEFF_SCALE, LOGL_SCALE, AGE_SCALE = 2.0, 0.125, 0.05

# Phase label -> (EEP_start, EEP_end). Matches the shipped _LABEL_TO_EEP so the
# rebuilt grid keeps the same parameterization as the rest of LACHESIS.
LABEL_EEP = {
    0: (1, 201),     # PMS
    1: (202, 454),   # MS
    2: (454, 500),   # SGB
    3: (500, 605),   # RGB
    4: (631, 707),   # CHeB
    5: (707, 808),   # E-AGB
    6: (808, 1200),  # TP-AGB
}
PHASE_ORDER = [0, 1, 2, 3, 4, 5, 6]
TRACK_PHASES = {0, 1}          # assigned via fixed-mass tracks (homologous MS)
ISO_PHASES = {2, 3, 4, 5, 6}   # assigned via per-isochrone metric (near-vertical)

# Base columns interpolated from the raw CSV; derived columns computed after.
BASE = ["initial_mass", "star_mass", "log_Teff", "log_g", "log_L", "phase"]
RAW_OF = {"initial_mass": "Mini", "star_mass": "Mass", "log_Teff": "logTe",
          "log_g": "logg", "log_L": "logL", "phase": "label"}
COLUMNS = ["eep", "age", "initial_mass", "star_mass", "log_Teff", "log_g",
           "log_L", "log_R", "phase", "Teff", "Mbol", "radius", "density",
           "dm_deep"]

# Fixed-mass grid for track reconstruction. Wide enough to cover the MS at every
# age in the grid (young isochrones reach high mass); step 0.02 Msun.
MASS_GRID = np.round(np.arange(0.12, 6.01, 0.02), 2)


def load_raw(mh_file: Path) -> pd.DataFrame:
    df = pd.read_csv(mh_file)
    df = df[["logAge", "Mini", "logTe", "logL", "logg", "label", "Mass", "MH"]].copy()
    df["logAge"] = np.round(df["logAge"], 2)
    df = df[df["label"].isin(PHASE_ORDER)].reset_index(drop=True)
    return df


def reconstruct_tracks(df: pd.DataFrame) -> dict:
    """Interpolate isochrones onto MASS_GRID -> fixed-mass tracks.

    Returns {mass: DataFrame(logAge, logTe, logL, label)} sorted by age. Only
    used for the homologous PMS/MS EEP lookup, so we keep just what the metric
    needs plus the phase label.
    """
    ages = np.sort(df["logAge"].unique())
    per_age = {}
    for a in ages:
        iso = df[df["logAge"] == a].sort_values("Mini")
        mi = iso["Mini"].values
        keep = np.concatenate([[True], np.diff(mi) > 0])  # strictly increasing
        per_age[a] = iso[keep]

    cols = ["logTe", "logL", "label"]
    tracks = {m: [] for m in MASS_GRID}
    for a in ages:
        iso = per_age[a]
        mi = iso["Mini"].values
        if len(mi) < 4:
            continue
        lab = iso["label"].values
        lt, ll = iso["logTe"].values, iso["logL"].values
        lo, hi = mi[0], mi[-1]
        for m in MASS_GRID:
            if m < lo or m > hi:
                continue
            j = int(np.searchsorted(mi, m))
            jn = min(max(j, 0), len(mi) - 1)
            tracks[m].append({
                "logAge": a,
                "logTe": float(np.interp(m, mi, lt)),
                "logL": float(np.interp(m, mi, ll)),
                "label": int(round(lab[jn])),
            })
    out = {}
    for m, rows in tracks.items():
        if len(rows) >= 4:
            out[m] = pd.DataFrame(rows).sort_values("logAge").reset_index(drop=True)
    return out


def _phase_metric_eep(lt, ll, la, labels):
    """EEP per node from per-phase Dotter metric distance (used for tracks AND
    for the per-isochrone post-MS assignment)."""
    n = len(lt)
    dist = np.zeros(n)
    for j in range(1, n):
        dist[j] = dist[j - 1] + np.sqrt(
            TEFF_SCALE * (lt[j] - lt[j - 1]) ** 2
            + LOGL_SCALE * (ll[j] - ll[j - 1]) ** 2
            + (AGE_SCALE * (la[j] - la[j - 1]) ** 2 if la is not None else 0.0)
        )
    eep = np.full(n, np.nan)
    for ph in PHASE_ORDER:
        idx = np.where(labels == ph)[0]
        if len(idx) == 0:
            continue
        plo, phi = LABEL_EEP[ph]
        if len(idx) == 1:
            eep[idx] = (plo + phi) / 2.0
            continue
        d = dist[idx]
        span = d[-1] - d[0]
        eep[idx] = (plo + (phi - plo) * (d - d[0]) / span) if span > 0 \
            else np.linspace(plo, phi, len(idx))
    return eep


def build_ms_lookup(tracks: dict) -> dict:
    """Per age: (masses_sorted, eeps_sorted) for PMS+MS track nodes, giving a
    homologous EEP-vs-mass curve to interpolate isochrone PMS/MS nodes onto."""
    by_age: dict[float, list] = {}
    for m, t in tracks.items():
        eep = _phase_metric_eep(t["logTe"].values, t["logL"].values,
                                t["logAge"].values, t["label"].values)
        for a, e, lb in zip(t["logAge"].values, eep, t["label"].values):
            if lb in TRACK_PHASES and np.isfinite(e):
                by_age.setdefault(round(float(a), 2), []).append((m, e))
    lookup = {}
    for a, pairs in by_age.items():
        pairs.sort(key=lambda p: p[0])
        mm = np.array([p[0] for p in pairs])
        ee = np.array([p[1] for p in pairs])
        # enforce strictly increasing mass (dedupe) and monotone eep for interp
        keep = np.concatenate([[True], np.diff(mm) > 0])
        lookup[a] = (mm[keep], np.maximum.accumulate(ee[keep]))
    return lookup


def assign_isochrone_eeps(iso: pd.DataFrame, ms_lookup: dict) -> np.ndarray:
    """Hybrid per-node EEP for one isochrone."""
    a = round(float(iso["logAge"].iloc[0]), 2)
    label = iso["label"].values
    mini = iso["Mini"].values
    eep = np.full(len(iso), np.nan)

    # PMS + MS: interpolate the homologous track EEP-vs-mass curve at this age.
    ms_mask = np.isin(label, list(TRACK_PHASES))
    if ms_mask.any() and a in ms_lookup:
        mm, ee = ms_lookup[a]
        if len(mm) >= 2:
            eep[ms_mask] = np.interp(mini[ms_mask], mm, ee,
                                     left=np.nan, right=np.nan)

    # post-MS: per-isochrone metric distance within each phase.
    post = np.isin(label, list(ISO_PHASES))
    if post.any():
        e_post = _phase_metric_eep(iso["logTe"].values, iso["logL"].values,
                                   None, label)
        eep[post] = e_post[post]
    return eep


def regrid_isochrone(iso: pd.DataFrame, eeps: np.ndarray, eep_axis: np.ndarray):
    """Interpolate base columns onto integer EEPs. Returns (eep_idx, rows)."""
    good = np.isfinite(eeps)
    if good.sum() < 2:
        return None
    e = eeps[good]
    order = np.argsort(e, kind="stable")
    e = e[order]
    base_vals = {c: iso[RAW_OF[c]].values[good][order] for c in BASE}
    keep = np.concatenate([[True], np.diff(e) > 1e-9])  # strictly increasing
    e = e[keep]
    for c in BASE:
        base_vals[c] = base_vals[c][keep]
    if len(e) < 2:
        return None
    elo, ehi = int(np.ceil(e[0])), int(np.floor(e[-1]))
    targets = np.arange(elo, ehi + 1)
    targets = targets[(targets >= eep_axis[0]) & (targets <= eep_axis[-1])]
    if len(targets) == 0:
        return None
    out = {"eep": targets.astype(float)}
    for c in BASE:
        out[c] = np.interp(targets, e, base_vals[c])
    eep_to_idx = {int(v): i for i, v in enumerate(eep_axis)}
    idx = np.array([eep_to_idx[int(t)] for t in targets])
    return idx, out


def build_cube():
    # Sort by NUMERIC [Fe/H], not lexicographically by filename — otherwise the
    # feh axis comes out as [-0.25, -0.5, ..., -2.0, 0.0, ...], which is not
    # monotonic and silently corrupts the numba searchsorted interpolation.
    files = sorted(RAW.glob("parsec_v1.2S_MH_*.csv"),
                   key=lambda p: float(p.stem.split("_MH_")[-1]))
    feh_vals = []
    per_file = []
    all_ages = set()
    for f in files:
        df = load_raw(f)
        mh = round(float(df["MH"].iloc[0]), 2)
        feh_vals.append(mh)
        all_ages.update(np.round(df["logAge"].unique(), 2).tolist())
        per_file.append((mh, df))
    # age axis = union across all metallicities (matches the production cube);
    # a metallicity missing an age just leaves that (feh, age) slice empty.
    age_axis = np.array(sorted(all_ages))
    feh_axis = np.array(feh_vals)
    eep_axis = np.arange(1, 1201, dtype=float)
    n_feh, n_age, n_eep, n_col = len(feh_axis), len(age_axis), len(eep_axis), len(COLUMNS)
    ci = {c: i for i, c in enumerate(COLUMNS)}
    cube = np.full((n_feh, n_age, n_eep, n_col), np.nan, dtype=np.float64)

    for fi, (mh, df) in enumerate(per_file):
        tracks = reconstruct_tracks(df)
        ms_lookup = build_ms_lookup(tracks)
        for a in age_axis:
            iso = df[df["logAge"] == a].sort_values("Mini").reset_index(drop=True)
            if len(iso) < 4:
                continue
            ai = int(np.argmin(np.abs(age_axis - a)))
            eeps = assign_isochrone_eeps(iso, ms_lookup)
            res = regrid_isochrone(iso, eeps, eep_axis)
            if res is None:
                continue
            idx, out = res
            cube[fi, ai, idx, ci["eep"]] = out["eep"]
            cube[fi, ai, idx, ci["age"]] = a
            for c in BASE:
                cube[fi, ai, idx, ci[c]] = out[c]
        print(f"  [{mh:+.2f}] {len(tracks)} tracks; "
              f"filled {np.isfinite(cube[fi,:,:,ci['eep']]).sum()} cells")

    # derived columns (vectorized over the whole cube)
    log_l = cube[..., ci["log_L"]]
    log_te = cube[..., ci["log_Teff"]]
    log_tsun = np.log10(5772.0)
    cube[..., ci["log_R"]] = 0.5 * log_l + 2.0 * (log_tsun - log_te)
    cube[..., ci["Teff"]] = compute_teff(log_te)
    cube[..., ci["Mbol"]] = compute_mbol(log_l)
    cube[..., ci["radius"]] = 10.0 ** cube[..., ci["log_R"]]
    cube[..., ci["density"]] = compute_density(cube[..., ci["star_mass"]],
                                               cube[..., ci["radius"]])
    cube[..., ci["dm_deep"]] = compute_dm_deep(cube[..., ci["initial_mass"]],
                                               eep_axis=2)
    return cube, feh_axis, age_axis, eep_axis


def save_sparse_v1(path, cube, feh_axis, age_axis, eep_axis):
    """Write a sparse_v1 HDF5 byte-compatible with load_grid_hdf5.

    Each (feh, age) slice's valid EEP rows are a contiguous block [offset,
    offset+length); store the block in `values` with per-slice offsets/lengths.
    """
    import h5py
    n_feh, n_age, n_eep, n_col = cube.shape
    eep_col = COLUMNS.index("eep")
    values, offsets, lengths = [], [], []
    for fi in range(n_feh):
        for ai in range(n_age):
            valid = np.isfinite(cube[fi, ai, :, eep_col])
            if not valid.any():
                offsets.append(0); lengths.append(0); continue
            first = int(np.argmax(valid))
            last = n_eep - 1 - int(np.argmax(valid[::-1]))
            block = cube[fi, ai, first:last + 1, :]
            offsets.append(first); lengths.append(last - first + 1)
            values.append(block)
    values = np.concatenate(values, axis=0).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("values", data=values, compression="gzip",
                         compression_opts=9, shuffle=True)
        f.create_dataset("offsets", data=np.array(offsets, dtype=np.int32))
        f.create_dataset("lengths", data=np.array(lengths, dtype=np.int32))
        f.create_dataset("feh_values", data=feh_axis)
        f.create_dataset("age_values", data=age_axis)
        f.create_dataset("eep_values", data=eep_axis)
        f.attrs["columns"] = COLUMNS
        f.attrs["grid_name"] = "PARSEC"
        f.attrs["shape"] = list(cube.shape)
        f.attrs["storage"] = "sparse_v1"
    print(f"  wrote {path}  ({values.shape[0]} rows, "
          f"{path.stat().st_size/1e6:.1f} MB)")


def validate(cube, feh_axis, age_axis, eep_axis):
    from scipy.stats import spearmanr
    ci = {c: i for i, c in enumerate(COLUMNS)}
    print("\n=== VALIDATION ===")
    # (1) homology: along each fixed (feh, eep) the mass varies smoothly with age
    #     and along each fixed (feh, age) EEP rises monotonically (by construction)
    # (2) fabrication: at sub-solar feh, the MS (Teff,logg)->initial_mass mapping
    #     must be near single-valued across ages (no young-massive blend).
    fi = int(np.argmin(np.abs(feh_axis + 0.5)))
    eep_ax_i = eep_axis
    ms = (eep_ax_i >= 202) & (eep_ax_i <= 454)
    # collect MS nodes across all ages at feh=-0.5
    Teff = cube[fi, :, ms, ci["Teff"]]
    logg = cube[fi, :, ms, ci["log_g"]]
    mass = cube[fi, :, ms, ci["initial_mass"]]
    finite = np.isfinite(Teff) & np.isfinite(logg) & np.isfinite(mass)
    T, G, M = Teff[finite], logg[finite], mass[finite]
    # bin by (Teff, logg); spread of mass within a bin = fabrication metric
    spreads = []
    for tc in np.arange(4500, 7000, 250):
        for gc in np.arange(3.8, 4.7, 0.15):
            sel = (np.abs(T - tc) < 125) & (np.abs(G - gc) < 0.075)
            if sel.sum() >= 5:
                mm = M[sel]
                spreads.append((mm.max() - mm.min()) / np.median(mm))
    print(f"feh=-0.5 MS: median mass spread within (Teff,logg) bins = "
          f"{np.median(spreads)*100:.1f}%  (broken grid ~50%+; want <~10%)")

    # (3) giant resolution: RGB (500-605) filled fraction at an old, solar age
    fi0 = int(np.argmin(np.abs(feh_axis)))
    ai = int(np.argmin(np.abs(age_axis - 10.0)))
    rgb = (eep_axis >= 500) & (eep_axis <= 605)
    filled = np.isfinite(cube[fi0, ai, rgb, ci["eep"]]).sum()
    print(f"feh=0, log_age=10: RGB EEP cells filled = {filled}/{rgb.sum()}")

    # (4) homology spot-check: EEP-vs-age Spearman along a fixed (feh, mass~1.0)
    #     reconstructed from the cube's MS region
    sps = []
    for fi_ in range(len(feh_axis)):
        for target_m in [0.9, 1.0, 1.1]:
            ages_seen, eeps_seen = [], []
            for ai_ in range(len(age_axis)):
                col_m = cube[fi_, ai_, :, ci["initial_mass"]]
                col_e = cube[fi_, ai_, :, ci["eep"]]
                msk = (eep_axis >= 202) & (eep_axis <= 454) & np.isfinite(col_m)
                if msk.sum() < 3:
                    continue
                j = np.where(msk)[0]
                k = j[int(np.argmin(np.abs(col_m[j] - target_m)))]
                if abs(col_m[k] - target_m) < 0.03:
                    ages_seen.append(age_axis[ai_]); eeps_seen.append(col_e[k])
            if len(ages_seen) >= 5:
                sps.append(spearmanr(ages_seen, eeps_seen).correlation)
    print(f"homology: median EEP-vs-age Spearman at fixed mass = "
          f"{np.nanmedian(sps):+.3f}  (want +1.0)")


if __name__ == "__main__":
    print("Building rebuilt PARSEC cube (hybrid track + isochrone-metric EEP)...")
    cube, feh_axis, age_axis, eep_axis = build_cube()
    validate(cube, feh_axis, age_axis, eep_axis)
    if "--build" in sys.argv:
        save_sparse_v1(OUT, cube, feh_axis, age_axis, eep_axis)
    else:
        print("\n(dry run; pass --build to write the HDF5)")
