"""Rebuild YaPSI with real, Xc-anchored EEPs (Dotter 2016 scale).

PROBLEM. The shipped yapsi.h5 uses the mass-sorted row index as a stand-in for
EEP (yapsi.py: "YAPSI has no EEPs"). That is not evolutionarily aligned: at
fixed "eep" the physical state drifts with age/[Fe/H], so the 4-D
RegularGridInterpolator blends a main-sequence star with a subgiant across the
age axis and smears the turnoff. YaPSI's evidence then collapses for evolved
stars and the BMA over-ages them.

FIX. The source FITS exposes central hydrogen (CXC). We lay EEPs on the same
1-1200 scale the other LACHESIS grids use, anchored by Xc:
    ZAMS = 202 (Xc = Xc_init), IAMS = 353 (Xc = 0.3), TAMS = 454 (Xc ~ 0),
post-MS (the "...1" HDU set) by Dotter metric distance from TAMS. Isochrones are
built by inverting age(mass) at fixed EEP, so interpolation is between
evolutionarily-equivalent points.

MASS CONTINUITY (2026-11 fix). The cube above still blended unrelated stars
in 1.4% of its trilinear cells (corner initial masses > 30% apart):

  * the MS EEP was the Dotter-metric fraction between the Xc anchors. Low-
    mass stars barely move in the HR diagram, so at fixed age that fraction
    is noise in mass: at [Fe/H] = +0.45 the age at which EEP 295 is reached
    ran 0.172, 0.157, 0.343, 0.44, 0.51, 1.167, 1.035, 0.33 Gyr over
    0.60-0.74 Msun. The MS EEP is now linear in central hydrogen, piecewise
    ZAMS-IAMS-TAMS (MS_MODE = "xc"), which falls along every track and, at
    fixed age, faster with mass.
  * the first steps of the metal-rich low-mass tracks are pre-ZAMS with a
    spiking Xc (0.689 then 0.678 at 0.6 Msun, [Fe/H] = +0.55), and Xc moves
    by only ~1e-3 in the first 1-2% of the MS (3He, CN equilibration), so
    EEP 203-204 was noise as well. The ZAMS (EEP 202) is now the last step at
    Xc0 - ZAMS_DXC, Xc0 the median of the first 10 steps, ZAMS_DXC = 0.005;
    earlier steps get no EEP.
  * at fixed EEP the isochrone mass is found by inverting age(M); where that
    table was non-monotonic np.interp returned an end value -- the cells
    clamped to the lowest / highest track mass (0.6005 / 1.9954 Msun). Only
    the longest strictly decreasing run of age(M) is inverted now.
  * the 0.5 -> 1 Gyr first age step (0.30 dex) moves the mass at a fixed
    early-MS phase by > 30%; 1.0 -> 1.5 Gyr does so at the convective-core
    onset (~1.25 Msun at [Fe/H] = +0.55). The age axis gains 0.6, 0.75 and
    1.25 Gyr (33 ages; the interpolators take irregular axes).

After the fix no cell exceeds the 30% corner spread (0 of 135087; before:
1525 masked cells, 1287 outside the documented physical regimes). EEPs > 454
are unchanged at the original ages (EEP 454 itself differs in one isochrone).
A log-age MS clock (as for PARSEC) was tried and is worse here: YaPSI's
ZAMS ages are noisy at the 0.04-dex level.

RAW DATA. Canonical, read-only: akane
``/mnt/user/jvnas/astronomy/models/isochrones/yapsi/raw/yapsi_Y0p28.fits``
(the YaPSI track bundle, Y = 0.28, 19 [Fe/H] from -0.75 to +0.55, 71 masses
0.60-2.00 Msun; http://www.astro.yale.edu/yapsi/data/bundles/). Work copy on
predator ``/data2/jvines/isochrone-raw/yapsi/``.

Run: LACHESIS_GRID_DIR=... PYTHONPATH=$PWD uv run --no-project --with numpy \
        --with scipy --with h5py --with pandas --with astropy python \
        scripts/rebuild_yapsi_eep.py [--fits FITS] [--out FILE] [--validate]
     --ms-mode metric --ages ""   gives the old EEP assignment and age axis
     (the monotone inversion stays).
"""
from __future__ import annotations
import argparse
import numpy as np
from astropy.io import fits

from lachesis.grid.derived import (compute_teff, compute_mbol, compute_density,
                                   compute_dm_deep)

ZAMS, IAMS, TAMS, BRGB, EEP_MAX = 202, 353, 454, 500, 605
TEFF_SCALE, LOGL_SCALE, AGE_SCALE = 2.0, 0.125, 0.05
# "xc": main-sequence EEP linear in central hydrogen (the fix);
# "metric": the original Dotter-metric fraction between the Xc anchors.
MS_MODE = "xc"
ZAMS_DXC = 0.005
_LOGG_SUN = 4.4377
COLUMNS = ["eep", "age", "initial_mass", "star_mass", "log_Teff", "log_g",
           "log_L", "log_R", "phase", "Teff", "Mbol", "radius", "density", "dm_deep"]


def load_tracks(fits_path):
    """{feh: {mass: ndarray[N,6] = (age, Xc, logTeff, logL, logg, R)}}, ZAMS->RGB."""
    with fits.open(fits_path) as h:
        ms = [h[n].data for n in ("CAGE", "CXC", "CLOGT", "CLOGL", "CLOGG", "CRAD")]
        post = [h[n].data for n in ("CAGE1", "CXC1", "CLOGT1", "CLOGL1", "CLOGG1", "CRAD1")]
        cfehs = h["CFEHS"].data
        nc, nm, ns, _ = ms[0].shape
        fehs = [float(np.round(np.median(cfehs[ci, :, 0, 0]), 2)) for ci in range(nc)]
        out = {}
        for ci in range(nc):
            tracks = {}
            for mi in range(nm):
                segs = []
                for src in (ms, post):
                    cols = [d[ci, mi, :, 0] for d in src]
                    age = cols[0]
                    v = np.isfinite(age) & (age > 0) & np.isfinite(cols[2])
                    if v.sum() >= 2:
                        segs.append(np.column_stack([c[v] for c in cols]))
                if not segs:
                    continue
                trk = np.vstack(segs)
                trk = trk[np.argsort(trk[:, 0])]                  # by age
                trk = trk[np.concatenate([[True], np.diff(trk[:, 0]) > 1e-9])]
                if len(trk) < 5:
                    continue
                # initial mass from logg + R at an early MS step (Xc ~ init)
                M = 10 ** (trk[3, 4] - _LOGG_SUN) * trk[3, 5] ** 2
                tracks[round(float(M), 4)] = trk
            out[fehs[ci]] = tracks
        return out, sorted(set(fehs))


def _metric(lt, ll, la):
    d = np.zeros(len(lt))
    for j in range(1, len(lt)):
        d[j] = d[j - 1] + np.sqrt(TEFF_SCALE * (lt[j] - lt[j - 1]) ** 2
                                  + LOGL_SCALE * (ll[j] - ll[j - 1]) ** 2
                                  + AGE_SCALE * (la[j] - la[j - 1]) ** 2)
    return d


def assign_eep(trk):
    """EEP per track step. ZAMS/IAMS/TAMS anchored by Xc; post-MS by metric."""
    age, xc, lt, ll, lg, rad = trk.T
    la = np.log10(age)
    d = _metric(lt, ll, la)
    eep = np.full(len(age), np.nan)
    xc0 = xc[0]

    def seg(i0, i1, e0, e1):
        if i1 <= i0:
            return
        dd = d[i0:i1 + 1] - d[i0]
        span = dd[-1]
        eep[i0:i1 + 1] = e0 + (e1 - e0) * (dd / span if span > 0 else
                                           np.linspace(0, 1, i1 - i0 + 1))

    # MS anchors by Xc
    i_iams = int(np.argmin(np.abs(xc - 0.3))) if xc.min() <= 0.3 else None
    tams_hits = np.where(xc <= 1e-3)[0]
    i_tams = int(tams_hits[0]) if len(tams_hits) else None

    if MS_MODE == "xc":
        # MS: EEP linear in central hydrogen, piecewise ZAMS-IAMS-TAMS
        # The first steps of the metal-rich low-mass tracks are pre-ZAMS with
        # a spiking Xc (0.689 then 0.678 at 0.6 Msun, [Fe/H] +0.55): take the
        # initial value as the median of the first 10 steps, and start the MS
        # at the last step still at it (earlier steps get no EEP, so EEP 202
        # carries the ZAMS age, not a pre-MS one).
        xc0 = float(np.median(xc[:10])) - ZAMS_DXC
        xm = np.minimum.accumulate(np.minimum(xc, xc0))
        hit = np.flatnonzero(xm >= xc0)
        i_z = int(hit[-1]) if len(hit) else 0
        f1 = np.clip((xc0 - xm) / max(xc0 - 0.3, 1e-6), 0, 1)
        f2 = np.clip((0.3 - xm) / (0.3 - 1e-3), 0, 1)
        n_ms = (i_tams + 1) if i_tams is not None else len(age)
        eep[:n_ms] = np.where(xm[:n_ms] > 0.3,
                              ZAMS + (IAMS - ZAMS) * f1[:n_ms],
                              IAMS + (TAMS - IAMS) * f2[:n_ms])
        eep[:i_z] = np.nan
        if i_tams is None:
            return eep
    if i_tams is not None:
        i_iams = i_iams if (i_iams is not None and 0 < i_iams < i_tams) else None
        if MS_MODE == "xc":
            pass
        elif i_iams:
            seg(0, i_iams, ZAMS, IAMS); seg(i_iams, i_tams, IAMS, TAMS)
        else:
            seg(0, i_tams, ZAMS, TAMS)
        # post-MS: TAMS -> end, metric-mapped to 454.. (SGB/RGB)
        if i_tams < len(age) - 1:
            dpost = d[i_tams:] - d[i_tams]
            # base of RGB ~ Teff minimum after TAMS
            j_rel = int(np.argmin(lt[i_tams:]))
            if j_rel >= 2 and (i_tams + j_rel) < len(age) - 1:
                seg(i_tams, i_tams + j_rel, TAMS, BRGB)
                seg(i_tams + j_rel, len(age) - 1, BRGB, EEP_MAX)
            else:
                span = dpost[-1]
                eep[i_tams:] = TAMS + (BRGB - TAMS) * (dpost / span if span > 0 else 0)
    else:
        # partial MS (never exhausts H): ZAMS -> wherever, via Xc fraction of [0,IAMS]
        if i_iams is not None:
            seg(0, i_iams, ZAMS, IAMS)
            seg(i_iams, len(age) - 1, IAMS, IAMS + 60)   # a little past IAMS; unused at real ages
        else:
            # below IAMS entirely: map Xc in [xc0, xc_end] onto [202, 202+(353-202)*frac]
            frac = (xc0 - xc) / max(xc0 - 0.3, 1e-6)
            eep[:] = ZAMS + (IAMS - ZAMS) * np.clip(frac, 0, 1)
    return eep


def eep_resample(trk, eep):
    """Resample a track onto integer EEPs -> {eep_int: (age, logT, logL, logg, R)}."""
    good = np.isfinite(eep)
    e = eep[good]
    order = np.argsort(e, kind="stable")
    e = e[order]
    keep = np.concatenate([[True], np.diff(e) > 1e-9])
    e = e[keep]
    if len(e) < 2:
        return {}
    cols = trk[good][order][keep]
    elo, ehi = int(np.ceil(e[0])), int(np.floor(e[-1]))
    out = {}
    for ei in range(elo, ehi + 1):
        age = np.interp(ei, e, cols[:, 0])
        lt = np.interp(ei, e, cols[:, 2]); ll = np.interp(ei, e, cols[:, 3])
        lg = np.interp(ei, e, cols[:, 4]); rd = np.interp(ei, e, cols[:, 5])
        out[ei] = (age, lt, ll, lg, rd)
    return out


def decreasing_run(y):
    """Mask of the longest strictly decreasing subsequence of y."""
    n = len(y)
    if n < 2 or np.all(np.diff(y) < 0):
        return np.ones(n, bool)
    best, prev = np.ones(n, int), np.full(n, -1)
    for j in range(n):
        for i in range(j):
            if y[i] > y[j] and best[i] + 1 > best[j]:
                best[j], prev[j] = best[i] + 1, i
    keep = np.zeros(n, bool)
    j = int(np.argmax(best))
    while j >= 0:
        keep[j] = True
        j = prev[j]
    return keep


def build_isochrones(tracks, ages_gyr):
    """{feh-level} -> for given masses' EEP-resampled tracks, isochrones per age.
    Returns {age: ndarray[K,7] = (eep, mass, logT, logL, logg, R, starmass)}."""
    masses = sorted(tracks)
    res = {m: eep_resample(tracks[m], assign_eep(tracks[m])) for m in masses}
    # per EEP: arrays across masses
    all_eeps = sorted({e for r in res.values() for e in r})
    per_eep = {}
    for e in all_eeps:
        rows = [(m, *res[m][e]) for m in masses if e in res[m]]  # (mass, age, lt, ll, lg, rd)
        if len(rows) >= 2:
            per_eep[e] = np.array(rows)
    isos = {}
    for A in ages_gyr:
        pts = []
        for e, arr in per_eep.items():
            mass, age = arr[:, 0], arr[:, 1]
            o = np.argsort(mass)
            mass, age = mass[o], age[o]
            arr = arr[o]
            # At fixed EEP age must fall with mass. Near the ZAMS of the
            # metal-rich low-mass tracks it does not (Xc moves by ~1e-3
            # there), and np.interp on a non-monotonic table returns an end
            # value -- the 0.6005 / 1.9954 Msun clamp cells of the old cube.
            # Keep the longest strictly decreasing run and invert that.
            keep = decreasing_run(age)
            mass, age, arr = mass[keep], age[keep], arr[keep]
            if len(age) < 2 or not (age.min() <= A <= age.max()):
                continue
            mstar = np.interp(A, age[::-1], mass[::-1])
            lt = np.interp(mstar, arr[:, 0], arr[:, 2])
            ll = np.interp(mstar, arr[:, 0], arr[:, 3])
            lg = np.interp(mstar, arr[:, 0], arr[:, 4])
            rd = np.interp(mstar, arr[:, 0], arr[:, 5])
            pts.append((e, mstar, lt, ll, lg, rd, mstar))
        if len(pts) >= 4:
            isos[A] = np.array(sorted(pts))
    return isos


def build_and_save(tracks_by_feh, fehs, ages_gyr, out_path):
    import h5py
    ci = {c: i for i, c in enumerate(COLUMNS)}
    isos_by_feh = {f: build_isochrones(tracks_by_feh[f], ages_gyr) for f in fehs}
    # eep axis = union of integer EEPs that appear
    all_e = sorted({int(e) for isos in isos_by_feh.values()
                    for iso in isos.values() for e in iso[:, 0]})
    eep_axis = np.arange(all_e[0], all_e[-1] + 1)
    feh_axis = np.array(fehs, float)
    age_axis = np.log10(np.array(ages_gyr) * 1e9)          # log10(yr), as shipped
    cube = np.full((len(feh_axis), len(age_axis), len(eep_axis), len(COLUMNS)), np.nan)
    e_to_idx = {int(e): i for i, e in enumerate(eep_axis)}
    for fi, f in enumerate(fehs):
        for ai, A in enumerate(ages_gyr):
            iso = isos_by_feh[f].get(A)
            if iso is None:
                continue
            for row in iso:                                 # eep,mass,logT,logL,logg,R,sm
                e = int(round(row[0]))
                if e not in e_to_idx:
                    continue
                k = e_to_idx[e]
                cube[fi, ai, k, ci["eep"]] = e
                cube[fi, ai, k, ci["age"]] = age_axis[ai]
                cube[fi, ai, k, ci["initial_mass"]] = row[1]
                cube[fi, ai, k, ci["star_mass"]] = row[6]
                cube[fi, ai, k, ci["log_Teff"]] = row[2]
                cube[fi, ai, k, ci["log_L"]] = row[3]
                cube[fi, ai, k, ci["log_g"]] = row[4]
                cube[fi, ai, k, ci["log_R"]] = np.log10(row[5])
                cube[fi, ai, k, ci["phase"]] = (1 if e < TAMS else 2 if e < BRGB else 3)
    # derived
    log_l = cube[..., ci["log_L"]]; log_te = cube[..., ci["log_Teff"]]
    cube[..., ci["Teff"]] = compute_teff(log_te)
    cube[..., ci["Mbol"]] = compute_mbol(log_l)
    cube[..., ci["radius"]] = 10.0 ** cube[..., ci["log_R"]]
    cube[..., ci["density"]] = compute_density(cube[..., ci["star_mass"]],
                                               cube[..., ci["radius"]])
    cube[..., ci["dm_deep"]] = compute_dm_deep(cube[..., ci["initial_mass"]], eep_axis=2)
    # sparse_v1 write
    eep_col = ci["eep"]; values, offsets, lengths = [], [], []
    for fi in range(len(feh_axis)):
        for ai in range(len(age_axis)):
            valid = np.isfinite(cube[fi, ai, :, eep_col])
            if not valid.any():
                offsets.append(0); lengths.append(0); continue
            first = int(np.argmax(valid)); last = len(eep_axis) - 1 - int(np.argmax(valid[::-1]))
            values.append(cube[fi, ai, first:last + 1, :])
            offsets.append(first); lengths.append(last - first + 1)
    values = np.concatenate(values, axis=0).astype(np.float32)
    with h5py.File(out_path, "w") as fh:
        fh.attrs["storage"] = "sparse_v1"
        fh.attrs["columns"] = COLUMNS
        fh.attrs["shape"] = cube.shape
        fh.create_dataset("values", data=values, compression="gzip",
                          compression_opts=9, shuffle=True)
        fh.create_dataset("offsets", data=np.array(offsets, np.int32))
        fh.create_dataset("lengths", data=np.array(lengths, np.int32))
        fh.create_dataset("feh_values", data=feh_axis)
        fh.create_dataset("age_values", data=age_axis)
        fh.create_dataset("eep_values", data=eep_axis.astype(float))
    filled = int(sum(l > 0 for l in lengths))
    print(f"wrote {out_path}: {len(feh_axis)} feh x {len(age_axis)} age x "
          f"{len(eep_axis)} eep; {filled} non-empty isochrones, eep {eep_axis[0]}-{eep_axis[-1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits",
                    default="/data2/jvines/isochrone-raw/yapsi/yapsi_Y0p28.fits")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--ms-mode", choices=["xc", "metric"], default="xc")
    ap.add_argument("--zams-dxc", type=float, default=None)
    ap.add_argument("--ages", default="0.6,0.75,1.25",
                    help="comma-separated extra ages in Gyr added to the "
                         "0.5..15 step-0.5 axis")
    ap.add_argument("--out",
                    default="/data2/jvines/isochrone-raw/rebuilt/yapsi.h5")
    args = ap.parse_args()
    global MS_MODE, ZAMS_DXC
    MS_MODE = args.ms_mode
    if args.zams_dxc is not None:
        ZAMS_DXC = args.zams_dxc
    tracks_by_feh, fehs = load_tracks(args.fits)
    print(f"loaded {len(fehs)} compositions, feh {fehs[0]}..{fehs[-1]}")

    if args.validate:
        feh = min(fehs, key=lambda f: abs(f - 0.0))
        tr = tracks_by_feh[feh]
        print(f"\n[validate feh={feh}] {len(tr)} masses {min(tr):.3f}..{max(tr):.3f}")
        # anchor sanity on a turnoff mass
        m = min(tr, key=lambda mm: abs(mm - 1.2))
        eep = assign_eep(tr[m]); xc = tr[m][:, 1]
        for lbl, target in [("ZAMS", ZAMS), ("IAMS", IAMS), ("TAMS", TAMS)]:
            j = int(np.argmin(np.abs(eep - target)))
            print(f"  M={m:.3f}: {lbl} (eep {target}) at Xc={xc[j]:.3f} "
                  f"Teff={10**tr[m][j,2]:.0f} age={tr[m][j,0]:.2f}")
        isos = build_isochrones(tr, [4.5])
        if 4.5 in isos:
            iso = isos[4.5]
            te = 10 ** iso[:, 2]
            ito = int(np.argmax(te))
            reg = slice(max(0, ito - 25), min(len(te), ito + 10))
            dt = np.abs(np.diff(te[reg]))
            print(f"  4.5 Gyr isochrone: {len(iso)} EEP pts, T_TO={te[ito]:.0f}, "
                  f"median Teff step near turnoff = {np.median(dt):.0f} K (was ~88 K)")
        return

    ages = np.round(np.arange(0.5, 15.01, 0.5), 2).tolist()
    if args.ages:
        ages = sorted(set(ages) | {round(float(a), 3) for a in
                                   args.ages.split(",")})
    build_and_save(tracks_by_feh, fehs, ages, args.out)


if __name__ == "__main__":
    main()
