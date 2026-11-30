"""EEPs on the PARSEC v1.2S evolutionary tracks, for rebuild_parsec_eep_tracks.py.

INPUT. One directory per track set, as unpacked from the PARSEC v1.2S release
(``Z0.014Y0.273/`` etc., files ``Z...OUTA1.7x_F7_M<mass>.DAT``; ``.HB.DAT``
horizontal-branch and ``ADD`` merge files are skipped, as the release readme
says). Canonical copy: akane ``/mnt/user/jvnas/astronomy/models/isochrones/
parsec/tracks/``; work copy on predator ``/data2/jvines/isochrone-raw/parsec/
tracks/``. Download recipe in rebuild_parsec_eep_tracks.py.

PRIMARY POINTS on every track:
  * PMS start = t_ZAMS / 10^4.5 (PMS_DEX)                         -> EEP 1
  * ZAMS      = where L_GRAV first falls through 0.01 (contraction over),
                interpolated between models                       -> EEP 202
  * TAMS      = first model after the ZAMS with H_CEN < 1e-4       -> EEP 454

PROGRESS INSIDE AN INTERVAL. EEP rises linearly with a fractional progress f
in [0, 1] between the two primary points:

  * main sequence: the log-age fraction
        f = (log t - log t_ZAMS) / (log t_TAMS - log t_ZAMS);
  * pre-main sequence: the larger of that log-age fraction (over the PMS
    window below) and the fractional distance along the track in Dotter's
    (2016) metric, d^2 = 2 dlogTe^2 + 0.125 dlogL^2 + 0.05 dlog(age)^2.

The log-age fraction rises along every track and, at a fixed age, strictly
with MASS, because t_ZAMS and t_TAMS both fall with mass. The metric fraction
does not. On the low-mass MS the stars barely move in the HR diagram, so the
metric is set by small (Teff, L) wanderings that differ across the fully
convective boundary, across the seam between PARSEC's two low-mass track sets
(mixing length 1.77 up to 0.70 Msun, 1.74 above) and near the turn-off hook:
at Z = 0.014, log t = 9.6 it reaches EEP 357.5 at 0.55 Msun and does not
exceed that again until 0.80 Msun. The old builder forced monotonicity with
``np.maximum.accumulate``, collapsing that mass range onto one EEP, and the
regridded isochrone jumped 0.50 -> 0.62 Msun (and 0.40 -> 0.455) between
neighbouring EEPs. Taking max(metric, age) on the MS as well was tried: it
removes the collapse, but on the metal-rich intermediate-mass MS (Z >= 0.03,
2-5 Msun) the metric leads right after the ZAMS while it does not at
Z <= 0.02, so the same EEP was a 4.6 Msun star at [M/H] = +0.25 and a
3.4 Msun one at +0.50 (log t = 7.15, EEP 350). The plain log-age fraction has
no such switch. On the PMS the max is kept: there it measurably reduces the
corner-mass spread of the low-mass cells.

TRACKS THAT NEVER LEAVE THE MS. PARSEC stops its M <~ 0.7 Msun tracks at
~30 Gyr with central hydrogen left, so their last model is not a TAMS. Using
it as one makes every such star's log-age fraction run to 1 at the same
30 Gyr: at old ages the low-mass MS piles into a narrow EEP band and the mass
at a fixed EEP drops by > 30% between neighbouring grid ages (0.171 -> 0.132
Msun at EEP 356, log t 9.85 -> 9.90). At fixed progress f the mass moves with
age as dlog M = dlog t / (s_Z (1 - f) + s_T f), with s_Z, s_T the logarithmic
mass slopes of t_ZAMS and t_TAMS, so a common cap (s_T = 0) is the worst case.
Their TAMS age is instead extended as the power law in mass fitted to the
lowest-mass tracks of the same set that do reach the TAMS (masses up to 1.5x
the lightest one; slope ~3.9 at Z = 0.014, i.e. ~10^13.5 yr at 0.1 Msun), and
the log-age fraction runs to that age instead. That TAMS is never
reached inside the grid's ages (<= 10^10.25 yr), so it only sets the EEP
spacing of essentially unevolved stars, where EEP carries no phase
information beyond mass. The central-hydrogen burning
rate is not used for this: fully convective stars deplete the centre at the
global rate and it puts 0.2-0.3 Msun at a common ~10^12.2 yr (s_T ~ 0).

PMS CLOCK. The release tracks start at ~3.5e-5 yr. Measuring log age from
there spends 9 of the ~12 dex before the ZAMS on the first 10^4 yr and
squeezed 0.5-2.3 Msun into EEP 170-176 at log t = 6.5. The PMS instead spans
the last 4.5 dex before each track's ZAMS, f = 1 - (log t_ZAMS - log t)/4.5:
monotonic in mass at fixed age (t_ZAMS falls with mass), and at fixed f the
mass moves with age only as dlog M = dlog t / s_Z. Every star still
contracting at a grid age (>= 10^5 yr) has t_ZAMS <= 10^9.4 yr, so it lies
inside that window.

MONOTONE ZAMS CLOCK. t_ZAMS does not fall strictly with mass in every set:
it rises by ~0.04 dex at 1.05 -> 1.10 Msun (Z = 0.004, convective-core onset)
and at 3.2 -> 3.4 Msun (Z = 0.014), and among very massive stars. Both clocks
(PMS window and MS start) therefore use clock_tzams, a strictly decreasing
fit of log t_ZAMS(M): the least-squares non-increasing fit, with each tied
block replaced by a straight line in log M between its neighbours (ties
would put a range of masses on one EEP). It differs from the track's own ZAMS
by at most a few 0.01 dex, only at those masses. Without it the caller had to
drop 350 non-monotonic track nodes, each leaving a mass gap along the
isochrone (0.99 -> 1.13 Msun between neighbouring EEPs at [M/H] = -0.75,
log t = 6.1); with it 33 nodes are dropped and no gap is left (no cell has a
step along EEP more than 15% larger than its neighbours outside >= 10 Msun).

Post-MS EEPs are not taken from the tracks at all (rebuild_parsec_eep.py
assigns them per isochrone).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

TEFF_W, LOGL_W, AGE_W = 2.0, 0.125, 0.05
ZAMS_LGRAV = 0.01
TAMS_HCEN = 1e-4
PMS_DEX = 4.5
PMS_MODE = "max"
TAMS_FIT_SPAN = 1.5
PMS_EEP, ZAMS_EEP, TAMS_EEP = 1.0, 202.0, 454.0
# Solar (Z/X) of PARSEC v1.2S / CMD: [M/H] = log10(Z/X) - log10(0.0207).
ZX_SUN = 0.0207
# "hybrid" (default) is the scheme above. "metric" is the pure Dotter metric
# with the last model as TAMS and the PMS clock at the first model -- kept only
# to reproduce the pre-fix defect for diagnostics.
MS_MODE = "hybrid"

_DIR_RE = re.compile(r"Z([0-9.]+)Y([0-9.]+)")
_MASS_RE = re.compile(r"_M([0-9.]+)\.DAT$", re.IGNORECASE)


def dir_mh(name: str) -> float:
    """[M/H] of a track-set directory named like ``Z0.014Y0.273``."""
    m = _DIR_RE.search(name)
    if not m:
        raise ValueError(f"not a PARSEC track-set directory: {name}")
    z, y = float(m.group(1)), float(m.group(2))
    return float(np.log10(z / (1.0 - y - z)) - np.log10(ZX_SUN))


def track_files(track_dir: Path) -> dict[float, Path]:
    """{initial mass: file} for the main tracks in one set (no HB/ADD)."""
    out = {}
    for f in sorted(Path(track_dir).glob("*.DAT")):
        if ".HB." in f.name or "ADD" in f.name:
            continue
        m = _MASS_RE.search(f.name)
        if m:
            out[float(m.group(1))] = f
    return dict(sorted(out.items()))


def read_track(path: Path) -> dict[str, np.ndarray]:
    with open(path) as fh:
        cols = fh.readline().split()
    data = np.loadtxt(path, skiprows=1)
    return {c: data[:, i] for i, c in enumerate(cols)}


def _metric_fraction(lt, ll, la):
    d = np.zeros(len(lt))
    d[1:] = np.cumsum(np.sqrt(TEFF_W * np.diff(lt) ** 2
                              + LOGL_W * np.diff(ll) ** 2
                              + AGE_W * np.diff(la) ** 2))
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(d))


def _age_fraction(la, la0, la1):
    return np.clip((la - la0) / (la1 - la0), 0.0, 1.0)


class Track:
    """One track's PMS+MS models with its primary points."""

    def __init__(self, t: dict):
        age, lg, hc = t["AGE"], t["L_GRAV"], t["H_CEN"]
        n = len(age)
        self.ok = False
        i0 = int(np.argmax(age > 0))
        below = np.flatnonzero((lg < ZAMS_LGRAV) & (np.arange(n) > i0))
        if not len(below):
            return
        k = int(below[0])
        # ZAMS between models k-1 and k. Interpolated, not "first model with
        # |L_GRAV| < 0.01": L_GRAV overshoots below zero at the end of the
        # contraction, and on the sparsely sampled 0.60 Msun track ([M/H] = 0)
        # that model comes 1.2e8 yr after the crossing, i.e. after the
        # 0.55 Msun ZAMS -- the EEP then fell with mass there.
        w = float(np.clip((lg[k - 1] - ZAMS_LGRAV) / (lg[k - 1] - lg[k]),
                          0.0, 1.0))
        tams = np.flatnonzero((hc < TAMS_HCEN) & (np.arange(n) >= k))
        self.real_tams = bool(len(tams))
        it = int(tams[0]) if len(tams) else n - 1
        if it <= k:
            return
        la = np.log10(np.where(age > 0, age, np.nan))
        lt, ll = t["LOG_TE"], t["LOG_L"]
        z = [(1 - w) * x[k - 1] + w * x[k] for x in (la, lt, ll)]
        self.log_tzams = float(z[0])
        self.clock_tzams = self.log_tzams   # monotone in mass, see load_tracks
        j0 = i0
        if MS_MODE != "metric":
            j0 = max(i0, int(np.argmax(age >= 10.0 ** (z[0] - PMS_DEX))))
            if j0 >= k:
                j0 = k
        self.pms = tuple(np.append(x[j0:k], zz) for x, zz in
                         zip((la, lt, ll), z))
        self.ms = tuple(np.insert(x[k:it + 1], 0, zz) for x, zz in
                        zip((la, lt, ll), z))
        self.log_tams = float(la[it])   # replaced in load_tracks if capped
        self.ok = True

    def eeps(self):
        """(log_age, eep) over PMS + MS."""
        pla, plt, pll = self.pms
        mla, mlt, mll = self.ms
        if len(pla) >= 2:
            if MS_MODE == "metric":
                fp = _metric_fraction(plt, pll, pla)
            else:
                tz = self.clock_tzams
                fa = _age_fraction(pla, tz - PMS_DEX, tz)
                fp = (fa if PMS_MODE == "age" else
                      np.maximum(_metric_fraction(plt, pll, pla), fa))
            pms = PMS_EEP + (ZAMS_EEP - PMS_EEP) * fp
        else:
            pms = np.array([ZAMS_EEP])
        if MS_MODE == "metric":
            fm = _metric_fraction(mlt, mll, mla)
        else:
            fm = _age_fraction(mla, self.clock_tzams, self.log_tams)
        ms = ZAMS_EEP + (TAMS_EEP - ZAMS_EEP) * fm
        a = np.concatenate([pla[:-1], mla])
        e = np.concatenate([pms[:-1], ms])
        keep = np.concatenate([[True], np.diff(a) > 0])
        return a[keep], e[keep]


def decreasing_fit(y) -> np.ndarray:
    """Least-squares non-increasing fit (pool-adjacent-violators)."""
    blocks = []                      # [mean, weight, count]
    for v in np.asarray(y, float):
        blocks.append([v, 1.0, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, w2, n2 = blocks.pop()
            m1, w1, n1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([[m] * n for m, _, n in blocks])


def strictly_decreasing(y, mass) -> np.ndarray:
    """Non-increasing least-squares fit of y(mass), with every tied block
    replaced by a straight line in log mass between its neighbours (or, at an
    end, continued with the neighbouring slope), so the result falls
    strictly. Ties would give a range of masses one EEP, which the caller
    must then drop, leaving a mass gap along the isochrone."""
    f = decreasing_fit(y)
    lm = np.log10(np.asarray(mass, float))
    n, i = len(f), 0
    while i < n:
        j = i
        while j + 1 < n and f[j + 1] == f[i]:
            j += 1
        if j > i:
            if 0 < i and j < n - 1:
                f[i:j + 1] = np.interp(lm[i:j + 1], [lm[i - 1], lm[j + 1]],
                                       [f[i - 1], f[j + 1]])
            else:
                k0, k1 = (j + 1, j + 2) if i == 0 else (i - 2, i - 1)
                if 0 <= k0 < n and 0 <= k1 < n and lm[k1] != lm[k0]:
                    slope = min((f[k1] - f[k0]) / (lm[k1] - lm[k0]), -1e-3)
                else:
                    slope = -1.0
                ref = j + 1 if i == 0 else i - 1
                if 0 <= ref < n:
                    f[i:j + 1] = f[ref] + slope * (lm[i:j + 1] - lm[ref])
        i = j + 1
    return f


def load_tracks(track_dir: Path) -> dict[float, Track]:
    """{mass: Track} for one set. Tracks that never reach the TAMS get the
    power-law TAMS age of the lightest tracks that do (see module doc)."""
    tracks = {}
    for m, f in track_files(track_dir).items():
        tr = Track(read_track(f))
        if tr.ok:
            tracks[m] = tr
    if MS_MODE == "metric" or not tracks:
        return tracks
    ms_sorted = sorted(tracks)
    clock = strictly_decreasing([tracks[m].log_tzams for m in ms_sorted],
                                ms_sorted)
    for m, c in zip(ms_sorted, clock):
        tracks[m].clock_tzams = float(c)
    real = sorted(m for m, tr in tracks.items() if tr.real_tams)
    capped = [m for m, tr in tracks.items() if not tr.real_tams]
    if not capped:
        return tracks
    m_ref = real[0]
    fit = [m for m in real if m <= TAMS_FIT_SPAN * m_ref]
    lm = np.log10(fit)
    lt = np.array([tracks[m].log_tams for m in fit])
    slope = float(np.polyfit(lm, lt, 1)[0]) if len(fit) >= 2 else -3.5
    slope = min(slope, -2.5)   # never flatter than t_MS ~ M^-2.5
    for m in capped:
        tr = tracks[m]
        ext = tracks[m_ref].log_tams + slope * (np.log10(m) - np.log10(m_ref))
        tr.log_tams = max(float(ext), float(tr.ms[0][-1]) + 0.01)
    return tracks


def mass_eep_curve(track_dir: Path, age_axis: np.ndarray) -> dict:
    """{log_age: (masses, eeps)} -- the PMS+MS EEP of every track at each age.

    A track contributes at an age only while that age lies inside its PMS+MS
    span. Masses come back sorted; the EEPs are whatever the tracks give, NOT
    forced monotonic (the caller checks).
    """
    per_mass = {m: tr.eeps() for m, tr in load_tracks(track_dir).items()}
    out = {}
    for a in np.asarray(age_axis, float):
        mm, ee = [], []
        for m, (la, e) in per_mass.items():
            if la[0] <= a <= la[-1]:
                mm.append(m)
                ee.append(float(np.interp(a, la, e)))
        if len(mm) >= 2:
            out[round(float(a), 2)] = (np.array(mm), np.array(ee))
    return out
