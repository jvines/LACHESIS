"""Seed scatter of one grid's ln Z from one dynesty run with the default
sampler (evidence_reproducibility.json; summary: grid_summary.py).

usage: grid_seeds.py <stars.pkl> <outdir> <seeds a,b,..> [nproc] [stars] [grids]
Each (star, grid, seed) is a single-grid Fitter fit with the defaults
(Fitter.setup = ["dynesty"], or a config passed in GRID_SEEDS_CFG as JSON
dynesty keyword arguments) written to <outdir>/<star>__<grid>__<seed>.json.
"""
import sys, os, json, time, pickle, warnings, itertools
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")

STARS = sys.argv[1]
OUT = sys.argv[2]
cfg = json.loads(os.environ.get("GRID_SEEDS_CFG", "{}"))
seeds = [int(s) for s in sys.argv[3].split(",")]
nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 14
stars = (sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5]
         else ["HD 209458", "HD 216899"])
grids = (sys.argv[6].split(",") if len(sys.argv) > 6
         else ["mist", "parsec", "dartmouth", "basti", "yapsi"])
os.makedirs(OUT, exist_ok=True)
NB = int(cfg.pop("nboot", 0))


def bootstrap(res, rng, nb=NB):
    from dynesty.utils import jitter_run, resample_run
    zs, zj, zr = [], [], []
    for _ in range(nb):
        zs.append(jitter_run(resample_run(res, rstate=rng), rstate=rng).logz[-1])
        zj.append(jitter_run(res, rstate=rng).logz[-1])
        zr.append(resample_run(res, rstate=rng).logz[-1])
    return float(np.std(zs, ddof=1)), float(np.std(zj, ddof=1)), float(np.std(zr, ddof=1))


def dupfrac(res):
    ll = np.asarray(res.logl); ll = ll[ll > -1e200]
    return 1.0 - len(np.unique(ll)) / max(len(ll), 1)


_F = {}


def fitter(star, grid):
    key = (star, grid)
    if key not in _F:
        _F.clear()
        from lachesis.fitter import Fitter
        st = pickle.load(open(STARS, "rb"))[star]
        f = Fitter()
        f.star = st
        f.grids = [grid]
        f.verbose = False
        f.bma = True
        f.setup = ["dynesty"]
        f.initialize()
        _F[key] = f
    return _F[key]


def run(job):
    star, grid, seed = job
    fn = f"{OUT}/{star.replace(' ', '')}__{grid}__{seed}.json"
    if os.path.exists(fn):
        return
    f = fitter(star, grid)
    kw = dict(cfg)
    nlive = kw.pop("nlive", 2000)
    dlogz = kw.pop("dlogz", 0.01)
    kw.setdefault("sample", "rwalk")
    sd = int(np.random.SeedSequence([seed, sum(map(ord, grid))]).generate_state(1)[0])
    t0 = time.time()
    try:
        r = f._fitters[grid].fit(observed=f._star.observed,
                                 uncertainties=f._star.uncertainties,
                                 nlive=nlive, dlogz=dlogz, verbose=False,
                                 seed=sd, **kw)
    except Exception as e:
        json.dump({"error": repr(e)}, open(fn, "w"))
        return
    dt = time.time() - t0
    res = r["dynesty_results"]
    bs, bj, br = (bootstrap(res, np.random.default_rng(sd + 1)) if NB > 0
                  else (np.nan, np.nan, np.nan))
    out = {"star": star, "grid": grid, "seed": seed, "cfg": cfg,
           "logz": float(r["logz"]), "logzerr": float(r["logzerr"]), "logzerr_skilling": float(res.logzerr[-1]),
           "bs_err": bs, "jit_err": bj, "res_err": br,
           "H": float(res.information[-1]),
           "dupfrac": float(dupfrac(res)),
           "ncall": int(np.sum(res.ncall)), "niter": int(res.niter),
           "eff": float(res.eff), "wall": dt,
           "sampler": r["provenance"]["sampler"], "commit": r["provenance"].get("lachesis_commit")}
    json.dump(out, open(fn, "w"))
    print(star, grid, seed, round(out["logz"], 3), round(out["logzerr"], 3),
          round(bs, 3), out["ncall"], round(dt), flush=True)


if __name__ == "__main__":
    jobs = list(itertools.product(stars, grids, seeds))
    with mp.get_context("fork").Pool(nproc) as p:
        p.map(run, jobs, chunksize=1)
    print("DONE", OUT)
