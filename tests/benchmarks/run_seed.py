"""One BMA fit of one star: per-grid ln Z, error and weights -> JSON (seed-reproducibility benchmark, evidence_reproducibility.json; driver lines in campaign.log)."""
import argparse, json, pickle, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
from lachesis.fitter import Fitter

ap = argparse.ArgumentParser()
ap.add_argument("--stars"); ap.add_argument("--star"); ap.add_argument("--seed", type=int)
ap.add_argument("--mode", choices=["before", "after"]); ap.add_argument("--out")
ap.add_argument("--grids", default="mist,parsec,dartmouth,basti,yapsi")
ap.add_argument("--nlive", type=int, default=None); ap.add_argument("--nruns", type=int, default=None)
ap.add_argument("--jobs", type=int, default=5)
a = ap.parse_args()
star = pickle.load(open(a.stars, "rb"))[a.star]
f = Fitter()
f.star = star
f.grids = a.grids.split(",")
f.verbose = False
f.bma = True
setup = ["dynesty"]
if a.nlive is not None:
    setup = ["dynesty", a.nlive, 0.01, "multi", "rwalk", 1, False]
    if a.nruns is not None:
        setup += [None, a.nruns]
f.setup = setup
if a.mode == "after":
    f.seed = a.seed
else:
    np.random.seed(a.seed)
f.n_grid_jobs = min(a.jobs, len(f.grids))
f.initialize()
t0 = time.time()
bma = f.fit_bma()
dt = time.time() - t0
out = {"star": a.star, "seed": a.seed, "mode": a.mode, "wall_s": dt,
       "setup": f._parsed_setup if hasattr(f, "_parsed_setup") else setup,
       "models": list(map(str, bma.model_names)),
       "logz": [float(x) for x in bma.log_evidences],
       "logzerr": [float(x) for x in getattr(bma, "log_evidence_errors", [np.nan]*len(bma.model_names))],
       "weights": [float(x) for x in bma.weights],
       "dropped": [list(map(str, d)) for d in f.dropped_grids]}
json.dump(out, open(a.out, "w"), indent=1, default=str)
print(json.dumps({k: out[k] for k in ("star", "seed", "mode", "wall_s", "models", "logz", "logzerr")}, default=str))
