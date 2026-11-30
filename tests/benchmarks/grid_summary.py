"""Summarise grid_seeds.py output into evidence_reproducibility.json.

usage: grid_summary.py <out.json> <after-dir> <before-dir>
"""
import json,glob,os,collections,numpy as np,sys
def load(tag):
    d=collections.defaultdict(list)
    for fn in sorted(glob.glob(f"{tag}/*.json")):
        r=json.load(open(fn))
        if "logz" in r: d[(r["star"],r["grid"])].append(r)
    return d
new,old=load(sys.argv[2]),load(sys.argv[3])
def stats(rs):
    z=np.array([r["logz"] for r in rs]); e=np.array([r["logzerr"] for r in rs])
    out={"lnZ":[round(x,4) for x in z],"lnZerr":[round(x,4) for x in e],"SD":round(z.std(ddof=1),4),
            "q":round(e.mean(),4),"SD_over_q":round(z.std(ddof=1)/e.mean(),3),
            "ncall_median":int(np.median([r["ncall"] for r in rs]))}
    if all("logzerr_skilling" in r for r in rs):
        sk=np.array([r["logzerr_skilling"] for r in rs])
        out["q_skilling"]=round(sk.mean(),4); out["SD_over_q_skilling"]=round(z.std(ddof=1)/sk.mean(),3)
        out["logzerr_method"]=sorted(set(r["sampler"].get("logzerr_method") for r in rs))
    return out
out={"description":("Seed reproducibility of the per-grid isochrone ln Z from ONE dynesty run per grid "
 "(nlive 2000, dlogz 0.01, jitter integrated out, single-grid fits). 'after': defaults of this branch, "
 "rwalk walks max(50, 10*ndim) = 50 (ndim 4) at facc 0.25, error q = genealogical bootstrap over founder "
 "families (q_skilling = dynesty's own logzerr, kept in the provenance). 'before_single_run': one run with dynesty's default "
 "walks (ndim+20 = 24) and facc 0.5, i.e. one of the four runs of the previous default. The previous default made 4 "
 "such runs per grid (~2.4M calls). SD over 12 seeds; q = mean quoted logzerr. HD 216899 on YaPSI is off the grid "
 "(star ~0.53 Msun, YaPSI tracks from 0.60 Msun): its ln Z is not reproducible with any sampler, and the BMA now drops "
 "that grid by the initial-mass rail test."),
 "settings_after":new[("HD 209458","mist")][0]["sampler"], "stars":{}}
for (st,g),rs in sorted(new.items()):
    out["stars"].setdefault(st,{})[g]={"after":stats(rs),"before_single_run":stats(old[(st,g)]) if (st,g) in old else None}
    if g=="yapsi" and st=="HD 216899": out["stars"][st][g]["note"]="off-grid; dropped from the BMA by the initial-mass rail test"
ok=[v["after"] for st in out["stars"].values() for g,v in st.items() if "note" not in v]
zs=[]
for (st,g),rs in new.items():
    if (st,g)==("HD 216899","yapsi"): continue
    z=np.array([r["logz"] for r in rs]); e=np.array([r["logzerr"] for r in rs]); zs+=list((z-z.mean())/e*np.sqrt(len(z)/(len(z)-1)))
zk=[]
for (st,g),rs in new.items():
    if (st,g)==("HD 216899","yapsi") or not all("logzerr_skilling" in r for r in rs): continue
    z=np.array([r["logz"] for r in rs]); e=np.array([r["logzerr_skilling"] for r in rs]); zk+=list((z-z.mean())/e*np.sqrt(len(z)/(len(z)-1)))
out["summary"]={"after_pooled_rms_z":round(float(np.sqrt(np.mean(np.square(zs)))),3),
 "after_pooled_rms_z_skilling":round(float(np.sqrt(np.mean(np.square(zk)))),3) if zk else None,
 "after_max_SD_over_q":max(v["SD_over_q"] for v in ok),
 "after_median_ncall":int(np.median([v["ncall_median"] for v in ok])),
 "before_single_run_median_ncall":int(np.median([v["before_single_run"]["ncall_median"] for st in out["stars"].values() for g,v in st.items() if "note" not in v])),
 "previous_default_4_runs_ncall_approx":4*int(np.median([v["before_single_run"]["ncall_median"] for st in out["stars"].values() for g,v in st.items() if "note" not in v]))}
json.dump(out,open(sys.argv[1],"w"),indent=1)
print(json.dumps(out["summary"]))
