import json, glob, numpy as np, sys
d = sys.argv[1]
for star in ["HD209458", "HD216899"]:
    for mode in ["before", "after"]:
        rs = [json.load(open(p)) for p in sorted(glob.glob(f"{d}/{mode}_{star}_*.json"))]
        if not rs: continue
        models = rs[0]["models"]
        line = f"{star} {mode:6s} n={len(rs)} wall={np.mean([r['wall_s'] for r in rs]):.0f}s |"
        for m in models:
            z = np.array([r["logz"][r["models"].index(m)] for r in rs if m in r["models"]])
            e = np.array([r["logzerr"][r["models"].index(m)] for r in rs if m in r["models"]])
            line += f" {m} SD={z.std(ddof=1):.2f} (q {np.mean(e):.2f}, n{len(z)})"
        w = np.array([r["weights"] for r in rs])
        line += f" | maxSD(w)={w.std(axis=0, ddof=1).max():.3f}"
        print(line)
        drop = [r["dropped"] for r in rs if r["dropped"]]
        if drop: print("   dropped:", drop)
