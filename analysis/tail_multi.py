import numpy as np, pandas as pd

runs = ["results/paper_topk", "results/paper_topk_seed1",
        "results/paper_topk_seed2", "results/paper_topk_seed3"]
parts = []
for r in runs:
    d = pd.read_csv(f"{r}/fold_metrics.csv")
    d["run"] = r.split("/")[-1]
    parts.append(d)
df = pd.concat(parts)

rows = []
for (run, method), g in df.groupby(["run", "method"], sort=False):
    s = np.sort(g["sensitivity"].values)
    l = np.sort(g["diagnostic_loss"].values)[::-1]
    rows.append(dict(run=run, method=method,
                     sens_worst3=100 * s[:3].mean(),
                     loss_worst3=l[:3].mean()))
t = pd.DataFrame(rows)

for col in ["sens_worst3", "loss_worst3"]:
    p = t.pivot(index="method", columns="run", values=col)
    p = p[[c.split("/")[-1] for c in runs]]
    p["avg"] = p.mean(axis=1)
    p["rank_avg"] = p.drop(columns="avg").rank(
        ascending=(col == "loss_worst3")).mean(axis=1)
    print("\n==", col)
    print(p.round(4 if col == "loss_worst3" else 2)
           .sort_values("avg", ascending=(col == "loss_worst3")).to_string())
