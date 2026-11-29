import numpy as np, pandas as pd

def summarize(path):
    df = pd.read_csv(f"{path}/fold_metrics.csv")
    rows = {}
    for m, g in df.groupby("method", sort=False):
        s = np.sort(g["sensitivity"].values)
        l = np.sort(g["diagnostic_loss"].values)[::-1]
        rows[m] = dict(
            bal_acc=100 * g["balanced_accuracy"].mean(),
            sens=100 * g["sensitivity"].mean(),
            feats=g["selected_features"].mean(),
            sens_worst3=100 * s[:3].mean(),
            loss_worst3=l[:3].mean(),
        )
    return pd.DataFrame(rows).T

a = summarize("results/paper_topk")
b = summarize("results/paper_exact")
t = a.join(b, lsuffix="_topk", rsuffix="_exact")
cols = []
for c in ["bal_acc", "sens", "feats", "sens_worst3", "loss_worst3"]:
    cols += [f"{c}_topk", f"{c}_exact"]
t = t[cols]
t["identical"] = np.isclose(t["bal_acc_topk"], t["bal_acc_exact"]) & \
                 np.isclose(t["sens_topk"], t["sens_exact"])
pd.set_option("display.width", 250)
print(t.round(3).to_string())
t.round(4).to_csv("exact_vs_topk.csv")
