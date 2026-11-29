import numpy as np, pandas as pd

df = pd.read_csv("results/paper_topk/fold_metrics.csv")
rows = []
for method, g in df.groupby("method", sort=False):
    s = np.sort(g["sensitivity"].values)               # از کم به زیاد
    l = np.sort(g["diagnostic_loss"].values)[::-1]     # از زیاد به کم
    rows.append(dict(
        method=method,
        sens_mean=round(100 * s.mean(), 2),
        sens_min=round(100 * s[0], 2),
        sens_p10=round(100 * np.percentile(s, 10), 2),
        sens_worst3_mean=round(100 * s[:3].mean(), 2),
        folds_sens_below_90=int((s < 0.90).sum()),
        loss_mean=round(l.mean(), 4),
        loss_max=round(l[0], 4),
        loss_worst3_mean=round(l[:3].mean(), 4),
    ))
out = pd.DataFrame(rows).sort_values("sens_worst3_mean", ascending=False)
pd.set_option("display.width", 220)
print(out.to_string(index=False))
out.to_csv("tail_table.csv", index=False)
