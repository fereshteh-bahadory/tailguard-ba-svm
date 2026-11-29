import numpy as np, pandas as pd

d = 30
rng = np.random.default_rng(0)
df = pd.read_csv("results/paper_topk/feature_masks.csv")
rows = []

for method, g in df.groupby("method", sort=False):
    M = (g.pivot(index="fold_id", columns="feature_index", values="selected")
          .values.astype(int))                    # 15 x 30
    n = M.shape[0]
    sizes = M.sum(axis=1)
    iu = np.triu_indices(n, 1)

    def jaccard_mean(M):
        inter = M @ M.T
        union = sizes[:, None] + sizes[None, :] - inter
        return (inter / union)[iu].mean()

    # Kuncheva (تعمیم برای اندازه‌های نابرابر؛ برای اندازه برابر همان فرمول اصلی)
    inter = M @ M.T
    num = inter * d - np.outer(sizes, sizes)
    den = np.minimum.outer(sizes, sizes) * d - np.outer(sizes, sizes)
    with np.errstate(divide="ignore", invalid="ignore"):
        ki = np.where(den > 0, num / den, np.nan)[iu]
    ki_mean = np.nanmean(ki) if np.isfinite(ki).any() else np.nan

    # خط پایه تصادفی: ماسک‌های مستقل با همان اندازه‌های واقعی هر فولد
    sims = []
    for _ in range(2000):
        ranks = rng.random((n, d)).argsort(axis=1).argsort(axis=1)
        R = (ranks < sizes[:, None]).astype(int)
        inter_r = R @ R.T
        union_r = sizes[:, None] + sizes[None, :] - inter_r
        sims.append((inter_r / union_r)[iu].mean())
    sims = np.array(sims)

    rows.append(dict(method=method, mean_size=sizes.mean().round(2),
                     jaccard=jaccard_mean(M).round(3),
                     random_mean=sims.mean().round(3),
                     random_lo=np.percentile(sims, 2.5).round(3),
                     random_hi=np.percentile(sims, 97.5).round(3),
                     kuncheva=round(ki_mean, 3) if np.isfinite(ki_mean) else np.nan))

out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
out.to_csv("stability_table.csv", index=False)
