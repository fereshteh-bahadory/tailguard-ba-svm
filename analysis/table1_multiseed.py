import pandas as pd

runs = ["results/paper_topk", "results/paper_topk_seed1",
        "results/paper_topk_seed2", "results/paper_topk_seed3"]
metrics = {"balanced_accuracy": 100, "sensitivity": 100, "specificity": 100,
           "mcc": 1, "roc_auc": 100, "selected_features": 1}

per_run = []
for r in runs:
    d = pd.read_csv(f"{r}/fold_metrics.csv")
    per_run.append(d.groupby("method", sort=False)[list(metrics)].mean())

stack = pd.concat(per_run, keys=range(len(runs)))
mean = stack.groupby(level=1, sort=False).mean()
sd = stack.groupby(level=1, sort=False).std()

out = pd.DataFrame(index=mean.index)
for m, k in metrics.items():
    out[m] = (mean[m] * k).round(2 if k == 100 or m == "selected_features" else 3)
    out[m + "_sd"] = (sd[m] * k).round(2 if k == 100 or m == "selected_features" else 3)
out = out.sort_values("balanced_accuracy", ascending=False)
pd.set_option("display.width", 250)
print(out.to_string())
out.to_csv("table1_multiseed.csv")
