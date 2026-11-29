import pandas as pd
runs = {"orig": "results/paper_topk",
        "s1": "results/paper_topk_seed1",
        "s2": "results/paper_topk_seed2",
        "s3": "results/paper_topk_seed3"}
out = []
for m, scale, label in [("balanced_accuracy_mean", 100, "Balanced accuracy (%)"),
                        ("sensitivity_mean", 100, "Sensitivity (%)"),
                        ("selected_features_mean", 1, "Selected features")]:
    cols = {}
    for name, d in runs.items():
        df = pd.read_csv(f"{d}/metrics_summary.csv").set_index("method")
        cols[name] = df[m] * scale
    t = pd.DataFrame(cols).round(2)
    t["avg"] = t.mean(axis=1).round(2)
    t["sd_seeds"] = t[list(runs)].std(axis=1).round(2)
    t = t.sort_values("avg", ascending=False)
    out.append(label + "\n" + t.to_string() + "\n")
text = "\n".join(out)
print(text)
open("seed_report.txt", "w").write(text)
