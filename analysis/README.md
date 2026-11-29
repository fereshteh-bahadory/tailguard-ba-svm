# Supplementary analysis scripts

Independent analyses run on top of the unmodified `tailguard` package
(code commit `ea2f62003a883a7296c6c262606a6ef8e37656f1`).
These scripts are **not** part of the original package; they only read
the CSV outputs of `tailguard run`.

## Runs used

| Output dir | Command |
|---|---|
| `results/paper_topk` | `tailguard run --profile paper --outdir results/paper_topk` (seed 20260812) |
| `results/paper_topk_seed{1,2,3}` | same, with `--seed 1/2/3` |
| `results/paper_exact` | `tailguard run --profile paper --risk-estimator exact --outdir results/paper_exact` |

## Scripts (run from the repository root, e.g. `python analysis/tail_check.py`)

| Script | What it does | Output |
|---|---|---|
| `stability_check.py` | Mean pairwise Jaccard and a generalized Kuncheva index of selected masks, compared with 2000 random masks of the same sizes (seed 0). The Kuncheva index for unequal subset sizes is our own generalization. | `stability_table.csv` |
| `tail_check.py` | Outer-fold tail metrics (minimum, 10th percentile and mean of the worst three folds of sensitivity; worst-three diagnostic loss) for one run. | `tail_table.csv` |
| `tail_multi.py` | The worst-three metrics across the four `topk` runs, with average ranks. | printed |
| `seed_table.py` | Balanced accuracy, sensitivity and feature count across the four `topk` runs. | `seed_report.txt` |
| `table1_multiseed.py` | Mean and between-run SD of Table I metrics over the four `topk` runs. | `table1_multiseed.csv` |
| `exact_vs_topk.py` | Compares the `exact` and `topk` CVaR estimators. | `exact_vs_topk.csv` |

## Caveats

- All runs use the same 569 WDBC cases, so they are not independent experiments.
- Between-run SDs are over only four runs and are themselves unstable.
- The `tailguard` package is an independent reimplementation based on the
  manuscript PDF; see the main README.
