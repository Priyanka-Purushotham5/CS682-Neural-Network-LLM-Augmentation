# Files added from Google Drive

Project files that existed only in Google Drive, including the runs finished after the 9 December commit.

| Folder | Contents |
|---|---|
| `notebooks_with_outputs/` | The Colab notebooks with their outputs. `3_remaining_IR10_IR50.ipynb` is new: it runs the five generator and prompt settings that had not been run at IR = 10 and IR = 50 |
| `synthetic_IR10_IR50/` | The 10 generated datasets from notebook 3, plus deduplication counts |
| `run_reports_IR10_IR50/` | One report per training run from notebook 3 (30 runs: 10 settings, 3 seeds each) |
| `run_reports_main/` | Reports for 34 of the earlier runs. The other four were never saved to Drive; their scores are in `results/final/per_seed_results.csv` |
| `analysis/` | RQ2 and RQ3 tables, plots and off-label examples as saved in Drive |
| `results_csv/` | Per-condition result tables as saved in Drive |

For the main results, use `results/final/`. Some tables in `analysis/` and `results_csv/` are earlier versions of those.

## Results from notebook 3

Banking77 test set, mean ± sample standard deviation over 3 seeds. Tail recall is macro recall on the 26 rarest intents.

**IR = 10**

| Method | Macro-F1 | Tail recall | Accuracy | Seeds |
|---|---|---|---|---|
| Qwen 1.5B few-shot | 0.891 ± 0.002 | 0.889 ± 0.006 | 0.891 ± 0.002 | 3 |
| Qwen 1.5B zero-shot | 0.884 ± 0.002 | 0.889 ± 0.002 | 0.885 ± 0.002 | 3 |
| Qwen 7B attribute-diversified | 0.890 ± 0.003 | 0.894 ± 0.002 | 0.890 ± 0.003 | 3 |
| Qwen 7B few-shot | 0.895 ± 0.006 | 0.903 ± 0.006 | 0.895 ± 0.006 | 3 |
| Qwen 7B zero-shot | 0.887 ± 0.003 | 0.905 ± 0.001 | 0.887 ± 0.003 | 3 |

**IR = 50**

| Method | Macro-F1 | Tail recall | Accuracy | Seeds |
|---|---|---|---|---|
| Qwen 1.5B few-shot | 0.810 ± 0.009 | 0.876 ± 0.009 | 0.816 ± 0.009 | 3 |
| Qwen 1.5B zero-shot | 0.808 ± 0.005 | 0.882 ± 0.004 | 0.814 ± 0.004 | 3 |
| Qwen 7B attribute-diversified | 0.848 ± 0.005 | 0.901 ± 0.002 | 0.851 ± 0.004 | 3 |
| Qwen 7B few-shot | 0.820 ± 0.006 | 0.793 ± 0.003 | 0.824 ± 0.006 | 3 |
| Qwen 7B zero-shot | 0.792 ± 0.006 | 0.851 ± 0.015 | 0.802 ± 0.006 | 3 |

## Not included

Trained model weights (about 740 MB each) are over GitHub's 100 MB file limit. The tokenizer is left out too.
