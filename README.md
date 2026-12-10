# LLM-Generated Data Augmentation for Imbalanced Text Classification

CS 682 Neural Networks (UMass Amherst) final project.
Erfan Entezami, Shriya Gautam, Priyanka Purushotham, Jonathan Rossignol.

We make the Banking77 intent dataset artificially long-tailed (imbalance ratio IR = 10 / 50 / 100) and test whether
synthetic training examples written by Qwen2.5-Instruct (1.5B and 7B) help rare intents more than classic fixes:
EDA, random oversampling, class-balanced loss and LDAM. The classifier is DeBERTa-v3-base.

**Research questions**
1. **RQ1:** How do generator size and prompt style (zero-shot, few-shot, attribute-diversified) affect macro-F1 and tail recall?
2. **RQ2:** Are gains related to the diversity or to the label fidelity of the generated text?
3. **RQ3:** At IR = 100, does confidence- or oracle-based filtering of generated text help?

Poster: [`poster/CS682_Poster_A1.pdf`](poster/CS682_Poster_A1.pdf) (presented with single-seed LLM results; the numbers
below are the final 3-seed results).

## Results

All numbers are on the Banking77 test set (3,080 queries), mean ± std over 3 training seeds. Tail recall = macro recall
on the 26 rarest intents. Full table: [`results/final/final_results_3seeds.md`](results/final/final_results_3seeds.md).

### RQ1: generator size and prompt style (IR = 100)

| Method | Macro-F1 | Tail recall | Generation GPU-min |
|---|---|---|---|
| No augmentation | 0.376 ± 0.013 | 0.002 ± 0.002 | – |
| Class-balanced loss | 0.473 ± 0.018 | 0.139 ± 0.006 | – |
| LDAM | 0.597 ± 0.015 | 0.260 ± 0.018 | – |
| Random oversampling | 0.619 ± 0.002 | 0.318 ± 0.024 | – |
| EDA (to 50 per intent) | 0.650 ± 0.007 | 0.814 ± 0.008 | – |
| Qwen 1.5B zero-shot | 0.762 ± 0.004 | 0.845 ± 0.010 | 2.6 |
| Qwen 1.5B few-shot | 0.777 ± 0.006 | 0.843 ± 0.006 | 1.9 |
| Qwen 1.5B attribute-diversified | 0.810 ± 0.004 | 0.870 ± 0.008 | 2.7 |
| Qwen 7B zero-shot | 0.752 ± 0.005 | 0.823 ± 0.017 | 5.4 |
| Qwen 7B few-shot | 0.787 ± 0.002 | 0.704 ± 0.013 | 4.5 |
| **Qwen 7B attribute-diversified** | **0.815 ± 0.003** | **0.875 ± 0.013** | 5.4 |

GPU-minutes are for generating 3,269 examples on one A100, excluding the model download. 7B vs 1.5B with
attribute-diversified prompts: Welch t-test on macro-F1, p = 0.12 (not significant).

### Gain over EDA by imbalance ratio (Qwen 1.5B attribute-diversified)

| IR | Macro-F1 (LLM) | Macro-F1 (EDA) | Tail recall (LLM) | Tail recall (EDA) |
|---|---|---|---|---|
| 10 | 0.887 ± 0.002 | 0.886 ± 0.003 | 0.905 ± 0.008 | 0.901 ± 0.005 |
| 50 | 0.841 ± 0.008 | 0.742 ± 0.007 | 0.897 ± 0.007 | 0.872 ± 0.010 |
| 100 | 0.810 ± 0.004 | 0.650 ± 0.007 | 0.870 ± 0.008 | 0.814 ± 0.008 |

### RQ2: diversity and fidelity of the generated sets (IR = 100)

Fidelity is the share of generated examples that an oracle DeBERTa, trained on the full training split (test macro-F1
0.91), assigns to the intended intent.

| Generated set | distinct-2 | self-BLEU | Fidelity |
|---|---|---|---|
| 1.5B zero-shot | 0.21 | 0.26 | 0.64 |
| 1.5B few-shot | 0.29 | 0.11 | 0.69 |
| 1.5B attribute-diversified | 0.40 | 0.05 | 0.63 |
| 7B zero-shot | 0.12 | 0.40 | 0.66 |
| 7B few-shot | 0.14 | 0.41 | 0.88 |
| 7B attribute-diversified | 0.33 | 0.10 | 0.77 |
| Real training data | 0.34 | 0.09 | – |

Spearman correlation with the macro-F1 gain over no augmentation (6 conditions): distinct-2 ρ = 0.77 (p = 0.07),
embedding distance ρ = 0.83 (p = 0.04), fidelity ρ = 0.26 (p = 0.62). Self-BLEU is estimated on a random sample of
200 texts. Figure: [`results/final/rq2_diversity_fidelity_vs_gain.png`](results/final/rq2_diversity_fidelity_vs_gain.png).

### RQ3: filtering (IR = 100)

Keep a generated example only if the filter classifier gives its intended intent probability ≥ 0.8. The confidence
filter uses the IR = 100 no-augmentation model; the oracle filter uses the oracle above.

| Attribute-diversified data | Macro-F1 | Tail recall | Synthetic examples kept |
|---|---|---|---|
| 1.5B, no filter | 0.810 ± 0.004 | 0.870 ± 0.008 | 2,490 |
| 1.5B, confidence filter | 0.403 ± 0.017 | 0.023 ± 0.010 | 125 (0 for tail intents) |
| 1.5B, oracle filter | 0.832 ± 0.008 | 0.737 ± 0.016 | 1,574 |
| 7B, no filter | 0.815 ± 0.003 | 0.875 ± 0.013 | 2,490 |
| 7B, confidence filter | 0.418 ± 0.009 | 0.022 ± 0.008 | 195 (0 for tail intents) |
| 7B, oracle filter | 0.818 ± 0.006 | 0.727 ± 0.008 | 1,864 |

### Takeaways

- **LLM augmentation helps most where imbalance is worst.** It ties EDA at IR = 10 but beats it by 0.10 macro-F1 at
  IR = 50 and 0.16 at IR = 100, and has the highest tail recall at every IR (tied with EDA at IR = 10).
- **Prompt style matters more than model size.** Attribute-diversified prompts are best for both sizes, and 7B is not
  significantly better than 1.5B at about twice the GPU cost. With few-shot prompts the 7B model repeated itself
  (931 exact duplicates removed) and had the lowest tail recall of any LLM condition.
- **Diversity, not label fidelity, predicts gains.** The best set is more varied than the real data even though the
  oracle disagrees with 37% of its labels.
- **Filtering trades rare-intent recall for overall F1.** The oracle filter gives the highest macro-F1 of any run but
  lowers tail recall by 0.13–0.15. The confidence filter discards every tail-intent example, because the IR = 100 model
  almost never predicts rare intents. The oracle uses far more labelled data than the IR = 100 setting allows, so
  treat it as an upper bound on what filtering can do.
- **Failure modes of generated text** ([`results/final/off_label_synthetic_examples.txt`](results/final/off_label_synthetic_examples.txt)):
  the generator sometimes writes as the bank agent instead of the customer, drifts to a neighbouring intent (for
  example "top up reverted" → "pending top up"), or produces near-unreadable text under the "typos or slang" style.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/0_setup_and_baselines.ipynb` | Data splits, Tier 1 baselines (none, EDA, LDAM, oversampling, class-balanced loss), aggregation and figure |
| `notebooks/1_llm_generation_and_training.ipynb` | Tier 2: Qwen2.5 generation, dedup and test-leakage check, DeBERTa training (6 conditions at IR = 100, plus 1.5B attribute-diversified at IR = 10 / 50; 3 seeds) |
| `notebooks/2_oracle_rq2_rq3_analysis.ipynb` | Oracle, diversity and fidelity (RQ2), filtering for both attribute-diversified conditions (RQ3), cost table, qualitative plots |
| `src/` | The same code as plain Python files (the notebooks embed these cells) |
| `data/` | Banking77 CSVs (fallback if the Hugging Face download fails) and `eda.py` |
| `results/final/final_results_3seeds.*` | Every method at every IR, mean ± std over 3 seeds (Markdown and CSV) |
| `results/final/per_seed_results.csv` | Every individual training run: method, IR, seed, test accuracy, macro-F1, tail recall |
| `results/final/diversity_fidelity.csv` | Full RQ2 metrics per generated set: distinct-1/2, self-BLEU, embedding distance, oracle fidelity, GPU-minutes |
| `results/final/rq3_filter_stats.csv` | Per filter: examples kept, tail-intent examples kept, oracle fidelity of the kept set |
| `results/final/generation_dedup_cost.csv` | Per generated set: examples generated, removed as duplicates or for test overlap, used in training, GPU-minutes |
| `results/final/*.png`, `off_label_synthetic_examples.txt` | RQ2 figure, real vs generated embeddings for the 6 rarest intents, confusion matrix (1.5B attribute-diversified, seed 0), off-label generated examples |
| `results/synthetic/` | The generated training data itself (JSON with `texts` and `labels`) for all 6 IR = 100 conditions and IR = 50. The IR = 10 set was not kept |
| `results/run_logs/` | The executed notebooks with their full output, dated, as the record of every run |
| `results/baselines/` | Per-run and summary results for each Tier 1 baseline (3 seeds × IR = 10 / 50 / 100), plus the LDAM tuning sweep |
| `results/early_qwen/` | Examples generated by the earlier Qwen1.5-1.8B-Chat rewrite approach (2,490 examples, IR = 100) |
| `team/notebooks/682_Project.ipynb` | First team notebook: data splits, long-tailed training sets, no-augmentation baseline |
| `team/notebooks/682_Project_fixed.ipynb` | Main team notebook, with outputs: Tier 1 baselines, LDAM tuning, and the first Qwen1.5 rewrite experiment |
| `poster/` | Poster as PDF and editable PPTX (A1) |

The Tier 1 baseline numbers come from `results/baselines/`. The team notebook's first LLM experiment (Qwen1.5-1.8B-Chat,
prompted to rewrite a real query) was later replaced by the Qwen2.5 pipeline in `notebooks/`, so its results are not
the ones reported above.

## How to run (Google Colab)

1. Create a Drive folder, e.g. `MyDrive/682_Project/`, and copy `data/` and `data/eda.py` into it
   (`eda.py` must sit at the top of the folder).
2. In each notebook, set `PROJECT_DIR` in the common-setup cell to that folder. Off Colab, set the `PROJECT_DIR`
   environment variable instead.
3. Use a GPU runtime. An A100 or L4 is needed for the 7B generator (about 16 GB in bf16); the setup cell must print
   `Device: cuda`.
4. Run notebook 0, then 1, then 2. Every step caches its output (`synth/*.json`, `models*/*/report.json`), so an
   interrupted run resumes where it stopped.
5. Each trained classifier saves about 740 MB of weights to Drive, so the full set of runs needs roughly 30 GB of free
   Drive space. With less space, the weights fail to upload but the printed results are unaffected.

## Credits and licences

- Banking77: Casanueva et al., 2020 ([PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77), CC BY 4.0).
- `data/eda.py`: Wei and Zou, 2019 ([jasonwei20/eda_nlp](https://github.com/jasonwei20/eda_nlp)).
- Models: [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base),
  [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
  [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).
