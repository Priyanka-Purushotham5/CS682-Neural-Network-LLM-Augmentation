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

Poster: [`poster/CS682_Poster_A1.pdf`](poster/CS682_Poster_A1.pdf)

## Results at IR = 100

Tail recall = macro recall on the 26 rarest intents. Baselines are the mean of 3 seeds (std ≤ 0.02); LLM rows are 1 seed.

| Method | Macro-F1 | Tail recall | Generation GPU-min |
|---|---|---|---|
| No augmentation | 0.376 | 0.002 | – |
| Class-balanced loss | 0.473 | 0.139 | – |
| LDAM | 0.597 | 0.260 | – |
| Random oversampling | 0.619 | 0.318 | – |
| EDA (to 50 per intent) | 0.650 | 0.813 | – |
| Qwen 1.5B zero-shot | 0.766 | 0.841 | 2.6 |
| Qwen 1.5B few-shot | 0.771 | 0.845 | 1.9 |
| Qwen 1.5B attribute-diversified | 0.810 | 0.861 | 2.7 |
| Qwen 7B zero-shot | 0.748 | 0.838 | 5.4 |
| Qwen 7B few-shot | 0.785 | 0.714 | 4.5 |
| **Qwen 7B attribute-diversified** | **0.815** | **0.865** | 5.4 |

GPU-minutes are for generating 3,269 examples on one A100, excluding the model download.

**Diversity and fidelity (RQ2).** Fidelity is the share of generated examples that an oracle DeBERTa, trained on the
full training split (test macro-F1 0.91), assigns to the intended intent.

| Generated set | distinct-2 | self-BLEU | Fidelity |
|---|---|---|---|
| 1.5B zero-shot | 0.21 | 0.26 | 0.64 |
| 1.5B few-shot | 0.29 | 0.11 | 0.69 |
| 1.5B attribute-diversified | 0.40 | 0.05 | 0.63 |
| 7B zero-shot | 0.12 | 0.40 | 0.66 |
| 7B few-shot | 0.14 | 0.41 | 0.88 |
| 7B attribute-diversified | 0.33 | 0.10 | 0.77 |
| Real training data | 0.34 | 0.10 | – |

Spearman correlation with the macro-F1 gain over 6 conditions: distinct-2 ρ = 0.77 (p = 0.07), embedding distance
ρ = 0.83 (p = 0.04), fidelity ρ = 0.26 (p = 0.62). Self-BLEU is estimated on a random sample of 200 texts.

**Filtering (RQ3).** Keep a generated example only if the filter classifier gives its intended intent probability ≥ 0.8.

| Attribute-diversified data | Macro-F1 | Tail recall | Synthetic examples kept |
|---|---|---|---|
| 1.5B, no filter | 0.810 | 0.861 | 2,490 |
| 1.5B, confidence filter (IR = 100 baseline model) | 0.404 | 0.013 | 125 |
| 1.5B, oracle filter | 0.834 | 0.742 | 1,574 |
| 7B, no filter | 0.815 | 0.865 | 2,490 |
| 7B, confidence filter | 0.413 | 0.021 | 195 |
| 7B, oracle filter | 0.820 | 0.731 | 1,864 |

**Takeaways**
- All six LLM conditions beat every baseline on macro-F1 (0.75–0.82 vs 0.65 for EDA).
- Prompt style matters more than model size: 7B gains only 0.005 F1 over 1.5B with attribute-diversified prompts, at
  about twice the GPU cost. With few-shot prompts the 7B model repeated itself (931 exact duplicates removed) and tail
  recall fell to 0.71.
- More varied generated sets gave larger gains; label fidelity did not predict gains.
- The confidence filter discarded every tail-intent example, because the IR = 100 model almost never predicts rare
  intents. Oracle filtering raised macro-F1 slightly but lowered tail recall by 0.12–0.13. The oracle uses far more
  labelled data than the IR = 100 setting allows, so treat it as an upper bound on what filtering can do.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/0_setup_and_baselines.ipynb` | Data splits, Tier 1 baselines (none, EDA, LDAM, oversampling, class-balanced loss), aggregation and figure |
| `notebooks/1_llm_generation_and_training.ipynb` | Tier 2: Qwen2.5 generation, dedup and test-leakage check, DeBERTa training |
| `notebooks/2_oracle_rq2_rq3_analysis.ipynb` | Oracle, diversity and fidelity (RQ2), filtering (RQ3), cost table, qualitative plots |
| `src/` | The same code as plain Python files (the notebooks embed these cells) |
| `data/` | Banking77 CSVs (fallback if the Hugging Face download fails) and `eda.py` |
| `poster/` | Poster as PDF and editable PPTX (A1) |
| `team/notebooks/682_Project.ipynb` | First team notebook: data splits, long-tailed training sets, no-augmentation baseline |
| `team/notebooks/682_Project_fixed.ipynb` | Main team notebook, with outputs: Tier 1 baselines (no augmentation, EDA, LDAM and its tuning, oversampling, class-balanced loss) and the first Qwen1.5 rewrite experiment |
| `results/baselines/` | Per-run and summary results for each Tier 1 baseline (3 seeds × IR = 10 / 50 / 100), plus the LDAM tuning sweep |
| `results/early_qwen/` | Examples generated by the earlier Qwen1.5-1.8B-Chat rewrite approach (2,490 examples, IR = 100) |

The Tier 1 baseline numbers above come from `results/baselines/`. The team notebook's first LLM experiment
(Qwen1.5-1.8B-Chat, prompted to rewrite a real query) was later replaced by the Qwen2.5 pipeline in `notebooks/`, so
its results are not the ones reported in the tables above or on the poster.

## How to run (Google Colab)

1. Create a Drive folder, e.g. `MyDrive/682_Project/`, and copy `data/` and `data/eda.py` into it
   (`eda.py` must sit at the top of the folder).
2. In each notebook, set `PROJECT_DIR` in the common-setup cell to that folder. Off Colab, set the `PROJECT_DIR`
   environment variable instead.
3. Use a GPU runtime. An A100 or L4 is needed for the 7B generator (about 16 GB in bf16); the setup cell must print
   `Device: cuda`.
4. Run notebook 0, then 1, then 2. Every step caches its output (`synth/*.json`, `models*/*/report.json`), so an
   interrupted run resumes where it stopped.

The results above used `QUICK = True` in notebook 1: all six generator × prompt conditions at IR = 100 with seed 0.
Set `QUICK = False` for 3 seeds and the extra IR = 10 / 50 conditions.

## Remaining work for the final report

- Run the LLM conditions with 3 seeds.
- Run at IR = 10 and IR = 50.

## Credits and licences

- Banking77: Casanueva et al., 2020 ([PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77), CC BY 4.0).
- `data/eda.py`: Wei and Zou, 2019 ([jasonwei20/eda_nlp](https://github.com/jasonwei20/eda_nlp)).
- Models: [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base),
  [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
  [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).
