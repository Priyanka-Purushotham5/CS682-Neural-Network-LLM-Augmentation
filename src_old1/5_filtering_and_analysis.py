# ============================================================
# Cell block 5 — Oracle, RQ2 (diversity vs fidelity), RQ3 (filtering), qualitative
# Run AFTER 4_llm_generation.py (needs synth_records, helpers, run_experiment_suite).
# ============================================================
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from collections import Counter
from sentence_transformers import SentenceTransformer

from helpers import (
    distinct_n,
    evaluate_and_filter_synthetic,
    mean_pairwise_cosine_distance,
    save_qualitative_artifacts,
    self_bleu_approx,
)

ORACLE_DIR = f"{PROJECT_DIR}/models_oracle"


def ALL_REPORTS():
    """report.json from every models*/ folder except the oracle."""
    return sorted(p for p in glob.glob(f"{PROJECT_DIR}/models*/*/report.json") if "models_oracle" not in p)


ANALYSIS_DIR = f"{PROJECT_DIR}/analysis"
os.makedirs(ORACLE_DIR, exist_ok=True)
os.makedirs(ANALYSIS_DIR, exist_ok=True)


# ---------- 0. Oracle classifier: DeBERTa trained on the FULL (balanced-ish) train split ----------
# It never sees test data. It is stronger than any long-tailed model, so agreement with it = label fidelity.
df_oracle = run_experiment_suite(
    method_name="oracle",
    train_datasets_by_ir={1: train_data},
    seeds=(0,),
    epochs=5,
    model_root_dir=ORACLE_DIR,
    results_csv_path=f"{PROJECT_DIR}/results_oracle.csv",
)
ORACLE_PATH = f"{ORACLE_DIR}/deberta_IR1_seed0_oracle"


def make_proba_fn(model_path, batch_size=128):
    mdl = AutoModelForSequenceClassification.from_pretrained(model_path).to(device).eval()

    @torch.no_grad()
    def fn(texts):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=128,
                            padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(mdl(**enc).logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    return fn


oracle_proba = make_proba_fn(ORACLE_PATH)
print("Oracle test acc:", df_oracle["test_accuracy"].iloc[0])

# ---------- 1. RQ2: diversity + fidelity of every synthetic set ----------
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(device))
rng_np = np.random.default_rng(0)


def sample(lst, k):
    idx = rng_np.permutation(len(lst))[:k]
    return [lst[i] for i in idx]


rows = []
for (gen_key, mode, ir), rec in synth_records.items():
    texts, labels = rec["texts"], rec["labels"]
    _, _, m = evaluate_and_filter_synthetic(texts, labels, oracle_proba, min_confidence=0.8)
    sub = sample(texts, 500)  # random subset: texts are ordered by class
    emb = embedder.encode(sub, normalize_embeddings=True, show_progress_bar=False)
    rows.append({
        "generator": gen_key, "mode": mode, "IR": ir, "n_synth": len(texts),
        "distinct_1": distinct_n(texts, 1), "distinct_2": distinct_n(texts, 2),
        "self_bleu4": self_bleu_approx(sample(texts, 200), n=4),
        "emb_cosine_dist": mean_pairwise_cosine_distance(emb),
        "oracle_fidelity": m["oracle_label_fidelity"],
        "mean_target_prob": m["mean_target_class_prob"],
        "retained_ratio_conf0.8": m["retained_ratio"],
        "gen_gpu_minutes": rec["gpu_minutes"],
    })

# Reference: real training text diversity
real_sub = sample(list(train_sets[100]["text"]), 500)
real_emb = embedder.encode(real_sub, normalize_embeddings=True, show_progress_bar=False)
rows.append({"generator": "REAL", "mode": "real_train", "IR": 100,
             "n_synth": len(train_sets[100]),
             "distinct_1": distinct_n(list(train_sets[100]["text"]), 1),
             "distinct_2": distinct_n(list(train_sets[100]["text"]), 2),
             "self_bleu4": self_bleu_approx(sample(list(train_sets[100]["text"]), 200), n=4),
             "emb_cosine_dist": mean_pairwise_cosine_distance(real_emb),
             "oracle_fidelity": float("nan"), "mean_target_prob": float("nan"),
             "retained_ratio_conf0.8": float("nan"), "gen_gpu_minutes": 0.0})
df_div = pd.DataFrame(rows)
df_div.to_csv(f"{ANALYSIS_DIR}/diversity_fidelity.csv", index=False)
display(df_div.round(3))

# ---------- 2. Gather training results and link gains to diversity/fidelity ----------
report_paths = sorted(ALL_REPORTS())
df_all = pd.DataFrame([{
    "run_name": r["run_name"], "method": r["method"], "IR": r["IR"], "seed": r["seed"],
    "train_minutes": r["train_minutes"],
    "test_macro_f1": r["test"]["macro_f1"], "test_accuracy": r["test"]["accuracy"],
    "test_bottom_third_recall": r["test"]["bottom_third_recall"],
} for r in (json.load(open(p)) for p in report_paths)])
df_all.to_csv(f"{PROJECT_DIR}/results_all_methods.csv", index=False)

agg = df_all.groupby(["method", "IR"])[["test_macro_f1", "test_bottom_third_recall", "test_accuracy"]].agg(["mean", "std"]).round(4)
agg.to_csv(f"{ANALYSIS_DIR}/summary_by_method_IR.csv")
display(agg)

# No-augmentation reference = team's 3-seed means (results/baselines/results_no_aug.xlsx)
NOAUG = {10: (0.8491, 0.7423), 50: (0.4722, 0.0663), 100: (0.3758, 0.0022)}
link = []
for _, r in df_div[df_div.generator != "REAL"].iterrows():
    m = f"llm_{r.generator}_{r['mode']}"
    sub = df_all[(df_all.method == m) & (df_all.IR == r.IR)]
    if len(sub):
        link.append({**r.to_dict(),
                     "f1_mean": sub.test_macro_f1.mean(),
                     "f1_std": sub.test_macro_f1.std(), "n_seeds": len(sub),
                     "d_macro_f1": sub.test_macro_f1.mean() - NOAUG[int(r.IR)][0],
                     "d_tail_recall": sub.test_bottom_third_recall.mean() - NOAUG[int(r.IR)][1]})
df_link = pd.DataFrame(link)
df_link.to_csv(f"{ANALYSIS_DIR}/rq2_link.csv", index=False)

d100 = df_link[df_link.IR == 100]
corr = {}
for col in ["distinct_2", "self_bleu4", "emb_cosine_dist", "oracle_fidelity"]:
    if len(d100) >= 4:
        rho, p = spearmanr(d100[col], d100["d_macro_f1"])
        corr[col] = {"spearman_rho": rho, "p": p, "n": len(d100)}
pd.DataFrame(corr).T.to_csv(f"{ANALYSIS_DIR}/rq2_spearman.csv")
print("RQ2 Spearman (n is small — treat as descriptive):", corr)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=200)
for ax, col, xl in zip(axes, ["oracle_fidelity", "distinct_2", "emb_cosine_dist"],
                       ["Oracle label fidelity", "distinct-2", "Mean pairwise cosine distance"]):
    for _, r in d100.iterrows():
        ax.scatter(r[col], r["d_macro_f1"], s=70)
        ax.annotate(f"{r.generator}\n{r['mode'][:6]}", (r[col], r["d_macro_f1"]), fontsize=7)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel(xl); ax.set_ylabel("Δ test macro-F1 vs no-aug (IR=100)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/rq2_diversity_fidelity_vs_gain.png", bbox_inches="tight")
plt.show()

# ---------- 3. RQ3: filtering at IR=100, for both attribute-diversified conditions ----------
FILTER_CONDITIONS = [("qwen1.5b", "attribute_diversified"), ("qwen7b", "attribute_diversified")]
baseline_path = os.path.dirname(next(p for p in ALL_REPORTS() if p.endswith("deberta_IR100_seed0_none/report.json")))
baseline_proba = make_proba_fn(baseline_path)
FILTERS = {
    "conffilter": (baseline_proba, 0.8),     # IR=100 no-aug model gives the TARGET intent p >= 0.8
    "oraclefilter": (oracle_proba, 0.8),     # oracle gives the TARGET intent p >= 0.8
}
tail_classes = {c for c, n in Counter(train_sets[100]["label"]).items() if n < 10}
filter_rows, rq3_methods = [], ["none"]
for gen_key, mode in FILTER_CONDITIONS:
    rec = synth_records[(gen_key, mode, 100)]
    rq3_methods.append(f"llm_{gen_key}_{mode}")
    for fname, (pfn, thr) in FILTERS.items():
        _, _, fm = evaluate_and_filter_synthetic(rec["texts"], rec["labels"], pfn,
                                                 min_confidence=thr, require_target_match=True)
        probs = pfn(rec["texts"])
        keep = (probs.argmax(1) == np.array(rec["labels"])) & (probs.max(1) >= thr)
        ds, syn_t, syn_y, st = build_augmented_dataset(rec, test_texts, filter_mask=keep)
        filter_rows.append({"generator": gen_key, "mode": mode, "filter": fname, **fm,
                            "synthetic_used": st["synthetic_used"],
                            "tail_synth_kept": sum(1 for y in syn_y if y in tail_classes)})
        method = f"llm_{gen_key}_{mode}_{fname}"
        rq3_methods.append(method)
        run_experiment_suite(
            method_name=method,
            train_datasets_by_ir={100: ds},
            seeds=SEEDS_LLM,
            extra_meta={"filter": fname, "min_confidence": thr, **fm},
            results_csv_path=f"{PROJECT_DIR}/results_{method}.csv",
        )
df_filter = pd.DataFrame(filter_rows)
df_filter.to_csv(f"{ANALYSIS_DIR}/rq3_filter_stats.csv", index=False)
display(df_filter)

# Rebuild master table with filtered runs and compare
report_paths = sorted(ALL_REPORTS())
df_all = pd.DataFrame([{
    "method": r["method"], "IR": r["IR"], "seed": r["seed"],
    "test_macro_f1": r["test"]["macro_f1"], "test_accuracy": r["test"]["accuracy"],
    "test_bottom_third_recall": r["test"]["bottom_third_recall"],
} for r in (json.load(open(p)) for p in report_paths)])
df_all.to_csv(f"{PROJECT_DIR}/results_all_methods.csv", index=False)
agg = df_all.groupby(["method", "IR"])[["test_macro_f1", "test_bottom_third_recall", "test_accuracy"]].agg(["mean", "std", "count"]).round(4)
agg.to_csv(f"{ANALYSIS_DIR}/summary_by_method_IR.csv")
display(agg)

rq3 = (df_all[(df_all.IR == 100) & df_all.method.isin(rq3_methods)]
       .groupby("method")[["test_macro_f1", "test_bottom_third_recall", "test_accuracy"]].agg(["mean", "std", "count"]).round(4))
rq3.to_csv(f"{ANALYSIS_DIR}/rq3_results.csv")
display(rq3)

# Best unfiltered condition at IR=100 (3-seed mean), used for the qualitative diagnostics below
llm100 = df_all[(df_all.IR == 100) & df_all.method.str.startswith("llm_") & ~df_all.method.str.contains("filter")]
best_method = llm100.groupby("method").test_macro_f1.mean().idxmax()
gen_key = best_method.split("_")[1]
mode = best_method.split(f"llm_{gen_key}_")[1]
rec = synth_records[(gen_key, mode, 100)]
print(f"Best unfiltered LLM config at IR=100: {gen_key} / {mode}")

# ---------- 4. Cost table (GPU-minutes) ----------
cost = df_div[df_div.generator != "REAL"][["generator", "mode", "IR", "n_synth", "gen_gpu_minutes"]].copy()
cost["gpu_min_per_1k"] = 1000 * cost.gen_gpu_minutes / cost.n_synth
cost.to_csv(f"{ANALYSIS_DIR}/generation_cost.csv", index=False)
display(cost.round(3))

# ---------- 5. Qualitative diagnostics on the best model (seed 0, IR=100) ----------
def has_weights(d):
    return any(os.path.exists(os.path.join(d, f)) for f in ("model.safetensors", "pytorch_model.bin"))
cands = [os.path.dirname(p) for p in ALL_REPORTS()
         for sd in (0, 1, 2) if p.endswith(f"deberta_IR100_seed{sd}_{best_method}/report.json")]
cands = [d for d in cands if has_weights(d)]
assert cands, f"No saved weights for {best_method}; re-train one seed of it in notebook 1"
best_model_path = sorted(cands)[0]
print("Qualitative diagnostics use:", best_model_path)
test_proba = make_proba_fn(best_model_path)(list(test_data["text"]))
y_true = list(test_data["label"])
y_pred = test_proba.argmax(1).tolist()
qual_emb = embedder.encode(list(test_data["text"])[:1500], normalize_embeddings=True, show_progress_bar=False)
n_err = save_qualitative_artifacts(y_true, y_pred, list(test_data["text"]), None,
                                   out_dir=f"{ANALYSIS_DIR}/qualitative", top_k_errors=25)
# PCA scatter on the first 1500 test points only (labels must align with embeddings)
import matplotlib
from sklearn.decomposition import PCA
coords = PCA(n_components=2, random_state=42).fit_transform(qual_emb)
fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
sc = ax.scatter(coords[:, 0], coords[:, 1], c=y_true[:1500], cmap="tab20", s=10, alpha=0.7)
plt.colorbar(sc, label="Class label"); ax.set_title("PCA of test-set embeddings")
plt.tight_layout(); plt.savefig(f"{ANALYSIS_DIR}/qualitative/embeddings_2d.png"); plt.close(fig)

# Real vs synthetic embeddings for the 6 rarest classes
rare = [c for c, _ in sorted(Counter(train_sets[100]["label"]).items(), key=lambda kv: kv[1])[:6]]
real_t = [(t, y) for t, y in zip(train_sets[100]["text"], train_sets[100]["label"]) if y in rare]
syn_t = [(t, y) for t, y in zip(rec["texts"], rec["labels"]) if y in rare]
E = embedder.encode([t for t, _ in real_t] + [t for t, _ in syn_t], normalize_embeddings=True, show_progress_bar=False)
P = PCA(n_components=2, random_state=42).fit_transform(E)
fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
cmap = plt.get_cmap("tab10")
for i, c in enumerate(rare):
    ri = [k for k, (_, y) in enumerate(real_t) if y == c]
    si = [len(real_t) + k for k, (_, y) in enumerate(syn_t) if y == c]
    ax.scatter(P[ri, 0], P[ri, 1], color=cmap(i), marker="o", s=60, edgecolor="k", label=f"{LABEL_NAMES[c][:22]} (real)")
    ax.scatter(P[si, 0], P[si, 1], color=cmap(i), marker="x", s=25, alpha=0.7)
ax.legend(fontsize=6); ax.set_title("Real (o) vs synthetic (x), 6 rarest intents")
plt.tight_layout(); plt.savefig(f"{ANALYSIS_DIR}/qualitative/real_vs_synth_rare_classes.png"); plt.close(fig)

# Off-label synthetic examples (oracle disagrees with target label)
probs = oracle_proba(rec["texts"])
bad = [(t, y, int(p.argmax()), float(p.max())) for t, y, p in zip(rec["texts"], rec["labels"], probs) if p.argmax() != y]
with open(f"{ANALYSIS_DIR}/qualitative/off_label_synthetic.txt", "w") as f:
    for t, y, p, c in bad[:40]:
        f.write(f"target={LABEL_NAMES[y]} -> oracle={LABEL_NAMES[p]} ({c:.2f}) | {t}\n")
print(f"{n_err} test errors; {len(bad)}/{len(rec['texts'])} synthetic examples off-label per oracle")

# Then re-run 3.py for the all-methods poster figure.
