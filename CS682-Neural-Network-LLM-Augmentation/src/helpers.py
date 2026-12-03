"""helpers.py - utilities from the team's uploaded files, merged with the missing imports fixed."""
import os
import re
import time
from collections import Counter
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity


# ---- 366d692a-Qualitative_Diagnostics.py ----
def save_qualitative_artifacts(
    y_true: list[int],
    y_pred: list[int],
    texts: list[str],
    embeddings_2d_input: np.ndarray | None,
    out_dir: str = "./qualitative_out",
    top_k_errors: int = 10,
):
    import os

    os.makedirs(out_dir, exist_ok=True)

    # 1. Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_matrix.png", dpi=200)
    plt.close(fig)

    # 2. Off-label / error examples
    errors = []
    for idx, (yt, yp, txt) in enumerate(zip(y_true, y_pred, texts)):
        if yt != yp:
            errors.append({"index": idx, "true": yt, "pred": yp, "text": txt})

    with open(f"{out_dir}/off_label_examples.txt", "w", encoding="utf-8") as f:
        for item in errors[:top_k_errors]:
            f.write(
                f"[{item['index']}] true={item['true']} -> pred={item['pred']} | {item['text']}\n"
            )

    # 3. 2D embedding scatter plot
    if embeddings_2d_input is not None and len(embeddings_2d_input) >= 2:
        coords = PCA(n_components=2, random_state=42).fit_transform(embeddings_2d_input)
        fig, ax = plt.subplots(figsize=(7, 6))
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1], c=y_true, cmap="tab20", alpha=0.75, s=18
        )
        plt.colorbar(scatter, ax=ax, label="Class Label")
        plt.title("2D Projection (PCA) of Embeddings")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/embeddings_2d.png", dpi=200)
        plt.close(fig)

    return len(errors)

# ---- 56112891-RQ2_Label_Fidelity.py ----
def evaluate_and_filter_synthetic(
    synth_texts: list[str],
    target_labels: list[int],
    oracle_predict_proba_fn,
    min_confidence: float = 0.8,
    require_target_match: bool = True,
):
    """
    oracle_predict_proba_fn(texts) -> np.ndarray of shape (N, num_classes)
    Returns fidelity metrics and filtered texts/labels for RQ3.
    """
    probs = oracle_predict_proba_fn(synth_texts)
    pred_labels = np.argmax(probs, axis=1)
    target_arr = np.array(target_labels)

    fidelity_acc = float(np.mean(pred_labels == target_arr))
    mean_target_prob = float(np.mean(probs[np.arange(len(target_arr)), target_arr]))

    keep_mask = np.ones(len(synth_texts), dtype=bool)
    for i in range(len(synth_texts)):
        conf_ok = probs[i, pred_labels[i]] >= min_confidence
        label_ok = (not require_target_match) or (pred_labels[i] == target_arr[i])
        keep_mask[i] = conf_ok and label_ok

    filtered_texts = [t for t, keep in zip(synth_texts, keep_mask) if keep]
    filtered_labels = [y for y, keep in zip(target_labels, keep_mask) if keep]

    metrics = {
        "oracle_label_fidelity": fidelity_acc,
        "mean_target_class_prob": mean_target_prob,
        "retained_ratio": float(np.mean(keep_mask)),
        "retained_count": len(filtered_texts),
    }
    return filtered_texts, filtered_labels, metrics

# ---- ecca279f-RQ2_Diversity_Metrics.py ----
def distinct_n(texts: list[str], n: int = 2) -> float:
    all_ngrams = []
    for t in texts:
        toks = re.findall(r"\w+", t.lower())
        all_ngrams.extend(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def self_bleu_approx(texts: list[str], n: int = 4, max_samples: int = 200) -> float:
    """Fast n-gram precision proxy for Self-BLEU across pairs (lower = more diverse)."""
    sample = texts[:max_samples]
    if len(sample) < 2:
        return 0.0

    scores = []
    for i, hyp in enumerate(sample):
        hyp_toks = re.findall(r"\w+", hyp.lower())
        if len(hyp_toks) < n:
            continue
        hyp_ngrams = [tuple(hyp_toks[k : k + n]) for k in range(len(hyp_toks) - n + 1)]
        hyp_counts = Counter(hyp_ngrams)

        ref_max_counts = Counter()
        for j, ref in enumerate(sample):
            if i == j:
                continue
            ref_toks = re.findall(r"\w+", ref.lower())
            ref_counts = Counter(
                tuple(ref_toks[k : k + n]) for k in range(len(ref_toks) - n + 1)
            )
            for ng, cnt in ref_counts.items():
                if cnt > ref_max_counts[ng]:
                    ref_max_counts[ng] = cnt

        clipped = sum(min(cnt, ref_max_counts[ng]) for ng, cnt in hyp_counts.items())
        scores.append(clipped / len(hyp_ngrams))

    return float(np.mean(scores)) if scores else 0.0


def mean_pairwise_cosine_distance(embeddings: np.ndarray) -> float:
    """embeddings: shape (N, D). Returns mean cosine distance (1 - cosine_similarity)."""
    if len(embeddings) < 2:
        return 0.0
    sim = cosine_similarity(embeddings)
    iu = np.triu_indices(len(embeddings), k=1)
    dists = 1.0 - sim[iu]
    return float(np.mean(dists))

# ---- 1eb8bf5b-RQ1_Template.py ----
def build_prompt(
    mode: str,
    label_name: str,
    examples: list[str] | None = None,
    style_attr: str | None = None,
    length_attr: str | None = None,
) -> str:
    examples = examples or []
    if mode == "zero_shot":
        return (
            f"Write a realistic user message for the intent/category '{label_name}'. "
            f"Output only the message text."
        )
    if mode == "few_shot":
        shots = "\n".join(f"- {ex}" for ex in examples[:3])
        return (
            f"Here are example messages for the category '{label_name}':\n"
            f"{shots}\n"
            f"Write one new, distinct message for '{label_name}'. Output only the message text."
        )
    if mode == "attribute_diversified":
        style_part = f" Tone/style: {style_attr}." if style_attr else ""
        len_part = f" Length: {length_attr}." if length_attr else ""
        shots = (
            " Reference examples:\n" + "\n".join(f"- {ex}" for ex in examples[:2])
            if examples
            else ""
        )
        return (
            f"Generate a realistic message for the category '{label_name}'."
            f"{style_part}{len_part}{shots}\n"
            f"Output only the message text."
        )
    raise ValueError(f"Unknown prompt mode: {mode}")

# ---- 04027eb6-GPU_Minutes.py ----
class GPUTimer:
    def __init__(self, num_gpus: int = 1):
        self.num_gpus = num_gpus
        self._start = None
        self.gpu_minutes = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_sec = time.perf_counter() - self._start
        self.gpu_minutes = (elapsed_sec / 60.0) * self.num_gpus


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = re.findall(r"\w+", text.lower())
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def deduplicate_and_check_test_leakage(
    synth_texts: list[str],
    test_texts: list[str],
    n_gram: int = 4,
    max_test_ngram_overlap: float = 0.5,
):
    """Removes exact duplicates and flags/filters high n-gram overlap against test set."""
    test_ngram_sets = [_ngrams(t, n_gram) for t in test_texts]
    test_union_ngrams = set().union(*test_ngram_sets) if test_ngram_sets else set()

    seen_normalized = set()
    kept_texts = []
    kept_indices = []
    contaminated_indices = []

    for idx, text in enumerate(synth_texts):
        norm = " ".join(re.findall(r"\w+", text.lower()))
        if not norm or norm in seen_normalized:
            continue
        seen_normalized.add(norm)

        s_ngrams = _ngrams(text, n_gram)
        overlap_ratio = (
            len(s_ngrams & test_union_ngrams) / len(s_ngrams) if s_ngrams else 0.0
        )
        if overlap_ratio > max_test_ngram_overlap:
            contaminated_indices.append(idx)
            continue

        kept_texts.append(text)
        kept_indices.append(idx)

    stats = {
        "input_count": len(synth_texts),
        "kept_count": len(kept_texts),
        "removed_or_contaminated": len(synth_texts) - len(kept_texts),
        "contaminated_count": len(contaminated_indices),
    }
    return kept_texts, kept_indices, stats
