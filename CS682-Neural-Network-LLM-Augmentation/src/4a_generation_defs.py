# ============================================================
# Cell block 4 — Tier 2: LLM generation (RQ1)
# Run AFTER 1.py (setup + run_experiment_suite) in the same Colab runtime.
# Upload helpers.py next to the notebook (or %run it) first.
# ============================================================
import gc
import json
import os
import random
import re

import numpy as np
from datasets import Dataset

from helpers import GPUTimer, build_prompt, deduplicate_and_check_test_leakage

SYNTH_DIR = f"{PROJECT_DIR}/synth"
os.makedirs(SYNTH_DIR, exist_ok=True)

GENERATORS = {
    "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
}
PROMPT_MODES = ["zero_shot", "few_shot", "attribute_diversified"]
TARGET_COUNT = 50          # per-class target from the proposal
GEN_TEMPERATURE = 0.9
GEN_TOP_P = 0.95
MAX_NEW_TOKENS = 64
OVERGEN_FACTOR = 1.3       # generate a bit extra to survive dedup/leakage removal

# Full grid = 2 generators x 3 modes x 3 IRs = 18 generation runs.
# Reduce here if Colab time is short (proposal: all IRs for one condition, full grid at IR=100).
GEN_GRID = (
    [(g, m, 100) for g in GENERATORS for m in PROMPT_MODES]          # full grid at IR=100
    + [("qwen1.5b", "few_shot", 10), ("qwen1.5b", "few_shot", 50)]    # one condition at all IRs
)

LABEL_NAMES = [n.replace("_", " ") for n in raw_data["train"].features["label"].names]

STYLE_ATTRS = [
    "casual and chatty", "formal and polite", "terse and impatient",
    "confused and unsure", "frustrated", "detailed with specifics", "uses typos or slang",
]
LENGTH_ATTRS = ["very short (under 8 words)", "one sentence", "two sentences"]


def clean_generation(text: str) -> str:
    text = text.strip().splitlines()[0].strip() if text.strip() else ""
    text = re.sub(r"^(message|query|output)\s*:\s*", "", text, flags=re.I)
    text = text.strip().strip("\"'`").lstrip("-• ").strip()
    return text


def make_requests(train_ds, mode, seed):
    """Return list of (label, prompt) for every class below TARGET_COUNT."""
    rng = random.Random(seed)
    counts = Counter(train_ds["label"])
    by_label = {}
    for t, y in zip(train_ds["text"], train_ds["label"]):
        by_label.setdefault(y, []).append(t)

    reqs = []
    for label, cnt in counts.items():
        need = TARGET_COUNT - cnt
        if need <= 0:
            continue
        n_gen = int(np.ceil(need * OVERGEN_FACTOR))
        for _ in range(n_gen):
            pool = by_label[label]
            if mode == "zero_shot":
                p = build_prompt("zero_shot", LABEL_NAMES[label])
            elif mode == "few_shot":
                p = build_prompt("few_shot", LABEL_NAMES[label], examples=rng.sample(pool, min(3, len(pool))))
            else:
                p = build_prompt(
                    "attribute_diversified", LABEL_NAMES[label],
                    examples=rng.sample(pool, min(2, len(pool))),
                    style_attr=rng.choice(STYLE_ATTRS), length_attr=rng.choice(LENGTH_ATTRS),
                )
            reqs.append((label, p))
    return reqs


GEN_BACKEND = "hf"   # "hf" (robust, default) or "vllm" (faster; needs `pip install vllm`, may change torch version)
HF_GEN_BATCH = 48


def run_generation(model_id, prompts, seed):
    """Return one raw completion string per prompt (chat template applied)."""
    if GEN_BACKEND == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model_id, dtype="bfloat16" if use_bf16 else "float16",
                  gpu_memory_utilization=0.85, max_model_len=1024, seed=seed)
        sp = SamplingParams(temperature=GEN_TEMPERATURE, top_p=GEN_TOP_P, max_tokens=MAX_NEW_TOKENS, seed=seed)
        outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], sp)
        res = [o.outputs[0].text for o in outs]
        del llm
        return res

    from transformers import AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16 if use_bf16 else torch.float16).to(device).eval()
    set_seed(seed)
    chat = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in prompts]
    order = np.argsort([len(c) for c in chat])          # batch similar lengths together
    res = [None] * len(chat)
    for i in range(0, len(order), HF_GEN_BATCH):
        idx = order[i:i + HF_GEN_BATCH]
        enc = tok([chat[j] for j in idx], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                                 temperature=GEN_TEMPERATURE, top_p=GEN_TOP_P,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        dec = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, d in zip(idx, dec):
            res[j] = d
    del model
    return res


def generate_synthetic(gen_key, mode, ir, seed=42):
    """Generate (or load cached) synthetic examples for one (generator, mode, IR)."""
    path = f"{SYNTH_DIR}/{gen_key}_{mode}_IR{ir}.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    reqs = make_requests(train_sets[ir], mode, seed)
    prompts = [p for _, p in reqs]
    with GPUTimer(num_gpus=1) as timer:
        raw_outs = run_generation(GENERATORS[gen_key], prompts, seed)

    texts, labels = [], []
    for (label, _), o in zip(reqs, raw_outs):
        t = clean_generation(o)
        if t:
            texts.append(t)
            labels.append(int(label))

    gc.collect()
    torch.cuda.empty_cache()

    rec = {"gen": gen_key, "mode": mode, "IR": ir, "texts": texts, "labels": labels,
           "gpu_minutes": timer.gpu_minutes,
           "n_raw": len(reqs)}
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[{gen_key}/{mode}/IR{ir}] {len(texts)} generations, {rec['gpu_minutes']:.2f} GPU-min")
    return rec


def build_augmented_dataset(rec, test_texts, filter_mask=None):
    """Real train + deduped/leak-checked synthetic, capped at TARGET_COUNT per class."""
    ir = rec["IR"]
    texts, labels = rec["texts"], rec["labels"]
    if filter_mask is not None:
        texts = [t for t, k in zip(texts, filter_mask) if k]
        labels = [y for y, k in zip(labels, filter_mask) if k]

    # dedupe against itself AND the real training text, then check test leakage
    real_norm = {" ".join(re.findall(r"\w+", t.lower())) for t in train_sets[ir]["text"]}
    kept, kept_idx, stats = deduplicate_and_check_test_leakage(texts, test_texts)
    kept_pairs = [(texts[i], labels[i]) for i in kept_idx
                  if " ".join(re.findall(r"\w+", texts[i].lower())) not in real_norm]

    base_counts = Counter(train_sets[ir]["label"])
    per_class = Counter()
    syn_t, syn_y = [], []
    for t, y in kept_pairs:
        if base_counts[y] + per_class[y] < TARGET_COUNT:
            syn_t.append(t); syn_y.append(y); per_class[y] += 1

    ds = Dataset.from_dict({
        "text": list(train_sets[ir]["text"]) + syn_t,
        "label": list(train_sets[ir]["label"]) + syn_y,
    })
    stats.update({"synthetic_used": len(syn_t)})
    return ds, syn_t, syn_y, stats


SEEDS_LLM = (0, 1, 2)   # set to (0,) for a fast first pass
test_texts = list(test_data["text"])
