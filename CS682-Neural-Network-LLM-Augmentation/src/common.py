import glob
import json
import math
import os
import random
import shutil
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    DebertaV2TokenizerFast,
    Trainer,
    TrainingArguments,
    pipeline,
    set_seed,
)

# --- Paths ---
import sys
try:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_DIR = "/content/drive/MyDrive/682_Project"
except ImportError:  # Unity / local: set PROJECT_DIR env var
    PROJECT_DIR = os.environ.get("PROJECT_DIR", os.path.expanduser("~/682_Project"))
os.makedirs(PROJECT_DIR, exist_ok=True)
sys.path.insert(0, PROJECT_DIR)  # for eda.py
MODEL_DIR = f"{PROJECT_DIR}/models"
OVERSAMPLE_MODEL_DIR = f"{PROJECT_DIR}/models_oversampling"
FIG_DIR = f"{PROJECT_DIR}/figures"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OVERSAMPLE_MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# --- Hardware & Precision ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
use_fp16 = torch.cuda.is_available() and not use_bf16
print(f"Device: {device} | bf16: {use_bf16} | fp16: {use_fp16}")

# --- Reproducible Val Split & Nested Long-Tail Train Splits ---
SPLIT_SEED = 1031
N_MAX = 100
EPOCHS = 12
LR = 3e-5
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
NUM_LABELS = 77

def load_banking77():
    """HF first (identical label ids to the team's earlier runs); local CSV fallback."""
    try:
        return load_dataset("PolyAI/banking77")
    except Exception as e:
        print(f"HF load failed ({e}); using CSVs in {PROJECT_DIR}/data")
        from datasets import ClassLabel, DatasetDict, Features, Value
        tr = pd.read_csv(f"{PROJECT_DIR}/data/banking77_train.csv")
        te = pd.read_csv(f"{PROJECT_DIR}/data/banking77_test.csv")
        names = sorted(tr.category.unique(), key=str.lower)
        feats = Features({"text": Value("string"), "label": ClassLabel(names=names)})
        mk = lambda d: Dataset.from_dict({"text": d.text.tolist(), "label": [names.index(c) for c in d.category]}, features=feats)
        return DatasetDict(train=mk(tr), test=mk(te))


raw_data = load_banking77()
test_data = raw_data["test"]
train_val_data = raw_data["train"]

val_labels = np.array(train_val_data["label"])
classes = np.unique(val_labels)
rng = np.random.default_rng(SPLIT_SEED)

val_ind = []
for c in classes:
    class_ind = np.where(val_labels == c)[0]
    selected_exs = rng.choice(class_ind, size=10, replace=False)
    val_ind.extend(selected_exs)

rng.shuffle(val_ind)
train_ind = np.setdiff1d(np.arange(len(train_val_data)), val_ind)

val_data = train_val_data.select(val_ind)
train_data = train_val_data.select(train_ind)


def long_tail_split(base_train, ir, n_max=N_MAX, seed=SPLIT_SEED):
    labels = np.array(base_train["label"])
    uniq_classes = np.unique(labels)
    split_rng = np.random.default_rng(seed)
    ranked_classes = split_rng.permutation(uniq_classes)

    selected_indices = []
    num_capped = 0

    for i, label in enumerate(ranked_classes):
        class_ind = np.where(labels == label)[0]
        class_ind = split_rng.permutation(class_ind)

        target_n = max(1, round(n_max * ((1 / ir) ** (i / (len(uniq_classes) - 1)))))
        if target_n > len(class_ind):
            num_capped += 1
        n = min(len(class_ind), target_n)
        selected_indices.extend(class_ind[:n])

    split_rng.shuffle(selected_indices)
    counts = Counter(np.array(base_train["label"])[selected_indices])
    actual_ir = max(counts.values()) / min(counts.values())
    print(
        f"IR={ir:3d} | n={len(selected_indices):4d} | "
        f"min/max={min(counts.values()):2d}/{max(counts.values()):2d} | "
        f"actual_IR={actual_ir:.2f} | capped_classes={num_capped}"
    )
    return base_train.select(selected_indices)


train_sets = {
    10: long_tail_split(train_data, 10),
    50: long_tail_split(train_data, 50),
    100: long_tail_split(train_data, 100),
}

# --- Tokenizer Fix for DeBERTa-v3 ---
MODEL_NAME = "microsoft/deberta-v3-base"


def load_deberta_tokenizer(model_name=MODEL_NAME):
    try:
        return DebertaV2TokenizerFast.from_pretrained(model_name)
    except Exception as e1:
        print(f"DebertaV2TokenizerFast fallback ({e1}), trying AutoTokenizer...")
        try:
            return AutoTokenizer.from_pretrained(model_name, use_fast=True)
        except Exception as e2:
            raise RuntimeError(
                "Failed to load DeBERTa tokenizer. Try running in a fresh runtime cell:\n"
                "!pip install -q --upgrade protobuf sentencepiece tiktoken\n"
                f"Errors: {e1} | {e2}"
            )


tokenizer = load_deberta_tokenizer(MODEL_NAME)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


def tokenize_data(dataset):
    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    ds = dataset.rename_column("label", "labels") if "label" in dataset.column_names else dataset
    ds = ds.map(_tokenize, batched=True)
    cols_to_drop = [c for c in ["text"] if c in ds.column_names]
    return ds.remove_columns(cols_to_drop)


tokenized_train_sets = {ir: tokenize_data(ds) for ir, ds in train_sets.items()}
val_data_tokenized = tokenize_data(val_data)
test_data_tokenized = tokenize_data(test_data)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    return {
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "accuracy": accuracy_score(labels, preds),
    }


def evaluate_model(model_or_trainer, eval_ds, ref_train_ds):
    model = model_or_trainer.model if isinstance(model_or_trainer, Trainer) else model_or_trainer
    model = model.to(device)
    model.eval()

    loader = DataLoader(eval_ds, batch_size=EVAL_BATCH_SIZE, collate_fn=data_collator)
    preds, trues = [], []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            trues.extend(labels.numpy())

    class_counts = Counter(ref_train_ds["labels"])
    bottom_classes = sorted(class_counts, key=class_counts.get)[:26]

    return {
        "accuracy": float(accuracy_score(trues, preds)),
        "macro_f1": float(f1_score(trues, preds, average="macro", zero_division=0)),
        "bottom_third_recall": float(
            recall_score(trues, preds, labels=bottom_classes, average="macro", zero_division=0)
        ),
    }


def build_training_args(output_dir, train_seed, num_train_examples, epochs=EPOCHS, lr=LR):
    total_steps = math.ceil(num_train_examples / BATCH_SIZE) * epochs
    warmup_steps = int(0.1 * total_steps)
    return TrainingArguments(
        output_dir=output_dir,
        seed=train_seed,
        num_train_epochs=epochs,
        learning_rate=lr,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        save_only_model=True,
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=50,
        report_to="none",
    )


def run_experiment_suite(
    method_name,
    train_datasets_by_ir,
    seeds=(0, 1, 2),
    trainer_builder=None,
    epochs=EPOCHS,
    lr=LR,
    extra_meta=None,
    results_csv_path=None,
    model_root_dir=MODEL_DIR,
):
    """Runs or resumes experiments across IRs and seeds, saving per-run report.json and a method CSV."""
    if results_csv_path is None:
        results_csv_path = f"{PROJECT_DIR}/results_{method_name}.csv"

    rows = []
    for ir, train_ds in train_datasets_by_ir.items():
        train_tok = train_ds if "input_ids" in train_ds.column_names else tokenize_data(train_ds)
        counts = Counter(train_tok["labels"])
        actual_ir = max(counts.values()) / min(counts.values())

        for seed in seeds:
            run_name = f"deberta_IR{ir}_seed{seed}_{method_name}"
            run_model_dir = f"{model_root_dir}/{run_name}"
            report_path = f"{run_model_dir}/report.json"
            print(f"\n===== {run_name} =====")

            if os.path.exists(report_path):
                print(f"Found existing report -> {report_path}")
                with open(report_path, "r") as f:
                    report = json.load(f)
            else:
                t0 = time.time()
                temp_ckpt_dir = f"./tmp_{run_name}"
                set_seed(seed)
                base_model = AutoModelForSequenceClassification.from_pretrained(
                    MODEL_NAME, num_labels=NUM_LABELS, dtype=torch.float32
                )
                args = build_training_args(temp_ckpt_dir, seed, len(train_tok), epochs=epochs, lr=lr)

                if trainer_builder is None:
                    trainer = Trainer(
                        model=base_model,
                        args=args,
                        train_dataset=train_tok,
                        eval_dataset=val_data_tokenized,
                        data_collator=data_collator,
                        processing_class=tokenizer,
                        compute_metrics=compute_metrics,
                    )
                else:
                    trainer = trainer_builder(base_model, args, train_tok, seed)

                trainer.train()
                train_minutes = round((time.time() - t0) / 60.0, 2)

                train_res = evaluate_model(trainer, train_tok, train_tok)
                val_res = evaluate_model(trainer, val_data_tokenized, train_tok)
                test_res = evaluate_model(trainer, test_data_tokenized, train_tok)

                eval_logs = [e for e in trainer.state.log_history if "eval_macro_f1" in e]
                best_epoch = max(eval_logs, key=lambda e: e["eval_macro_f1"])["epoch"] if eval_logs else epochs

                report = {
                    "run_name": run_name,
                    "IR": ir,
                    "actual_IR": float(actual_ir),
                    "seed": seed,
                    "method": method_name,
                    "train_size": len(train_tok),
                    "epochs": epochs,
                    "learning_rate": lr,
                    "batch_size": BATCH_SIZE,
                    "best_epoch": best_epoch,
                    "train_minutes": train_minutes,
                    "train": train_res,
                    "val": val_res,
                    "test": test_res,
                    "training_log": trainer.state.log_history,
                }
                if extra_meta:
                    report.update(extra_meta)

                os.makedirs(run_model_dir, exist_ok=True)
                trainer.save_model(run_model_dir)
                with open(report_path, "w") as f:
                    json.dump(report, f, indent=2, default=float)
                print(f"Saved model + report to {run_model_dir} ({train_minutes} min)")

                shutil.rmtree(temp_ckpt_dir, ignore_errors=True)
                del trainer, base_model
                torch.cuda.empty_cache()

            row = {
                "run_name": report["run_name"],
                "IR": report["IR"],
                "actual_IR": report["actual_IR"],
                "seed": report["seed"],
                "method": report["method"],
                "train_size": report["train_size"],
                "best_epoch": report["best_epoch"],
                "train_minutes": report["train_minutes"],
            }
            for split in ["train", "val", "test"]:
                for metric, val in report[split].items():
                    row[f"{split}_{metric}"] = val
            rows.append(row)

            print(
                f"test_acc={row['test_accuracy']:.4f} | "
                f"test_macro_f1={row['test_macro_f1']:.4f} | "
                f"test_bottom_1/3_recall={row['test_bottom_third_recall']:.4f} | "
                f"best_epoch={row['best_epoch']}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(results_csv_path, index=False)
    print(f"\nSaved summary CSV -> {results_csv_path}")
    return df