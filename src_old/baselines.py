SEEDS_TO_RUN = (0, 1, 2)  # Change to (0,) if you want a fast first pass across all methods

# 1. Baseline (No Augmentation)
df_none = run_experiment_suite(
    method_name="none",
    train_datasets_by_ir=tokenized_train_sets,
    seeds=SEEDS_TO_RUN,
)

# 2. EDA Augmentation (target_count = 50)
# eda.py is shipped in PROJECT_DIR (copied from github.com/jasonwei20/eda_nlp)
import nltk
nltk.download("wordnet", quiet=True)
from eda import eda


def apply_eda_to_split(dataset, target_count=50, eda_seed=1234):
    random.seed(eda_seed)
    counts = Counter(dataset["label"])
    aug_text = list(dataset["text"])
    aug_label = list(dataset["label"])

    for label, count in counts.items():
        if count >= target_count:
            continue
        needed = target_count - count
        pool = [t for t, y in zip(dataset["text"], dataset["label"]) if y == label]
        for _ in range(needed):
            orig = random.choice(pool)
            rewritten = eda(orig, num_aug=1)[0]
            aug_text.append(rewritten if rewritten.strip() else orig)
            aug_label.append(label)

    return Dataset.from_dict({"text": aug_text, "label": aug_label})


eda_train_sets = {ir: apply_eda_to_split(ds, target_count=50, eda_seed=1234) for ir, ds in train_sets.items()}
df_eda = run_experiment_suite(
    method_name="eda",
    train_datasets_by_ir=eda_train_sets,
    seeds=SEEDS_TO_RUN,
    extra_meta={"eda_target_count": 50},
)


# 3. LDAM Loss (max_m = 0.25, scale = 20)
def ldam_loss(outputs, labels, max_m, scale, class_counts):
    logits = outputs.logits
    counts_t = torch.tensor(class_counts, dtype=torch.float32, device=logits.device)
    margins = 1.0 / (counts_t ** 0.25)
    margins = max_m * margins / margins.max()

    modified_logits = logits.clone()
    rows = torch.arange(len(labels), device=logits.device)
    modified_logits[rows, labels] -= margins[labels]
    return F.cross_entropy(scale * modified_logits, labels)


def make_ldam_trainer(max_m=0.25, scale=20.0):
    def _builder(model, args, train_tok, seed):
        class_counts = np.bincount(train_tok["labels"], minlength=NUM_LABELS)
        loss_fn = lambda outputs, labels, num_items_in_batch: ldam_loss(
            outputs, labels, max_m, scale, class_counts
        )
        return Trainer(
            model=model,
            args=args,
            train_dataset=train_tok,
            eval_dataset=val_data_tokenized,
            data_collator=data_collator,
            processing_class=tokenizer,
            compute_metrics=compute_metrics,
            compute_loss_func=loss_fn,
        )
    return _builder


df_ldam = run_experiment_suite(
    method_name="ldam",
    train_datasets_by_ir=tokenized_train_sets,
    seeds=SEEDS_TO_RUN,
    trainer_builder=make_ldam_trainer(max_m=0.25, scale=20.0),
    extra_meta={"max_m": 0.25, "scale": 20.0},
)


# 4. Oversampling (WeightedRandomSampler)
class OversamplingTrainer(Trainer):
    def __init__(self, *args, sampler_seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampler_seed = sampler_seed

    def _get_train_sampler(self, train_dataset=None):
        ds = train_dataset if train_dataset is not None else self.train_dataset
        labels = np.array(ds["labels"])
        class_counts = np.bincount(labels, minlength=NUM_LABELS)
        weights = 1.0 / class_counts[labels]
        gen = torch.Generator().manual_seed(self.sampler_seed)
        return WeightedRandomSampler(
            weights=torch.tensor(weights, dtype=torch.double),
            num_samples=len(labels),
            replacement=True,
            generator=gen,
        )


def make_oversample_trainer(model, args, train_tok, seed):
    return OversamplingTrainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_data_tokenized,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        sampler_seed=seed,
    )


df_oversample = run_experiment_suite(
    method_name="oversample",
    train_datasets_by_ir=tokenized_train_sets,
    seeds=SEEDS_TO_RUN,
    trainer_builder=make_oversample_trainer,
)


# 5. Class-Balanced Loss (Effective Number of Samples)
def get_cb_weights(labels, beta=76.0 / 77.0):
    counts = np.bincount(labels, minlength=NUM_LABELS)
    eff_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.maximum(eff_num, 1e-8)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_cb_trainer(beta=76.0 / 77.0):
    def _builder(model, args, train_tok, seed):
        cb_weights = get_cb_weights(train_tok["labels"], beta=beta)
        loss_fn = lambda outputs, labels, num_items_in_batch: F.cross_entropy(
            outputs.logits, labels, weight=cb_weights.to(outputs.logits.device)
        )
        return Trainer(
            model=model,
            args=args,
            train_dataset=train_tok,
            eval_dataset=val_data_tokenized,
            data_collator=data_collator,
            processing_class=tokenizer,
            compute_metrics=compute_metrics,
            compute_loss_func=loss_fn,
        )
    return _builder


df_cb = run_experiment_suite(
    method_name="cb_loss",
    train_datasets_by_ir=tokenized_train_sets,
    seeds=SEEDS_TO_RUN,
    trainer_builder=make_cb_trainer(beta=76.0 / 77.0),
    extra_meta={"beta": 76.0 / 77.0},
)
