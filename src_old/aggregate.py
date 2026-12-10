report_paths = sorted(
    p for p in glob.glob(f"{PROJECT_DIR}/models*/*/report.json") if "models_oracle" not in p
)

master_rows = []
for rp in report_paths:
    with open(rp, "r") as f:
        rep = json.load(f)
    r = {
        "run_name": rep["run_name"],
        "method": rep["method"],
        "IR": rep["IR"],
        "actual_IR": rep.get("actual_IR"),
        "seed": rep["seed"],
        "train_size": rep.get("train_size"),
        "best_epoch": rep.get("best_epoch"),
        "train_minutes": rep.get("train_minutes"),
    }
    for split in ["train", "val", "test"]:
        for m, v in rep.get(split, {}).items():
            r[f"{split}_{m}"] = v
    master_rows.append(r)

df_all = pd.DataFrame(master_rows)
master_csv = f"{PROJECT_DIR}/results_all_methods.csv"
df_all.to_csv(master_csv, index=False)
print(f"Loaded {len(df_all)} run reports -> {master_csv}")

summary = (
    df_all.groupby(["method", "IR"])[["test_macro_f1", "test_bottom_third_recall", "test_accuracy"]]
    .agg(["mean", "std"])
    .round(4)
)
display(summary)

# --- Poster Plots ---
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12})

plot_df = (
    df_all.groupby(["IR", "method"])[["test_macro_f1", "test_bottom_third_recall"]]
    .agg(["mean", "std"])
    .reset_index()
)
plot_df.columns = [
    "IR" if c[0] == "IR" else ("method" if c[0] == "method" else f"{c[0]}_{c[1]}")
    for c in plot_df.columns
]

irs = sorted(plot_df["IR"].unique())
methods = sorted(plot_df["method"].unique())

fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)
metrics_to_plot = [
    ("test_macro_f1_mean", "test_macro_f1_std", "Test Macro-F1 (All 77 Intents)"),
    (
        "test_bottom_third_recall_mean",
        "test_bottom_third_recall_std",
        "Test Bottom-1/3 Recall (26 Rarest Intents)",
    ),
]

x = np.arange(len(irs))
width = 0.8 / max(1, len(methods))

for ax, (mean_col, std_col, title) in zip(axes, metrics_to_plot):
    for idx, m in enumerate(methods):
        sub = plot_df[plot_df["method"] == m].set_index("IR").reindex(irs)
        means = sub[mean_col].values
        stds = sub[std_col].fillna(0).values
        offset = (idx - (len(methods) - 1) / 2) * width
        ax.bar(x + offset, means, width=width * 0.92, yerr=stds, capsize=3, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Target IR={ir}" for ir in irs])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9, loc="upper right")

plt.tight_layout()
poster_fig_path = f"{FIG_DIR}/poster_comparison.png"
plt.savefig(poster_fig_path, bbox_inches="tight")
plt.show()
print(f"Saved poster figure -> {poster_fig_path}")