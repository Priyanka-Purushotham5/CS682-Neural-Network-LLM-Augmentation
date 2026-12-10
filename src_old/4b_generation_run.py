# ---------------- Run generation + training ----------------
synth_records, llm_dfs, dedup_stats = {}, [], {}

for gen_key, mode, ir in GEN_GRID:
    rec = generate_synthetic(gen_key, mode, ir)
    synth_records[(gen_key, mode, ir)] = rec
    ds, syn_t, syn_y, st = build_augmented_dataset(rec, test_texts)
    dedup_stats[(gen_key, mode, ir)] = st
    print(f"   dedup/leak stats: {st}")
    method = f"llm_{gen_key}_{mode}"
    llm_dfs.append(run_experiment_suite(
        method_name=method,
        train_datasets_by_ir={ir: ds},
        seeds=SEEDS_LLM,
        extra_meta={"generator": GENERATORS[gen_key], "prompt_mode": mode,
                    "gen_gpu_minutes": rec["gpu_minutes"], "synthetic_used": st["synthetic_used"]},
        results_csv_path=f"{PROJECT_DIR}/results_{method}_IR{ir}.csv",
    ))

with open(f"{PROJECT_DIR}/dedup_stats.json", "w") as f:
    json.dump({"|".join(map(str, k)): v for k, v in dedup_stats.items()}, f, indent=1)
