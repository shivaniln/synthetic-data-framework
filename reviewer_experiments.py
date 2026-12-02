"""Run isolated multi-seed experiments requested by the conference reviewers.

This script deliberately leaves main.py and the existing data/output files
untouched. Each dataset/seed run receives its own output directory, followed
by an aggregate CSV containing means and standard deviations.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from main import RUN_CONFIG, run_framework


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "adult": ("adult.csv", "income"),
    "bank": ("bank-full.csv", "y"),
}
DEFAULT_SEEDS = (42, 123, 456)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_config(
    seed: int,
    output_dir: Path,
    max_rows: int,
    attacks: int,
    epochs: int,
    batch_size: int,
    models: tuple[str, ...],
) -> dict:
    config = json.loads(json.dumps(RUN_CONFIG))
    config.update(
        {
            "max_rows": max_rows,
            "random_seed": seed,
            "n_attacks": attacks,
            "target_col": None,
            "output_dir": str(output_dir),
        }
    )
    config["models"]["ctgan"].update({"epochs": epochs, "batch_size": batch_size})
    config["models"]["tvae"].update({"epochs": epochs, "batch_size": batch_size})
    config["models"] = {
        name: settings for name, settings in config["models"].items()
        if name in models
    }
    return config


def run_experiments(
    seeds: tuple[int, ...],
    max_rows: int,
    attacks: int,
    epochs: int,
    batch_size: int,
    output_name: str,
    datasets: tuple[str, ...],
    models: tuple[str, ...],
) -> pd.DataFrame:
    base_output = ROOT / "data" / "output" / output_name
    rows: list[pd.DataFrame] = []

    selected_datasets = {
        name: DATASETS[name] for name in datasets
    }
    for dataset, (filename, target) in selected_datasets.items():
        for seed in seeds:
            seed_everything(seed)
            output_dir = base_output / dataset / f"seed_{seed}"
            config = make_config(
                seed, output_dir, max_rows, attacks, epochs, batch_size, models
            )
            config["target_col"] = target
            run_framework(filename, config)

            report_path = output_dir / "final_audit_report.csv"
            report = pd.read_csv(report_path)
            report.insert(0, "seed", seed)
            report.insert(0, "dataset", dataset)
            rows.append(report)

    combined = pd.concat(rows, ignore_index=True)
    combined.to_csv(base_output / "all_seed_results.csv", index=False)

    numeric = [
        column
        for column in (
            "singling_out_risk",
            "linkability_risk",
            "cmla_risk",
            "correlation_similarity",
            "logic_consistency",
            "tstr_score",
            "tstr_baseline",
            "tstr_gap",
            "composite_utility",
            "privacy_score",
            "composite_score",
        )
        if column in combined.columns
    ]
    summary = (
        combined.groupby(["dataset", "model"], dropna=False)[numeric]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(base_output / "seed_summary_mean_std.csv", index=False)
    pairwise = []
    for dataset in combined["dataset"].unique():
        subset = combined[combined["dataset"] == dataset]
        models = sorted(subset["model"].dropna().unique())
        for left_index, left_model in enumerate(models):
            for right_model in models[left_index + 1 :]:
                left = subset[subset["model"] == left_model].set_index("seed")
                right = subset[subset["model"] == right_model].set_index("seed")
                common = left.index.intersection(right.index)
                values_left = pd.to_numeric(left.loc[common, "composite_score"], errors="coerce")
                values_right = pd.to_numeric(right.loc[common, "composite_score"], errors="coerce")
                valid = values_left.notna() & values_right.notna()
                if valid.sum() >= 2:
                    statistic, p_value = ttest_rel(
                        values_left[valid], values_right[valid]
                    )
                else:
                    statistic, p_value = np.nan, np.nan
                pairwise.append(
                    {
                        "dataset": dataset,
                        "model_a": left_model,
                        "model_b": right_model,
                        "paired_seeds": int(valid.sum()),
                        "mean_score_a": values_left[valid].mean(),
                        "mean_score_b": values_right[valid].mean(),
                        "paired_t_statistic": statistic,
                        "paired_t_p_value": p_value,
                        "note": (
                            "Undefined because one or more model scores were NaN"
                            if valid.sum() < 2
                            else "Exploratory; only three seeds"
                        ),
                    }
                )
    pd.DataFrame(pairwise).to_csv(base_output / "pairwise_statistics.csv", index=False)
    (base_output / "run_metadata.json").write_text(
        json.dumps(
            {
                "seeds": list(seeds),
                "max_rows": max_rows,
                "privacy_queries": attacks,
                "epochs": epochs,
                "batch_size": batch_size,
                "datasets": DATASETS,
                "selected_datasets": list(datasets),
                "models": list(models),
                "python": sys.version,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "note": (
                    "Results are sensitivity experiments. They must not replace "
                    "the primary paper tables unless their row and query settings match."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--attacks", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--output-name", default="reviewer_experiments")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS),
                        default=list(DATASETS))
    parser.add_argument("--models", nargs="+", choices=("copula", "ctgan", "tvae"),
                        default=["copula", "ctgan", "tvae"])
    args = parser.parse_args()

    results = run_experiments(
        tuple(args.seeds),
        args.max_rows,
        args.attacks,
        args.epochs,
        args.batch_size,
        args.output_name,
        tuple(args.datasets),
        tuple(args.models),
    )
    print(results.to_string(index=False))
    print(f"\nSaved reviewer experiment outputs under data/output/{args.output_name}")


if __name__ == "__main__":
    main()
