"""Run TSTR on existing matched audit outputs without changing main.py."""

from pathlib import Path
import pandas as pd

from src.evaluation.metrics import StatisticalMetrics


ROOT = Path(__file__).resolve().parent
SEED = 42


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=None, engine="python")


def split(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load(path).sample(frac=1, random_state=SEED).reset_index(drop=True)
    if len(data) > 32000:
        data = data.sample(n=32000, random_state=SEED).reset_index(drop=True)
    cut = len(data) // 2
    return data.iloc[:cut].reset_index(drop=True), data.iloc[cut:].reset_index(drop=True)


def main() -> None:
    jobs = [
        ("bank", ROOT / "data/input/bank-full.csv", "y", ["copula", "ctgan"]),
        ("adult", ROOT / "data/input/adult.csv", "income", ["tvae"]),
    ]
    rows = []
    engine = StatisticalMetrics()
    for dataset, real_path, target, models in jobs:
        train, _ = split(real_path)
        for model in models:
            syn_path = ROOT / f"data/output/{model}_best_synthetic.csv"
            if not syn_path.exists():
                continue
            syn = load(syn_path)
            if list(syn.columns) != list(train.columns):
                rows.append({"dataset": dataset, "model": model, "target": target, "status": "skipped: column mismatch"})
                continue
            syn = syn.iloc[: len(train)].reset_index(drop=True)
            result = engine.evaluate(train, syn, target_col=target)
            rows.append({
                "dataset": dataset,
                "model": model,
                "target": target,
                "status": "ok",
                "tstr_score": result.tstr_score,
                "trtr_baseline": result.tstr_baseline,
                "tstr_gap": result.tstr_gap,
            })
    out = pd.DataFrame(rows)
    out_dir = ROOT / "data/output/validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "tstr_validation.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
