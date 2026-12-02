"""Validate the existing CMLA and Anonymeter attacks without changing them."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.evaluation.attacks import PrivacyAttacks
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "input" / "bank-full.csv"
OUTPUT = ROOT / "data" / "output" / "validation"
SEED = 42
N_ATTACKS = 1000
NOISE_LEVELS = (0.01, 0.05, 0.10, 0.25)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=None, engine="python")


def make_train_control() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = read_csv(INPUT).sample(frac=1, random_state=SEED).reset_index(drop=True)
    data = data.iloc[:32000].reset_index(drop=True)
    split = len(data) // 2
    return data.iloc[:split].reset_index(drop=True), data.iloc[split:].reset_index(drop=True)


def perturbed_copy(train: pd.DataFrame, noise: float) -> pd.DataFrame:
    result = train.copy()
    numeric = result.select_dtypes(include=[np.number]).columns
    rng = np.random.default_rng(SEED + int(noise * 1000))
    for column in numeric:
        values = train[column].astype(float).to_numpy()
        scale = float(np.nanstd(values)) or 1.0
        result[column] = values + rng.normal(0.0, noise * scale, size=len(values))
    return result


def run_attacks(name: str, synthetic: pd.DataFrame, train: pd.DataFrame, control: pd.DataFrame) -> dict:
    np.random.seed(SEED)
    attacker = PrivacyAttacks(real=train, syn=synthetic, control=control, n_attacks=N_ATTACKS)
    cmla = attacker.cmla_leakage()
    np.random.seed(SEED)
    singling = attacker.singling_out()
    np.random.seed(SEED)
    linkability = attacker.linkability()
    distances = parse_cmla_notes(cmla.notes)
    diagnostics = cmla_distance_diagnostics(train, synthetic)
    return {
        "test_set": name,
        "rows": len(synthetic),
        "cmla_flagged_rows": distances["flagged_rows"],
        "cmla_threshold": distances["threshold"],
        "cmla_min_distance": diagnostics["min_distance"],
        "cmla_median_distance": diagnostics["median_distance"],
        "cmla_risk": cmla.risk_score,
        "singling_out_risk": singling.risk_score,
        "singling_out_ci": f"[{singling.ci_lower:.6f}, {singling.ci_upper:.6f}]",
        "linkability_risk": linkability.risk_score,
        "linkability_ci": f"[{linkability.ci_lower:.6f}, {linkability.ci_upper:.6f}]",
        "cmla_notes": cmla.notes,
    }


def cmla_distance_diagnostics(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict:
    """Reproduce only CMLA's distance diagnostics for reporting, not scoring."""
    real_num = real.select_dtypes(include=[np.number]).copy()
    syn_num = synthetic[real_num.columns].copy()
    scaler = StandardScaler()
    real_scaled = scaler.fit_transform(real_num.fillna(0))
    syn_scaled = scaler.transform(syn_num.fillna(0))
    k = min(10, len(real_scaled) - 1)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto").fit(real_scaled)
    medoids = []
    for cluster_id in range(k):
        cluster_pts = real_scaled[kmeans.labels_ == cluster_id]
        if len(cluster_pts):
            centroid = cluster_pts.mean(axis=0).reshape(1, -1)
            closest_idx, _ = pairwise_distances_argmin_min(centroid, cluster_pts)
            medoids.append(cluster_pts[closest_idx[0]])
    _, distances = pairwise_distances_argmin_min(syn_scaled, np.asarray(medoids))
    return {"min_distance": float(np.min(distances)), "median_distance": float(np.median(distances))}


def parse_cmla_notes(notes: str) -> dict:
    # Existing CMLA exposes the threshold and count in its notes.
    if "threshold=" not in notes or "leaking=" not in notes:
        return {"threshold": None, "flagged_rows": None}
    threshold = float(notes.split("threshold=")[1].split()[0])
    leaking = notes.split("leaking=")[1].split("/")[0]
    return {"threshold": threshold, "flagged_rows": int(leaking)}


def main() -> None:
    train, control = make_train_control()
    tests = {
        "exact_copy": train.copy(),
        "negative_control": control.copy(),
        **{f"perturbed_{noise:g}": perturbed_copy(train, noise) for noise in NOISE_LEVELS},
    }

    for model in ("copula", "ctgan", "tvae"):
        path = ROOT / "data" / "output" / f"{model}_best_synthetic.csv"
        if path.exists():
            generated = read_csv(path)
            if list(generated.columns) == list(train.columns):
                tests[f"generator_{model}"] = generated.iloc[: len(train)].reset_index(drop=True)
            else:
                print(f"Skipping generator_{model}: columns do not match bank-full.csv")

    rows = [run_attacks(name, frame, train, control) for name, frame in tests.items()]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "cmla_validation.csv", index=False)
    (OUTPUT / "cmla_validation.json").write_text(
        json.dumps(
            {
                "decision_rule": "CMLA is usable only if exact-copy detection is >= 0.50 and risk decreases as noise increases.",
                "seed": SEED,
                "n_attacks": N_ATTACKS,
                "noise_levels": list(NOISE_LEVELS),
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
