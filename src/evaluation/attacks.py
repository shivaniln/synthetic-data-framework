"""
evaluation/attacks.py — MIDST Framework

Privacy attack simulations. Every attack returns an AttackResult dataclass
so downstream scoring has a consistent schema to work with.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class AttackResult:
    """
    Unified output schema for every attack.
    Downstream scoring only reads this — never raw attack internals.
    """
    attack_name: str
    risk_score: float               # 0.0–1.0, higher = more privacy risk
    ci_lower: float                 # confidence interval lower bound
    ci_upper: float                 # confidence interval upper bound
    n_attacks_run: int
    passed_threshold: bool          # filled by selector, not here
    notes: str = ""


class PrivacyAttacks:
    """
    Runs three complementary privacy attacks:
      1. Singling-out  (Anonymeter) — can a single record be uniquely identified?
      2. Linkability   (Anonymeter) — can partial attributes re-link to an individual?
      3. CMLA          (custom)     — does synthetic data reveal membership leakage?

    Args:
        real:       training split of the real dataset
        syn:        synthetic dataset generated from `real`
        control:    held-out real data NOT used for training (Anonymeter baseline)
        n_attacks:  number of attack queries (capped to dataset size automatically)
    """

    def __init__(
        self,
        real: pd.DataFrame,
        syn: pd.DataFrame,
        control: pd.DataFrame,
        n_attacks: int = 500,
        random_seed: int = 42,
    ):
        self.real = real.reset_index(drop=True)
        self.syn = syn.reset_index(drop=True)
        self.control = control.reset_index(drop=True)
        self.random_seed = int(random_seed)
        # Cap to the smallest dataset to avoid Anonymeter size errors
        self.n_attacks = min(n_attacks, len(real), len(control), len(syn))
        logger.info("PrivacyAttacks initialised | n_attacks=%d", self.n_attacks)

    # ------------------------------------------------------------------
    # 1. Singling-out attack
    # ------------------------------------------------------------------

    def singling_out(self) -> AttackResult:
        """
        Tests whether an attacker can craft a query that uniquely identifies
        a real individual using only the synthetic dataset.
        """
        logger.info("Running Singling-Out attack ...")
        try:
            from anonymeter.evaluators import SinglingOutEvaluator
            evaluator = SinglingOutEvaluator(
                ori=self.real,
                syn=self.syn,
                control=self.control,
                n_attacks=self.n_attacks,
            )
            evaluator.evaluate(mode="univariate")
            risk = evaluator.risk()
            res = evaluator.results()

            return AttackResult(
                attack_name="SinglingOut",
                risk_score=float(risk.value),
                ci_lower=float(risk.ci[0]) if hasattr(risk, "ci") else 0.0,
                ci_upper=float(risk.ci[1]) if hasattr(risk, "ci") else 1.0,
                n_attacks_run=self.n_attacks,
                passed_threshold=False,  # filled by selector
                notes=f"n_success={getattr(res, 'n_success', 'N/A')}",
            )
        except Exception as exc:
            logger.error("Singling-Out attack failed: %s", exc)
            return self._failed_result("SinglingOut", str(exc))

    # ------------------------------------------------------------------
    # 2. Linkability attack
    # ------------------------------------------------------------------

    def linkability(self, n_aux_cols: Optional[int] = None) -> AttackResult:
        """
        Tests whether an attacker who knows a subset of a person's attributes
        can link them across the real and synthetic datasets.

        The column set is split into two disjoint halves.
        Passing ALL columns (as many implementations do) defeats the attack —
        the attacker already has the full record, so linkability is trivially 1.

        Args:
            n_aux_cols: how many columns to give the attacker.
                        Defaults to half of all columns.
        """
        logger.info("Running Linkability attack ...")
        try:
            from anonymeter.evaluators import LinkabilityEvaluator

            cols = list(self.real.columns)
            n = n_aux_cols or max(1, len(cols) // 2)

            # Two disjoint halves — attacker sees the first half,
            # the second half is what we're trying to protect
            aux_cols = [cols[:n], cols[n:]]

            evaluator = LinkabilityEvaluator(
                ori=self.real,
                syn=self.syn,
                control=self.control,
                aux_cols=aux_cols,
                n_attacks=self.n_attacks,
            )
            evaluator.evaluate(n_jobs=-1)
            risk = evaluator.risk()
            res = evaluator.results()

            return AttackResult(
                attack_name="Linkability",
                risk_score=float(risk.value),
                ci_lower=float(risk.ci[0]) if hasattr(risk, "ci") else 0.0,
                ci_upper=float(risk.ci[1]) if hasattr(risk, "ci") else 1.0,
                n_attacks_run=self.n_attacks,
                passed_threshold=False,
                notes=f"aux_cols={n}/{len(cols)} | n_success={getattr(res, 'n_success', 'N/A')}",
            )
        except Exception as exc:
            logger.error("Linkability attack failed: %s", exc)
            return self._failed_result("Linkability", str(exc))

    # ------------------------------------------------------------------
    # 3. CMLA — Cluster-assisted Membership Leakage Analysis (custom)
    # ------------------------------------------------------------------

    def cmla_leakage(
        self,
        n_clusters: int = 10,
        distance_percentile: float = 5.0,
    ) -> AttackResult:
        """
        Cluster-assisted nearest-record leakage attack.

        The leakage decision compares every synthetic record with all training
        records. The threshold is calibrated from held-out control records'
        nearest-training-record distances, so calibration and evaluation use
        the same distance. Clusters are retained only to report where flagged
        records occur; medoids are not used as the leakage decision rule.

        Args:
            n_clusters:           number of diagnostic training clusters
            distance_percentile:  control-distance percentile for the threshold
        """
        logger.info("Running CMLA attack ...")
        try:
            if len(self.real) == 0 or len(self.control) == 0 or len(self.syn) == 0:
                return self._failed_result("CMLA", "Empty input data.")

            columns = list(self.real.columns)
            numeric = self.real[columns].select_dtypes(include=[np.number]).columns.tolist()
            categorical = [column for column in columns if column not in numeric]
            transformers = []
            if numeric:
                transformers.append((
                    "numeric",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]),
                    numeric,
                ))
            if categorical:
                try:
                    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                except TypeError:
                    encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
                transformers.append((
                    "categorical",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", encoder),
                    ]),
                    categorical,
                ))
            preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)
            real_scaled = np.asarray(preprocessor.fit_transform(self.real[columns]), dtype=np.float64)
            syn_scaled = np.asarray(preprocessor.transform(self.syn[columns]), dtype=np.float64)
            control_scaled = np.asarray(preprocessor.transform(self.control[columns]), dtype=np.float64)

            train_distances = self._nearest_distances(control_scaled, real_scaled)
            synthetic_distances = self._nearest_distances(syn_scaled, real_scaled)
            threshold = float(np.percentile(train_distances, distance_percentile))
            tolerance = 1e-9
            control_flagged = train_distances <= threshold + tolerance
            synthetic_flagged = synthetic_distances <= threshold + tolerance
            control_rate = float(np.mean(control_flagged))
            raw_rate = float(np.mean(synthetic_flagged))
            residual = max(0.0, raw_rate - control_rate)
            normalised_risk = residual / max(1e-12, 1.0 - control_rate)

            # Clusters provide diagnostics only; the exact nearest-record search
            # above remains the leakage decision rule.
            k = min(n_clusters, max(1, len(real_scaled) - 1))
            kmeans = KMeans(n_clusters=k, random_state=self.random_seed, n_init="auto").fit(real_scaled)
            nearest_indices = self._nearest_indices(syn_scaled, real_scaled)
            flagged_clusters = kmeans.labels_[nearest_indices[synthetic_flagged]]
            cluster_counts = pd.Series(flagged_clusters).value_counts().sort_index().to_dict()

            logger.info(
                "CMLA | threshold=%.4f (p%.0f of control-train dists) | "
                "flagged=%d/%d (raw=%.3f, residual=%.3f, normalised=%.3f)",
                threshold, distance_percentile, int(synthetic_flagged.sum()),
                len(syn_scaled), raw_rate, residual, normalised_risk,
            )

            return AttackResult(
                attack_name="CMLA",
                risk_score=float(normalised_risk),
                ci_lower=0.0,
                ci_upper=1.0,
                n_attacks_run=len(syn_scaled),
                passed_threshold=False,
                notes=(
                    f"k={k} | threshold={threshold:.4f} "
                    f"(p{distance_percentile:.0f} control-train) | "
                    f"raw={raw_rate:.4f} | control={control_rate:.4f} | "
                    f"flagged={int(synthetic_flagged.sum())}/{len(syn_scaled)} | "
                    f"clusters={cluster_counts}"
                ),
            )

        except Exception as exc:
            logger.error("CMLA attack failed: %s", exc)
            return self._failed_result("CMLA", str(exc))

    @staticmethod
    def _nearest_distances(queries: np.ndarray, reference: np.ndarray, chunk: int = 500) -> np.ndarray:
        """Return each query's distance to its nearest reference row."""
        reference = np.asarray(reference, dtype=np.float64)
        reference_norm = np.sum(reference * reference, axis=1)
        result = np.empty(len(queries), dtype=np.float64)
        for start in range(0, len(queries), chunk):
            query = np.asarray(queries[start:start + chunk], dtype=np.float64)
            distances = (
                np.sum(query * query, axis=1)[:, None]
                - 2.0 * query @ reference.T
                + reference_norm[None, :]
            )
            result[start:start + len(query)] = np.sqrt(np.maximum(distances.min(axis=1), 0.0))
        return result

    @classmethod
    def _nearest_indices(cls, queries: np.ndarray, reference: np.ndarray, chunk: int = 500) -> np.ndarray:
        """Return each query's nearest reference-row index."""
        reference = np.asarray(reference, dtype=np.float64)
        reference_norm = np.sum(reference * reference, axis=1)
        result = np.empty(len(queries), dtype=np.int64)
        for start in range(0, len(queries), chunk):
            query = np.asarray(queries[start:start + chunk], dtype=np.float64)
            distances = (
                np.sum(query * query, axis=1)[:, None]
                - 2.0 * query @ reference.T
                + reference_norm[None, :]
            )
            result[start:start + len(query)] = np.argmin(distances, axis=1)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _failed_result(name: str, reason: str) -> AttackResult:
        """Return a max-risk result when an attack errors out — fail safe."""
        logger.warning("Attack '%s' failed — defaulting to risk=1.0. Reason: %s", name, reason)
        return AttackResult(
            attack_name=name,
            risk_score=1.0,
            ci_lower=1.0,
            ci_upper=1.0,
            n_attacks_run=0,
            passed_threshold=False,
            notes=f"FAILED: {reason}",
        )
