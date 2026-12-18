"""Centralized reference classifiers that are not federated by the linear aggregator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from federated_skin.data.splits import df_to_xy
from federated_skin.federation.clients import MobileFleetSimulator, PersistentMobileFleetSimulator
from federated_skin.reporting.metrics import apply_label_mapping, classification_metrics


CLASSIFIER_PARAMETERS = {
    "logistic_lbfgs": {"penalty": "l2", "solver": "lbfgs", "C": 1, "max_iter": 1000},
    "svm_rbf": {"kernel": "rbf", "C": 1, "gamma": "scale", "probability": True},
}


def _positive_probability(model: Any, X: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    return np.asarray(probabilities[:, classes.index("1")], dtype=float)


def _threshold_for_f1(y: np.ndarray, scores: np.ndarray) -> float:
    immediately_above = np.nextafter(scores, np.inf)
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores, immediately_above[immediately_above <= 1.0])))
    best_threshold, best_f1 = 0.5, -1.0
    from sklearn.metrics import f1_score
    for threshold in candidates:
        value = f1_score(y, np.where(scores >= threshold, "1", "0"), pos_label="1", zero_division=0)
        if value > best_f1:
            best_threshold, best_f1 = float(threshold), float(value)
    return best_threshold


def _metrics_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = np.where(scores >= threshold, "1", "0")
    return classification_metrics(y, predictions, scores=scores, labels=("0", "1"))


def _client_sample_ids(pool_df: pd.DataFrame, *, random_state: int, rounds: int,
                       clients: int, samples_per_client: int, class_bias: float,
                       client_mode: str = "transient",
                       persistent_calendar: list[dict[str, Any]] | None = None) -> tuple[set[str], list[dict[str, Any]]]:
    pool_df = pool_df.reset_index(drop=True)
    if client_mode == "persistent":
        calendar = persistent_calendar
        if calendar is None:
            calendar = PersistentMobileFleetSimulator(pool_df, random_state=random_state).generate_participation_calendar(
                rounds, clients
            )
        pool_ids = set(pool_df.image_id.astype(str))
        selected: set[str] = set()
        assignments: list[dict[str, Any]] = []
        for item in calendar:
            ids = list(map(str, item["image_ids"]))
            if not set(ids).issubset(pool_ids):
                raise ValueError("Persistent calendar contains images outside the pool.")
            rows = pool_df[pool_df.image_id.astype(str).isin(ids)]
            if rows.empty or rows.lesion_id.astype(str).nunique() != 1 or str(rows.lesion_id.iloc[0]) != str(item["lesion_id"]):
                raise ValueError("Persistent calendar breaks lesion-to-client identity.")
            selected.update(ids)
            assignments.append({"round": int(item["round"]), "client_id": int(item["client_id"]),
                                "lesion_id": str(item["lesion_id"]), "image_ids": ids})
        return selected, assignments
    if client_mode != "transient":
        raise ValueError("client_mode must be 'transient' or 'persistent'.")
    fleet = MobileFleetSimulator(pool_df, random_state=random_state)
    selected: set[str] = set()
    assignments: list[dict[str, Any]] = []
    for round_index in range(1, rounds + 1):
        clients_sampled = fleet.sample_clients_without_replacement(clients, samples_per_client, class_bias)
        for client in clients_sampled:
            ids = pool_df.iloc[client.row_indices].image_id.astype(str).tolist()
            selected.update(ids)
            assignments.append({"round": round_index, "client_id": int(client.client_id), "image_ids": ids})
    return selected, assignments


def run_centralized_classifier_baselines(
    classifier: str,
    seed_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    label_mapping: dict[str, str],
    random_state: int = 42,
    rounds: int = 10,
    clients: int = 10,
    samples_per_client: int = 8,
    class_bias: float = 0.6,
    client_mode: str = "transient",
    persistent_calendar: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate seed-only, federated-sample-equivalent, and all-training cohorts.

    These estimators are centralized references. They are never passed to the
    current federated linear aggregator.
    """
    if classifier not in CLASSIFIER_PARAMETERS:
        raise ValueError(f"Clasificador centralizado no soportado: {classifier}")
    selected_ids, assignments = _client_sample_ids(
        pool_df, random_state=random_state, rounds=rounds, clients=clients,
        samples_per_client=samples_per_client, class_bias=class_bias,
        client_mode=client_mode, persistent_calendar=persistent_calendar,
    )
    same_train = pd.concat([seed_df, pool_df[pool_df.image_id.astype(str).isin(selected_ids)]], ignore_index=True)
    all_train = pd.concat([seed_df, pool_df], ignore_index=True)
    cohorts = {
        "initial_seed_only": seed_df,
        "centralized_same_samples_as_federated": same_train,
        "centralized_all_training_data": all_train,
    }
    X_seed, _ = df_to_xy(seed_df)
    scaler = StandardScaler().fit(X_seed)
    results: dict[str, Any] = {}
    for scenario, train_df in cohorts.items():
        X_train, y_train = df_to_xy(train_df)
        y_train = apply_label_mapping(y_train, label_mapping)
        X_val, y_val = df_to_xy(validation_df)
        y_val = apply_label_mapping(y_val, label_mapping)
        X_test, y_test = df_to_xy(test_df)
        y_test = apply_label_mapping(y_test, label_mapping)
        model = (LogisticRegression(**CLASSIFIER_PARAMETERS[classifier], random_state=random_state)
                 if classifier == "logistic_lbfgs" else
                 SVC(**CLASSIFIER_PARAMETERS[classifier], random_state=random_state))
        model.fit(scaler.transform(X_train), y_train)
        val_scores = _positive_probability(model, scaler.transform(X_val))
        tuned_threshold = _threshold_for_f1(y_val, val_scores)
        test_scores = _positive_probability(model, scaler.transform(X_test))
        results[scenario] = {
            "sample_count": len(train_df),
            "training_image_ids": sorted(train_df.image_id.astype(str)),
            "threshold_fixed_0_5": _metrics_at_threshold(y_test, test_scores, 0.5),
            "threshold_optimized_on_validation_f1": {
                "threshold": tuned_threshold,
                "validation_objective": "binary_f1",
                "metrics": _metrics_at_threshold(y_test, test_scores, tuned_threshold),
            },
            "normalization": {"fit_partition": "hospital_seed", "mean": scaler.mean_.tolist(),
                              "scale": scaler.scale_.tolist()},
        }
    return {
        "classifier": classifier,
        "client_mode": client_mode,
        "parameters": CLASSIFIER_PARAMETERS[classifier],
        "federated_status": "centralized_reference_only; no federated aggregation",
        "round_assignments": assignments,
        "scenarios": results,
    }
