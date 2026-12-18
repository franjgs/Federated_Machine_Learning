"""Comparable logistic baselines for initial, centralized and federated training."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from federated_skin.data.splits import df_to_xy
from federated_skin.federation.aggregation.factory import build_feature_aggregator
from federated_skin.federation.clients import MobileFleetSimulator
from federated_skin.models.feature_models.linear_model import FederatedLinearModel
from federated_skin.reporting.metrics import apply_label_mapping, classification_metrics
from sklearn.metrics import f1_score


def _fit(
    model: FederatedLinearModel,
    frame: pd.DataFrame,
    epochs: int,
    mapping: dict[str, str] | None,
    *,
    scaler=None,
) -> None:
    X, y = df_to_xy(frame)
    model.fit_initial(X, apply_label_mapping(y, mapping), initial_epochs=epochs, scaler=scaler)


def _evaluate(model: FederatedLinearModel, frame: pd.DataFrame, mapping: dict[str, str] | None) -> dict[str, Any]:
    X, y = df_to_xy(frame)
    y = apply_label_mapping(y, mapping)
    prediction = model.predict(X)
    scores = model.decision_scores(X)
    return classification_metrics(y, prediction, scores=scores, labels=model.label_encoder.classes_)


def _threshold_results(model: FederatedLinearModel, validation_df: pd.DataFrame,
                       test_df: pd.DataFrame, mapping: dict[str, str] | None) -> dict[str, Any]:
    X_val, y_val = df_to_xy(validation_df)
    X_test, y_test = df_to_xy(test_df)
    y_val = apply_label_mapping(y_val, mapping)
    y_test = apply_label_mapping(y_test, mapping)
    val_decisions = model.decision_scores(X_val)
    val_scores = expit(val_decisions)
    immediately_above = np.nextafter(val_scores, np.inf)
    candidates = np.unique(np.concatenate(
        ([0.0, 0.5, 1.0], val_scores, immediately_above[immediately_above <= 1.0])
    ))
    threshold = max(candidates, key=lambda value: f1_score(
        y_val, np.where(val_scores >= value, "1", "0"), pos_label="1", zero_division=0
    ))
    test_decisions = model.decision_scores(X_test)
    test_scores = expit(test_decisions)
    return {
        "threshold_fixed_0_5": classification_metrics(
            y_test, np.where(test_scores >= 0.5, "1", "0"), test_decisions, labels=("0", "1")),
        "threshold_optimized_on_validation_f1": {
            "threshold": float(threshold), "validation_objective": "binary_f1",
            "metrics": classification_metrics(
                y_test, np.where(test_scores >= threshold, "1", "0"), test_decisions, labels=("0", "1")),
        },
    }


def run_logistic_baselines(
    seed_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    random_state: int = 42,
    initial_epochs: int = 20,
    rounds: int = 10,
    clients_per_round: int = 10,
    samples_per_client: int = 8,
    local_epochs: int = 1,
    class_bias: float = 0.6,
    server_lr: float = 0.3,
    label_mapping: dict[str, str] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run four scenarios over fixed group-disjoint data partitions.

    The centralized comparable scenario uses exactly the unique training
    images seen by federated clients plus the same hospital seed. Test is
    evaluated only after training and is never used for selection.
    """
    seed_df = seed_df.reset_index(drop=True)
    pool_df = pool_df.reset_index(drop=True)
    validation_df = validation_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    if not seed_df.empty and set(seed_df.lesion_id) & set(pool_df.lesion_id):
        raise ValueError("Seed y pool comparten lesion_id.")
    for frame in (seed_df, pool_df, validation_df, test_df):
        if "lesion_id" not in frame:
            raise ValueError("Los experimentos HAM10000 requieren lesion_id.")
    y_seed = apply_label_mapping(seed_df.dx.astype(str).to_numpy(), label_mapping)
    y_training = apply_label_mapping(pd.concat([seed_df.dx, pool_df.dx]).astype(str).to_numpy(), label_mapping)
    if set(y_seed) != set(y_training):
        raise ValueError("Seed no contiene todas las clases de train. Aumenta seed_size o cambia la partición agrupada.")

    initial_model = FederatedLinearModel(random_state=random_state)
    _fit(initial_model, seed_df, initial_epochs, label_mapping)

    global_model = FederatedLinearModel(random_state=random_state)
    _fit(global_model, seed_df, initial_epochs, label_mapping)
    aggregator = build_feature_aggregator("linear")
    fleet = MobileFleetSimulator(pool_df, random_state=random_state)
    used_ids: set[str] = set()
    history: list[dict[str, Any]] = []
    round_assignments: list[dict[str, Any]] = []
    for round_index in range(1, rounds + 1):
        clients = fleet.sample_clients_without_replacement(clients_per_round, samples_per_client, class_bias)
        client_states = []
        for client in clients:
            client_df = pool_df.iloc[client.row_indices]
            if client_df.empty:
                continue
            X, y = df_to_xy(client_df)
            y = apply_label_mapping(y, label_mapping)
            np.random.seed(random_state + round_index + client.client_id)
            client_states.append(global_model.client_update(X, y, local_epochs=local_epochs))
            used_ids.update(client_df.image_id.astype(str))
            round_assignments.append({"round": round_index, "client_id": int(client.client_id),
                                      "image_ids": client_df.image_id.astype(str).tolist()})
        aggregator(global_model=global_model, client_states=client_states, server_lr=server_lr)
        # Validation is diagnostic only here; the configured number of rounds is fixed.
        val_metrics = _evaluate(global_model, validation_df, label_mapping) if not validation_df.empty else {}
        history.append({"round": round_index, "validation_balanced_accuracy": val_metrics.get("balanced_accuracy"),
                        "clients": len(client_states), "unique_pool_images_seen": len(used_ids),
                        "optimizer_t": float(global_model.model.t_)})

    same_sample_train = pd.concat([seed_df, pool_df[pool_df.image_id.astype(str).isin(used_ids)]], ignore_index=True)
    all_train = pd.concat([seed_df, pool_df], ignore_index=True)
    centralized_same = FederatedLinearModel(random_state=random_state)
    # Apply the same train-only normalization state as the hospital seed/clients.
    # This keeps the representation coordinate system fixed across all scenarios.
    _fit(centralized_same, same_sample_train, initial_epochs, label_mapping, scaler=initial_model.scaler)
    centralized_all = FederatedLinearModel(random_state=random_state)
    _fit(centralized_all, all_train, initial_epochs, label_mapping, scaler=initial_model.scaler)

    models = {
        "initial_seed_only": initial_model,
        "federated": global_model,
        "centralized_same_samples_as_federated": centralized_same,
        "centralized_all_training_data": centralized_all,
    }
    results: dict[str, Any] = {
        "training_image_ids": {
            "seed": sorted(seed_df.image_id.astype(str)),
            "federated_pool_unique": sorted(used_ids),
            "centralized_same_samples": sorted(same_sample_train.image_id.astype(str)),
            "centralized_all_training": sorted(all_train.image_id.astype(str)),
        },
        "round_assignments": round_assignments,
        "sample_counts": {name: len(frame) for name, frame in {
            "seed": seed_df, "pool": pool_df, "validation": validation_df,
            "test": test_df, "centralized_same": same_sample_train, "centralized_all": all_train,
        }.items()},
        "metrics": {name: _evaluate(model, test_df, label_mapping) for name, model in models.items()},
        "threshold_metrics": ({name: _threshold_results(model, validation_df, test_df, label_mapping)
                               for name, model in models.items()} if label_mapping is not None else {}),
        "optimizer": {"federated_t": float(global_model.model.t_),
                      "federated_learning_rate": global_model.model.learning_rate,
                      "federated_alpha": global_model.model.alpha},
        "classifier": {"type": "SGDClassifier", "parameters": global_model.model.get_params(deep=False),
                       "initial_epochs": initial_epochs, "local_epochs": local_epochs},
        "normalization": {
            name: {"mean": model.scaler.mean_.tolist(), "scale": model.scaler.scale_.tolist()}
            for name, model in models.items()
        },
        "label_mapping": label_mapping,
    }
    return results, pd.DataFrame(history)
