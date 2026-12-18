"""Comparable logistic baselines for initial, centralized and federated training."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from federated_skin.data.splits import df_to_xy
from federated_skin.federation.aggregation.factory import build_feature_aggregator
from federated_skin.federation.clients import ClientSample, MobileFleetSimulator, PersistentMobileFleetSimulator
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


def _persistent_summary(seed_df: pd.DataFrame, pool_df: pd.DataFrame, calendar: list[dict[str, Any]],
                        feature_count: int) -> dict[str, Any]:
    """Offline-only diagnostics for the persistent participant calendar."""
    population_counts = pool_df.groupby("lesion_id", sort=False).size()
    frequency: dict[int, int] = {}
    for item in calendar:
        client_id = int(item["client_id"])
        frequency[client_id] = frequency.get(client_id, 0) + 1
    all_frequencies = {client_id: frequency.get(client_id, 0)
                       for client_id in range(pool_df.lesion_id.nunique())}
    selected_ids = sorted({str(image_id) for entry in calendar for image_id in entry["image_ids"]})
    selected = pool_df[pool_df.image_id.astype(str).isin(selected_ids)]
    label_counts = selected.dx.astype(str).value_counts().sort_index().astype(int).to_dict()
    used_sizes = population_counts[population_counts.index.astype(str).isin(
        {str(entry["lesion_id"]) for entry in calendar}
    )]
    updates = len(calendar)
    # Each client receives the global float64 coefficient/intercept and returns
    # a coefficient/intercept state. This is a payload-size estimate only.
    bytes_per_update = 2 * (feature_count + 1) * np.dtype(np.float64).itemsize
    return {
        "population_clients": int(pool_df.lesion_id.nunique()),
        "unique_participating_clients": len(frequency),
        "unique_participating_lesions": len(frequency),
        "unique_pool_images_used": len(selected_ids),
        "unique_training_lesions_including_seed": int(pd.concat([seed_df.lesion_id, selected.lesion_id]).nunique()),
        "unique_training_images_including_seed": int(seed_df.image_id.nunique() + len(selected_ids)),
        "unique_participating_images_per_client": {
            "min": int(used_sizes.min()), "median": float(used_sizes.median()),
            "mean": float(used_sizes.mean()), "max": int(used_sizes.max()),
        },
        "pool_images_per_client_population": {
            "min": int(population_counts.min()), "median": float(population_counts.median()),
            "mean": float(population_counts.mean()), "max": int(population_counts.max()),
        },
        "participation_frequency_rounds": {
            "min": min(all_frequencies.values()), "median": float(np.median(list(all_frequencies.values()))),
            "mean": float(np.mean(list(all_frequencies.values()))), "max": max(all_frequencies.values()),
            "frequency_histogram": pd.Series(list(all_frequencies.values())).value_counts().sort_index().astype(int).to_dict(),
        },
        "offline_label_distribution_unique_pool_images": label_counts,
        "federated_updates": updates,
        "estimated_communication_bytes_per_update_bidirectional": int(bytes_per_update),
        "estimated_communication_bytes_total": int(updates * bytes_per_update),
        "communication_estimate_assumptions": "float64 global coefficient/intercept downlink and returned state uplink; excludes protocol/transport overhead",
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
    client_mode: str = "transient",
    persistent_calendar: list[dict[str, Any]] | None = None,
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
    if client_mode not in {"transient", "persistent"}:
        raise ValueError("client_mode must be 'transient' or 'persistent'.")
    y_seed = apply_label_mapping(seed_df.dx.astype(str).to_numpy(), label_mapping)
    y_training = apply_label_mapping(pd.concat([seed_df.dx, pool_df.dx]).astype(str).to_numpy(), label_mapping)
    if set(y_seed) != set(y_training):
        raise ValueError("Seed no contiene todas las clases de train. Aumenta seed_size o cambia la partición agrupada.")

    initial_model = FederatedLinearModel(random_state=random_state)
    _fit(initial_model, seed_df, initial_epochs, label_mapping)

    global_model = FederatedLinearModel(random_state=random_state)
    _fit(global_model, seed_df, initial_epochs, label_mapping)
    aggregator = build_feature_aggregator("linear")
    fleet = MobileFleetSimulator(pool_df, random_state=random_state) if client_mode == "transient" else None
    if client_mode == "persistent":
        if persistent_calendar is None:
            persistent_calendar = PersistentMobileFleetSimulator(pool_df, random_state=random_state).generate_participation_calendar(
                rounds, clients_per_round
            )
        calendar_by_round: dict[int, list[dict[str, Any]]] = {}
        pool_positions = {str(image_id): index for index, image_id in enumerate(pool_df.image_id.astype(str))}
        for item in persistent_calendar:
            item_round = int(item["round"])
            image_ids = list(map(str, item["image_ids"]))
            if any(image_id not in pool_positions for image_id in image_ids):
                raise ValueError("Persistent calendar contains images outside the pool.")
            rows = pool_df.iloc[[pool_positions[image_id] for image_id in image_ids]]
            if rows.lesion_id.astype(str).nunique() != 1 or str(rows.lesion_id.iloc[0]) != str(item["lesion_id"]):
                raise ValueError("Persistent calendar breaks lesion-to-client identity.")
            calendar_by_round.setdefault(item_round, []).append({
                **item, "row_indices": [pool_positions[image_id] for image_id in image_ids]
            })
        if sorted(calendar_by_round) != list(range(1, rounds + 1)):
            raise ValueError("Persistent calendar must include every configured round.")
        for item_round, clients_in_round in calendar_by_round.items():
            client_ids = [int(item["client_id"]) for item in clients_in_round]
            if len(client_ids) != clients_per_round or len(set(client_ids)) != clients_per_round:
                raise ValueError(f"Round {item_round} must contain exactly {clients_per_round} unique clients.")
    used_ids: set[str] = set()
    history: list[dict[str, Any]] = []
    round_assignments: list[dict[str, Any]] = []
    for round_index in range(1, rounds + 1):
        if client_mode == "transient":
            clients = fleet.sample_clients_without_replacement(clients_per_round, samples_per_client, class_bias)
        else:
            clients = [ClientSample(int(item["client_id"]), item["row_indices"], str(item["lesion_id"]))
                       for item in calendar_by_round[round_index]]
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
            assignment = {"round": round_index, "client_id": int(client.client_id),
                          "image_ids": client_df.image_id.astype(str).tolist()}
            if client_mode == "persistent":
                assignment["lesion_id"] = str(client.lesion_id)
            round_assignments.append(assignment)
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
        "client_mode": client_mode,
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
    if client_mode == "persistent":
        results["persistent_participation"] = _persistent_summary(
            seed_df, pool_df, round_assignments, len(df_to_xy(seed_df)[0][0])
        )
        results["persistent_participation"]["calendar"] = [
            {"round": int(item["round"]), "client_id": int(item["client_id"]),
             "lesion_id": str(item["lesion_id"]), "image_ids": list(map(str, item["image_ids"]))}
            for item in round_assignments
        ]
    return results, pd.DataFrame(history)
