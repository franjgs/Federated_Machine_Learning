import pandas as pd
import json
from pathlib import Path

from federated_skin.federation.centralized_classifiers import (
    CLASSIFIER_PARAMETERS,
    _client_sample_ids,
)


def test_sonune_classifier_parameters_match_table_2():
    assert CLASSIFIER_PARAMETERS["logistic_lbfgs"] == {
        "penalty": "l2", "solver": "lbfgs", "C": 1, "max_iter": 1000,
    }
    assert CLASSIFIER_PARAMETERS["svm_rbf"] == {
        "kernel": "rbf", "C": 1, "gamma": "scale", "probability": True,
    }


def test_reference_client_assignments_are_reproducible():
    pool = pd.DataFrame({
        "image_id": [f"img-{i}" for i in range(80)],
        "lesion_id": [f"lesion-{i}" for i in range(80)],
        "dx": ["nv", "mel", "bkl", "bcc"] * 20,
    })
    first_ids, first_assignments = _client_sample_ids(
        pool, random_state=42, rounds=3, clients=4, samples_per_client=3, class_bias=0.6,
    )
    second_ids, second_assignments = _client_sample_ids(
        pool, random_state=42, rounds=3, clients=4, samples_per_client=3, class_bias=0.6,
    )
    assert first_ids == second_ids
    assert first_assignments == second_assignments
    assert sum(len(row["image_ids"]) for row in first_assignments) == 36
    assert len(first_ids) <= 36


def test_versioned_reference_partitions_are_grouped_and_have_fixed_sizes():
    root = Path(__file__).resolve().parents[1]
    path = root / "docs/results/reference_experiment/logistic_comparison_partitions.csv"
    partitions = pd.read_csv(path, dtype={"image_id": str, "lesion_id": str})
    assert not partitions.image_id.duplicated().any()
    assert partitions.groupby("partition").size().to_dict() == {
        "pool": 6467, "seed": 486, "test": 1986, "validation": 989,
    }
    groups = [set(frame.lesion_id) for _, frame in partitions.groupby("partition")]
    for index, left in enumerate(groups):
        assert all(left.isdisjoint(right) for right in groups[index + 1:])


def test_reference_client_assignment_trace_matches_historical_selected_ids():
    root = Path(__file__).resolve().parents[1]
    partitions = pd.read_csv(
        root / "docs/results/reference_experiment/logistic_comparison_partitions.csv",
        dtype={"image_id": str, "lesion_id": str, "dx": str, "partition": str},
    )
    pool = partitions[partitions.partition == "pool"]
    selected_ids, assignments = _client_sample_ids(
        pool, random_state=42, rounds=10, clients=10, samples_per_client=8, class_bias=0.6,
    )
    historical = json.loads(
        (root / "docs/results/reference_experiment/logistic_extractor_comparison.json").read_text()
    )
    recorded_ids = set(historical["extractors"]["deep"]["scenarios"]["training_image_ids"]["federated_pool_unique"])
    assert selected_ids == recorded_ids

    expected_rows = [
        {"round": assignment["round"], "client_id": assignment["client_id"], "image_id": image_id}
        for assignment in assignments for image_id in assignment["image_ids"]
    ]
    saved = pd.read_csv(root / "docs/results/reference_experiment/client_assignments.csv").to_dict("records")
    assert saved == expected_rows
    assert len(saved) == 800
