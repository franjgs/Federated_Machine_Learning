import json

import pandas as pd

from federated_skin.federation.clients import MobileFleetSimulator, PersistentMobileFleetSimulator
from federated_skin.federation.logistic_baselines import run_logistic_baselines


def _pool():
    rows = []
    for lesion_index in range(24):
        lesion = f"lesion-{lesion_index:02d}"
        label = "nv" if lesion_index % 2 == 0 else "mel"
        for image_index in range(1 + lesion_index % 3):
            rows.append({"image_id": f"{lesion}-image-{image_index}", "lesion_id": lesion, "dx": label,
                         "f0": float(lesion_index), "f1": float(image_index)})
    return pd.DataFrame(rows)


def test_persistent_client_owns_all_images_of_exactly_one_lesion():
    pool = _pool()
    fleet = PersistentMobileFleetSimulator(pool, random_state=17)
    calendar = fleet.generate_participation_calendar(rounds=4, clients_per_round=8)
    for entry in calendar:
        expected = set(pool.loc[pool.lesion_id == entry["lesion_id"], "image_id"])
        assert set(entry["image_ids"]) == expected
        assert fleet.client_to_lesion_id[entry["client_id"]] == entry["lesion_id"]
    assert len(set(fleet.lesion_to_client_id.values())) == pool.lesion_id.nunique()
    for _, round_entries in pd.DataFrame(calendar).groupby("round"):
        assigned_images = [image_id for ids in round_entries.image_ids for image_id in ids]
        assert len(assigned_images) == len(set(assigned_images))


def test_persistent_identity_is_stable_and_nodes_can_return():
    fleet = PersistentMobileFleetSimulator(_pool(), random_state=42)
    calendar = fleet.generate_participation_calendar(rounds=6, clients_per_round=18)
    by_client = {}
    by_lesion = {}
    round_counts = {}
    for entry in calendar:
        by_client.setdefault(entry["client_id"], set()).add(entry["lesion_id"])
        by_lesion.setdefault(entry["lesion_id"], set()).add(entry["client_id"])
        round_counts[entry["client_id"]] = round_counts.get(entry["client_id"], 0) + 1
    assert all(len(lesions) == 1 for lesions in by_client.values())
    assert all(len(client_ids) == 1 for client_ids in by_lesion.values())
    assert max(round_counts.values()) > 1


def test_participant_selection_does_not_read_labels():
    pool = _pool()
    relabeled = pool.copy()
    relabeled["dx"] = ["bcc" if label == "nv" else "akiec" for label in relabeled.dx]
    first = PersistentMobileFleetSimulator(pool.drop(columns="dx"), random_state=23)
    second = PersistentMobileFleetSimulator(relabeled.drop(columns="dx"), random_state=23)
    assert first.generate_participation_calendar(5, 12) == second.generate_participation_calendar(5, 12)


def test_persistent_calendar_is_reproducible():
    pool = _pool()
    first = PersistentMobileFleetSimulator(pool, random_state=51).generate_participation_calendar(5, 10)
    second = PersistentMobileFleetSimulator(pool, random_state=51).generate_participation_calendar(5, 10)
    assert first == second


def test_versioned_partitions_have_no_image_or_lesion_overlap():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    partitions = pd.read_csv(
        root / "docs/results/reference_experiment/logistic_comparison_partitions.csv",
        dtype={"image_id": str, "lesion_id": str, "partition": str},
    )
    assert not partitions.image_id.duplicated().any()
    frames = [frame for _, frame in partitions.groupby("partition")]
    for index, frame in enumerate(frames):
        assert all(set(frame.image_id).isdisjoint(other.image_id) for other in frames[index + 1:])
        assert all(set(frame.lesion_id).isdisjoint(other.lesion_id) for other in frames[index + 1:])


def test_transient_simulator_keeps_legacy_sampling_behavior():
    pool = _pool()
    first = MobileFleetSimulator(pool, random_state=5).sample_clients_without_replacement(4, 3, 0.6)
    second = MobileFleetSimulator(pool, random_state=5).sample_clients_without_replacement(4, 3, 0.6)
    assert [(client.client_id, client.row_indices) for client in first] == [
        (client.client_id, client.row_indices) for client in second
    ]
    assert all(client.lesion_id is None for client in first)


def test_persistent_centralized_equivalent_uses_exact_federated_union():
    data = _pool()
    seed = pd.DataFrame([
        {"image_id": "seed-0", "lesion_id": "seed-a", "dx": "nv", "f0": 0.0, "f1": 0.0},
        {"image_id": "seed-1", "lesion_id": "seed-b", "dx": "mel", "f0": 1.0, "f1": 1.0},
    ])
    # Keep both classes in all offline evaluation partitions.
    validation = data.iloc[:8].copy()
    test = data.iloc[8:16].copy()
    calendar = PersistentMobileFleetSimulator(data, random_state=13).generate_participation_calendar(3, 6)
    results, _ = run_logistic_baselines(
        seed, data, validation, test, random_state=42, initial_epochs=2, rounds=3,
        clients_per_round=6, local_epochs=1, label_mapping={"nv": "0", "mel": "1"},
        client_mode="persistent", persistent_calendar=calendar,
    )
    selected = {image_id for entry in calendar for image_id in entry["image_ids"]}
    expected_centralized_ids = set(seed.image_id.astype(str)) | selected
    recorded_federated = set(results["training_image_ids"]["federated_pool_unique"])
    recorded_centralized = set(results["training_image_ids"]["centralized_same_samples"])
    assert recorded_federated == selected
    assert recorded_centralized == expected_centralized_ids
    assert results["persistent_participation"]["federated_updates"] == 18
    assert json.loads(json.dumps(results["persistent_participation"]))["unique_pool_images_used"] == len(selected)
