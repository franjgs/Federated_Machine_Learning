from pathlib import Path

import numpy as np
import pandas as pd
from federated_skin.data.feature_dataset_builder import FeatureDatasetBuilder
from federated_skin.data.splits import make_grouped_train_val_test_split
from federated_skin.vision.extractors import FeatureExtractor, FusionExtractor
from federated_skin.models.feature_models.linear_model import FederatedLinearModel
from federated_skin.models.feature_models.mlp_model import FederatedMLPModel
from federated_skin.reporting.metrics import apply_label_mapping, classification_metrics


class FixedExtractor(FeatureExtractor):
    def __init__(self, name: str, values: list[float], fail_on: str | None = None):
        self.name = name
        self.values = np.asarray(values, dtype=float)
        self.fail_on = fail_on

    @property
    def feature_names(self):
        return tuple(f"{self.name}_{i}" for i in range(len(self.values)))

    def extract(self, image_path: Path) -> np.ndarray:
        if image_path.stem == self.fail_on:
            raise RuntimeError("synthetic extraction failure")
        return self.values.copy()


def test_fusion_concatenates_and_preserves_feature_order():
    left = FixedExtractor("hand", [1, 2])
    right = FixedExtractor("deep", [3, 4, 5])
    fused = FusionExtractor(left, right)
    assert fused.feature_dim == 5
    assert fused.extract(Path("img.jpg")).tolist() == [1, 2, 3, 4, 5]
    assert fused.feature_names == ("handcrafted_hand_0", "handcrafted_hand_1", "deep_0", "deep_1", "deep_2")


def test_fusion_rejects_invalid_handcrafted_component_even_when_deep_is_valid():
    fused = FusionExtractor(FixedExtractor("hand", [0, 0]), FixedExtractor("deep", [3, 4]))
    try:
        fused.extract(Path("img.jpg"))
    except ValueError as exc:
        assert "handcrafted" in str(exc)
    else:
        raise AssertionError("Fusion no debe admitir una parte handcrafted nula")


def test_binary_label_mapping_preserves_original_labels_and_reports_requested_metrics():
    original = np.asarray(["nv", "mel", "bkl", "bcc"])
    mapping = {"nv": "0", "bkl": "0", "vasc": "0", "df": "0",
               "mel": "1", "bcc": "1", "akiec": "1"}
    mapped = apply_label_mapping(original, mapping)
    assert original.tolist() == ["nv", "mel", "bkl", "bcc"]
    assert mapped.tolist() == ["0", "1", "0", "1"]
    assert apply_label_mapping(["nv", "bkl"], mapping).tolist() == ["0", "0"]
    result = classification_metrics(
        ["0", "1", "0", "1"], ["0", "1", "1", "1"],
        scores=np.asarray([-1.0, 1.0, 0.3, 0.8]), labels=["0", "1"],
    )
    assert {"balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "auc_roc", "confusion_matrix"} <= set(result)


def test_grouped_split_keeps_lesions_disjoint():
    df = pd.DataFrame({
        "image_id": [f"i{i}" for i in range(120)],
        "lesion_id": [f"l{i // 2}" for i in range(120)],
        "dx": ["a" if i % 2 else "b" for i in range(120)],
    })
    train, validation, test = make_grouped_train_val_test_split(df, 0.2, 0.2, 7)
    groups = [set(part.lesion_id) for part in (train, validation, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert set(pd.concat([train, validation, test]).image_id) == set(df.image_id)


def test_builder_retains_lesion_id_and_registers_failed_extraction(tmp_path):
    metadata = tmp_path / "metadata.csv"
    images = tmp_path / "images"
    images.mkdir()
    pd.DataFrame({
        "image_id": ["ok", "bad", "absent"],
        "lesion_id": ["lesion-1", "lesion-2", "lesion-3"],
        "dx": ["a", "b", "a"],
    }).to_csv(metadata, index=False)
    for image_id in ("ok", "bad"):
        (images / f"{image_id}.jpg").touch()
    builder = FeatureDatasetBuilder(metadata, images, extractor=FixedExtractor("fake", [2, 4], fail_on="bad"))
    result = builder.build_dataset()
    assert result[["image_id", "lesion_id", "dx"]].to_dict("records") == [
        {"image_id": "ok", "lesion_id": "lesion-1", "dx": "a"}
    ]
    failures = builder.failures_.set_index("image_id")
    bad = failures.loc["bad"]
    assert bad.failure_type == "extraction_error"
    assert "synthetic extraction failure" in bad.reason
    absent = failures.loc["absent"]
    assert absent.failure_type == "missing_image"


def test_existing_linear_classifier_accepts_handcrafted_deep_and_fusion_dimensions():
    rng = np.random.default_rng(42)
    y = np.asarray(["benign", "malignant"] * 8)
    for dimension in (11, 512, 523):
        X = rng.normal(size=(len(y), dimension))
        model = FederatedLinearModel(random_state=42)
        model.fit_initial(X, y, initial_epochs=1)
        assert model.predict(X).shape == y.shape
        assert model.get_state()["coef_"].shape[1] == dimension


def test_existing_mlp_classifier_accepts_all_representation_dimensions():
    rng = np.random.default_rng(23)
    y = np.asarray(["benign", "malignant"] * 8)
    for dimension in (11, 512, 523):
        X = rng.normal(size=(len(y), dimension))
        model = FederatedMLPModel(random_state=23, hidden_layer_sizes=(4,))
        model.fit_initial(X, y, initial_epochs=1)
        assert model.predict(X).shape == y.shape
        assert model.model.coefs_[0].shape[0] == dimension


def test_ham_group_split_refuses_missing_lesion_id():
    frame = pd.DataFrame({"image_id": ["a", "b"], "dx": ["x", "y"]})
    try:
        make_grouped_train_val_test_split(frame)
    except ValueError as exc:
        assert "lesion_id" in str(exc)
    else:
        raise AssertionError("La división HAM debe exigir lesion_id")
