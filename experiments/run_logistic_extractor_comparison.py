"""Compare logistic baselines for handcrafted, deep and fusion features.

Run from the repository root with ``python experiments/run_logistic_extractor_comparison.py``.
Images are split once by lesion_id and the identical image IDs/partitions are
used for every extractor. Failed extractions are reported independently.
"""

from __future__ import annotations

import argparse
import json
import sys
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY_MAP = ROOT / "configs" / "ham10000_binary_label_map.json"
sys.path.insert(0, str(ROOT / "src"))

from federated_skin.config.paths import (  # noqa: E402
    ARTIFACTS_DIR, FEATURES_CACHE_PATH, IMAGES_DIR, METADATA_PATH, PROCESSED_DATA_DIR,
)
from federated_skin.data.feature_dataset_builder import FeatureDatasetBuilder  # noqa: E402
from federated_skin.data.metadata import load_metadata  # noqa: E402
from federated_skin.data.splits import (  # noqa: E402
    make_grouped_seed_pool_split, make_grouped_train_val_test_split,
)
from federated_skin.federation.logistic_baselines import run_logistic_baselines  # noqa: E402
from federated_skin.vision.extractors import (  # noqa: E402
    FusionExtractor, HandcraftedExtractor, ResNet18Extractor,
)


def build_fusion_from_component_caches(
    handcrafted_frame: pd.DataFrame,
    deep_frame: pd.DataFrame,
    metadata_path: Path,
    images_dir: Path,
    cache_base: Path,
    extractor: FusionExtractor,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate already extracted valid component caches; never re-read images."""
    hc_features = sorted((c for c in handcrafted_frame if c.startswith("f")), key=lambda c: int(c[1:]))
    deep_features = sorted((c for c in deep_frame if c.startswith("f")), key=lambda c: int(c[1:]))

    def valid_component(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        matrix = frame[columns].to_numpy(dtype=np.float64)
        valid = np.isfinite(matrix).all(axis=1) & ~np.isclose(matrix, 0.0).all(axis=1)
        return frame.loc[valid, ["image_id", "lesion_id", "dx", *columns]].copy()

    hc = valid_component(handcrafted_frame, hc_features)
    deep = valid_component(deep_frame, deep_features)
    deep = deep.rename(columns={column: f"f{len(hc_features) + index}" for index, column in enumerate(deep_features)})
    fused = hc.merge(deep, on=["image_id", "lesion_id", "dx"], how="inner", validate="one_to_one")
    fused = fused[["image_id", "lesion_id", "dx", *[f"f{i}" for i in range(len(hc_features) + len(deep_features))]]]

    all_metadata = load_metadata(metadata_path)[["image_id", "lesion_id", "dx"]]
    fused_ids = set(fused.image_id.astype(str))
    hc_ids = set(hc.image_id.astype(str))
    deep_ids = set(deep.image_id.astype(str))
    failures: list[dict[str, str]] = []
    for row in all_metadata.itertuples(index=False):
        image_id = str(row.image_id)
        if image_id in fused_ids:
            continue
        reasons = []
        if image_id not in hc_ids:
            reasons.append("handcrafted inválido, fallido o sin imagen")
        if image_id not in deep_ids:
            reasons.append("deep inválido, fallido o sin imagen")
        failures.append({"image_id": image_id, "lesion_id": row.lesion_id, "dx": row.dx,
                         "failure_type": "invalid_component", "reason": "; ".join(reasons)})

    builder = FeatureDatasetBuilder(metadata_path, images_dir, extractor=extractor)
    cache_path, manifest_path, failures_path = builder._cache_paths(cache_base)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fused.to_parquet(cache_path, index=False)
    manifest_path.write_text(json.dumps(builder._metadata_manifest(), indent=2, ensure_ascii=False), encoding="utf-8")
    failures_frame = pd.DataFrame(failures, columns=["image_id", "lesion_id", "dx", "failure_type", "reason"])
    failures_frame.to_csv(failures_path, index=False)
    return fused, failures_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractors", nargs="+", choices=["handcrafted", "deep", "fusion"],
                        default=["handcrafted", "deep", "fusion"])
    parser.add_argument("--seed-size", type=int, default=500)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--samples-per-client", type=int, default=8)
    parser.add_argument("--initial-epochs", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--task", choices=("binary", "multiclass"), default="binary",
                        help="La tarea principal es binaria; multiclase se conserva como extensión.")
    parser.add_argument("--binary-label-map", type=Path, default=DEFAULT_BINARY_MAP,
                        help="JSON configurable dx->clase; solo se aplica con --task binary.")
    args = parser.parse_args()
    required_extractors = {"handcrafted", "deep", "fusion"}
    if set(args.extractors) != required_extractors or len(args.extractors) != 3:
        parser.error("La comparación válida requiere exactamente handcrafted, deep y fusion.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    handcrafted = HandcraftedExtractor()
    deep = ResNet18Extractor()
    extractor_objects = {
        "handcrafted": handcrafted,
        "deep": deep,
        "fusion": FusionExtractor(handcrafted, deep),
    }
    datasets: dict[str, pd.DataFrame] = {}
    failure_counts: dict[str, dict[str, int]] = {}
    for name in ("handcrafted", "deep"):
        builder = FeatureDatasetBuilder(METADATA_PATH, IMAGES_DIR, extractor=extractor_objects[name])
        datasets[name] = builder.build_or_load(FEATURES_CACHE_PATH)
        failure_counts[name] = (
            builder.failures_.failure_type.value_counts().astype(int).to_dict()
            if not builder.failures_.empty else {}
        )
        total_failures = sum(failure_counts[name].values())
        print(f"{name}: {len(datasets[name])} muestras válidas, {total_failures} fallos registrados {failure_counts[name]}")

    fusion_frame, fusion_failures = build_fusion_from_component_caches(
        datasets["handcrafted"], datasets["deep"], METADATA_PATH, IMAGES_DIR,
        FEATURES_CACHE_PATH, extractor_objects["fusion"],
    )
    datasets["fusion"] = fusion_frame
    failure_counts["fusion"] = ({"invalid_component": len(fusion_failures)} if not fusion_failures.empty else {})
    print(f"fusion: {len(fusion_frame)} muestras válidas, {len(fusion_failures)} fallos de componentes")

    common_ids = set.intersection(*(set(df.image_id.astype(str)) for df in datasets.values()))
    for name, frame in datasets.items():
        ids = set(frame.image_id.astype(str))
        if ids & common_ids != common_ids:
            raise RuntimeError(f"El extractor {name} no conserva todos los image_id comunes.")
    if not common_ids:
        raise RuntimeError("No hay imágenes procesadas correctamente por todos los extractores solicitados.")
    common_reference = datasets[args.extractors[0]][datasets[args.extractors[0]].image_id.astype(str).isin(common_ids)]
    train, validation, test = make_grouped_train_val_test_split(
        common_reference, args.test_size, args.validation_size, args.random_state
    )
    seed, pool = make_grouped_seed_pool_split(train, args.seed_size, args.random_state)

    partition = pd.concat([
        seed[["image_id", "lesion_id", "dx"]].assign(partition="seed"),
        pool[["image_id", "lesion_id", "dx"]].assign(partition="pool"),
        validation[["image_id", "lesion_id", "dx"]].assign(partition="validation"),
        test[["image_id", "lesion_id", "dx"]].assign(partition="test"),
    ], ignore_index=True)
    partition_path = PROCESSED_DATA_DIR / "logistic_comparison_partitions.csv"
    partition.to_csv(partition_path, index=False)

    if args.task == "binary":
        map_config = json.loads(args.binary_label_map.read_text(encoding="utf-8"))
        label_mapping = map_config["mapping"]
        if set(label_mapping) != {"nv", "bkl", "vasc", "df", "mel", "bcc", "akiec"}:
            parser.error("El mapeo binario debe asignar exactamente las siete etiquetas HAM10000.")
        if set(label_mapping.values()) != {"0", "1"}:
            parser.error("El mapeo debe producir las clases textuales '0' y '1'.")
        if map_config.get("positive_label") != "1":
            parser.error("La etiqueta positiva debe ser '1' para reportar sensibilidad y ROC-AUC.")
    else:
        label_mapping = None
        map_config = None
    mapped_cohort = pd.Series(
        [label_mapping[str(dx)] for dx in common_reference.dx], index=common_reference.index
    ) if label_mapping else common_reference.dx.astype(str)
    report: dict[str, object] = {
        "protocol_version": 2,
        "task": args.task,
        "extractors": {},
        "common_image_count": len(common_ids),
        "failure_counts_by_extractor": failure_counts,
        "partition_file": str(partition_path.relative_to(ROOT)),
        "random_state": args.random_state,
        "label_mapping": map_config,
        "original_dx_counts_in_common_cohort": common_reference.dx.value_counts().sort_index().astype(int).to_dict(),
        "model_label_counts_in_common_cohort": mapped_cohort.value_counts().sort_index().astype(int).to_dict(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dataset": {"metadata_path": str(METADATA_PATH.relative_to(ROOT)),
                    "metadata_size_bytes": METADATA_PATH.stat().st_size,
                    "metadata_mtime_ns": METADATA_PATH.stat().st_mtime_ns,
                    "images_directory": str(IMAGES_DIR.relative_to(ROOT))},
        "software_versions": {},
        "partition_sizes": {"seed": len(seed), "pool": len(pool), "validation": len(validation), "test": len(test)},
        "federated_config": {"rounds": args.rounds, "clients_per_round": args.clients,
                             "samples_per_client": args.samples_per_client, "local_epochs": args.local_epochs,
                             "client_class_bias": 0.6, "server_lr": 0.3},
    }
    for package in ("numpy", "pandas", "scikit-learn", "torch", "torchvision", "scikit-image", "pyarrow"):
        try:
            report["software_versions"][package] = version(package)
        except PackageNotFoundError:
            report["software_versions"][package] = "missing"
    try:
        import cv2
        report["software_versions"]["opencv"] = cv2.__version__
    except ImportError:
        report["software_versions"]["opencv"] = "missing"
    history_frames = []
    for name in args.extractors:
        frame = datasets[name]
        frame = frame[frame.image_id.astype(str).isin(common_ids)].copy()
        by_part = {key: frame[frame.image_id.astype(str).isin(part.image_id.astype(str))]
                   for key, part in (("seed", seed), ("pool", pool), ("validation", validation), ("test", test))}
        result, history = run_logistic_baselines(
            by_part["seed"], by_part["pool"], by_part["validation"], by_part["test"],
            random_state=args.random_state, initial_epochs=args.initial_epochs,
            rounds=args.rounds, clients_per_round=args.clients,
            samples_per_client=args.samples_per_client, local_epochs=args.local_epochs,
            label_mapping=label_mapping,
        )
        report["extractors"][name] = {
            "dimension": len([column for column in frame if column.startswith("f")]),
            "extractor_config": extractor_objects[name].metadata(),
            "scenarios": result,
        }
        history.insert(0, "extractor", name)
        history_frames.append(history)
        print(f"{name}: {result['sample_counts']}\n  métricas test: {result['metrics']}")

    (ARTIFACTS_DIR / "logistic_extractor_comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    pd.concat(history_frames, ignore_index=True).to_csv(ARTIFACTS_DIR / "logistic_validation_history.csv", index=False)


if __name__ == "__main__":
    main()
