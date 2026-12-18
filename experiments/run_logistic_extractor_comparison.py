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
from federated_skin.federation.logistic_baselines import run_logistic_baselines  # noqa: E402
from federated_skin.federation.centralized_classifiers import run_centralized_classifier_baselines  # noqa: E402
from federated_skin.federation.clients import PersistentMobileFleetSimulator  # noqa: E402
from federated_skin.vision.extractors import (  # noqa: E402
    DenseNet201Extractor, FusionExtractor, HandcraftedExtractor, ResNet18Extractor,
)

REFERENCE_PARTITIONS = ROOT / "docs" / "results" / "reference_experiment" / "logistic_comparison_partitions.csv"


def build_fusion_from_component_caches(
    handcrafted_frame: pd.DataFrame,
    deep_frame: pd.DataFrame,
    metadata_path: Path,
    images_dir: Path,
    cache_base: Path,
    extractor: FusionExtractor,
    image_ids: set[str] | None = None,
    persist: bool = True,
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
    if image_ids is not None:
        all_metadata = all_metadata[all_metadata.image_id.astype(str).isin(image_ids)]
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
    if persist:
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
    parser.add_argument("--backbone", choices=("resnet18", "densenet201"), default="resnet18")
    parser.add_argument("--preprocessing", choices=("torchvision", "sonune"), default="torchvision",
                        help="Transformación nativa del peso o resize directo 224x224 + normalización ImageNet.")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto",
                        help="Dispositivo de extracción; use mps para fijar Apple Metal explícitamente.")
    parser.add_argument("--classifier", choices=("logistic_sgd", "logistic_lbfgs", "svm_rbf"),
                        default="logistic_sgd")
    parser.add_argument("--client-mode", choices=("transient", "persistent"), default="transient",
                        help="Transientes conservan el muestreo histórico; persistent asigna un nodo por lesion_id.")
    parser.add_argument("--partition-file", type=Path, default=REFERENCE_PARTITIONS,
                        help="Particiones fijas del experimento de referencia.")
    parser.add_argument("--max-images-per-partition", type=int, default=None,
                        help="Subconjunto de validación; selecciona lesiones completas por partición.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--progress-every-batches", type=int, default=10,
                        help="Emite avance de extracción cada N lotes; 0 desactiva los mensajes.")
    parser.add_argument("--seed-size", type=int, default=500,
                        help="Compatibilidad con comandos previos; las particiones versionadas prevalecen.")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Compatibilidad con comandos previos; las particiones versionadas prevalecen.")
    parser.add_argument("--validation-size", type=float, default=0.1,
                        help="Compatibilidad con comandos previos; las particiones versionadas prevalecen.")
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
    if args.classifier != "logistic_sgd" and args.task != "binary":
        parser.error("logistic_lbfgs y svm_rbf se evalúan como referencias centralizadas binarias.")

    if args.max_images_per_partition is not None and args.max_images_per_partition < 1:
        parser.error("--max-images-per-partition debe ser positivo.")
    if args.batch_size < 1:
        parser.error("--batch-size debe ser positivo.")
    if args.progress_every_batches < 0:
        parser.error("--progress-every-batches no puede ser negativo.")
    if args.device != "auto":
        import torch
        available = {"cpu": True, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
        if not available[args.device]:
            parser.error(
                f"El dispositivo solicitado {args.device!r} no está disponible en este entorno "
                f"(MPS built={torch.backends.mps.is_built()}, available={available['mps']})."
            )
    if args.max_images_per_partition is None:
        reference_parameters = {
            "seed-size": (args.seed_size, 500), "test-size": (args.test_size, 0.2),
            "validation-size": (args.validation_size, 0.1), "random-state": (args.random_state, 42),
            "rounds": (args.rounds, 10), "clients": (args.clients, 10),
            "samples-per-client": (args.samples_per_client, 8),
            "initial-epochs": (args.initial_epochs, 20), "local-epochs": (args.local_epochs, 1),
        }
        changed = [name for name, (value, expected) in reference_parameters.items() if value != expected]
        if changed:
            parser.error(f"La corrida completa conserva el protocolo de referencia; parámetros distintos: {changed}. "
                         "Use --max-images-per-partition para una validación reducida.")
    partition_input = pd.read_csv(args.partition_file, dtype={"image_id": str, "lesion_id": str, "dx": str,
                                                              "partition": str})
    required_partition_columns = {"image_id", "lesion_id", "dx", "partition"}
    if not required_partition_columns.issubset(partition_input.columns):
        parser.error(f"El fichero de particiones debe contener {sorted(required_partition_columns)}.")
    if partition_input.image_id.duplicated().any():
        parser.error("El fichero de particiones contiene image_id duplicados.")
    partition = pd.read_csv(REFERENCE_PARTITIONS, dtype={"image_id": str, "lesion_id": str, "dx": str,
                                                          "partition": str})
    columns = ["image_id", "lesion_id", "dx", "partition"]
    supplied = partition_input[columns].sort_values(columns).reset_index(drop=True)
    canonical = partition[columns].sort_values(columns).reset_index(drop=True)
    if not supplied.equals(canonical):
        parser.error("--partition-file debe contener exactamente las particiones versionadas de referencia.")
    if args.max_images_per_partition is not None:
        selected: list[pd.DataFrame] = []
        rng = np.random.RandomState(args.random_state)
        for part_name, group in partition.groupby("partition", sort=False):
            lesions = group.lesion_id.drop_duplicates().to_numpy()
            rng.shuffle(lesions)
            chosen: list[str] = []
            count = 0
            for lesion in lesions:
                chosen.append(str(lesion))
                count += int((group.lesion_id.astype(str) == str(lesion)).sum())
                if count >= args.max_images_per_partition:
                    break
            selected.append(group[group.lesion_id.astype(str).isin(chosen)])
        partition = pd.concat(selected, ignore_index=True)
    expected_ids = set(partition.image_id.astype(str))
    artifact_dir = (ARTIFACTS_DIR / "persistent_clients_experiment" if args.client_mode == "persistent"
                    else ARTIFACTS_DIR / "configurable_experiments")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    handcrafted = HandcraftedExtractor()
    requested_device = None if args.device == "auto" else args.device
    deep = (ResNet18Extractor(preprocessing=args.preprocessing, device=requested_device)
            if args.backbone == "resnet18" else
            DenseNet201Extractor(preprocessing=args.preprocessing, device=requested_device))
    extractor_objects = {
        "handcrafted": handcrafted,
        "deep": deep,
        "fusion": FusionExtractor(handcrafted, deep),
    }
    datasets: dict[str, pd.DataFrame] = {}
    failure_counts: dict[str, dict[str, int]] = {}
    cache_trace: dict[str, object] = {}
    cache_base = FEATURES_CACHE_PATH
    selected_image_ids = expected_ids
    if args.max_images_per_partition is not None:
        cache_base = FEATURES_CACHE_PATH.with_name(f"{FEATURES_CACHE_PATH.stem}.subset{FEATURES_CACHE_PATH.suffix}")
    for name in ("handcrafted", "deep"):
        extract_new_backbone = (name == "deep" and not
                                (args.backbone == "resnet18" and args.preprocessing == "torchvision"))
        source_cache = cache_base if extract_new_backbone else FEATURES_CACHE_PATH
        def report_progress(processed: int, total: int) -> None:
            interval = max(args.batch_size, args.batch_size * args.progress_every_batches)
            if args.progress_every_batches and (processed % interval == 0 or processed == total):
                print(f"{name}: extracción {processed}/{total} imágenes", flush=True)

        builder = FeatureDatasetBuilder(METADATA_PATH, IMAGES_DIR, extractor=extractor_objects[name],
                                        batch_size=args.batch_size,
                                        image_ids=expected_ids if extract_new_backbone else None,
                                        progress_callback=report_progress if extract_new_backbone else None)
        cache_path, manifest_path, _ = builder._cache_paths(source_cache)
        if args.client_mode == "persistent" and not cache_path.exists():
            raise FileNotFoundError(
                f"Persistent-client run requires the existing feature cache {cache_path}; "
                "feature extraction is disabled in this mode."
            )
        cache_hit = cache_path.exists()
        datasets[name] = builder.build_or_load(source_cache)
        provenance_path = cache_path.with_suffix(cache_path.suffix + ".provenance.json")
        cache_trace[name] = {
            "cache_path": str(cache_path.relative_to(ROOT)),
            "manifest_path": str(manifest_path.relative_to(ROOT)),
            "cache_reused": cache_hit,
            "provenance": json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else None,
        }
        if args.max_images_per_partition is not None:
            datasets[name] = datasets[name][datasets[name].image_id.astype(str).isin(expected_ids)].copy()
        failure_counts[name] = (
            builder.failures_[builder.failures_.image_id.astype(str).isin(expected_ids)].failure_type.value_counts().astype(int).to_dict()
            if not builder.failures_.empty else {}
        )
        total_failures = sum(failure_counts[name].values())
        print(f"{name}: {len(datasets[name])} muestras válidas, {total_failures} fallos registrados {failure_counts[name]}")

    fusion_frame, fusion_failures = build_fusion_from_component_caches(
        datasets["handcrafted"], datasets["deep"], METADATA_PATH, IMAGES_DIR,
        cache_base, extractor_objects["fusion"], selected_image_ids,
        persist=args.client_mode != "persistent",
    )
    datasets["fusion"] = fusion_frame
    fusion_cache_path, fusion_manifest_path, _ = FeatureDatasetBuilder(
        METADATA_PATH, IMAGES_DIR, extractor=extractor_objects["fusion"]
    )._cache_paths(cache_base)
    cache_trace["fusion"] = {
        "cache_path": str(fusion_cache_path.relative_to(ROOT)),
        "manifest_path": str(fusion_manifest_path.relative_to(ROOT)),
        "cache_reused": fusion_cache_path.exists(),
        "provenance": {"method": ("in_memory_component_cache_concatenation" if args.client_mode == "persistent"
                                    else "component_cache_concatenation"),
                       "valid_rows": len(fusion_frame), "full_image_extraction": False},
    }
    failure_counts["fusion"] = ({"invalid_component": len(fusion_failures)} if not fusion_failures.empty else {})
    print(f"fusion: {len(fusion_frame)} muestras válidas, {len(fusion_failures)} fallos de componentes")

    common_ids = set.intersection(*(set(df.image_id.astype(str)) for df in datasets.values()))
    for name, frame in datasets.items():
        ids = set(frame.image_id.astype(str))
        if ids & common_ids != common_ids:
            raise RuntimeError(f"El extractor {name} no conserva todos los image_id comunes.")
    if not common_ids:
        raise RuntimeError("No hay imágenes procesadas correctamente por todos los extractores solicitados.")
    unavailable_reference_ids = expected_ids - common_ids
    if unavailable_reference_ids:
        raise RuntimeError(
            f"{len(unavailable_reference_ids)} image_id de la partición de referencia no son válidos en los tres "
            f"extractores (por ejemplo {sorted(unavailable_reference_ids)[:10]}). Cohortes no comparables; "
            "se registraron las fallas en las cachés. No se entrenaron modelos."
        )
    # The source split defines the cohort; extra rows in a cache never enter it.
    common_ids = expected_ids
    common_reference = partition[partition.image_id.astype(str).isin(common_ids)].copy()
    seed = common_reference[common_reference.partition == "seed"].copy()
    pool = common_reference[common_reference.partition == "pool"].copy()
    validation = common_reference[common_reference.partition == "validation"].copy()
    test = common_reference[common_reference.partition == "test"].copy()
    partition_path = args.partition_file

    persistent_calendar = None
    if args.client_mode == "persistent":
        fleet = PersistentMobileFleetSimulator(pool, random_state=args.random_state)
        persistent_calendar = fleet.generate_participation_calendar(args.rounds, args.clients)
        fleet.save_calendar(persistent_calendar, str(artifact_dir / "persistent_participation_calendar.csv"))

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
        "protocol_version": 3,
        "task": args.task,
        "client_mode": args.client_mode,
        "extractors": {},
        "common_image_count": len(common_ids),
        "failure_counts_by_extractor": failure_counts,
        "cache_trace": cache_trace,
        "partition_file": str(partition_path.relative_to(ROOT) if partition_path.is_relative_to(ROOT) else partition_path),
        "partition_source": "fixed_reference; subset mode filters complete lesion_id groups only" if args.max_images_per_partition else "fixed_reference",
        "partition_image_ids": {name: sorted(frame.image_id.astype(str)) for name, frame in
                                (("seed", seed), ("pool", pool), ("validation", validation), ("test", test))},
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
                             "samples_per_client": (args.samples_per_client if args.client_mode == "transient" else None),
                             "initial_epochs": args.initial_epochs, "local_epochs": args.local_epochs,
                             "client_selection": ("label_biased_transient_image_sample" if args.client_mode == "transient"
                                                  else "uniform_persistent_lesion_nodes_without_label_access"),
                             "client_class_bias": (0.6 if args.client_mode == "transient" else None),
                             "server_lr": 0.3},
        "backbone": args.backbone,
        "preprocessing": args.preprocessing,
        "requested_device": args.device,
        "classifier": args.classifier,
        "threshold_selection": ("binary: fixed 0.5 and validation-only F1 optimization reported separately"
                                if label_mapping is not None else "not applied to multiclass"),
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
        if args.classifier == "logistic_sgd":
            result, history = run_logistic_baselines(
                by_part["seed"], by_part["pool"], by_part["validation"], by_part["test"],
                random_state=args.random_state, initial_epochs=args.initial_epochs,
                rounds=args.rounds, clients_per_round=args.clients,
                samples_per_client=(args.samples_per_client if args.client_mode == "transient" else 0),
                local_epochs=args.local_epochs, class_bias=(0.6 if args.client_mode == "transient" else 0.0),
                label_mapping=label_mapping, client_mode=args.client_mode,
                persistent_calendar=persistent_calendar,
            )
        else:
            result = run_centralized_classifier_baselines(
                args.classifier, by_part["seed"], by_part["pool"], by_part["validation"], by_part["test"],
                label_mapping=label_mapping, random_state=args.random_state, rounds=args.rounds,
                clients=args.clients,
                samples_per_client=(args.samples_per_client if args.client_mode == "transient" else 0),
                class_bias=(0.6 if args.client_mode == "transient" else 0.0),
                client_mode=args.client_mode, persistent_calendar=persistent_calendar,
            )
            history = pd.DataFrame()
        report["extractors"][name] = {
            "dimension": len([column for column in frame if column.startswith("f")]),
            "extractor_config": extractor_objects[name].metadata(),
            "scenarios": result,
        }
        if not history.empty:
            history.insert(0, "extractor", name)
            history_frames.append(history)
        if args.classifier == "logistic_sgd":
            print(f"{name}: {result['sample_counts']}\n  métricas test: {result['metrics']}")
        else:
            print(f"{name} ({args.classifier}): escenarios {list(result['scenarios'])}")

    output_stem = f"{args.backbone}_{args.preprocessing}_{args.classifier}"
    if args.client_mode == "persistent":
        output_stem += "_persistent"
    (artifact_dir / f"{output_stem}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    if history_frames:
        pd.concat(history_frames, ignore_index=True).to_csv(artifact_dir / f"{output_stem}_validation_history.csv", index=False)


if __name__ == "__main__":
    main()
