"""Validate the feature pipeline on a stratified, bounded HAM10000 sample."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from federated_skin.config.paths import ARTIFACTS_DIR, IMAGES_DIR, METADATA_PATH  # noqa: E402
from federated_skin.data.feature_dataset_builder import FeatureDatasetBuilder  # noqa: E402
from federated_skin.data.splits import make_grouped_seed_pool_split, make_grouped_train_val_test_split  # noqa: E402
from federated_skin.federation.logistic_baselines import run_logistic_baselines  # noqa: E402
from federated_skin.vision.extractors import FusionExtractor, HandcraftedExtractor, ResNet18Extractor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-images", type=int, default=350)
    parser.add_argument("--seed-size", type=int, default=180)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--samples-per-client", type=int, default=4)
    args = parser.parse_args()
    if args.max_images < 70:
        parser.error("--max-images debe ser al menos 70 para muestrear las siete clases.")

    import torch

    metadata = pd.read_csv(METADATA_PATH)
    per_class = args.max_images // metadata.dx.nunique()
    sample = (metadata.groupby("dx", group_keys=False).sample(n=per_class, random_state=42)
              .sort_values("image_id").reset_index(drop=True))
    extractors = {
        "handcrafted": HandcraftedExtractor(),
        "deep": ResNet18Extractor(),
    }
    extractors["fusion"] = FusionExtractor(extractors["handcrafted"], extractors["deep"])
    output: dict = {
        "sample_requested_max": args.max_images,
        "sampled_images": len(sample),
        "sample_per_class": sample.dx.value_counts().sort_index().to_dict(),
        "sample_seed": 42,
        "device": {
            "mps_built": bool(torch.backends.mps.is_built()),
            "mps_available": bool(torch.backends.mps.is_available()),
            "extractor_device": str(extractors["deep"]._device),
        },
        "extractors": {},
    }
    datasets: dict[str, pd.DataFrame] = {}
    failures: dict[str, dict[str, int]] = {}
    with tempfile.TemporaryDirectory(prefix="ham10000-subset-validation-") as temp_name:
        temp = Path(temp_name)
        sampled_metadata = temp / "sample_metadata.csv"
        sample.to_csv(sampled_metadata, index=False)
        for name, extractor in extractors.items():
            cache_path = temp / f"features.{name}.parquet"
            builder = FeatureDatasetBuilder(sampled_metadata, IMAGES_DIR, extractor=extractor)
            started = time.perf_counter()
            frame = builder.build_or_load(cache_path)
            extraction_seconds = time.perf_counter() - started
            failures[name] = (builder.failures_.failure_type.value_counts().astype(int).to_dict()
                              if not builder.failures_.empty else {})
            if not builder.failures_.empty:
                print(f"{name} extraction failures: {builder.failures_.head(3).to_dict('records')}", flush=True)
            else:
                print(f"{name}: {len(frame)} filas extraídas", flush=True)
            started = time.perf_counter()
            reloaded = FeatureDatasetBuilder(sampled_metadata, IMAGES_DIR, extractor=extractor)
            cached_frame = reloaded.build_or_load(cache_path)
            cache_load_seconds = time.perf_counter() - started
            resolved_cache, manifest_path, failure_path = builder._cache_paths(cache_path)
            datasets[name] = frame
            output["extractors"][name] = {
                "dimension": len([column for column in frame if column.startswith("f")]),
                "rows": len(frame),
                "failures": failures[name],
                "first_pass_seconds": round(extraction_seconds, 3),
                "seconds_per_image": round(extraction_seconds / max(1, len(frame)), 4),
                "cache_reload_seconds": round(cache_load_seconds, 3),
                "cache_reload_rows": len(cached_frame),
                "cache_manifest_written": manifest_path.exists(),
                "failure_log_written": failure_path.exists(),
                "resolved_cache_path": resolved_cache.name,
                "cache_metadata_preserved": bool({"image_id", "lesion_id", "dx"}.issubset(cached_frame.columns)),
            }
        common_ids = set.intersection(*(set(df.image_id.astype(str)) for df in datasets.values()))
        reference = datasets["handcrafted"]
        reference = reference[reference.image_id.astype(str).isin(common_ids)]
        train, validation, test = make_grouped_train_val_test_split(
            reference, test_size=0.2, validation_size=0.1, random_state=42
        )
        seed, pool = make_grouped_seed_pool_split(train, args.seed_size, random_state=42)
        parts = {"seed": seed, "pool": pool, "validation": validation, "test": test}
        group_sets = {name: set(frame.lesion_id.astype(str)) for name, frame in parts.items()}
        overlaps = {f"{a}_{b}": len(group_sets[a] & group_sets[b])
                    for i, a in enumerate(parts) for b in list(parts)[i + 1:]}
        output["common_images"] = len(common_ids)
        output["partitions"] = {name: {"images": len(frame), "lesions": frame.lesion_id.nunique()}
                                for name, frame in parts.items()}
        output["lesion_overlap_counts"] = overlaps
        output["logistic_config"] = {"rounds": args.rounds, "clients_per_round": args.clients,
                                     "samples_per_client": args.samples_per_client,
                                     "initial_epochs": 10, "local_epochs": 1}
        logistic: dict = {}
        for name, frame in datasets.items():
            by_part = {key: frame[frame.image_id.astype(str).isin(part.image_id.astype(str))]
                       for key, part in parts.items()}
            result, _ = run_logistic_baselines(
                by_part["seed"], by_part["pool"], by_part["validation"], by_part["test"],
                random_state=42, initial_epochs=10, rounds=args.rounds,
                clients_per_round=args.clients, samples_per_client=args.samples_per_client,
                local_epochs=1,
            )
            logistic[name] = {"sample_counts": result["sample_counts"], "metrics": result["metrics"],
                              "optimizer": result["optimizer"]}
        output["logistic_results"] = logistic

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    destination = ARTIFACTS_DIR / "ham10000_subset_validation.json"
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    summary = {
        "report": str(destination.relative_to(ROOT)),
        "sampled_images": output["sampled_images"], "device": output["device"],
        "extractors": {name: {key: values[key] for key in (
            "dimension", "rows", "failures", "first_pass_seconds", "seconds_per_image",
            "cache_reload_seconds", "cache_manifest_written", "failure_log_written")}
            for name, values in output["extractors"].items()},
        "partitions": output["partitions"], "lesion_overlap_counts": output["lesion_overlap_counts"],
        "logistic_metrics": {name: {scenario: {
            "balanced_accuracy": metrics["balanced_accuracy"], "macro_f1": metrics["macro_f1"]}
            for scenario, metrics in values["metrics"].items()}
            for name, values in output["logistic_results"].items()},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
