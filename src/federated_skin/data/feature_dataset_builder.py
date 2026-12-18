"""Build feature tables while preserving source identifiers and cache provenance."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from federated_skin.data.metadata import attach_image_paths, load_metadata
from federated_skin.vision.extractors import FeatureExtractor, HandcraftedExtractor


class FeatureDatasetBuilder:
    """Build/load extracted features for one extractor.

    ``vision`` is retained as a compatibility alias for existing callers that
    pass a ``VisionPipeline``. New callers should use ``extractor``.
    """

    def __init__(
        self,
        metadata_path: Path,
        images_dir: Path,
        vision: Any | None = None,
        logger: Any | None = None,
        *,
        extractor: FeatureExtractor | None = None,
        image_ids: set[str] | None = None,
        batch_size: int = 32,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        if extractor is not None and vision is not None:
            raise ValueError("Configura extractor o vision, no ambos.")
        self.metadata_path = Path(metadata_path)
        self.images_dir = Path(images_dir)
        self.extractor = extractor or vision or HandcraftedExtractor()
        self.image_ids = None if image_ids is None else {str(value) for value in image_ids}
        self.batch_size = max(1, int(batch_size))
        self.progress_callback = progress_callback
        self.logger = logger
        self.failures_: pd.DataFrame = pd.DataFrame(
            columns=["image_id", "lesion_id", "dx", "failure_type", "reason"]
        )

    def _cache_paths(self, cache_path: Path) -> tuple[Path, Path, Path]:
        cache_path = Path(cache_path)
        if getattr(self.extractor, "name", "handcrafted") != "handcrafted":
            cache_path = cache_path.with_name(f"{cache_path.stem}.{self.extractor.name}{cache_path.suffix}")
        manifest = cache_path.with_suffix(cache_path.suffix + ".json")
        failures = cache_path.with_name(f"{cache_path.stem}.failures.csv")
        return cache_path, manifest, failures

    def _metadata_manifest(self) -> dict[str, Any]:
        stat = self.metadata_path.stat()
        extractor_meta = self.extractor.metadata() if hasattr(self.extractor, "metadata") else {
            "extractor": type(self.extractor).__name__, "version": "legacy", "dimension": None
        }
        manifest = {
            "cache_schema_version": 2,
            "dataset": {"metadata_file": self.metadata_path.name, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
            "extractor": extractor_meta,
        }
        if self.image_ids is not None:
            manifest["dataset"]["selected_image_ids"] = sorted(self.image_ids)
        return manifest

    def build_or_load(self, cache_path: Path) -> pd.DataFrame:
        cache_path, manifest_path, failures_path = self._cache_paths(cache_path)
        expected = self._metadata_manifest()
        if cache_path.exists():
            df = pd.read_parquet(cache_path)
            if manifest_path.exists():
                found = json.loads(manifest_path.read_text(encoding="utf-8"))
                if found != expected:
                    raise ValueError(f"La caché {cache_path} se creó con otro dataset o extractor.")
            elif getattr(self.extractor, "name", "handcrafted") != "handcrafted":
                raise ValueError(f"La caché deep/fusion requiere manifiesto: {manifest_path}")
            df = self._restore_metadata(df)
            if failures_path.exists():
                self.failures_ = pd.read_csv(failures_path)
            elif getattr(self.extractor, "name", "handcrafted") == "handcrafted":
                # Legacy caches did not store their rejected rows or reasons.
                available = attach_image_paths(load_metadata(self.metadata_path), self.images_dir)
                available = available[available.image_path.map(Path.exists)]
                missing = available[~available.image_id.isin(df.image_id)]
                self.failures_ = missing[["image_id", "lesion_id", "dx"]].copy()
                self.failures_["failure_type"] = "legacy_cache_excluded"
                self.failures_["reason"] = "legacy_cache_excluded_image; original failure reason unavailable"
            return df

        return self._build_incrementally(cache_path, manifest_path, failures_path, expected)

    @staticmethod
    def _atomic_text(path: Path, content: str) -> None:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)

    @staticmethod
    def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
        temporary = path.with_name(path.name + ".tmp")
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)

    @staticmethod
    def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
        temporary = path.with_name(path.name + ".tmp")
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)

    def _build_incrementally(
        self,
        cache_path: Path,
        manifest_path: Path,
        failures_path: Path,
        expected_manifest: dict[str, Any],
    ) -> pd.DataFrame:
        """Checkpoint complete batches and resume by image_id after interruption."""
        started = time.monotonic()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        partial_dir = cache_path.with_name(cache_path.name + ".partial")
        partial_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_manifest_path = partial_dir / "checkpoint.json"
        checkpoint_manifest = {
            "checkpoint_schema_version": 1,
            "cache_manifest_sha256": hashlib.sha256(
                json.dumps(expected_manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "cache_manifest": expected_manifest,
        }
        if checkpoint_manifest_path.exists():
            found = json.loads(checkpoint_manifest_path.read_text(encoding="utf-8"))
            if found != checkpoint_manifest:
                raise ValueError(
                    f"El checkpoint {partial_dir} pertenece a otra caché/configuración; "
                    "se conserva para revisión y no se reutiliza."
                )
        else:
            self._atomic_text(checkpoint_manifest_path,
                              json.dumps(checkpoint_manifest, indent=2, ensure_ascii=False))

        metadata = load_metadata(self.metadata_path)
        if self.image_ids is not None:
            metadata_ids = set(metadata.image_id.astype(str))
            unknown_ids = self.image_ids - metadata_ids
            if unknown_ids:
                raise ValueError(f"image_id ausentes del metadata: {sorted(unknown_ids)[:10]}")
            metadata = metadata[metadata.image_id.astype(str).isin(self.image_ids)].copy()
        if "lesion_id" not in metadata.columns:
            raise ValueError("HAM10000 metadata debe incluir lesion_id para los experimentos principales.")
        metadata = attach_image_paths(metadata, self.images_dir)
        if metadata.image_id.astype(str).duplicated().any():
            raise ValueError("El metadata contiene image_id duplicados.")
        missing_images = metadata[~metadata.image_path.map(Path.exists)]
        available = metadata[metadata.image_path.map(Path.exists)].reset_index(drop=True)
        missing_failures = [
            {"image_id": str(row.image_id), "lesion_id": row.lesion_id, "dx": row.dx,
             "failure_type": "missing_image", "reason": f"No existe el fichero {row.image_path}"}
            for row in missing_images.itertuples(index=False)
        ]

        completed_ids: set[str] = set()
        for done_file in sorted(partial_dir.glob("done-*.csv")):
            completed_ids.update(pd.read_csv(done_file, dtype={"image_id": str}).image_id.astype(str))
        pending = available[~available.image_id.astype(str).isin(completed_ids)].reset_index(drop=True)
        total = len(available)
        processed = len(completed_ids & set(available.image_id.astype(str)))
        if self.progress_callback is not None and processed:
            self.progress_callback(processed, total)

        batch_method = getattr(self.extractor, "extract_batch", None)
        next_part = 1 + max(
            [int(path.stem.split("-")[-1]) for path in partial_dir.glob("done-*.csv")] or [0]
        )
        for offset in range(0, len(pending), self.batch_size):
            batch_started = time.monotonic()
            batch_started_at = datetime.now(timezone.utc).isoformat()
            batch = pending.iloc[offset:offset + self.batch_size]
            batch_rows = list(batch.itertuples(index=False))
            try:
                vectors = batch_method([row.image_path for row in batch_rows]) if batch_method else [
                    self._extract(row.image_path) for row in batch_rows
                ]
                if len(vectors) != len(batch_rows):
                    raise ValueError("El extractor devolvió un número de vectores distinto al lote.")
            except Exception:
                vectors = []
                for row in batch_rows:
                    try:
                        vectors.append(self._extract(row.image_path))
                    except Exception as exc:
                        vectors.append(None)
                        # The row-level error is recorded below with its ID.
                        vectors[-1] = (None, f"{type(exc).__name__}: {exc}")

            feature_rows: list[dict[str, Any]] = []
            batch_failures: list[dict[str, Any]] = []
            done_ids: list[str] = []
            for row, raw_vector in zip(batch_rows, vectors):
                image_id = str(row.image_id)
                done_ids.append(image_id)
                if isinstance(raw_vector, tuple) and len(raw_vector) == 2 and raw_vector[0] is None:
                    batch_failures.append({"image_id": image_id, "lesion_id": row.lesion_id, "dx": row.dx,
                                           "failure_type": "extraction_error", "reason": raw_vector[1]})
                    continue
                try:
                    vector = np.asarray(raw_vector, dtype=np.float64).reshape(-1)
                    if not vector.size or not np.isfinite(vector).all():
                        raise ValueError("vector vacío o con valores no finitos")
                    if np.allclose(vector, 0.0):
                        raise ValueError("vector nulo; el pipeline existente no produjo una extracción útil")
                    expected_dim = getattr(self.extractor, "feature_dim", len(vector))
                    if len(vector) != expected_dim:
                        raise ValueError(f"dimensión {len(vector)} distinta de la esperada {expected_dim}")
                    item: dict[str, Any] = {"image_id": image_id, "lesion_id": row.lesion_id, "dx": row.dx}
                    item.update({f"f{i}": float(value) for i, value in enumerate(vector)})
                    feature_rows.append(item)
                except Exception as exc:
                    batch_failures.append({"image_id": image_id, "lesion_id": row.lesion_id, "dx": row.dx,
                                           "failure_type": "extraction_error", "reason": f"{type(exc).__name__}: {exc}"})

            stem = f"{next_part:06d}"
            if feature_rows:
                self._atomic_parquet(pd.DataFrame(feature_rows), partial_dir / f"features-{stem}.parquet")
            self._atomic_csv(pd.DataFrame(batch_failures, columns=["image_id", "lesion_id", "dx", "failure_type", "reason"]),
                             partial_dir / f"failures-{stem}.csv")
            batch_elapsed = time.monotonic() - batch_started
            device = str(getattr(self.extractor, "_device", "not_applicable"))
            batch_record = {
                "batch": next_part,
                "image_count": len(done_ids),
                "valid_vectors": len(feature_rows),
                "failed_images": len(batch_failures),
                "image_ids_sha256": hashlib.sha256("\n".join(done_ids).encode("utf-8")).hexdigest(),
                "device": device,
                "batch_size": self.batch_size,
                "started_at_utc": batch_started_at,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(batch_elapsed, 3),
                "images_per_second": round(len(done_ids) / batch_elapsed, 3) if batch_elapsed else None,
            }
            self._atomic_text(partial_dir / f"batch-{stem}.json",
                              json.dumps(batch_record, indent=2, ensure_ascii=False))
            # Commit marker is last: any interrupted batch without it is retried.
            self._atomic_csv(pd.DataFrame({"image_id": done_ids}), partial_dir / f"done-{stem}.csv")
            next_part += 1
            processed += len(batch_rows)
            if self.progress_callback is not None:
                self.progress_callback(processed, total)

        feature_parts = [pd.read_parquet(path) for path in sorted(partial_dir.glob("features-*.parquet"))]
        result = pd.concat(feature_parts, ignore_index=True) if feature_parts else pd.DataFrame(
            columns=["image_id", "lesion_id", "dx"]
        )
        order = {str(image_id): index for index, image_id in enumerate(metadata.image_id.astype(str))}
        if not result.empty:
            result["_source_order"] = result.image_id.astype(str).map(order)
            result = result.sort_values("_source_order").drop(columns="_source_order").reset_index(drop=True)
        failure_parts = [pd.read_csv(path, dtype={"image_id": str})
                         for path in sorted(partial_dir.glob("failures-*.csv"))]
        failures = missing_failures + ([row for frame in failure_parts for row in frame.to_dict("records")]
                                       if failure_parts else [])
        self.failures_ = pd.DataFrame(failures, columns=["image_id", "lesion_id", "dx", "failure_type", "reason"])

        manifest_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        failure_tmp = failures_path.with_name(failures_path.name + ".tmp")
        cache_tmp = cache_path.with_name(cache_path.name + ".tmp")
        provenance_path = cache_path.with_suffix(cache_path.suffix + ".provenance.json")
        batch_records = [json.loads(path.read_text(encoding="utf-8"))
                         for path in sorted(partial_dir.glob("batch-*.json"))]
        observed_batch_seconds = sum(record["elapsed_seconds"] for record in batch_records)
        done_ids = set()
        for done_file in partial_dir.glob("done-*.csv"):
            done_ids.update(pd.read_csv(done_file, dtype={"image_id": str}).image_id.astype(str))
        provenance = {
            "status": "complete",
            "cache_manifest_sha256": checkpoint_manifest["cache_manifest_sha256"],
            "requested_images": len(metadata),
            "available_images": total,
            "completed_images": len(done_ids),
            "valid_vectors": len(result),
            "failed_images": len(self.failures_),
            "batch_size": self.batch_size,
            "checkpoint_batches": len(batch_records),
            "resumed_images": max(0, len(completed_ids)),
            "device": str(getattr(self.extractor, "_device", "not_applicable")),
            "checkpointed_batch_seconds": round(observed_batch_seconds, 3),
            "checkpointed_images_per_second": round(len(done_ids) / observed_batch_seconds, 3)
            if observed_batch_seconds else None,
            "batches": batch_records,
            "elapsed_seconds_this_run": round(time.monotonic() - started, 3),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        result.to_parquet(cache_tmp, index=False)
        manifest_tmp.write_text(json.dumps(expected_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        self.failures_.to_csv(failure_tmp, index=False)
        provenance_tmp = provenance_path.with_name(provenance_path.name + ".tmp")
        provenance_tmp.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(manifest_tmp, manifest_path)
        os.replace(failure_tmp, failures_path)
        os.replace(provenance_tmp, provenance_path)
        os.replace(cache_tmp, cache_path)
        shutil.rmtree(partial_dir)
        if self.logger is not None:
            self.logger.info("Extracción: %d correctas, %d fallidas", len(result), len(self.failures_))
        return result

    def _restore_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        """Restore lesion_id/dx from source metadata for older feature caches."""
        source = load_metadata(self.metadata_path)
        cols = [col for col in ("image_id", "lesion_id", "dx") if col in source.columns]
        source = source[cols].drop_duplicates("image_id")
        result = df.drop(columns=[c for c in ("lesion_id", "dx") if c in df.columns]).merge(
            source, on="image_id", how="left", validate="many_to_one", suffixes=("", "_source")
        )
        if result["lesion_id"].isna().any():
            missing = int(result["lesion_id"].isna().sum())
            raise ValueError(f"No se pudo recuperar lesion_id de metadata para {missing} imágenes cacheadas.")
        return result

    def _extract(self, image_path: Path) -> np.ndarray:
        if hasattr(self.extractor, "extract"):
            return np.asarray(self.extractor.extract(image_path), dtype=np.float64).reshape(-1)
        # Backwards compatibility with the pre-existing VisionPipeline API.
        return np.asarray(self.extractor.process_image_path(image_path), dtype=np.float64).reshape(-1)

    def build_dataset(self) -> pd.DataFrame:
        metadata = load_metadata(self.metadata_path)
        if self.image_ids is not None:
            metadata = metadata[metadata.image_id.astype(str).isin(self.image_ids)].copy()
        if "lesion_id" not in metadata.columns:
            raise ValueError("HAM10000 metadata debe incluir lesion_id para los experimentos principales.")
        metadata = attach_image_paths(metadata, self.images_dir)
        missing_images = metadata[~metadata.image_path.map(Path.exists)]
        metadata = metadata[metadata.image_path.map(Path.exists)].reset_index(drop=True)
        rows: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = [
            {"image_id": row.image_id, "lesion_id": row.lesion_id, "dx": row.dx,
             "failure_type": "missing_image", "reason": f"No existe el fichero {row.image_path}"}
            for row in missing_images.itertuples(index=False)
        ]
        batch_method = getattr(self.extractor, "extract_batch", None)
        batch_iter = (metadata.iloc[start:start + self.batch_size]
                      for start in range(0, len(metadata), self.batch_size))
        processed = 0
        total = len(metadata)
        for batch in batch_iter:
            batch_rows = list(batch.itertuples(index=False))
            try:
                vectors = batch_method([row.image_path for row in batch_rows]) if batch_method else [
                    self._extract(row.image_path) for row in batch_rows
                ]
                if len(vectors) != len(batch_rows):
                    raise ValueError("El extractor devolvió un número de vectores distinto al lote.")
            except Exception:
                # A corrupt file must not discard valid neighbors in the batch.
                vectors = []
                for row in batch_rows:
                    try:
                        vectors.append(self._extract(row.image_path))
                    except Exception as exc:
                        vectors.append(None)
                        failures.append({"image_id": row.image_id, "lesion_id": row.lesion_id, "dx": row.dx,
                                         "failure_type": "extraction_error", "reason": f"{type(exc).__name__}: {exc}"})
            for row, raw_vector in zip(batch_rows, vectors):
                if raw_vector is None:
                    continue
                try:
                    vector = np.asarray(raw_vector, dtype=np.float64).reshape(-1)
                    if not vector.size or not np.isfinite(vector).all():
                        raise ValueError("vector vacío o con valores no finitos")
                    if np.allclose(vector, 0.0):
                        raise ValueError("vector nulo; el pipeline existente no produjo una extracción útil")
                    expected_dim = getattr(self.extractor, "feature_dim", len(vector))
                    if len(vector) != expected_dim:
                        raise ValueError(f"dimensión {len(vector)} distinta de la esperada {expected_dim}")
                    item: dict[str, Any] = {"image_id": row.image_id, "lesion_id": row.lesion_id, "dx": row.dx}
                    item.update({f"f{i}": float(value) for i, value in enumerate(vector)})
                    rows.append(item)
                except Exception as exc:
                    failures.append({"image_id": row.image_id, "lesion_id": row.lesion_id, "dx": row.dx,
                                     "failure_type": "extraction_error", "reason": f"{type(exc).__name__}: {exc}"})
            processed += len(batch_rows)
            if self.progress_callback is not None:
                self.progress_callback(processed, total)
        self.failures_ = pd.DataFrame(
            failures, columns=["image_id", "lesion_id", "dx", "failure_type", "reason"]
        )
        if self.logger is not None:
            self.logger.info("Extracción: %d correctas, %d fallidas", len(rows), len(failures))
        return pd.DataFrame(rows)
