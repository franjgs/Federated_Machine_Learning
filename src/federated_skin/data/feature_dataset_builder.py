"""Build feature tables while preserving source identifiers and cache provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
    ) -> None:
        if extractor is not None and vision is not None:
            raise ValueError("Configura extractor o vision, no ambos.")
        self.metadata_path = Path(metadata_path)
        self.images_dir = Path(images_dir)
        self.extractor = extractor or vision or HandcraftedExtractor()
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
        return {
            "cache_schema_version": 2,
            "dataset": {"metadata_file": self.metadata_path.name, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
            "extractor": extractor_meta,
        }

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

        df = self.build_dataset()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        manifest_path.write_text(json.dumps(expected, indent=2, ensure_ascii=False), encoding="utf-8")
        self.failures_.to_csv(failures_path, index=False)
        return df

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
        for row in metadata.itertuples(index=False):
            try:
                vector = self._extract(row.image_path)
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
        self.failures_ = pd.DataFrame(
            failures, columns=["image_id", "lesion_id", "dx", "failure_type", "reason"]
        )
        if self.logger is not None:
            self.logger.info("Extracción: %d correctas, %d fallidas", len(rows), len(failures))
        return pd.DataFrame(rows)
