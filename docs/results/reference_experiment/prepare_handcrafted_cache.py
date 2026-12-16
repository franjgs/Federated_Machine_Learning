"""Regenerate only the traceable handcrafted feature cache for HAM10000.

Run from the repository root with:
    conda run -n federated-skin-lesion python docs/results/reference_experiment/prepare_handcrafted_cache.py

The legacy ``features_cache.parquet`` is never overwritten by this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from federated_skin.config.paths import IMAGES_DIR, METADATA_PATH  # noqa: E402
from federated_skin.data.feature_dataset_builder import FeatureDatasetBuilder  # noqa: E402
from federated_skin.vision.extractors import HandcraftedExtractor  # noqa: E402


def main() -> None:
    output = ROOT / "data" / "processed" / "reference_handcrafted_cache.parquet"
    builder = FeatureDatasetBuilder(
        METADATA_PATH, IMAGES_DIR, extractor=HandcraftedExtractor()
    )
    frame = builder.build_dataset()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(builder._metadata_manifest(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    builder.failures_.to_csv(
        output.with_name("reference_handcrafted_cache.failures.csv"), index=False
    )
    print(
        f"handcrafted: {len(frame)} filas, "
        f"{len([c for c in frame if c.startswith('f')])} features, "
        f"{len(builder.failures_)} fallos; caché: {output.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
