"""Measure batched CNN feature extraction on a small, shared image subset."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from federated_skin.config.paths import FEATURES_CACHE_PATH, IMAGES_DIR
from federated_skin.vision.extractors import DenseNet201Extractor, ResNet18Extractor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("resnet18", "densenet201"), default="densenet201")
    parser.add_argument("--preprocessing", choices=("torchvision", "sonune"), default="sonune")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--images", type=int, default=64)
    parser.add_argument("--estimate-images", type=int, default=9928,
                        help="Tamaño de cohorte usado para extrapolar tiempo.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.images < 1 or args.estimate_images < 1:
        parser.error("batch-size, images y estimate-images deben ser positivos.")

    import torch

    if args.backbone == "resnet18":
        cache_name = "deep" if args.preprocessing == "torchvision" else f"deep_resnet18_{args.preprocessing}"
        cache = FEATURES_CACHE_PATH.with_name(f"{FEATURES_CACHE_PATH.stem}.{cache_name}{FEATURES_CACHE_PATH.suffix}")
        extractor_factory = lambda device: ResNet18Extractor(device=device, preprocessing=args.preprocessing)
    else:
        suffix = "_sonune" if args.preprocessing != "torchvision" else ""
        cache = FEATURES_CACHE_PATH.with_name(
            f"{FEATURES_CACHE_PATH.stem}.subset.deep_densenet201{suffix}{FEATURES_CACHE_PATH.suffix}"
        )
        extractor_factory = lambda device: DenseNet201Extractor(device=device, preprocessing=args.preprocessing)
    if not cache.exists():
        raise FileNotFoundError(f"El smoke cache no existe: {cache}")
    ids = pd.read_parquet(cache, columns=["image_id"]).image_id.astype(str).head(args.images).tolist()
    paths = [IMAGES_DIR / f"{image_id}.jpg" for image_id in ids]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Faltan {len(missing)} imágenes del subconjunto de benchmark.")

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.insert(0, "mps")
    elif torch.cuda.is_available():
        devices.insert(0, "cuda")
    print(f"backbone={args.backbone}; preprocessing={args.preprocessing}; images={len(paths)}; batch_size={args.batch_size}")
    print("device,model_device,dimension,seconds,images_per_second,estimated_minutes")
    for device in devices:
        extractor = extractor_factory(device)
        model_device = next(extractor._model.parameters()).device.type
        if model_device != device:
            raise RuntimeError(f"Modelo en {model_device}, solicitado {device}.")
        batches = [paths[start:start + args.batch_size] for start in range(0, len(paths), args.batch_size)]
        # Warm up one batch so lazy MPS initialization is excluded equally.
        extractor.extract_batch(batches[0])
        started = time.perf_counter()
        count = 0
        for batch in batches:
            vectors = extractor.extract_batch(batch)
            if len(vectors) != len(batch) or any(vector.shape != (extractor.feature_dim,) for vector in vectors):
                raise RuntimeError("Dimensión/número de embeddings inesperado durante el benchmark.")
            count += len(vectors)
        elapsed = time.perf_counter() - started
        throughput = count / elapsed
        estimate_minutes = args.estimate_images / throughput / 60
        print(f"{device},{model_device},{extractor.feature_dim},{elapsed:.3f},{throughput:.3f},{estimate_minutes:.1f}", flush=True)


if __name__ == "__main__":
    main()
