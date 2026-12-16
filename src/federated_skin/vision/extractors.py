"""Feature extractor implementations used by the feature-based pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class FeatureExtractor(ABC):
    """Common contract for image-to-vector extractors."""

    name = "abstract"
    version = "1"

    @property
    @abstractmethod
    def feature_names(self) -> tuple[str, ...]:
        """Feature names in output order."""

    @property
    def feature_dim(self) -> int:
        return len(self.feature_names)

    @abstractmethod
    def extract(self, image_path: Path) -> np.ndarray:
        """Extract a fixed-width vector from an image."""

    def metadata(self) -> dict[str, Any]:
        return {
            "extractor": self.name,
            "version": self.version,
            "dimension": self.feature_dim,
            "feature_order": list(self.feature_names),
        }


class HandcraftedExtractor(FeatureExtractor):
    """Wrapper around the existing ABCD + GLCM VisionPipeline baseline."""

    name = "handcrafted"
    version = "abcd-glcm-existing-v1"

    def __init__(self, image_size: int = 224) -> None:
        from federated_skin.vision.feature_extraction import FEATURE_NAMES
        from federated_skin.vision.pipeline import VisionPipeline

        self._names = tuple(FEATURE_NAMES)
        self._pipeline = VisionPipeline(image_size=image_size)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._names

    def extract(self, image_path: Path) -> np.ndarray:
        return self._pipeline.process_image_path(image_path)

    def metadata(self) -> dict[str, Any]:
        result = super().metadata()
        result["preprocessing"] = {"image_size": self._pipeline.image_size, "pipeline": "existing VisionPipeline"}
        return result


class ResNet18Extractor(FeatureExtractor):
    """Frozen ResNet18 ImageNet trunk; actual embedding width comes from the model."""

    name = "deep"
    version = "torchvision-resnet18-v1"

    def __init__(self, weights: str = "DEFAULT", device: str | None = None) -> None:
        try:
            import torch
            from PIL import Image
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise ImportError("El extractor deep requiere torch, torchvision y Pillow.") from exc

        self._torch = torch
        self._Image = Image
        weights_obj = ResNet18_Weights.DEFAULT if weights == "DEFAULT" else ResNet18_Weights[weights]
        self._weights_id = weights_obj.name
        self._transform = weights_obj.transforms()
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._device = torch.device(device)
        self._model = resnet18(weights=weights_obj)
        self._dimension = int(self._model.fc.in_features)
        self._model.fc = torch.nn.Identity()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)
        self._model.eval().to(self._device)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"resnet18_{index:04d}" for index in range(self._dimension))

    def extract(self, image_path: Path) -> np.ndarray:
        image = self._Image.open(image_path).convert("RGB")
        tensor = self._transform(image).unsqueeze(0).to(self._device)
        with self._torch.inference_mode():
            vector = self._model(tensor).squeeze(0).cpu().numpy()
        return np.asarray(vector, dtype=np.float32)

    def metadata(self) -> dict[str, Any]:
        result = super().metadata()
        result.update({
            "architecture": "ResNet18",
            "weights": f"torchvision ResNet18_Weights.{self._weights_id}",
            "preprocessing": str(self._transform),
        })
        return result


class FusionExtractor(FeatureExtractor):
    """Concatenates handcrafted and deep vectors in a stable documented order."""

    name = "fusion"
    version = "handcrafted-deep-concat-v2-valid-components"

    def __init__(self, handcrafted: FeatureExtractor, deep: FeatureExtractor) -> None:
        self.handcrafted = handcrafted
        self.deep = deep

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"handcrafted_{name}" for name in self.handcrafted.feature_names) + self.deep.feature_names

    def extract(self, image_path: Path) -> np.ndarray:
        handcrafted = np.asarray(self.handcrafted.extract(image_path), dtype=np.float64).reshape(-1)
        deep = np.asarray(self.deep.extract(image_path), dtype=np.float64).reshape(-1)
        for name, vector, extractor in (
            ("handcrafted", handcrafted, self.handcrafted), ("deep", deep, self.deep),
        ):
            expected_dim = extractor.feature_dim
            if vector.size != expected_dim or not np.isfinite(vector).all() or np.allclose(vector, 0.0):
                raise ValueError(f"Componente {name} inválido (dimensión, finitud o vector nulo).")
        return np.concatenate((handcrafted, deep))

    def metadata(self) -> dict[str, Any]:
        return {
            "extractor": self.name,
            "version": self.version,
            "dimension": self.feature_dim,
            "feature_order": list(self.feature_names),
            "components": [self.handcrafted.metadata(), self.deep.metadata()],
        }


def build_feature_extractor(name: str, image_size: int = 224) -> FeatureExtractor:
    if name == "handcrafted":
        return HandcraftedExtractor(image_size)
    if name == "deep":
        return ResNet18Extractor()
    if name == "fusion":
        return FusionExtractor(HandcraftedExtractor(image_size), ResNet18Extractor())
    raise ValueError(f"Extractor no soportado: {name}")
