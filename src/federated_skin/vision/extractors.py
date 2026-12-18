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


class TorchvisionCNNExtractor(FeatureExtractor):
    """Frozen Torchvision ImageNet backbone with selectable preprocessing."""

    name = "deep"
    version = "torchvision-resnet18-v1"

    _ARCHITECTURES = {
        "resnet18": ("ResNet18_Weights", "resnet18", 512),
        "densenet201": ("DenseNet201_Weights", "densenet201", 1920),
    }

    def __init__(self, backbone: str = "resnet18", weights: str = "DEFAULT",
                 preprocessing: str = "torchvision", device: str | None = None) -> None:
        try:
            import torch
            from PIL import Image
            import torchvision.models as tv_models
            from torchvision import transforms
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise ImportError("El extractor deep requiere torch, torchvision y Pillow.") from exc

        self._torch = torch
        self._Image = Image
        if backbone not in self._ARCHITECTURES:
            raise ValueError(f"Backbone no soportado: {backbone}")
        if preprocessing not in {"torchvision", "sonune"}:
            raise ValueError(f"Preprocesamiento no soportado: {preprocessing}")
        weights_name, model_name, expected_dimension = self._ARCHITECTURES[backbone]
        weights_enum = getattr(tv_models, weights_name)
        weights_obj = weights_enum.DEFAULT if weights == "DEFAULT" else weights_enum[weights]
        self._weights_id = weights_obj.name
        self.backbone = backbone
        self.preprocessing = preprocessing
        self._transform = (weights_obj.transforms() if preprocessing == "torchvision" else transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]))
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._device = torch.device(device)
        self._model = getattr(tv_models, model_name)(weights=weights_obj)
        if backbone == "resnet18":
            self._dimension = int(self._model.fc.in_features)
            self._model.fc = torch.nn.Identity()
        else:
            self._dimension = int(self._model.classifier.in_features)
            self._model.classifier = torch.nn.Identity()
        if self._dimension != expected_dimension:
            raise RuntimeError(f"Dimensión inesperada para {backbone}: {self._dimension}")
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)
        self._model.eval().to(self._device)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"{self.backbone}_{index:04d}" for index in range(self._dimension))

    def extract(self, image_path: Path) -> np.ndarray:
        return self.extract_batch([image_path])[0]

    def extract_batch(self, image_paths: list[Path]) -> list[np.ndarray]:
        images = []
        for path in image_paths:
            with self._Image.open(path) as image:
                images.append(image.convert("RGB"))
        tensor = self._torch.stack([self._transform(image) for image in images]).to(self._device)
        with self._torch.inference_mode():
            vectors = self._model(tensor).cpu().numpy()
        return [np.asarray(vector, dtype=np.float32) for vector in vectors]

    def metadata(self) -> dict[str, Any]:
        result = super().metadata()
        result.update({
            "architecture": self.backbone,
            "weights": f"torchvision {self._ARCHITECTURES[self.backbone][0]}.{self._weights_id}",
            "preprocessing_name": self.preprocessing,
            "preprocessing": str(self._transform),
        })
        return result


class ResNet18Extractor(TorchvisionCNNExtractor):
    """Compatibility wrapper retaining the historical ResNet18 cache identity."""

    name = "deep"
    version = "torchvision-resnet18-v1"

    def __init__(self, weights: str = "DEFAULT", device: str | None = None,
                 preprocessing: str = "torchvision") -> None:
        super().__init__("resnet18", weights, preprocessing, device)
        if preprocessing != "torchvision":
            self.name = f"deep_resnet18_{preprocessing}"
            self.version = f"torchvision-resnet18-{preprocessing}-v1"

    def metadata(self) -> dict[str, Any]:
        # Preserve the exact old native-transform manifest so the established
        # ResNet18 parquet cache remains reusable without re-extraction.
        if self.preprocessing != "torchvision":
            return super().metadata()
        result = FeatureExtractor.metadata(self)
        result.update({
            "architecture": "ResNet18",
            "weights": f"torchvision ResNet18_Weights.{self._weights_id}",
            "preprocessing": str(self._transform),
        })
        return result


class DenseNet201Extractor(TorchvisionCNNExtractor):
    name = "deep_densenet201"
    version = "torchvision-densenet201-v1"

    def __init__(self, weights: str = "DEFAULT", device: str | None = None,
                 preprocessing: str = "torchvision") -> None:
        super().__init__("densenet201", weights, preprocessing, device)
        if preprocessing != "torchvision":
            self.name = f"deep_densenet201_{preprocessing}"
            self.version = f"torchvision-densenet201-{preprocessing}-v1"


class FusionExtractor(FeatureExtractor):
    """Concatenates handcrafted and deep vectors in a stable documented order."""

    def __init__(self, handcrafted: FeatureExtractor, deep: FeatureExtractor) -> None:
        self.handcrafted = handcrafted
        self.deep = deep
        backbone = getattr(deep, "backbone", "resnet18")
        preprocessing = getattr(deep, "preprocessing", "torchvision")
        native_resnet = backbone == "resnet18" and preprocessing == "torchvision"
        self.name = ("fusion" if native_resnet else
                     f"fusion_{backbone}" if preprocessing == "torchvision" else
                     f"fusion_{backbone}_{preprocessing}")
        self.version = ("handcrafted-deep-concat-v2-valid-components" if native_resnet else
                        f"handcrafted-{backbone}-{preprocessing}-concat-v2-valid-components")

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


def build_feature_extractor(name: str, image_size: int = 224, backbone: str = "resnet18",
                            preprocessing: str = "torchvision") -> FeatureExtractor:
    if name == "handcrafted":
        return HandcraftedExtractor(image_size)
    if name not in {"deep", "fusion"}:
        raise ValueError(f"Extractor no soportado: {name}")
    if backbone not in TorchvisionCNNExtractor._ARCHITECTURES:
        raise ValueError(f"Backbone no soportado: {backbone}")
    deep = ResNet18Extractor(preprocessing=preprocessing) if backbone == "resnet18" else DenseNet201Extractor(preprocessing=preprocessing)
    if name == "deep":
        return deep
    return FusionExtractor(HandcraftedExtractor(image_size), deep)
