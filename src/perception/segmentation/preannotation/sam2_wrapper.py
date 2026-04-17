"""SAM2 wrapper for real 2D image-predictor-based comparison pre-annotation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ..mask_io import load_image_array
from ..prompts import PromptBundle
from .base import LazyTorchWrapper, PreannotationPrediction, RuntimeBackendStatus
from .runner import build_prompt_seed_mask

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class SAM2Wrapper(LazyTorchWrapper):
    """SAM2 comparison wrapper with real 2D image predictor support."""

    checkpoint_path: Path | None = None
    model_config_path: Path | None = None
    device: str = "auto"
    use_half_precision: bool = False
    model_name: str = "sam2"
    _model: object | None = None

    def required_backend_modules(self) -> list[str]:
        """Return optional modules commonly needed by SAM2 integrations."""

        return ["torch"]

    def backend_module_candidates(self) -> list[str]:
        """Return likely SAM2 import names used by different installations."""

        return ["sam2", "segment_anything_2"]

    def load_model(self, status: RuntimeBackendStatus) -> object:
        """Load the official SAM2 image predictor backend."""

        torch = self._safe_import("torch")
        if torch is None:
            raise RuntimeError("torch is required for SAM2 inference.")

        config_spec, resolved_config_path = self._resolve_model_config_spec()
        if config_spec is None:
            raise RuntimeError(
                "Unable to resolve a SAM2 model config. Pass --model-config explicitly."
            )

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except Exception as exc:
            raise RuntimeError(f"Failed to import official sam2 predictor APIs: {exc}") from exc

        model = build_sam2(
            config_spec,
            str(self.checkpoint_path),
            device=status.resolved_device,
        )
        predictor = SAM2ImagePredictor(model)
        return {
            "predictor": predictor,
            "torch": torch,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else "",
            "model_config_path": str(resolved_config_path) if resolved_config_path else config_spec,
            "model_config_spec": config_spec,
            "device": status.resolved_device,
            "use_half_precision": self.use_half_precision and status.resolved_device == "cuda",
            "backend_module_candidates": self.backend_module_candidates(),
        }

    def predict_with_loaded_model(
        self,
        model: object,
        image_path: Path,
        prompt: PromptBundle,
        status: RuntimeBackendStatus,
    ) -> PreannotationPrediction | None:
        """Run SAM2 via the official 2D image predictor."""

        predictor = model["predictor"]
        torch = model["torch"]
        image = self._prepare_image(load_image_array(image_path))

        point_coords, point_labels = self._prepare_points(prompt)
        box = self._prepare_box(prompt, image.shape[:2])

        autocast_enabled = status.resolved_device == "cuda"
        autocast_dtype = torch.bfloat16 if autocast_enabled else None
        context = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype)
            if autocast_enabled
            else torch.no_grad()
        )

        with torch.inference_mode():
            with context:
                predictor.set_image(image)
                masks, scores, _ = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box,
                    multimask_output=False,
                )

        if masks is None or len(masks) == 0:
            return None

        best_mask = (masks[0] > 0).astype(np.uint8)
        best_score = float(scores[0]) if scores is not None and len(scores) > 0 else 0.0
        return PreannotationPrediction(
            mask=best_mask,
            confidence=best_score,
            metadata={
                "model_name": self.model_name,
                "backend_package": "sam2",
                "runtime": status.to_metadata(),
                "native_backend_loaded": True,
                "backend_handle": {
                    "checkpoint_path": model["checkpoint_path"],
                    "model_config_path": model["model_config_path"],
                    "model_config_spec": model["model_config_spec"],
                    "device": model["device"],
                    "use_half_precision": model["use_half_precision"],
                    "backend_module_candidates": model["backend_module_candidates"],
                },
                "status": "native_image_predictor",
            },
        )

    def predict(self, image_path: Path, prompt: PromptBundle) -> PreannotationPrediction | None:
        """Predict a wound mask, preferring native backend when dependencies are available."""

        image_shape = load_image_array(image_path).shape[:2]
        status = self.resolve_runtime_backend()
        if self._model is None:
            self._model = self.maybe_load_model(status)
        if self._model is not None and status.dependency_ready:
            try:
                prediction = self.predict_with_loaded_model(self._model, image_path, prompt, status)
                if prediction is not None:
                    return prediction
            except Exception as exc:
                LOGGER.warning(
                    "SAM2 native inference failed for %s, falling back to placeholder: %s",
                    image_path,
                    exc,
                )

        LOGGER.warning("Using placeholder SAM2 behavior for %s (%s).", image_path, ", ".join(status.reasons))
        mask = build_prompt_seed_mask(image_shape, prompt)
        return PreannotationPrediction(
            mask=mask,
            confidence=0.4,
            metadata={
                "model_name": self.model_name,
                "backend_package": "sam2",
                "runtime": status.to_metadata(),
                "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else "",
                "model_config_path": str(self.model_config_path) if self.model_config_path else "",
                "status": "placeholder_prompt_seed",
            },
        )

    def _resolve_model_config_spec(self) -> tuple[str | None, Path | None]:
        """Resolve a Hydra-friendly SAM2 config spec from an explicit path or checkpoint name."""

        explicit = self.model_config_path
        if explicit:
            explicit_path = explicit.expanduser()
            if explicit_path.exists():
                return self._path_to_hydra_spec(explicit_path), explicit_path
            return str(explicit), explicit_path
        if self.checkpoint_path is None:
            return None, None

        repo_root = self.checkpoint_path.resolve().parent.parent
        checkpoint_name = self.checkpoint_path.name.lower()

        candidate_specs: list[str] = []
        if "sam2.1" in checkpoint_name:
            if "large" in checkpoint_name or "_l" in checkpoint_name:
                candidate_specs.extend([
                    "configs/sam2.1/sam2.1_hiera_l.yaml",
                    "configs/sam2.1/sam2.1_hiera_large.yaml",
                ])
            elif "base_plus" in checkpoint_name or "base+" in checkpoint_name or "_b+" in checkpoint_name:
                candidate_specs.extend([
                    "configs/sam2.1/sam2.1_hiera_b+.yaml",
                    "configs/sam2.1/sam2.1_hiera_base_plus.yaml",
                ])
            elif "small" in checkpoint_name or "_s" in checkpoint_name:
                candidate_specs.extend([
                    "configs/sam2.1/sam2.1_hiera_s.yaml",
                    "configs/sam2.1/sam2.1_hiera_small.yaml",
                ])
            else:
                candidate_specs.extend([
                    "configs/sam2.1/sam2.1_hiera_t.yaml",
                    "configs/sam2.1/sam2.1_hiera_tiny.yaml",
                ])
        else:
            if "large" in checkpoint_name or "_l" in checkpoint_name:
                candidate_specs.extend([
                    "configs/sam2/sam2_hiera_l.yaml",
                    "configs/sam2_hiera_l.yaml",
                ])
            elif "base_plus" in checkpoint_name or "base+" in checkpoint_name or "_b+" in checkpoint_name:
                candidate_specs.extend([
                    "configs/sam2/sam2_hiera_b+.yaml",
                    "configs/sam2_hiera_b+.yaml",
                ])
            elif "small" in checkpoint_name or "_s" in checkpoint_name:
                candidate_specs.extend([
                    "configs/sam2/sam2_hiera_s.yaml",
                    "configs/sam2_hiera_s.yaml",
                ])
            else:
                candidate_specs.extend([
                    "configs/sam2/sam2_hiera_t.yaml",
                    "configs/sam2_hiera_t.yaml",
                ])

        # Include broad fallbacks so local forks with slightly different layouts still work.
        candidate_specs.extend([
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            "configs/sam2.1/sam2.1_hiera_tiny.yaml",
            "configs/sam2/sam2_hiera_t.yaml",
            "configs/sam2_hiera_t.yaml",
        ])

        seen: set[str] = set()
        for config_spec in candidate_specs:
            if config_spec in seen:
                continue
            seen.add(config_spec)
            candidate = repo_root / "sam2" / config_spec
            if candidate.exists():
                return config_spec, candidate
            candidate = repo_root / config_spec
            if candidate.exists():
                return config_spec, candidate
        return None, None

    def _path_to_hydra_spec(self, path: Path) -> str:
        """Convert a config file path under the `sam2` package into a Hydra spec."""

        parts = path.resolve().parts
        if "sam2" in parts:
            sam2_index = parts.index("sam2")
            relative_parts = parts[sam2_index + 1 :]
            if relative_parts:
                return "/".join(relative_parts)
        return str(path)

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        """Convert input images into RGB arrays expected by the official SAM2 predictor."""

        if image.ndim == 2:
            return np.stack([image, image, image], axis=-1)
        if image.ndim != 3:
            raise ValueError(f"Expected image with 2 or 3 dimensions, got shape {image.shape}.")
        channels = image.shape[2]
        if channels == 3:
            return image
        if channels == 4:
            LOGGER.info("Dropping alpha channel for SAM2 input image with shape %s", image.shape)
            return image[:, :, :3]
        if channels == 1:
            return np.repeat(image, 3, axis=2)
        raise ValueError(f"Unsupported channel count for SAM2 input: {channels}")

    def _prepare_points(self, prompt: PromptBundle) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Convert prompt points into SAM2 predictor inputs."""

        if not prompt.points:
            return None, None
        point_coords = np.array([[point.x, point.y] for point in prompt.points], dtype=np.float32)
        point_labels = np.array([1 if point.is_positive else 0 for point in prompt.points], dtype=np.int32)
        return point_coords, point_labels

    def _prepare_box(self, prompt: PromptBundle, image_shape: tuple[int, int]) -> np.ndarray:
        """Convert prompt box or fall back to a central default ROI."""

        if prompt.bounding_box:
            return np.array(prompt.bounding_box, dtype=np.float32)

        height, width = image_shape
        x1 = width // 5
        x2 = width - x1 - 1
        y1 = height // 5
        y2 = height - y1 - 1
        return np.array([x1, y1, x2, y2], dtype=np.float32)
