"""MedSAM2 wrapper scaffold for primary pre-annotation."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from ..mask_io import load_image_array
from ..prompts import PromptBundle
from .base import LazyTorchWrapper, PreannotationPrediction, RuntimeBackendStatus
from .runner import build_prompt_seed_mask

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class MedSAM2Wrapper(LazyTorchWrapper):
    """Primary MedSAM2 wrapper with Mac-safe fallback and Linux/CUDA readiness."""

    checkpoint_path: Path | None = None
    device: str = "auto"
    model_config_path: Path | None = None
    use_half_precision: bool = False
    model_name: str = "medsam2"
    _model: object | None = None

    def required_backend_modules(self) -> list[str]:
        """Return optional modules commonly needed by MedSAM2 integrations."""

        return ["torch"]

    def backend_module_candidates(self) -> list[str]:
        """Return likely MedSAM2 backend module names.

        The official bowang-lab/MedSAM2 repository currently installs a Python
        package named ``sam2`` rather than ``medsam2``. Keep the legacy names as
        fallbacks so this wrapper can work with both official and community
        distributions.
        """

        return ["sam2", "medsam2", "MedSAM2", "medsam"]

    def load_model(self, status: RuntimeBackendStatus) -> object:
        """Load the official SAM2 image predictor used by MedSAM2.

        This path aims to support the official bowang-lab/MedSAM2 repository,
        which exposes the underlying package as ``sam2``.
        """

        torch = self._safe_import("torch")
        if torch is None:
            raise RuntimeError("torch is required for MedSAM2 inference.")
        if self._env_flag("MEDSAM2_DISABLE_CUDNN") or self._env_flag("SAM2_DISABLE_CUDNN"):
            torch.backends.cudnn.enabled = False

        self._register_omegaconf_resolvers()

        config_spec, resolved_config_path = self._resolve_model_config_spec()
        if config_spec is None:
            raise RuntimeError(
                "Unable to resolve a MedSAM2 model config. Pass --model-config explicitly."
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
            "cudnn_enabled": bool(torch.backends.cudnn.enabled),
            "backend_module_candidates": self.backend_module_candidates(),
        }

    def predict_with_loaded_model(
        self,
        model: object,
        image_path: Path,
        prompt: PromptBundle,
        status: RuntimeBackendStatus,
    ) -> PreannotationPrediction | None:
        """Run MedSAM2 via the official SAM2 image predictor when available."""

        predictor = model["predictor"]
        torch = model["torch"]
        image = load_image_array(image_path)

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
                "backend_package": "sam2-compatible",
                "runtime": status.to_metadata(),
                "native_backend_loaded": True,
                "backend_handle": {
                    "checkpoint_path": model["checkpoint_path"],
                    "model_config_path": model["model_config_path"],
                    "model_config_spec": model["model_config_spec"],
                    "device": model["device"],
                    "use_half_precision": model["use_half_precision"],
                    "cudnn_enabled": model["cudnn_enabled"],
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
                    "MedSAM2 native inference failed for %s, falling back to placeholder: %s",
                    image_path,
                    exc,
                )

        LOGGER.warning("Using placeholder MedSAM2 behavior for %s (%s).", image_path, ", ".join(status.reasons))
        mask = build_prompt_seed_mask(image_shape, prompt)
        return PreannotationPrediction(
            mask=mask,
            confidence=0.5,
            metadata={
                "model_name": self.model_name,
                "backend_package": "sam2-compatible",
                "runtime": status.to_metadata(),
                "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else "",
                "model_config_path": str(self.model_config_path) if self.model_config_path else "",
                "status": "placeholder_prompt_seed",
            },
        )

    def _resolve_model_config_spec(self) -> tuple[str | None, Path | None]:
        """Resolve a Hydra-friendly config spec for official MedSAM2.

        The official `build_sam2` loader expects a config name relative to the
        installed `sam2` package search path rather than an absolute filesystem
        path. We therefore return both the config spec and the resolved local
        file for metadata.
        """

        explicit = self.model_config_path
        if explicit:
            explicit_path = explicit.expanduser()
            if explicit_path.exists():
                config_spec = self._path_to_hydra_spec(explicit_path)
                return config_spec, explicit_path
            return str(explicit), explicit_path
        if self.checkpoint_path is None:
            return None, None

        repo_root = self.checkpoint_path.resolve().parent.parent
        candidate_specs = [
            "configs/sam2.1_hiera_tiny512_FLARE_RECIST.yaml",
            "configs/sam2.1_hiera_tiny_finetune512.yaml",
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            "configs/sam2.1/sam2.1_hiera_tiny.yaml",
        ]
        for config_spec in candidate_specs:
            candidate = repo_root / "sam2" / config_spec
            if candidate.exists():
                return config_spec, candidate
        return None, None

    def _path_to_hydra_spec(self, path: Path) -> str:
        """Convert a config file path under the `sam2` package into a Hydra spec."""

        parts = path.resolve().parts
        if "configs" in parts:
            configs_index = parts.index("configs")
            return "/".join(parts[configs_index:])
        if "sam2" in parts:
            sam2_index = len(parts) - 1 - parts[::-1].index("sam2")
            relative_parts = parts[sam2_index + 1 :]
            if relative_parts:
                return "/".join(relative_parts)
        return str(path)

    def _env_flag(self, name: str) -> bool:
        """Read a permissive boolean flag from the process environment."""

        return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}

    def _register_omegaconf_resolvers(self) -> None:
        """Register custom OmegaConf resolvers used by MedSAM2 configs."""

        if not OmegaConf.has_resolver("times"):
            OmegaConf.register_new_resolver("times", self._resolver_times)
        if not OmegaConf.has_resolver("divide"):
            OmegaConf.register_new_resolver("divide", self._resolver_divide)

    def _resolver_times(self, left: Any, right: Any) -> Any:
        """Multiply two config values while preserving ints when possible."""

        left_value = self._coerce_number(left)
        right_value = self._coerce_number(right)
        result = left_value * right_value
        if isinstance(left_value, int) and isinstance(right_value, int):
            return int(result)
        return result

    def _resolver_divide(self, left: Any, right: Any) -> Any:
        """Divide two config values for MedSAM2 scheduler expressions."""

        left_value = self._coerce_number(left)
        right_value = self._coerce_number(right)
        if right_value == 0:
            raise ValueError("OmegaConf divide resolver received zero as divisor.")
        result = left_value / right_value
        if isinstance(left_value, int) and isinstance(right_value, int) and left_value % right_value == 0:
            return int(result)
        return result

    def _coerce_number(self, value: Any) -> int | float:
        """Convert config resolver inputs to numeric values."""

        if isinstance(value, (int, float)):
            return value
        value_str = str(value)
        try:
            return int(value_str)
        except ValueError:
            return float(value_str)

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
