"""MedSAM2 wrapper scaffold for primary pre-annotation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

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
        """Load a backend handle for future MedSAM2 inference.

        TODO: Replace this lightweight handle with the real MedSAM2 predictor.
        For the official repository, the backend is imported from the ``sam2``
        package even though the project name is MedSAM2.
        """

        return {
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else "",
            "model_config_path": str(self.model_config_path) if self.model_config_path else "",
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
        """Run placeholder-friendly native inference once a concrete backend is added.

        TODO: Replace prompt-seeded fallback with real MedSAM2 predictor inference.
        """

        image_shape = load_image_array(image_path).shape[:2]
        mask = build_prompt_seed_mask(image_shape, prompt)
        return PreannotationPrediction(
            mask=mask,
            confidence=0.65,
            metadata={
                "model_name": self.model_name,
                "backend_package": "sam2-compatible",
                "runtime": status.to_metadata(),
                "native_backend_loaded": True,
                "backend_handle": model,
                "status": "native_loader_placeholder",
            },
        )

    def predict(self, image_path: Path, prompt: PromptBundle) -> PreannotationPrediction | None:
        """Predict a wound mask, preferring native backend when dependencies are available."""

        image_shape = load_image_array(image_path).shape[:2]
        status = self.resolve_runtime_backend()
        if self._model is None:
            self._model = self.maybe_load_model(status)
        if self._model is not None and status.dependency_ready:
            prediction = self.predict_with_loaded_model(self._model, image_path, prompt, status)
            if prediction is not None:
                return prediction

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
