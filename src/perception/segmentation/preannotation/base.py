"""Base interfaces for MedSAM2 and SAM2 pre-annotation wrappers."""

from __future__ import annotations

import importlib
import logging
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType

import numpy as np

from ..prompts import PromptBundle

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PreannotationPrediction:
    """Mask prediction plus lightweight model metadata."""

    mask: np.ndarray
    confidence: float
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class PreannotationResult:
    """Bookkeeping record for one pre-annotation attempt."""

    image_id: str
    model_name: str
    status: str
    output_mask_path: str = ""
    output_metadata_path: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-friendly dictionary."""

        return asdict(self)


class PreannotationWrapper(ABC):
    """Abstract model interface for annotation-oriented segmentation wrappers."""

    model_name: str

    @abstractmethod
    def predict(self, image_path: Path, prompt: PromptBundle) -> PreannotationPrediction | None:
        """Generate one wound mask prediction from an image and prompts."""


@dataclass(slots=True)
class RuntimeBackendStatus:
    """Resolved runtime backend information for a wrapper instance."""

    requested_device: str
    resolved_device: str
    torch_available: bool
    backend_mode: str
    checkpoint_exists: bool
    dependency_ready: bool
    reasons: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict[str, object]:
        """Convert runtime status into prediction metadata."""

        return asdict(self)


class LazyTorchWrapper(PreannotationWrapper):
    """Base wrapper that resolves device support and defers heavy imports."""

    checkpoint_path: Path | None
    device: str
    model_name: str

    def resolve_runtime_backend(self) -> RuntimeBackendStatus:
        """Resolve device choice and dependency readiness for this environment."""

        requested_device = getattr(self, "device", "auto")
        reasons: list[str] = []
        checkpoint_exists = bool(self.checkpoint_path and self.checkpoint_path.exists())
        torch_module = self._safe_import("torch")
        torch_available = torch_module is not None

        resolved_device = "cpu"
        backend_mode = "placeholder"
        dependency_ready = False

        if not checkpoint_exists:
            reasons.append("checkpoint_missing")
        if not torch_available:
            reasons.append("torch_unavailable")

        if torch_available:
            resolved_device, device_reasons = self._resolve_device_name(torch_module, requested_device)
            reasons.extend(device_reasons)
            dependency_ready = checkpoint_exists and self._backend_dependencies_ready()
            if dependency_ready:
                backend_mode = "native_model"
            else:
                reasons.append("backend_dependencies_unavailable")

        return RuntimeBackendStatus(
            requested_device=requested_device,
            resolved_device=resolved_device,
            torch_available=torch_available,
            backend_mode=backend_mode,
            checkpoint_exists=checkpoint_exists,
            dependency_ready=dependency_ready,
            reasons=reasons,
        )

    def maybe_load_model(self, status: RuntimeBackendStatus) -> object | None:
        """Load the backend model if runtime dependencies are ready."""

        if not status.dependency_ready:
            return None
        try:
            return self.load_model(status)
        except Exception as exc:
            LOGGER.warning(
                "Falling back to placeholder mode for %s because model loading failed: %s",
                self.model_name,
                exc,
            )
            status.backend_mode = "placeholder"
            status.dependency_ready = False
            status.reasons.append(f"load_failed:{type(exc).__name__}")
            return None

    @abstractmethod
    def required_backend_modules(self) -> list[str]:
        """Return import names required for the concrete backend."""

    def backend_module_candidates(self) -> list[str]:
        """Return alternative backend modules where any one import is acceptable."""

        return []

    @abstractmethod
    def load_model(self, status: RuntimeBackendStatus) -> object:
        """Load the concrete backend model."""

    @abstractmethod
    def predict_with_loaded_model(
        self,
        model: object,
        image_path: Path,
        prompt: PromptBundle,
        status: RuntimeBackendStatus,
    ) -> PreannotationPrediction | None:
        """Run concrete backend inference with a loaded model."""

    def _backend_dependencies_ready(self) -> bool:
        """Return whether backend-specific modules can be imported."""

        required_ready = all(self._safe_import(name) is not None for name in self.required_backend_modules())
        candidates = self.backend_module_candidates()
        if not candidates:
            return required_ready
        return required_ready and any(self._safe_import(name) is not None for name in candidates)

    def _safe_import(self, module_name: str) -> ModuleType | None:
        """Import a module without raising if unavailable."""

        try:
            return importlib.import_module(module_name)
        except Exception:
            return None

    def _resolve_device_name(self, torch_module: ModuleType, requested_device: str) -> tuple[str, list[str]]:
        """Resolve a requested runtime device into a supported backend choice."""

        normalized = (requested_device or "auto").lower()
        reasons: list[str] = []
        cuda_available = bool(getattr(torch_module.cuda, "is_available", lambda: False)())
        mps_backend = getattr(torch_module.backends, "mps", None)
        mps_available = bool(mps_backend and getattr(mps_backend, "is_available", lambda: False)())

        if normalized in {"auto", ""}:
            if cuda_available:
                return "cuda", reasons
            if mps_available:
                return "mps", reasons
            reasons.append("auto_fell_back_to_cpu")
            return "cpu", reasons

        if normalized == "cuda":
            if cuda_available:
                return "cuda", reasons
            reasons.append("cuda_requested_but_unavailable")
            return ("mps" if mps_available else "cpu"), reasons

        if normalized == "mps":
            if mps_available:
                return "mps", reasons
            reasons.append("mps_requested_but_unavailable")
            return ("cuda" if cuda_available else "cpu"), reasons

        if normalized == "cpu":
            return "cpu", reasons

        reasons.append(f"unknown_device:{normalized}")
        if cuda_available:
            return "cuda", reasons
        if mps_available:
            return "mps", reasons
        return "cpu", reasons


@dataclass(slots=True)
class PreannotationRunner:
    """Shared runtime configuration for batch pre-annotation."""

    wrapper: PreannotationWrapper
    output_dir: Path
    metadata_dir: Path
    overwrite: bool = False

    def target_mask_field(self) -> str:
        """Return the manifest field updated by this runner."""

        return f"{self.wrapper.model_name}_mask_path"
