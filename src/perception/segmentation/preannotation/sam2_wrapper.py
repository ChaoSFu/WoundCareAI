"""SAM2 wrapper for real 2D image-predictor-based comparison pre-annotation."""

from __future__ import annotations

import logging
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..mask_io import load_image_array
from ..prompts import PointPrompt, PromptBundle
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
        if self._env_flag("SAM2_DISABLE_CUDNN"):
            torch.backends.cudnn.enabled = False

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
        """Run SAM2 via the official 2D image predictor."""

        predictor = model["predictor"]
        torch = model["torch"]
        full_image = self._prepare_image(load_image_array(image_path))
        prompt_to_use = prompt
        auto_roi_metadata: dict[str, object] | None = None

        if not prompt.has_prompts():
            prompt_to_use, auto_roi_metadata = self._build_auto_prompt(full_image)

        crop_box = self._build_crop_box(prompt_to_use, full_image.shape[:2])
        crop_image = self._crop_image(full_image, crop_box)
        crop_prompt = self._remap_prompt_to_crop(prompt_to_use, crop_box)

        point_coords, point_labels = self._prepare_points(crop_prompt)
        box = self._prepare_box(crop_prompt, crop_image.shape[:2])
        crop_score_map = self._compute_abnormality_score(crop_image)

        autocast_enabled = status.resolved_device == "cuda"
        autocast_dtype = torch.bfloat16 if autocast_enabled else None
        context = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype)
            if autocast_enabled
            else torch.no_grad()
        )

        with torch.inference_mode():
            with context:
                predictor.set_image(crop_image)
                masks, scores, _ = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box,
                    multimask_output=True,
                )

        if masks is None or len(masks) == 0:
            return None

        crop_mask, best_score = self._select_best_mask_candidate(
            masks,
            scores,
            crop_prompt,
            crop_score_map,
            crop_image.shape[:2],
        )
        crop_mask = self._refine_crop_mask(crop_mask, crop_prompt, crop_score_map, crop_image.shape[:2])
        best_mask = self._restore_mask_to_full_image(crop_mask, crop_box, full_image.shape[:2])
        metadata: dict[str, object] = {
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
                "cudnn_enabled": model["cudnn_enabled"],
                "backend_module_candidates": model["backend_module_candidates"],
            },
            "crop_box": crop_box,
            "effective_prompt": {
                "bounding_box": crop_prompt.bounding_box,
                "points": [
                    {"x": point.x, "y": point.y, "is_positive": point.is_positive}
                    for point in crop_prompt.points
                ],
            },
            "status": "native_image_predictor",
        }
        if auto_roi_metadata is not None:
            metadata["auto_roi"] = auto_roi_metadata
        return PreannotationPrediction(mask=best_mask, confidence=best_score, metadata=metadata)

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
                    "SAM2 native inference failed for %s: %s",
                    image_path,
                    exc,
                )
                raise RuntimeError(f"SAM2 native inference failed: {exc}") from exc
        if status.checkpoint_exists:
            reasons = ", ".join(status.reasons) or "native backend unavailable"
            raise RuntimeError(f"SAM2 checkpoint is configured but native backend is unavailable: {reasons}")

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

    def _build_auto_prompt(self, image: np.ndarray) -> tuple[PromptBundle, dict[str, object]]:
        """Detect a likely wound ROI and convert it into a prompt bundle."""

        roi_box, center_point, score_summary = self._detect_auto_roi(image)
        prompt = PromptBundle(
            bounding_box=roi_box,
            points=self._build_auto_points(roi_box, center_point, image.shape[:2], score_summary),
        )
        return (
            prompt,
            {
                "roi_box": roi_box,
                "positive_point": {"x": center_point[0], "y": center_point[1]},
                "score_summary": score_summary,
            },
        )

    def _detect_auto_roi(
        self,
        image: np.ndarray,
    ) -> tuple[list[int], tuple[int, int], dict[str, float]]:
        """Estimate a wound ROI from color contrast in the full RGB image."""

        height, width = image.shape[:2]
        long_side = max(height, width)
        step = max(1, int(np.ceil(long_side / 512)))
        reduced = image[::step, ::step]
        score = self._compute_abnormality_score(reduced)

        positive_scores = score[score > 0]
        if positive_scores.size == 0:
            return self._fallback_roi(width, height)

        threshold = float(np.percentile(positive_scores, 97.5))
        candidate_mask = score >= threshold
        if not np.any(candidate_mask):
            return self._fallback_roi(width, height)

        small_box, small_center, component_score = self._select_best_component(candidate_mask, score)
        if small_box is None or small_center is None:
            return self._fallback_roi(width, height)

        grown_box = self._grow_component_box(score, small_center, threshold * 0.45)
        source_box = grown_box if grown_box is not None else small_box

        x1 = max(0, source_box[0] * step)
        y1 = max(0, source_box[1] * step)
        x2 = min(width - 1, (source_box[2] + 1) * step - 1)
        y2 = min(height - 1, (source_box[3] + 1) * step - 1)
        margin_x = max(14, int((x2 - x1 + 1) * 0.10))
        margin_y = max(14, int((y2 - y1 + 1) * 0.10))
        roi_box = [
            max(0, x1 - margin_x),
            max(0, y1 - margin_y),
            min(width - 1, x2 + margin_x),
            min(height - 1, y2 + margin_y),
        ]
        center_point = (
            min(width - 1, max(0, small_center[0] * step)),
            min(height - 1, max(0, small_center[1] * step)),
        )
        return roi_box, center_point, {
            "threshold": threshold,
            "component_score": component_score,
            "downsample_step": float(step),
        }

    def _smooth_score_map(self, score: np.ndarray) -> np.ndarray:
        """Apply a small neighborhood average without external dependencies."""

        smoothed = score.copy()
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            smoothed += np.roll(score, shift=shift, axis=axis)
        return smoothed / 5.0

    def _compute_abnormality_score(self, image: np.ndarray) -> np.ndarray:
        """Compute a wound-likelihood score map from RGB appearance cues."""

        reduced = image.astype(np.float32) / 255.0
        red = reduced[:, :, 0]
        green = reduced[:, :, 1]
        blue = reduced[:, :, 2]
        saturation = reduced.max(axis=2) - reduced.min(axis=2)
        brightness = reduced.mean(axis=2)

        redness = np.clip(red - 0.82 * green - 0.65 * blue, 0.0, None)
        yellowness = np.clip(0.5 * (red + green) - 0.72 * blue, 0.0, None)
        darkness = np.clip(0.62 - brightness, 0.0, None)
        local_contrast = np.abs(red - green) + np.abs(red - blue)
        color_abnormality = np.maximum(redness, yellowness)
        score = (
            redness * 1.20
            + yellowness * 0.75
            + saturation * 0.28
            + local_contrast * 0.18
            + darkness * (0.35 + 0.85 * color_abnormality)
        )

        bright_flat = (brightness > 0.78) & (saturation < 0.10)
        score[bright_flat] *= 0.12
        return self._smooth_score_map(score)

    def _grow_component_box(
        self,
        score: np.ndarray,
        seed: tuple[int, int],
        threshold: float,
    ) -> list[int] | None:
        """Grow a broader ROI around the seed using a lower score threshold."""

        seed_x, seed_y = seed
        if not (0 <= seed_x < score.shape[1] and 0 <= seed_y < score.shape[0]):
            return None
        if score[seed_y, seed_x] < threshold:
            return None

        visited = np.zeros(score.shape, dtype=bool)
        queue: deque[tuple[int, int]] = deque([(seed_x, seed_y)])
        visited[seed_y, seed_x] = True
        min_x = max_x = seed_x
        min_y = max_y = seed_y

        while queue:
            x, y = queue.popleft()
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x)
            max_y = max(max_y, y)
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < score.shape[1] and 0 <= ny < score.shape[0] and not visited[ny, nx]:
                    if score[ny, nx] >= threshold:
                        visited[ny, nx] = True
                        queue.append((nx, ny))
        return [min_x, min_y, max_x, max_y]

    def _select_best_mask_candidate(
        self,
        masks: np.ndarray,
        scores: np.ndarray | None,
        prompt: PromptBundle,
        score_map: np.ndarray,
        image_shape: tuple[int, int],
    ) -> tuple[np.ndarray, float]:
        """Select the most wound-like SAM2 proposal using prompts and image cues."""

        best_mask: np.ndarray | None = None
        best_score = float('-inf')
        best_model_score = 0.0
        box_area = 1.0
        if prompt.bounding_box:
            x1, y1, x2, y2 = prompt.bounding_box
            box_area = float(max(1, x2 - x1 + 1) * max(1, y2 - y1 + 1))

        for idx, mask in enumerate(masks):
            binary = (mask > 0).astype(np.uint8)
            area = float(binary.sum())
            if area == 0:
                continue
            prompt_value = 0.0
            for point in prompt.points:
                px = int(np.clip(point.x, 0, binary.shape[1] - 1))
                py = int(np.clip(point.y, 0, binary.shape[0] - 1))
                inside = binary[py, px] > 0
                prompt_value += 2.5 if (point.is_positive and inside) else 0.0
                prompt_value -= 3.0 if (point.is_positive and not inside) else 0.0
                prompt_value -= 2.0 if ((not point.is_positive) and inside) else 0.0

            abnormality_value = float((score_map * binary).sum() / area)
            area_ratio = area / box_area
            area_penalty = 0.0
            if area_ratio < 0.10:
                area_penalty -= 1.5
            elif area_ratio > 1.10:
                area_penalty -= 2.0 * (area_ratio - 1.10)

            ys, xs = np.where(binary > 0)
            border_touch = float(
                np.mean((xs == 0) | (xs == binary.shape[1] - 1) | (ys == 0) | (ys == binary.shape[0] - 1))
            )
            border_penalty = 1.2 * border_touch
            model_score = float(scores[idx]) if scores is not None and len(scores) > idx else 0.0
            candidate_value = prompt_value + abnormality_value * 4.0 + model_score * 1.5 + area_penalty - border_penalty
            if candidate_value > best_score:
                best_score = candidate_value
                best_mask = binary
                best_model_score = model_score

        if best_mask is None:
            return (masks[0] > 0).astype(np.uint8), float(scores[0]) if scores is not None and len(scores) > 0 else 0.0
        return best_mask, best_model_score

    def _select_best_component(
        self,
        mask: np.ndarray,
        score: np.ndarray,
    ) -> tuple[list[int] | None, tuple[int, int] | None, float]:
        """Pick the strongest connected candidate near the image center."""

        height, width = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        center_x = width / 2.0
        center_y = height / 2.0
        best_box: list[int] | None = None
        best_center: tuple[int, int] | None = None
        best_value = float("-inf")

        for y in range(height):
            for x in range(width):
                if not mask[y, x] or visited[y, x]:
                    continue
                queue: deque[tuple[int, int]] = deque([(x, y)])
                visited[y, x] = True
                weighted_x = 0.0
                weighted_y = 0.0
                weight_sum = 0.0
                pixel_count = 0
                min_x = max_x = x
                min_y = max_y = y

                while queue:
                    px, py = queue.popleft()
                    pixel_count += 1
                    min_x = min(min_x, px)
                    min_y = min(min_y, py)
                    max_x = max(max_x, px)
                    max_y = max(max_y, py)
                    weight = float(score[py, px])
                    weighted_x += px * weight
                    weighted_y += py * weight
                    weight_sum += weight
                    for nx, ny in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)):
                        if 0 <= nx < width and 0 <= ny < height and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((nx, ny))

                if weight_sum <= 0:
                    continue
                centroid_x = weighted_x / weight_sum
                centroid_y = weighted_y / weight_sum
                distance_penalty = ((centroid_x - center_x) ** 2 + (centroid_y - center_y) ** 2) ** 0.5
                component_value = weight_sum - 0.15 * distance_penalty + 0.05 * pixel_count
                if component_value > best_value:
                    best_value = component_value
                    best_box = [min_x, min_y, max_x, max_y]
                    best_center = (int(round(centroid_x)), int(round(centroid_y)))

        return best_box, best_center, 0.0 if best_value == float("-inf") else float(best_value)

    def _fallback_roi(self, width: int, height: int) -> tuple[list[int], tuple[int, int], dict[str, float]]:
        """Return a conservative center ROI when automatic detection is inconclusive."""

        x1 = width // 3
        x2 = width - x1 - 1
        y1 = height // 3
        y2 = height - y1 - 1
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        return [x1, y1, x2, y2], center, {
            "threshold": 0.0,
            "component_score": 0.0,
            "downsample_step": 1.0,
        }

    def _build_auto_points(
        self,
        roi_box: list[int],
        center_point: tuple[int, int],
        image_shape: tuple[int, int],
        score_summary: dict[str, float],
    ) -> list[PointPrompt]:
        """Create multiple positive points and several negative guard points around the ROI."""

        height, width = image_shape
        x1, y1, x2, y2 = roi_box
        box_width = max(1, x2 - x1 + 1)
        box_height = max(1, y2 - y1 + 1)

        positive_points = [PointPrompt(x=center_point[0], y=center_point[1], is_positive=True)]
        offsets = [
            (-0.18, 0.0),
            (0.18, 0.0),
            (0.0, -0.18),
            (0.0, 0.18),
        ]
        for dx_ratio, dy_ratio in offsets:
            px = int(round(center_point[0] + dx_ratio * box_width))
            py = int(round(center_point[1] + dy_ratio * box_height))
            px = min(width - 1, max(0, px))
            py = min(height - 1, max(0, py))
            if x1 <= px <= x2 and y1 <= py <= y2:
                positive_points.append(PointPrompt(x=px, y=py, is_positive=True))

        margin_x = max(14, int(box_width * 0.14))
        margin_y = max(14, int(box_height * 0.14))
        negatives = [
            PointPrompt(x=max(0, x1 - margin_x), y=max(0, y1 - margin_y), is_positive=False),
            PointPrompt(x=min(width - 1, x2 + margin_x), y=max(0, y1 - margin_y), is_positive=False),
            PointPrompt(x=max(0, x1 - margin_x), y=min(height - 1, y2 + margin_y), is_positive=False),
            PointPrompt(x=min(width - 1, x2 + margin_x), y=min(height - 1, y2 + margin_y), is_positive=False),
            PointPrompt(x=min(width - 1, max(0, center_point[0])), y=max(0, y1 - margin_y), is_positive=False),
            PointPrompt(x=min(width - 1, max(0, center_point[0])), y=min(height - 1, y2 + margin_y), is_positive=False),
        ]
        return [*positive_points, *negatives]

    def _refine_crop_mask(
        self,
        crop_mask: np.ndarray,
        prompt: PromptBundle,
        score_map: np.ndarray,
        image_shape: tuple[int, int],
    ) -> np.ndarray:
        """Keep the wound-like component anchored to positive prompts and prune spillover."""

        if not np.any(crop_mask):
            return crop_mask
        if not prompt.points:
            return crop_mask

        positive_points = [point for point in prompt.points if point.is_positive]
        if not positive_points:
            return crop_mask
        anchor = positive_points[0]
        anchor_x = int(np.clip(anchor.x, 0, crop_mask.shape[1] - 1))
        anchor_y = int(np.clip(anchor.y, 0, crop_mask.shape[0] - 1))
        if crop_mask[anchor_y, anchor_x] == 0:
            return crop_mask

        visited = np.zeros_like(crop_mask, dtype=bool)
        queue: deque[tuple[int, int]] = deque([(anchor_x, anchor_y)])
        visited[anchor_y, anchor_x] = True
        component = np.zeros_like(crop_mask, dtype=np.uint8)

        while queue:
            x, y = queue.popleft()
            component[y, x] = 1
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < crop_mask.shape[1] and 0 <= ny < crop_mask.shape[0]:
                    if crop_mask[ny, nx] > 0 and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((nx, ny))

        if prompt.bounding_box:
            x1, y1, x2, y2 = prompt.bounding_box
            guard = np.zeros_like(component, dtype=np.uint8)
            guard[max(0, y1): min(component.shape[0], y2 + 1), max(0, x1): min(component.shape[1], x2 + 1)] = 1
            component = component * guard

            support = self._build_score_support(score_map, prompt.bounding_box)
            constrained = component * support
            retained = self._retain_components_touching_positive_points(constrained, prompt.points)
            if np.any(retained):
                component = retained
            else:
                component = self._retain_components_touching_positive_points(component, prompt.points)
        else:
            component = self._retain_components_touching_positive_points(component, prompt.points)

        for point in prompt.points:
            if point.is_positive:
                continue
            px = int(np.clip(point.x, 0, component.shape[1] - 1))
            py = int(np.clip(point.y, 0, component.shape[0] - 1))
            self._erase_component_at(component, px, py)

        return component

    def _build_crop_box(self, prompt: PromptBundle, image_shape: tuple[int, int]) -> list[int]:
        """Expand the effective prompt into a crop region for local SAM2 inference."""

        height, width = image_shape
        if prompt.bounding_box:
            x1, y1, x2, y2 = prompt.bounding_box
        elif prompt.points:
            xs = [point.x for point in prompt.points]
            ys = [point.y for point in prompt.points]
            x1 = min(xs)
            y1 = min(ys)
            x2 = max(xs)
            y2 = max(ys)
        else:
            return [0, 0, width - 1, height - 1]

        margin_x = max(12, int((x2 - x1 + 1) * 0.08))
        margin_y = max(12, int((y2 - y1 + 1) * 0.08))
        return [
            max(0, x1 - margin_x),
            max(0, y1 - margin_y),
            min(width - 1, x2 + margin_x),
            min(height - 1, y2 + margin_y),
        ]

    def _crop_image(self, image: np.ndarray, crop_box: list[int]) -> np.ndarray:
        """Crop an image using an inclusive xyxy crop box."""

        x1, y1, x2, y2 = crop_box
        return image[y1 : y2 + 1, x1 : x2 + 1]

    def _remap_prompt_to_crop(self, prompt: PromptBundle, crop_box: list[int]) -> PromptBundle:
        """Move full-image prompt coordinates into crop-relative coordinates."""

        x_offset, y_offset = crop_box[0], crop_box[1]
        crop_points = [
            PointPrompt(x=point.x - x_offset, y=point.y - y_offset, is_positive=point.is_positive)
            for point in prompt.points
        ]
        crop_box_prompt = None
        if prompt.bounding_box:
            crop_box_prompt = [
                prompt.bounding_box[0] - x_offset,
                prompt.bounding_box[1] - y_offset,
                prompt.bounding_box[2] - x_offset,
                prompt.bounding_box[3] - y_offset,
            ]
        return PromptBundle(bounding_box=crop_box_prompt, points=crop_points)

    def _restore_mask_to_full_image(
        self,
        crop_mask: np.ndarray,
        crop_box: list[int],
        full_shape: tuple[int, int],
    ) -> np.ndarray:
        """Paste a crop-level prediction back into full-image coordinates."""

        full_mask = np.zeros(full_shape, dtype=np.uint8)
        x1, y1, x2, y2 = crop_box
        full_mask[y1 : y2 + 1, x1 : x2 + 1] = crop_mask[: y2 - y1 + 1, : x2 - x1 + 1]
        return full_mask

    def _erase_component_at(self, mask: np.ndarray, x: int, y: int) -> None:
        """Remove the connected component touching a negative prompt point."""

        if mask[y, x] == 0:
            return
        queue: deque[tuple[int, int]] = deque([(x, y)])
        mask[y, x] = 0
        while queue:
            px, py = queue.popleft()
            for nx, ny in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)):
                if 0 <= nx < mask.shape[1] and 0 <= ny < mask.shape[0] and mask[ny, nx] > 0:
                    mask[ny, nx] = 0
                    queue.append((nx, ny))

    def _build_score_support(self, score_map: np.ndarray, bounding_box: list[int]) -> np.ndarray:
        """Build a tighter support mask from abnormality scores inside the prompt box."""

        x1, y1, x2, y2 = bounding_box
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(score_map.shape[1] - 1, x2)
        y2 = min(score_map.shape[0] - 1, y2)
        focus = score_map[y1 : y2 + 1, x1 : x2 + 1]
        support = np.zeros_like(score_map, dtype=np.uint8)
        positive = focus[focus > 0]
        if positive.size == 0:
            support[y1 : y2 + 1, x1 : x2 + 1] = 1
            return support

        threshold = float(np.percentile(positive, 60))
        local_support = (focus >= threshold).astype(np.uint8)
        if not np.any(local_support):
            local_support = (focus >= float(np.percentile(positive, 45))).astype(np.uint8)
        support[y1 : y2 + 1, x1 : x2 + 1] = local_support
        return support

    def _retain_components_touching_positive_points(
        self,
        mask: np.ndarray,
        points: list[PointPrompt],
    ) -> np.ndarray:
        """Keep only the connected components that contain at least one positive point."""

        retained = np.zeros_like(mask, dtype=np.uint8)
        for point in points:
            if not point.is_positive:
                continue
            px = int(np.clip(point.x, 0, mask.shape[1] - 1))
            py = int(np.clip(point.y, 0, mask.shape[0] - 1))
            if mask[py, px] == 0:
                continue
            queue: deque[tuple[int, int]] = deque([(px, py)])
            visited: set[tuple[int, int]] = {(px, py)}
            while queue:
                x, y = queue.popleft()
                retained[y, x] = 1
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < mask.shape[1] and 0 <= ny < mask.shape[0] and mask[ny, nx] > 0:
                        if (nx, ny) not in visited:
                            visited.add((nx, ny))
                            queue.append((nx, ny))
        return retained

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
