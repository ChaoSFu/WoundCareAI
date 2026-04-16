"""Structured prompt types for pre-annotation models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class PointPrompt:
    """One point prompt, optionally marked as positive or negative."""

    x: int
    y: int
    is_positive: bool = True


@dataclass(slots=True)
class PromptBundle:
    """Prompt container supporting one box and multiple points."""

    bounding_box: list[int] | None = None
    points: list[PointPrompt] = field(default_factory=list)

    def has_prompts(self) -> bool:
        """Return whether any prompt information is available."""

        return self.bounding_box is not None or bool(self.points)

    @classmethod
    def from_dict(cls, payload: dict[str, object] | None) -> "PromptBundle":
        """Build prompts from a simple dictionary payload."""

        if not payload:
            return cls()
        raw_points = payload.get("points", [])
        points = [
            PointPrompt(
                x=int(point["x"]),
                y=int(point["y"]),
                is_positive=bool(point.get("is_positive", True)),
            )
            for point in raw_points
        ]
        box = payload.get("bounding_box")
        bounding_box = [int(value) for value in box] if box else None
        return cls(bounding_box=bounding_box, points=points)
