"""Tests for mask-to-polygon conversion helpers."""

from __future__ import annotations

import numpy as np

from src.perception.segmentation.polygons import largest_connected_component, mask_to_primary_polygon, polygon_payload


def test_largest_connected_component_keeps_main_region() -> None:
    """The largest component should be retained when SAM-style masks fragment."""

    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[1:3, 1:3] = 1
    mask[5:10, 5:10] = 1

    component = largest_connected_component(mask)

    assert int(component.sum()) == 25
    assert component[6, 6] == 1
    assert component[1, 1] == 0


def test_mask_to_primary_polygon_returns_editable_points() -> None:
    """A compact wound mask should produce a usable polygon."""

    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 4:16] = 1

    polygon = mask_to_primary_polygon(mask)

    assert len(polygon) >= 4
    assert all(len(point) == 2 for point in polygon)


def test_polygon_payload_has_expected_schema() -> None:
    """Polygon JSON payload should include image metadata and one primary wound polygon."""

    mask = np.zeros((10, 8), dtype=np.uint8)
    mask[2:7, 1:6] = 1

    payload = polygon_payload(image_id="img_1", mask=mask, mask_path="mask.png", source="test", model_name="sam2")

    assert payload["image_id"] == "img_1"
    assert payload["image_size"] == {"width": 8, "height": 10}
    assert payload["polygons"][0]["label"] == "wound"
    assert payload["polygons"][0]["is_primary"] is True
    assert payload["polygons"][0]["area_px"] == 25
