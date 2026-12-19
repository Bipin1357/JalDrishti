"""
Automated unit & FastAPI integration tests for JalDrishti YOLOv11 Computer Vision integration:
- Honest inspection of existing yolo/data.yaml and missing model weights (HTTP 503, zero fabrication)
- YOLOv11 letterbox preprocessing, [1, 4+C, N] tensor decode, NMS, and confidence thresholds
- Georeferencing pixel detections via UTM/WGS84 GeoTIFF affine transform, bbox grid, and field GPS
- Class-mapping audit reporting partial/missing target classes
- Compute device selection (GPU/MPS/CPU fallback) & resource cleanup (/api/yolo/release)
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.services import yolo_service  # noqa: E402
from app.services.yolo_service import (  # noqa: E402
    YOLODetectorBackend,
    decode_yolo11_output,
    evaluate_class_coverage,
    inspect_dataset_yaml,
    letterbox_image,
    map_bbox_to_geocoordinates,
    select_compute_device,
    yolo_manager,
)

client = TestClient(app)


def test_workspace_audit_reports_missing_weights_and_missing_target_classes():
    """Verify honest reporting against current yolo/data.yaml (0: watershed only) and no weights."""
    yolo_manager.release()

    dataset = inspect_dataset_yaml()
    assert dataset["exists"] is True
    assert dataset["configuredNames"] == {0: "watershed"}

    status_res = client.get("/api/yolo/status")
    assert status_res.status_code == 200
    status = status_res.json()
    assert status["modelLoaded"] is False
    assert status["weightsAvailable"] is False
    assert status["classCoverage"]["supportedTargetClasses"] == []
    missing_keys = [c["key"] for c in status["classCoverage"]["missingTargetClasses"]]
    assert missing_keys == [
        "water_bodies",
        "garbage_waste",
        "encroachment",
        "vegetation",
        "drainage_systems",
    ]

    # /api/analysis must also reflect honest unloaded model status
    analysis = client.get("/api/analysis").json()
    assert analysis["assetDetection"]["modelLoaded"] is False
    assert len(analysis["assetDetection"]["missingTargetClasses"]) == 5

    # Detection without weights must refuse with 503 instead of fabricating detections
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    det_res = client.post("/api/yolo/detect", json={"imageBase64": b64, "gps": "18.9186, 74.4172"})
    assert det_res.status_code == 503
    assert det_res.json()["status"] == "model_weights_missing"
    assert det_res.json()["detections"] == []


def test_letterbox_and_yolo11_tensor_decode_and_nms():
    """Validate YOLOv11 letterbox preprocessing, [1, 4+C, N] decode, confidence filter, and NMS."""
    orig_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, scale, pad = letterbox_image(orig_bgr, (640, 640))
    assert padded.shape == (640, 640, 3)
    assert scale == pytest.approx(0.5, abs=1e-4)
    assert pad[0] == 0.0
    assert pad[1] == pytest.approx(140.0, abs=1.0)

    # 2 classes: 0=water_bodies, 1=vegetation; tensor shape [1, 4+2, 3]
    names = {0: "water_bodies", 1: "vegetation"}
    tensor = np.zeros((1, 6, 3), dtype=np.float32)

    # Pred 0: water_bodies high conf (0.91) centered in padded space -> orig ~(300..500, 200..400)
    tensor[0, :, 0] = [200.0, 290.0, 100.0, 100.0, 0.91, 0.05]
    # Pred 1: duplicate overlapping water_bodies (0.65) -> suppressed by NMS
    tensor[0, :, 1] = [204.0, 292.0, 96.0, 96.0, 0.65, 0.04]
    # Pred 2: vegetation below conf_threshold=0.50 (0.35) -> filtered out
    tensor[0, :, 2] = [400.0, 300.0, 80.0, 80.0, 0.05, 0.35]

    dets = decode_yolo11_output(
        tensor,
        orig_shape=(720, 1280),
        scale=scale,
        pad=pad,
        class_names=names,
        conf_threshold=0.50,
        iou_threshold=0.45,
    )
    assert len(dets) == 1
    assert dets[0]["label"] == "water_bodies"
    assert dets[0]["confidence"] == pytest.approx(0.91, abs=1e-3)
    x1, y1, x2, y2 = dets[0]["bbox"]
    assert 295 <= x1 <= 305 and 495 <= x2 <= 505
    assert 195 <= y1 <= 205 and 395 <= y2 <= 405


def test_georeference_mapping_affine_crs_bbox_and_geotag():
    """Verify bounding-box projection to WGS84 via UTM affine transform, bbox grid, and field geotag."""
    tf = from_origin(438000.0, 2092000.0, 10.0, 10.0)
    geo_affine = map_bbox_to_geocoordinates(
        [10, 10, 30, 30], 100, 100, affine_transform=tf, crs="EPSG:32643"
    )
    assert geo_affine["mode"] == "affine_crs"
    assert geo_affine["crs"] == "EPSG:4326"
    assert 18.0 < geo_affine["centerLat"] < 20.0
    assert 74.0 < geo_affine["centerLng"] < 75.0
    assert geo_affine["bbox"][0] < geo_affine["bbox"][2]

    geo_bbox = map_bbox_to_geocoordinates(
        [0, 0, 50, 50], 100, 100, wgs84_bbox=[74.40, 18.90, 74.44, 18.94]
    )
    assert geo_bbox["mode"] == "wgs84_bbox_grid"
    assert geo_bbox["centerLat"] == pytest.approx(18.93, abs=1e-4)
    assert geo_bbox["centerLng"] == pytest.approx(74.41, abs=1e-4)

    geo_pt = map_bbox_to_geocoordinates(
        [10, 10, 40, 40], 100, 100, point_gps=(18.9186, 74.4172)
    )
    assert geo_pt["mode"] == "point_geotag"
    assert geo_pt["centerLat"] == pytest.approx(18.9186, abs=1e-4)


def test_device_selection_cpu_fallback():
    """Requesting CUDA without GPU falls back cleanly to CPU."""
    with patch("importlib.util.find_spec", return_value=None):
        info = select_compute_device("cuda")
        assert info["device"] == "cpu"
        assert info["gpuAvailable"] is False
        assert info["fallbackUsed"] is True


def test_partial_model_detection_geotiff_and_resource_release(tmp_path):
    """Verify loaded model with subset classes reports missing classes, maps GeoTIFF boxes, and releases cleanly."""
    dummy_weights = tmp_path / "partial_yolo11.onnx"
    dummy_weights.write_bytes(b"mock-onnx")

    class PartialMockBackend(YOLODetectorBackend):
        model_format = "onnx"

        def get_architecture_info(self):
            return {
                "backend": "onnxruntime",
                "format": "onnx",
                "task": "detect",
                "yolo11Verified": True,
                "architectureHint": "YOLOv11 ONNX (640x640)",
                "device": "cpu",
            }

        def get_class_names(self):
            # Only 2 of 5 target classes trained
            return {0: "water_bodies", 1: "vegetation", 2: "watershed"}

        def predict(self, bgr_img, *, conf_threshold, iou_threshold):
            candidates = [
                {"classId": 0, "label": "water_bodies", "confidence": 0.88, "bbox": [10.0, 10.0, 40.0, 40.0]},
                {"classId": 1, "label": "vegetation", "confidence": 0.42, "bbox": [45.0, 45.0, 75.0, 75.0]},
            ]
            return [c for c in candidates if c["confidence"] >= conf_threshold]

        def release(self):
            pass

    # Build a real in-memory georeferenced RGB GeoTIFF
    tf = from_origin(438000.0, 2092000.0, 10.0, 10.0)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", height=80, width=80, count=3, dtype="uint8", crs="EPSG:32643", transform=tf
        ) as dst:
            dst.write(np.full((3, 80, 80), 128, dtype=np.uint8))
        geotiff_bytes = mem.read()

    yolo_manager.release()
    with patch.object(yolo_service, "_resolve_weights_file", return_value=dummy_weights), patch.object(
        yolo_service, "ONNXYOLOBackend", return_value=PartialMockBackend()
    ):
        # Raw GeoTIFF upload at conf_threshold=0.50 keeps only 0.88 detection & maps UTM box to WGS84
        res = client.post(
            "/api/yolo/detect-file?conf_threshold=0.50",
            content=geotiff_bytes,
            headers={"Content-Type": "image/tiff"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["imageDimensions"] == {"width": 80, "height": 80}
        assert body["count"] == 1
        assert body["detections"][0]["targetClassKey"] == "water_bodies"
        assert body["detections"][0]["geo"]["mode"] == "affine_crs"
        assert 18.0 < body["detections"][0]["geo"]["centerLat"] < 20.0

        # Class coverage must still honestly report the 3 untrained classes
        missing = [c["key"] for c in body["classCoverage"]["missingTargetClasses"]]
        assert set(missing) == {"garbage_waste", "encroachment", "drainage_systems"}

        # Release resets loaded state
        rel = client.post("/api/yolo/release")
        assert rel.status_code == 200
        assert rel.json()["released"] is True
        yolo_manager.release()


def test_yolo_detections_history_category_filter_and_evidence_upload_hook(tmp_path):
    """Verify GET /api/yolo/detections aggregates real runs, filters by category, and links POST /api/evidence."""
    yolo_manager.clear_detections()
    yolo_manager.release()

    # Empty state: 0 stats, never hardcoded
    empty_res = client.get("/api/yolo/detections").json()
    assert empty_res["summary"]["runsCount"] == 0
    assert empty_res["summary"]["totalDetections"] == 0
    assert empty_res["summary"]["avgConfidence"] is None
    assert all(c["count"] == 0 for c in empty_res["summary"]["countsByCategory"])

    dummy_weights = tmp_path / "multi_yolo11.onnx"
    dummy_weights.write_bytes(b"mock-onnx")

    class MultiClassMockBackend(YOLODetectorBackend):
        model_format = "onnx"

        def get_architecture_info(self):
            return {"backend": "onnxruntime", "format": "onnx", "task": "detect", "yolo11Verified": True, "device": "cpu"}

        def get_class_names(self):
            return {0: "water_bodies", 1: "garbage_waste", 2: "vegetation"}

        def predict(self, bgr_img, *, conf_threshold, iou_threshold):
            return [
                {"classId": 0, "label": "water_bodies", "confidence": 0.90, "bbox": [5.0, 5.0, 25.0, 25.0]},
                {"classId": 1, "label": "garbage_waste", "confidence": 0.75, "bbox": [30.0, 10.0, 50.0, 35.0]},
                {"classId": 2, "label": "vegetation", "confidence": 0.85, "bbox": [15.0, 40.0, 55.0, 60.0]},
            ]

        def release(self):
            pass

    # Sharp checkerboard image so Laplacian blur QA passes easily
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[::2, ::2] = 255
    ok, buf = cv2.imencode(".png", img)
    assert ok
    b64_img = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    with patch.object(yolo_service, "_resolve_weights_file", return_value=dummy_weights), patch.object(
        yolo_service, "ONNXYOLOBackend", return_value=MultiClassMockBackend()
    ):
        # Evidence upload triggers real YOLO detection automatically when weights exist
        ev_res = client.post(
            "/api/evidence",
            json={
                "village": "Ralegan Siddhi",
                "assetType": "Check Dam",
                "assetId": "Bund #04",
                "observation": "Clear check dam with vegetation",
                "photoBase64": b64_img,
                "gps": "18.9186, 74.4172",
            },
        )
        assert ev_res.status_code == 201
        ev_body = ev_res.json()
        assert ev_body["yoloStatus"] == "completed"
        assert len(ev_body["yoloDetections"]) == 3

        # Aggregated dashboard summary endpoint reflects actual detections
        hist_all = client.get("/api/yolo/detections").json()
        assert hist_all["summary"]["runsCount"] == 1
        assert hist_all["summary"]["totalDetections"] == 3
        assert hist_all["summary"]["geoReferencedCount"] == 3
        assert hist_all["summary"]["avgConfidence"] == pytest.approx(0.8333, abs=1e-3)

        by_key = {c["key"]: c["count"] for c in hist_all["summary"]["countsByCategory"]}
        assert by_key["water_bodies"] == 1
        assert by_key["garbage_waste"] == 1
        assert by_key["vegetation"] == 1
        assert by_key["encroachment"] == 0
        assert by_key["drainage_systems"] == 0

        # Category filter returns matching subset
        hist_garb = client.get("/api/yolo/detections?category=garbage_waste").json()
        assert hist_garb["filteredCount"] == 1
        assert hist_garb["detections"][0]["targetClassKey"] == "garbage_waste"

    client.delete("/api/yolo/detections")
    yolo_manager.release()
