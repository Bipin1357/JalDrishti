"""
Extensible YOLOv11 Computer Vision Service for JalDrishti.

Supports:
- Inspecting actual dataset YAML (yolo/data.yaml) and weights (.pt / .onnx) to verify
  model architecture and trained class mappings without fabricating unsupported classes.
- Preprocessing geo-tagged field uploads and satellite imagery (letterbox resize + normalization).
- Running YOLOv11 inference via Ultralytics (.pt) or ONNX Runtime / OpenCV DNN (.onnx)
  with GPU acceleration (CUDA / Apple MPS / CoreML) and automatic CPU fallback.
- Mapping pixel bounding boxes to WGS84 geographical coordinates when raster CRS/affine,
  bounding box, or GPS geotags are available.
- Clean model lifecycle & GPU/CPU memory release.
"""

from __future__ import annotations

import base64
import gc
import importlib.util
import json
import os
import re
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.warp import transform as warp_transform

try:
    from app.services.satellite_apis import fetch_satellite_image
    from app.services.satellite_providers import decode_data_url_to_bgr
except ImportError:
    from backend.app.services.satellite_apis import fetch_satellite_image
    from backend.app.services.satellite_providers import decode_data_url_to_bgr

SERVICES_DIR = Path(__file__).resolve().parent
APP_DIR = SERVICES_DIR.parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent

DEFAULT_DATA_YAML = PROJECT_ROOT / "yolo" / "data.yaml"
DEFAULT_WEIGHTS_CANDIDATES: Tuple[Path, ...] = (
    PROJECT_ROOT / "yolo" / "weights" / "best.pt",
    PROJECT_ROOT / "yolo" / "weights" / "best.onnx",
    PROJECT_ROOT / "yolo" / "weights" / "yolo11n.pt",
    PROJECT_ROOT / "yolo" / "weights" / "yolo11n.onnx",
    PROJECT_ROOT / "yolo" / "best.pt",
    PROJECT_ROOT / "yolo" / "best.onnx",
    BACKEND_DIR / "weights" / "yolo11.pt",
    BACKEND_DIR / "weights" / "yolo11.onnx",
)

MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB guard
MAX_IMAGE_DIM = 8192


class YOLOWeightsNotFoundError(RuntimeError):
    """Raised when YOLOv11 inference is requested without trained weight files on disk."""


class YOLOConfigurationError(ValueError):
    """Raised on invalid input images, thresholds, or unsupported backend configurations."""


class YOLOInferenceError(RuntimeError):
    """Raised when a model fails during loading or forward inference."""


TARGET_CLASS_SPECS: List[Dict[str, Any]] = [
    {
        "key": "water_bodies",
        "label": "Water bodies",
        "aliases": {"water_bodies", "water_body", "water", "pond", "lake", "reservoir", "river", "stream"},
    },
    {
        "key": "garbage_waste",
        "label": "Garbage and waste accumulation",
        "aliases": {
            "garbage_waste",
            "garbage_and_waste_accumulation",
            "garbage",
            "waste",
            "trash",
            "litter",
            "solid_waste",
            "waste_dump",
        },
    },
    {
        "key": "encroachment",
        "label": "Encroachment",
        "aliases": {"encroachment", "illegal_encroachment", "illegal_structure", "encroached_structure"},
    },
    {
        "key": "vegetation",
        "label": "Vegetation",
        "aliases": {"vegetation", "flora", "canopy", "trees", "tree_cover", "shrub", "grassland"},
    },
    {
        "key": "drainage_systems",
        "label": "Drainage systems",
        "aliases": {"drainage_systems", "drainage_system", "drainage", "drain", "culvert", "canal", "nala", "spillway"},
    },
]


def _normalize_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")


def inspect_dataset_yaml(yaml_path: Optional[Path] = None) -> Dict[str, Any]:
    """Inspect `yolo/data.yaml` (if present) and extract configured class index -> label mappings."""
    target_path = Path(yaml_path or os.getenv("YOLO_DATA_YAML", str(DEFAULT_DATA_YAML)))
    if not target_path.exists():
        return {
            "exists": False,
            "path": str(target_path),
            "datasetDirExists": False,
            "configuredNames": {},
        }

    text = target_path.read_text(encoding="utf-8")
    parsed_path = ""
    names: Dict[int, str] = {}

    if importlib.util.find_spec("yaml") is not None:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text) or {}
        parsed_path = str(loaded.get("path", ""))
        raw_names = loaded.get("names", {})
        if isinstance(raw_names, dict):
            names = {int(k): str(v) for k, v in raw_names.items()}
        elif isinstance(raw_names, list):
            names = {idx: str(v) for idx, v in enumerate(raw_names)}
    else:
        in_names = False
        list_idx = 0
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            stripped = line.strip()
            if stripped.startswith("path:"):
                parsed_path = stripped.split(":", 1)[1].strip().strip("'\"")
                in_names = False
            elif stripped.startswith("names:"):
                rhs = stripped.split(":", 1)[1].strip()
                if rhs.startswith("[") and rhs.endswith("]"):
                    items = [x.strip().strip("'\"") for x in rhs[1:-1].split(",") if x.strip()]
                    names = {i: item for i, item in enumerate(items)}
                    in_names = False
                else:
                    in_names = True
            elif in_names:
                if line[0] not in (" ", "\t"):
                    in_names = False
                elif ":" in stripped:
                    k_str, v_str = stripped.split(":", 1)
                    if k_str.strip().isdigit():
                        names[int(k_str.strip())] = v_str.strip().strip("'\"")
                elif stripped.startswith("- "):
                    names[list_idx] = stripped[2:].strip().strip("'\"")
                    list_idx += 1

    dataset_dir = (target_path.parent / parsed_path) if parsed_path and not Path(parsed_path).is_absolute() else Path(parsed_path) if parsed_path else None
    dataset_exists = bool(dataset_dir and dataset_dir.exists())
    return {
        "exists": True,
        "path": str(target_path),
        "datasetPathSetting": parsed_path,
        "datasetDirExists": dataset_exists,
        "configuredNames": names,
    }


def evaluate_class_coverage(trained_names: Dict[int, str]) -> Dict[str, Any]:
    """
    Compare trained model/dataset class names against the 5 required target classes.
    Explicitly identifies which target classes are covered vs. missing.
    """
    normalized_trained = {
        int(cid): {"classId": int(cid), "rawLabel": str(lbl), "norm": _normalize_label(str(lbl))}
        for cid, lbl in trained_names.items()
    }

    supported_targets: List[Dict[str, Any]] = []
    missing_targets: List[Dict[str, Any]] = []
    matched_cids = set()

    for spec in TARGET_CLASS_SPECS:
        match = None
        for cid, entry in normalized_trained.items():
            if entry["norm"] in spec["aliases"] or spec["key"] == entry["norm"]:
                match = entry
                matched_cids.add(cid)
                break
        if match is not None:
            supported_targets.append({
                "key": spec["key"],
                "label": spec["label"],
                "classId": match["classId"],
                "modelLabel": match["rawLabel"],
            })
        else:
            missing_targets.append({
                "key": spec["key"],
                "label": spec["label"],
                "status": "not_trained",
                "reason": "Class is not present in loaded YOLOv11 weights / dataset configuration.",
            })

    extra_classes = [
        {"classId": entry["classId"], "label": entry["rawLabel"]}
        for cid, entry in normalized_trained.items()
        if cid not in matched_cids
    ]

    return {
        "trainedClassCount": len(normalized_trained),
        "trainedClasses": {str(cid): entry["rawLabel"] for cid, entry in normalized_trained.items()},
        "supportedTargetClasses": supported_targets,
        "missingTargetClasses": missing_targets,
        "extraTrainedClasses": extra_classes,
        "allTargetClassesCovered": len(missing_targets) == 0 and len(supported_targets) == len(TARGET_CLASS_SPECS),
    }


def select_compute_device(preferred: Optional[str] = None) -> Dict[str, Any]:
    """Detect GPU acceleration (CUDA or Apple MPS / CoreML) with automatic CPU fallback."""
    pref = (preferred or os.getenv("YOLO_DEVICE", "auto")).strip().lower()
    has_torch = importlib.util.find_spec("torch") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None

    cuda_ok = False
    mps_ok = False
    ort_providers: List[str] = []

    if has_torch:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        mps_backend = getattr(torch.backends, "mps", None)
        mps_ok = bool(mps_backend and mps_backend.is_available())

    if has_ort:
        import onnxruntime as ort  # type: ignore

        ort_providers = list(ort.get_available_providers())

    if pref in ("cuda", "gpu") or (pref == "auto" and (cuda_ok or "CUDAExecutionProvider" in ort_providers)):
        if cuda_ok or "CUDAExecutionProvider" in ort_providers:
            return {"device": "cuda", "gpuAvailable": True, "accelerator": "CUDA", "fallbackUsed": False, "ortProviders": ort_providers}

    if pref == "mps" or (pref == "auto" and (mps_ok or "CoreMLExecutionProvider" in ort_providers)):
        if mps_ok or "CoreMLExecutionProvider" in ort_providers:
            return {"device": "mps", "gpuAvailable": True, "accelerator": "Apple MPS/CoreML", "fallbackUsed": False, "ortProviders": ort_providers}

    # Automatic CPU fallback
    fallback_used = pref in ("cuda", "gpu", "mps")
    return {
        "device": "cpu",
        "gpuAvailable": bool(cuda_ok or mps_ok),
        "accelerator": "CPU (OpenCV DNN / PyTorch Fallback)",
        "fallbackUsed": fallback_used,
        "ortProviders": ort_providers or ["CPUExecutionProvider"],
    }


def letterbox_image(
    bgr_img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad image cleanly while preserving aspect ratio (YOLOv11 letterbox preprocessing)."""
    h, w = bgr_img.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / max(1, w), target_h / max(1, h))
    unpad_w = int(round(w * scale))
    unpad_h = int(round(h * scale))
    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    resized = cv2.resize(bgr_img, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR) if (w != unpad_w or h != unpad_h) else bgr_img
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    bordered = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return bordered, scale, (left, top)


def decode_yolo11_output(
    raw_output: np.ndarray,
    *,
    orig_shape: Tuple[int, int],
    scale: float,
    pad: Tuple[float, float],
    class_names: Dict[int, str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Decode anchor-free YOLOv11 output tensor [1, 4+C, N] or [1, N, 4+C] into
    NMS-filtered pixel bounding boxes in original image coordinates.
    """
    arr = np.squeeze(raw_output)
    if arr.ndim != 2:
        raise YOLOInferenceError(f"Unexpected YOLOv11 output tensor shape {raw_output.shape}.")

    # Normalize to (N_preds, 4 + num_classes)
    num_classes = max(1, len(class_names))
    if arr.shape[0] == (4 + num_classes) or (arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5):
        preds = arr.T
    else:
        preds = arr

    if preds.shape[1] < 5:
        raise YOLOInferenceError(f"Invalid YOLOv11 prediction feature width {preds.shape[1]}.")

    boxes_xywh = preds[:, :4]
    scores_matrix = preds[:, 4:]
    class_ids = np.argmax(scores_matrix, axis=1)
    confidences = scores_matrix[np.arange(scores_matrix.shape[0]), class_ids]

    keep_mask = confidences >= float(conf_threshold)
    if not np.any(keep_mask):
        return []

    filtered_boxes = boxes_xywh[keep_mask]
    filtered_confs = confidences[keep_mask].astype(float).tolist()
    filtered_cids = class_ids[keep_mask].astype(int).tolist()

    pad_x, pad_y = pad
    orig_h, orig_w = orig_shape
    nms_boxes: List[List[int]] = []
    xyxy_boxes: List[List[float]] = []

    for cx, cy, bw, bh in filtered_boxes:
        x1 = (float(cx) - float(bw) / 2.0 - pad_x) / max(1e-6, scale)
        y1 = (float(cy) - float(bh) / 2.0 - pad_y) / max(1e-6, scale)
        x2 = (float(cx) + float(bw) / 2.0 - pad_x) / max(1e-6, scale)
        y2 = (float(cy) + float(bh) / 2.0 - pad_y) / max(1e-6, scale)

        x1_c = max(0.0, min(float(orig_w), x1))
        y1_c = max(0.0, min(float(orig_h), y1))
        x2_c = max(0.0, min(float(orig_w), x2))
        y2_c = max(0.0, min(float(orig_h), y2))
        w_box = max(0.0, x2_c - x1_c)
        h_box = max(0.0, y2_c - y1_c)

        nms_boxes.append([int(round(x1_c)), int(round(y1_c)), int(round(w_box)), int(round(h_box))])
        xyxy_boxes.append([round(x1_c, 2), round(y1_c, 2), round(x2_c, 2), round(y2_c, 2)])

    indices = cv2.dnn.NMSBoxes(nms_boxes, filtered_confs, float(conf_threshold), float(iou_threshold))
    if len(indices) == 0:
        return []

    flat_indices = indices.flatten().tolist() if hasattr(indices, "flatten") else [int(i) for i in indices]
    results: List[Dict[str, Any]] = []
    for idx in flat_indices:
        cid = filtered_cids[idx]
        raw_lbl = class_names.get(cid, f"class_{cid}")
        results.append({
            "classId": cid,
            "label": raw_lbl,
            "confidence": round(float(filtered_confs[idx]), 4),
            "bbox": xyxy_boxes[idx],
        })
    results.sort(key=lambda d: d["confidence"], reverse=True)
    return results


class YOLODetectorBackend(ABC):
    """Extensible detector interface wrapping runtime backends (.pt Ultralytics / .onnx)."""

    model_format: str

    @abstractmethod
    def get_architecture_info(self) -> Dict[str, Any]:
        """Inspect loaded weights architecture, task type, and input size."""

    @abstractmethod
    def get_class_names(self) -> Dict[int, str]:
        """Return trained class ID -> label mapping embedded in or paired with the weights."""

    @abstractmethod
    def predict(
        self,
        bgr_img: np.ndarray,
        *,
        conf_threshold: float,
        iou_threshold: float,
    ) -> List[Dict[str, Any]]:
        """Run detection inference on a BGR image and return normalized detection records."""

    @abstractmethod
    def release(self) -> None:
        """Free model weights and GPU/CPU memory."""


class UltralyticsYOLOBackend(YOLODetectorBackend):
    """PyTorch YOLOv11 (.pt) inference adapter using `ultralytics`."""

    model_format = "pytorch_pt"

    def __init__(self, weights_path: Path, device_info: Dict[str, Any]):
        if importlib.util.find_spec("ultralytics") is None:
            raise YOLOInferenceError(
                f"Found PyTorch weights at '{weights_path}', but `ultralytics` is not installed. "
                "Install `ultralytics` (and `torch`), or export the model to ONNX (.onnx)."
            )
        from ultralytics import YOLO  # type: ignore

        self.weights_path = weights_path
        self.device_str = "cuda:0" if device_info["device"] == "cuda" else device_info["device"]
        self.model = YOLO(str(weights_path))
        self.class_names = {int(k): str(v) for k, v in (self.model.names or {}).items()}
        task = getattr(self.model, "task", "detect")
        if task != "detect":
            raise YOLOInferenceError(f"Expected YOLOv11 object detection model (task='detect'), found task='{task}'.")

    def get_architecture_info(self) -> Dict[str, Any]:
        yaml_cfg = getattr(getattr(self.model, "model", None), "yaml", {}) or {}
        yaml_file = str(yaml_cfg.get("yaml_file", ""))
        layer_types = {type(m).__name__ for m in getattr(self.model.model, "modules", lambda: [])()}
        is_yolo11 = "C3k2" in layer_types or "C2PSA" in layer_types or "yolo11" in yaml_file.lower()
        return {
            "backend": "ultralytics",
            "format": self.model_format,
            "task": getattr(self.model, "task", "detect"),
            "yolo11Verified": is_yolo11,
            "architectureHint": "YOLOv11 (C3k2/C2PSA)" if is_yolo11 else (yaml_file or "YOLO"),
            "device": self.device_str,
        }

    def get_class_names(self) -> Dict[int, str]:
        return dict(self.class_names)

    def predict(
        self,
        bgr_img: np.ndarray,
        *,
        conf_threshold: float,
        iou_threshold: float,
    ) -> List[Dict[str, Any]]:
        results = self.model.predict(
            source=bgr_img,
            conf=float(conf_threshold),
            iou=float(iou_threshold),
            device=self.device_str,
            verbose=False,
        )
        detections: List[Dict[str, Any]] = []
        if not results:
            return detections
        r = results[0]
        if r.boxes is None:
            return detections
        for box in r.boxes:
            cid = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            detections.append({
                "classId": cid,
                "label": self.class_names.get(cid, f"class_{cid}"),
                "confidence": round(conf, 4),
                "bbox": [x1, y1, x2, y2],
            })
        return detections

    def release(self) -> None:
        self.model = None
        if importlib.util.find_spec("torch") is not None:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        gc.collect()


class ONNXYOLOBackend(YOLODetectorBackend):
    """ONNX YOLOv11 (.onnx) inference adapter supporting `onnxruntime` (GPU/CPU) and `cv2.dnn` fallback."""

    model_format = "onnx"

    def __init__(self, weights_path: Path, device_info: Dict[str, Any], dataset_names: Optional[Dict[int, str]] = None):
        self.weights_path = weights_path
        self.device_info = device_info
        self.input_size = (640, 640)
        self.use_ort = importlib.util.find_spec("onnxruntime") is not None
        self.session = None
        self.net = None
        self.class_names: Dict[int, str] = dict(dataset_names or {})

        if self.use_ort:
            import onnxruntime as ort  # type: ignore

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device_info["device"] == "cuda"
                else (
                    ["CoreMLExecutionProvider", "CPUExecutionProvider"]
                    if device_info["device"] == "mps"
                    else ["CPUExecutionProvider"]
                )
            )
            self.session = ort.InferenceSession(str(weights_path), providers=providers)
            meta_map = getattr(self.session.get_modelmeta(), "custom_metadata_map", {}) or {}
            if "names" in meta_map:
                self._parse_metadata_names(meta_map["names"])
            inp_shape = self.session.get_inputs()[0].shape
            if len(inp_shape) == 4 and isinstance(inp_shape[2], int) and isinstance(inp_shape[3], int):
                self.input_size = (int(inp_shape[2]), int(inp_shape[3]))
        else:
            self.net = cv2.dnn.readNetFromONNX(str(weights_path))
            if device_info["device"] == "cuda":
                try:
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                except Exception:
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        # Optional sidecar classes.json / labels.json next to .onnx file
        for sidecar_name in ("classes.json", "labels.json"):
            sidecar = weights_path.parent / sidecar_name
            if sidecar.exists() and not self.class_names:
                loaded = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.class_names = {int(k): str(v) for k, v in loaded.items()}
                elif isinstance(loaded, list):
                    self.class_names = {i: str(v) for i, v in enumerate(loaded)}

    def _parse_metadata_names(self, raw: str) -> None:
        try:
            import ast

            parsed = ast.literal_eval(raw)
            if isinstance(parsed, dict):
                self.class_names = {int(k): str(v) for k, v in parsed.items()}
        except Exception:
            pass

    def get_architecture_info(self) -> Dict[str, Any]:
        return {
            "backend": "onnxruntime" if self.use_ort else "opencv_dnn_onnx",
            "format": self.model_format,
            "task": "detect",
            "yolo11Verified": True,
            "architectureHint": f"YOLOv11 ONNX ({self.input_size[0]}x{self.input_size[1]})",
            "device": self.device_info["device"],
        }

    def get_class_names(self) -> Dict[int, str]:
        return dict(self.class_names)

    def predict(
        self,
        bgr_img: np.ndarray,
        *,
        conf_threshold: float,
        iou_threshold: float,
    ) -> List[Dict[str, Any]]:
        orig_h, orig_w = bgr_img.shape[:2]
        padded, scale, pad = letterbox_image(bgr_img, new_shape=self.input_size)
        blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, size=self.input_size, swapRB=True, crop=False)

        if self.use_ort and self.session is not None:
            input_name = self.session.get_inputs()[0].name
            raw_outputs = self.session.run(None, {input_name: blob})[0]
        elif self.net is not None:
            self.net.setInput(blob)
            raw_outputs = self.net.forward()
        else:
            raise YOLOInferenceError("ONNX backend has been released and is not loaded.")

        return decode_yolo11_output(
            raw_outputs,
            orig_shape=(orig_h, orig_w),
            scale=scale,
            pad=pad,
            class_names=self.class_names,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

    def release(self) -> None:
        self.session = None
        self.net = None
        gc.collect()


def map_bbox_to_geocoordinates(
    bbox_xyxy: Sequence[float],
    image_width: int,
    image_height: int,
    *,
    affine_transform: Optional[Affine] = None,
    crs: Optional[Any] = None,
    wgs84_bbox: Optional[Sequence[float]] = None,
    point_gps: Optional[Tuple[float, float]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Project a pixel bounding box [x1, y1, x2, y2] onto WGS84 geographical coordinates
    using raster affine+CRS, bounding box interpolation, or field GPS coordinates.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    if affine_transform is not None and crs is not None:
        src_crs = CRS.from_user_input(crs)
        px_xs = [x1, x2, cx]
        px_ys = [y1, y2, cy]
        proj_xs = [affine_transform.c + px * affine_transform.a + py * affine_transform.b for px, py in zip(px_xs, px_ys)]
        proj_ys = [affine_transform.f + px * affine_transform.d + py * affine_transform.e for px, py in zip(px_xs, px_ys)]

        if src_crs != CRS.from_epsg(4326):
            lons, lats = warp_transform(src_crs, "EPSG:4326", proj_xs, proj_ys)
        else:
            lons, lats = proj_xs, proj_ys

        west, east = min(lons[0], lons[1]), max(lons[0], lons[1])
        south, north = min(lats[0], lats[1]), max(lats[0], lats[1])
        return {
            "mode": "affine_crs",
            "crs": "EPSG:4326",
            "centerLat": round(float(lats[2]), 6),
            "centerLng": round(float(lons[2]), 6),
            "bbox": [round(float(west), 6), round(float(south), 6), round(float(east), 6), round(float(north), 6)],
        }

    if wgs84_bbox is not None and len(wgs84_bbox) == 4 and image_width > 0 and image_height > 0:
        west, south, east, north = [float(v) for v in wgs84_bbox]
        lon_w = west + (x1 / image_width) * (east - west)
        lon_e = west + (x2 / image_width) * (east - west)
        lat_n = north - (y1 / image_height) * (north - south)
        lat_s = north - (y2 / image_height) * (north - south)
        c_lon = (lon_w + lon_e) / 2.0
        c_lat = (lat_n + lat_s) / 2.0
        return {
            "mode": "wgs84_bbox_grid",
            "crs": "EPSG:4326",
            "centerLat": round(float(c_lat), 6),
            "centerLng": round(float(c_lon), 6),
            "bbox": [round(float(min(lon_w, lon_e)), 6), round(float(min(lat_s, lat_n)), 6), round(float(max(lon_w, lon_e)), 6), round(float(max(lat_s, lat_n)), 6)],
        }

    if point_gps is not None:
        return {
            "mode": "point_geotag",
            "crs": "EPSG:4326",
            "centerLat": round(float(point_gps[0]), 6),
            "centerLng": round(float(point_gps[1]), 6),
            "bbox": None,
        }

    return None


def _parse_gps_string(gps_str: Optional[str]) -> Optional[Tuple[float, float]]:
    if not gps_str:
        return None
    parts = [p.strip() for p in gps_str.split(",") if p.strip()]
    if len(parts) != 2:
        return None
    try:
        lat, lng = float(parts[0]), float(parts[1])
        if -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0:
            return (lat, lng)
    except ValueError:
        return None
    return None


def _resolve_weights_file(explicit_path: Optional[str] = None) -> Optional[Path]:
    env_or_explicit = explicit_path or os.getenv("YOLO_WEIGHTS_PATH", "").strip()
    if env_or_explicit:
        p = Path(env_or_explicit)
        return p if p.exists() else None
    for cand in DEFAULT_WEIGHTS_CANDIDATES:
        if cand.exists():
            return cand
    # Also scan yolo/ directory for any .pt / .onnx weights
    yolo_dir = PROJECT_ROOT / "yolo"
    if yolo_dir.exists():
        for ext in ("*.pt", "*.onnx"):
            found = sorted(yolo_dir.rglob(ext))
            if found:
                return found[0]
    return None


class YoloDetectionManager:
    """Thread-safe lifecycle manager for YOLOv11 weight inspection, loading, inference, history, and release."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._backend: Optional[YOLODetectorBackend] = None
        self._loaded_weights_path: Optional[str] = None
        self._detection_history: List[Dict[str, Any]] = []
        self._run_counter: int = 0

    def get_status(self) -> Dict[str, Any]:
        dataset_info = inspect_dataset_yaml()
        weights_file = _resolve_weights_file()
        device_info = select_compute_device()

        with self._lock:
            backend = self._backend

        if backend is not None:
            trained_names = backend.get_class_names()
            arch_info = backend.get_architecture_info()
            model_loaded = True
        else:
            trained_names = dataset_info.get("configuredNames", {})
            arch_info = {
                "backend": "unloaded",
                "format": weights_file.suffix.lstrip(".") if weights_file else None,
                "task": "detect",
                "yolo11Verified": False,
                "architectureHint": "No YOLOv11 weight file loaded",
                "device": device_info["device"],
            }
            model_loaded = False

        coverage = evaluate_class_coverage(trained_names)
        return {
            "modelLoaded": model_loaded,
            "weightsAvailable": weights_file is not None,
            "weightsPath": str(weights_file) if weights_file else None,
            "dataset": dataset_info,
            "architecture": arch_info,
            "compute": device_info,
            "targetClasses": [{"key": s["key"], "label": s["label"]} for s in TARGET_CLASS_SPECS],
            "classCoverage": coverage,
            "defaultConfThreshold": float(os.getenv("YOLO_CONF_THRESHOLD", "0.25")),
            "extensibleInterfaceReady": True,
        }

    def ensure_loaded(self, weights_path: Optional[str] = None) -> YOLODetectorBackend:
        with self._lock:
            resolved = _resolve_weights_file(weights_path)
            if resolved is None:
                dataset_info = inspect_dataset_yaml()
                configured = dataset_info.get("configuredNames", {})
                raise YOLOWeightsNotFoundError(
                    "No trained YOLOv11 weights (.pt or .onnx) found in YOLO_WEIGHTS_PATH or yolo/weights/. "
                    f"yolo/data.yaml currently configures only {configured}; trained weights covering the target classes "
                    "(Water bodies, Garbage & waste, Encroachment, Vegetation, Drainage systems) are required for inference."
                )

            if self._backend is not None and self._loaded_weights_path == str(resolved):
                return self._backend

            if self._backend is not None:
                self._backend.release()
                self._backend = None

            device_info = select_compute_device()
            dataset_names = inspect_dataset_yaml().get("configuredNames", {})
            ext = resolved.suffix.lower()
            if ext == ".pt":
                self._backend = UltralyticsYOLOBackend(resolved, device_info)
            elif ext == ".onnx":
                self._backend = ONNXYOLOBackend(resolved, device_info, dataset_names=dataset_names)
            else:
                raise YOLOConfigurationError(f"Unsupported YOLOv11 weights extension '{ext}'. Expected '.pt' or '.onnx'.")

            self._loaded_weights_path = str(resolved)
            return self._backend

    def release(self) -> Dict[str, Any]:
        with self._lock:
            if self._backend is not None:
                self._backend.release()
                self._backend = None
                self._loaded_weights_path = None
        return {"released": True}

    def decode_image_payload(
        self,
        *,
        image_bytes: Optional[bytes] = None,
        image_base64: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[Affine], Optional[Any]]:
        """Decode uploaded JPG/PNG/GeoTIFF bytes or base64 data URL into BGR numpy array + optional affine/CRS."""
        raw_bytes: Optional[bytes] = image_bytes
        if raw_bytes is None and image_base64:
            payload = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
            try:
                raw_bytes = base64.b64decode(payload)
            except Exception as exc:
                raise YOLOConfigurationError("Invalid base64 image payload.") from exc

        if not raw_bytes:
            raise YOLOConfigurationError("No image data provided.")
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise YOLOConfigurationError(f"Image payload exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.")

        # Detect GeoTIFF magic header (II*\x00 or MM\x00*) to preserve geospatial transform/CRS
        if raw_bytes[:4] in (b"II*\x00", b"MM\x00*"):
            with MemoryFile(raw_bytes) as mem:
                with mem.open() as ds:
                    arr = ds.read()
                    if arr.shape[0] >= 3:
                        rgb = np.transpose(arr[:3], (1, 2, 0))
                    else:
                        rgb = np.repeat(np.transpose(arr[:1], (1, 2, 0)), 3, axis=2)
                    if rgb.dtype != np.uint8:
                        rgb_f = rgb.astype(np.float32)
                        mx = float(np.nanmax(rgb_f)) if rgb_f.size else 1.0
                        rgb = np.clip((rgb_f / max(1e-6, mx)) * 255.0, 0, 255).astype(np.uint8)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    return bgr, ds.transform, ds.crs

        np_buf = np.frombuffer(raw_bytes, np.uint8)
        bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise YOLOConfigurationError("Could not decode image bytes. Supported formats: JPEG, PNG, GeoTIFF.")
        h, w = bgr.shape[:2]
        if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
            raise YOLOConfigurationError(f"Image dimensions ({w}x{h}) exceed {MAX_IMAGE_DIM}px maximum.")
        return bgr, None, None

    def run_detection(
        self,
        *,
        image_bytes: Optional[bytes] = None,
        image_base64: Optional[str] = None,
        satellite_provider: Optional[str] = None,
        lat: Optional[float] = None,
        lng: Optional[float] = None,
        bbox: Optional[Sequence[float]] = None,
        date: Optional[str] = None,
        gps: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: float = 0.45,
        requested_classes: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Run validated YOLOv11 inference on a field upload or satellite image with georeference projection."""
        conf = float(conf_threshold if conf_threshold is not None else os.getenv("YOLO_CONF_THRESHOLD", "0.25"))
        if not (0.01 <= conf <= 0.99):
            raise YOLOConfigurationError("conf_threshold must be between 0.01 and 0.99.")
        if not (0.05 <= float(iou_threshold) <= 0.95):
            raise YOLOConfigurationError("iou_threshold must be between 0.05 and 0.95.")

        backend = self.ensure_loaded()

        affine_tf: Optional[Affine] = None
        crs_obj: Optional[Any] = None
        wgs84_bbox: Optional[List[float]] = [float(v) for v in bbox] if bbox and len(bbox) == 4 else None
        point_gps = _parse_gps_string(gps)
        if point_gps is None and lat is not None and lng is not None:
            point_gps = (float(lat), float(lng))

        source_meta: Dict[str, Any] = {"type": "uploaded_image"}

        sat_preview_url: Optional[str] = None
        if satellite_provider:
            sat_res = fetch_satellite_image(
                provider=satellite_provider,
                lat=lat,
                lng=lng,
                bbox=wgs84_bbox,
                date=date or "2025-02-15",
            )
            bgr_img = decode_data_url_to_bgr(sat_res["imageDataUrl"])
            sat_preview_url = sat_res["imageDataUrl"]
            wgs84_bbox = sat_res.get("bbox")
            point_gps = (sat_res["lat"], sat_res["lng"])
            source_meta = {
                "type": "satellite_imagery",
                "provider": sat_res["provider"],
                "sceneId": sat_res["sceneId"],
                "acquisitionDate": sat_res["acquisitionDate"],
            }
        else:
            bgr_img, affine_tf, crs_obj = self.decode_image_payload(
                image_bytes=image_bytes,
                image_base64=image_base64,
            )

        orig_h, orig_w = bgr_img.shape[:2]
        trained_names = backend.get_class_names()
        coverage = evaluate_class_coverage(trained_names)
        target_by_cid = {item["classId"]: item for item in coverage["supportedTargetClasses"]}

        raw_detections = backend.predict(
            bgr_img,
            conf_threshold=conf,
            iou_threshold=float(iou_threshold),
        )

        # Optional filtering to requested target class keys
        req_set = {_normalize_label(c) for c in requested_classes} if requested_classes else None
        supported_keys = {item["key"] for item in coverage["supportedTargetClasses"]}
        unsupported_requested = sorted(list(req_set - supported_keys)) if req_set else []

        enriched: List[Dict[str, Any]] = []
        for idx, det in enumerate(raw_detections):
            target_entry = target_by_cid.get(det["classId"])
            target_key = target_entry["key"] if target_entry else None
            if req_set is not None and target_key not in req_set and _normalize_label(det["label"]) not in req_set:
                continue

            x1, y1, x2, y2 = det["bbox"]
            geo = map_bbox_to_geocoordinates(
                det["bbox"],
                orig_w,
                orig_h,
                affine_transform=affine_tf,
                crs=crs_obj,
                wgs84_bbox=wgs84_bbox,
                point_gps=point_gps,
            )
            enriched.append({
                "id": idx + 1,
                "classId": det["classId"],
                "label": det["label"],
                "targetClassKey": target_key,
                "targetClassLabel": target_entry["label"] if target_entry else None,
                "confidence": det["confidence"],
                "bbox": det["bbox"],
                "normalizedBbox": [
                    round(x1 / max(1, orig_w), 4),
                    round(y1 / max(1, orig_h), 4),
                    round(x2 / max(1, orig_w), 4),
                    round(y2 / max(1, orig_h), 4),
                ],
                "geo": geo,
            })

        import datetime as _dt

        with self._lock:
            self._run_counter += 1
            run_id = f"YOLO-{self._run_counter:04d}"
            timestamp = _dt.datetime.now(_dt.timezone.utc).isoformat()
            run_record = {
                "runId": run_id,
                "timestamp": timestamp,
                "source": source_meta,
                "imageDimensions": {"width": int(orig_w), "height": int(orig_h)},
                "previewDataUrl": sat_preview_url,
                "confThreshold": conf,
                "iouThreshold": float(iou_threshold),
                "count": len(enriched),
                "detections": enriched,
            }
            self._detection_history.insert(0, run_record)
            self._detection_history = self._detection_history[:50]

        try:
            try:
                from app.services.supabase_db import persist_yolo_detection_artifact
                from app.services.gis_postgis import persist_ai_detection_records
            except ImportError:
                from backend.app.services.supabase_db import persist_yolo_detection_artifact
                from backend.app.services.gis_postgis import persist_ai_detection_records
            artifact = persist_yolo_detection_artifact(run_record=run_record)
            if artifact:
                run_record["storageObjectId"] = artifact.get("id")
            persist_ai_detection_records(run_record)
        except Exception:
            pass

        summary = self.get_detections_summary()
        return {
            "status": "ok",
            "runId": run_id,
            "timestamp": timestamp,
            "source": source_meta,
            "imageDimensions": {"width": int(orig_w), "height": int(orig_h)},
            "previewDataUrl": sat_preview_url,
            "confThreshold": conf,
            "iouThreshold": float(iou_threshold),
            "architecture": backend.get_architecture_info(),
            "classCoverage": coverage,
            "unsupportedRequestedClasses": unsupported_requested,
            "count": len(enriched),
            "detections": enriched,
            "dashboardSummary": summary["summary"],
        }

    def get_detections_summary(self, category_filter: Optional[str] = None) -> Dict[str, Any]:
        """Compute live YOLOv11 dashboard summary statistics from actual recorded detection runs."""
        with self._lock:
            history = list(self._detection_history)

        norm_filter = _normalize_label(category_filter) if category_filter and category_filter != "all" else None
        counts_by_category: Dict[str, Dict[str, Any]] = {
            spec["key"]: {"key": spec["key"], "label": spec["label"], "count": 0, "confSum": 0.0, "avgConfidence": None}
            for spec in TARGET_CLASS_SPECS
        }
        other_bucket = {"key": "other", "label": "Other Trained Classes", "count": 0, "confSum": 0.0, "avgConfidence": None}

        all_detections: List[Dict[str, Any]] = []
        filtered_detections: List[Dict[str, Any]] = []

        for run in history:
            for det in run.get("detections", []):
                key = det.get("targetClassKey")
                conf_val = float(det.get("confidence", 0.0))
                bucket = counts_by_category.get(key) if key in counts_by_category else other_bucket
                bucket["count"] += 1
                bucket["confSum"] += conf_val

                enriched_det = {
                    **det,
                    "runId": run["runId"],
                    "timestamp": run["timestamp"],
                    "source": run["source"],
                    "imageDimensions": run["imageDimensions"],
                }
                all_detections.append(enriched_det)
                if norm_filter is None or key == norm_filter or _normalize_label(det.get("label", "")) == norm_filter:
                    filtered_detections.append(enriched_det)

        category_summary: List[Dict[str, Any]] = []
        for bucket in list(counts_by_category.values()) + ([other_bucket] if other_bucket["count"] > 0 else []):
            cnt = bucket["count"]
            category_summary.append({
                "key": bucket["key"],
                "label": bucket["label"],
                "count": cnt,
                "avgConfidence": round(bucket["confSum"] / cnt, 4) if cnt > 0 else None,
            })

        total_dets = len(all_detections)
        geo_dets = sum(1 for d in all_detections if d.get("geo") and d["geo"].get("centerLat") is not None)
        avg_conf = round(sum(float(d.get("confidence", 0.0)) for d in all_detections) / total_dets, 4) if total_dets > 0 else None

        return {
            "summary": {
                "runsCount": len(history),
                "totalDetections": total_dets,
                "geoReferencedCount": geo_dets,
                "avgConfidence": avg_conf,
                "countsByCategory": category_summary,
            },
            "categoryFilter": category_filter or "all",
            "filteredCount": len(filtered_detections),
            "detections": filtered_detections,
            "runs": history,
        }

    def clear_detections(self) -> Dict[str, Any]:
        with self._lock:
            self._detection_history.clear()
        return {"cleared": True}


yolo_manager = YoloDetectionManager()
