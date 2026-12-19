# JalDrishti YOLOv11 Computer Vision Setup

## Current Repository Inspection

As inspected in [`yolo/data.yaml`](data.yaml):

- **Configured classes**: `0: watershed` (1 class only).
- **Trained weights on disk**: None (`.pt` or `.onnx` files are not checked into this repository).
- **Target environmental classes status**:
  1. `water_bodies` (*Water bodies*) — **Missing / Not trained**
  2. `garbage_waste` (*Garbage and waste accumulation*) — **Missing / Not trained**
  3. `encroachment` (*Encroachment*) — **Missing / Not trained**
  4. `vegetation` (*Vegetation*) — **Missing / Not trained**
  5. `drainage_systems` (*Drainage systems*) — **Missing / Not trained**

`backend/app/services/yolo_service.py` enforces strict weight and class-mapping inspection via `GET /api/yolo/status` and refuses to fabricate bounding boxes when weights or target classes are absent (returning HTTP `503 model_weights_missing`).

---

## Target Class Schema for Multi-Class YOLOv11 Training

Update `yolo/data.yaml` when preparing your labeled dataset:

```yaml
path: dataset
train: images/train
val: images/val

names:
  0: water_bodies
  1: garbage_waste
  2: encroachment
  3: vegetation
  4: drainage_systems
```

---

## Training & Exporting YOLOv11

1. Install PyTorch & Ultralytics (GPU CUDA or Apple Silicon MPS supported):

```bash
pip install ultralytics torch torchvision
```

2. Train YOLOv11 (`yolo11n.pt` / `yolo11s.pt`):

```bash
yolo detect train model=yolo11s.pt data=yolo/data.yaml imgsz=640 epochs=100 project=yolo/runs name=jaldrishti_v1
```

3. Deploy weights into JalDrishti using **either** format:
   - **PyTorch (`.pt`)**: Copy `best.pt` to `yolo/weights/best.pt` (or set `YOLO_WEIGHTS_PATH`), requires `ultralytics` + `torch`.
   - **ONNX (`.onnx`, zero-PyTorch CPU/GPU runtime supported out of the box via OpenCV DNN or `onnxruntime`)**:
     ```bash
     yolo export model=yolo/weights/best.pt format=onnx imgsz=640 simplify=True
     ```
     Place `best.onnx` in `yolo/weights/best.onnx` alongside `classes.json` (or `yolo/data.yaml` `names`).

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `YOLO_WEIGHTS_PATH` | Absolute/relative path to `.pt` or `.onnx` YOLOv11 weights | Auto-scans `yolo/weights/best.{pt,onnx}` |
| `YOLO_DATA_YAML` | Path to dataset YAML mapping class IDs to labels | `yolo/data.yaml` |
| `YOLO_CONF_THRESHOLD` | Default minimum confidence score (`0.01`–`0.99`) | `0.25` |
| `YOLO_DEVICE` | Accelerator preference (`auto`, `cuda`, `mps`, `cpu`) | `auto` (GPU when available, CPU fallback) |

---

## API Endpoints

- `GET /api/yolo/status`: Inspect weights path, YOLOv11 architecture verification, active accelerator (`cuda` / `mps` / `cpu`), `yolo/data.yaml` classes, and missing target classes.
- `POST /api/yolo/detect`: JSON inference accepting `imageBase64` (JPEG, PNG, GeoTIFF) or `satelliteProvider` + `(lat, lng, bbox, date)`, optional `gps`, `confThreshold`, `iouThreshold`, returning bounding boxes, labels, confidence scores, image dimensions, and WGS84 coordinates.
- `POST /api/yolo/detect-file`: Raw binary upload (`JPEG`/`PNG`/`GeoTIFF`) with `gps` / `bbox` / `conf_threshold` query parameters.
- `POST /api/yolo/release`: Unloads model weights and clears CUDA/CPU memory caches.
