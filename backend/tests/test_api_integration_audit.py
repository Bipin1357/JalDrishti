"""
Complete Frontend-Backend API Contract & Cross-Module Integration Audit Tests:
- OpenAPI route coverage for every endpoint consumed by src/ frontend components
- Route parity between `backend/app/main.py` and `backend/main.py`
- CORS preflight & origin header verification for localhost:5501 and *.vercel.app
- Dynamic non-fabricated /api/metrics and /api/analysis responses reflecting live submissions
- End-to-end cross-module flow: Evidence upload -> Storage sync -> GIS GeoJSON -> Metrics & Analysis
"""

from __future__ import annotations

import base64
import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, evidence_db  # noqa: E402
from app.services import gis_postgis, supabase_db, supabase_storage  # noqa: E402

client = TestClient(app)


def _sharp_png_b64() -> str:
    yy, xx = np.mgrid[0:128, 0:128]
    pattern = (((xx // 4) + (yy // 4)) % 2) * 180 + 35
    img = np.stack([pattern, (pattern * 0.8).astype(np.uint8), (220 - pattern // 2)], axis=-1).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return f"data:image/png;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


@pytest.fixture()
def isolate_audit_state():
    orig_ev = copy.deepcopy(evidence_db)
    orig_reg = copy.deepcopy(gis_postgis._evidence_registry)
    orig_objs = copy.deepcopy(supabase_storage._local_storage_objects)
    orig_blobs = dict(supabase_storage._local_storage_blobs)
    orig_spec = copy.deepcopy(supabase_db._local_spectral_results)
    orig_chg = copy.deepcopy(supabase_db._local_change_results)
    try:
        yield
    finally:
        evidence_db[:] = orig_ev
        gis_postgis._evidence_registry[:] = orig_reg
        supabase_storage._local_storage_objects[:] = orig_objs
        supabase_storage._local_storage_blobs.clear()
        supabase_storage._local_storage_blobs.update(orig_blobs)
        supabase_db._local_spectral_results[:] = orig_spec
        supabase_db._local_change_results[:] = orig_chg


def test_every_frontend_api_endpoint_exists_in_openapi_and_has_parity():
    """Verify every endpoint called by src/ exists in backend/app/main.py and backend/main.py."""
    from main import app as root_app  # noqa: E402

    app_paths = set(app.openapi()["paths"].keys())
    root_paths = set(root_app.openapi()["paths"].keys())
    assert app_paths == root_paths

    expected_frontend_paths = {
        "/api/health",
        "/api/evidence",
        "/api/metrics",
        "/api/analysis",
        "/api/earthengine/status",
        "/api/satellite/providers",
        "/api/satellite/geocode",
        "/api/satellite/search",
        "/api/satellite/fetch",
        "/api/satellite/compare",
        "/api/ndvi/analyze",
        "/api/ndvi/compare",
        "/api/ndvi/raster",
        "/api/ndwi/analyze",
        "/api/ndwi/compare",
        "/api/ndwi/raster",
        "/api/change-detection/analyze",
        "/api/change-detection/raster",
        "/api/yolo/status",
        "/api/yolo/detect",
        "/api/yolo/detections",
        "/api/gis/status",
        "/api/gis/migrations",
        "/api/gis/watersheds",
        "/api/gis/evidence",
        "/api/gis/detections",
        "/api/gis/bbox",
        "/api/gis/intersect",
        "/api/gis/transform",
        "/api/gis/point-lookup",
        "/api/storage/status",
        "/api/storage/objects/{object_id}/download",
    }
    missing = expected_frontend_paths - app_paths
    assert not missing, f"Missing backend routes expected by frontend: {missing}"


def test_cors_allows_dev_and_vercel_origins():
    """Verify CORS headers allow localhost:5501 dev origin and *.vercel.app deployment origins."""
    dev_res = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:5501", "Access-Control-Request-Method": "GET"},
    )
    assert dev_res.status_code == 200
    assert dev_res.headers.get("access-control-allow-origin") == "http://localhost:5501"

    vercel_res = client.options(
        "/api/evidence",
        headers={"Origin": "https://jaldrishti-app.vercel.app", "Access-Control-Request-Method": "POST"},
    )
    assert vercel_res.status_code == 200
    assert vercel_res.headers.get("access-control-allow-origin") == "https://jaldrishti-app.vercel.app"


def test_cross_module_evidence_storage_gis_and_dynamic_metrics(isolate_audit_state):
    """
    Verify live end-to-end integration without fabricated constants:
    1) `/api/metrics` exact counts match `evidence_db` before & after submission.
    2) Submitting evidence with a sharp photo stores it in Storage (`photoUrl`),
       registers in PostGIS spatial registry (`/api/gis/evidence`), and updates `/api/metrics`.
    3) `/api/analysis` reports authentic active state (`None` when no spectral runs exist,
       populated from persisted NDVI/NDWI/change runs after persistence).
    """
    before_metrics = client.get("/api/metrics").json()
    assert before_metrics["assetsTracked"] == len(evidence_db)

    # Clear local spectral runs to ensure /api/analysis does not return fabricated 0.31 / 0.45 constants
    supabase_db._local_spectral_results.clear()
    supabase_db._local_change_results.clear()
    empty_analysis = client.get("/api/analysis").json()
    assert empty_analysis["vegetationIndex"]["latestMeanNDVI"] is None
    assert empty_analysis["waterSpread"]["latestMeanNDWI"] is None

    # Submit evidence with photo
    sub_res = client.post(
        "/api/evidence",
        json={
            "village": "Hiware Bazar Audit",
            "assetType": "Farm Pond",
            "assetId": "HB-POND-AUDIT",
            "observation": "Intact embankment with clear water harvest",
            "photoName": "hb_audit.png",
            "photoBase64": _sharp_png_b64(),
            "gps": "18.9850, 74.5150",
        },
    )
    assert sub_res.status_code == 201
    created = sub_res.json()
    assert created["storageObjectId"] is not None
    assert created["photoUrl"].startswith("/api/storage/objects/")

    # Photo bytes downloadable from Storage API
    dl_res = client.get(created["photoUrl"])
    assert dl_res.status_code == 200

    # Metrics updated dynamically by +1
    after_metrics = client.get("/api/metrics").json()
    assert after_metrics["assetsTracked"] == before_metrics["assetsTracked"] + 1
    assert after_metrics["storageObjectsCount"] >= 1

    # Evidence visible in PostGIS GeoJSON layer tagged to MH-AHM-01 watershed
    gis_ev = client.get("/api/gis/evidence", params={"watershed_code": "MH-AHM-01"}).json()
    assert any(f["properties"]["id"] == created["id"] for f in gis_ev["features"])

    # Persist real spectral record and confirm /api/analysis reflects it dynamically
    supabase_db.persist_spectral_index_record(
        index_type="ndvi",
        formula="NDVI = (B08 - B04) / (B08 + B04)",
        provider="sentinel2",
        acquisition_date="2025-02-15",
        lat=18.985,
        lng=74.515,
        bbox=[74.50, 18.97, 74.53, 19.00],
        stats={"mean": 0.512, "min": -0.05, "max": 0.84, "std": 0.12},
    )
    updated_analysis = client.get("/api/analysis").json()
    assert updated_analysis["vegetationIndex"]["latestMeanNDVI"] == 0.512
