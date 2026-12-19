"""
Integration & unit tests for JalDrishti Supabase Database, Storage, RLS, Auth & Metadata Sync:
- Backend-only service-role key isolation (zero leakage in API responses or src/ frontend code)
- Migration 003 validation: tables, FKs, GIST indexes, 4 private Storage buckets, RLS policies & rollback
- Upload + `storage_objects` DB synchronization, signed URL retrieval, download & delete
- Exponential-backoff retry recovery on transient Storage/DB errors
- Orphaned upload cleanup (`storage.remove`) when DB metadata sync fails after blob upload
- Bearer JWT validation (401) and owner-scoped permissions (403) matching Postgres RLS
- End-to-end sync across evidence upload, satellite scenes, NDVI/NDWI rasters, and change detection
"""

from __future__ import annotations

import base64
import copy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, evidence_db  # noqa: E402
from app.services import db_migrations, supabase_db, supabase_storage  # noqa: E402

client = TestClient(app)


def _sample_png_base64() -> str:
    # Build high-frequency deterministic checkerboard + edge texture so Laplacian blur & zone-smudge checks pass
    yy, xx = np.mgrid[0:128, 0:128]
    pattern = (((xx // 4) + (yy // 4)) % 2) * 180 + 35
    img = np.stack([pattern, (pattern * 0.8).astype(np.uint8), (220 - pattern // 2)], axis=-1).astype(np.uint8)
    cv2.rectangle(img, (12, 12), (116, 116), (20, 220, 90), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return f"data:image/png;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


@pytest.fixture()
def restore_storage_state():
    orig_objs = copy.deepcopy(supabase_storage._local_storage_objects)
    orig_blobs = dict(supabase_storage._local_storage_blobs)
    orig_scenes = copy.deepcopy(supabase_db._local_satellite_scenes)
    orig_spectral = copy.deepcopy(supabase_db._local_spectral_results)
    orig_change = copy.deepcopy(supabase_db._local_change_results)
    orig_ev = copy.deepcopy(evidence_db)
    try:
        yield
    finally:
        supabase_storage._local_storage_objects[:] = orig_objs
        supabase_storage._local_storage_blobs.clear()
        supabase_storage._local_storage_blobs.update(orig_blobs)
        supabase_db._local_satellite_scenes[:] = orig_scenes
        supabase_db._local_spectral_results[:] = orig_spectral
        supabase_db._local_change_results[:] = orig_change
        evidence_db[:] = orig_ev


class _MockQuery:
    def __init__(self, table_name: str, db_state: dict):
        self.table_name = table_name
        self.db_state = db_state
        self._op = "select"
        self._payload = None
        self._eq_filters = {}

    def upsert(self, payload, **_kwargs):
        self._op = "upsert"
        self._payload = payload
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = payload
        return self

    def select(self, *_args):
        self._op = "select"
        return self

    def order(self, *_args, **_kwargs):
        return self

    def limit(self, *_args):
        return self

    def eq(self, key, val):
        self._eq_filters[key] = val
        return self

    def execute(self):
        fail_after = self.db_state.get("fail_update_calls", 0)
        if self._op == "update" and fail_after > 0:
            self.db_state["update_attempts"] += 1
            raise RuntimeError("Simulated Postgres write timeout")

        rows = self.db_state.setdefault("tables", {}).setdefault(self.table_name, [])
        if self._op == "upsert":
            rec = dict(self._payload)
            rows[:] = [r for r in rows if r.get("id") != rec.get("id")]
            rows.insert(0, rec)
            return SimpleNamespace(data=[rec])
        if self._op == "update":
            updated = []
            for r in rows:
                if all(r.get(k) == v for k, v in self._eq_filters.items()):
                    r.update(self._payload)
                    updated.append(r)
            return SimpleNamespace(data=updated)
        matched = [r for r in rows if all(r.get(k) == v for k, v in self._eq_filters.items())]
        return SimpleNamespace(data=matched)


class _MockBucketClient:
    def __init__(self, bucket_id: str, state: dict):
        self.bucket_id = bucket_id
        self.state = state

    def upload(self, path: str, file: bytes, file_options=None):
        self.state["upload_attempts"] += 1
        if self.state["upload_attempts"] <= self.state.get("transient_upload_failures", 0):
            raise RuntimeError("503 Transient Storage Error")
        self.state.setdefault("blobs", {})[(self.bucket_id, path)] = bytes(file)
        return {"path": path}

    def remove(self, paths: list):
        self.state.setdefault("removed", []).extend((self.bucket_id, p) for p in paths)
        for p in paths:
            self.state.get("blobs", {}).pop((self.bucket_id, p), None)
        return {"deleted": paths}

    def download(self, path: str):
        return self.state["blobs"][(self.bucket_id, path)]

    def create_signed_url(self, path: str, expires_in: int):
        return {"signedURL": f"https://mock.supabase.co/storage/v1/object/sign/{self.bucket_id}/{path}?expires={expires_in}"}


class _MockStorageRoot:
    def __init__(self, state: dict):
        self.state = state

    def list_buckets(self):
        return [{"id": b} for b in self.state.get("buckets", [])]

    def create_bucket(self, bucket_id: str, options=None):
        self.state.setdefault("buckets", []).append(bucket_id)
        return {"name": bucket_id}

    def from_(self, bucket_id: str):
        return _MockBucketClient(bucket_id, self.state)


class _MockSupabaseClient:
    def __init__(self, state: dict):
        self.state = state
        self.storage = _MockStorageRoot(state)
        self.auth = SimpleNamespace(
            get_user=lambda token: SimpleNamespace(
                user=self.state.get("tokens", {}).get(token)
            )
        )

    def table(self, name: str):
        return _MockQuery(name, self.state)


def test_migration_003_schema_buckets_and_rls_policies():
    """Verify migration 003 defines required tables, FKs, GIST indexes, private buckets, RLS, and clean rollback."""
    pairs = {p["version"]: p for p in db_migrations.list_migration_pairs()}
    assert "003_supabase_storage_and_analytics" in pairs
    assert pairs["003_supabase_storage_and_analytics"]["hasRollback"] is True
    assert pairs["003_supabase_storage_and_analytics"]["nonDestructiveUp"] is True

    up_sql = db_migrations.load_migration_sql("003_supabase_storage_and_analytics", "up")
    for tbl in ("storage_objects", "satellite_scenes", "spectral_index_results", "change_detection_results"):
        assert tbl in up_sql
    for bucket in ("satellite-imagery", "evidence-uploads", "processed-rasters", "detection-outputs"):
        assert f"'{bucket}'" in up_sql
    assert "ENABLE ROW LEVEL SECURITY" in up_sql
    assert "auth.uid()" in up_sql
    assert "auth.role() = 'service_role'" in up_sql
    assert "USING GIST" in up_sql

    down_sql = db_migrations.load_migration_sql("003_supabase_storage_and_analytics", "down")
    assert "DROP TABLE IF EXISTS public.storage_objects" in down_sql
    assert "DROP TABLE IF EXISTS public.watersheds" not in down_sql
    assert "DROP TABLE IF EXISTS public.evidence_points" not in down_sql


def test_service_role_key_never_exposed_in_frontend_or_status_api():
    """Verify frontend codebase and `/api/storage/status` never leak Supabase service-role secret values."""
    for src_file in (PROJECT_ROOT / "src").rglob("*"):
        if src_file.is_file() and src_file.suffix in (".js", ".jsx", ".ts", ".tsx", ".css", ".html"):
            txt = src_file.read_text(encoding="utf-8", errors="ignore")
            assert "SUPABASE_SERVICE_ROLE_KEY" not in txt
            assert "service_role" not in txt

    secret_val = "sbp_service_role_secret_never_leak_12345"
    with patch("app.core.supabase.SUPABASE_SERVICE_ROLE_KEY", secret_val), \
         patch("app.core.supabase.SUPABASE_KEY", secret_val):
        res = client.get("/api/storage/status")
        assert res.status_code == 200
        body = res.json()
        assert body["serviceRoleIsolated"] is True
        assert len(body["bucketsConfigured"]) == 4
        assert secret_val not in str(body)


def test_storage_upload_sync_signed_url_download_and_delete(restore_storage_state):
    """Verify upload -> DB metadata sync -> signed URL -> download -> delete workflow via FastAPI."""
    png_b64 = _sample_png_base64()
    up_res = client.post(
        "/api/storage/upload",
        json={
            "bucket": "processed-rasters",
            "filename": "ndvi_check_2025.png",
            "contentBase64": png_b64,
            "contentType": "image/png",
            "folder": "ndvi",
            "watershedCode": "MH-AHM-01",
            "metadata": {"formula": "NDVI=(B08-B04)/(B08+B04)"},
        },
    )
    assert up_res.status_code == 201
    uploaded = up_res.json()
    assert uploaded["bucket_id"] == "processed-rasters"
    assert uploaded["upload_status"] == "uploaded"
    assert len(uploaded["sha256"]) == 64
    obj_id = uploaded["id"]

    # Listed in storage_objects
    list_res = client.get("/api/storage/objects", params={"bucket": "processed-rasters", "watershed_code": "MH-AHM-01"})
    assert list_res.status_code == 200
    assert any(o["id"] == obj_id for o in list_res.json()["objects"])

    # Signed retrieval URL + binary download
    url_res = client.get(f"/api/storage/objects/{obj_id}/url")
    assert url_res.status_code == 200
    assert "signedUrl" in url_res.json()

    dl_res = client.get(f"/api/storage/objects/{obj_id}/download")
    assert dl_res.status_code == 200
    assert dl_res.headers["content-type"].startswith("image/png")
    assert dl_res.headers["x-jaldrishti-sha256"] == uploaded["sha256"]

    # Reject disallowed MIME / invalid bucket cleanly
    bad_res = client.post(
        "/api/storage/upload",
        json={"bucket": "evidence-uploads", "filename": "bad.exe", "contentBase64": png_b64, "contentType": "application/x-msdownload"},
    )
    assert bad_res.status_code == 400

    # Delete synchronizes storage & DB
    del_res = client.delete(f"/api/storage/objects/{obj_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_retry_recovery_and_orphan_cleanup_on_db_sync_failure(restore_storage_state):
    """
    Verify:
    1) Transient Storage upload errors recover automatically via retry loop.
    2) If DB metadata promotion fails after Storage upload succeeded, the uploaded blob
       is removed via `storage.remove(...)` and marked `'failed'` so no orphan remains.
    """
    # Part 1: Transient upload failures recover on attempt 3
    retry_state = {
        "upload_attempts": 0,
        "transient_upload_failures": 2,
        "fail_update_calls": 0,
        "update_attempts": 0,
        "buckets": ["satellite-imagery", "evidence-uploads", "processed-rasters", "detection-outputs"],
    }
    mock_client = _MockSupabaseClient(retry_state)
    with patch("app.services.supabase_storage.get_supabase_admin_client", return_value=mock_client), \
         patch("app.services.supabase_storage.DEFAULT_RETRY_DELAY_S", 0.001):
        res = supabase_storage.upload_bytes_with_sync(
            bucket_id="satellite-imagery",
            data=b"synthetic-image-bytes",
            filename="tile_retry.png",
            content_type="image/png",
        )
        assert res["upload_status"] == "uploaded"
        assert res["storageMode"] == "supabase_storage"
        assert retry_state["upload_attempts"] == 3
        assert len(retry_state["blobs"]) == 1

    # Part 2: DB failure AFTER Storage upload triggers compensating `remove()` cleanup
    cleanup_state = {
        "upload_attempts": 0,
        "transient_upload_failures": 0,
        "fail_update_calls": 99,
        "update_attempts": 0,
        "removed": [],
        "blobs": {},
        "buckets": ["evidence-uploads"],
    }
    mock_cleanup_client = _MockSupabaseClient(cleanup_state)
    with patch("app.services.supabase_storage.get_supabase_admin_client", return_value=mock_cleanup_client), \
         patch("app.services.supabase_storage.DEFAULT_RETRY_DELAY_S", 0.001):
        with pytest.raises(supabase_storage.StorageSyncError):
            supabase_storage.upload_bytes_with_sync(
                bucket_id="evidence-uploads",
                data=b"field-photo-bytes",
                filename="orphan_check.jpg",
                content_type="image/jpeg",
            )
        assert len(cleanup_state["removed"]) == 1
        assert cleanup_state["blobs"] == {}
        assert cleanup_state["update_attempts"] == supabase_storage.DEFAULT_MAX_RETRIES + 1


def test_bearer_auth_and_owner_scoped_rls_permissions(restore_storage_state):
    """Verify invalid JWT -> 401, enforced SUPABASE_REQUIRE_AUTH -> 401, and cross-user access -> 403."""
    state = {
        "upload_attempts": 0,
        "blobs": {},
        "tokens": {
            "tok-user-a": {"id": "user-a-uuid", "email": "a@jaldrishti.in", "role": "authenticated"},
            "tok-user-b": {"id": "user-b-uuid", "email": "b@jaldrishti.in", "role": "authenticated"},
        },
        "buckets": ["detection-outputs"],
    }
    mock_client = _MockSupabaseClient(state)

    with patch("app.core.supabase.supabase", mock_client), \
         patch("app.services.supabase_storage.get_supabase_admin_client", return_value=mock_client):
        # Invalid bearer header rejected with 401
        bad_auth = client.post(
            "/api/storage/upload",
            headers={"Authorization": "Bearer invalid-token"},
            json={
                "bucket": "detection-outputs",
                "filename": "yolo.png",
                "contentBase64": _sample_png_base64(),
                "contentType": "image/png",
            },
        )
        assert bad_auth.status_code == 401

        # Strict mode requires Bearer auth
        with patch.dict("os.environ", {"SUPABASE_REQUIRE_AUTH": "true"}):
            unauth = client.post(
                "/api/storage/upload",
                json={
                    "bucket": "detection-outputs",
                    "filename": "yolo.png",
                    "contentBase64": _sample_png_base64(),
                    "contentType": "image/png",
                },
            )
            assert unauth.status_code == 401

        # User A uploads object owned by user-a-uuid
        up_a = client.post(
            "/api/storage/upload",
            headers={"Authorization": "Bearer tok-user-a"},
            json={
                "bucket": "detection-outputs",
                "filename": "det_user_a.png",
                "contentBase64": _sample_png_base64(),
                "contentType": "image/png",
            },
        )
        assert up_a.status_code == 201
        obj_a = up_a.json()
        assert obj_a["owner_user_id"] == "user-a-uuid"
        assert obj_a["object_path"].startswith("user-a-uuid/")

        # User B blocked with 403 on URL, download, and delete
        assert client.get(
            f"/api/storage/objects/{obj_a['id']}/url",
            headers={"Authorization": "Bearer tok-user-b"},
        ).status_code == 403
        assert client.get(
            f"/api/storage/objects/{obj_a['id']}/download",
            headers={"Authorization": "Bearer tok-user-b"},
        ).status_code == 403
        assert client.delete(
            f"/api/storage/objects/{obj_a['id']}",
            headers={"Authorization": "Bearer tok-user-b"},
        ).status_code == 403

        # User A can retrieve signed URL & delete own object
        assert client.get(
            f"/api/storage/objects/{obj_a['id']}/url",
            headers={"Authorization": "Bearer tok-user-a"},
        ).status_code == 200
        assert client.delete(
            f"/api/storage/objects/{obj_a['id']}",
            headers={"Authorization": "Bearer tok-user-a"},
        ).status_code == 200


def test_analytics_and_evidence_metadata_synchronization(restore_storage_state):
    """Verify field evidence photo upload + satellite/spectral/change records sync into DB & Storage."""
    ev_res = client.post(
        "/api/evidence",
        json={
            "village": "Ralegan Siddhi",
            "assetType": "Check Dam",
            "assetId": "RS-CHECKDAM-SYNC",
            "observation": "Clear water stored behind masonry bund",
            "photoName": "rs_dam_check.png",
            "photoBase64": _sample_png_base64(),
            "gps": "18.9850, 74.5150",
        },
    )
    assert ev_res.status_code == 201
    ev_item = ev_res.json()
    assert ev_item["storageObjectId"] is not None
    assert ev_item["photoUrl"] == f"/api/storage/objects/{ev_item['storageObjectId']}/download"

    dl_ev = client.get(ev_item["photoUrl"])
    assert dl_ev.status_code == 200

    # Sync satellite scene, NDVI result & change detection result
    scene_row = supabase_db.persist_satellite_scene_record(
        provider="copernicus_cdse",
        scene_id="S2A_TEST_SCENE_01",
        acquisition_date="2025-02-15",
        lat=18.985,
        lng=74.515,
        bbox=[74.50, 18.97, 74.53, 19.00],
        cloud_cover_pct=4.5,
        resolution_m=10.0,
        preview_image_base64=_sample_png_base64(),
    )
    assert scene_row["watershed_code"] == "MH-AHM-01"
    assert scene_row["storage_object_id"] is not None

    ndvi_row = supabase_db.persist_spectral_index_record(
        index_type="ndvi",
        formula="NDVI = (B08 - B04) / (B08 + B04)",
        provider="sentinel2",
        acquisition_date="2025-02-15",
        lat=18.985,
        lng=74.515,
        bbox=[74.50, 18.97, 74.53, 19.00],
        stats={"mean": 0.42, "min": -0.1, "max": 0.81, "std": 0.14},
        raster_bytes=b"TIFF-MOCK-BYTES",
    )
    assert ndvi_row["raster_storage_id"] is not None

    chg_row = supabase_db.persist_change_detection_record(
        before_date="2020-02-15",
        after_date="2025-02-15",
        provider="sentinel2",
        lat=18.985,
        lng=74.515,
        bbox=[74.50, 18.97, 74.53, 19.00],
        classification="Combined Water Retention & Vegetation Recovery",
        area_stats={"validComparedHectares": 900.0, "vegetationIncreaseHectares": 45.2, "waterGainHectares": 12.6},
        uncertainty={"commonValidPct": 96.4},
    )
    assert chg_row["watershed_code"] == "MH-AHM-01"

    analytics_res = client.get("/api/storage/analytics")
    assert analytics_res.status_code == 200
    analytics = analytics_res.json()
    assert any(s["scene_id"] == "S2A_TEST_SCENE_01" for s in analytics["satelliteScenes"])
    assert any(r["id"] == ndvi_row["id"] for r in analytics["spectralIndexResults"])
    assert any(c["id"] == chg_row["id"] for c in analytics["changeDetectionResults"])
