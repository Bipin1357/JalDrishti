"""
Supabase Storage & Metadata Synchronization Service for JalDrishti.

Manages four private buckets:
- `satellite-imagery`  : fetched satellite tiles and preview imagery
- `evidence-uploads`   : geo-tagged field evidence photos
- `processed-rasters`  : georeferenced NDVI / NDWI / change detection GeoTIFFs & overlays
- `detection-outputs`  : YOLOv11 annotated detection renders & JSON outputs

Features:
- Backend-only service-role writes with optional `owner_user_id` path prefixing for RLS
- Retry loop with exponential backoff for transient Storage / PostgREST errors
- Two-phase upload + `public.storage_objects` synchronization with automatic orphan cleanup on failure
- Signed URL generation and authenticated download/delete access checks
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import os
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

try:
    from app.core.supabase import get_supabase_admin_client
except ImportError:
    from backend.app.core.supabase import get_supabase_admin_client

T = TypeVar("T")

BUCKET_SPECS: Dict[str, Dict[str, Any]] = {
    "satellite-imagery": {
        "purpose": "Satellite scene imagery, Wayback tiles, and Sentinel-2 previews",
        "public": False,
        "file_size_limit": 52_428_800,
        "allowed_mime_types": ["image/png", "image/jpeg", "image/tiff", "application/octet-stream"],
    },
    "evidence-uploads": {
        "purpose": "Field monitoring evidence photographs uploaded from watershed sites",
        "public": False,
        "file_size_limit": 20_971_520,
        "allowed_mime_types": ["image/jpeg", "image/png", "image/webp"],
    },
    "processed-rasters": {
        "purpose": "Georeferenced NDVI, McFeeters NDWI, and Change Detection GeoTIFFs/overlays",
        "public": False,
        "file_size_limit": 52_428_800,
        "allowed_mime_types": ["image/tiff", "image/png", "application/octet-stream"],
    },
    "detection-outputs": {
        "purpose": "YOLOv11 detection visual overlays and structured output payloads",
        "public": False,
        "file_size_limit": 20_971_520,
        "allowed_mime_types": ["image/png", "image/jpeg", "application/json"],
    },
}

DEFAULT_MAX_RETRIES = max(1, int(os.getenv("SUPABASE_STORAGE_MAX_RETRIES", "3")))
DEFAULT_RETRY_DELAY_S = float(os.getenv("SUPABASE_STORAGE_RETRY_DELAY_S", "0.25"))

# In-memory fallback registry synchronized when SUPABASE_URL/key is unset in offline dev
_local_storage_objects: List[Dict[str, Any]] = []
_local_storage_blobs: Dict[Tuple[str, str], bytes] = {}


class StorageSyncError(RuntimeError):
    """Raised when storage upload or DB metadata synchronization fails after retries."""


class StorageValidationError(ValueError):
    """Raised on invalid bucket, oversized file, or disallowed MIME type."""


class StorageNotFoundError(FileNotFoundError):
    """Raised when a requested storage object ID does not exist."""


class StoragePermissionError(PermissionError):
    """Raised when an authenticated caller tries to access/delete another user's private object."""


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sanitize_filename(filename: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", (filename or "artifact.bin").strip())
    clean = clean.strip("._") or "artifact.bin"
    return clean[:120]


def decode_base64_payload(payload: str, default_mime: str = "image/jpeg") -> Tuple[bytes, str]:
    """Decode a data URL (`data:mime;base64,...`) or raw base64 string into `(bytes, mime_type)`."""
    if not payload or not isinstance(payload, str):
        raise StorageValidationError("Empty base64 payload.")

    mime = default_mime
    raw_b64 = payload.strip()
    if raw_b64.startswith("data:") and ";base64," in raw_b64:
        header, raw_b64 = raw_b64.split(";base64,", 1)
        mime = header[5:].strip() or default_mime
    elif "," in raw_b64 and raw_b64.startswith("data:"):
        _, raw_b64 = raw_b64.split(",", 1)

    try:
        raw_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception:
        try:
            raw_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            raise StorageValidationError(f"Invalid base64 image/file encoding: {exc}") from exc

    if not raw_bytes:
        raise StorageValidationError("Decoded file payload is empty (0 bytes).")
    return raw_bytes, mime


def _with_retry(
    operation_name: str,
    fn: Callable[[], T],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay_s: float = DEFAULT_RETRY_DELAY_S,
) -> T:
    """Execute a Supabase operation with exponential backoff retries on transient errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries - 1:
                break
            time.sleep(base_delay_s * (2 ** attempt))
    raise StorageSyncError(f"{operation_name} failed after {max_retries} attempt(s): {last_exc}") from last_exc


def validate_upload_request(bucket_id: str, data: bytes, content_type: str) -> None:
    """Verify target bucket, non-empty payload, file size limit, and allowed MIME type."""
    if bucket_id not in BUCKET_SPECS:
        raise StorageValidationError(
            f"Unsupported bucket '{bucket_id}'. Must be one of: {', '.join(sorted(BUCKET_SPECS))}."
        )
    if not data:
        raise StorageValidationError("Cannot upload an empty file (0 bytes).")
    spec = BUCKET_SPECS[bucket_id]
    if len(data) > spec["file_size_limit"]:
        max_mb = round(spec["file_size_limit"] / (1024 * 1024), 1)
        raise StorageValidationError(
            f"File exceeds {bucket_id} size limit of {max_mb} MB ({len(data)} bytes)."
        )
    normalized_mime = (content_type or "application/octet-stream").split(";")[0].strip().lower()
    if normalized_mime not in spec["allowed_mime_types"]:
        raise StorageValidationError(
            f"MIME type '{normalized_mime}' is not allowed in '{bucket_id}'. "
            f"Allowed: {', '.join(spec['allowed_mime_types'])}."
        )


def ensure_storage_buckets() -> Dict[str, Any]:
    """Ensure all 4 JalDrishti private Storage buckets exist on the configured Supabase project."""
    client = get_supabase_admin_client()
    if client is None:
        return {
            "supabaseConnected": False,
            "buckets": [
                {"id": bid, "status": "local_schema_ready", **spec}
                for bid, spec in BUCKET_SPECS.items()
            ],
        }

    existing_buckets = {}
    try:
        listed = _with_retry("list_buckets", lambda: client.storage.list_buckets())
        for b in listed or []:
            bid = getattr(b, "id", None) if not isinstance(b, dict) else b.get("id")
            if bid:
                existing_buckets[bid] = b
    except Exception as exc:
        return {
            "supabaseConnected": False,
            "error": str(exc),
            "buckets": [],
        }

    results = []
    for bid, spec in BUCKET_SPECS.items():
        if bid in existing_buckets:
            results.append({"id": bid, "status": "present", **spec})
            continue
        try:
            _with_retry(
                f"create_bucket({bid})",
                lambda b_id=bid, s=spec: client.storage.create_bucket(
                    b_id,
                    options={
                        "public": s["public"],
                        "file_size_limit": s["file_size_limit"],
                        "allowed_mime_types": s["allowed_mime_types"],
                    },
                ),
            )
            results.append({"id": bid, "status": "created", **spec})
        except Exception as exc:
            results.append({"id": bid, "status": "error", "error": str(exc), **spec})

    return {"supabaseConnected": True, "buckets": results}


def upload_bytes_with_sync(
    *,
    bucket_id: str,
    data: bytes,
    filename: str,
    content_type: str = "application/octet-stream",
    folder: str = "general",
    watershed_code: Optional[str] = None,
    owner_user_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    object_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Upload bytes into a private Supabase Storage bucket and atomically synchronize
    a corresponding metadata row in `public.storage_objects`.

    If DB metadata sync fails after upload, deletes the uploaded Storage blob (rollback)
    so Storage and Postgres never retain orphaned artifacts.
    """
    validate_upload_request(bucket_id, data, content_type)
    sha256 = hashlib.sha256(data).hexdigest()
    safe_name = _sanitize_filename(filename)
    date_prefix = datetime.datetime.now(datetime.timezone.utc).strftime("%Y/%m/%d")
    owner_prefix = f"{owner_user_id}/" if owner_user_id else ""
    safe_folder = re.sub(r"[^A-Za-z0-9/_-]+", "_", folder.strip("/")) or "general"
    object_path = f"{owner_prefix}{safe_folder}/{date_prefix}/{sha256[:12]}_{safe_name}"

    rec_id = object_id or f"obj_{uuid.uuid4().hex[:16]}"
    now = _now_iso()
    record: Dict[str, Any] = {
        "id": rec_id,
        "bucket_id": bucket_id,
        "object_path": object_path,
        "content_type": content_type.split(";")[0].strip().lower(),
        "byte_size": len(data),
        "sha256": sha256,
        "upload_status": "pending",
        "watershed_code": watershed_code,
        "owner_user_id": owner_user_id,
        "metadata": metadata or {},
        "created_at": now,
        "updated_at": now,
    }

    client = get_supabase_admin_client()
    if client is None:
        # Local fallback store preserving identical two-phase metadata + blob registry
        record["upload_status"] = "uploaded"
        _upsert_local_storage_record(record, data)
        return {**record, "storageMode": "local_sync_fallback"}

    uploaded_to_storage = False
    pending_inserted = False
    try:
        # Phase 1: Register 'pending' metadata row in public.storage_objects
        _with_retry(
            "insert_pending_storage_metadata",
            lambda: client.table("storage_objects").upsert(record).execute(),
        )
        pending_inserted = True

        # Phase 2: Upload binary blob into Supabase Storage bucket
        _with_retry(
            f"storage_upload({bucket_id}/{object_path})",
            lambda: client.storage.from_(bucket_id).upload(
                path=object_path,
                file=data,
                file_options={"content-type": record["content_type"], "upsert": "true"},
            ),
        )
        uploaded_to_storage = True

        # Phase 3: Promote metadata row to 'uploaded'
        updated_at = _now_iso()
        _with_retry(
            "promote_uploaded_storage_metadata",
            lambda: client.table("storage_objects")
            .update({"upload_status": "uploaded", "updated_at": updated_at})
            .eq("id", rec_id)
            .execute(),
        )
        record["upload_status"] = "uploaded"
        record["updated_at"] = updated_at
        _upsert_local_storage_record(record, data)
        return {**record, "storageMode": "supabase_storage"}
    except Exception as exc:
        # Compensating cleanup for partial failure so DB and Storage remain consistent
        if uploaded_to_storage:
            try:
                client.storage.from_(bucket_id).remove([object_path])
            except Exception:
                pass
        if pending_inserted:
            try:
                client.table("storage_objects").update({
                    "upload_status": "failed",
                    "updated_at": _now_iso(),
                    "metadata": {**(metadata or {}), "lastError": str(exc)},
                }).eq("id", rec_id).execute()
            except Exception:
                pass
        raise StorageSyncError(f"Failed to upload & sync '{object_path}' in '{bucket_id}': {exc}") from exc


def _upsert_local_storage_record(record: Dict[str, Any], blob: Optional[bytes] = None) -> None:
    global _local_storage_objects
    _local_storage_objects = [r for r in _local_storage_objects if r["id"] != record["id"]]
    _local_storage_objects.insert(0, dict(record))
    _local_storage_objects = _local_storage_objects[:300]
    if blob is not None:
        _local_storage_blobs[(record["bucket_id"], record["object_path"])] = blob


def list_storage_objects(
    *,
    bucket_id: Optional[str] = None,
    watershed_code: Optional[str] = None,
    upload_status: Optional[str] = None,
    limit: int = 100,
) -> Dict[str, Any]:
    """List synchronized storage metadata records from Postgres or local fallback registry."""
    client = get_supabase_admin_client()
    if client is not None:
        try:
            q = client.table("storage_objects").select("*").order("created_at", desc=True).limit(limit)
            if bucket_id:
                q = q.eq("bucket_id", bucket_id)
            if watershed_code:
                q = q.eq("watershed_code", watershed_code)
            if upload_status:
                q = q.eq("upload_status", upload_status)
            res = _with_retry("list_storage_objects", lambda: q.execute())
            rows = res.data if isinstance(res.data, list) else []
            return {"source": "supabase_postgres", "count": len(rows), "objects": rows}
        except Exception:
            pass

    rows = []
    for r in _local_storage_objects:
        if bucket_id and r.get("bucket_id") != bucket_id:
            continue
        if watershed_code and r.get("watershed_code") != watershed_code:
            continue
        if upload_status and r.get("upload_status") != upload_status:
            continue
        rows.append(r)
        if len(rows) >= limit:
            break
    return {"source": "local_sync_fallback", "count": len(rows), "objects": rows}


def get_storage_object(object_id: str) -> Dict[str, Any]:
    """Look up a single storage metadata record by ID."""
    client = get_supabase_admin_client()
    if client is not None:
        try:
            res = _with_retry(
                "get_storage_object",
                lambda: client.table("storage_objects").select("*").eq("id", object_id).limit(1).execute(),
            )
            if isinstance(res.data, list) and res.data:
                return res.data[0]
        except Exception:
            pass

    for r in _local_storage_objects:
        if r.get("id") == object_id:
            return r
    raise StorageNotFoundError(f"Storage object '{object_id}' not found.")


def _assert_object_access(record: Dict[str, Any], requester_user_id: Optional[str]) -> None:
    """Enforce owner permission when an object is owned by a specific authenticated user."""
    owner_id = record.get("owner_user_id")
    if owner_id and requester_user_id and str(owner_id) != str(requester_user_id):
        raise StoragePermissionError("Access denied: storage object belongs to a different user.")


def create_signed_download_url(
    object_id: str,
    *,
    expires_in: int = 3600,
    requester_user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a time-limited signed URL for private Supabase Storage retrieval."""
    rec = get_storage_object(object_id)
    _assert_object_access(rec, requester_user_id)

    client = get_supabase_admin_client()
    if client is not None:
        try:
            signed = _with_retry(
                "create_signed_url",
                lambda: client.storage.from_(rec["bucket_id"]).create_signed_url(
                    rec["object_path"], expires_in
                ),
            )
            signed_url = None
            if isinstance(signed, dict):
                signed_url = signed.get("signedURL") or signed.get("signedUrl") or signed.get("signed_url")
            return {
                "objectId": rec["id"],
                "bucketId": rec["bucket_id"],
                "objectPath": rec["object_path"],
                "expiresIn": expires_in,
                "signedUrl": signed_url or f"/api/storage/objects/{rec['id']}/download",
                "mode": "supabase_signed_url" if signed_url else "backend_proxy_url",
            }
        except Exception as exc:
            raise StorageSyncError(f"Unable to generate signed download URL: {exc}") from exc

    return {
        "objectId": rec["id"],
        "bucketId": rec["bucket_id"],
        "objectPath": rec["object_path"],
        "expiresIn": expires_in,
        "signedUrl": f"/api/storage/objects/{rec['id']}/download",
        "mode": "backend_proxy_url",
    }


def download_object_bytes(object_id: str, *, requester_user_id: Optional[str] = None) -> Tuple[bytes, Dict[str, Any]]:
    """Retrieve raw bytes + metadata for an authorized storage object."""
    rec = get_storage_object(object_id)
    _assert_object_access(rec, requester_user_id)

    client = get_supabase_admin_client()
    if client is not None:
        try:
            blob = _with_retry(
                "storage_download",
                lambda: client.storage.from_(rec["bucket_id"]).download(rec["object_path"]),
            )
            if isinstance(blob, (bytes, bytearray)):
                return bytes(blob), rec
        except Exception as exc:
            raise StorageSyncError(f"Storage download failed: {exc}") from exc

    key = (rec["bucket_id"], rec["object_path"])
    if key in _local_storage_blobs:
        return _local_storage_blobs[key], rec
    raise StorageNotFoundError(f"Blob for storage object '{object_id}' not found.")


def delete_object_with_sync(object_id: str, *, requester_user_id: Optional[str] = None) -> Dict[str, Any]:
    """Delete an object from Supabase Storage and mark/delete its `storage_objects` record."""
    rec = get_storage_object(object_id)
    _assert_object_access(rec, requester_user_id)

    client = get_supabase_admin_client()
    if client is not None:
        _with_retry(
            "storage_remove",
            lambda: client.storage.from_(rec["bucket_id"]).remove([rec["object_path"]]),
        )
        _with_retry(
            "storage_metadata_mark_deleted",
            lambda: client.table("storage_objects")
            .update({"upload_status": "deleted", "updated_at": _now_iso()})
            .eq("id", object_id)
            .execute(),
        )

    global _local_storage_objects
    _local_storage_objects = [r for r in _local_storage_objects if r.get("id") != object_id]
    _local_storage_blobs.pop((rec["bucket_id"], rec["object_path"]), None)
    return {"deleted": True, "objectId": object_id, "bucketId": rec["bucket_id"], "objectPath": rec["object_path"]}
