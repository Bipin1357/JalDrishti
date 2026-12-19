"""
FastAPI routes for Supabase Database Connectivity, Storage Buckets, Secure Upload/Retrieval,
Row Level Security / Bearer Auth validation, and Synchronized Analytics Metadata.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

try:
    from app.core.supabase import check_supabase_connectivity, verify_bearer_token
    from app.services.supabase_db import get_persisted_analytics
    from app.services.supabase_storage import (
        BUCKET_SPECS,
        StorageNotFoundError,
        StoragePermissionError,
        StorageSyncError,
        StorageValidationError,
        create_signed_download_url,
        decode_base64_payload,
        delete_object_with_sync,
        download_object_bytes,
        ensure_storage_buckets,
        list_storage_objects,
        upload_bytes_with_sync,
    )
except ImportError:
    from backend.app.core.supabase import check_supabase_connectivity, verify_bearer_token
    from backend.app.services.supabase_db import get_persisted_analytics
    from backend.app.services.supabase_storage import (
        BUCKET_SPECS,
        StorageNotFoundError,
        StoragePermissionError,
        StorageSyncError,
        StorageValidationError,
        create_signed_download_url,
        decode_base64_payload,
        delete_object_with_sync,
        download_object_bytes,
        ensure_storage_buckets,
        list_storage_objects,
        upload_bytes_with_sync,
    )

router = APIRouter(prefix="/api/storage", tags=["Supabase Database & Storage"])


class Base64UploadRequest(BaseModel):
    bucket: str = Field(..., description="Target bucket: satellite-imagery | evidence-uploads | processed-rasters | detection-outputs")
    filename: str = Field(..., min_length=1, description="Original filename")
    contentBase64: str = Field(..., min_length=4, description="Base64-encoded file bytes or data URL")
    contentType: Optional[str] = Field(None, description="Explicit MIME type (optional if encoded in data URL)")
    folder: str = Field("uploads", description="Logical subfolder inside bucket")
    watershedCode: Optional[str] = Field(None, description="Optional containing watershed code")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Arbitrary JSON metadata synced to storage_objects")


def _resolve_auth_context(authorization: Optional[str]) -> Optional[str]:
    """
    Validate incoming Bearer JWT header cleanly:
    - Always returns 401 if a malformed/invalid Authorization header is explicitly supplied.
    - Returns 401 if `SUPABASE_REQUIRE_AUTH=true` and no valid Bearer token is present.
    - Returns verified `userId` (or `None` when unauthenticated public/dev access is allowed).
    """
    require_auth = os.getenv("SUPABASE_REQUIRE_AUTH", "false").lower() in ("1", "true", "yes")
    if authorization:
        info = verify_bearer_token(authorization)
        if not info["authenticated"]:
            raise HTTPException(
                status_code=401,
                detail=f"Unauthorized: {info.get('reason') or 'Invalid Bearer token.'}",
            )
        return info["userId"]

    if require_auth:
        raise HTTPException(
            status_code=401,
            detail="Authentication required: supply Authorization: Bearer <supabase_jwt>.",
        )
    return None


@router.get("/status", summary="Verify live Supabase database and storage connectivity")
def storage_and_db_status():
    """
    Return Supabase Postgres DB, Storage bucket readiness, and key-isolation status.
    Never exposes credentials or service role keys.
    """
    conn = check_supabase_connectivity()
    objs = list_storage_objects(limit=10)
    analytics = get_persisted_analytics(limit=5)
    return {
        **conn,
        "bucketsConfigured": list(BUCKET_SPECS.keys()),
        "syncedObjectsCount": objs["count"],
        "syncedSource": objs["source"],
        "analyticsSummary": {
            "satelliteScenes": len(analytics["satelliteScenes"]),
            "spectralResults": len(analytics["spectralIndexResults"]),
            "changeDetections": len(analytics["changeDetectionResults"]),
        },
    }


@router.get("/buckets", summary="List configured private Supabase Storage buckets")
def list_configured_buckets():
    return {
        "buckets": [
            {"id": bid, **spec}
            for bid, spec in BUCKET_SPECS.items()
        ]
    }


@router.post("/buckets/ensure", summary="Provision missing private buckets via backend service role")
def provision_buckets():
    return ensure_storage_buckets()


@router.post("/upload", status_code=201, summary="Upload base64 file into Supabase Storage and sync metadata")
def upload_base64_object(
    req: Base64UploadRequest,
    authorization: Optional[str] = Header(None),
):
    owner_user_id = _resolve_auth_context(authorization)
    try:
        raw_bytes, detected_mime = decode_base64_payload(
            req.contentBase64,
            default_mime=req.contentType or "application/octet-stream",
        )
        mime = req.contentType or detected_mime
        return upload_bytes_with_sync(
            bucket_id=req.bucket,
            data=raw_bytes,
            filename=req.filename,
            content_type=mime,
            folder=req.folder,
            watershed_code=req.watershedCode,
            owner_user_id=owner_user_id,
            metadata=req.metadata,
        )
    except StorageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except StorageSyncError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@router.post("/upload-raw", status_code=201, summary="Upload raw binary file into Supabase Storage and sync metadata")
async def upload_raw_object(
    request: Request,
    bucket: str = Query(..., description="Target bucket"),
    filename: str = Query(..., description="Target filename"),
    content_type: str = Query("application/octet-stream", description="MIME type"),
    folder: str = Query("uploads"),
    watershed_code: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None),
):
    owner_user_id = _resolve_auth_context(authorization)
    raw_bytes = await request.body()
    try:
        return upload_bytes_with_sync(
            bucket_id=bucket,
            data=raw_bytes,
            filename=filename,
            content_type=content_type,
            folder=folder,
            watershed_code=watershed_code,
            owner_user_id=owner_user_id,
        )
    except StorageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except StorageSyncError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@router.get("/objects", summary="List synchronized storage_objects metadata records")
def get_synced_objects(
    bucket: Optional[str] = Query(None),
    watershed_code: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    return list_storage_objects(
        bucket_id=bucket,
        watershed_code=watershed_code,
        upload_status=status,
        limit=limit,
    )


@router.get("/objects/{object_id}/url", summary="Generate short-lived signed retrieval URL for private object")
def get_object_signed_url(
    object_id: str,
    expires_in: int = Query(3600, ge=60, le=86400),
    authorization: Optional[str] = Header(None),
):
    requester_id = _resolve_auth_context(authorization)
    try:
        return create_signed_download_url(
            object_id,
            expires_in=expires_in,
            requester_user_id=requester_id,
        )
    except StorageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except StoragePermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except StorageSyncError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@router.get("/objects/{object_id}/download", summary="Retrieve raw private storage object bytes")
def download_synced_object(
    object_id: str,
    authorization: Optional[str] = Header(None),
):
    requester_id = _resolve_auth_context(authorization)
    try:
        blob, rec = download_object_bytes(object_id, requester_user_id=requester_id)
        return Response(
            content=blob,
            media_type=rec.get("content_type") or "application/octet-stream",
            headers={
                "Content-Disposition": f'inline; filename="{rec.get("object_path", "file").split("/")[-1]}"',
                "X-JalDrishti-SHA256": str(rec.get("sha256") or ""),
            },
        )
    except StorageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except StoragePermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except StorageSyncError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@router.delete("/objects/{object_id}", summary="Delete storage object and synchronize storage_objects DB metadata")
def delete_synced_object(
    object_id: str,
    authorization: Optional[str] = Header(None),
):
    requester_id = _resolve_auth_context(authorization)
    try:
        return delete_object_with_sync(object_id, requester_user_id=requester_id)
    except StorageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except StoragePermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except StorageSyncError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@router.get("/analytics", summary="List persisted satellite scenes, spectral indices, and change detections")
def get_analytics_records(limit: int = Query(25, ge=1, le=100)):
    return get_persisted_analytics(limit=limit)
