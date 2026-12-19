"""
Supabase Database & Metadata Synchronization Service for JalDrishti Analytics.

Synchronizes:
- Monitoring evidence submissions + `evidence-uploads` photos -> `public.evidence_points`
- Satellite scenes + `satellite-imagery` assets -> `public.satellite_scenes`
- Sentinel-2 NDVI / NDWI outputs + `processed-rasters` -> `public.spectral_index_results`
- Change detection hectare stats + `processed-rasters` -> `public.change_detection_results`
- YOLOv11 output bundles + `detection-outputs` -> `public.ai_detections`
"""

from __future__ import annotations

import datetime
import json
import uuid
from typing import Any, Dict, List, Optional

try:
    from app.core.supabase import get_supabase_admin_client
    from app.services.gis_postgis import locate_point_in_watershed
    from app.services.supabase_storage import (
        decode_base64_payload,
        upload_bytes_with_sync,
    )
except ImportError:
    from backend.app.core.supabase import get_supabase_admin_client
    from backend.app.services.gis_postgis import locate_point_in_watershed
    from backend.app.services.supabase_storage import (
        decode_base64_payload,
        upload_bytes_with_sync,
    )

# Local fallback registries mirroring Postgres tables when SUPABASE_URL is unset
_local_satellite_scenes: List[Dict[str, Any]] = []
_local_spectral_results: List[Dict[str, Any]] = []
_local_change_results: List[Dict[str, Any]] = []


def _infer_watershed_code(lat: float, lng: float) -> Optional[str]:
    try:
        info = locate_point_in_watershed(lat, lng)
        if info.get("containsPoint"):
            return info["watershed"]["code"]
    except Exception:
        pass
    return None


def _geometry_wkt_from_bbox(bbox: Optional[List[float]], lat: float, lng: float) -> str:
    if isinstance(bbox, list) and len(bbox) == 4:
        w, s, e, n = [float(v) for v in bbox]
        return f"SRID=4326;POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"
    return f"SRID=4326;POINT({lng} {lat})"


def persist_evidence_photo_to_storage(
    *,
    evidence_id: str,
    photo_base64: Optional[str],
    photo_name: str,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    owner_user_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Upload a field evidence photograph to `evidence-uploads` and link metadata."""
    if not photo_base64:
        return None
    raw_bytes, mime = decode_base64_payload(photo_base64, default_mime="image/jpeg")
    w_code = _infer_watershed_code(lat, lng) if (lat is not None and lng is not None) else None
    return upload_bytes_with_sync(
        bucket_id="evidence-uploads",
        data=raw_bytes,
        filename=photo_name or f"{evidence_id}.jpg",
        content_type=mime,
        folder="field_evidence",
        watershed_code=w_code,
        owner_user_id=owner_user_id,
        metadata={"evidenceId": evidence_id},
    )


def persist_satellite_scene_record(
    *,
    provider: str,
    scene_id: str,
    acquisition_date: str,
    lat: float,
    lng: float,
    bbox: List[float],
    cloud_cover_pct: Optional[float] = None,
    resolution_m: Optional[float] = 10.0,
    preview_image_base64: Optional[str] = None,
    owner_user_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist fetched satellite scene metadata (and optional image asset) to Supabase."""
    rec_id = f"scene_{provider}_{scene_id}"[:120]
    w_code = _infer_watershed_code(lat, lng)
    storage_obj_id: Optional[str] = None

    if preview_image_base64:
        try:
            raw_bytes, mime = decode_base64_payload(preview_image_base64, default_mime="image/png")
            synced = upload_bytes_with_sync(
                bucket_id="satellite-imagery",
                data=raw_bytes,
                filename=f"{provider}_{acquisition_date}.png",
                content_type=mime,
                folder=provider,
                watershed_code=w_code,
                owner_user_id=owner_user_id,
                metadata={"sceneId": scene_id, "provider": provider, "acquisitionDate": acquisition_date},
            )
            storage_obj_id = synced["id"]
        except Exception:
            storage_obj_id = None

    row: Dict[str, Any] = {
        "id": rec_id,
        "provider": provider,
        "scene_id": scene_id,
        "acquisition_date": str(acquisition_date)[:10],
        "cloud_cover_pct": cloud_cover_pct,
        "resolution_m": resolution_m,
        "lat": round(float(lat), 6),
        "lng": round(float(lng), 6),
        "bbox_wgs84": [float(v) for v in bbox[:4]],
        "watershed_code": w_code,
        "storage_object_id": storage_obj_id,
        "owner_user_id": owner_user_id,
        "metadata": metadata or {},
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    client = get_supabase_admin_client()
    if client is not None:
        try:
            db_row = {
                **row,
                "geom": _geometry_wkt_from_bbox(row["bbox_wgs84"], row["lat"], row["lng"]),
            }
            client.table("satellite_scenes").upsert(db_row, on_conflict="provider,scene_id").execute()
            row["persistedRemote"] = True
        except Exception as exc:
            row["persistedRemote"] = False
            row["persistError"] = str(exc)
    else:
        row["persistedRemote"] = False

    _upsert_local(_local_satellite_scenes, row)
    return row


def persist_spectral_index_record(
    *,
    index_type: str,
    formula: str,
    provider: str,
    acquisition_date: Optional[str],
    lat: float,
    lng: float,
    bbox: Optional[List[float]],
    stats: Dict[str, Any],
    water_surface_pct: Optional[float] = None,
    summary: Optional[Dict[str, Any]] = None,
    raster_bytes: Optional[bytes] = None,
    overlay_image_base64: Optional[str] = None,
    owner_user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist NDVI/NDWI calculation results and upload processed GeoTIFF/overlay artifacts."""
    idx_type = index_type.lower()
    if idx_type not in ("ndvi", "ndwi"):
        raise ValueError("index_type must be 'ndvi' or 'ndwi'.")

    rec_id = f"{idx_type}_{uuid.uuid4().hex[:14]}"
    w_code = _infer_watershed_code(lat, lng)
    raster_storage_id: Optional[str] = None
    overlay_storage_id: Optional[str] = None

    if raster_bytes:
        try:
            up = upload_bytes_with_sync(
                bucket_id="processed-rasters",
                data=raster_bytes,
                filename=f"{idx_type}_{acquisition_date or 'latest'}.tif",
                content_type="image/tiff",
                folder=idx_type,
                watershed_code=w_code,
                owner_user_id=owner_user_id,
                metadata={"indexType": idx_type, "provider": provider},
            )
            raster_storage_id = up["id"]
        except Exception:
            raster_storage_id = None

    if overlay_image_base64:
        try:
            ov_bytes, ov_mime = decode_base64_payload(overlay_image_base64, default_mime="image/png")
            up_ov = upload_bytes_with_sync(
                bucket_id="processed-rasters",
                data=ov_bytes,
                filename=f"{idx_type}_overlay_{acquisition_date or 'latest'}.png",
                content_type=ov_mime,
                folder=f"{idx_type}_overlays",
                watershed_code=w_code,
                owner_user_id=owner_user_id,
            )
            overlay_storage_id = up_ov["id"]
        except Exception:
            overlay_storage_id = None

    row: Dict[str, Any] = {
        "id": rec_id,
        "index_type": idx_type,
        "formula": formula,
        "provider": provider,
        "acquisition_date": str(acquisition_date)[:10] if acquisition_date else None,
        "lat": round(float(lat), 6),
        "lng": round(float(lng), 6),
        "bbox_wgs84": [float(v) for v in bbox[:4]] if bbox and len(bbox) == 4 else None,
        "mean_value": stats.get("mean"),
        "min_value": stats.get("min"),
        "max_value": stats.get("max"),
        "std_value": stats.get("std"),
        "water_surface_pct": water_surface_pct,
        "summary": summary or {},
        "watershed_code": w_code,
        "raster_storage_id": raster_storage_id,
        "overlay_storage_id": overlay_storage_id,
        "owner_user_id": owner_user_id,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    client = get_supabase_admin_client()
    if client is not None:
        try:
            db_row = {
                **row,
                "geom": _geometry_wkt_from_bbox(row["bbox_wgs84"], row["lat"], row["lng"]),
            }
            client.table("spectral_index_results").upsert(db_row).execute()
            row["persistedRemote"] = True
        except Exception as exc:
            row["persistedRemote"] = False
            row["persistError"] = str(exc)
    else:
        row["persistedRemote"] = False

    _upsert_local(_local_spectral_results, row)
    return row


def persist_change_detection_record(
    *,
    before_date: str,
    after_date: str,
    provider: str,
    lat: float,
    lng: float,
    bbox: Optional[List[float]],
    classification: str,
    area_stats: Dict[str, Any],
    uncertainty: Dict[str, Any],
    classified_raster_bytes: Optional[bytes] = None,
    owner_user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist environmental change detection results and optional classified GeoTIFF."""
    rec_id = f"chg_{uuid.uuid4().hex[:14]}"
    w_code = _infer_watershed_code(lat, lng)
    classified_storage_id: Optional[str] = None

    if classified_raster_bytes:
        try:
            up = upload_bytes_with_sync(
                bucket_id="processed-rasters",
                data=classified_raster_bytes,
                filename=f"change_{before_date}_to_{after_date}.tif",
                content_type="image/tiff",
                folder="change_detection",
                watershed_code=w_code,
                owner_user_id=owner_user_id,
                metadata={"beforeDate": before_date, "afterDate": after_date},
            )
            classified_storage_id = up["id"]
        except Exception:
            classified_storage_id = None

    row: Dict[str, Any] = {
        "id": rec_id,
        "before_date": str(before_date)[:10],
        "after_date": str(after_date)[:10],
        "provider": provider,
        "lat": round(float(lat), 6),
        "lng": round(float(lng), 6),
        "bbox_wgs84": [float(v) for v in bbox[:4]] if bbox and len(bbox) == 4 else None,
        "classification": classification,
        "valid_compared_hectares": float(area_stats.get("validComparedHectares", 0.0)),
        "veg_increase_ha": float(area_stats.get("vegetationIncreaseHectares", 0.0)),
        "veg_decrease_ha": float(area_stats.get("vegetationDecreaseHectares", 0.0)),
        "water_gain_ha": float(area_stats.get("waterGainHectares", 0.0)),
        "water_loss_ha": float(area_stats.get("waterLossHectares", 0.0)),
        "area_stats": area_stats,
        "uncertainty": uncertainty,
        "watershed_code": w_code,
        "classified_raster_storage_id": classified_storage_id,
        "owner_user_id": owner_user_id,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    client = get_supabase_admin_client()
    if client is not None:
        try:
            db_row = {
                **row,
                "geom": _geometry_wkt_from_bbox(row["bbox_wgs84"], row["lat"], row["lng"]),
            }
            client.table("change_detection_results").upsert(db_row).execute()
            row["persistedRemote"] = True
        except Exception as exc:
            row["persistedRemote"] = False
            row["persistError"] = str(exc)
    else:
        row["persistedRemote"] = False

    _upsert_local(_local_change_results, row)
    return row


def persist_yolo_detection_artifact(
    *,
    run_record: Dict[str, Any],
    annotated_image_base64: Optional[str] = None,
    owner_user_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Store YOLOv11 output JSON and/or annotated visual overlay into `detection-outputs` bucket."""
    run_id = run_record.get("runId") or f"YOLO-{uuid.uuid4().hex[:8]}"
    detections = run_record.get("detections") or []
    lat = next((d["geo"]["centerLat"] for d in detections if d.get("geo", {}).get("centerLat") is not None), None)
    lng = next((d["geo"]["centerLng"] for d in detections if d.get("geo", {}).get("centerLng") is not None), None)
    w_code = _infer_watershed_code(lat, lng) if (lat is not None and lng is not None) else None

    if annotated_image_base64:
        raw_bytes, mime = decode_base64_payload(annotated_image_base64, default_mime="image/png")
        ext = "png" if "png" in mime else "jpg"
        return upload_bytes_with_sync(
            bucket_id="detection-outputs",
            data=raw_bytes,
            filename=f"{run_id}_annotated.{ext}",
            content_type=mime,
            folder="annotated",
            watershed_code=w_code,
            owner_user_id=owner_user_id,
            metadata={"runId": run_id, "detectionsCount": len(detections)},
        )

    payload_bytes = json.dumps(run_record, default=str).encode("utf-8")
    return upload_bytes_with_sync(
        bucket_id="detection-outputs",
        data=payload_bytes,
        filename=f"{run_id}_detections.json",
        content_type="application/json",
        folder="json",
        watershed_code=w_code,
        owner_user_id=owner_user_id,
        metadata={"runId": run_id, "detectionsCount": len(detections)},
    )


def get_persisted_analytics(limit: int = 25) -> Dict[str, Any]:
    """Retrieve persisted satellite scenes, spectral index runs, and change detection outputs."""
    client = get_supabase_admin_client()
    if client is not None:
        try:
            scenes = client.table("satellite_scenes").select("*").order("created_at", desc=True).limit(limit).execute().data or []
            spectral = client.table("spectral_index_results").select("*").order("created_at", desc=True).limit(limit).execute().data or []
            changes = client.table("change_detection_results").select("*").order("created_at", desc=True).limit(limit).execute().data or []
            return {
                "source": "supabase_postgres",
                "satelliteScenes": scenes,
                "spectralIndexResults": spectral,
                "changeDetectionResults": changes,
            }
        except Exception:
            pass

    return {
        "source": "local_sync_fallback",
        "satelliteScenes": _local_satellite_scenes[:limit],
        "spectralIndexResults": _local_spectral_results[:limit],
        "changeDetectionResults": _local_change_results[:limit],
    }


def _upsert_local(store: List[Dict[str, Any]], row: Dict[str, Any]) -> None:
    for idx, existing in enumerate(store):
        if existing.get("id") == row.get("id"):
            store[idx] = row
            return
    store.insert(0, row)
    del store[200:]
