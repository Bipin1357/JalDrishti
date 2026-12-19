"""
API routes for Sentinel-2 Georeferenced Environmental Change Detection.

Exposes:
- GET /api/change-detection/analyze: Spatial alignment onto metric UTM grid, SCL cloud/shadow masking,
  seasonal uncertainty deadband, NDVI + NDWI change rasters, and exact changed area in hectares.
- GET /api/change-detection/raster: Download float32 GeoTIFF for ΔNDVI, ΔNDWI, or classified change map.
"""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import JSONResponse

try:
    from app.services.change_detection_service import (
        analyze_environmental_change,
        export_change_detection_geotiff,
    )
    from app.services.ndvi_service import MissingBandDataError
    from app.services.satellite_providers import (
        InvalidSatelliteQueryError,
        ProviderAuthError,
        ProviderRateLimitError,
        ProviderTimeoutError,
        SatelliteProviderError,
        SceneNotFoundError,
    )
except ImportError:
    from backend.app.services.change_detection_service import (
        analyze_environmental_change,
        export_change_detection_geotiff,
    )
    from backend.app.services.ndvi_service import MissingBandDataError
    from backend.app.services.satellite_providers import (
        InvalidSatelliteQueryError,
        ProviderAuthError,
        ProviderRateLimitError,
        ProviderTimeoutError,
        SatelliteProviderError,
        SceneNotFoundError,
    )

router = APIRouter(prefix="/api/change-detection", tags=["Environmental Change Detection"])


def _handle_change_error(err: Exception):
    if isinstance(err, MissingBandDataError):
        return JSONResponse(
            status_code=422,
            content={
                "detail": str(err),
                "provider": err.provider,
                "missingBands": err.missing_bands,
            },
        )
    if isinstance(err, InvalidSatelliteQueryError):
        raise HTTPException(status_code=400, detail=str(err))
    if isinstance(err, SceneNotFoundError):
        raise HTTPException(status_code=404, detail=str(err))
    if isinstance(err, ProviderRateLimitError):
        raise HTTPException(status_code=429, detail=str(err))
    if isinstance(err, ProviderTimeoutError):
        raise HTTPException(status_code=504, detail=str(err))
    if isinstance(err, (ProviderAuthError, SatelliteProviderError)):
        raise HTTPException(status_code=502, detail=str(err))
    if isinstance(err, ValueError):
        raise HTTPException(status_code=400, detail=str(err))
    raise HTTPException(status_code=502, detail=f"Change detection failed: {str(err)}")


@router.get(
    "/analyze",
    summary="Run georeferenced Sentinel-2 NDVI + NDWI change detection with hectare area & uncertainty stats",
)
def get_environmental_change(
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0),
    bbox: Optional[str] = Query(None, description="WGS84 bbox: west,south,east,north"),
    before_date: Optional[str] = Query("2020-02-15", description="Before target date (YYYY-MM-DD)"),
    after_date: Optional[str] = Query("2025-02-15", description="After target date (YYYY-MM-DD)"),
    before_start_date: Optional[str] = Query(None),
    before_end_date: Optional[str] = Query(None),
    after_start_date: Optional[str] = Query(None),
    after_end_date: Optional[str] = Query(None),
    provider: str = Query("sentinel2"),
    radius_km: float = Query(1.5, ge=0.2, le=50.0),
    max_cloud: float = Query(25.0, ge=0.0, le=100.0),
    resolution_m: float = Query(10.0, ge=10.0, le=60.0),
    ndvi_threshold: Optional[float] = Query(None, ge=0.02, le=0.6),
    ndwi_threshold: Optional[float] = Query(None, ge=0.02, le=0.6),
):
    try:
        return analyze_environmental_change(
            lat=lat,
            lng=lng,
            bbox=bbox,
            before_date=before_date,
            after_date=after_date,
            before_start_date=before_start_date,
            before_end_date=before_end_date,
            after_start_date=after_start_date,
            after_end_date=after_end_date,
            provider=provider,
            radius_km=radius_km,
            max_cloud=max_cloud,
            resolution_m=resolution_m,
            ndvi_threshold=ndvi_threshold,
            ndwi_threshold=ndwi_threshold,
        )
    except Exception as exc:
        return _handle_change_error(exc)


@router.get(
    "/raster",
    summary="Download georeferenced change detection GeoTIFF (classified, ΔNDVI, or ΔNDWI)",
    responses={200: {"content": {"image/tiff": {}}}},
)
def download_change_detection_geotiff(
    kind: str = Query("classified", description="Raster type: 'classified', 'ndvi', or 'ndwi'"),
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0),
    bbox: Optional[str] = Query(None),
    before_date: Optional[str] = Query("2020-02-15"),
    after_date: Optional[str] = Query("2025-02-15"),
    before_start_date: Optional[str] = Query(None),
    before_end_date: Optional[str] = Query(None),
    after_start_date: Optional[str] = Query(None),
    after_end_date: Optional[str] = Query(None),
    provider: str = Query("sentinel2"),
    radius_km: float = Query(1.5, ge=0.2, le=50.0),
    max_cloud: float = Query(25.0, ge=0.0, le=100.0),
    resolution_m: float = Query(10.0, ge=10.0, le=60.0),
):
    try:
        tif_bytes, filename = export_change_detection_geotiff(
            kind=kind,
            lat=lat,
            lng=lng,
            bbox=bbox,
            before_date=before_date,
            after_date=after_date,
            before_start_date=before_start_date,
            before_end_date=before_end_date,
            after_start_date=after_start_date,
            after_end_date=after_end_date,
            provider=provider,
            radius_km=radius_km,
            max_cloud=max_cloud,
            resolution_m=resolution_m,
        )
        return Response(
            content=tif_bytes,
            media_type="image/tiff",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        return _handle_change_error(exc)
