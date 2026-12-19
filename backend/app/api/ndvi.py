"""
API routes for Sentinel-2 NDVI Calculation, Georeferenced Raster Export, and Historical Comparison.

Computes NDVI strictly from Sentinel-2 B08 (NIR) and B04 (Red) spectral bands:
    NDVI = (B08 - B04) / (B08 + B04)
"""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import JSONResponse

try:
    from app.services.ndvi_service import (
        MissingBandDataError,
        analyze_location_ndvi,
        compare_historical_ndvi,
        export_location_ndvi_geotiff,
    )
    from app.services.satellite_providers import (
        InvalidSatelliteQueryError,
        ProviderAuthError,
        ProviderRateLimitError,
        ProviderTimeoutError,
        SatelliteProviderError,
        SceneNotFoundError,
    )
except ImportError:
    from backend.app.services.ndvi_service import (
        MissingBandDataError,
        analyze_location_ndvi,
        compare_historical_ndvi,
        export_location_ndvi_geotiff,
    )
    from backend.app.services.satellite_providers import (
        InvalidSatelliteQueryError,
        ProviderAuthError,
        ProviderRateLimitError,
        ProviderTimeoutError,
        SatelliteProviderError,
        SceneNotFoundError,
    )

router = APIRouter(prefix="/api/ndvi", tags=["NDVI Spectral Analysis"])


def _handle_ndvi_error(err: Exception):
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
    raise HTTPException(status_code=502, detail=f"NDVI computation failed: {str(err)}")


@router.get(
    "/analyze",
    summary="Compute location-specific Sentinel-2 NDVI from B08 & B04 bands",
    description=(
        "Computes NDVI = (B08 - B04) / (B08 + B04) from spatially aligned Sentinel-2 NIR and Red bands, "
        "returning summary statistics, vegetation density breakdown, transparent RGBA raster overlay, and georeference metadata."
    ),
)
def get_location_ndvi(
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0),
    bbox: Optional[str] = Query(None, description="WGS84 bbox: west,south,east,north"),
    date: Optional[str] = Query(None, description="Target date (YYYY-MM-DD)"),
    start_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    provider: str = Query("sentinel2", description="Spectral provider ('sentinel2' or authenticated 'copernicus_cdse')"),
    radius_km: float = Query(1.5, ge=0.2, le=50.0),
    max_cloud: float = Query(25.0, ge=0.0, le=100.0),
    resolution_m: float = Query(10.0, ge=10.0, le=60.0),
):
    try:
        return analyze_location_ndvi(
            lat=lat,
            lng=lng,
            bbox=bbox,
            date=date,
            start_date=start_date,
            end_date=end_date,
            provider=provider,
            radius_km=radius_km,
            max_cloud=max_cloud,
            resolution_m=resolution_m,
        )
    except Exception as exc:
        return _handle_ndvi_error(exc)


@router.get(
    "/compare",
    summary="Compare historical Sentinel-2 NDVI rasters",
    description="Computes synchronized before-and-after Sentinel-2 NDVI rasters and ΔNDVI change maps.",
)
def get_historical_ndvi_comparison(
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0),
    bbox: Optional[str] = Query(None, description="WGS84 bbox: west,south,east,north"),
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
        return compare_historical_ndvi(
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
    except Exception as exc:
        return _handle_ndvi_error(exc)


@router.get(
    "/raster",
    summary="Download georeferenced Sentinel-2 NDVI float32 GeoTIFF",
    responses={200: {"content": {"image/tiff": {}}}},
)
def download_georeferenced_ndvi_raster(
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0),
    bbox: Optional[str] = Query(None),
    date: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    provider: str = Query("sentinel2"),
    radius_km: float = Query(1.5, ge=0.2, le=50.0),
    max_cloud: float = Query(25.0, ge=0.0, le=100.0),
    resolution_m: float = Query(10.0, ge=10.0, le=60.0),
):
    try:
        tif_bytes, filename = export_location_ndvi_geotiff(
            lat=lat,
            lng=lng,
            bbox=bbox,
            date=date,
            start_date=start_date,
            end_date=end_date,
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
        return _handle_ndvi_error(exc)
