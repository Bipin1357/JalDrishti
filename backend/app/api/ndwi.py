"""
API routes for McFeeters Sentinel-2 NDWI Calculation, Georeferenced Raster Export,
and Historical Water Surface Comparison.

Computes McFeeters NDWI strictly from Sentinel-2 B03 (Green) and B08 (NIR) spectral bands:
    NDWI = (B03 - B08) / (B03 + B08)
Distinct from Xu MNDWI = (B03 - B11) / (B03 + B11) which uses 20m SWIR-1.
"""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import JSONResponse

try:
    from app.services.ndvi_service import MissingBandDataError
    from app.services.ndwi_service import (
        analyze_location_ndwi,
        compare_historical_ndwi,
        export_location_ndwi_geotiff,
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
    from backend.app.services.ndvi_service import MissingBandDataError
    from backend.app.services.ndwi_service import (
        analyze_location_ndwi,
        compare_historical_ndwi,
        export_location_ndwi_geotiff,
    )
    from backend.app.services.satellite_providers import (
        InvalidSatelliteQueryError,
        ProviderAuthError,
        ProviderRateLimitError,
        ProviderTimeoutError,
        SatelliteProviderError,
        SceneNotFoundError,
    )

router = APIRouter(prefix="/api/ndwi", tags=["NDWI Surface Water Analysis"])


def _handle_ndwi_error(err: Exception):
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
    raise HTTPException(status_code=502, detail=f"NDWI computation failed: {str(err)}")


@router.get(
    "/analyze",
    summary="Compute location-specific McFeeters NDWI from Sentinel-2 B03 & B08 bands",
    description=(
        "Computes McFeeters NDWI = (B03 - B08) / (B03 + B08) from spatially aligned Sentinel-2 Green and NIR bands, "
        "distinct from SWIR-based MNDWI = (B03 - B11) / (B03 + B11)."
    ),
)
def get_location_ndwi(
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
        return analyze_location_ndwi(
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
        return _handle_ndwi_error(exc)


@router.get(
    "/compare",
    summary="Compare historical McFeeters Sentinel-2 NDWI rasters",
    description="Computes synchronized before-and-after Sentinel-2 NDWI rasters and ΔNDWI water extent change maps.",
)
def get_historical_ndwi_comparison(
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
        return compare_historical_ndwi(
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
        return _handle_ndwi_error(exc)


@router.get(
    "/raster",
    summary="Download georeferenced McFeeters Sentinel-2 NDWI float32 GeoTIFF",
    responses={200: {"content": {"image/tiff": {}}}},
)
def download_georeferenced_ndwi_raster(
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
        tif_bytes, filename = export_location_ndwi_geotiff(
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
        return _handle_ndwi_error(exc)
