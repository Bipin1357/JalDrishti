"""
FastAPI routes for unified multi-provider satellite imagery search, fetching,
before-and-after temporal comparison, and change detection.
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

try:
    from app.services.satellite_apis import (
        KNOWN_WATERSHED_LOCATIONS,
        compare_satellite_imagery,
        fetch_satellite_image,
        geocode_location,
        search_satellite_scenes,
    )
    from app.services.satellite_providers import (
        ProviderRateLimitError,
        SatelliteProviderError,
        provider_registry,
    )
except ImportError:
    from backend.app.services.satellite_apis import (
        KNOWN_WATERSHED_LOCATIONS,
        compare_satellite_imagery,
        fetch_satellite_image,
        geocode_location,
        search_satellite_scenes,
    )
    from backend.app.services.satellite_providers import (
        ProviderRateLimitError,
        SatelliteProviderError,
        provider_registry,
    )

router = APIRouter(prefix="/api/satellite", tags=["Satellite Imagery"])


# ---------------------------------------------------------------------------
# OpenAPI Schema Models
# ---------------------------------------------------------------------------

class IndexStats(BaseModel):
    min: Optional[float] = None
    max: Optional[float] = None
    mean: Optional[float] = None


class DateRangeModel(BaseModel):
    start: str
    end: str


class SatelliteImageResponse(BaseModel):
    provider: str = Field(..., description="Registered provider identifier")
    providerName: str
    authMode: str = Field(..., description="Authentication mode used for the request")
    resolution: str
    resolutionMeters: float
    sceneId: str
    acquisitionDate: str
    acquisitionDatetime: str
    requestedDate: str
    dateRange: DateRangeModel
    cloudCoverPct: Optional[float] = None
    platform: str
    lat: float
    lng: float
    radiusKm: float
    bbox: List[float] = Field(..., description="[west, south, east, north] WGS84 bounding box")
    width: int
    height: int
    imageDataUrl: str
    ndviImageDataUrl: Optional[str] = None
    ndwiImageDataUrl: Optional[str] = None
    ndvi: Optional[IndexStats] = None
    ndwi: Optional[IndexStats] = None
    coverBreakdown: Optional[Dict[str, float]] = None
    assetReferences: Dict[str, str] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    releaseId: Optional[str] = None
    releaseTitle: Optional[str] = None
    zoom: Optional[int] = None


class SatelliteLocationRequest(BaseModel):
    lat: Optional[float] = Field(None, ge=-90.0, le=90.0)
    lng: Optional[float] = Field(None, ge=-180.0, le=180.0)
    bbox: Optional[List[float]] = None
    geometry: Optional[Dict[str, Any]] = Field(None, description="GeoJSON Polygon or MultiPolygon boundary")
    date: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    provider: str = "copernicus_cdse"
    radius_km: float = Field(2.0, ge=0.2, le=50.0)
    max_cloud: float = Field(25.0, ge=0.0, le=100.0)
    resolution_m: float = Field(10.0, ge=0.3, le=1000.0)
    zoom: Optional[int] = Field(None, ge=12, le=18)


class SatelliteSearchResponse(BaseModel):
    provider: str
    providerName: str
    query: Dict[str, Any]
    count: int
    scenes: List[Dict[str, Any]]


class SatelliteCompareResponse(BaseModel):
    lat: float
    lng: float
    bbox: List[float]
    beforeDate: str
    afterDate: str
    radiusKm: float
    maxCloudPct: float
    resolutionMeters: float
    providers: Dict[str, Any]
    errors: Optional[Dict[str, str]] = None


def _raise_http_for_provider_error(exc: SatelliteProviderError) -> None:
    headers = None
    if isinstance(exc, ProviderRateLimitError) and exc.retry_after_s:
        headers = {"Retry-After": str(int(round(exc.retry_after_s)))}
    raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/providers",
    summary="List registered satellite imagery providers",
    description="Returns metadata, authentication readiness, and capabilities for all registered providers.",
)
def list_satellite_providers():
    """Return metadata for registered satellite imagery providers and preset watershed locations."""
    return {
        "providers": provider_registry.list_providers(),
        "presetLocations": KNOWN_WATERSHED_LOCATIONS,
    }


@router.get(
    "/geocode",
    summary="Geocode village or watershed name",
    description="Resolves a village, city, or watershed name into WGS84 latitude/longitude coordinates.",
)
def search_location(q: str = Query(..., min_length=2, description="Village, city, or watershed name")):
    """Resolve a place or watershed name into latitude/longitude coordinates."""
    return {"query": q, "results": geocode_location(q)}


@router.get(
    "/search",
    response_model=SatelliteSearchResponse,
    summary="Search available satellite scenes",
    description="Search scenes filtered by lat/lng or bbox, date range, cloud cover %, and spatial resolution.",
    responses={
        400: {"description": "Invalid coordinates, bounding box, date range, or provider"},
        429: {"description": "Upstream provider rate limit exceeded"},
        502: {"description": "Upstream provider or authentication error"},
        504: {"description": "Upstream provider timeout"},
    },
)
def search_scenes(
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0, description="Latitude in decimal degrees"),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0, description="Longitude in decimal degrees"),
    bbox: Optional[str] = Query(None, description="WGS84 bounding box: west,south,east,north"),
    date: Optional[str] = Query(None, description="Center target date (YYYY-MM-DD)"),
    start_date: Optional[str] = Query(None, description="Range start date (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="Range end date (YYYY-MM-DD)"),
    provider: str = Query("copernicus_cdse", description="Provider ID ('copernicus_cdse', 'esri_wayback', 'sentinel2')"),
    radius_km: float = Query(2.0, ge=0.2, le=50.0, description="Half-width radius in km when bbox is omitted"),
    max_cloud: float = Query(25.0, ge=0.0, le=100.0, description="Maximum cloud cover percentage"),
    resolution_m: float = Query(10.0, ge=0.3, le=1000.0, description="Target spatial resolution in meters"),
):
    """Search satellite scenes matching spatial, temporal, cloud, and resolution filters."""
    try:
        return search_satellite_scenes(
            provider=provider,
            lat=lat,
            lng=lng,
            bbox=bbox,
            date=date,
            start_date=start_date,
            end_date=end_date,
            radius_km=radius_km,
            max_cloud=max_cloud,
            resolution_m=resolution_m,
        )
    except SatelliteProviderError as prov_err:
        _raise_http_for_provider_error(prov_err)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite scene search failed: {str(exc)}")


@router.post(
    "/search",
    response_model=SatelliteSearchResponse,
    summary="Search satellite scenes by GeoJSON boundary or coordinates",
)
def search_scenes_post(req: SatelliteLocationRequest):
    """Search satellite scenes using coordinates, bbox, or a GeoJSON Polygon/MultiPolygon boundary."""
    try:
        return search_satellite_scenes(
            provider=req.provider,
            lat=req.lat,
            lng=req.lng,
            bbox=req.bbox,
            geometry=req.geometry,
            date=req.date,
            start_date=req.start_date,
            end_date=req.end_date,
            radius_km=req.radius_km,
            max_cloud=req.max_cloud,
            resolution_m=req.resolution_m,
        )
    except SatelliteProviderError as prov_err:
        _raise_http_for_provider_error(prov_err)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite scene search failed: {str(exc)}")


def _sync_scene_to_supabase(scene: Dict[str, Any]) -> None:
    try:
        try:
            from app.services.supabase_db import persist_satellite_scene_record
        except ImportError:
            from backend.app.services.supabase_db import persist_satellite_scene_record
        loc = scene.get("coordinates") or {}
        if loc.get("lat") is not None and loc.get("lng") is not None and scene.get("bbox"):
            persist_satellite_scene_record(
                provider=scene.get("provider", "copernicus_cdse"),
                scene_id=str(scene.get("sceneId") or f"{scene.get('provider')}_{scene.get('acquisitionDate')}"),
                acquisition_date=str(scene.get("acquisitionDate") or ""),
                lat=float(loc["lat"]),
                lng=float(loc["lng"]),
                bbox=scene["bbox"],
                cloud_cover_pct=scene.get("cloudCoverPct"),
                resolution_m=scene.get("resolutionMeters"),
                preview_image_base64=scene.get("imageDataUrl"),
                metadata=scene.get("metadata"),
            )
    except Exception:
        pass


@router.get(
    "/fetch",
    response_model=SatelliteImageResponse,
    summary="Fetch single-date satellite image",
    description="Fetches genuine imagery and consistent metadata from the selected provider.",
    responses={
        400: {"description": "Invalid query parameters"},
        404: {"description": "No matching satellite scenes found"},
        429: {"description": "Upstream provider rate limit exceeded"},
        502: {"description": "Upstream provider or authentication error"},
        504: {"description": "Upstream provider timeout"},
    },
)
def fetch_location_satellite_image(
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0, description="Latitude in decimal degrees"),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0, description="Longitude in decimal degrees"),
    bbox: Optional[str] = Query(None, description="WGS84 bounding box: west,south,east,north"),
    date: Optional[str] = Query(None, description="Target acquisition date (YYYY-MM-DD)"),
    start_date: Optional[str] = Query(None, description="Optional range start date (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="Optional range end date (YYYY-MM-DD)"),
    provider: str = Query("copernicus_cdse", description="Provider ID ('copernicus_cdse', 'esri_wayback', 'sentinel2')"),
    radius_km: float = Query(2.0, ge=0.2, le=50.0, description="Half-width of bounding box in km"),
    zoom: Optional[int] = Query(None, ge=12, le=18, description="Optional tile zoom (Esri Wayback)"),
    max_cloud: float = Query(25.0, ge=0.0, le=100.0, description="Max cloud cover %"),
    resolution_m: float = Query(10.0, ge=0.3, le=1000.0, description="Target spatial resolution in meters"),
):
    """Fetch a single location-based satellite image conforming to the canonical schema."""
    try:
        scene = fetch_satellite_image(
            provider=provider,
            lat=lat,
            lng=lng,
            bbox=bbox,
            date=date,
            start_date=start_date,
            end_date=end_date,
            radius_km=radius_km,
            max_cloud=max_cloud,
            resolution_m=resolution_m,
            zoom=zoom,
        )
        _sync_scene_to_supabase(scene)
        return scene
    except SatelliteProviderError as prov_err:
        _raise_http_for_provider_error(prov_err)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite API fetch failed: {str(exc)}")


@router.post(
    "/fetch",
    response_model=SatelliteImageResponse,
    summary="Fetch satellite image by GeoJSON boundary or coordinates",
)
def fetch_location_satellite_image_post(req: SatelliteLocationRequest):
    """Fetch satellite imagery using coordinates, bbox, or a GeoJSON Polygon/MultiPolygon boundary."""
    try:
        scene = fetch_satellite_image(
            provider=req.provider,
            lat=req.lat,
            lng=req.lng,
            bbox=req.bbox,
            geometry=req.geometry,
            date=req.date,
            start_date=req.start_date,
            end_date=req.end_date,
            radius_km=req.radius_km,
            max_cloud=req.max_cloud,
            resolution_m=req.resolution_m,
            zoom=req.zoom,
        )
        _sync_scene_to_supabase(scene)
        return scene
    except SatelliteProviderError as prov_err:
        _raise_http_for_provider_error(prov_err)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite API fetch failed: {str(exc)}")


@router.get(
    "/compare",
    response_model=SatelliteCompareResponse,
    summary="Compare before-and-after satellite imagery",
    description="Fetches before and after imagery across one or more providers and runs change detection.",
    responses={
        400: {"description": "Invalid query parameters"},
        429: {"description": "Upstream provider rate limit exceeded"},
        502: {"description": "Upstream provider failure"},
    },
)
def compare_before_after_satellite(
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0, description="Latitude in decimal degrees"),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0, description="Longitude in decimal degrees"),
    bbox: Optional[str] = Query(None, description="WGS84 bounding box: west,south,east,north"),
    before_date: Optional[str] = Query(None, description="Before target date (YYYY-MM-DD)"),
    after_date: Optional[str] = Query(None, description="After target date (YYYY-MM-DD)"),
    before_start_date: Optional[str] = Query(None, description="Before range start (YYYY-MM-DD)"),
    before_end_date: Optional[str] = Query(None, description="Before range end (YYYY-MM-DD)"),
    after_start_date: Optional[str] = Query(None, description="After range start (YYYY-MM-DD)"),
    after_end_date: Optional[str] = Query(None, description="After range end (YYYY-MM-DD)"),
    provider: str = Query("both", description="'both' (copernicus_cdse + esri_wayback), 'all', or comma-separated IDs"),
    radius_km: float = Query(2.0, ge=0.2, le=50.0, description="Half-width of bounding box in km"),
    zoom: Optional[int] = Query(None, ge=12, le=18, description="Optional tile zoom (Esri Wayback)"),
    max_cloud: float = Query(25.0, ge=0.0, le=100.0, description="Max cloud cover %"),
    resolution_m: float = Query(10.0, ge=0.3, le=1000.0, description="Target spatial resolution in meters"),
):
    """Fetch before-and-after satellite imagery across providers and compute change metrics."""
    try:
        return compare_satellite_imagery(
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
            zoom=zoom,
            max_cloud=max_cloud,
            resolution_m=resolution_m,
        )
    except SatelliteProviderError as prov_err:
        _raise_http_for_provider_error(prov_err)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite comparison failed: {str(exc)}")


@router.get(
    "/change-detection",
    summary="Run satellite image change detection",
    description="Executes illumination-normalized Lab + Sobel change detection and Sentinel-2 spectral deltas.",
)
def run_satellite_change_detection(
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0, description="Latitude in decimal degrees"),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0, description="Longitude in decimal degrees"),
    bbox: Optional[str] = Query(None, description="WGS84 bounding box: west,south,east,north"),
    before_date: Optional[str] = Query(None, description="Before date (YYYY-MM-DD)"),
    after_date: Optional[str] = Query(None, description="After date (YYYY-MM-DD)"),
    before_start_date: Optional[str] = Query(None, description="Before range start (YYYY-MM-DD)"),
    before_end_date: Optional[str] = Query(None, description="Before range end (YYYY-MM-DD)"),
    after_start_date: Optional[str] = Query(None, description="After range start (YYYY-MM-DD)"),
    after_end_date: Optional[str] = Query(None, description="After range end (YYYY-MM-DD)"),
    provider: str = Query("both", description="'both', 'all', or comma-separated provider IDs"),
    radius_km: float = Query(2.0, ge=0.2, le=50.0, description="Half-width of bounding box in km"),
    zoom: Optional[int] = Query(None, ge=12, le=18, description="Optional tile zoom (Esri Wayback)"),
    max_cloud: float = Query(25.0, ge=0.0, le=100.0, description="Max cloud cover %"),
    resolution_m: float = Query(10.0, ge=0.3, le=1000.0, description="Target spatial resolution in meters"),
):
    """Run visual and spectral change detection across selected providers."""
    try:
        result = compare_satellite_imagery(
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
            zoom=zoom,
            max_cloud=max_cloud,
            resolution_m=resolution_m,
        )
        summary = {}
        for prov_id, prov_data in (result.get("providers") or {}).items():
            comp = prov_data["comparison"]
            summary[prov_id] = {
                "providerName": prov_data["providerName"],
                "beforeDate": prov_data["before"]["acquisitionDate"],
                "afterDate": prov_data["after"]["acquisitionDate"],
                "changeSeverity": comp.get("changeSeverity"),
                "significantChangeAreaPct": comp.get("significantChangeAreaPct"),
                "structuralChangePct": comp.get("structuralChangePct"),
                "detectedRegionsCount": comp.get("detectedRegionsCount"),
                "detectedRegions": comp.get("detectedRegions"),
                "spectralDelta": comp.get("spectralDelta"),
            }
        return {**result, "changeSummary": summary}
    except SatelliteProviderError as prov_err:
        _raise_http_for_provider_error(prov_err)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite change detection failed: {str(exc)}")
