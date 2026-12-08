"""
FastAPI routes for location-based satellite image fetching and before-and-after
comparison across Sentinel-2 L2A (Element84 STAC) and Esri World Imagery Wayback.
"""

from typing import Optional
from fastapi import APIRouter, HTTPException, Query

try:
    from app.services.satellite_apis import (
        KNOWN_WATERSHED_LOCATIONS,
        compare_satellite_imagery,
        fetch_esri_wayback_location_image,
        fetch_sentinel2_location_image,
        geocode_location,
        get_wayback_releases,
    )
except ImportError:
    from backend.app.services.satellite_apis import (
        KNOWN_WATERSHED_LOCATIONS,
        compare_satellite_imagery,
        fetch_esri_wayback_location_image,
        fetch_sentinel2_location_image,
        geocode_location,
        get_wayback_releases,
    )

router = APIRouter(prefix="/api/satellite", tags=["Satellite Imagery"])


@router.get("/providers")
def list_satellite_providers():
    """Return metadata for the two integrated satellite imagery APIs and preset locations."""
    wayback_summary = {"count": 0, "earliest": None, "latest": None}
    try:
        releases = get_wayback_releases()
        if releases:
            wayback_summary = {
                "count": len(releases),
                "earliest": releases[0]["date"],
                "latest": releases[-1]["date"],
            }
    except Exception:
        pass

    return {
        "providers": [
            {
                "id": "sentinel2",
                "name": "Sentinel-2 L2A (Element84 Earth Search STAC)",
                "resolution": "10m Multispectral",
                "capabilities": ["True-color RGB", "NDVI & NDWI Spectral Indices", "Cloud Cover Filtering"],
                "coverage": "Global (2017-present)",
            },
            {
                "id": "esri_wayback",
                "name": "Esri World Imagery Wayback",
                "resolution": "~0.5m-1.5m High-Res Optical",
                "capabilities": ["Sub-meter Structural Inspection", "Historical Archive Snapshots"],
                "coverage": f"Global ({wayback_summary['earliest'] or '2014-02-20'} to {wayback_summary['latest'] or 'present'})",
                "releasesCount": wayback_summary["count"],
            },
        ],
        "presetLocations": KNOWN_WATERSHED_LOCATIONS,
    }


@router.get("/geocode")
def search_location(q: str = Query(..., min_length=2, description="Village, city, or watershed name")):
    """Resolve a place or watershed name into latitude/longitude coordinates."""
    return {"query": q, "results": geocode_location(q)}


@router.get("/fetch")
def fetch_location_satellite_image(
    lat: float = Query(..., ge=-85.0, le=85.0, description="Latitude in decimal degrees"),
    lng: float = Query(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees"),
    date: str = Query(..., description="Target acquisition date (YYYY-MM-DD)"),
    provider: str = Query("sentinel2", description="Satellite API: 'sentinel2' or 'esri_wayback'"),
    radius_km: float = Query(2.0, ge=0.3, le=20.0, description="Half-width of bounding box in km"),
    zoom: Optional[int] = Query(None, ge=12, le=18, description="Optional tile zoom (Esri Wayback)"),
    max_cloud: float = Query(25.0, ge=1.0, le=100.0, description="Max cloud cover % (Sentinel-2)"),
):
    """Fetch a single location-based satellite image for the given coordinates and date."""
    try:
        if provider == "sentinel2":
            return fetch_sentinel2_location_image(
                lat=lat,
                lng=lng,
                target_date=date,
                radius_km=radius_km,
                max_cloud=max_cloud,
            )
        if provider == "esri_wayback":
            return fetch_esri_wayback_location_image(
                lat=lat,
                lng=lng,
                target_date=date,
                radius_km=radius_km,
                zoom=zoom,
            )
        raise ValueError(f"Unsupported provider '{provider}'. Choose 'sentinel2' or 'esri_wayback'.")
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except LookupError as not_found_err:
        raise HTTPException(status_code=404, detail=str(not_found_err))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite API fetch failed: {str(exc)}")


@router.get("/compare")
def compare_before_after_satellite(
    lat: float = Query(..., ge=-85.0, le=85.0, description="Latitude in decimal degrees"),
    lng: float = Query(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees"),
    before_date: str = Query(..., description="Before date (YYYY-MM-DD)"),
    after_date: str = Query(..., description="After date (YYYY-MM-DD)"),
    provider: str = Query("both", description="'sentinel2', 'esri_wayback', or 'both'"),
    radius_km: float = Query(2.0, ge=0.3, le=20.0, description="Half-width of bounding box in km"),
    zoom: Optional[int] = Query(None, ge=12, le=18, description="Optional tile zoom (Esri Wayback)"),
    max_cloud: float = Query(25.0, ge=1.0, le=100.0, description="Max cloud cover % (Sentinel-2)"),
):
    """
    Fetch before-and-after satellite imagery at (lat, lng) across one or both
    integrated satellite imagery APIs and compute change metrics.
    """
    try:
        return compare_satellite_imagery(
            lat=lat,
            lng=lng,
            before_date=before_date,
            after_date=after_date,
            provider=provider,
            radius_km=radius_km,
            zoom=zoom,
            max_cloud=max_cloud,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite comparison failed: {str(exc)}")


@router.get("/change-detection")
def run_satellite_change_detection(
    lat: float = Query(..., ge=-85.0, le=85.0, description="Latitude in decimal degrees"),
    lng: float = Query(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees"),
    before_date: str = Query(..., description="Before date (YYYY-MM-DD)"),
    after_date: str = Query(..., description="After date (YYYY-MM-DD)"),
    provider: str = Query("both", description="'sentinel2', 'esri_wayback', or 'both'"),
    radius_km: float = Query(2.0, ge=0.3, le=20.0, description="Half-width of bounding box in km"),
    zoom: Optional[int] = Query(None, ge=12, le=18, description="Optional tile zoom (Esri Wayback)"),
    max_cloud: float = Query(25.0, ge=1.0, le=100.0, description="Max cloud cover % (Sentinel-2)"),
):
    """
    Run illumination-normalized visual change detection (hotspot regions, structural edge delta)
    plus Sentinel-2 NDVI/NDWI spectral change classification at the given coordinates.
    """
    try:
        result = compare_satellite_imagery(
            lat=lat,
            lng=lng,
            before_date=before_date,
            after_date=after_date,
            provider=provider,
            radius_km=radius_km,
            zoom=zoom,
            max_cloud=max_cloud,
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
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Satellite change detection failed: {str(exc)}")
