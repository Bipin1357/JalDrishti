"""
FastAPI routes for GIS layers, GeoJSON exports, and PostGIS spatial queries.
"""

from typing import Optional
from fastapi import APIRouter, Query

try:
    from app.services.gis_postgis import (
        get_evidence_geojson,
        get_gis_status,
        get_watersheds_geojson,
        locate_point_in_watershed,
        query_nearby_assets,
    )
except ImportError:
    from backend.app.services.gis_postgis import (
        get_evidence_geojson,
        get_gis_status,
        get_watersheds_geojson,
        locate_point_in_watershed,
        query_nearby_assets,
    )

router = APIRouter(prefix="/api/gis", tags=["GIS & PostGIS"])


@router.get("/status")
def gis_engine_status():
    """Return active GIS/PostGIS engine status, SRID, spatial indexes, and layer counts."""
    return get_gis_status()


@router.get("/watersheds")
def list_watersheds_geojson():
    """Return micro-watershed catchment polygons as an RFC 7946 GeoJSON FeatureCollection."""
    return get_watersheds_geojson()


@router.get("/evidence")
def list_evidence_geojson(
    status: Optional[str] = Query(None, description="Filter by verification status (e.g. Verified, Needs Review)"),
    risk: Optional[str] = Query(None, description="Filter by risk level (Low, Medium, High)"),
    asset_type: Optional[str] = Query(None, description="Filter by asset type substring"),
    watershed_code: Optional[str] = Query(None, description="Filter by containing watershed code"),
):
    """Return geo-coded watershed field evidence as an RFC 7946 GeoJSON FeatureCollection."""
    return get_evidence_geojson(
        status=status,
        risk=risk,
        asset_type=asset_type,
        watershed_code=watershed_code,
    )


@router.get("/nearby")
def find_nearby_assets(
    lat: float = Query(..., ge=-90.0, le=90.0, description="Query latitude"),
    lng: float = Query(..., ge=-180.0, le=180.0, description="Query longitude"),
    radius_km: float = Query(50.0, ge=0.5, le=2000.0, description="Search radius in kilometers"),
    limit: int = Query(20, ge=1, le=100, description="Maximum results"),
):
    """Find geo-coded assets within `radius_km` of (lat, lng) and identify containing watershed."""
    return query_nearby_assets(lat=lat, lng=lng, radius_km=radius_km, limit=limit)


@router.get("/point-lookup")
def lookup_point_watershed(
    lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude"),
    lng: float = Query(..., ge=-180.0, le=180.0, description="Longitude"),
):
    """Perform point-in-polygon watershed containment lookup for (lat, lng)."""
    return locate_point_in_watershed(lat=lat, lng=lng)
