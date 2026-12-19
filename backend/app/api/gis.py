"""
FastAPI routes for GIS layers, GeoJSON exports, and PostGIS spatial queries.
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

try:
    from app.services.db_migrations import get_migration_status
    from app.services.gis_postgis import (
        get_ai_detections_geojson,
        get_evidence_geojson,
        get_gis_status,
        get_watersheds_geojson,
        intersect_polygon_spatial,
        locate_point_in_watershed,
        query_bbox_spatial,
        query_nearby_assets,
        register_watershed_boundary,
        transform_coordinates,
    )
except ImportError:
    from backend.app.services.db_migrations import get_migration_status
    from backend.app.services.gis_postgis import (
        get_ai_detections_geojson,
        get_evidence_geojson,
        get_gis_status,
        get_watersheds_geojson,
        intersect_polygon_spatial,
        locate_point_in_watershed,
        query_bbox_spatial,
        query_nearby_assets,
        register_watershed_boundary,
        transform_coordinates,
    )

router = APIRouter(prefix="/api/gis", tags=["GIS & PostGIS"])


class PolygonIntersectRequest(BaseModel):
    geometry: Dict[str, Any] = Field(..., description="GeoJSON Polygon or MultiPolygon in EPSG:4326")


class WatershedCreateRequest(BaseModel):
    code: str = Field(..., min_length=2, description="Unique watershed basin code")
    name: str = Field(..., min_length=2, description="Watershed name")
    region: str = Field(..., min_length=2, description="State or region name")
    description: str = Field("", description="Catchment description")
    color: str = Field("#10b981", description="Hex display color")
    coordinates: List[List[List[float]]] = Field(..., description="GeoJSON Polygon ring coordinates [[[lng, lat], ...]]")


@router.get("/status")
def gis_engine_status():
    """Return active GIS/PostGIS engine status, SRID, GIST indexes, migrations, and layer counts."""
    return get_gis_status()


@router.get("/migrations")
def gis_migration_status():
    """Inspect PostGIS database migration versions and rollback availability."""
    return get_migration_status()


@router.get("/watersheds")
def list_watersheds_geojson():
    """Return micro-watershed catchment polygons as an RFC 7946 GeoJSON FeatureCollection."""
    return get_watersheds_geojson()


@router.post("/watersheds", status_code=201)
def create_or_update_watershed(req: WatershedCreateRequest):
    """Store a validated EPSG:4326 watershed polygon boundary with metric UTM area calculation."""
    try:
        return register_watershed_boundary(
            code=req.code,
            name=req.name,
            region=req.region,
            coordinates=req.coordinates,
            description=req.description,
            color=req.color,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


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


@router.get("/detections")
def list_ai_detections_geojson(
    category: Optional[str] = Query(None, description="Filter by target class key (water_bodies, garbage_waste, etc.)"),
    watershed_code: Optional[str] = Query(None, description="Filter by watershed code"),
):
    """Return stored geo-referenced AI detections as an RFC 7946 GeoJSON FeatureCollection (EPSG:4326)."""
    return get_ai_detections_geojson(category=category, watershed_code=watershed_code)


@router.get("/bbox")
def spatial_bbox_query(
    bbox: str = Query(..., description="WGS84 bounding box: west,south,east,north"),
    status: Optional[str] = Query(None, description="Optional evidence status filter"),
    category: Optional[str] = Query(None, description="Optional AI detection class filter"),
):
    """Query watersheds, evidence points & AI detections intersecting an EPSG:4326 bounding box."""
    parts = [p.strip() for p in bbox.split(",") if p.strip()]
    if len(parts) != 4:
        raise HTTPException(status_code=400, detail="bbox must contain 4 coordinates: west,south,east,north.")
    try:
        vals = [float(p) for p in parts]
        return query_bbox_spatial(vals, status=status, category=category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/intersect")
def spatial_polygon_intersect(req: PolygonIntersectRequest):
    """Compute polygon intersection and geodesic overlap area (ha) across GIS layers."""
    try:
        return intersect_polygon_spatial(req.geometry)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/transform")
def spatial_transform_coordinates(
    lng: float = Query(..., description="X / Longitude coordinate"),
    lat: float = Query(..., description="Y / Latitude coordinate"),
    src_crs: str = Query("EPSG:4326", description="Source CRS (e.g. EPSG:4326)"),
    dst_crs: str = Query("AUTO_UTM", description="Target CRS ('AUTO_UTM', 'EPSG:3857', 'EPSG:32643', etc.)"),
):
    """Transform coordinates between WGS84 (EPSG:4326), Web Mercator, and local UTM metric CRSs."""
    try:
        return transform_coordinates(lng=lng, lat=lat, src_crs=src_crs, dst_crs=dst_crs)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Coordinate transformation failed: {str(exc)}")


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
