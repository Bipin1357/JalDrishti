"""
GIS & PostGIS Spatial Service for JalDrishti.

Provides EPSG:4326 (WGS84) spatial queries, RFC 7946 GeoJSON exports,
point-in-polygon watershed basin containment, and radius proximity search.

Execution Modes:
  1. Live PostGIS (via Supabase PostgREST RPCs / PostgreSQL tables defined in
     backend/db/postgis_schema.sql) when SUPABASE_URL & SUPABASE_KEY are active
     and PostGIS RPCs are deployed.
  2. In-process WGS84 Spatial Engine fallback (Haversine geodesic distance,
     ray-casting point-in-polygon, spherical polygon area) when running without
     database credentials or prior to running the PostGIS SQL migration.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from app.core.supabase import supabase
except ImportError:
    from backend.app.core.supabase import supabase

EARTH_RADIUS_M = 6371008.8
SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "db" / "postgis_schema.sql"

# Reference to the active in-memory evidence list registered by main.py
_evidence_registry: List[Dict[str, Any]] = []

# Canonical Indian Micro-Watershed Basins (coordinates as [lng, lat] GeoJSON rings)
WATERSHED_BASINS: List[Dict[str, Any]] = [
    {
        "code": "MH-AHM-01",
        "name": "Ralegan Siddhi & Hiware Bazar Micro-Watershed",
        "region": "Maharashtra",
        "description": "Area: ~3,400 Ha • Deccan Traps Basalt Catchment",
        "color": "#10b981",
        "coordinates": [[
            [74.38, 18.88],
            [74.42, 19.08],
            [74.63, 19.09],
            [74.66, 18.99],
            [74.52, 18.87],
            [74.38, 18.88],
        ]],
    },
    {
        "code": "RJ-ALW-02",
        "name": "Arvari River Basin (Alwar)",
        "region": "Rajasthan",
        "description": "Tarun Bharat Sangh Johad Community Watershed",
        "color": "#eab308",
        "coordinates": [[
            [76.17, 27.12],
            [76.20, 27.26],
            [76.32, 27.24],
            [76.29, 27.14],
            [76.17, 27.12],
        ]],
    },
    {
        "code": "TS-RNR-03",
        "name": "Adarsha Watershed (Kothapally, ICRISAT)",
        "region": "Telangana",
        "description": "Area: 465 Ha • Semi-Arid Tropical Benchmark Watershed",
        "color": "#06b6d4",
        "coordinates": [[
            [78.08, 17.34],
            [78.09, 17.41],
            [78.16, 17.40],
            [78.14, 17.33],
            [78.08, 17.34],
        ]],
    },
    {
        "code": "GJ-RAJ-04",
        "name": "Bhadar Tributary Catchment (Jasdan, Saurashtra)",
        "region": "Gujarat",
        "description": "Sardar Patel Water Conservation Project",
        "color": "#3b82f6",
        "coordinates": [[
            [71.16, 22.00],
            [71.18, 22.07],
            [71.26, 22.06],
            [71.23, 21.99],
            [71.16, 22.00],
        ]],
    },
    {
        "code": "UK-ALM-05",
        "name": "Kosi River Springshed Catchment (Almora, Kumaon)",
        "region": "Uttarakhand",
        "description": "Himalayan Spring Rejuvenation Zone",
        "color": "#14b8a6",
        "coordinates": [[
            [79.60, 29.56],
            [79.62, 29.64],
            [79.70, 29.63],
            [79.67, 29.55],
            [79.60, 29.56],
        ]],
    },
    {
        "code": "AP-ATP-06",
        "name": "Rayalaseema Drought-Prone Basin (Anantapur)",
        "region": "Andhra Pradesh",
        "description": "PMKSY-WDC Integrated Watershed",
        "color": "#f97316",
        "coordinates": [[
            [77.67, 14.36],
            [77.70, 14.47],
            [77.78, 14.45],
            [77.75, 14.35],
            [77.67, 14.36],
        ]],
    },
    {
        "code": "MP-STN-07",
        "name": "Satna Ken-Tributary Micro-Basin",
        "region": "Madhya Pradesh",
        "description": "Area: ~1,840 Ha • Hydro-DEM Delineated",
        "color": "#8b5cf6",
        "coordinates": [[
            [80.805, 24.595],
            [80.858, 24.591],
            [80.875, 24.568],
            [80.854, 24.536],
            [80.812, 24.545],
            [80.796, 24.576],
            [80.805, 24.595],
        ]],
    },
]


def register_evidence_store(records: List[Dict[str, Any]]) -> None:
    """Bind the FastAPI in-memory evidence list so GIS endpoints stay synchronized."""
    global _evidence_registry
    _evidence_registry = records


def parse_gps_string(gps_str: Optional[str]) -> Optional[Tuple[float, float]]:
    """Parse a 'lat, lng' GPS string into validated (lat, lng) decimal degrees."""
    if not gps_str:
        return None
    parts = [p.strip() for p in str(gps_str).replace(";", ",").split(",")]
    nums: List[float] = []
    for part in parts:
        try:
            nums.append(float(part))
        except ValueError:
            continue
    if len(nums) >= 2:
        lat, lng = nums[0], nums[1]
        if -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0:
            return (lat, lng)
    return None


def _haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute geodesic surface distance in meters between two WGS84 points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lng2 - lng1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _point_in_ring(lng: float, lat: float, ring: List[List[float]]) -> bool:
    """Ray-casting point-in-polygon check over a GeoJSON [lng, lat] ring."""
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        intersects = ((yi > lat) != (yj > lat)) and (
            lng < (xj - xi) * (lat - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _polygon_area_hectares(ring: List[List[float]]) -> float:
    """Approximate geodesic polygon area in hectares using spherical excess formula."""
    if len(ring) < 3:
        return 0.0
    total = 0.0
    for i in range(len(ring) - 1):
        lng1, lat1 = math.radians(ring[i][0]), math.radians(ring[i][1])
        lng2, lat2 = math.radians(ring[i + 1][0]), math.radians(ring[i + 1][1])
        total += (lng2 - lng1) * (2.0 + math.sin(lat1) + math.sin(lat2))
    area_m2 = abs(total * (EARTH_RADIUS_M ** 2) / 2.0)
    return round(area_m2 / 10000.0, 2)


def _ring_centroid(ring: List[List[float]]) -> Tuple[float, float]:
    """Compute [lat, lng] centroid of a closed GeoJSON ring."""
    pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
    if not pts:
        return (22.0, 79.0)
    avg_lng = sum(p[0] for p in pts) / len(pts)
    avg_lat = sum(p[1] for p in pts) / len(pts)
    return (round(avg_lat, 5), round(avg_lng, 5))


def _distance_to_ring_meters(lat: float, lng: float, ring: List[List[float]]) -> float:
    """Estimate minimum distance from (lat, lng) to polygon vertices/centroid in meters."""
    if _point_in_ring(lng, lat, ring):
        return 0.0
    return min(_haversine_meters(lat, lng, pt[1], pt[0]) for pt in ring)


def _postgis_rpc_available() -> bool:
    """Return True when Supabase client is configured and PostGIS RPCs respond."""
    if supabase is None:
        return False
    try:
        res = supabase.rpc("jaldrishti_watersheds_geojson", {}).execute()
        return isinstance(res.data, dict) and res.data.get("type") == "FeatureCollection"
    except Exception:
        return False


def get_gis_status() -> Dict[str, Any]:
    """Report active GIS/PostGIS engine mode, SRID, and indexed layer counts."""
    postgis_live = _postgis_rpc_available()
    engine = "postgis_supabase" if postgis_live else "spatial_geojson_engine"
    schema_exists = SCHEMA_PATH.exists()

    return {
        "engine": engine,
        "postgisLive": postgis_live,
        "supabaseConnected": supabase is not None,
        "srid": 4326,
        "coordinateSystem": "WGS 84 (EPSG:4326)",
        "spatialIndexes": ["idx_watersheds_geom (GIST)", "idx_evidence_points_geom (GIST)"],
        "watershedsCount": len(WATERSHED_BASINS),
        "evidencePointsCount": len(_evidence_registry),
        "schemaFile": "backend/db/postgis_schema.sql" if schema_exists else None,
        "rpcFunctions": [
            "jaldrishti_find_nearby_assets",
            "jaldrishti_locate_watershed",
            "jaldrishti_watersheds_geojson",
            "jaldrishti_evidence_geojson",
        ],
    }


def persist_evidence_point(record: Dict[str, Any]) -> bool:
    """
    Persist a newly submitted evidence point into PostGIS (`public.evidence_points`)
    when Supabase is configured. Returns True if persisted remotely, False otherwise.
    """
    if supabase is None:
        return False
    coords = parse_gps_string(record.get("gps"))
    if not coords:
        return False
    lat, lng = coords
    payload = {
        "id": record["id"],
        "village": record["village"],
        "asset_type": record["assetType"],
        "asset_id": record["assetId"],
        "observation": record.get("observation", ""),
        "photo_name": record.get("photoName", ""),
        "lat": lat,
        "lng": lng,
        "status": record.get("status", "Verified"),
        "risk": record.get("risk", "Low"),
        "date_label": record.get("date", ""),
        "quality_score": int(record.get("qualityScore", 90)),
        "cv_confidence": float(record.get("cvConfidence", 0.92)),
    }
    try:
        supabase.table("evidence_points").upsert(payload).execute()
        return True
    except Exception:
        return False


def locate_point_in_watershed(lat: float, lng: float) -> Dict[str, Any]:
    """
    Identify the micro-watershed basin containing (lat, lng) via PostGIS ST_Contains
    or local ray-casting fallback, plus nearest basin distance if outside.
    """
    if supabase is not None:
        try:
            res = supabase.rpc("jaldrishti_locate_watershed", {"q_lat": lat, "q_lng": lng}).execute()
            if res.data:
                row = res.data[0]
                return {
                    "engine": "postgis_supabase",
                    "lat": round(lat, 6),
                    "lng": round(lng, 6),
                    "containsPoint": bool(row.get("contains_point")),
                    "distanceKm": round(float(row.get("distance_meters", 0.0)) / 1000.0, 2),
                    "watershed": {
                        "code": row["code"],
                        "name": row["name"],
                        "region": row["region"],
                        "description": row.get("description", ""),
                        "color": row.get("color", "#10b981"),
                        "areaHectares": row.get("area_hectares"),
                    },
                }
        except Exception:
            pass

    best_match: Optional[Tuple[bool, float, Dict[str, Any]]] = None
    for basin in WATERSHED_BASINS:
        ring = basin["coordinates"][0]
        inside = _point_in_ring(lng, lat, ring)
        dist_m = 0.0 if inside else _distance_to_ring_meters(lat, lng, ring)
        candidate = (inside, dist_m, basin)
        if best_match is None:
            best_match = candidate
        elif candidate[0] and not best_match[0]:
            best_match = candidate
        elif candidate[0] == best_match[0] and candidate[1] < best_match[1]:
            best_match = candidate

    inside, dist_m, basin = best_match  # type: ignore[misc]
    return {
        "engine": "spatial_geojson_engine",
        "lat": round(lat, 6),
        "lng": round(lng, 6),
        "containsPoint": inside,
        "distanceKm": round(dist_m / 1000.0, 2),
        "watershed": {
            "code": basin["code"],
            "name": basin["name"],
            "region": basin["region"],
            "description": basin["description"],
            "color": basin["color"],
            "areaHectares": _polygon_area_hectares(basin["coordinates"][0]),
        },
    }


def get_watersheds_geojson() -> Dict[str, Any]:
    """Return all micro-watershed catchment polygons as an RFC 7946 GeoJSON FeatureCollection."""
    if supabase is not None:
        try:
            res = supabase.rpc("jaldrishti_watersheds_geojson", {}).execute()
            if isinstance(res.data, dict) and res.data.get("type") == "FeatureCollection":
                return {**res.data, "engine": "postgis_supabase", "srid": 4326}
        except Exception:
            pass

    features: List[Dict[str, Any]] = []
    for basin in WATERSHED_BASINS:
        ring = basin["coordinates"][0]
        contained_assets = []
        for item in _evidence_registry:
            coords = parse_gps_string(item.get("gps"))
            if coords and _point_in_ring(coords[1], coords[0], ring):
                contained_assets.append(item)

        verified_cnt = sum(1 for a in contained_assets if a.get("status") == "Verified")
        high_risk_cnt = sum(1 for a in contained_assets if a.get("risk") in ("High", "Medium"))
        c_lat, c_lng = _ring_centroid(ring)

        features.append({
            "type": "Feature",
            "id": basin["code"],
            "geometry": {
                "type": "Polygon",
                "coordinates": basin["coordinates"],
            },
            "properties": {
                "code": basin["code"],
                "name": basin["name"],
                "region": basin["region"],
                "description": basin["description"],
                "color": basin["color"],
                "areaHectares": _polygon_area_hectares(ring),
                "centroid": [c_lat, c_lng],
                "assetCount": len(contained_assets),
                "verifiedCount": verified_cnt,
                "highRiskCount": high_risk_cnt,
            },
        })

    return {
        "type": "FeatureCollection",
        "engine": "spatial_geojson_engine",
        "srid": 4326,
        "features": features,
    }


def get_evidence_geojson(
    status: Optional[str] = None,
    risk: Optional[str] = None,
    asset_type: Optional[str] = None,
    watershed_code: Optional[str] = None,
) -> Dict[str, Any]:
    """Return geo-coded evidence assets as an RFC 7946 GeoJSON FeatureCollection with filters."""
    features: List[Dict[str, Any]] = []

    source_features: Optional[List[Dict[str, Any]]] = None
    if supabase is not None:
        try:
            res = supabase.rpc("jaldrishti_evidence_geojson", {}).execute()
            if isinstance(res.data, dict) and isinstance(res.data.get("features"), list):
                source_features = res.data["features"]
        except Exception:
            source_features = None

    if source_features is None:
        source_features = []
        for item in _evidence_registry:
            coords = parse_gps_string(item.get("gps"))
            if not coords:
                continue
            lat, lng = coords
            basin_info = locate_point_in_watershed(lat, lng)
            w_code = basin_info["watershed"]["code"] if basin_info["containsPoint"] else None
            source_features.append({
                "type": "Feature",
                "id": item["id"],
                "geometry": {
                    "type": "Point",
                    "coordinates": [lng, lat],
                },
                "properties": {
                    **item,
                    "lat": lat,
                    "lng": lng,
                    "watershedCode": w_code,
                },
            })

    for feat in source_features:
        props = feat.get("properties", {})
        if status and props.get("status", "").lower() != status.lower():
            continue
        if risk and props.get("risk", "").lower() != risk.lower():
            continue
        if asset_type and asset_type.lower() not in props.get("assetType", "").lower():
            continue
        if watershed_code and props.get("watershedCode") != watershed_code:
            continue
        features.append(feat)

    return {
        "type": "FeatureCollection",
        "engine": "postgis_supabase" if (supabase is not None and _postgis_rpc_available()) else "spatial_geojson_engine",
        "srid": 4326,
        "count": len(features),
        "features": features,
    }


def query_nearby_assets(
    lat: float,
    lng: float,
    radius_km: float = 50.0,
    limit: int = 20,
) -> Dict[str, Any]:
    """
    Execute a geodesic spatial radius query (`ST_DWithin` in PostGIS / Haversine fallback)
    returning assets within `radius_km` of (lat, lng) plus the containing watershed.
    """
    radius_m = max(100.0, radius_km * 1000.0)
    watershed_lookup = locate_point_in_watershed(lat, lng)

    if supabase is not None:
        try:
            res = supabase.rpc(
                "jaldrishti_find_nearby_assets",
                {"q_lat": lat, "q_lng": lng, "radius_meters": radius_m, "max_results": limit},
            ).execute()
            if isinstance(res.data, list):
                assets = [
                    {
                        "id": row["id"],
                        "village": row["village"],
                        "assetType": row["asset_type"],
                        "assetId": row["asset_id"],
                        "observation": row.get("observation", ""),
                        "gps": f"{row['lat']:.4f}, {row['lng']:.4f}",
                        "lat": row["lat"],
                        "lng": row["lng"],
                        "status": row["status"],
                        "risk": row["risk"],
                        "qualityScore": row.get("quality_score", 90),
                        "watershedCode": row.get("watershed_code"),
                        "distanceMeters": round(float(row["distance_meters"]), 1),
                        "distanceKm": round(float(row["distance_meters"]) / 1000.0, 2),
                    }
                    for row in res.data
                ]
                return {
                    "engine": "postgis_supabase",
                    "query": {"lat": round(lat, 6), "lng": round(lng, 6), "radiusKm": radius_km},
                    "watershedLookup": watershed_lookup,
                    "count": len(assets),
                    "assets": assets,
                }
        except Exception:
            pass

    matches: List[Dict[str, Any]] = []
    for item in _evidence_registry:
        coords = parse_gps_string(item.get("gps"))
        if not coords:
            continue
        i_lat, i_lng = coords
        dist_m = _haversine_meters(lat, lng, i_lat, i_lng)
        if dist_m <= radius_m:
            matches.append({
                **item,
                "lat": i_lat,
                "lng": i_lng,
                "distanceMeters": round(dist_m, 1),
                "distanceKm": round(dist_m / 1000.0, 2),
            })

    matches.sort(key=lambda a: a["distanceMeters"])
    matches = matches[:limit]

    return {
        "engine": "spatial_geojson_engine",
        "query": {"lat": round(lat, 6), "lng": round(lng, 6), "radiusKm": radius_km},
        "watershedLookup": watershed_lookup,
        "count": len(matches),
        "assets": matches,
    }
