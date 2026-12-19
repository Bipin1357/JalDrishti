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
_ai_detection_registry: List[Dict[str, Any]] = []
_custom_watershed_codes: set = set()


def _utm_crs_for_point(lat: float, lng: float):
    from rasterio.crs import CRS

    zone = int(((float(lng) + 180.0) // 6.0) % 60) + 1
    epsg = (32600 if float(lat) >= 0.0 else 32700) + zone
    return CRS.from_epsg(epsg)


def transform_coordinates(
    lng: float,
    lat: float,
    *,
    src_crs: str = "EPSG:4326",
    dst_crs: str = "AUTO_UTM",
) -> Dict[str, Any]:
    """Transform coordinates between WGS84 (EPSG:4326), Web Mercator, and local UTM CRSs."""
    from rasterio.crs import CRS
    from rasterio.warp import transform as warp_transform

    src = CRS.from_user_input(src_crs)
    if dst_crs.upper() == "AUTO_UTM":
        wgs_lng, wgs_lat = (
            warp_transform(src, "EPSG:4326", [lng], [lat]) if src != CRS.from_epsg(4326) else ([lng], [lat])
        )
        dst = _utm_crs_for_point(wgs_lat[0], wgs_lng[0])
    else:
        dst = CRS.from_user_input(dst_crs)

    xs, ys = warp_transform(src, dst, [float(lng)], [float(lat)])
    unit = "metre" if dst.is_projected else "degree"
    return {
        "input": {"x": float(lng), "y": float(lat), "crs": src.to_string()},
        "output": {"x": round(float(xs[0]), 4), "y": round(float(ys[0]), 4), "crs": dst.to_string(), "unit": unit},
    }


def compute_utm_polygon_area_hectares(ring: List[List[float]]) -> float:
    """Project an EPSG:4326 [lng, lat] ring onto local metric UTM CRS and compute exact area in hectares."""
    if len(ring) < 3:
        return 0.0
    from rasterio.warp import transform as warp_transform

    pts = ring if ring[0] == ring[-1] else ring + [ring[0]]
    lngs = [float(p[0]) for p in pts]
    lats = [float(p[1]) for p in pts]
    avg_lat = sum(lats[:-1]) / max(1, len(lats) - 1)
    avg_lng = sum(lngs[:-1]) / max(1, len(lngs) - 1)
    utm = _utm_crs_for_point(avg_lat, avg_lng)
    xs, ys = warp_transform("EPSG:4326", utm, lngs, lats)

    shoelace = 0.0
    for i in range(len(xs) - 1):
        shoelace += xs[i] * ys[i + 1] - xs[i + 1] * ys[i]
    area_m2 = abs(shoelace) / 2.0
    return round(area_m2 / 10000.0, 4)


def _polygon_bbox(ring: List[List[float]]) -> List[float]:
    lngs = [float(p[0]) for p in ring]
    lats = [float(p[1]) for p in ring]
    return [min(lngs), min(lats), max(lngs), max(lats)]


def _bboxes_intersect(b1: List[float], b2: List[float]) -> bool:
    return not (b1[2] < b2[0] or b1[0] > b2[2] or b1[3] < b2[1] or b1[1] > b2[3])


def _clip_polygon_to_bbox(ring: List[List[float]], bbox: List[float]) -> List[List[float]]:
    """Sutherland-Hodgman clip of polygon ring against rectangular envelope [W, S, E, N]."""
    west, south, east, north = bbox
    clip_edges = [
        ("left", lambda p: p[0] >= west, lambda a, b: [west, a[1] + (b[1] - a[1]) * (west - a[0]) / ((b[0] - a[0]) or 1e-12)]),
        ("right", lambda p: p[0] <= east, lambda a, b: [east, a[1] + (b[1] - a[1]) * (east - a[0]) / ((b[0] - a[0]) or 1e-12)]),
        ("bottom", lambda p: p[1] >= south, lambda a, b: [a[0] + (b[0] - a[0]) * (south - a[1]) / ((b[1] - a[1]) or 1e-12), south]),
        ("top", lambda p: p[1] <= north, lambda a, b: [a[0] + (b[0] - a[0]) * (north - a[1]) / ((b[1] - a[1]) or 1e-12), north]),
    ]
    pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else list(ring)
    for _, inside_fn, intersect_fn in clip_edges:
        if not pts:
            break
        out: List[List[float]] = []
        s = pts[-1]
        for e in pts:
            if inside_fn(e):
                if not inside_fn(s):
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif inside_fn(s):
                out.append(intersect_fn(s, e))
            s = e
        pts = out
    return pts + [pts[0]] if len(pts) >= 3 else []


def _clip_polygon_with_convex_clipper(subject_ring: List[List[float]], clip_ring: List[List[float]]) -> List[List[float]]:
    """Sutherland-Hodgman polygon intersection using a convex clipper ring (in CCW or CW order)."""
    subj = subject_ring[:-1] if len(subject_ring) > 1 and subject_ring[0] == subject_ring[-1] else list(subject_ring)
    clip = clip_ring[:-1] if len(clip_ring) > 1 and clip_ring[0] == clip_ring[-1] else list(clip_ring)
    if len(subj) < 3 or len(clip) < 3:
        return []

    # Determine orientation of clip polygon so half-plane test is winding-invariant
    signed_area = sum(
        clip[i][0] * clip[(i + 1) % len(clip)][1] - clip[(i + 1) % len(clip)][0] * clip[i][1]
        for i in range(len(clip))
    )
    sign = 1.0 if signed_area >= 0 else -1.0

    def _is_inside(p: List[float], a: List[float], b: List[float]) -> bool:
        cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        return cross * sign >= -1e-12

    def _intersect(p1: List[float], p2: List[float], a: List[float], b: List[float]) -> List[float]:
        dc = [a[0] - b[0], a[1] - b[1]]
        dp = [p1[0] - p2[0], p1[1] - p2[1]]
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        denom = dc[0] * dp[1] - dc[1] * dp[0]
        if abs(denom) < 1e-14:
            return p2
        return [(n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom]

    output = subj
    cp1 = clip[-1]
    for cp2 in clip:
        inp = output
        output = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if _is_inside(e, cp1, cp2):
                if not _is_inside(s, cp1, cp2):
                    output.append(_intersect(s, e, cp1, cp2))
                output.append(e)
            elif _is_inside(s, cp1, cp2):
                output.append(_intersect(s, e, cp1, cp2))
            s = e
        cp1 = cp2

    return output + [output[0]] if len(output) >= 3 else []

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
    """Compute polygon area in hectares via metric local UTM projection (rounded to 2 decimals)."""
    return round(compute_utm_polygon_area_hectares(ring), 2)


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
    """Report active GIS/PostGIS engine mode, SRID, GIST spatial indexes, migrations, and layer counts."""
    postgis_live = _postgis_rpc_available()
    engine = "postgis_supabase" if postgis_live else "spatial_geojson_engine"
    schema_exists = SCHEMA_PATH.exists()

    try:
        from app.services.db_migrations import get_migration_status
    except ImportError:
        from backend.app.services.db_migrations import get_migration_status

    migrations = get_migration_status()

    return {
        "engine": engine,
        "postgisLive": postgis_live,
        "supabaseConnected": supabase is not None,
        "srid": 4326,
        "coordinateSystem": "WGS 84 (EPSG:4326)",
        "areaCalculationMethod": "PostGIS ST_Area(geography) / Metric Local UTM CRS Projection",
        "spatialIndexes": [
            "idx_watersheds_geom (GIST)",
            "idx_evidence_points_geom (GIST)",
            "idx_ai_detections_geom (GIST)",
        ],
        "watershedsCount": len(WATERSHED_BASINS),
        "evidencePointsCount": len(_evidence_registry),
        "aiDetectionsCount": len(_ai_detection_registry),
        "schemaFile": "backend/db/postgis_schema.sql" if schema_exists else None,
        "migrationsSummary": {
            "totalMigrations": migrations["totalMigrations"],
            "appliedCount": migrations["appliedCount"],
            "versions": [m["version"] for m in migrations["migrations"]],
        },
        "rpcFunctions": [
            "jaldrishti_find_nearby_assets",
            "jaldrishti_locate_watershed",
            "jaldrishti_watersheds_geojson",
            "jaldrishti_evidence_geojson",
            "jaldrishti_bbox_query",
            "jaldrishti_intersect_polygon",
            "jaldrishti_ai_detections_geojson",
        ],
    }


def persist_evidence_point(record: Dict[str, Any]) -> bool:
    """
    Ensure the evidence record is synced in the active spatial registry and persist
    into PostGIS (`public.evidence_points`) when Supabase is configured.
    """
    if record.get("id") and all(r.get("id") != record["id"] for r in _evidence_registry):
        _evidence_registry.insert(0, record)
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
        "storage_object_id": record.get("storageObjectId"),
        "owner_user_id": record.get("ownerUserId"),
    }
    payload = {k: v for k, v in payload.items() if v is not None}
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


def persist_ai_detection_records(run_record: Dict[str, Any]) -> int:
    """
    Persist geo-referenced YOLOv11 detection footprints into PostGIS (`public.ai_detections`)
    when configured and synchronize the local spatial GeoJSON store.
    """
    detections = run_record.get("detections") or []
    persisted = 0

    for det in detections:
        geo = det.get("geo")
        if not geo or geo.get("centerLat") is None or geo.get("centerLng") is None:
            continue

        c_lat = float(geo["centerLat"])
        c_lng = float(geo["centerLng"])
        wgs_bbox = geo.get("bbox")
        area_ha = 0.0
        if isinstance(wgs_bbox, list) and len(wgs_bbox) == 4:
            w, s, e, n = [float(v) for v in wgs_bbox]
            ring = [[w, s], [e, s], [e, n], [w, n], [w, s]]
            area_ha = compute_utm_polygon_area_hectares(ring)

        basin_info = locate_point_in_watershed(c_lat, c_lng)
        w_code = basin_info["watershed"]["code"] if basin_info.get("containsPoint") else None
        det_uid = f"{run_record.get('runId', 'RUN')}_{det.get('id', persisted + 1)}"

        spatial_entry = {
            "id": det_uid,
            "runId": run_record.get("runId"),
            "classId": det.get("classId"),
            "targetClassKey": det.get("targetClassKey"),
            "label": det.get("targetClassLabel") or det.get("label"),
            "confidence": float(det.get("confidence", 0.0)),
            "centerLat": round(c_lat, 6),
            "centerLng": round(c_lng, 6),
            "bbox": wgs_bbox,
            "pixelBbox": det.get("bbox"),
            "georeferenceMode": geo.get("mode", "point_geotag"),
            "sourceType": (run_record.get("source") or {}).get("type", "uploaded_image"),
            "areaHectares": round(area_ha, 4),
            "watershedCode": w_code,
            "detectedAt": run_record.get("timestamp"),
        }

        # Replace or prepend in local spatial store
        global _ai_detection_registry
        _ai_detection_registry = [r for r in _ai_detection_registry if r["id"] != det_uid]
        _ai_detection_registry.insert(0, spatial_entry)
        _ai_detection_registry = _ai_detection_registry[:250]
        persisted += 1

        if supabase is not None:
            try:
                supabase.table("ai_detections").upsert({
                    "id": det_uid,
                    "run_id": spatial_entry["runId"],
                    "class_id": spatial_entry["classId"],
                    "class_key": spatial_entry["targetClassKey"],
                    "label": spatial_entry["label"],
                    "confidence": spatial_entry["confidence"],
                    "center_lat": spatial_entry["centerLat"],
                    "center_lng": spatial_entry["centerLng"],
                    "bbox_wgs84": wgs_bbox,
                    "pixel_bbox": det.get("bbox"),
                    "georeference_mode": spatial_entry["georeferenceMode"],
                    "source_type": spatial_entry["sourceType"],
                    **({"storage_object_id": run_record["storageObjectId"]} if run_record.get("storageObjectId") else {}),
                    **({"owner_user_id": run_record["ownerUserId"]} if run_record.get("ownerUserId") else {}),
                }).execute()
            except Exception:
                pass

    return persisted


def get_ai_detections_geojson(
    category: Optional[str] = None,
    watershed_code: Optional[str] = None,
) -> Dict[str, Any]:
    """Export stored geo-referenced YOLOv11 detections as RFC 7946 GeoJSON (EPSG:4326)."""
    source_features: Optional[List[Dict[str, Any]]] = None
    if supabase is not None:
        try:
            res = supabase.rpc("jaldrishti_ai_detections_geojson", {}).execute()
            if isinstance(res.data, dict) and isinstance(res.data.get("features"), list):
                source_features = res.data["features"]
        except Exception:
            source_features = None

    if source_features is None:
        source_features = []
        for d in _ai_detection_registry:
            bbox = d.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                w, s, e, n = bbox
                geom = {
                    "type": "Polygon",
                    "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
                }
            else:
                geom = {
                    "type": "Point",
                    "coordinates": [d["centerLng"], d["centerLat"]],
                }
            source_features.append({
                "type": "Feature",
                "id": d["id"],
                "geometry": geom,
                "properties": dict(d),
            })

    filtered: List[Dict[str, Any]] = []
    for feat in source_features:
        props = feat.get("properties", {})
        if category and category != "all" and props.get("targetClassKey") != category:
            continue
        if watershed_code and props.get("watershedCode") != watershed_code:
            continue
        filtered.append(feat)

    return {
        "type": "FeatureCollection",
        "engine": "postgis_supabase" if (supabase is not None and _postgis_rpc_available()) else "spatial_geojson_engine",
        "srid": 4326,
        "count": len(filtered),
        "features": filtered,
    }


def query_bbox_spatial(
    bbox: List[float],
    *,
    status: Optional[str] = None,
    category: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute a bounding box spatial intersection query (`ST_MakeEnvelope(..., 4326)` in PostGIS)
    across watershed boundaries, monitoring locations, and geo-referenced AI detections.
    """
    west, south, east, north = [float(v) for v in bbox]
    if not (-180.0 <= west < east <= 180.0) or not (-90.0 <= south < north <= 90.0):
        raise ValueError("Invalid bbox coordinates; expected -180 <= west < east <= 180 and -90 <= south < north <= 90.")

    if supabase is not None and not status and not category:
        try:
            res = supabase.rpc(
                "jaldrishti_bbox_query",
                {"west": west, "south": south, "east": east, "north": north},
            ).execute()
            if isinstance(res.data, dict):
                return {**res.data, "engine": "postgis_supabase"}
        except Exception:
            pass

    env_ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    env_bbox = [west, south, east, north]
    env_area_ha = _polygon_area_hectares(env_ring)

    matching_watersheds = []
    for basin in WATERSHED_BASINS:
        ring = basin["coordinates"][0]
        if not _bboxes_intersect(_polygon_bbox(ring), env_bbox):
            continue
        clipped = _clip_polygon_to_bbox(ring, env_bbox)
        if clipped:
            matching_watersheds.append({
                "code": basin["code"],
                "name": basin["name"],
                "region": basin["region"],
                "areaHectares": _polygon_area_hectares(ring),
                "overlapHectares": _polygon_area_hectares(clipped),
            })

    matching_evidence = []
    for item in _evidence_registry:
        if status and item.get("status", "").lower() != status.lower():
            continue
        coords = parse_gps_string(item.get("gps"))
        if not coords:
            continue
        lat, lng = coords
        if south <= lat <= north and west <= lng <= east:
            matching_evidence.append({**item, "lat": lat, "lng": lng})

    matching_ai = []
    for d in _ai_detection_registry:
        if category and category != "all" and d.get("targetClassKey") != category:
            continue
        d_bbox = d.get("bbox")
        intersects = (
            _bboxes_intersect(d_bbox, env_bbox)
            if isinstance(d_bbox, list) and len(d_bbox) == 4
            else (south <= d["centerLat"] <= north and west <= d["centerLng"] <= east)
        )
        if intersects:
            matching_ai.append(d)

    return {
        "engine": "spatial_geojson_engine",
        "srid": 4326,
        "bbox": env_bbox,
        "envelopeAreaHectares": env_area_ha,
        "watersheds": matching_watersheds,
        "evidencePoints": matching_evidence,
        "aiDetections": matching_ai,
    }


def intersect_polygon_spatial(geometry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute polygon intersection (`ST_Intersects` + geodesic `ST_Intersection` area in PostGIS,
    Sutherland-Hodgman + metric UTM area in local spatial engine) across watersheds, evidence & AI detections.
    """
    if not isinstance(geometry, dict) or geometry.get("type") not in ("Polygon", "MultiPolygon"):
        raise ValueError("geometry must be a valid GeoJSON Polygon or MultiPolygon.")
    coords = geometry.get("coordinates") or []
    ring = coords[0] if geometry["type"] == "Polygon" else coords[0][0]
    if len(ring) < 3:
        raise ValueError("Polygon exterior ring must contain at least 3 positions.")
    if ring[0] != ring[-1]:
        ring = ring + [ring[0]]

    if supabase is not None:
        try:
            res = supabase.rpc("jaldrishti_intersect_polygon", {"query_geojson": geometry}).execute()
            if isinstance(res.data, dict):
                return {**res.data, "engine": "postgis_supabase", "srid": 4326}
        except Exception:
            pass

    query_area_ha = _polygon_area_hectares(ring)
    query_bbox = _polygon_bbox(ring)

    intersecting_watersheds = []
    for basin in WATERSHED_BASINS:
        b_ring = basin["coordinates"][0]
        if not _bboxes_intersect(_polygon_bbox(b_ring), query_bbox):
            continue
        clipped = _clip_polygon_with_convex_clipper(ring, b_ring)
        if clipped:
            overlap_ha = _polygon_area_hectares(clipped)
            if overlap_ha > 0:
                intersecting_watersheds.append({
                    "code": basin["code"],
                    "name": basin["name"],
                    "watershedAreaHectares": _polygon_area_hectares(b_ring),
                    "overlapHectares": overlap_ha,
                })

    contained_evidence = []
    for item in _evidence_registry:
        pt = parse_gps_string(item.get("gps"))
        if pt and _point_in_ring(pt[1], pt[0], ring):
            contained_evidence.append({**item, "lat": pt[0], "lng": pt[1]})

    intersecting_ai = []
    for d in _ai_detection_registry:
        if _point_in_ring(d["centerLng"], d["centerLat"], ring):
            intersecting_ai.append(d)

    return {
        "engine": "spatial_geojson_engine",
        "srid": 4326,
        "queryAreaHectares": query_area_ha,
        "intersectingWatersheds": intersecting_watersheds,
        "containedEvidenceCount": len(contained_evidence),
        "containedEvidence": contained_evidence,
        "intersectingAiDetectionsCount": len(intersecting_ai),
        "intersectingAiDetections": intersecting_ai,
    }


def register_watershed_boundary(
    *,
    code: str,
    name: str,
    region: str,
    coordinates: List[List[List[float]]],
    description: str = "",
    color: str = "#10b981",
) -> Dict[str, Any]:
    """Store a validated EPSG:4326 watershed polygon boundary with metric UTM area in hectares."""
    if not coordinates or not coordinates[0] or len(coordinates[0]) < 3:
        raise ValueError("Watershed Polygon requires an exterior ring of at least 3 [lng, lat] points.")
    ring = list(coordinates[0])
    for pt in ring:
        if len(pt) < 2 or not (-180.0 <= float(pt[0]) <= 180.0) or not (-90.0 <= float(pt[1]) <= 90.0):
            raise ValueError(f"Coordinate {pt} out of EPSG:4326 bounds.")
    if ring[0] != ring[-1]:
        ring.append(ring[0])

    area_ha = _polygon_area_hectares(ring)
    entry = {
        "code": code.strip(),
        "name": name.strip(),
        "region": region.strip(),
        "description": description.strip() or f"Area: {area_ha} Ha",
        "color": color,
        "coordinates": [ring],
    }

    existing_idx = next((i for i, b in enumerate(WATERSHED_BASINS) if b["code"] == entry["code"]), None)
    if existing_idx is not None:
        WATERSHED_BASINS[existing_idx] = entry
    else:
        WATERSHED_BASINS.append(entry)

    if supabase is not None:
        try:
            wkt_pts = ", ".join(f"{p[0]} {p[1]}" for p in ring)
            supabase.table("watersheds").upsert({
                "code": entry["code"],
                "name": entry["name"],
                "region": entry["region"],
                "description": entry["description"],
                "color": entry["color"],
                "geom": f"SRID=4326;POLYGON(({wkt_pts}))",
            }).execute()
        except Exception:
            pass

    return {**entry, "areaHectares": area_ha, "srid": 4326}
