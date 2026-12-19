"""
Automated unit & FastAPI integration tests for JalDrishti PostGIS & Spatial GIS engine:
- EPSG:4326 <-> AUTO_UTM / EPSG:3857 coordinate transformations
- Metric UTM / geodesic polygon area calculations (never raw planar lat/lng degrees)
- Point-in-polygon watershed lookup & Haversine radius spatial search
- Bounding box (`ST_MakeEnvelope` / Sutherland-Hodgman) and polygon intersection queries
- Storage of watershed boundaries, monitoring evidence points, and georeferenced AI detections
- Non-destructive database migration pairs (`001`, `002`) and safe rollback validation
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.services import db_migrations, gis_postgis  # noqa: E402
from app.services.gis_postgis import (  # noqa: E402
    compute_utm_polygon_area_hectares,
    get_ai_detections_geojson,
    get_gis_status,
    intersect_polygon_spatial,
    locate_point_in_watershed,
    persist_ai_detection_records,
    query_bbox_spatial,
    register_watershed_boundary,
    transform_coordinates,
)

client = TestClient(app)


@pytest.fixture()
def restore_spatial_registries():
    """Preserve global in-memory spatial registries around tests that mutate state."""
    orig_basins = copy.deepcopy(gis_postgis.WATERSHED_BASINS)
    orig_evidence = copy.deepcopy(gis_postgis._evidence_registry)
    orig_ai = copy.deepcopy(gis_postgis._ai_detection_registry)
    try:
        yield
    finally:
        gis_postgis.WATERSHED_BASINS[:] = orig_basins
        gis_postgis._evidence_registry[:] = orig_evidence
        gis_postgis._ai_detection_registry[:] = orig_ai


def test_coordinate_transformation_wgs84_to_utm_and_roundtrip():
    """Verify coordinate transformation EPSG:4326 -> AUTO_UTM (Zone 43N) -> EPSG:4326 and EPSG:3857."""
    # Ralegan Siddhi watershed center: ~18.985 N, 74.515 E -> UTM Zone 43N (EPSG:32643)
    fwd_utm = transform_coordinates(lng=74.515, lat=18.985, src_crs="EPSG:4326", dst_crs="AUTO_UTM")
    assert fwd_utm["input"]["crs"] == "EPSG:4326"
    assert fwd_utm["output"]["crs"] == "EPSG:32643"
    assert fwd_utm["output"]["unit"] == "metre"
    assert 400000.0 < fwd_utm["output"]["x"] < 500000.0
    assert 2090000.0 < fwd_utm["output"]["y"] < 2110000.0

    # Round-trip back to EPSG:4326
    rev = transform_coordinates(
        lng=fwd_utm["output"]["x"],
        lat=fwd_utm["output"]["y"],
        src_crs="EPSG:32643",
        dst_crs="EPSG:4326",
    )
    assert rev["output"]["x"] == pytest.approx(74.515, abs=1e-4)
    assert rev["output"]["y"] == pytest.approx(18.985, abs=1e-4)

    # HTTP route check for EPSG:3857 Web Mercator
    res = client.get(
        "/api/gis/transform",
        params={"lng": 74.515, "lat": 18.985, "src_crs": "EPSG:4326", "dst_crs": "EPSG:3857"},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["output"]["crs"] == "EPSG:3857"
    assert payload["output"]["unit"] == "metre"


def test_metric_utm_area_calculation_accuracy():
    """
    Construct an exact 1000m x 1000m square (100.00 hectares) in UTM Zone 43N (EPSG:32643),
    project its vertices back to EPSG:4326, and verify compute_utm_polygon_area_hectares
    recovers ~100.0 ha (rather than broken planar degree math).
    """
    x0, y0 = 450000.0, 2100000.0
    utm_corners = [
        (x0, y0),
        (x0 + 1000.0, y0),
        (x0 + 1000.0, y0 + 1000.0),
        (x0, y0 + 1000.0),
        (x0, y0),
    ]
    wgs_ring = []
    for ux, uy in utm_corners:
        pt = transform_coordinates(lng=ux, lat=uy, src_crs="EPSG:32643", dst_crs="EPSG:4326")
        wgs_ring.append([pt["output"]["x"], pt["output"]["y"]])

    computed_ha = compute_utm_polygon_area_hectares(wgs_ring)
    assert computed_ha == pytest.approx(100.0, rel=0.01)


def test_point_in_polygon_and_radius_queries():
    """Verify ST_Contains point-in-watershed lookup and radius proximity search endpoints."""
    # Point inside Ralegan Siddhi & Hiware Bazar catchment
    inside_lookup = locate_point_in_watershed(18.98, 74.52)
    assert inside_lookup["containsPoint"] is True
    assert inside_lookup["distanceKm"] == 0.0
    assert inside_lookup["watershed"]["code"] == "MH-AHM-01"

    # Point well outside India basins
    outside_res = client.get("/api/gis/point-lookup", params={"lat": 20.5, "lng": 75.5})
    assert outside_res.status_code == 200
    outside_data = outside_res.json()
    assert outside_data["containsPoint"] is False
    assert outside_data["distanceKm"] > 10.0

    # Nearby search around Ralegan Siddhi
    nearby_res = client.get("/api/gis/nearby", params={"lat": 18.98, "lng": 74.52, "radius_km": 50.0, "limit": 10})
    assert nearby_res.status_code == 200
    nearby = nearby_res.json()
    assert nearby["count"] >= 1
    assert nearby["assets"][0]["distanceKm"] <= 50.0


def test_bbox_and_polygon_intersection_and_ai_storage(restore_spatial_registries):
    """
    Verify persisting geo-referenced AI detections, querying them by bounding box (`GET /api/gis/bbox`),
    and intersecting a user-drawn polygon (`POST /api/gis/intersect`) with metric overlap hectares.
    """
    fake_run = {
        "runId": "YOLO-TEST-GIS-01",
        "timestamp": "2026-12-19T12:00:00Z",
        "source": {"type": "uploaded_image"},
        "detections": [
            {
                "id": 1,
                "classId": 0,
                "targetClassKey": "water_bodies",
                "targetClassLabel": "Water bodies",
                "confidence": 0.91,
                "bbox": [10, 10, 80, 80],
                "geo": {
                    "georeferenced": True,
                    "mode": "geotiff_affine",
                    "centerLat": 18.985,
                    "centerLng": 74.515,
                    "bbox": [74.510, 18.980, 74.520, 18.990],
                },
            }
        ],
    }
    inserted = persist_ai_detection_records(fake_run)
    assert inserted == 1

    # GeoJSON endpoint returns the detection assigned to MH-AHM-01
    det_res = client.get("/api/gis/detections", params={"category": "water_bodies"})
    assert det_res.status_code == 200
    det_fc = det_res.json()
    assert det_fc["srid"] == 4326
    assert det_fc["count"] >= 1
    matched = [f for f in det_fc["features"] if f["properties"]["runId"] == "YOLO-TEST-GIS-01"]
    assert len(matched) == 1
    assert matched[0]["properties"]["watershedCode"] == "MH-AHM-01"
    assert matched[0]["properties"]["areaHectares"] > 50.0

    # Bounding-box spatial query encompassing Ralegan Siddhi center
    bbox_res = client.get("/api/gis/bbox", params={"bbox": "74.45,18.92,74.58,19.04"})
    assert bbox_res.status_code == 200
    bbox_data = bbox_res.json()
    assert bbox_data["srid"] == 4326
    assert bbox_data["envelopeAreaHectares"] > 1000.0
    assert any(w["code"] == "MH-AHM-01" for w in bbox_data["watersheds"])
    assert any(d["runId"] == "YOLO-TEST-GIS-01" for d in bbox_data["aiDetections"])

    # Polygon intersection query inside Ralegan Siddhi
    poly_res = client.post(
        "/api/gis/intersect",
        json={
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[74.48, 18.95], [74.55, 18.95], [74.55, 19.02], [74.48, 19.02], [74.48, 18.95]]],
            }
        },
    )
    assert poly_res.status_code == 200
    poly_data = poly_res.json()
    assert poly_data["queryAreaHectares"] > 4000.0
    assert poly_data["intersectingAiDetectionsCount"] >= 1
    rs_overlap = [w for w in poly_data["intersectingWatersheds"] if w["code"] == "MH-AHM-01"]
    assert len(rs_overlap) == 1
    assert rs_overlap[0]["overlapHectares"] == pytest.approx(poly_data["queryAreaHectares"], rel=0.05)


def test_store_watershed_boundary_and_evidence_point(restore_spatial_registries):
    """Verify storing a new EPSG:4326 watershed polygon and field evidence record via GIS APIs."""
    create_res = client.post(
        "/api/gis/watersheds",
        json={
            "code": "TEST-BASIN-01",
            "name": "Test Sub-Catchment Polygon",
            "region": "Maharashtra",
            "description": "Synthetic validation catchment",
            "coordinates": [[[74.10, 19.20], [74.14, 19.20], [74.14, 19.24], [74.10, 19.24], [74.10, 19.20]]],
        },
    )
    assert create_res.status_code == 201
    created = create_res.json()
    assert created["code"] == "TEST-BASIN-01"
    assert created["srid"] == 4326
    assert created["areaHectares"] > 1000.0

    # Register a point inside the newly created watershed and verify watershed containment count
    gis_postgis._evidence_registry.append({
        "id": "EV-TEST-101",
        "assetId": "CHECK-DAM-TEST",
        "village": "Testgaon",
        "assetType": "Check Dam",
        "gps": "19.2200, 74.1200",
        "status": "Verified",
        "risk": "Low",
        "qualityScore": 92.5,
    })

    ev_fc = client.get("/api/gis/evidence", params={"watershed_code": "TEST-BASIN-01"}).json()
    assert ev_fc["count"] == 1
    assert ev_fc["features"][0]["properties"]["id"] == "EV-TEST-101"

    ws_fc = client.get("/api/gis/watersheds").json()
    test_feat = next(f for f in ws_fc["features"] if f["properties"]["code"] == "TEST-BASIN-01")
    assert test_feat["properties"]["assetCount"] == 1


def test_postgis_migrations_non_destructive_and_rollback_support():
    """
    Verify versioned SQL migrations (`001_initial_postgis`, `002_ai_detections_and_spatial_queries`)
    have valid rollback files, pass non-destructive forward SQL checks, enforce SRID 4326,
    GIST spatial indexing, and geography area calculations, and preserve core tables on rollback 002.
    """
    pairs = db_migrations.list_migration_pairs()
    versions = [p["version"] for p in pairs]
    assert "001_initial_postgis" in versions
    assert "002_ai_detections_and_spatial_queries" in versions

    for p in pairs:
        assert p["hasRollback"] is True
        assert p["nonDestructiveUp"] is True
        assert p["destructivePatterns"] == []

    up_001 = db_migrations.load_migration_sql("001_initial_postgis", "up")
    assert "CREATE EXTENSION IF NOT EXISTS postgis" in up_001
    assert "4326" in up_001
    assert "USING GIST" in up_001
    assert "ST_Area(NEW.geom::geography)" in up_001

    up_002 = db_migrations.load_migration_sql("002_ai_detections_and_spatial_queries", "up")
    assert "ai_detections" in up_002
    assert "USING GIST" in up_002
    assert "jaldrishti_bbox_query" in up_002
    assert "jaldrishti_intersect_polygon" in up_002

    # Rollback of 002 must remove only 002 artifacts and never drop watersheds / evidence_points
    down_002 = db_migrations.load_migration_sql("002_ai_detections_and_spatial_queries", "down")
    down_002_sql = "\n".join(line for line in down_002.splitlines() if not line.strip().startswith("--"))
    assert "DROP TABLE IF EXISTS public.ai_detections" in down_002_sql
    assert "watersheds" not in down_002_sql
    assert "evidence_points" not in down_002_sql

    # API status & migration endpoints
    mig_res = client.get("/api/gis/migrations")
    assert mig_res.status_code == 200
    assert mig_res.json()["totalMigrations"] >= 2

    status_res = client.get("/api/gis/status")
    assert status_res.status_code == 200
    status_data = status_res.json()
    assert status_data["srid"] == 4326
    assert any("idx_ai_detections_geom" in idx for idx in status_data["spatialIndexes"])
    assert "utm" in status_data["areaCalculationMethod"].lower() or "geodesic" in status_data["areaCalculationMethod"].lower()
