"""
Scientific & integration tests for Sentinel-2 Satellite Image Change Detection:
- Stable catchment + single-pixel registration noise filtering
- Increasing vegetation (exact hectare area calculation)
- Decreasing vegetation (exact hectare area calculation)
- Surface water extent gain & loss (NDWI changes in hectares)
- Sentinel-2 SCL cloud/shadow/nodata exclusion
- Spatial alignment across disparate CRS/resolutions onto metric UTM CRS
- Seasonal offset deadband widening & uncertainty warnings
- Georeferenced GeoTIFF exports (classified, ΔNDVI, ΔNDWI) & API endpoints
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds, from_origin

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.services import change_detection_service  # noqa: E402
from app.services.change_detection_service import compute_change_detection_from_arrays  # noqa: E402

client = TestClient(app)


def _uniform_scene(shape=(40, 40), b03=0.10, b04=0.12, b08=0.25):
    return (
        np.full(shape, b03, dtype=np.float32),
        np.full(shape, b04, dtype=np.float32),
        np.full(shape, b08, dtype=np.float32),
    )


def test_stable_area_with_isolated_pixel_noise_reports_zero_change():
    """Small noise within deadband and isolated 1-pixel jitter should not trigger false change."""
    tf = from_origin(438000.0, 2092000.0, 10.0, 10.0)  # 10m x 10m = 0.01 ha/px; 40x40 = 16.0 ha
    crs = "EPSG:32643"

    b03_b, b04_b, b08_b = _uniform_scene((40, 40), b03=0.10, b04=0.15, b08=0.25)  # NDVI = 0.25, NDWI = -0.4286
    b03_a, b04_a, b08_a = _uniform_scene((40, 40), b03=0.105, b04=0.145, b08=0.265)  # mild ΔNDVI ~ +0.04 < 0.12

    # Inject isolated 1-pixel spike at (20, 20) — should be suppressed by spatial noise filter
    b08_a[20, 20] = 0.70

    res = compute_change_detection_from_arrays(
        before_b03=b03_b, before_b04=b04_b, before_b08=b08_b, before_transform=tf, before_crs=crs, before_date="2020-02-15",
        after_b03=b03_a, after_b04=b04_a, after_b08=b08_a, after_transform=tf, after_crs=crs, after_date="2025-02-15",
    )

    stats = res["areaStats"]
    assert res["classification"] == "Stable / Within Seasonal Uncertainty Margin"
    assert stats["totalAreaHectares"] == pytest.approx(16.0, abs=0.01)
    assert stats["vegetationIncreaseHectares"] == 0.0
    assert stats["vegetationDecreaseHectares"] == 0.0
    assert stats["waterGainHectares"] == 0.0
    assert stats["waterLossHectares"] == 0.0


def test_increasing_and_decreasing_vegetation_exact_hectares():
    """Verify exact metric area (1.0 ha veg gain, 2.0 ha veg loss) on 10m UTM grid."""
    tf = from_origin(438000.0, 2092000.0, 10.0, 10.0)  # 0.01 ha per pixel
    crs = "EPSG:32643"

    b03_b, b04_b, b08_b = _uniform_scene((40, 40), b03=0.10, b04=0.16, b08=0.24)  # baseline NDVI = 0.20
    # Existing dense forest patch on rows 20..40 cols 0..10 (20*10 = 200 px = 2.0 ha), NDVI ~ 0.68
    b04_b[20:40, 0:10] = 0.07
    b08_b[20:40, 0:10] = 0.37

    b03_a, b04_a, b08_a = b03_b.copy(), b04_b.copy(), b08_b.copy()
    # Patch 1 (10x10 = 100 px = 1.0 ha): increasing vegetation (0.20 -> 0.72, ΔNDVI = +0.52)
    b04_a[2:12, 2:12] = 0.07
    b08_a[2:12, 2:12] = 0.43
    # Patch 2 (20x10 = 200 px = 2.0 ha): vegetation clearing (0.68 -> 0.14, ΔNDVI = -0.54)
    b04_a[20:40, 0:10] = 0.18
    b08_a[20:40, 0:10] = 0.24

    res = compute_change_detection_from_arrays(
        before_b03=b03_b, before_b04=b04_b, before_b08=b08_b, before_transform=tf, before_crs=crs, before_date="2020-02-15",
        after_b03=b03_a, after_b04=b04_a, after_b08=b08_a, after_transform=tf, after_crs=crs, after_date="2025-02-15",
    )

    stats = res["areaStats"]
    assert stats["vegetationIncreaseHectares"] == pytest.approx(1.0, abs=0.02)
    assert stats["vegetationDecreaseHectares"] == pytest.approx(2.0, abs=0.02)
    assert stats["netVegetationChangeHectares"] == pytest.approx(-1.0, abs=0.02)
    assert "Decreasing" in res["classification"]


def test_water_extent_gain_and_recession_in_hectares():
    """Verify check-dam reservoir expansion and drying calculations in hectares."""
    tf = from_origin(438000.0, 2092000.0, 10.0, 10.0)
    crs = "EPSG:32643"

    # Dry soil baseline (B03=0.14, B08=0.26 -> NDWI = -0.30)
    b03_b, b04_b, b08_b = _uniform_scene((40, 40), b03=0.14, b04=0.16, b08=0.26)
    # Small old pond: 5x10 = 50 px = 0.50 ha (NDWI = +0.50)
    b03_b[5:10, 5:15] = 0.15
    b08_b[5:10, 5:15] = 0.05

    b03_a, b04_a, b08_a = _uniform_scene((40, 40), b03=0.14, b04=0.16, b08=0.26)
    # Old pond dried up (-0.50 ha), new check dam impoundment 15x10 = 150 px = 1.50 ha formed (NDWI = +0.50)
    b03_a[20:35, 20:30] = 0.15
    b08_a[20:35, 20:30] = 0.05

    res = compute_change_detection_from_arrays(
        before_b03=b03_b, before_b04=b04_b, before_b08=b08_b, before_transform=tf, before_crs=crs, before_date="2020-02-15",
        after_b03=b03_a, after_b04=b04_a, after_b08=b08_a, after_transform=tf, after_crs=crs, after_date="2025-02-15",
    )

    stats = res["areaStats"]
    assert stats["waterBeforeHectares"] == pytest.approx(0.50, abs=0.02)
    assert stats["waterAfterHectares"] == pytest.approx(1.50, abs=0.02)
    assert stats["waterGainHectares"] == pytest.approx(1.50, abs=0.02)
    assert stats["waterLossHectares"] == pytest.approx(0.50, abs=0.02)
    assert stats["netWaterChangeHectares"] == pytest.approx(1.00, abs=0.02)
    assert res["classification"] == "Surface Water Extent Increasing"


def test_scl_cloud_masking_nodata_exclusion_and_seasonal_uncertainty():
    """Clouds (SCL=9/8/3) & nodata must be excluded from change totals, and cross-season contrast widens deadband."""
    tf = from_origin(438000.0, 2092000.0, 10.0, 10.0)
    crs = "EPSG:32643"

    b03_b, b04_b, b08_b = _uniform_scene((40, 40), b03=0.10, b04=0.12, b08=0.22)  # NDVI = 0.294
    b03_a, b04_a, b08_a = _uniform_scene((40, 40), b03=0.11, b04=0.10, b08=0.26)  # NDVI = 0.444 -> Δ = +0.15 (seasonal greening)

    # Put a massive cloud in after-period (10x10 = 1.0 ha) with huge artificial brightness reflectance jump
    scl_b = np.full((40, 40), 4, dtype=np.int16)  # all vegetation/clear
    scl_a = np.full((40, 40), 4, dtype=np.int16)
    scl_a[0:10, 0:10] = 9  # High-probability cloud -> MUST be excluded!
    b04_a[0:10, 0:10] = 0.90
    b08_a[0:10, 0:10] = 0.10
    # Put nodata corner in before-period (10x10 = 1.0 ha)
    b04_b[30:40, 30:40] = -9999.0

    # Cross-season comparison: Feb vs Sep (~153 days offset -> deadband widened to ±0.20)
    res = compute_change_detection_from_arrays(
        before_b03=b03_b, before_b04=b04_b, before_b08=b08_b, before_transform=tf, before_crs=crs, before_date="2024-02-15",
        after_b03=b03_a, after_b04=b04_a, after_b08=b08_a, after_transform=tf, after_crs=crs, after_date="2024-09-15",
        before_scl=scl_b, after_scl=scl_a, before_nodata=-9999.0,
    )

    stats = res["areaStats"]
    unc = res["uncertainty"]
    assert stats["maskedExcludedHectares"] == pytest.approx(2.0, abs=0.02)
    assert stats["validComparedHectares"] == pytest.approx(14.0, abs=0.02)
    assert unc["cloudMaskSource"] == "sentinel2_scl"
    assert unc["seasonalOffsetDays"] > 90
    assert unc["noiseDeadbandNdvi"] == 0.20
    # +0.15 seasonal greening falls inside 0.20 cross-season deadband, and cloud-masked zone did NOT trigger false veg loss!
    assert stats["vegetationDecreaseHectares"] == 0.0
    assert stats["vegetationIncreaseHectares"] == 0.0
    assert len(unc["warnings"]) >= 1


def test_spatial_reprojection_across_different_crs_and_resolutions():
    """Before grid in WGS84 (20px) and After grid in UTM 43N (40px) must align cleanly."""
    tf_before_wgs = from_bounds(74.40, 18.90, 74.404, 18.904, 20, 20)
    b03_b, b04_b, b08_b = _uniform_scene((20, 20), b03=0.10, b04=0.15, b08=0.25)

    utm_bounds = (436780.0, 2089820.0, 437200.0, 2090260.0)
    tf_after_utm = from_bounds(*utm_bounds, 40, 40)
    b03_a, b04_a, b08_a = _uniform_scene((40, 40), b03=0.10, b04=0.06, b08=0.45)

    res = compute_change_detection_from_arrays(
        before_b03=b03_b, before_b04=b04_b, before_b08=b08_b, before_transform=tf_before_wgs, before_crs="EPSG:4326", before_date="2020-02-15",
        after_b03=b03_a, after_b04=b04_a, after_b08=b08_a, after_transform=tf_after_utm, after_crs="EPSG:32643", after_date="2025-02-15",
    )

    assert res["georeference"]["metricCrs"] == "EPSG:32643"
    assert res["areaStats"]["vegetationIncreaseHectares"] > 0
    for kind in ("classified", "ndvi", "ndwi"):
        with MemoryFile(res["geotiffs"][kind]) as mem:
            with mem.open() as ds:
                assert ds.crs.to_string() == "EPSG:32643"
                assert ds.dtypes[0] == "float32"


def test_api_change_detection_endpoints_and_geotiff_downloads():
    """Integration test for /api/change-detection/analyze and /api/change-detection/raster."""
    tf = from_bounds(74.40, 18.90, 74.44, 18.94, 32, 32)
    b_g = np.full((32, 32), 1200, dtype=np.uint16)
    b_r = np.full((32, 32), 1600, dtype=np.uint16)
    b_n = np.full((32, 32), 2400, dtype=np.uint16)

    a_g = np.full((32, 32), 1200, dtype=np.uint16)
    a_r = np.full((32, 32), 700, dtype=np.uint16)
    a_n = np.full((32, 32), 4500, dtype=np.uint16)
    scl_clear = np.full((32, 32), 4, dtype=np.uint8)

    def fake_search(_self, query, limit=15):
        is_before = query.requested_date.startswith("2020")
        dt = "2020-02-15T05:30:00Z" if is_before else "2025-02-15T05:30:00Z"
        tag = "B" if is_before else "A"
        return [
            {
                "id": f"S2_{tag}",
                "properties": {"datetime": dt, "eo:cloud_cover": 2.0},
                "assets": {
                    "green": {"href": f"https://example.org/{tag}_g.tif", "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                    "red": {"href": f"https://example.org/{tag}_r.tif", "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                    "nir": {"href": f"https://example.org/{tag}_n.tif", "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                    "scl": {"href": f"https://example.org/{tag}_scl.tif"},
                },
            }
        ]

    def fake_read(href, bbox, out_size):
        if "_scl" in href:
            return scl_clear, tf, "EPSG:4326", 0
        if "B_g" in href:
            return b_g, tf, "EPSG:4326", 0
        if "B_r" in href:
            return b_r, tf, "EPSG:4326", 0
        if "B_n" in href:
            return b_n, tf, "EPSG:4326", 0
        if "A_g" in href:
            return a_g, tf, "EPSG:4326", 0
        if "A_r" in href:
            return a_r, tf, "EPSG:4326", 0
        return a_n, tf, "EPSG:4326", 0

    change_detection_service._change_cache.clear()
    change_detection_service._change_geotiff_cache.clear()

    with patch("app.services.satellite_providers.EarthSearchSentinel2Provider._search_raw", fake_search), patch(
        "app.services.change_detection_service.read_cog_band_georeferenced", fake_read
    ):
        res = client.get("/api/change-detection/analyze?lat=18.9200&lng=74.4200&before_date=2020-02-15&after_date=2025-02-15")
        assert res.status_code == 200
        body = res.json()
        assert body["classification"] == "Catchment Vegetation Increasing"
        assert body["areaStats"]["vegetationIncreaseHectares"] > 0
        assert body["areaStats"]["validComparedHectares"] > 0
        assert body["uncertainty"]["confidenceLevel"] == "High"

        for kind in ("classified", "ndvi", "ndwi"):
            tif_res = client.get(
                f"/api/change-detection/raster?kind={kind}&lat=18.9200&lng=74.4200&before_date=2020-02-15&after_date=2025-02-15"
            )
            assert tif_res.status_code == 200
            assert tif_res.headers["content-type"].startswith("image/tiff")
