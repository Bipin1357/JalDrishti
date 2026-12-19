"""
Automated scientific & integration tests for McFeeters Sentinel-2 NDWI calculation,
B03/B08 spatial alignment, nodata/zero-division safety, georeferenced GeoTIFF export,
missing-band reporting, MNDWI scientific distinction, and API routes.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds, from_origin

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.services import ndwi_service  # noqa: E402
from app.services.indices import calculate_ndvi, calculate_ndwi  # noqa: E402
from app.services.ndwi_service import compute_georeferenced_ndwi_from_bands  # noqa: E402
from app.services.spectral_raster import align_band_pair, render_rgba_lut_data_url  # noqa: E402

client = TestClient(app)


def test_mcfeeters_ndwi_formula_nodata_zero_denom_and_vegetation_contrast():
    """Verify NDWI=(B03-B08)/(B03+B08), nodata/zero masking, clamping, and physical signs vs NDVI."""
    green = np.array(
        [
            [0.14, 0.18, 0.06],       # open water, shallow water, dense veg
            [0.00, -9999.0, 0.25],    # zero denom, nodata, slight NIR overshoot
            [np.nan, -0.02, -0.05],   # NaN, green overshoot, mutually negative
        ],
        dtype=np.float32,
    )
    red = np.array(
        [
            [0.09, 0.14, 0.06],
            [0.05, 0.10, 0.10],
            [0.10, 0.10, 0.10],
        ],
        dtype=np.float32,
    )
    nir = np.array(
        [
            [0.03, 0.12, 0.44],
            [0.00, 0.12, -0.02],
            [0.20, 0.25, -0.05],
        ],
        dtype=np.float32,
    )

    ndwi = calculate_ndwi(b03=green, b08=nir, green_nodata=-9999.0, nir_nodata=-9999.0)
    ndvi = calculate_ndvi(b04=red, b08=nir, red_nodata=-9999.0, nir_nodata=-9999.0)

    # Row 0: water > 0 in NDWI, vegetation < 0 in NDWI (opposite of NDVI)
    assert ndwi[0, 0] == pytest.approx((0.14 - 0.03) / (0.14 + 0.03), abs=1e-5)
    assert ndwi[0, 1] == pytest.approx((0.18 - 0.12) / (0.18 + 0.12), abs=1e-5)
    assert ndwi[0, 2] == pytest.approx((0.06 - 0.44) / (0.06 + 0.44), abs=1e-5)
    assert ndwi[0, 0] > 0 and ndvi[0, 0] < 0
    assert ndwi[0, 2] < 0 and ndvi[0, 2] > 0

    # Row 1: zero denominator & explicit nodata -> NaN; negative NIR clamped to <= 1.0
    assert np.isnan(ndwi[1, 0])
    assert np.isnan(ndwi[1, 1])
    assert ndwi[1, 2] == pytest.approx(1.0, abs=1e-6)

    # Row 2: NaN & mutually negative masked -> NaN; green overshoot clamped >= -1.0
    assert np.isnan(ndwi[2, 0])
    assert ndwi[2, 1] == pytest.approx(-1.0, abs=1e-6)
    assert np.isnan(ndwi[2, 2])


def test_align_band_pair_reprojects_b08_to_b03_and_blocks_incompatible_resolution():
    """Ensure B03 and B08 reproject cleanly to identical grid and reject >6x resolution mismatch."""
    tf_green = from_bounds(74.40, 18.90, 74.44, 18.94, 16, 16)
    green = np.full((16, 16), 0.16, dtype=np.float32)

    tf_nir = from_bounds(74.40, 18.90, 74.44, 18.94, 8, 8)
    nir = np.full((8, 8), 0.04, dtype=np.float32)
    nir[0, 0] = -9999.0

    aligned_g, aligned_n, mask, meta = align_band_pair(
        green, tf_green, "EPSG:4326", nir, tf_nir, "EPSG:4326",
        secondary_nodata=-9999.0, primary_label="B03", secondary_label="B08",
    )
    assert aligned_g.shape == (16, 16)
    assert aligned_n.shape == (16, 16)
    assert meta["reprojected"] is True
    assert bool(mask[0, 0]) is True

    tf_bad = from_bounds(74.40, 18.90, 74.44, 18.94, 2, 2)
    with pytest.raises(ValueError, match="Incompatible spatial resolution"):
        align_band_pair(
            green, tf_green, "EPSG:4326", np.ones((2, 2), dtype=np.float32), tf_bad, "EPSG:4326",
            primary_label="B03", secondary_label="B08",
        )


def test_georeferenced_ndwi_geotiff_and_rgba_water_scale():
    """Produce float32 GeoTIFF & transparent RGBA PNG from UTM synthetic B03/B08 water classes."""
    utm_crs = "EPSG:32643"
    tf_utm = from_origin(438000.0, 2092000.0, 10.0, 10.0)

    green = np.zeros((32, 32), dtype=np.float32)
    nir = np.zeros((32, 32), dtype=np.float32)
    # Quadrant 1: open water (NDWI ~ +0.60)
    green[:16, :16], nir[:16, :16] = 0.16, 0.04
    # Quadrant 2: shallow water (NDWI ~ +0.15)
    green[:16, 16:], nir[:16, 16:] = 0.23, 0.17
    # Quadrant 3: dry upland vegetation (NDWI ~ -0.75)
    green[16:, :16], nir[16:, :16] = 0.06, 0.42
    # Quadrant 4: bare soil (NDWI ~ -0.20) + nodata strip
    green[16:, 16:], nir[16:, 16:] = 0.12, 0.18
    green[30:, 30:] = 0.0
    nir[30:, 30:] = 0.0

    product = compute_georeferenced_ndwi_from_bands(
        green, tf_utm, utm_crs, nir, tf_utm, utm_crs,
        b03_nodata=0.0, b08_nodata=0.0, reproject_to_wgs84=True,
    )

    stats = product["stats"]
    dist = product["waterDistribution"]
    assert product["georeference"]["crs"] == "EPSG:4326"
    assert stats["min"] == pytest.approx(-0.75, abs=0.03)
    assert stats["max"] == pytest.approx(0.60, abs=0.03)
    assert stats["nodataPixelPct"] > 0.0
    assert product["waterSurfacePct"] == pytest.approx(50.0, abs=3.0)
    assert dist["open_water"] > 20.0
    assert dist["shallow_water"] > 20.0

    with MemoryFile(product["geotiffBytes"]) as mem:
        with mem.open() as tif:
            assert tif.driver == "GTiff"
            assert tif.crs.to_string() == "EPSG:4326"
            assert tif.dtypes[0] == "float32"
            assert tif.nodata == -9999.0
            assert np.any(tif.read(1) == -9999.0)

    rgba_url = render_rgba_lut_data_url(product["ndwiArray"], ndwi_service.NDWI_BGR_STOPS)
    raw_png = base64.b64decode(rgba_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw_png, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.shape[2] == 4
    assert int(img[31, 31, 3]) == 0
    assert int(img[4, 4, 3]) > 200


def test_api_ndwi_reports_missing_bands_without_rgb_water_guess():
    """RGB-only sources and scenes missing B03/B08 must return HTTP 422 missingBands."""
    resp = client.get("/api/ndwi/analyze?lat=18.9186&lng=74.4172&provider=esri_wayback")
    assert resp.status_code == 422
    assert "B03" in resp.json()["missingBands"]
    assert "B08" in resp.json()["missingBands"]

    fake_feat = {
        "id": "S2A_MISSING_GREEN",
        "properties": {"datetime": "2025-02-22T05:30:00Z", "eo:cloud_cover": 2.0},
        "assets": {
            "nir": {"href": "https://example.org/nir.tif"},
            "visual": {"href": "https://example.org/visual.tif"},
        },
    }
    with patch(
        "app.services.satellite_providers.EarthSearchSentinel2Provider._search_raw",
        return_value=[fake_feat],
    ):
        resp2 = client.get("/api/ndwi/analyze?lat=18.9186&lng=74.4172&date=2025-02-22&provider=sentinel2")
        assert resp2.status_code == 422
        assert "B03 (green)" in resp2.json()["missingBands"]


def test_api_ndwi_analyze_raster_compare_and_mndwi_distinction():
    """Integration test for /api/ndwi/analyze, /api/ndwi/raster, and /api/ndwi/compare."""
    tf = from_bounds(74.40, 18.90, 74.44, 18.94, 32, 32)
    green_before = np.full((32, 32), 1500, dtype=np.uint16)  # 0.15
    nir_before = np.full((32, 32), 2500, dtype=np.uint16)    # 0.25 -> NDWI = -0.25 (dry)
    green_after = np.full((32, 32), 1800, dtype=np.uint16)   # 0.18
    nir_after = np.full((32, 32), 600, dtype=np.uint16)      # 0.06 -> NDWI = +0.50 (water)

    def fake_search(_self, query, limit=15):
        is_before = query.requested_date.startswith("2020")
        dt = "2020-02-15T05:30:00Z" if is_before else "2025-02-15T05:30:00Z"
        tag = "BEFORE" if is_before else "AFTER"
        return [
            {
                "id": f"S2_{tag}",
                "properties": {"datetime": dt, "eo:cloud_cover": 1.0, "platform": "sentinel-2b"},
                "assets": {
                    "green": {"href": f"https://example.org/{tag}_green.tif", "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                    "nir": {"href": f"https://example.org/{tag}_nir.tif", "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                },
            }
        ]

    def fake_read_band(href, bbox, out_size):
        if "BEFORE_green" in href:
            return green_before, tf, "EPSG:4326", 0
        if "BEFORE_nir" in href:
            return nir_before, tf, "EPSG:4326", 0
        if "AFTER_green" in href:
            return green_after, tf, "EPSG:4326", 0
        return nir_after, tf, "EPSG:4326", 0

    ndwi_service._ndwi_cache.clear()
    ndwi_service._ndwi_geotiff_cache.clear()

    with patch("app.services.satellite_providers.EarthSearchSentinel2Provider._search_raw", fake_search), patch(
        "app.services.ndwi_service.read_cog_band_georeferenced", fake_read_band
    ):
        res = client.get("/api/ndwi/analyze?lat=18.9200&lng=74.4200&date=2025-02-15")
        assert res.status_code == 200
        data = res.json()
        assert data["indexName"] == "McFeeters NDWI"
        assert data["formula"] == "NDWI = (B03 - B08) / (B03 + B08)"
        assert data["ndwi"]["mean"] == pytest.approx(0.50, abs=0.01)
        assert data["waterSurfacePct"] == pytest.approx(100.0, abs=0.1)
        assert "B11" in data["spectralDistinction"]["mndwiFormula"]

        tif_res = client.get("/api/ndwi/raster?lat=18.9200&lng=74.4200&date=2025-02-15")
        assert tif_res.status_code == 200
        assert tif_res.headers["content-type"].startswith("image/tiff")
        with MemoryFile(tif_res.content) as mem:
            with mem.open() as ds:
                assert float(np.nanmean(ds.read(1))) == pytest.approx(0.50, abs=0.01)

        cmp_res = client.get("/api/ndwi/compare?lat=18.9200&lng=74.4200&before_date=2020-02-15&after_date=2025-02-15")
        assert cmp_res.status_code == 200
        cmp_data = cmp_res.json()
        assert cmp_data["before"]["ndwi"]["mean"] == pytest.approx(-0.25, abs=0.01)
        assert cmp_data["after"]["ndwi"]["mean"] == pytest.approx(0.50, abs=0.01)
        assert cmp_data["delta"]["meanChange"] == pytest.approx(0.75, abs=0.01)
        assert cmp_data["delta"]["waterGainPct"] == pytest.approx(100.0, abs=0.1)
