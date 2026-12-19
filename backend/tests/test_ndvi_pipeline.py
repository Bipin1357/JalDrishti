"""
Automated scientific & integration tests for Sentinel-2 NDVI calculation,
spatial band alignment, nodata/zero-division safety, georeferenced GeoTIFF export,
missing-band reporting, and API routes.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds, from_origin

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.services.indices import calculate_ndvi  # noqa: E402
from app.services.ndvi_service import (  # noqa: E402
    align_spectral_bands,
    compute_georeferenced_ndvi_from_bands,
    compute_ndvi_statistics_and_density,
    render_ndvi_rgba_data_url,
)

client = TestClient(app)


def test_calculate_ndvi_formula_clamping_nodata_and_zero_division():
    """Verify exact NDVI=(B08-B04)/(B08+B04), nodata masking, zero division, and [-1, 1] clamping."""
    red = np.array(
        [
            [0.05, 0.20, 0.08],       # dense veg, bare soil, water
            [0.00, -9999.0, -0.02],   # zero denom, explicit red nodata, slight negative atmospheric overshoot
            [np.nan, 0.25, -0.05],    # NaN pixel, red overshoot, both negative invalid
        ],
        dtype=np.float32,
    )
    nir = np.array(
        [
            [0.60, 0.22, 0.02],
            [0.00, 0.40, 0.25],
            [0.50, -0.02, -0.05],
        ],
        dtype=np.float32,
    )
    explicit_mask = np.zeros_like(red, dtype=bool)

    ndvi = calculate_ndvi(
        b04=red,
        b08=nir,
        nodata_mask=explicit_mask,
        red_nodata=-9999.0,
        nir_nodata=-9999.0,
    )

    assert ndvi.shape == (3, 3)
    # Row 0: valid physical classes
    assert ndvi[0, 0] == pytest.approx((0.60 - 0.05) / (0.60 + 0.05), abs=1e-5)
    assert ndvi[0, 1] == pytest.approx((0.22 - 0.20) / (0.22 + 0.20), abs=1e-5)
    assert ndvi[0, 2] == pytest.approx((0.02 - 0.08) / (0.02 + 0.08), abs=1e-5)

    # Row 1: zero denominator & explicit nodata -> NaN; slight red overshoot clamped to <= 1.0
    assert np.isnan(ndvi[1, 0])
    assert np.isnan(ndvi[1, 1])
    assert ndvi[1, 2] == pytest.approx(1.0, abs=1e-6)

    # Row 2: NaN masked -> NaN; NIR negative overshoot clamped >= -1.0; mutually negative -> NaN
    assert np.isnan(ndvi[2, 0])
    assert ndvi[2, 1] == pytest.approx(-1.0, abs=1e-6)
    assert np.isnan(ndvi[2, 2])


def test_align_spectral_bands_reprojects_and_rejects_incompatible_resolutions():
    """Ensure spatially mismatched B08 aligns onto B04 grid and excessive resolution mismatch raises."""
    crs_wgs = "EPSG:4326"
    # B04 on a 16x16 WGS84 grid
    red = np.full((16, 16), 0.10, dtype=np.float32)
    tf_red = from_bounds(74.40, 18.90, 74.44, 18.94, 16, 16)

    # B08 at half resolution (8x8) over exact same geographic extent -> ratio 2.0x (compatible)
    nir = np.full((8, 8), 0.45, dtype=np.float32)
    nir[0, 0] = -9999.0  # nodata in corner
    tf_nir = from_bounds(74.40, 18.90, 74.44, 18.94, 8, 8)

    aligned_red, aligned_nir, nodata_mask, meta = align_spectral_bands(
        red,
        tf_red,
        crs_wgs,
        nir,
        tf_nir,
        crs_wgs,
        b08_nodata=-9999.0,
    )
    assert aligned_red.shape == (16, 16)
    assert aligned_nir.shape == (16, 16)
    assert meta["reprojected"] is True
    assert bool(nodata_mask[0, 0]) is True  # corner nodata propagated
    assert np.nanmean(aligned_nir[~nodata_mask]) == pytest.approx(0.45, abs=1e-3)

    # Incompatible 10x resolution ratio should fail loudly
    nir_coarse = np.full((1, 1), 0.45, dtype=np.float32)
    tf_coarse = from_bounds(74.40, 18.90, 74.44, 18.94, 1, 1)
    with pytest.raises(ValueError, match="Incompatible spatial resolution"):
        align_spectral_bands(red, tf_red, crs_wgs, nir_coarse, tf_coarse, crs_wgs)


def test_georeferenced_ndvi_geotiff_and_rgba_visualization_pipeline():
    """Produce a valid float32 GeoTIFF from UTM 43N synthetic B04/B08 bands and verify outputs."""
    utm_crs = "EPSG:32643"
    tf_utm = from_origin(438000.0, 2092000.0, 10.0, 10.0)

    # Create synthetic 32x32 catchment raster with 4 distinct land-cover quadrants
    red = np.zeros((32, 32), dtype=np.float32)
    nir = np.zeros((32, 32), dtype=np.float32)
    # Top-left: dense canopy (NDVI ~0.75)
    red[:16, :16], nir[:16, :16] = 0.06, 0.42
    # Top-right: moderate veg (NDVI ~0.40)
    red[:16, 16:], nir[:16, 16:] = 0.15, 0.35
    # Bottom-left: water body (NDVI ~ -0.50)
    red[16:, :16], nir[16:, :16] = 0.09, 0.03
    # Bottom-right: barren soil (NDVI ~0.08) + nodata strip
    red[16:, 16:], nir[16:, 16:] = 0.23, 0.27
    red[30:, 30:] = 0.0
    nir[30:, 30:] = 0.0

    product = compute_georeferenced_ndvi_from_bands(
        red,
        tf_utm,
        utm_crs,
        nir,
        tf_utm,
        utm_crs,
        b04_nodata=0.0,
        b08_nodata=0.0,
        reproject_to_wgs84=True,
    )

    stats = product["stats"]
    density = product["vegetationDensity"]
    georef = product["georeference"]

    assert georef["crs"] == "EPSG:4326"
    assert len(georef["leafletBounds"]) == 2
    assert stats["min"] == pytest.approx(-0.5, abs=0.03)
    assert stats["max"] == pytest.approx(0.75, abs=0.03)
    assert stats["nodataPixelPct"] > 0.0
    assert density["dense_canopy"] > 20.0
    assert density["moderate_veg"] > 20.0
    assert density["water_non_veg"] > 20.0

    # Verify exported GeoTIFF is readable & georeferenced
    with MemoryFile(product["geotiffBytes"]) as mem:
        with mem.open() as tif:
            assert tif.driver == "GTiff"
            assert tif.crs.to_string() == "EPSG:4326"
            assert tif.dtypes[0] == "float32"
            assert tif.nodata == -9999.0
            band_data = tif.read(1)
            assert band_data.shape == (32, 32)
            assert np.any(band_data == -9999.0)

    # Verify RGBA visualization has transparent alpha=0 on nodata pixels
    rgba_url = render_ndvi_rgba_data_url(product["ndviArray"])
    assert rgba_url.startswith("data:image/png;base64,")
    raw_png = base64.b64decode(rgba_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw_png, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.shape[2] == 4
    assert int(img[31, 31, 3]) == 0
    assert int(img[4, 4, 3]) > 200


def test_api_ndvi_reports_missing_bands_without_rgb_fabrication():
    """RGB-only providers and missing Sentinel-2 band scenes must return 422 missingBands errors."""
    resp = client.get("/api/ndvi/analyze?lat=18.9186&lng=74.4172&provider=esri_wayback")
    assert resp.status_code == 422
    body = resp.json()
    assert "B04" in body["missingBands"]
    assert "B08" in body["missingBands"]

    # Mock Earth Search returning a scene without 'nir' band asset -> must report missing B08
    fake_feat = {
        "id": "S2B_MISSING_NIR",
        "properties": {"datetime": "2025-02-22T05:30:00Z", "eo:cloud_cover": 2.0},
        "assets": {
            "red": {"href": "https://example.org/red.tif"},
            "visual": {"href": "https://example.org/visual.tif"},
        },
    }
    with patch(
        "app.services.satellite_providers.EarthSearchSentinel2Provider._search_raw",
        return_value=[fake_feat],
    ):
        resp2 = client.get("/api/ndvi/analyze?lat=18.9186&lng=74.4172&date=2025-02-22&provider=sentinel2")
        assert resp2.status_code == 422
        assert "B08 (nir)" in resp2.json()["missingBands"]


def test_api_ndvi_analyze_raster_and_compare_with_synthetic_cogs():
    """End-to-end API test for /api/ndvi/analyze, /api/ndvi/raster, /api/ndvi/compare, and /api/earthengine/ndvi."""
    tf = from_bounds(74.40, 18.90, 74.44, 18.94, 32, 32)
    red_dn_before = np.full((32, 32), 2000, dtype=np.uint16)  # reflectance 0.20
    nir_dn_before = np.full((32, 32), 3000, dtype=np.uint16)  # reflectance 0.30 -> NDVI 0.20
    red_dn_after = np.full((32, 32), 1000, dtype=np.uint16)   # reflectance 0.10
    nir_dn_after = np.full((32, 32), 4000, dtype=np.uint16)   # reflectance 0.40 -> NDVI 0.60

    def fake_search(_self, query, limit=15):
        is_before = query.requested_date.startswith("2020")
        dt = "2020-02-15T05:30:00Z" if is_before else "2025-02-15T05:30:00Z"
        tag = "BEFORE" if is_before else "AFTER"
        return [
            {
                "id": f"S2_{tag}",
                "properties": {"datetime": dt, "eo:cloud_cover": 1.5, "platform": "sentinel-2b"},
                "assets": {
                    "red": {"href": f"https://example.org/{tag}_red.tif", "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                    "nir": {"href": f"https://example.org/{tag}_nir.tif", "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                },
            }
        ]

    def fake_read_band(href, bbox, out_size):
        if "BEFORE_red" in href:
            return red_dn_before, tf, "EPSG:4326", 0
        if "BEFORE_nir" in href:
            return nir_dn_before, tf, "EPSG:4326", 0
        if "AFTER_red" in href:
            return red_dn_after, tf, "EPSG:4326", 0
        return nir_dn_after, tf, "EPSG:4326", 0

    from app.services import ndvi_service
    ndvi_service._ndvi_cache.clear()
    ndvi_service._geotiff_cache.clear()

    with patch("app.services.satellite_providers.EarthSearchSentinel2Provider._search_raw", fake_search), patch(
        "app.services.ndvi_service._read_cog_band_georeferenced", fake_read_band
    ):
        # 1. Analyze single date (after)
        res = client.get("/api/ndvi/analyze?lat=18.9200&lng=74.4200&date=2025-02-15")
        assert res.status_code == 200
        data = res.json()
        assert data["ndvi"]["mean"] == pytest.approx(0.60, abs=0.01)
        assert data["vegetationDensity"]["dense_canopy"] == pytest.approx(100.0, abs=0.1)
        assert data["bandProvenance"]["redBand"].startswith("B04")
        assert data["bandProvenance"]["nirBand"].startswith("B08")

        # 2. Download georeferenced GeoTIFF raster
        tif_res = client.get("/api/ndvi/raster?lat=18.9200&lng=74.4200&date=2025-02-15")
        assert tif_res.status_code == 200
        assert tif_res.headers["content-type"].startswith("image/tiff")
        with MemoryFile(tif_res.content) as mem:
            with mem.open() as ds:
                assert float(np.nanmean(ds.read(1))) == pytest.approx(0.60, abs=0.01)

        # 3. Historical NDVI comparison
        cmp_res = client.get("/api/ndvi/compare?lat=18.9200&lng=74.4200&before_date=2020-02-15&after_date=2025-02-15")
        assert cmp_res.status_code == 200
        cmp_data = cmp_res.json()
        assert cmp_data["before"]["ndvi"]["mean"] == pytest.approx(0.20, abs=0.01)
        assert cmp_data["after"]["ndvi"]["mean"] == pytest.approx(0.60, abs=0.01)
        assert cmp_data["delta"]["meanChange"] == pytest.approx(0.40, abs=0.01)
        assert cmp_data["delta"]["vegetationGainPct"] == pytest.approx(100.0, abs=0.1)

        # 4. /api/earthengine/ndvi uses genuine Sentinel-2 NDVI (no fabricated math)
        ee_res = client.get("/api/earthengine/ndvi?lat=18.9200&lng=74.4200")
        assert ee_res.status_code == 200
        assert ee_res.json()["source"].startswith("Sentinel-2")
        assert ee_res.json()["ndvi"] is not None
