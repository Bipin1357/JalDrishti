"""
Automated unit & FastAPI integration tests for JalDrishti's unified satellite
imagery provider abstraction, authentication, resilience, schema consistency,
and API routes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import rasterio
import requests
from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.services.satellite_providers import (  # noqa: E402
    CopernicusCDSEProvider,
    EarthSearchSentinel2Provider,
    EsriWaybackProvider,
    InvalidSatelliteQueryError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    SatelliteQuery,
    _response_cache,
    build_satellite_query,
    provider_registry,
    request_with_retry,
)

CANONICAL_KEYS = {
    "provider",
    "providerName",
    "authMode",
    "resolution",
    "resolutionMeters",
    "sceneId",
    "acquisitionDate",
    "acquisitionDatetime",
    "requestedDate",
    "dateRange",
    "cloudCoverPct",
    "platform",
    "lat",
    "lng",
    "radiusKm",
    "bbox",
    "width",
    "height",
    "imageDataUrl",
    "ndviImageDataUrl",
    "ndwiImageDataUrl",
    "ndvi",
    "ndwi",
    "coverBreakdown",
    "metadata",
}

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_caches():
    _response_cache.clear()
    yield
    _response_cache.clear()


def _make_fake_png_bytes(width: int = 64, height: int = 64, color: tuple = (40, 140, 80)) -> bytes:
    img = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_fake_cdse_geotiff_bytes(width: int = 64, height: int = 64) -> bytes:
    """Create a 5-band FLOAT32 GeoTIFF (B02, B03, B04, B08, dataMask) in memory."""
    blue = np.full((height, width), 0.06, dtype=np.float32)
    green = np.full((height, width), 0.12, dtype=np.float32)
    red = np.full((height, width), 0.08, dtype=np.float32)
    nir = np.full((height, width), 0.34, dtype=np.float32)
    mask = np.ones((height, width), dtype=np.float32)
    data = np.stack([blue, green, red, nir, mask], axis=0)

    transform = from_bounds(74.40, 18.90, 74.44, 18.94, width, height)
    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=height,
            width=width,
            count=5,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(data)
        return memfile.read()


# ---------------------------------------------------------------------------
# 1. Query Validation & Bounding Box Tests
# ---------------------------------------------------------------------------

def test_query_from_bbox_and_date_range():
    q = build_satellite_query(
        bbox="74.40,18.90,74.44,18.94",
        start_date="2024-01-01",
        end_date="2024-03-31",
        max_cloud=15.0,
        resolution_m=20.0,
    )
    assert q.bbox == [74.4, 18.9, 74.44, 18.94]
    assert q.lat == pytest.approx(18.92, abs=1e-4)
    assert q.lng == pytest.approx(74.42, abs=1e-4)
    assert q.start_date == "2024-01-01"
    assert q.end_date == "2024-03-31"
    assert q.max_cloud == 15.0
    assert q.resolution_m == 20.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"date": "2025-02-01"},  # missing lat/lng and bbox
        {"lat": 95.0, "lng": 74.4, "date": "2025-02-01"},
        {"bbox": "75.0,18.0,74.0,19.0", "date": "2025-02-01"},  # west > east
        {"lat": 18.9, "lng": 74.4, "start_date": "2025-03-01", "end_date": "2025-01-01"},  # inverted dates
        {"lat": 18.9, "lng": 74.4, "date": "2025-02-01", "max_cloud": 120.0},
        {"lat": 18.9, "lng": 74.4, "date": "2025-02-01", "resolution_m": 0.1},
    ],
)
def test_invalid_queries_raise_400(kwargs: Dict[str, Any]):
    with pytest.raises(InvalidSatelliteQueryError):
        build_satellite_query(**kwargs)


# ---------------------------------------------------------------------------
# 2. Provider Registry & Switching Tests
# ---------------------------------------------------------------------------

def test_provider_registry_lists_and_switches():
    ids = [p["id"] for p in provider_registry.list_providers()]
    assert "copernicus_cdse" in ids
    assert "esri_wayback" in ids
    assert "sentinel2" in ids

    assert isinstance(provider_registry.get("copernicus_cdse"), CopernicusCDSEProvider)
    assert isinstance(provider_registry.get("esri_wayback"), EsriWaybackProvider)
    assert isinstance(provider_registry.get("sentinel2"), EarthSearchSentinel2Provider)
    assert provider_registry.resolve_selection("both") == ["copernicus_cdse", "esri_wayback"]

    with pytest.raises(InvalidSatelliteQueryError):
        provider_registry.get("nonexistent_provider")


# ---------------------------------------------------------------------------
# 3. HTTP Retry, Timeout & Rate-Limit Handling Tests
# ---------------------------------------------------------------------------

def test_request_with_retry_recovers_from_transient_503():
    resp_503 = MagicMock(status_code=503, headers={}, text="Service Unavailable")
    resp_200 = MagicMock(status_code=200, headers={})

    with patch("app.services.satellite_providers.requests.request", side_effect=[resp_503, resp_200]) as mock_req, \
         patch("app.services.satellite_providers.time.sleep"):
        out = request_with_retry("GET", "https://example.test/api", provider="copernicus_cdse", max_retries=2)
        assert out is resp_200
        assert mock_req.call_count == 2


def test_request_with_retry_raises_rate_limit_with_retry_after():
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "4"}, text="Too Many Requests")

    with patch("app.services.satellite_providers.requests.request", return_value=resp_429), \
         patch("app.services.satellite_providers.time.sleep"):
        with pytest.raises(ProviderRateLimitError) as exc_info:
            request_with_retry("GET", "https://example.test/api", provider="copernicus_cdse", max_retries=1)
        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after_s == 4.0


def test_request_with_retry_raises_timeout():
    with patch("app.services.satellite_providers.requests.request", side_effect=requests.Timeout("read timed out")), \
         patch("app.services.satellite_providers.time.sleep"):
        with pytest.raises(ProviderTimeoutError) as exc_info:
            request_with_retry("GET", "https://example.test/api", provider="esri_wayback", max_retries=1)
        assert exc_info.value.status_code == 504


def test_request_with_retry_raises_auth_error_on_401():
    resp_401 = MagicMock(status_code=401, headers={}, text="Unauthorized")
    with patch("app.services.satellite_providers.requests.request", return_value=resp_401):
        with pytest.raises(ProviderAuthError) as exc_info:
            request_with_retry("GET", "https://example.test/api", provider="copernicus_cdse", max_retries=0)
        assert exc_info.value.status_code == 502


# ---------------------------------------------------------------------------
# 4. Copernicus CDSE OAuth2 + Process API & Fallback Schema Consistency
# ---------------------------------------------------------------------------

def test_copernicus_cdse_oauth_process_api_flow(monkeypatch):
    monkeypatch.setenv("CDSE_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("CDSE_CLIENT_SECRET", "test-client-secret")

    stac_feature = {
        "id": "S2B_MSIL2A_20250215_MOCK",
        "bbox": [74.0, 18.5, 75.0, 19.5],
        "properties": {
            "datetime": "2025-02-15T05:30:00Z",
            "eo:cloud_cover": 4.2,
            "platform": "sentinel-2b",
            "gsd": 10,
        },
        "assets": {},
    }
    stac_resp = MagicMock(status_code=200, json=lambda: {"features": [stac_feature]})
    token_resp = MagicMock(status_code=200, json=lambda: {"access_token": "jwt-token-123", "expires_in": 600})
    tiff_resp = MagicMock(status_code=200, content=_make_fake_cdse_geotiff_bytes())

    cdse = CopernicusCDSEProvider()
    q = build_satellite_query(bbox="74.40,18.90,74.44,18.94", date="2025-02-15", max_cloud=20, resolution_m=10)

    def fake_request(method, url, **kwargs):
        if "stac.dataspace.copernicus.eu" in url:
            return stac_resp
        if "openid-connect/token" in url:
            return token_resp
        if "sh.dataspace.copernicus.eu" in url:
            return tiff_resp
        raise AssertionError(f"Unexpected URL: {url}")

    with patch("app.services.satellite_providers.request_with_retry", side_effect=fake_request):
        res = cdse.fetch_image(q)

    assert CANONICAL_KEYS.issubset(res.keys())
    assert res["provider"] == "copernicus_cdse"
    assert res["authMode"] == "oauth_process_api"
    assert res["resolutionMeters"] == 10.0
    assert res["cloudCoverPct"] == 4.2
    assert res["ndvi"]["mean"] == pytest.approx((0.34 - 0.08) / (0.34 + 0.08), abs=0.01)
    assert res["ndwi"]["mean"] == pytest.approx((0.12 - 0.34) / (0.12 + 0.34), abs=0.01)
    assert res["imageDataUrl"].startswith("data:image/png;base64,")
    assert res["ndviImageDataUrl"].startswith("data:image/png;base64,")
    assert res["ndwiImageDataUrl"].startswith("data:image/png;base64,")


def test_copernicus_cdse_and_esri_wayback_consistent_schema(monkeypatch):
    monkeypatch.delenv("CDSE_CLIENT_ID", raising=False)
    monkeypatch.delenv("CDSE_CLIENT_SECRET", raising=False)

    stac_feature = {
        "id": "S2C_MSIL2A_20250227_QUICKLOOK",
        "bbox": [74.0, 18.5, 75.0, 19.5],
        "properties": {"datetime": "2025-02-27T05:28:21Z", "eo:cloud_cover": 8.5, "platform": "sentinel-2c"},
        "assets": {"thumbnail": {"href": "https://datahub.creodias.eu/odata/v1/Assets(test)/$value"}},
    }
    png_bytes = _make_fake_png_bytes(256, 256)
    wb_cfg = {
        "9892": {
            "itemTitle": "World Imagery (Wayback 2019-09-18)",
            "itemURL": "https://wayback.maptiles.arcgis.com/tile/9892/{level}/{row}/{col}",
            "layerIdentifier": "WB_2019_R12",
        }
    }

    def fake_request(method, url, **kwargs):
        if "stac.dataspace.copernicus.eu" in url:
            return MagicMock(status_code=200, json=lambda: {"features": [stac_feature]})
        if "creodias.eu" in url:
            return MagicMock(status_code=200, content=png_bytes)
        if "waybackconfig.json" in url:
            return MagicMock(status_code=200, json=lambda: wb_cfg)
        if "wayback.maptiles.arcgis.com" in url:
            return MagicMock(status_code=200, content=png_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    q = build_satellite_query(lat=18.9186, lng=74.4172, date="2025-02-15", max_cloud=25, resolution_m=10)
    with patch("app.services.satellite_providers.request_with_retry", side_effect=fake_request):
        cdse_res = provider_registry.get("copernicus_cdse").fetch_image(q)
        wb_res = provider_registry.get("esri_wayback").fetch_image(q)

    assert CANONICAL_KEYS.issubset(cdse_res.keys())
    assert CANONICAL_KEYS.issubset(wb_res.keys())
    assert cdse_res["authMode"] == "stac_quicklook"
    assert wb_res["authMode"] == "public_wmts"
    assert cdse_res["imageDataUrl"].startswith("data:image/jpeg;base64,")
    assert wb_res["imageDataUrl"].startswith("data:image/jpeg;base64,")


# ---------------------------------------------------------------------------
# 5. FastAPI Route Tests (TestClient)
# ---------------------------------------------------------------------------

def test_api_providers_endpoint():
    resp = client.get("/api/satellite/providers")
    assert resp.status_code == 200
    data = resp.json()
    ids = [p["id"] for p in data["providers"]]
    assert ids == ["copernicus_cdse", "esri_wayback", "sentinel2"]


def test_api_validation_and_rate_limit_error_mapping():
    r_bad_bbox = client.get("/api/satellite/fetch", params={"bbox": "75,18,74,19", "date": "2025-02-15"})
    assert r_bad_bbox.status_code == 400

    r_bad_provider = client.get("/api/satellite/fetch", params={
        "lat": 18.9, "lng": 74.4, "date": "2025-02-15", "provider": "invalid_api"
    })
    assert r_bad_provider.status_code == 400

    with patch("app.services.satellite_providers.requests.request",
               return_value=MagicMock(status_code=429, headers={"Retry-After": "7"}, text="rate limited")), \
         patch("app.services.satellite_providers.time.sleep"):
        r_429 = client.get("/api/satellite/search", params={
            "lat": 18.9, "lng": 74.4, "date": "2025-02-15", "provider": "copernicus_cdse"
        })
        assert r_429.status_code == 429
        assert r_429.headers.get("retry-after") == "7"


def test_api_compare_route_with_mocked_providers():
    png_bytes = _make_fake_png_bytes(256, 256)
    stac_before = {
        "id": "S2_BEFORE",
        "bbox": [74.0, 18.5, 75.0, 19.5],
        "properties": {"datetime": "2019-09-18T05:30:00Z", "eo:cloud_cover": 5.0},
        "assets": {"thumbnail": {"href": "https://datahub.creodias.eu/odata/v1/Assets(before)/$value"}},
    }
    stac_after = {
        "id": "S2_AFTER",
        "bbox": [74.0, 18.5, 75.0, 19.5],
        "properties": {"datetime": "2025-02-15T05:30:00Z", "eo:cloud_cover": 3.0},
        "assets": {"thumbnail": {"href": "https://datahub.creodias.eu/odata/v1/Assets(after)/$value"}},
    }
    wb_cfg = {
        "9892": {"itemTitle": "World Imagery (Wayback 2019-09-18)", "itemURL": "https://wayback.maptiles.arcgis.com/tile/9892/{level}/{row}/{col}"},
        "3692": {"itemTitle": "World Imagery (Wayback 2025-01-30)", "itemURL": "https://wayback.maptiles.arcgis.com/tile/3692/{level}/{row}/{col}"},
    }

    def fake_request(method, url, **kwargs):
        if "stac.dataspace.copernicus.eu" in url:
            dt = kwargs.get("json", {}).get("datetime", "")
            return MagicMock(status_code=200, json=lambda: {"features": [stac_before if "2019" in dt else stac_after]})
        if "creodias.eu" in url:
            return MagicMock(status_code=200, content=png_bytes)
        if "waybackconfig.json" in url:
            return MagicMock(status_code=200, json=lambda: wb_cfg)
        if "wayback.maptiles.arcgis.com" in url:
            return MagicMock(status_code=200, content=png_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    with patch("app.services.satellite_providers.request_with_retry", side_effect=fake_request):
        resp = client.get("/api/satellite/compare", params={
            "lat": 18.9186,
            "lng": 74.4172,
            "before_date": "2019-09-18",
            "after_date": "2025-02-15",
            "provider": "both",
            "max_cloud": 20,
            "resolution_m": 10,
        })

    assert resp.status_code == 200
    payload = resp.json()
    assert set(payload["providers"].keys()) == {"copernicus_cdse", "esri_wayback"}
    assert payload["providers"]["copernicus_cdse"]["before"]["sceneId"] == "S2_BEFORE"
    assert payload["providers"]["copernicus_cdse"]["after"]["sceneId"] == "S2_AFTER"


def test_geojson_boundary_post_search_and_fetch():
    polygon = {
        "type": "Polygon",
        "coordinates": [[[74.38, 18.88], [74.42, 19.08], [74.63, 19.09], [74.38, 18.88]]],
    }
    stac_feature = {
        "id": "S2_BOUNDARY_SCENE",
        "bbox": [74.35, 18.85, 74.70, 19.12],
        "properties": {"datetime": "2025-02-10T05:30:00Z", "eo:cloud_cover": 4.5, "platform": "sentinel-2b"},
        "assets": {"thumbnail": {"href": "https://datahub.creodias.eu/odata/v1/Assets(bnd)/$value"}},
    }
    png_bytes = _make_fake_png_bytes(128, 128)
    captured_payloads = []

    def fake_request(method, url, **kwargs):
        if "stac.dataspace.copernicus.eu" in url:
            captured_payloads.append(kwargs.get("json", {}))
            return MagicMock(status_code=200, json=lambda: {"features": [stac_feature]})
        if "creodias.eu" in url:
            return MagicMock(status_code=200, content=png_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    with patch("app.services.satellite_providers.request_with_retry", side_effect=fake_request):
        search_resp = client.post("/api/satellite/search", json={
            "geometry": polygon,
            "start_date": "2025-02-01",
            "end_date": "2025-02-20",
            "max_cloud": 15,
            "provider": "copernicus_cdse",
        })
        fetch_resp = client.post("/api/satellite/fetch", json={
            "geometry": polygon,
            "start_date": "2025-02-01",
            "end_date": "2025-02-20",
            "max_cloud": 15,
            "provider": "copernicus_cdse",
        })

    assert search_resp.status_code == 200
    assert search_resp.json()["count"] == 1
    assert captured_payloads[0]["intersects"] == polygon

    assert fetch_resp.status_code == 200
    fdata = fetch_resp.json()
    assert fdata["sceneId"] == "S2_BOUNDARY_SCENE"
    assert "thumbnail" in fdata["assetReferences"]


def test_empty_search_and_404_fetch_when_no_scenes():
    empty_stac = MagicMock(status_code=200, json=lambda: {"features": []})
    with patch("app.services.satellite_providers.request_with_retry", return_value=empty_stac):
        s_resp = client.get("/api/satellite/search", params={
            "lat": 18.9186, "lng": 74.4172,
            "start_date": "2025-07-01", "end_date": "2025-07-05",
            "max_cloud": 1.0, "provider": "copernicus_cdse",
        })
        f_resp = client.get("/api/satellite/fetch", params={
            "lat": 18.9186, "lng": 74.4172,
            "start_date": "2025-07-01", "end_date": "2025-07-05",
            "max_cloud": 1.0, "provider": "copernicus_cdse",
        })

    assert s_resp.status_code == 200
    assert s_resp.json()["count"] == 0
    assert s_resp.json()["scenes"] == []
    assert f_resp.status_code == 404


def test_credentials_never_exposed_in_providers_or_auth_errors(monkeypatch):
    secret_id = "SUPER_SECRET_CDSE_ID_999"
    secret_key = "SUPER_SECRET_CDSE_PW_999"
    monkeypatch.setenv("CDSE_CLIENT_ID", secret_id)
    monkeypatch.setenv("CDSE_CLIENT_SECRET", secret_key)

    prov_resp = client.get("/api/satellite/providers")
    assert prov_resp.status_code == 200
    assert secret_id not in prov_resp.text
    assert secret_key not in prov_resp.text

    with patch("app.services.satellite_providers.requests.request",
               return_value=MagicMock(status_code=401, headers={}, text=f"denied {secret_key}")):
        stac_hit = MagicMock(status_code=200, json=lambda: {
            "features": [{"id": "S2", "bbox": [74, 18, 75, 19], "properties": {"datetime": "2025-02-01T00:00:00Z", "eo:cloud_cover": 2}, "assets": {}}]
        })
        with patch("app.services.satellite_providers.CopernicusCDSEProvider._search_stac_raw", return_value=stac_hit.json()["features"]):
            err_resp = client.get("/api/satellite/fetch", params={
                "lat": 18.9, "lng": 74.4, "date": "2025-02-01", "provider": "copernicus_cdse"
            })
    assert err_resp.status_code == 502
    assert secret_id not in err_resp.text
    assert secret_key not in err_resp.text

