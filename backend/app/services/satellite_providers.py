"""
Unified Satellite Imagery Provider Abstraction for JalDrishti.

Defines:
  - Canonical query (`SatelliteQuery`) supporting lat/lng, bbox, date ranges,
    cloud coverage %, and spatial resolution filtering.
  - Typed exception hierarchy (`SatelliteProviderError`, `InvalidSatelliteQueryError`,
    `SceneNotFoundError`, `ProviderRateLimitError`, `ProviderTimeoutError`,
    `ProviderAuthError`, `ProviderUpstreamError`).
  - Resilient HTTP helper (`request_with_retry`) with timeouts, exponential backoff,
    and Retry-After rate-limit handling.
  - Abstract base class (`SatelliteImageryProvider`) and `SatelliteProviderRegistry`.
  - Concrete providers:
      1. `CopernicusCDSEProvider` (`copernicus_cdse`): Prioritized Sentinel-2 L2A
         via Copernicus Data Space Ecosystem (OAuth2 Sentinel Hub Process API when
         CDSE_CLIENT_ID/CDSE_CLIENT_SECRET are set; CDSE STAC v1 + OData Quicklook
         fallback otherwise).
      2. `EsriWaybackProvider` (`esri_wayback`): Compatible secondary high-res
         historical optical imagery archive (2014-present).
      3. `EarthSearchSentinel2Provider` (`sentinel2`): Preserved Element84 Earth
         Search STAC Sentinel-2 L2A COG provider.
"""

from __future__ import annotations

import base64
import math
import os
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import rasterio
import requests
from dotenv import load_dotenv
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

try:
    from app.services.indices import calculate_ndvi, calculate_ndwi
except ImportError:
    from backend.app.services.indices import calculate_ndvi, calculate_ndwi

# Load environment variables from CWD or backend/.env
load_dotenv()
_BACKEND_ENV = Path(__file__).resolve().parent.parent.parent / ".env"
if _BACKEND_ENV.exists():
    load_dotenv(_BACKEND_ENV)

CDSE_STAC_URL = "https://stac.dataspace.copernicus.eu/v1/search"
CDSE_DEFAULT_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_DEFAULT_PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
WAYBACK_CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"

WAYBACK_CACHE_TTL_S = 3600
IMAGE_CACHE_TTL_S = 1800

_wayback_cache: Dict[str, Any] = {"timestamp": 0.0, "releases": []}
_response_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_spectral_grid_cache: Dict[str, Tuple[float, Dict[str, np.ndarray]]] = {}


def _get_timeout_s() -> float:
    try:
        return max(3.0, float(os.getenv("SATELLITE_REQUEST_TIMEOUT_S", "20")))
    except ValueError:
        return 20.0


def _get_max_retries() -> int:
    try:
        return max(0, min(6, int(os.getenv("SATELLITE_MAX_RETRIES", "3"))))
    except ValueError:
        return 3


# ---------------------------------------------------------------------------
# Typed Exceptions
# ---------------------------------------------------------------------------

class SatelliteProviderError(Exception):
    """Base error raised by satellite imagery providers."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        provider: Optional[str] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.provider = provider
        self.retryable = retryable


class InvalidSatelliteQueryError(SatelliteProviderError):
    def __init__(self, message: str, *, provider: Optional[str] = None) -> None:
        super().__init__(message, status_code=400, provider=provider, retryable=False)


class SceneNotFoundError(SatelliteProviderError):
    def __init__(self, message: str, *, provider: Optional[str] = None) -> None:
        super().__init__(message, status_code=404, provider=provider, retryable=False)


class ProviderAuthError(SatelliteProviderError):
    def __init__(self, message: str, *, provider: Optional[str] = None) -> None:
        super().__init__(message, status_code=502, provider=provider, retryable=False)


class ProviderRateLimitError(SatelliteProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        retry_after_s: Optional[float] = None,
    ) -> None:
        super().__init__(message, status_code=429, provider=provider, retryable=True)
        self.retry_after_s = retry_after_s


class ProviderTimeoutError(SatelliteProviderError):
    def __init__(self, message: str, *, provider: Optional[str] = None) -> None:
        super().__init__(message, status_code=504, provider=provider, retryable=True)


class ProviderUpstreamError(SatelliteProviderError):
    def __init__(self, message: str, *, provider: Optional[str] = None) -> None:
        super().__init__(message, status_code=502, provider=provider, retryable=True)


# ---------------------------------------------------------------------------
# Resilient HTTP Client (Timeouts, Exponential Backoff, Rate Limits)
# ---------------------------------------------------------------------------

def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    try:
        return max(0.1, min(30.0, float(header_val.strip())))
    except ValueError:
        return None


def request_with_retry(
    method: str,
    url: str,
    *,
    provider: str,
    timeout_s: Optional[float] = None,
    max_retries: Optional[int] = None,
    backoff_base_s: float = 0.6,
    **kwargs: Any,
) -> requests.Response:
    """
    Execute an HTTP request with bounded connect/read timeouts, Retry-After
    rate-limit handling (HTTP 429), and exponential backoff on 5xx / network faults.
    """
    eff_timeout = timeout_s if timeout_s is not None else _get_timeout_s()
    eff_retries = max_retries if max_retries is not None else _get_max_retries()
    req_timeout = (min(10.0, eff_timeout), eff_timeout)

    last_exc: Optional[Exception] = None
    for attempt in range(eff_retries + 1):
        try:
            resp = requests.request(method, url, timeout=req_timeout, **kwargs)
        except requests.Timeout as exc:
            last_exc = exc
            if attempt < eff_retries:
                time.sleep(backoff_base_s * (2 ** attempt) + random.uniform(0.0, 0.2))
                continue
            raise ProviderTimeoutError(
                f"Request to {provider} timed out after {eff_timeout}s ({eff_retries + 1} attempts).",
                provider=provider,
            ) from exc
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < eff_retries:
                time.sleep(backoff_base_s * (2 ** attempt) + random.uniform(0.0, 0.2))
                continue
            raise ProviderUpstreamError(
                f"Network error contacting {provider}: {exc}",
                provider=provider,
            ) from exc

        if resp.status_code == 429:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            if attempt < eff_retries:
                delay = retry_after if retry_after is not None else backoff_base_s * (2 ** attempt)
                time.sleep(min(15.0, delay))
                continue
            raise ProviderRateLimitError(
                f"{provider} rate limit exceeded (HTTP 429). Please retry later.",
                provider=provider,
                retry_after_s=retry_after,
            )

        if resp.status_code in (401, 403):
            raise ProviderAuthError(
                f"{provider} authentication/authorization failed (HTTP {resp.status_code}). Check configured credentials.",
                provider=provider,
            )

        if resp.status_code >= 500:
            if attempt < eff_retries:
                time.sleep(backoff_base_s * (2 ** attempt) + random.uniform(0.0, 0.2))
                continue
            raise ProviderUpstreamError(
                f"{provider} returned upstream server error HTTP {resp.status_code}.",
                provider=provider,
            )

        if resp.status_code >= 400:
            raise InvalidSatelliteQueryError(
                f"{provider} rejected query (HTTP {resp.status_code}): {resp.text[:240]}",
                provider=provider,
            )

        return resp

    raise ProviderUpstreamError(f"{provider} request failed: {last_exc}", provider=provider)


# ---------------------------------------------------------------------------
# Query Validation & Shared Raster / Image Utilities
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SatelliteQuery:
    """Canonical location, boundary, temporal, cloud, and spatial-resolution query."""

    lat: float
    lng: float
    bbox: List[float]  # [west, south, east, north]
    radius_km: float
    requested_date: str
    start_date: str
    end_date: str
    max_cloud: float = 25.0
    resolution_m: float = 10.0
    zoom: Optional[int] = None
    width: int = 512
    height: int = 512
    geometry: Optional[Dict[str, Any]] = None


def parse_iso_date(date_str: str) -> datetime:
    """Parse YYYY-MM-DD (or full ISO timestamp) into a naive UTC datetime."""
    try:
        cleaned = date_str.strip()[:10]
        return datetime.strptime(cleaned, "%Y-%m-%d")
    except Exception as exc:
        raise InvalidSatelliteQueryError(f"Invalid ISO date '{date_str}'. Expected YYYY-MM-DD.") from exc


def parse_bbox(bbox_input: Optional[Union[str, Sequence[float]]]) -> Optional[List[float]]:
    """Parse and validate a [west, south, east, north] WGS84 bounding box."""
    if bbox_input is None or bbox_input == "":
        return None

    if isinstance(bbox_input, str):
        parts = [p.strip() for p in bbox_input.split(",") if p.strip()]
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise InvalidSatelliteQueryError("bbox must contain 4 numeric values: west,south,east,north.") from exc
    else:
        vals = [float(v) for v in bbox_input]

    if len(vals) != 4:
        raise InvalidSatelliteQueryError("bbox must have exactly 4 coordinates: [west, south, east, north].")

    west, south, east, north = vals
    if not (-180.0 <= west < east <= 180.0):
        raise InvalidSatelliteQueryError("bbox longitudes must satisfy -180 <= west < east <= 180.")
    if not (-90.0 <= south < north <= 90.0):
        raise InvalidSatelliteQueryError("bbox latitudes must satisfy -90 <= south < north <= 90.")
    return [round(west, 6), round(south, 6), round(east, 6), round(north, 6)]


def parse_geometry(geometry: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[List[float]]]:
    """Validate a GeoJSON Polygon/MultiPolygon boundary and return (geometry, enclosing_bbox)."""
    if geometry is None:
        return None, None
    if not isinstance(geometry, dict):
        raise InvalidSatelliteQueryError("geometry must be a GeoJSON object.")
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates")
    if geom_type not in ("Polygon", "MultiPolygon") or not isinstance(coords, list) or not coords:
        raise InvalidSatelliteQueryError("geometry must be a valid GeoJSON Polygon or MultiPolygon.")

    flat_pts: List[Tuple[float, float]] = []
    rings = coords if geom_type == "Polygon" else [ring for poly in coords for ring in poly]
    for ring in rings:
        if not isinstance(ring, list) or len(ring) < 3:
            raise InvalidSatelliteQueryError("Each GeoJSON polygon ring must have at least 3 coordinates.")
        for pt in ring:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise InvalidSatelliteQueryError("GeoJSON coordinate pairs must be [lng, lat].")
            lng_val, lat_val = float(pt[0]), float(pt[1])
            if not (-180.0 <= lng_val <= 180.0) or not (-90.0 <= lat_val <= 90.0):
                raise InvalidSatelliteQueryError(
                    f"GeoJSON coordinate [{lng_val}, {lat_val}] out of valid WGS84 bounds."
                )
            flat_pts.append((lng_val, lat_val))

    lngs = [p[0] for p in flat_pts]
    lats = [p[1] for p in flat_pts]
    west, east = min(lngs), max(lngs)
    south, north = min(lats), max(lats)
    if west >= east or south >= north:
        raise InvalidSatelliteQueryError("GeoJSON boundary must span a non-zero area.")
    bbox = [round(west, 6), round(south, 6), round(east, 6), round(north, 6)]
    return {"type": geom_type, "coordinates": coords}, bbox


def compute_bbox_for_radius(lat: float, lng: float, radius_km: float) -> List[float]:
    """Compute [west, south, east, north] WGS84 bounding box around (lat, lng)."""
    d_lat = radius_km / 111.32
    cos_lat = max(0.1, math.cos(math.radians(lat)))
    d_lng = radius_km / (111.32 * cos_lat)
    return [
        round(max(-180.0, lng - d_lng), 6),
        round(max(-90.0, lat - d_lat), 6),
        round(min(180.0, lng + d_lng), 6),
        round(min(90.0, lat + d_lat), 6),
    ]


def build_satellite_query(
    *,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    bbox: Optional[Union[str, Sequence[float]]] = None,
    geometry: Optional[Dict[str, Any]] = None,
    date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    window_days: int = 45,
    radius_km: float = 2.0,
    max_cloud: float = 25.0,
    resolution_m: float = 10.0,
    zoom: Optional[int] = None,
) -> SatelliteQuery:
    """Validate inputs and construct a normalized SatelliteQuery."""
    parsed_geom, geom_bbox = parse_geometry(geometry)
    parsed_bbox = parse_bbox(bbox) or geom_bbox

    if parsed_bbox is not None:
        west, south, east, north = parsed_bbox
        eff_lat = lat if lat is not None else round((south + north) / 2.0, 6)
        eff_lng = lng if lng is not None else round((west + east) / 2.0, 6)
        if not (-90.0 <= eff_lat <= 90.0) or not (-180.0 <= eff_lng <= 180.0):
            raise InvalidSatelliteQueryError("Coordinates out of valid WGS84 range.")
        eff_radius = round(max(0.2, ((north - south) * 111.32) / 2.0), 3)
    else:
        if lat is None or lng is None:
            raise InvalidSatelliteQueryError("Provide (lat, lng), bbox=[west,south,east,north], or GeoJSON geometry.")
        if not (-90.0 <= lat <= 90.0):
            raise InvalidSatelliteQueryError(f"Latitude {lat} must be between -90 and 90.")
        if not (-180.0 <= lng <= 180.0):
            raise InvalidSatelliteQueryError(f"Longitude {lng} must be between -180 and 180.")
        eff_lat = round(float(lat), 6)
        eff_lng = round(float(lng), 6)
        eff_radius = float(radius_km)
        parsed_bbox = compute_bbox_for_radius(eff_lat, eff_lng, eff_radius)

    if not (0.0 <= max_cloud <= 100.0):
        raise InvalidSatelliteQueryError("max_cloud must be between 0 and 100.")
    if not (0.3 <= resolution_m <= 1000.0):
        raise InvalidSatelliteQueryError("resolution_m must be between 0.3 and 1000 meters.")

    if start_date and end_date:
        s_dt = parse_iso_date(start_date)
        e_dt = parse_iso_date(end_date)
        if s_dt > e_dt:
            raise InvalidSatelliteQueryError("start_date must be on or before end_date.")
        mid_dt = s_dt + (e_dt - s_dt) / 2
        req_date = date[:10] if date else mid_dt.strftime("%Y-%m-%d")
        s_str, e_str = s_dt.strftime("%Y-%m-%d"), e_dt.strftime("%Y-%m-%d")
    elif date:
        t_dt = parse_iso_date(date)
        req_date = t_dt.strftime("%Y-%m-%d")
        s_str = (t_dt - timedelta(days=window_days)).strftime("%Y-%m-%d")
        e_str = (t_dt + timedelta(days=window_days)).strftime("%Y-%m-%d")
    else:
        raise InvalidSatelliteQueryError("Provide either 'date' or both 'start_date' and 'end_date'.")

    return SatelliteQuery(
        lat=eff_lat,
        lng=eff_lng,
        bbox=parsed_bbox,
        radius_km=eff_radius,
        requested_date=req_date,
        start_date=s_str,
        end_date=e_str,
        max_cloud=float(max_cloud),
        resolution_m=float(resolution_m),
        zoom=zoom,
        geometry=parsed_geom,
    )


def encode_bgr_to_data_url(bgr_img: np.ndarray, fmt: str = "png") -> str:
    """Encode a BGR uint8 OpenCV image into a base64 data URL."""
    ext = ".jpg" if fmt == "jpeg" else ".png"
    mime = "image/jpeg" if fmt == "jpeg" else "image/png"
    params = [cv2.IMWRITE_JPEG_QUALITY, 90] if fmt == "jpeg" else []
    ok, buf = cv2.imencode(ext, bgr_img, params)
    if not ok:
        raise ProviderUpstreamError("Failed to encode satellite image buffer.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def decode_data_url_to_bgr(data_url: str) -> np.ndarray:
    """Decode a base64 image data URL back into a BGR uint8 NumPy array."""
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = np.frombuffer(base64.b64decode(payload), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ProviderUpstreamError("Failed to decode satellite image buffer.")
    return img


def _apply_piecewise_lut(
    values: np.ndarray,
    valid_mask: np.ndarray,
    stops: List[Tuple[float, Tuple[int, int, int]]],
) -> np.ndarray:
    """Interpolate scalar index values onto a BGR color ramp."""
    h, w = values.shape
    canvas = np.full((h, w, 3), (30, 41, 59), dtype=np.uint8)
    clipped = np.clip(values, stops[0][0], stops[-1][0])

    r_out = np.zeros((h, w), dtype=np.float32)
    g_out = np.zeros((h, w), dtype=np.float32)
    b_out = np.zeros((h, w), dtype=np.float32)

    for (v0, c0), (v1, c1) in zip(stops[:-1], stops[1:]):
        mask = valid_mask & (clipped >= v0) & (clipped <= v1)
        if not np.any(mask):
            continue
        t = (clipped[mask] - v0) / max(1e-6, v1 - v0)
        b_out[mask] = c0[0] + t * (c1[0] - c0[0])
        g_out[mask] = c0[1] + t * (c1[1] - c0[1])
        r_out[mask] = c0[2] + t * (c1[2] - c0[2])

    canvas[valid_mask, 0] = np.clip(b_out[valid_mask], 0, 255).astype(np.uint8)
    canvas[valid_mask, 1] = np.clip(g_out[valid_mask], 0, 255).astype(np.uint8)
    canvas[valid_mask, 2] = np.clip(r_out[valid_mask], 0, 255).astype(np.uint8)
    return canvas


def render_ndvi_heatmap(ndvi: np.ndarray, valid_mask: np.ndarray) -> str:
    """Render NDVI [-1, 1] using a soil-to-canopy ramp with water highlighted in blue."""
    stops = [
        (-0.30, (170, 95, 25)),
        (-0.02, (195, 130, 40)),
        (0.05, (90, 125, 165)),
        (0.22, (75, 185, 225)),
        (0.42, (60, 195, 115)),
        (0.75, (45, 125, 20)),
    ]
    return encode_bgr_to_data_url(_apply_piecewise_lut(ndvi, valid_mask, stops), fmt="png")


def render_ndwi_heatmap(ndwi: np.ndarray, valid_mask: np.ndarray) -> str:
    """Render NDWI [-1, 1] highlighting dry soil, moist margins, and open water."""
    stops = [
        (-0.55, (75, 105, 155)),
        (-0.20, (145, 160, 165)),
        (-0.03, (215, 205, 140)),
        (0.10, (235, 165, 55)),
        (0.45, (185, 75, 15)),
    ]
    return encode_bgr_to_data_url(_apply_piecewise_lut(ndwi, valid_mask, stops), fmt="png")


def render_index_delta_heatmap(delta: np.ndarray, valid_mask: np.ndarray, mode: str) -> str:
    """Render temporal ΔNDVI or ΔNDWI (-0.5..+0.5) as loss vs gain."""
    if mode == "ndvi":
        stops = [
            (-0.40, (45, 45, 215)),
            (-0.12, (85, 125, 235)),
            (0.00, (210, 215, 220)),
            (0.12, (95, 200, 120)),
            (0.40, (45, 145, 20)),
        ]
    else:
        stops = [
            (-0.40, (35, 105, 220)),
            (-0.12, (110, 170, 235)),
            (0.00, (210, 215, 220)),
            (0.12, (225, 185, 80)),
            (0.40, (190, 85, 15)),
        ]
    return encode_bgr_to_data_url(_apply_piecewise_lut(delta, valid_mask, stops), fmt="png")


def compute_cover_breakdown(ndvi: np.ndarray, ndwi: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
    """Classify valid pixels into surface water, moist margin, vegetation, and barren fractions."""
    count = int(np.sum(valid_mask))
    if count == 0:
        return {
            "waterSurfacePct": 0.0,
            "moistZonePct": 0.0,
            "denseVegetationPct": 0.0,
            "moderateVegetationPct": 0.0,
            "barrenSoilPct": 0.0,
        }

    water = valid_mask & (ndwi > 0.0)
    moist = valid_mask & (~water) & (ndwi >= -0.08)
    dense_veg = valid_mask & (~water) & (ndvi >= 0.45)
    mod_veg = valid_mask & (~water) & (ndvi >= 0.22) & (ndvi < 0.45)
    barren = valid_mask & (~water) & (~moist) & (ndvi < 0.22)

    return {
        "waterSurfacePct": round(float(np.sum(water) / count * 100.0), 2),
        "moistZonePct": round(float(np.sum(moist) / count * 100.0), 2),
        "denseVegetationPct": round(float(np.sum(dense_veg) / count * 100.0), 2),
        "moderateVegetationPct": round(float(np.sum(mod_veg) / count * 100.0), 2),
        "barrenSoilPct": round(float(np.sum(barren) / count * 100.0), 2),
    }


def compute_band_stats(arr: np.ndarray, valid_mask: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute min/max/mean over valid pixels."""
    vals = arr[valid_mask & np.isfinite(arr)]
    if vals.size == 0:
        return {"min": None, "max": None, "mean": None}
    return {
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
    }


def _build_spectral_outputs(
    red: np.ndarray,
    green: np.ndarray,
    nir: np.ndarray,
    valid: np.ndarray,
    grid_cache_key: str,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]], Dict[str, float], str, str]:
    """Compute NDVI/NDWI stats, cover breakdown, heatmaps, and cache 256x256 grids."""
    ndvi = calculate_ndvi(b04=red, b08=nir, nodata_mask=~valid, clamp_range=(-1.0, 1.0), fill_value=float("nan"))
    ndwi = calculate_ndwi(b03=green, b08=nir, nodata_mask=~valid, clamp_range=(-1.0, 1.0), fill_value=float("nan"))

    valid_ndvi = valid & np.isfinite(ndvi)
    valid_ndwi = valid & np.isfinite(ndwi)
    valid_both = valid_ndvi & valid_ndwi
    ndvi_stats = compute_band_stats(ndvi, valid_ndvi)
    ndwi_stats = compute_band_stats(ndwi, valid_ndwi)
    cover = compute_cover_breakdown(
        np.where(valid_both, ndvi, 0.0),
        np.where(valid_both, ndwi, 0.0),
        valid_both,
    )

    ndvi_256 = cv2.resize(np.where(valid_ndvi, ndvi, 0.0).astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST)
    ndwi_256 = cv2.resize(np.where(valid_ndwi, ndwi, 0.0).astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST)
    valid_256 = cv2.resize(valid_both.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    _spectral_grid_cache[grid_cache_key] = (
        time.time(),
        {"ndvi": ndvi_256, "ndwi": ndwi_256, "valid": valid_256},
    )

    ndvi_up = cv2.resize(np.where(valid_ndvi, ndvi, 0.0).astype(np.float32), (512, 512), interpolation=cv2.INTER_NEAREST)
    ndwi_up = cv2.resize(np.where(valid_ndwi, ndwi, 0.0).astype(np.float32), (512, 512), interpolation=cv2.INTER_NEAREST)
    valid_ndvi_up = cv2.resize(valid_ndvi.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    valid_ndwi_up = cv2.resize(valid_ndwi.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0

    return (
        ndvi_stats,
        ndwi_stats,
        cover,
        render_ndvi_heatmap(ndvi_up, valid_ndvi_up),
        render_ndwi_heatmap(ndwi_up, valid_ndwi_up),
    )


def build_canonical_image_response(
    *,
    provider: str,
    provider_name: str,
    auth_mode: str,
    resolution_label: str,
    resolution_meters: float,
    scene_id: str,
    acquisition_date: str,
    acquisition_datetime: str,
    query: SatelliteQuery,
    cloud_cover_pct: Optional[float],
    platform: str,
    bbox: List[float],
    width: int,
    height: int,
    image_data_url: str,
    ndvi_image_data_url: Optional[str] = None,
    ndwi_image_data_url: Optional[str] = None,
    ndvi: Optional[Dict[str, Optional[float]]] = None,
    ndwi: Optional[Dict[str, Optional[float]]] = None,
    cover_breakdown: Optional[Dict[str, float]] = None,
    asset_references: Optional[Dict[str, str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the unified response dictionary shared by all satellite imagery providers."""
    extra = metadata or {}
    refs = asset_references or {}
    result: Dict[str, Any] = {
        "provider": provider,
        "providerName": provider_name,
        "authMode": auth_mode,
        "resolution": resolution_label,
        "resolutionMeters": round(float(resolution_meters), 2),
        "sceneId": scene_id,
        "acquisitionDate": acquisition_date,
        "acquisitionDatetime": acquisition_datetime,
        "requestedDate": query.requested_date,
        "dateRange": {"start": query.start_date, "end": query.end_date},
        "cloudCoverPct": cloud_cover_pct,
        "platform": platform,
        "lat": query.lat,
        "lng": query.lng,
        "radiusKm": query.radius_km,
        "bbox": bbox,
        "width": int(width),
        "height": int(height),
        "imageDataUrl": image_data_url,
        "ndviImageDataUrl": ndvi_image_data_url,
        "ndwiImageDataUrl": ndwi_image_data_url,
        "ndvi": ndvi,
        "ndwi": ndwi,
        "coverBreakdown": cover_breakdown,
        "assetReferences": refs,
        "metadata": extra,
    }
    # Preserve flat aliases expected by existing UI components
    for alias in ("releaseId", "releaseTitle", "zoom"):
        if alias in extra:
            result[alias] = extra[alias]
    return result


def get_cached_spectral_grid(cache_key: str) -> Optional[Dict[str, np.ndarray]]:
    """Retrieve cached 256x256 NDVI/NDWI grids if available and fresh."""
    entry = _spectral_grid_cache.get(cache_key)
    if entry and (time.time() - entry[0]) < IMAGE_CACHE_TTL_S:
        return entry[1]
    return None


def make_grid_cache_key(provider: str, query: SatelliteQuery, acquisition_date: str) -> str:
    """Deterministic key shared between provider fetch and ΔNDVI/ΔNDWI comparison."""
    return (
        f"grid:{provider}:{query.lat:.4f}:{query.lng:.4f}:"
        f"{query.bbox[0]:.4f},{query.bbox[1]:.4f},{query.bbox[2]:.4f},{query.bbox[3]:.4f}:"
        f"{acquisition_date}:{query.resolution_m:.1f}:{query.max_cloud:.0f}"
    )


# ---------------------------------------------------------------------------
# Abstract Provider Contract
# ---------------------------------------------------------------------------

class SatelliteImageryProvider(ABC):
    """Unified interface implemented by every satellite imagery provider."""

    provider_id: str
    provider_name: str
    supports_cloud_filter: bool = True
    supported_resolutions_m: List[float] = [10.0]

    @abstractmethod
    def describe(self) -> Dict[str, Any]:
        """Return provider capabilities, auth readiness, and supported parameters."""

    @abstractmethod
    def search_scenes(self, query: SatelliteQuery) -> List[Dict[str, Any]]:
        """Search available scenes matching location/bbox, date range, cloud, and resolution."""

    @abstractmethod
    def fetch_image(self, query: SatelliteQuery) -> Dict[str, Any]:
        """Fetch genuine imagery + metadata conforming to the canonical schema."""


# ---------------------------------------------------------------------------
# Provider 1: Copernicus Data Space Ecosystem (CDSE) — Sentinel-2 L2A
# ---------------------------------------------------------------------------

_CDSE_EVALSCRIPT = """//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["B02", "B03", "B04", "B08", "dataMask"],
      units: "REFLECTANCE"
    }],
    output: {
      bands: 5,
      sampleType: "FLOAT32"
    }
  };
}
function evaluatePixel(s) {
  return [s.B02, s.B03, s.B04, s.B08, s.dataMask];
}
"""


class CopernicusCDSEProvider(SatelliteImageryProvider):
    """
    Copernicus Data Space Ecosystem (CDSE) Sentinel-2 L2A Provider.

    - Authenticated mode (`CDSE_CLIENT_ID` + `CDSE_CLIENT_SECRET`):
      Uses CDSE OAuth2 client_credentials and Sentinel Hub Process API to retrieve
      bbox-clipped multi-band Sentinel-2 L2A GeoTIFFs at 10m/20m/60m resolution.
    - Public catalog fallback (when credentials are not configured):
      Uses CDSE STAC v1 (`/v1/search`) with bbox, date range, cloud cover, and gsd
      filtering plus CDSE OData Quicklook JPEG retrieval.
    """

    provider_id = "copernicus_cdse"
    provider_name = "Copernicus Data Space Ecosystem (Sentinel-2 L2A)"
    supports_cloud_filter = True
    supported_resolutions_m = [10.0, 20.0, 60.0]

    def __init__(self) -> None:
        self._token_lock = threading.Lock()
        self._access_token: Optional[str] = None
        self._token_expires_at: float = 0.0

    def _credentials(self) -> Tuple[str, str]:
        return (
            os.getenv("CDSE_CLIENT_ID", "").strip(),
            os.getenv("CDSE_CLIENT_SECRET", "").strip(),
        )

    def is_authenticated_configured(self) -> bool:
        cid, csec = self._credentials()
        return bool(cid and csec)

    def describe(self) -> Dict[str, Any]:
        auth_ok = self.is_authenticated_configured()
        return {
            "id": self.provider_id,
            "name": self.provider_name,
            "resolution": "10m / 20m / 60m Multispectral" if auth_ok else "Tile Quicklook (~320m) · 10m with CDSE OAuth2",
            "authConfigured": auth_ok,
            "authMode": "oauth_process_api" if auth_ok else "stac_quicklook",
            "requiredEnvVars": ["CDSE_CLIENT_ID", "CDSE_CLIENT_SECRET"],
            "supportsCloudFilter": True,
            "supportedResolutionsMeters": self.supported_resolutions_m,
            "capabilities": [
                "Copernicus Sentinel-2 L2A",
                "Cloud Cover Filtering",
                "Date Range & BBox Search",
                "10m/20m/60m Process API + NDVI/NDWI" if auth_ok else "STAC v1 Search + OData Quicklook",
            ],
            "coverage": "Global (2017-present)",
        }

    def _get_access_token(self, force_refresh: bool = False) -> str:
        cid, csec = self._credentials()
        if not cid or not csec:
            raise ProviderAuthError(
                "CDSE_CLIENT_ID and CDSE_CLIENT_SECRET are not configured.",
                provider=self.provider_id,
            )

        with self._token_lock:
            now = time.time()
            if not force_refresh and self._access_token and now < (self._token_expires_at - 30.0):
                return self._access_token

            token_url = os.getenv("CDSE_TOKEN_URL", CDSE_DEFAULT_TOKEN_URL).strip() or CDSE_DEFAULT_TOKEN_URL
            resp = request_with_retry(
                "POST",
                token_url,
                provider=self.provider_id,
                data={
                    "grant_type": "client_credentials",
                    "client_id": cid,
                    "client_secret": csec,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            payload = resp.json()
            token = payload.get("access_token")
            if not token:
                raise ProviderAuthError("CDSE OAuth2 token response missing access_token.", provider=self.provider_id)
            expires_in = float(payload.get("expires_in", 600))
            self._access_token = token
            self._token_expires_at = now + expires_in
            return token

    def _search_stac_raw(self, query: SatelliteQuery, limit: int = 12) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "collections": ["sentinel-2-l2a"],
            "datetime": f"{query.start_date}T00:00:00Z/{query.end_date}T23:59:59Z",
            "query": {
                "eo:cloud_cover": {"lte": query.max_cloud},
            },
            "limit": limit,
        }
        if query.geometry is not None:
            payload["intersects"] = query.geometry
        else:
            payload["bbox"] = query.bbox

        resp = request_with_retry("POST", CDSE_STAC_URL, provider=self.provider_id, json=payload)
        features = resp.json().get("features", [])
        target_dt = parse_iso_date(query.requested_date)

        def _rank(feat: Dict[str, Any]) -> Tuple[int, float]:
            dt_str = feat["properties"]["datetime"][:10]
            dt_diff = abs((parse_iso_date(dt_str) - target_dt).days)
            cloud = float(feat["properties"].get("eo:cloud_cover", 100.0))
            return (dt_diff, cloud)

        return sorted(features, key=_rank)

    def _extract_asset_refs(self, feat: Dict[str, Any]) -> Dict[str, str]:
        assets = feat.get("assets", {})
        refs: Dict[str, str] = {}
        for key in ("thumbnail", "TCI_10m", "B04_10m", "B08_10m", "Product"):
            asset = assets.get(key) or {}
            https_alt = (asset.get("alternate") or {}).get("https", {}).get("href")
            href = https_alt or asset.get("href")
            if isinstance(href, str) and href.startswith("http"):
                refs[key] = href
        return refs

    def search_scenes(self, query: SatelliteQuery) -> List[Dict[str, Any]]:
        features = self._search_stac_raw(query, limit=12)
        scenes: List[Dict[str, Any]] = []
        for feat in features:
            props = feat.get("properties", {})
            scenes.append({
                "provider": self.provider_id,
                "sceneId": feat["id"],
                "acquisitionDate": props.get("datetime", "")[:10],
                "acquisitionDatetime": props.get("datetime", ""),
                "cloudCoverPct": round(float(props.get("eo:cloud_cover", 0.0)), 2),
                "platform": props.get("platform", "sentinel-2"),
                "gsdMeters": props.get("gsd", 10),
                "bbox": feat.get("bbox"),
                "assetReferences": self._extract_asset_refs(feat),
            })
        return scenes

    def _fetch_via_process_api(self, query: SatelliteQuery, best_scene: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        process_url = os.getenv("CDSE_PROCESS_URL", CDSE_DEFAULT_PROCESS_URL).strip() or CDSE_DEFAULT_PROCESS_URL

        # Derive output pixel grid honoring requested spatial resolution (10m/20m/60m)
        west, south, east, north = query.bbox
        width_m = max(100.0, (east - west) * 111320.0 * max(0.1, math.cos(math.radians(query.lat))))
        height_m = max(100.0, (north - south) * 111320.0)
        eff_res = 10.0 if query.resolution_m <= 15 else (20.0 if query.resolution_m <= 40 else 60.0)
        req_w = int(max(64, min(1024, round(width_m / eff_res))))
        req_h = int(max(64, min(1024, round(height_m / eff_res))))

        body = {
            "input": {
                "bounds": {
                    "bbox": query.bbox,
                    "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
                },
                "data": [{
                    "type": "sentinel-2-l2a",
                    "dataFilter": {
                        "timeRange": {
                            "from": f"{query.start_date}T00:00:00Z",
                            "to": f"{query.end_date}T23:59:59Z",
                        },
                        "maxCloudCoverage": query.max_cloud,
                        "mosaickingOrder": "leastCC",
                    },
                }],
            },
            "output": {
                "width": req_w,
                "height": req_h,
                "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
            },
            "evalscript": _CDSE_EVALSCRIPT,
        }

        token = self._get_access_token()
        try:
            resp = request_with_retry(
                "POST",
                process_url,
                provider=self.provider_id,
                json=body,
                headers={"Authorization": f"Bearer {token}", "Accept": "image/tiff"},
            )
        except ProviderAuthError:
            # Refresh expired/revoked token once before propagating auth error
            token = self._get_access_token(force_refresh=True)
            resp = request_with_retry(
                "POST",
                process_url,
                provider=self.provider_id,
                json=body,
                headers={"Authorization": f"Bearer {token}", "Accept": "image/tiff"},
            )

        with MemoryFile(resp.content) as memfile:
            with memfile.open() as src:
                arr = src.read()  # (5, H, W): B02, B03, B04, B08, dataMask

        blue = np.clip(arr[0], 0.0, 2.0).astype(np.float32)
        green = np.clip(arr[1], 0.0, 2.0).astype(np.float32)
        red = np.clip(arr[2], 0.0, 2.0).astype(np.float32)
        nir = np.clip(arr[3], 0.0, 2.0).astype(np.float32)
        valid = arr[4] > 0

        # True-color stretch (0..0.32 reflectance -> 0..255)
        rgb = np.stack([red, green, blue], axis=-1)
        rgb_uint8 = np.clip((rgb / 0.32) * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
        bgr_512 = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        image_url = encode_bgr_to_data_url(bgr_512, fmt="png")

        acq_date = best_scene["properties"]["datetime"][:10] if best_scene else query.requested_date
        acq_dt = best_scene["properties"]["datetime"] if best_scene else f"{query.requested_date}T00:00:00Z"
        scene_id = best_scene["id"] if best_scene else f"CDSE-L2A-{acq_date}"
        cloud = round(float(best_scene["properties"].get("eo:cloud_cover", 0.0)), 2) if best_scene else None
        platform = best_scene["properties"].get("platform", "sentinel-2") if best_scene else "sentinel-2"

        grid_key = make_grid_cache_key(self.provider_id, query, acq_date)
        ndvi_stats, ndwi_stats, cover, ndvi_url, ndwi_url = _build_spectral_outputs(
            red, green, nir, valid, grid_key
        )

        return build_canonical_image_response(
            provider=self.provider_id,
            provider_name=self.provider_name,
            auth_mode="oauth_process_api",
            resolution_label=f"{int(eff_res)}m Multispectral (CDSE Process API)",
            resolution_meters=eff_res,
            scene_id=scene_id,
            acquisition_date=acq_date,
            acquisition_datetime=acq_dt,
            query=query,
            cloud_cover_pct=cloud,
            platform=platform,
            bbox=query.bbox,
            width=512,
            height=512,
            image_data_url=image_url,
            ndvi_image_data_url=ndvi_url,
            ndwi_image_data_url=ndwi_url,
            ndvi=ndvi_stats,
            ndwi=ndwi_stats,
            cover_breakdown=cover,
            asset_references=self._extract_asset_refs(best_scene) if best_scene else {"processApi": process_url},
            metadata={"collection": "sentinel-2-l2a", "requestedGrid": [req_w, req_h]},
        )

    def _fetch_via_stac_quicklook(self, query: SatelliteQuery, feat: Dict[str, Any]) -> Dict[str, Any]:
        props = feat["properties"]
        assets = feat.get("assets", {})
        thumb = assets.get("thumbnail", {})
        thumb_href = thumb.get("href")
        if not thumb_href:
            raise SceneNotFoundError(
                f"CDSE scene {feat['id']} does not expose a public quicklook thumbnail; configure CDSE_CLIENT_ID/CDSE_CLIENT_SECRET for Process API.",
                provider=self.provider_id,
            )

        resp = request_with_retry("GET", thumb_href, provider=self.provider_id)
        arr = np.frombuffer(resp.content, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ProviderUpstreamError("CDSE quicklook image could not be decoded.", provider=self.provider_id)

        h, w = bgr.shape[:2]
        image_url = encode_bgr_to_data_url(bgr, fmt="jpeg")
        scene_bbox = feat.get("bbox") or query.bbox

        return build_canonical_image_response(
            provider=self.provider_id,
            provider_name=self.provider_name,
            auth_mode="stac_quicklook",
            resolution_label="Tile Quicklook (~320m) · Set CDSE OAuth2 for 10m",
            resolution_meters=320.0,
            scene_id=feat["id"],
            acquisition_date=props["datetime"][:10],
            acquisition_datetime=props["datetime"],
            query=query,
            cloud_cover_pct=round(float(props.get("eo:cloud_cover", 0.0)), 2),
            platform=props.get("platform", "sentinel-2"),
            bbox=[round(float(v), 6) for v in scene_bbox[:4]],
            width=w,
            height=h,
            image_data_url=image_url,
            asset_references=self._extract_asset_refs(feat),
            metadata={
                "collection": "sentinel-2-l2a",
                "note": (
                    "Returned genuine Copernicus tile quicklook via unauthenticated CDSE STAC/OData. "
                    "Set CDSE_CLIENT_ID and CDSE_CLIENT_SECRET in backend/.env for bbox-clipped 10m/20m/60m "
                    "Process API GeoTIFFs and spectral NDVI/NDWI computation."
                ),
            },
        )

    def fetch_image(self, query: SatelliteQuery) -> Dict[str, Any]:
        cache_key = (
            f"cdse_v1:{query.lat:.4f}:{query.lng:.4f}:"
            f"{query.bbox[0]:.4f},{query.bbox[1]:.4f},{query.bbox[2]:.4f},{query.bbox[3]:.4f}:"
            f"{query.start_date}:{query.end_date}:{query.max_cloud:.0f}:{query.resolution_m:.1f}:"
            f"{int(self.is_authenticated_configured())}"
        )
        cached = _response_cache.get(cache_key)
        if cached and (time.time() - cached[0]) < IMAGE_CACHE_TTL_S:
            return cached[1]

        features = self._search_stac_raw(query, limit=12)
        if not features:
            raise SceneNotFoundError(
                f"No Copernicus Sentinel-2 L2A scenes found at ({query.lat:.4f}, {query.lng:.4f}) "
                f"between {query.start_date} and {query.end_date} with cloud cover <= {query.max_cloud}%.",
                provider=self.provider_id,
            )

        if self.is_authenticated_configured():
            result = self._fetch_via_process_api(query, features[0])
        else:
            result = self._fetch_via_stac_quicklook(query, features[0])

        _response_cache[cache_key] = (time.time(), result)
        return result


# ---------------------------------------------------------------------------
# Provider 2: Sentinel-2 L2A via Element84 Earth Search STAC (Public COGs)
# ---------------------------------------------------------------------------

def _extract_band_reflectance(raw_band: np.ndarray, asset_meta: Dict[str, Any]) -> np.ndarray:
    """Apply STAC raster:bands scale/offset calibration (handles Sentinel-2 PB04+ -0.1 offset)."""
    bands_info = asset_meta.get("raster:bands") or [{}]
    scale = float(bands_info[0].get("scale", 0.0001))
    offset = float(bands_info[0].get("offset", 0.0))
    refl = raw_band.astype(np.float32) * scale + offset
    return np.clip(refl, 0.0, 2.0)


def _read_cog_window(href: str, wgs84_bbox: List[float], bands: List[int], out_size: int) -> np.ndarray:
    """Read a clipped, resampled window from a Cloud-Optimized GeoTIFF over HTTP."""
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.jp2,.JP2",
        GDAL_HTTP_TIMEOUT=str(int(_get_timeout_s())),
    ):
        with rasterio.open(href) as src:
            proj_bounds = transform_bounds("EPSG:4326", src.crs, *wgs84_bbox)
            win = from_bounds(*proj_bounds, transform=src.transform)
            return src.read(
                bands,
                window=win,
                out_shape=(len(bands), out_size, out_size),
                boundless=True,
                fill_value=0,
                resampling=Resampling.bilinear,
            )


class EarthSearchSentinel2Provider(SatelliteImageryProvider):
    """Element84 Earth Search STAC Sentinel-2 L2A COG provider (10m/20m/60m, no key required)."""

    provider_id = "sentinel2"
    provider_name = "Sentinel-2 L2A (Element84 Earth Search STAC)"
    supports_cloud_filter = True
    supported_resolutions_m = [10.0, 20.0, 60.0]

    def describe(self) -> Dict[str, Any]:
        return {
            "id": self.provider_id,
            "name": self.provider_name,
            "resolution": "10m / 20m / 60m Multispectral",
            "authConfigured": True,
            "authMode": "public_stac",
            "requiredEnvVars": [],
            "supportsCloudFilter": True,
            "supportedResolutionsMeters": self.supported_resolutions_m,
            "capabilities": ["True-color RGB COGs", "NDVI & NDWI Spectral Indices", "Cloud Cover & BBox Filtering"],
            "coverage": "Global (2017-present)",
        }

    def _search_raw(self, query: SatelliteQuery, limit: int = 15) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "collections": ["sentinel-2-l2a"],
            "datetime": f"{query.start_date}T00:00:00Z/{query.end_date}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lte": query.max_cloud}},
            "limit": limit,
        }
        if query.geometry is not None:
            payload["intersects"] = query.geometry
        else:
            payload["bbox"] = query.bbox

        resp = request_with_retry("POST", EARTH_SEARCH_URL, provider=self.provider_id, json=payload)
        features = resp.json().get("features", [])
        target_dt = parse_iso_date(query.requested_date)

        def _score(feat: Dict[str, Any]) -> Tuple[int, float]:
            dt_str = feat["properties"]["datetime"][:10]
            dt_diff = abs((parse_iso_date(dt_str) - target_dt).days)
            cloud = float(feat["properties"].get("eo:cloud_cover", 100.0))
            return (dt_diff, cloud)

        return sorted(features, key=_score)

    def _extract_asset_refs(self, feat: Dict[str, Any]) -> Dict[str, str]:
        assets = feat.get("assets", {})
        refs: Dict[str, str] = {}
        for key in ("visual", "thumbnail", "red", "green", "nir"):
            href = (assets.get(key) or {}).get("href")
            if isinstance(href, str) and href.startswith("http"):
                refs[key] = href
        return refs

    def search_scenes(self, query: SatelliteQuery) -> List[Dict[str, Any]]:
        features = self._search_raw(query, limit=15)
        return [
            {
                "provider": self.provider_id,
                "sceneId": feat["id"],
                "acquisitionDate": feat["properties"]["datetime"][:10],
                "acquisitionDatetime": feat["properties"]["datetime"],
                "cloudCoverPct": round(float(feat["properties"].get("eo:cloud_cover", 0.0)), 2),
                "platform": feat["properties"].get("platform", "sentinel-2"),
                "gsdMeters": 10,
                "bbox": feat.get("bbox"),
                "assetReferences": self._extract_asset_refs(feat),
            }
            for feat in features
        ]

    def fetch_image(self, query: SatelliteQuery) -> Dict[str, Any]:
        eff_res = 10.0 if query.resolution_m <= 15 else (20.0 if query.resolution_m <= 40 else 60.0)
        cache_key = (
            f"s2_v3:{query.lat:.4f}:{query.lng:.4f}:"
            f"{query.bbox[0]:.4f},{query.bbox[1]:.4f},{query.bbox[2]:.4f},{query.bbox[3]:.4f}:"
            f"{query.start_date}:{query.end_date}:{query.max_cloud:.0f}:{eff_res:.0f}"
        )
        cached = _response_cache.get(cache_key)
        if cached and (time.time() - cached[0]) < IMAGE_CACHE_TTL_S:
            return cached[1]

        features = self._search_raw(query, limit=15)
        if not features:
            raise SceneNotFoundError(
                f"No Sentinel-2 L2A scenes found at ({query.lat:.4f}, {query.lng:.4f}) "
                f"between {query.start_date} and {query.end_date} with cloud cover <= {query.max_cloud}%.",
                provider=self.provider_id,
            )

        feature = features[0]
        props = feature["properties"]
        assets = feature["assets"]
        bbox = query.bbox

        visual_href = assets.get("visual", {}).get("href")
        red_href = assets.get("red", {}).get("href")
        green_href = assets.get("green", {}).get("href")
        nir_href = assets.get("nir", {}).get("href")

        if not visual_href:
            raise ProviderUpstreamError(
                f"Sentinel-2 scene {feature['id']} lacks a 'visual' COG asset.",
                provider=self.provider_id,
            )

        # Scale COG sampling density according to requested spatial resolution
        vis_size = 512 if eff_res <= 10 else (384 if eff_res <= 20 else 256)
        band_size = 256 if eff_res <= 20 else 128

        with ThreadPoolExecutor(max_workers=4) as pool:
            vis_fut = pool.submit(_read_cog_window, visual_href, bbox, [1, 2, 3], vis_size)
            red_fut = pool.submit(_read_cog_window, red_href, bbox, [1], band_size) if red_href else None
            grn_fut = pool.submit(_read_cog_window, green_href, bbox, [1], band_size) if green_href else None
            nir_fut = pool.submit(_read_cog_window, nir_href, bbox, [1], band_size) if nir_href else None

            vis_rgb = vis_fut.result()
            rgb_uint8 = np.clip(np.transpose(vis_rgb, (1, 2, 0)), 0, 255).astype(np.uint8)
            bgr_img = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
            if bgr_img.shape[:2] != (512, 512):
                bgr_img = cv2.resize(bgr_img, (512, 512), interpolation=cv2.INTER_LINEAR)
            image_url = encode_bgr_to_data_url(bgr_img, fmt="png")

            ndvi_stats: Optional[Dict[str, Optional[float]]] = None
            ndwi_stats: Optional[Dict[str, Optional[float]]] = None
            cover_breakdown: Optional[Dict[str, float]] = None
            ndvi_url: Optional[str] = None
            ndwi_url: Optional[str] = None

            missing_bands: List[str] = []
            if not green_href:
                missing_bands.append("B03 (green)")
            if not red_href:
                missing_bands.append("B04 (red)")
            if not nir_href:
                missing_bands.append("B08 (nir)")

            if red_fut and grn_fut and nir_fut:
                raw_red = red_fut.result()[0]
                raw_green = grn_fut.result()[0]
                raw_nir = nir_fut.result()[0]
                valid = (
                    (raw_red > 0)
                    & (raw_green > 0)
                    & (raw_nir > 0)
                    & np.isfinite(raw_red)
                    & np.isfinite(raw_green)
                    & np.isfinite(raw_nir)
                )

                red = _extract_band_reflectance(raw_red, assets.get("red", {}))
                green = _extract_band_reflectance(raw_green, assets.get("green", {}))
                nir = _extract_band_reflectance(raw_nir, assets.get("nir", {}))

                grid_key = make_grid_cache_key(self.provider_id, query, props["datetime"][:10])
                ndvi_stats, ndwi_stats, cover_breakdown, ndvi_url, ndwi_url = _build_spectral_outputs(
                    red, green, nir, valid, grid_key
                )

        result = build_canonical_image_response(
            provider=self.provider_id,
            provider_name=self.provider_name,
            auth_mode="public_stac",
            resolution_label=f"{int(eff_res)}m Multispectral",
            resolution_meters=eff_res,
            scene_id=feature["id"],
            acquisition_date=props["datetime"][:10],
            acquisition_datetime=props["datetime"],
            query=query,
            cloud_cover_pct=round(float(props.get("eo:cloud_cover", 0.0)), 2),
            platform=props.get("platform", "sentinel-2"),
            bbox=bbox,
            width=512,
            height=512,
            image_data_url=image_url,
            ndvi_image_data_url=ndvi_url,
            ndwi_image_data_url=ndwi_url,
            ndvi=ndvi_stats,
            ndwi=ndwi_stats,
            cover_breakdown=cover_breakdown,
            asset_references=self._extract_asset_refs(feature),
            metadata={
                "collection": "sentinel-2-l2a",
                "bandsUsed": {"red": "B04", "nir": "B08", "green": "B03"} if not missing_bands else {},
                "missingBands": missing_bands,
            },
        )
        _response_cache[cache_key] = (time.time(), result)
        return result


# ---------------------------------------------------------------------------
# Provider 3: Esri World Imagery Wayback (Historical High-Res Optical)
# ---------------------------------------------------------------------------

def get_wayback_releases() -> List[Dict[str, str]]:
    """Fetch and cache the chronological catalog of Esri World Imagery Wayback releases."""
    now = time.time()
    if _wayback_cache["releases"] and (now - _wayback_cache["timestamp"]) < WAYBACK_CACHE_TTL_S:
        return _wayback_cache["releases"]

    resp = request_with_retry("GET", WAYBACK_CONFIG_URL, provider="esri_wayback")
    raw_cfg = resp.json()

    releases: List[Dict[str, str]] = []
    for release_id, info in raw_cfg.items():
        title = info.get("itemTitle", "")
        match = re.search(r"(\d{4}-\d{2}-\d{2})", title)
        if not match:
            continue
        releases.append({
            "releaseId": str(release_id),
            "date": match.group(1),
            "title": title,
            "tileUrlTemplate": info["itemURL"],
            "layerIdentifier": info.get("layerIdentifier", ""),
        })

    releases.sort(key=lambda item: item["date"])
    _wayback_cache["releases"] = releases
    _wayback_cache["timestamp"] = now
    return releases


def _latlng_to_fractional_tile(lat: float, lng: float, zoom: int) -> Tuple[float, float]:
    clamped_lat = max(-85.051128, min(85.051128, lat))
    n = float(2 ** zoom)
    x_f = (lng + 180.0) / 360.0 * n
    lat_rad = math.radians(clamped_lat)
    y_f = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x_f, y_f


def _tile_to_latlng(x_tile: float, y_tile: float, zoom: int) -> Tuple[float, float]:
    n = float(2 ** zoom)
    lng = x_tile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y_tile / n)))
    return math.degrees(lat_rad), lng


def _resolution_and_radius_to_zoom(resolution_m: float, radius_km: float) -> int:
    if resolution_m <= 0.8:
        return 17
    if resolution_m <= 2.5:
        return 16
    if resolution_m <= 6.0:
        return 15
    if resolution_m <= 15.0:
        return 14
    if radius_km <= 0.6:
        return 17
    if radius_km <= 1.5:
        return 16
    if radius_km <= 3.5:
        return 15
    return 14


def _download_wayback_tile(url: str) -> np.ndarray:
    resp = request_with_retry("GET", url, provider="esri_wayback")
    arr = np.frombuffer(resp.content, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ProviderUpstreamError(f"Invalid tile image received from Esri Wayback: {url}", provider="esri_wayback")
    if img.shape[:2] != (256, 256):
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    return img


class EsriWaybackProvider(SatelliteImageryProvider):
    """Esri World Imagery Wayback historical optical imagery provider (2014-present)."""

    provider_id = "esri_wayback"
    provider_name = "Esri World Imagery Wayback"
    supports_cloud_filter = False
    supported_resolutions_m = [0.6, 1.5, 5.0, 10.0]

    def describe(self) -> Dict[str, Any]:
        earliest, latest, count = "2014-02-20", "present", 0
        try:
            releases = get_wayback_releases()
            if releases:
                earliest = releases[0]["date"]
                latest = releases[-1]["date"]
                count = len(releases)
        except Exception:
            pass
        return {
            "id": self.provider_id,
            "name": self.provider_name,
            "resolution": "~0.6m-10m High-Res Optical",
            "authConfigured": True,
            "authMode": "public_wmts",
            "requiredEnvVars": [],
            "supportsCloudFilter": False,
            "supportedResolutionsMeters": self.supported_resolutions_m,
            "capabilities": ["Sub-meter Structural Inspection", "Historical Archive (2014-present)"],
            "coverage": f"Global ({earliest} to {latest})",
            "releasesCount": count,
        }

    def search_scenes(self, query: SatelliteQuery) -> List[Dict[str, Any]]:
        releases = get_wayback_releases()
        s_dt = parse_iso_date(query.start_date)
        e_dt = parse_iso_date(query.end_date)
        t_dt = parse_iso_date(query.requested_date)

        in_range = [r for r in releases if s_dt <= parse_iso_date(r["date"]) <= e_dt]
        candidates = in_range if in_range else releases
        ordered = sorted(candidates, key=lambda r: abs((parse_iso_date(r["date"]) - t_dt).days))[:10]

        return [
            {
                "provider": self.provider_id,
                "sceneId": f"WB-{r['releaseId']}",
                "acquisitionDate": r["date"],
                "acquisitionDatetime": f"{r['date']}T00:00:00Z",
                "cloudCoverPct": None,
                "platform": "esri-wayback-mosaic",
                "gsdMeters": 1.2,
                "bbox": query.bbox,
                "releaseId": r["releaseId"],
                "releaseTitle": r["title"],
                "assetReferences": {"wmtsTemplate": r["tileUrlTemplate"]},
            }
            for r in ordered
        ]

    def _select_release(self, query: SatelliteQuery) -> Dict[str, str]:
        releases = get_wayback_releases()
        if not releases:
            raise SceneNotFoundError("Esri Wayback release catalog is empty.", provider=self.provider_id)

        s_dt = parse_iso_date(query.start_date)
        e_dt = parse_iso_date(query.end_date)
        t_dt = parse_iso_date(query.requested_date)

        in_range = [r for r in releases if s_dt <= parse_iso_date(r["date"]) <= e_dt]
        if in_range:
            on_or_before = [r for r in in_range if parse_iso_date(r["date"]) <= t_dt]
            return on_or_before[-1] if on_or_before else in_range[0]

        on_or_before_all = [r for r in releases if parse_iso_date(r["date"]) <= t_dt]
        if on_or_before_all:
            return on_or_before_all[-1]
        return min(releases, key=lambda r: abs((parse_iso_date(r["date"]) - t_dt).days))

    def fetch_image(self, query: SatelliteQuery) -> Dict[str, Any]:
        z = query.zoom if query.zoom is not None else _resolution_and_radius_to_zoom(query.resolution_m, query.radius_km)
        z = max(12, min(18, int(z)))
        approx_m = round(156543.03 * math.cos(math.radians(query.lat)) / (2 ** z), 2)

        release = self._select_release(query)
        cache_key = f"wb_v2:{query.lat:.4f}:{query.lng:.4f}:{release['releaseId']}:{z}"
        cached = _response_cache.get(cache_key)
        if cached and (time.time() - cached[0]) < IMAGE_CACHE_TTL_S:
            return cached[1]

        x_f, y_f = _latlng_to_fractional_tile(query.lat, query.lng, z)
        cx = int(math.floor(x_f))
        cy = int(math.floor(y_f))
        n_tiles = 2 ** z

        template = release["tileUrlTemplate"]
        coords_list = [(dx, dy, (cx + dx) % n_tiles, cy + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

        canvas = np.zeros((768, 768, 3), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=9) as pool:
            futures = {
                (dx, dy): pool.submit(
                    _download_wayback_tile,
                    template.replace("{level}", str(z)).replace("{row}", str(ty)).replace("{col}", str(tx)),
                )
                for dx, dy, tx, ty in coords_list
            }
            for (dx, dy), fut in futures.items():
                tile_img = fut.result()
                px = (dx + 1) * 256
                py = (dy + 1) * 256
                canvas[py : py + 256, px : px + 256] = tile_img

        center_px_x = int(round((x_f - cx + 1.0) * 256.0))
        center_px_y = int(round((y_f - cy + 1.0) * 256.0))
        left = max(0, min(256, center_px_x - 256))
        top = max(0, min(256, center_px_y - 256))
        crop = canvas[top : top + 512, left : left + 512]

        tile_west = cx - 1.0 + left / 256.0
        tile_east = cx - 1.0 + (left + 512.0) / 256.0
        tile_north = cy - 1.0 + top / 256.0
        tile_south = cy - 1.0 + (top + 512.0) / 256.0
        north_lat, west_lng = _tile_to_latlng(tile_west, tile_north, z)
        south_lat, east_lng = _tile_to_latlng(tile_east, tile_south, z)
        crop_bbox = [round(west_lng, 6), round(south_lat, 6), round(east_lng, 6), round(north_lat, 6)]

        result = build_canonical_image_response(
            provider=self.provider_id,
            provider_name=self.provider_name,
            auth_mode="public_wmts",
            resolution_label=f"~{approx_m}m Optical (Zoom {z})",
            resolution_meters=approx_m,
            scene_id=f"WB-{release['releaseId']}",
            acquisition_date=release["date"],
            acquisition_datetime=f"{release['date']}T00:00:00Z",
            query=query,
            cloud_cover_pct=None,
            platform="esri-wayback-mosaic",
            bbox=crop_bbox,
            width=512,
            height=512,
            image_data_url=encode_bgr_to_data_url(crop, fmt="jpeg"),
            asset_references={
                "centerTile": template.replace("{level}", str(z)).replace("{row}", str(cy)).replace("{col}", str(cx)),
                "wmtsTemplate": template,
            },
            metadata={
                "releaseId": release["releaseId"],
                "releaseTitle": release["title"],
                "zoom": z,
                "note": "Cloud cover filter does not apply to cloud-free Esri Wayback mosaics.",
            },
        )
        _response_cache[cache_key] = (time.time(), result)
        return result


# ---------------------------------------------------------------------------
# Provider Registry (Switch Providers Without Modifying Core Logic)
# ---------------------------------------------------------------------------

class SatelliteProviderRegistry:
    """Central registry enabling runtime provider switching and multi-provider queries."""

    def __init__(self) -> None:
        self._providers: Dict[str, SatelliteImageryProvider] = {}

    def register(self, provider: SatelliteImageryProvider) -> None:
        self._providers[provider.provider_id] = provider

    def get(self, provider_id: str) -> SatelliteImageryProvider:
        key = provider_id.strip().lower()
        if key not in self._providers:
            available = ", ".join(self._providers.keys())
            raise InvalidSatelliteQueryError(
                f"Unsupported satellite provider '{provider_id}'. Available providers: {available}."
            )
        return self._providers[key]

    def list_providers(self) -> List[Dict[str, Any]]:
        return [prov.describe() for prov in self._providers.values()]

    def resolve_selection(self, selector: str) -> List[str]:
        """Resolve 'both', 'all', or comma-separated provider IDs into validated provider IDs."""
        s = selector.strip().lower()
        if s == "both":
            return ["copernicus_cdse", "esri_wayback"]
        if s == "all":
            return list(self._providers.keys())

        selected: List[str] = []
        for token in s.split(","):
            pid = token.strip()
            if not pid:
                continue
            self.get(pid)
            if pid not in selected:
                selected.append(pid)
        if not selected:
            raise InvalidSatelliteQueryError("At least one satellite provider must be selected.")
        return selected


provider_registry = SatelliteProviderRegistry()
provider_registry.register(CopernicusCDSEProvider())
provider_registry.register(EsriWaybackProvider())
provider_registry.register(EarthSearchSentinel2Provider())
