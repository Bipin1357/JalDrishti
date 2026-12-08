"""
Multi-Provider Location-Based Satellite Imagery Service for JalDrishti.

Integrates two complementary public satellite imagery APIs for location-based
fetching and before-and-after temporal comparison:

1. Sentinel-2 L2A (Element84 Earth Search STAC + Cloud-Optimized GeoTIFFs)
   - 10m multispectral satellite imagery queried by coordinates and date window.
   - Extracts windowed true-color RGB patches plus local NDVI & NDWI statistics
     and false-color NDVI maps from B03 (green), B04 (red), and B08 (nir) bands.

2. Esri World Imagery Wayback (ArcGIS Historical Satellite Archive)
   - High-resolution (~0.5m-1m) historical optical imagery across 2014-present.
   - Resolves historical releases closest to requested before/after dates and
     stitches centered 512x512 crops around the target coordinates.
"""

from __future__ import annotations

import base64
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

try:
    from app.services.indices import calculate_ndvi, calculate_ndwi
except ImportError:
    from backend.app.services.indices import calculate_ndvi, calculate_ndwi

EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
WAYBACK_CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"

REQUEST_TIMEOUT_S = 20
WAYBACK_CACHE_TTL_S = 3600
IMAGE_CACHE_TTL_S = 1800

_wayback_cache: Dict[str, Any] = {"timestamp": 0.0, "releases": []}
_response_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_spectral_grid_cache: Dict[str, Tuple[float, Dict[str, np.ndarray]]] = {}

# Curated JalDrishti watershed locations for instant local geocoding fallback
KNOWN_WATERSHED_LOCATIONS: List[Dict[str, Any]] = [
    {"name": "Ralegan Siddhi, Ahmednagar, Maharashtra", "lat": 18.9186, "lng": 74.4172},
    {"name": "Hiware Bazar, Ahmednagar, Maharashtra", "lat": 19.0345, "lng": 74.5986},
    {"name": "Kothapally, Ranga Reddy, Telangana", "lat": 17.3667, "lng": 78.1167},
    {"name": "Jasdan, Rajkot, Gujarat", "lat": 22.0325, "lng": 71.2053},
    {"name": "Nagod, Satna, Madhya Pradesh", "lat": 24.5748, "lng": 80.8321},
    {"name": "Dharmavaram, Anantapur, Andhra Pradesh", "lat": 14.4136, "lng": 77.7214},
    {"name": "Shirpur, Dhule, Maharashtra", "lat": 21.3508, "lng": 74.8812},
    {"name": "Laporiya, Jaipur, Rajasthan", "lat": 26.6021, "lng": 75.2981},
    {"name": "Thanagazi (Arvari River), Alwar, Rajasthan", "lat": 27.1856, "lng": 76.2418},
    {"name": "Sukhomajri, Panchkula, Haryana", "lat": 30.7932, "lng": 76.9048},
    {"name": "Almora (Kosi Springshed), Uttarakhand", "lat": 29.5982, "lng": 79.6453},
    {"name": "Kadiri, Anantapur, Andhra Pradesh", "lat": 14.1120, "lng": 78.1560},
]


def _encode_bgr_to_data_url(bgr_img: np.ndarray, fmt: str = "png") -> str:
    """Encode a BGR uint8 OpenCV image into a base64 data URL."""
    ext = ".jpg" if fmt == "jpeg" else ".png"
    mime = "image/jpeg" if fmt == "jpeg" else "image/png"
    params = [cv2.IMWRITE_JPEG_QUALITY, 90] if fmt == "jpeg" else []
    ok, buf = cv2.imencode(ext, bgr_img, params)
    if not ok:
        raise RuntimeError("Failed to encode satellite image buffer.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _decode_data_url_to_bgr(data_url: str) -> np.ndarray:
    """Decode a base64 image data URL back into a BGR uint8 NumPy array."""
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = np.frombuffer(base64.b64decode(payload), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode satellite image buffer.")
    return img


def _compute_bbox_for_radius(lat: float, lng: float, radius_km: float) -> List[float]:
    """Compute [west, south, east, north] WGS84 bounding box around (lat, lng)."""
    d_lat = radius_km / 111.32
    cos_lat = max(0.1, math.cos(math.radians(lat)))
    d_lng = radius_km / (111.32 * cos_lat)
    return [
        round(lng - d_lng, 6),
        round(lat - d_lat, 6),
        round(lng + d_lng, 6),
        round(lat + d_lat, 6),
    ]


def _parse_iso_date(date_str: str) -> datetime:
    """Parse YYYY-MM-DD (or full ISO timestamp) into a naive UTC datetime."""
    cleaned = date_str.strip()[:10]
    return datetime.strptime(cleaned, "%Y-%m-%d")


def _validate_coordinates(lat: float, lng: float) -> None:
    """Validate geographic latitude and longitude bounds."""
    if not (-85.0 <= lat <= 85.0):
        raise ValueError(f"Latitude {lat} must be between -85 and 85.")
    if not (-180.0 <= lng <= 180.0):
        raise ValueError(f"Longitude {lng} must be between -180 and 180.")


def _radius_to_zoom(radius_km: float) -> int:
    """Map desired ground radius (km) to an appropriate web mercator zoom level."""
    if radius_km <= 0.6:
        return 17
    if radius_km <= 1.5:
        return 16
    if radius_km <= 3.5:
        return 15
    if radius_km <= 7.5:
        return 14
    return 13


# ---------------------------------------------------------------------------
# Provider 1: Sentinel-2 L2A via Element84 Earth Search STAC API
# ---------------------------------------------------------------------------

def _search_sentinel2_scene(
    lat: float,
    lng: float,
    target_date: str,
    window_days: int = 45,
    max_cloud: float = 25.0,
) -> Dict[str, Any]:
    """Search Earth Search STAC for the Sentinel-2 L2A scene closest to target_date."""
    target_dt = _parse_iso_date(target_date)

    # Expand search window/cloud tolerance progressively if clear scenes are sparse (e.g. monsoon)
    search_attempts = [
        (window_days, max_cloud),
        (max(window_days, 90), min(max(max_cloud, 45.0), 60.0)),
        (150, 85.0),
    ]

    for days, cloud_limit in search_attempts:
        start_dt = (target_dt - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
        end_dt = (target_dt + timedelta(days=days)).strftime("%Y-%m-%dT23:59:59Z")
        payload = {
            "collections": ["sentinel-2-l2a"],
            "intersects": {"type": "Point", "coordinates": [lng, lat]},
            "datetime": f"{start_dt}/{end_dt}",
            "query": {"eo:cloud_cover": {"lt": cloud_limit}},
            "limit": 15,
        }
        resp = requests.post(EARTH_SEARCH_URL, json=payload, timeout=REQUEST_TIMEOUT_S)
        resp.raise_for_status()
        features = resp.json().get("features", [])
        if features:
            def _score(feat: Dict[str, Any]) -> Tuple[float, float]:
                dt_str = feat["properties"]["datetime"][:10]
                dt_diff = abs((_parse_iso_date(dt_str) - target_dt).days)
                cloud = float(feat["properties"].get("eo:cloud_cover", 100.0))
                return (dt_diff, cloud)

            return min(features, key=_score)

    raise LookupError(
        f"No Sentinel-2 L2A scenes found near ({lat:.4f}, {lng:.4f}) around {target_date}."
    )


def _apply_piecewise_lut(values: np.ndarray, valid_mask: np.ndarray, stops: List[Tuple[float, Tuple[int, int, int]]]) -> np.ndarray:
    """Interpolate scalar index values onto a BGR color ramp defined by sorted (value, BGR) stops."""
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


def _render_ndvi_heatmap(ndvi: np.ndarray, valid_mask: np.ndarray) -> str:
    """Render NDVI [-1, 1] using a soil-to-canopy ramp with water highlighted in blue."""
    stops = [
        (-0.30, (170, 95, 25)),   # Water / shadow (slate blue BGR)
        (-0.02, (195, 130, 40)),  # Water edge
        (0.05, (90, 125, 165)),   # Bare rock / dry soil (warm tan)
        (0.22, (75, 185, 225)),   # Sparse scrub / fallow (amber yellow)
        (0.42, (60, 195, 115)),   # Moderate crop / shrub (lime green)
        (0.75, (45, 125, 20)),    # Dense healthy canopy (emerald green)
    ]
    colored = _apply_piecewise_lut(ndvi, valid_mask, stops)
    return _encode_bgr_to_data_url(colored, fmt="png")


def _render_ndwi_heatmap(ndwi: np.ndarray, valid_mask: np.ndarray) -> str:
    """Render NDWI [-1, 1] highlighting dry soil, moist riparian margins, and open water."""
    stops = [
        (-0.55, (75, 105, 155)),  # Dry barren land (terracotta)
        (-0.20, (145, 160, 165)), # Dry vegetation / soil (muted gray)
        (-0.03, (215, 205, 140)), # Moist soil / wet bank (pale cyan)
        (0.10, (235, 165, 55)),   # Shallow / turbid water (sky blue)
        (0.45, (185, 75, 15)),    # Deep open reservoir (cobalt blue)
    ]
    colored = _apply_piecewise_lut(ndwi, valid_mask, stops)
    return _encode_bgr_to_data_url(colored, fmt="png")


def _render_index_delta_heatmap(delta: np.ndarray, valid_mask: np.ndarray, mode: str) -> str:
    """Render temporal ΔNDVI or ΔNDWI (-0.5..+0.5) as loss (red/orange) vs gain (green/blue)."""
    if mode == "ndvi":
        stops = [
            (-0.40, (45, 45, 215)),   # Severe vegetation loss (red)
            (-0.12, (85, 125, 235)),  # Moderate loss (coral)
            (0.00, (210, 215, 220)),  # Unchanged (light neutral)
            (0.12, (95, 200, 120)),   # Moderate greening
            (0.40, (45, 145, 20)),    # Strong vegetation recovery (emerald)
        ]
    else:
        stops = [
            (-0.40, (35, 105, 220)),  # Water recession / drying (orange-red)
            (-0.12, (110, 170, 235)), # Slight drying
            (0.00, (210, 215, 220)),  # Unchanged
            (0.12, (225, 185, 80)),   # Moisture gain (cyan)
            (0.40, (190, 85, 15)),    # New water impoundment (deep blue)
        ]
    colored = _apply_piecewise_lut(delta, valid_mask, stops)
    return _encode_bgr_to_data_url(colored, fmt="png")


def _compute_cover_breakdown(ndvi: np.ndarray, ndwi: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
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


def _extract_band_reflectance(raw_band: np.ndarray, asset_meta: Dict[str, Any]) -> np.ndarray:
    """Apply STAC raster:bands scale/offset calibration (handles Sentinel-2 PB04+ -0.1 offset)."""
    bands_info = asset_meta.get("raster:bands") or [{}]
    scale = float(bands_info[0].get("scale", 0.0001))
    offset = float(bands_info[0].get("offset", 0.0))
    refl = raw_band.astype(np.float32) * scale + offset
    return np.clip(refl, 0.0, 2.0)


def _compute_band_stats(arr: np.ndarray, valid_mask: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute min/max/mean over valid pixels."""
    vals = arr[valid_mask & np.isfinite(arr)]
    if vals.size == 0:
        return {"min": None, "max": None, "mean": None}
    return {
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
    }


def _read_cog_window(href: str, wgs84_bbox: List[float], bands: List[int], out_size: int) -> np.ndarray:
    """Read a clipped, resampled window from a Cloud-Optimized GeoTIFF over HTTP."""
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.jp2,.JP2",
        GDAL_HTTP_TIMEOUT="15",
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


def fetch_sentinel2_location_image(
    lat: float,
    lng: float,
    target_date: str,
    radius_km: float = 2.5,
    window_days: int = 45,
    max_cloud: float = 25.0,
) -> Dict[str, Any]:
    """
    Fetch a Sentinel-2 L2A satellite image and calibrated spectral NDVI/NDWI maps
    for a specific location and target date using Element84 Earth Search STAC.
    """
    _validate_coordinates(lat, lng)
    cache_key = f"s2_v2:{lat:.4f}:{lng:.4f}:{target_date}:{radius_km:.2f}:{max_cloud:.0f}"
    cached = _response_cache.get(cache_key)
    if cached and (time.time() - cached[0]) < IMAGE_CACHE_TTL_S:
        return cached[1]

    feature = _search_sentinel2_scene(lat, lng, target_date, window_days=window_days, max_cloud=max_cloud)
    props = feature["properties"]
    assets = feature["assets"]
    bbox = _compute_bbox_for_radius(lat, lng, radius_km)

    visual_href = assets.get("visual", {}).get("href")
    red_href = assets.get("red", {}).get("href")
    green_href = assets.get("green", {}).get("href")
    nir_href = assets.get("nir", {}).get("href")

    if not visual_href:
        raise RuntimeError(f"Sentinel-2 scene {feature['id']} lacks a 'visual' asset.")

    with ThreadPoolExecutor(max_workers=4) as pool:
        vis_fut = pool.submit(_read_cog_window, visual_href, bbox, [1, 2, 3], 512)
        red_fut = pool.submit(_read_cog_window, red_href, bbox, [1], 256) if red_href else None
        grn_fut = pool.submit(_read_cog_window, green_href, bbox, [1], 256) if green_href else None
        nir_fut = pool.submit(_read_cog_window, nir_href, bbox, [1], 256) if nir_href else None

        vis_rgb = vis_fut.result()
        rgb_uint8 = np.clip(np.transpose(vis_rgb, (1, 2, 0)), 0, 255).astype(np.uint8)
        bgr_img = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
        image_url = _encode_bgr_to_data_url(bgr_img, fmt="png")

        ndvi_stats: Dict[str, Optional[float]] = {"min": None, "max": None, "mean": None}
        ndwi_stats: Dict[str, Optional[float]] = {"min": None, "max": None, "mean": None}
        cover_breakdown: Optional[Dict[str, float]] = None
        ndvi_image_url: Optional[str] = None
        ndwi_image_url: Optional[str] = None

        if red_fut and grn_fut and nir_fut:
            raw_red = red_fut.result()[0]
            raw_green = grn_fut.result()[0]
            raw_nir = nir_fut.result()[0]
            valid = (raw_red > 0) | (raw_green > 0) | (raw_nir > 0)

            red = _extract_band_reflectance(raw_red, assets.get("red", {}))
            green = _extract_band_reflectance(raw_green, assets.get("green", {}))
            nir = _extract_band_reflectance(raw_nir, assets.get("nir", {}))

            ndvi = np.where(valid, calculate_ndvi(b04=red, b08=nir), 0.0).astype(np.float32)
            ndwi = np.where(valid, calculate_ndwi(b03=green, b08=nir), 0.0).astype(np.float32)

            ndvi_stats = _compute_band_stats(ndvi, valid)
            ndwi_stats = _compute_band_stats(ndwi, valid)
            cover_breakdown = _compute_cover_breakdown(ndvi, ndwi, valid)

            _spectral_grid_cache[cache_key] = (
                time.time(),
                {"ndvi": ndvi, "ndwi": ndwi, "valid": valid},
            )

            ndvi_up = cv2.resize(ndvi, (512, 512), interpolation=cv2.INTER_NEAREST)
            ndwi_up = cv2.resize(ndwi, (512, 512), interpolation=cv2.INTER_NEAREST)
            valid_up = cv2.resize(valid.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
            ndvi_image_url = _render_ndvi_heatmap(ndvi_up, valid_up)
            ndwi_image_url = _render_ndwi_heatmap(ndwi_up, valid_up)

    result = {
        "provider": "sentinel2",
        "providerName": "Sentinel-2 L2A (Element84 Earth Search STAC)",
        "resolution": "10m Multispectral",
        "sceneId": feature["id"],
        "acquisitionDate": props["datetime"][:10],
        "acquisitionDatetime": props["datetime"],
        "requestedDate": target_date,
        "cloudCoverPct": round(float(props.get("eo:cloud_cover", 0.0)), 2),
        "platform": props.get("platform", "sentinel-2"),
        "lat": round(lat, 6),
        "lng": round(lng, 6),
        "radiusKm": radius_km,
        "bbox": bbox,
        "width": 512,
        "height": 512,
        "imageDataUrl": image_url,
        "ndviImageDataUrl": ndvi_image_url,
        "ndwiImageDataUrl": ndwi_image_url,
        "ndvi": ndvi_stats,
        "ndwi": ndwi_stats,
        "coverBreakdown": cover_breakdown,
    }
    _response_cache[cache_key] = (time.time(), result)
    return result


# ---------------------------------------------------------------------------
# Provider 2: Esri World Imagery Wayback Historical Archive API
# ---------------------------------------------------------------------------

def get_wayback_releases() -> List[Dict[str, str]]:
    """Fetch and cache the chronological catalog of Esri World Imagery Wayback releases."""
    now = time.time()
    if _wayback_cache["releases"] and (now - _wayback_cache["timestamp"]) < WAYBACK_CACHE_TTL_S:
        return _wayback_cache["releases"]

    resp = requests.get(WAYBACK_CONFIG_URL, timeout=REQUEST_TIMEOUT_S)
    resp.raise_for_status()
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


def _select_wayback_release(target_date: str) -> Dict[str, str]:
    """Find the Esri Wayback release closest to target_date."""
    releases = get_wayback_releases()
    if not releases:
        raise RuntimeError("Esri Wayback release catalog is empty.")

    target_dt = _parse_iso_date(target_date)
    # Prefer the latest release on or before target_date when available
    on_or_before = [r for r in releases if _parse_iso_date(r["date"]) <= target_dt]
    if on_or_before:
        return on_or_before[-1]
    return min(releases, key=lambda r: abs((_parse_iso_date(r["date"]) - target_dt).days))


def _latlng_to_fractional_tile(lat: float, lng: float, zoom: int) -> Tuple[float, float]:
    """Convert WGS84 lat/lng to fractional Slippy Map tile coordinates."""
    n = float(2 ** zoom)
    x_f = (lng + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y_f = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x_f, y_f


def _tile_to_latlng(x_tile: float, y_tile: float, zoom: int) -> Tuple[float, float]:
    """Convert fractional Slippy Map tile coordinates back to WGS84 (lat, lng)."""
    n = float(2 ** zoom)
    lng = x_tile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y_tile / n)))
    lat = math.degrees(lat_rad)
    return lat, lng


def _download_tile(url: str) -> np.ndarray:
    """Download a 256x256 tile and decode it into a BGR uint8 array."""
    resp = requests.get(url, timeout=REQUEST_TIMEOUT_S)
    resp.raise_for_status()
    arr = np.frombuffer(resp.content, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Invalid tile image received from {url}")
    if img.shape[0] != 256 or img.shape[1] != 256:
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    return img


def fetch_esri_wayback_location_image(
    lat: float,
    lng: float,
    target_date: str,
    radius_km: float = 1.2,
    zoom: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Fetch a 512x512 high-resolution historical satellite crop centered on (lat, lng)
    from Esri World Imagery Wayback for the release closest to target_date.
    """
    _validate_coordinates(lat, lng)
    z = zoom if zoom is not None else _radius_to_zoom(radius_km)
    z = max(12, min(18, int(z)))

    release = _select_wayback_release(target_date)
    cache_key = f"wb:{lat:.4f}:{lng:.4f}:{release['releaseId']}:{z}"
    cached = _response_cache.get(cache_key)
    if cached and (time.time() - cached[0]) < IMAGE_CACHE_TTL_S:
        return cached[1]

    x_f, y_f = _latlng_to_fractional_tile(lat, lng, z)
    cx = int(math.floor(x_f))
    cy = int(math.floor(y_f))
    n_tiles = 2 ** z

    # Fetch 3x3 grid around center tile so a 512x512 crop centered on (x_f, y_f) never clips
    template = release["tileUrlTemplate"]
    coords_list = [
        (dx, dy, (cx + dx) % n_tiles, cy + dy)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    ]

    canvas = np.zeros((768, 768, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=9) as pool:
        futures = {
            (dx, dy): pool.submit(
                _download_tile,
                template.replace("{level}", str(z)).replace("{row}", str(ty)).replace("{col}", str(tx)),
            )
            for dx, dy, tx, ty in coords_list
        }
        for (dx, dy), fut in futures.items():
            tile_img = fut.result()
            px = (dx + 1) * 256
            py = (dy + 1) * 256
            canvas[py : py + 256, px : px + 256] = tile_img

    # Center pixel within the 768x768 stitched grid corresponding to (lat, lng)
    center_px_x = int(round((x_f - cx + 1.0) * 256.0))
    center_px_y = int(round((y_f - cy + 1.0) * 256.0))
    left = max(0, min(256, center_px_x - 256))
    top = max(0, min(256, center_px_y - 256))
    crop = canvas[top : top + 512, left : left + 512]

    # Compute exact geographic bounds of the 512x512 crop
    tile_west = cx - 1.0 + left / 256.0
    tile_east = cx - 1.0 + (left + 512.0) / 256.0
    tile_north = cy - 1.0 + top / 256.0
    tile_south = cy - 1.0 + (top + 512.0) / 256.0
    north_lat, west_lng = _tile_to_latlng(tile_west, tile_north, z)
    south_lat, east_lng = _tile_to_latlng(tile_east, tile_south, z)

    image_url = _encode_bgr_to_data_url(crop, fmt="jpeg")

    result = {
        "provider": "esri_wayback",
        "providerName": "Esri World Imagery Wayback",
        "resolution": f"~0.5m-1.5m Optical (Zoom {z})",
        "releaseId": release["releaseId"],
        "releaseTitle": release["title"],
        "acquisitionDate": release["date"],
        "requestedDate": target_date,
        "lat": round(lat, 6),
        "lng": round(lng, 6),
        "zoom": z,
        "bbox": [round(west_lng, 6), round(south_lat, 6), round(east_lng, 6), round(north_lat, 6)],
        "width": 512,
        "height": 512,
        "imageDataUrl": image_url,
    }
    _response_cache[cache_key] = (time.time(), result)
    return result


# ---------------------------------------------------------------------------
# Before-and-After Comparison & Change Detection
# ---------------------------------------------------------------------------

def _normalize_luminance_lab(bgr_img: np.ndarray) -> np.ndarray:
    """Normalize local illumination via CLAHE on Lab L-channel for seasonal lighting invariance."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_ch)
    return cv2.merge([l_norm, a_ch, b_ch]).astype(np.float32)


def _sobel_gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel edge magnitude to detect structural changes (dams, bunds, channels)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _run_visual_change_detection(before_url: str, after_url: str) -> Dict[str, Any]:
    """
    Perform illumination-normalized, multi-cue satellite image change detection:
      1. Lab color-space difference after CLAHE luminance normalization.
      2. Sobel structural gradient difference for man-made/hydrological boundaries.
      3. Morphological cleanup + contour extraction of top changed hotspot regions.
    """
    img_before = _decode_data_url_to_bgr(before_url)
    img_after = _decode_data_url_to_bgr(after_url)
    if img_before.shape != img_after.shape:
        img_after = cv2.resize(img_after, (img_before.shape[1], img_before.shape[0]))

    h, w = img_before.shape[:2]
    total_pixels = float(h * w)

    # Raw brightness diff (for continuity with existing metric)
    gray_before = cv2.cvtColor(img_before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_after = cv2.cvtColor(img_after, cv2.COLOR_BGR2GRAY).astype(np.float32)
    raw_abs_diff = np.abs(gray_after - gray_before)
    mean_diff_pct = float(np.mean(raw_abs_diff) / 255.0 * 100.0)

    # Normalized Lab delta + structural edge delta
    lab_before = _normalize_luminance_lab(img_before)
    lab_after = _normalize_luminance_lab(img_after)
    l_diff = np.abs(lab_after[:, :, 0] - lab_before[:, :, 0])
    chroma_diff = np.sqrt(
        (lab_after[:, :, 1] - lab_before[:, :, 1]) ** 2
        + (lab_after[:, :, 2] - lab_before[:, :, 2]) ** 2
    )
    lab_change_score = 0.55 * l_diff + 0.45 * chroma_diff

    grad_before = _sobel_gradient_magnitude(gray_before)
    grad_after = _sobel_gradient_magnitude(gray_after)
    grad_diff = np.abs(grad_after - grad_before)
    structural_pct = float(np.mean(grad_diff > 45.0) * 100.0)

    combined_score = 0.75 * lab_change_score + 0.25 * np.clip(grad_diff * 0.35, 0, 120)
    combined_blurred = cv2.GaussianBlur(combined_score, (5, 5), 0)

    # Adaptive + floor threshold to filter seasonal sensor noise
    dynamic_thresh = max(24.0, float(np.mean(combined_blurred) + 0.85 * np.std(combined_blurred)))
    binary_mask = (combined_blurred > dynamic_thresh).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel)

    changed_area_pct = float(np.mean(cleaned_mask > 0) * 100.0)

    # Extract top changed hotspot bounding boxes
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_region_area = max(64.0, total_pixels * 0.004)
    regions: List[Dict[str, Any]] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(cnt))
        if area < min_region_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        region_score = float(np.mean(combined_blurred[y : y + bh, x : x + bw]))
        regions.append({
            "id": len(regions) + 1,
            "xPct": round(x / w * 100.0, 1),
            "yPct": round(y / h * 100.0, 1),
            "widthPct": round(bw / w * 100.0, 1),
            "heightPct": round(bh / h * 100.0, 1),
            "areaPct": round(area / total_pixels * 100.0, 2),
            "intensity": round(min(100.0, region_score / 90.0 * 100.0), 1),
        })
        if len(regions) >= 6:
            break

    # Blended change heatmap
    norm_diff = np.clip((combined_blurred / 95.0) * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm_diff, cv2.COLORMAP_INFERNO)
    blended = cv2.addWeighted(img_after, 0.55, heatmap, 0.45, 0)
    heatmap_url = _encode_bgr_to_data_url(blended, fmt="png")

    # Annotated hotspot detection overlay on After image
    overlay = img_after.copy()
    mask_tint = np.zeros_like(img_after)
    mask_tint[cleaned_mask > 0] = (0, 140, 255)  # Amber-orange highlight in BGR
    overlay = cv2.addWeighted(overlay, 0.78, mask_tint, 0.35, 0)
    for reg in regions:
        rx = int(reg["xPct"] / 100.0 * w)
        ry = int(reg["yPct"] / 100.0 * h)
        rw = int(reg["widthPct"] / 100.0 * w)
        rh = int(reg["heightPct"] / 100.0 * h)
        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (56, 189, 248), 2)
        label = f"#{reg['id']} ({reg['areaPct']}%)"
        cv2.rectangle(overlay, (rx, max(0, ry - 18)), (min(w, rx + 96), ry), (15, 23, 42), -1)
        cv2.putText(overlay, label, (rx + 4, max(13, ry - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (248, 250, 252), 1, cv2.LINE_AA)
    overlay_url = _encode_bgr_to_data_url(overlay, fmt="png")

    if changed_area_pct >= 25.0:
        severity = "Major"
    elif changed_area_pct >= 10.0:
        severity = "Significant"
    elif changed_area_pct >= 3.0:
        severity = "Moderate"
    else:
        severity = "Minimal"

    return {
        "meanBrightnessDiffPct": round(mean_diff_pct, 2),
        "significantChangeAreaPct": round(changed_area_pct, 2),
        "structuralChangePct": round(structural_pct, 2),
        "changeSeverity": severity,
        "detectedRegionsCount": len(regions),
        "detectedRegions": regions,
        "changeHeatmapDataUrl": heatmap_url,
        "changeOverlayDataUrl": overlay_url,
    }


def _compute_spectral_change_analysis(
    lat: float,
    lng: float,
    before_date: str,
    after_date: str,
    radius_km: float,
    max_cloud: float,
    before_img: Dict[str, Any],
    after_img: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute pixel-aligned ΔNDVI and ΔNDWI change rasters, gain/loss fractions, and classification."""
    b_ndvi = before_img.get("ndvi", {}).get("mean")
    a_ndvi = after_img.get("ndvi", {}).get("mean")
    b_ndwi = before_img.get("ndwi", {}).get("mean")
    a_ndwi = after_img.get("ndwi", {}).get("mean")

    ndvi_change = round(a_ndvi - b_ndvi, 4) if (a_ndvi is not None and b_ndvi is not None) else None
    ndwi_change = round(a_ndwi - b_ndwi, 4) if (a_ndwi is not None and b_ndwi is not None) else None

    b_key = f"s2_v2:{lat:.4f}:{lng:.4f}:{before_date}:{radius_km:.2f}:{max_cloud:.0f}"
    a_key = f"s2_v2:{lat:.4f}:{lng:.4f}:{after_date}:{radius_km:.2f}:{max_cloud:.0f}"
    b_grid_entry = _spectral_grid_cache.get(b_key)
    a_grid_entry = _spectral_grid_cache.get(a_key)

    veg_gain_pct: Optional[float] = None
    veg_loss_pct: Optional[float] = None
    water_gain_pct: Optional[float] = None
    water_loss_pct: Optional[float] = None
    ndvi_change_url: Optional[str] = None
    ndwi_change_url: Optional[str] = None

    if b_grid_entry and a_grid_entry:
        bg = b_grid_entry[1]
        ag = a_grid_entry[1]
        common_valid = bg["valid"] & ag["valid"]
        valid_count = int(np.sum(common_valid))

        d_ndvi = (ag["ndvi"] - bg["ndvi"]).astype(np.float32)
        d_ndwi = (ag["ndwi"] - bg["ndwi"]).astype(np.float32)

        if valid_count > 0:
            veg_gain_pct = round(float(np.sum(common_valid & (d_ndvi > 0.10)) / valid_count * 100.0), 2)
            veg_loss_pct = round(float(np.sum(common_valid & (d_ndvi < -0.10)) / valid_count * 100.0), 2)
            water_gain_pct = round(float(np.sum(common_valid & (d_ndwi > 0.10)) / valid_count * 100.0), 2)
            water_loss_pct = round(float(np.sum(common_valid & (d_ndwi < -0.10)) / valid_count * 100.0), 2)

        d_ndvi_up = cv2.resize(d_ndvi, (512, 512), interpolation=cv2.INTER_NEAREST)
        d_ndwi_up = cv2.resize(d_ndwi, (512, 512), interpolation=cv2.INTER_NEAREST)
        valid_up = cv2.resize(common_valid.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
        ndvi_change_url = _render_index_delta_heatmap(d_ndvi_up, valid_up, mode="ndvi")
        ndwi_change_url = _render_index_delta_heatmap(d_ndwi_up, valid_up, mode="ndwi")

    # Classify overall watershed ecological / hydrological trajectory
    if (ndwi_change or 0) >= 0.04 and (ndvi_change or 0) >= 0.04:
        classification = "Water Retention & Vegetation Recovery"
    elif (ndwi_change or 0) >= 0.04:
        classification = "Surface Water Impoundment Gain"
    elif (ndvi_change or 0) >= 0.05:
        classification = "Catchment Vegetation Greening"
    elif (ndwi_change or 0) <= -0.04 and (ndvi_change or 0) <= -0.05:
        classification = "Seasonal Drying & Vegetation Stress"
    elif (ndvi_change or 0) <= -0.05:
        classification = "Vegetation Cover Reduction"
    elif (ndwi_change or 0) <= -0.04:
        classification = "Surface Water Recession"
    else:
        classification = "Stable Watershed Conditions"

    return {
        "ndviBefore": b_ndvi,
        "ndviAfter": a_ndvi,
        "ndviChange": ndvi_change,
        "ndwiBefore": b_ndwi,
        "ndwiAfter": a_ndwi,
        "ndwiChange": ndwi_change,
        "vegetationGainPct": veg_gain_pct,
        "vegetationLossPct": veg_loss_pct,
        "waterGainPct": water_gain_pct,
        "waterLossPct": water_loss_pct,
        "ndviChangeImageDataUrl": ndvi_change_url,
        "ndwiChangeImageDataUrl": ndwi_change_url,
        "changeClassification": classification,
    }


def _compare_single_provider(
    provider: str,
    lat: float,
    lng: float,
    before_date: str,
    after_date: str,
    radius_km: float,
    zoom: Optional[int],
    max_cloud: float,
) -> Dict[str, Any]:
    """Fetch before and after imagery for a single satellite API and run change detection."""
    fetcher = (
        (lambda dt: fetch_sentinel2_location_image(lat, lng, dt, radius_km=radius_km, max_cloud=max_cloud))
        if provider == "sentinel2"
        else (lambda dt: fetch_esri_wayback_location_image(lat, lng, dt, radius_km=radius_km, zoom=zoom))
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        before_fut = pool.submit(fetcher, before_date)
        after_fut = pool.submit(fetcher, after_date)
        before_img = before_fut.result()
        after_img = after_fut.result()

    visual_change = _run_visual_change_detection(before_img["imageDataUrl"], after_img["imageDataUrl"])

    spectral_delta: Optional[Dict[str, Any]] = None
    if provider == "sentinel2":
        spectral_delta = _compute_spectral_change_analysis(
            lat, lng, before_date, after_date, radius_km, max_cloud, before_img, after_img
        )

    return {
        "provider": provider,
        "providerName": before_img["providerName"],
        "resolution": before_img["resolution"],
        "before": before_img,
        "after": after_img,
        "comparison": {
            **visual_change,
            "sameSnapshot": (
                before_img.get("sceneId") == after_img.get("sceneId")
                if provider == "sentinel2"
                else before_img.get("releaseId") == after_img.get("releaseId")
            ),
            "spectralDelta": spectral_delta,
        },
    }


def compare_satellite_imagery(
    lat: float,
    lng: float,
    before_date: str,
    after_date: str,
    provider: str = "both",
    radius_km: float = 2.0,
    zoom: Optional[int] = None,
    max_cloud: float = 25.0,
) -> Dict[str, Any]:
    """
    Compare before-and-after satellite imagery at (lat, lng) across one or both
    integrated satellite APIs ('sentinel2', 'esri_wayback', or 'both').
    """
    _validate_coordinates(lat, lng)
    _parse_iso_date(before_date)
    _parse_iso_date(after_date)

    selected = ["sentinel2", "esri_wayback"] if provider == "both" else [provider]
    for p in selected:
        if p not in ("sentinel2", "esri_wayback"):
            raise ValueError(f"Unsupported satellite provider '{p}'. Use 'sentinel2', 'esri_wayback', or 'both'.")

    results: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        future_map = {
            p: pool.submit(_compare_single_provider, p, lat, lng, before_date, after_date, radius_km, zoom, max_cloud)
            for p in selected
        }
        for p, fut in future_map.items():
            try:
                results[p] = fut.result()
            except Exception as exc:
                errors[p] = str(exc)

    if not results:
        combined_err = "; ".join(f"{k}: {v}" for k, v in errors.items())
        raise RuntimeError(f"All satellite providers failed: {combined_err}")

    return {
        "lat": round(lat, 6),
        "lng": round(lng, 6),
        "beforeDate": before_date,
        "afterDate": after_date,
        "radiusKm": radius_km,
        "providers": results,
        "errors": errors or None,
    }


def geocode_location(query: str) -> List[Dict[str, Any]]:
    """
    Resolve a village/watershed/place name to geographic coordinates.
    Checks local curated Indian watershed sites first, then queries OpenStreetMap Nominatim.
    """
    q = query.strip()
    if not q:
        return []

    q_lower = q.lower()
    local_matches = [
        {**loc, "source": "JalDrishti Watershed Registry"}
        for loc in KNOWN_WATERSHED_LOCATIONS
        if q_lower in loc["name"].lower()
    ]

    remote_matches: List[Dict[str, Any]] = []
    try:
        resp = requests.get(
            NOMINATIM_SEARCH_URL,
            params={"q": q, "format": "json", "limit": 5},
            headers={"User-Agent": "JalDrishti-Watershed-Monitor/1.1"},
            timeout=8,
        )
        if resp.ok:
            for item in resp.json():
                remote_matches.append({
                    "name": item.get("display_name", q),
                    "lat": round(float(item["lat"]), 6),
                    "lng": round(float(item["lon"]), 6),
                    "source": "OpenStreetMap Nominatim",
                })
    except Exception:
        pass

    return (local_matches + remote_matches)[:6]
