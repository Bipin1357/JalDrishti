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

EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
WAYBACK_CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"

REQUEST_TIMEOUT_S = 20
WAYBACK_CACHE_TTL_S = 3600
IMAGE_CACHE_TTL_S = 1800

_wayback_cache: Dict[str, Any] = {"timestamp": 0.0, "releases": []}
_response_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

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


def _render_ndvi_heatmap(ndvi: np.ndarray, valid_mask: np.ndarray) -> str:
    """Render an NDVI array [-1, 1] into a perceptual vegetation/water heatmap data URL."""
    clipped = np.clip(ndvi, -0.3, 0.85)
    norm = ((clipped + 0.3) / 1.15 * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_YLGN if hasattr(cv2, "COLORMAP_YLGN") else cv2.COLORMAP_VIRIDIS)
    # Highlight water (NDVI < -0.02) in crisp reservoir blue
    water_mask = valid_mask & (ndvi < -0.02)
    colored[water_mask] = [215, 130, 20]  # BGR blue
    colored[~valid_mask] = [30, 41, 59]
    return _encode_bgr_to_data_url(colored, fmt="png")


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
    Fetch a Sentinel-2 L2A satellite image and spectral NDVI/NDWI stats
    for a specific location and target date using Element84 Earth Search STAC.
    """
    _validate_coordinates(lat, lng)
    cache_key = f"s2:{lat:.4f}:{lng:.4f}:{target_date}:{radius_km:.2f}:{max_cloud:.0f}"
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
        ndvi_image_url: Optional[str] = None

        if red_fut and grn_fut and nir_fut:
            red = red_fut.result()[0].astype(np.float32)
            green = grn_fut.result()[0].astype(np.float32)
            nir = nir_fut.result()[0].astype(np.float32)

            valid = (red > 0) | (green > 0) | (nir > 0)
            ndvi_denom = nir + red
            ndvi = np.zeros_like(ndvi_denom, dtype=np.float32)
            np.divide(nir - red, ndvi_denom, out=ndvi, where=valid & (ndvi_denom != 0))

            ndwi_denom = green + nir
            ndwi = np.zeros_like(ndwi_denom, dtype=np.float32)
            np.divide(green - nir, ndwi_denom, out=ndwi, where=valid & (ndwi_denom != 0))

            ndvi_stats = _compute_band_stats(ndvi, valid)
            ndwi_stats = _compute_band_stats(ndwi, valid)
            ndvi_upscaled = cv2.resize(ndvi, (512, 512), interpolation=cv2.INTER_NEAREST)
            valid_upscaled = cv2.resize(valid.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
            ndvi_image_url = _render_ndvi_heatmap(ndvi_upscaled, valid_upscaled)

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
        "ndvi": ndvi_stats,
        "ndwi": ndwi_stats,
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

def _compute_visual_change(before_url: str, after_url: str) -> Dict[str, Any]:
    """Compute pixel-wise visual change metrics and generate an overlay heatmap."""
    img_before = _decode_data_url_to_bgr(before_url)
    img_after = _decode_data_url_to_bgr(after_url)
    if img_before.shape != img_after.shape:
        img_after = cv2.resize(img_after, (img_before.shape[1], img_before.shape[0]))

    gray_before = cv2.cvtColor(img_before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_after = cv2.cvtColor(img_after, cv2.COLOR_BGR2GRAY).astype(np.float32)

    abs_diff = np.abs(gray_after - gray_before)
    mean_diff_pct = float(np.mean(abs_diff) / 255.0 * 100.0)
    significant_mask = abs_diff > 28.0
    changed_area_pct = float(np.mean(significant_mask) * 100.0)

    # Render blended change heatmap over the 'after' image
    norm_diff = np.clip((abs_diff / 120.0) * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm_diff, cv2.COLORMAP_INFERNO)
    blended = cv2.addWeighted(img_after, 0.55, heatmap, 0.45, 0)
    diff_data_url = _encode_bgr_to_data_url(blended, fmt="png")

    return {
        "meanBrightnessDiffPct": round(mean_diff_pct, 2),
        "significantChangeAreaPct": round(changed_area_pct, 2),
        "changeHeatmapDataUrl": diff_data_url,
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
    """Fetch before and after imagery for a single satellite API and compute deltas."""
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

    visual_change = _compute_visual_change(before_img["imageDataUrl"], after_img["imageDataUrl"])

    spectral_delta: Optional[Dict[str, Optional[float]]] = None
    if provider == "sentinel2":
        b_ndvi = before_img.get("ndvi", {}).get("mean")
        a_ndvi = after_img.get("ndvi", {}).get("mean")
        b_ndwi = before_img.get("ndwi", {}).get("mean")
        a_ndwi = after_img.get("ndwi", {}).get("mean")
        spectral_delta = {
            "ndviBefore": b_ndvi,
            "ndviAfter": a_ndvi,
            "ndviChange": round(a_ndvi - b_ndvi, 4) if (a_ndvi is not None and b_ndvi is not None) else None,
            "ndwiBefore": b_ndwi,
            "ndwiAfter": a_ndwi,
            "ndwiChange": round(a_ndwi - b_ndwi, 4) if (a_ndwi is not None and b_ndwi is not None) else None,
        }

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
