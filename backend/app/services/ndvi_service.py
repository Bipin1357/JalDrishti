"""
Scientific Sentinel-2 NDVI Calculation, Raster Alignment & Georeferenced Visualization Service.

Implements strict spectral NDVI from Sentinel-2 Level-2A bands B08 (NIR) and B04 (Red):
    NDVI = (B08 - B04) / (B08 + B04)

Guarantees:
- Never calculates NDVI from RGB imagery or fabricates NDVI scores.
- Verifies CRS, affine transform, and resolution compatibility between B08 and B04,
  reprojecting onto a common grid when needed.
- Safely handles nodata values, zero denominators, and invalid reflectances, clamping
  valid pixels to [-1.0, 1.0] and preserving NaN on masked pixels.
- Produces georeferenced float32 GeoTIFF rasters plus transparent RGBA vegetation maps.
"""

from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import Affine, array_bounds, from_bounds as transform_from_bounds
from rasterio.warp import reproject, transform_bounds

try:
    from app.services.indices import calculate_ndvi
    from app.services.satellite_providers import (
        CopernicusCDSEProvider,
        EarthSearchSentinel2Provider,
        IMAGE_CACHE_TTL_S,
        InvalidSatelliteQueryError,
        SatelliteProviderError,
        SatelliteQuery,
        SceneNotFoundError,
        _extract_band_reflectance,
        build_satellite_query,
        provider_registry,
    )
except ImportError:
    from backend.app.services.indices import calculate_ndvi
    from backend.app.services.satellite_providers import (
        CopernicusCDSEProvider,
        EarthSearchSentinel2Provider,
        IMAGE_CACHE_TTL_S,
        InvalidSatelliteQueryError,
        SatelliteProviderError,
        SatelliteQuery,
        SceneNotFoundError,
        _extract_band_reflectance,
        build_satellite_query,
        provider_registry,
    )


class MissingBandDataError(SatelliteProviderError):
    """Raised when required Sentinel-2 spectral bands (B04 Red / B08 NIR) are unavailable."""

    http_status = 422

    def __init__(
        self,
        message: str,
        *,
        provider: str = "sentinel2",
        missing_bands: Optional[List[str]] = None,
    ):
        super().__init__(message, provider=provider)
        self.missing_bands = missing_bands or ["B04", "B08"]


NDVI_LEGEND_CLASSES: List[Dict[str, Any]] = [
    {
        "key": "water_non_veg",
        "label": "Water / Non-Vegetated",
        "rangeLabel": "< 0.00",
        "min": -1.0,
        "max": 0.0,
        "color": "#195faa",
    },
    {
        "key": "barren_soil",
        "label": "Barren Soil / Exposed Rock",
        "rangeLabel": "0.00 – 0.15",
        "min": 0.0,
        "max": 0.15,
        "color": "#b4825a",
    },
    {
        "key": "sparse_veg",
        "label": "Sparse Scrub / Dry Grass",
        "rangeLabel": "0.15 – 0.30",
        "min": 0.15,
        "max": 0.30,
        "color": "#eab308",
    },
    {
        "key": "moderate_veg",
        "label": "Moderate Vegetation / Crop",
        "rangeLabel": "0.30 – 0.55",
        "min": 0.30,
        "max": 0.55,
        "color": "#4ade80",
    },
    {
        "key": "dense_canopy",
        "label": "Dense Canopy / Healthy Buffer",
        "rangeLabel": "0.55 – 1.00",
        "min": 0.55,
        "max": 1.0,
        "color": "#147d2d",
    },
]

# Scientific NDVI ramp stops in BGR order aligned with NDVI_LEGEND_CLASSES
NDVI_BGR_STOPS: List[Tuple[float, Tuple[int, int, int]]] = [
    (-0.40, (170, 95, 25)),   # Deep water (#195faa)
    (-0.02, (195, 130, 40)),  # Shallow water / wet shadow
    (0.05, (90, 130, 180)),   # Barren soil / rock (#b4825a)
    (0.22, (8, 179, 234)),    # Sparse scrub / dry grass (#eab308)
    (0.42, (128, 222, 74)),   # Moderate vegetation (#4ade80)
    (0.75, (45, 125, 20)),    # Dense canopy (#147d2d)
]

_ndvi_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_geotiff_cache: Dict[str, Tuple[float, bytes]] = {}


def _resolution_from_transform(transform: Affine) -> float:
    return float(max(abs(transform.a), abs(transform.e)))


def align_spectral_bands(
    b04_arr: np.ndarray,
    b04_transform: Affine,
    b04_crs: Any,
    b08_arr: np.ndarray,
    b08_transform: Affine,
    b08_crs: Any,
    *,
    b04_nodata: Optional[float] = None,
    b08_nodata: Optional[float] = None,
    max_resolution_ratio: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Spatially align Sentinel-2 B08 (NIR) and B04 (Red) arrays and check compatible resolution.

    If B04 and B08 differ in CRS, affine transform, or shape (while within `max_resolution_ratio`),
    B08 is bilinearly reprojected onto B04's georeferenced grid while preserving nodata masks.
    Returns (aligned_b04, aligned_b08, nodata_mask, alignment_metadata).
    """
    if b04_crs is None or b08_crs is None:
        raise ValueError("Missing CRS metadata for Sentinel-2 B04/B08 spatial alignment.")
    if b04_transform is None or b08_transform is None:
        raise ValueError("Missing affine transform metadata for Sentinel-2 B04/B08 alignment.")

    red = np.asarray(b04_arr, dtype=np.float32).copy()
    nir = np.asarray(b08_arr, dtype=np.float32).copy()

    if b04_nodata is not None:
        if np.isnan(b04_nodata):
            red[np.isnan(red)] = np.nan
        else:
            red[red == float(b04_nodata)] = np.nan
    if b08_nodata is not None:
        if np.isnan(b08_nodata):
            nir[np.isnan(nir)] = np.nan
        else:
            nir[nir == float(b08_nodata)] = np.nan

    res_b04 = _resolution_from_transform(b04_transform)
    res_b08 = _resolution_from_transform(b08_transform)
    if res_b04 <= 0 or res_b08 <= 0:
        raise ValueError("Invalid non-positive spatial resolution in band transform.")

    crs_b04 = CRS.from_user_input(b04_crs)
    crs_b08 = CRS.from_user_input(b08_crs)

    # Compare physical resolution ratio even across degree vs meter CRSs via bounds check
    if crs_b04 == crs_b08:
        res_ratio = max(res_b04 / res_b08, res_b08 / res_b04)
        if res_ratio > max_resolution_ratio:
            raise ValueError(
                f"Incompatible spatial resolution between B04 ({res_b04:.3f}) and B08 ({res_b08:.3f}); "
                f"ratio {res_ratio:.2f}x exceeds {max_resolution_ratio:.1f}x limit."
            )

    reprojected = False
    if red.shape != nir.shape or crs_b04 != crs_b08 or b04_transform != b08_transform:
        aligned_nir = np.full(red.shape, np.nan, dtype=np.float32)
        reproject(
            source=nir,
            destination=aligned_nir,
            src_transform=b08_transform,
            src_crs=crs_b08,
            src_nodata=np.nan,
            dst_transform=b04_transform,
            dst_crs=crs_b04,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        nir = aligned_nir
        reprojected = True

    nodata_mask = (~np.isfinite(red)) | (~np.isfinite(nir))
    alignment_info = {
        "crs": crs_b04.to_string(),
        "width": int(red.shape[1]),
        "height": int(red.shape[0]),
        "transform": list(b04_transform)[:6],
        "reprojected": reprojected,
        "b04PixelSize": round(res_b04, 6),
        "b08PixelSize": round(res_b08, 6),
    }
    return red, nir, nodata_mask, alignment_info


def render_ndvi_rgba_data_url(ndvi: np.ndarray) -> str:
    """
    Render NDVI [-1, 1] as a georeference-ready transparent RGBA PNG data URL.
    Masked / NaN pixels become fully transparent (alpha=0) so map overlays remain crisp.
    """
    h, w = ndvi.shape
    valid_mask = np.isfinite(ndvi)
    clipped = np.clip(np.where(valid_mask, ndvi, 0.0), NDVI_BGR_STOPS[0][0], NDVI_BGR_STOPS[-1][0])

    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    b_out = np.zeros((h, w), dtype=np.float32)
    g_out = np.zeros((h, w), dtype=np.float32)
    r_out = np.zeros((h, w), dtype=np.float32)

    for (v0, c0), (v1, c1) in zip(NDVI_BGR_STOPS[:-1], NDVI_BGR_STOPS[1:]):
        mask = valid_mask & (clipped >= v0) & (clipped <= v1)
        if not np.any(mask):
            continue
        t = (clipped[mask] - v0) / max(1e-6, v1 - v0)
        b_out[mask] = c0[0] + t * (c1[0] - c0[0])
        g_out[mask] = c0[1] + t * (c1[1] - c0[1])
        r_out[mask] = c0[2] + t * (c1[2] - c0[2])

    bgra[valid_mask, 0] = np.clip(b_out[valid_mask], 0, 255).astype(np.uint8)
    bgra[valid_mask, 1] = np.clip(g_out[valid_mask], 0, 255).astype(np.uint8)
    bgra[valid_mask, 2] = np.clip(r_out[valid_mask], 0, 255).astype(np.uint8)
    bgra[valid_mask, 3] = 232

    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("Failed to encode NDVI PNG visualization.")
    return f"data:image/png;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def export_ndvi_geotiff_bytes(
    ndvi: np.ndarray,
    transform: Affine,
    crs: Any,
    *,
    nodata: float = -9999.0,
) -> bytes:
    """Serialize an NDVI float32 raster as a georeferenced Cloud-friendly GeoTIFF."""
    arr = np.asarray(ndvi, dtype=np.float32)
    out = np.where(np.isfinite(arr), arr, np.float32(nodata)).astype(np.float32)
    height, width = out.shape
    crs_obj = CRS.from_user_input(crs)

    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float32",
            crs=crs_obj,
            transform=transform,
            nodata=float(nodata),
            compress="deflate",
        ) as dst:
            dst.write(out, 1)
            dst.set_band_description(1, "Sentinel-2 NDVI (B08 - B04) / (B08 + B04)")
        return memfile.read()


def compute_ndvi_statistics_and_density(ndvi: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, float], str]:
    """Compute statistical summary, vegetation density breakdown, and catchment health classification."""
    total_pixels = int(ndvi.size)
    valid_mask = np.isfinite(ndvi)
    valid_vals = ndvi[valid_mask]
    valid_count = int(valid_vals.size)

    if valid_count == 0:
        stats = {
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "validPixels": 0,
            "totalPixels": total_pixels,
            "validPixelPct": 0.0,
            "nodataPixelPct": 100.0 if total_pixels > 0 else 0.0,
        }
        density = {item["key"]: 0.0 for item in NDVI_LEGEND_CLASSES}
        return stats, density, "Insufficient Valid Pixels (Masked / Cloudy)"

    mean_val = float(np.mean(valid_vals))
    stats = {
        "min": round(float(np.min(valid_vals)), 4),
        "max": round(float(np.max(valid_vals)), 4),
        "mean": round(mean_val, 4),
        "median": round(float(np.median(valid_vals)), 4),
        "std": round(float(np.std(valid_vals)), 4),
        "validPixels": valid_count,
        "totalPixels": total_pixels,
        "validPixelPct": round(valid_count / max(1, total_pixels) * 100.0, 2),
        "nodataPixelPct": round((total_pixels - valid_count) / max(1, total_pixels) * 100.0, 2),
    }

    water = valid_vals < 0.0
    barren = (valid_vals >= 0.0) & (valid_vals < 0.15)
    sparse = (valid_vals >= 0.15) & (valid_vals < 0.30)
    moderate = (valid_vals >= 0.30) & (valid_vals < 0.55)
    dense = valid_vals >= 0.55

    density = {
        "water_non_veg": round(float(np.sum(water) / valid_count * 100.0), 2),
        "barren_soil": round(float(np.sum(barren) / valid_count * 100.0), 2),
        "sparse_veg": round(float(np.sum(sparse) / valid_count * 100.0), 2),
        "moderate_veg": round(float(np.sum(moderate) / valid_count * 100.0), 2),
        "dense_canopy": round(float(np.sum(dense) / valid_count * 100.0), 2),
    }

    if mean_val >= 0.55:
        health = "Dense Canopy / High Vegetation Health"
    elif mean_val >= 0.30:
        health = "Moderate Vegetation Buffer"
    elif mean_val >= 0.15:
        health = "Sparse Scrub / Runoff-Sensitive Cover"
    elif mean_val >= 0.0:
        health = "Barren Soil / Exposed Catchment"
    else:
        health = "Surface Water / Non-Vegetated Zone"

    return stats, density, health


def compute_georeferenced_ndvi_from_bands(
    b04_arr: np.ndarray,
    b04_transform: Affine,
    b04_crs: Any,
    b08_arr: np.ndarray,
    b08_transform: Affine,
    b08_crs: Any,
    *,
    b04_nodata: Optional[float] = None,
    b08_nodata: Optional[float] = None,
    reproject_to_wgs84: bool = False,
) -> Dict[str, Any]:
    """
    Align B04 & B08 spectral bands, compute NDVI = (B08 - B04)/(B08 + B04),
    and produce a georeferenced NDVI raster, GeoTIFF bytes, RGBA heatmap, and stats.
    """
    aligned_b04, aligned_b08, nodata_mask, alignment_info = align_spectral_bands(
        b04_arr,
        b04_transform,
        b04_crs,
        b08_arr,
        b08_transform,
        b08_crs,
        b04_nodata=b04_nodata,
        b08_nodata=b08_nodata,
    )

    ndvi = calculate_ndvi(
        b04=aligned_b04,
        b08=aligned_b08,
        nodata_mask=nodata_mask,
        clamp_range=(-1.0, 1.0),
        fill_value=float("nan"),
    )

    out_transform = b04_transform
    out_crs = CRS.from_user_input(b04_crs)

    if reproject_to_wgs84 and out_crs != CRS.from_epsg(4326):
        h, w = ndvi.shape
        raw_bounds = array_bounds(h, w, out_transform)
        wgs_bounds = transform_bounds(out_crs, "EPSG:4326", *raw_bounds)
        dst_transform = transform_from_bounds(*wgs_bounds, w, h)
        ndvi_wgs = np.full((h, w), np.nan, dtype=np.float32)
        reproject(
            source=ndvi,
            destination=ndvi_wgs,
            src_transform=out_transform,
            src_crs=out_crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        valid_wgs = np.isfinite(ndvi_wgs)
        ndvi_wgs[valid_wgs] = np.clip(ndvi_wgs[valid_wgs], -1.0, 1.0)
        ndvi = ndvi_wgs
        out_transform = dst_transform
        out_crs = CRS.from_epsg(4326)
        alignment_info["reprojected"] = True

    h, w = ndvi.shape
    native_bounds = array_bounds(h, w, out_transform)
    if out_crs == CRS.from_epsg(4326):
        wgs84_bbox = [round(float(v), 6) for v in native_bounds]
    else:
        wgs84_bbox = [round(float(v), 6) for v in transform_bounds(out_crs, "EPSG:4326", *native_bounds)]

    stats, density, health = compute_ndvi_statistics_and_density(ndvi)
    geotiff_bytes = export_ndvi_geotiff_bytes(ndvi, out_transform, out_crs)

    upscaled = cv2.resize(ndvi, (512, 512), interpolation=cv2.INTER_NEAREST)
    ndvi_png_url = render_ndvi_rgba_data_url(upscaled)

    return {
        "ndviArray": ndvi,
        "stats": stats,
        "vegetationDensity": density,
        "catchmentHealth": health,
        "ndviImageDataUrl": ndvi_png_url,
        "geotiffBytes": geotiff_bytes,
        "georeference": {
            "crs": out_crs.to_string(),
            "bbox": wgs84_bbox,
            "leafletBounds": [
                [wgs84_bbox[1], wgs84_bbox[0]],
                [wgs84_bbox[3], wgs84_bbox[2]],
            ],
            "transform": list(out_transform)[:6],
            "width": int(w),
            "height": int(h),
            "nodata": -9999.0,
        },
        "alignment": alignment_info,
    }


def _read_cog_band_georeferenced(href: str, wgs84_bbox: List[float], out_size: int) -> Tuple[np.ndarray, Affine, CRS, Optional[float]]:
    """Read a clipped window from a single-band COG along with its georeferenced grid."""
    import rasterio

    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.jp2,.JP2",
        GDAL_HTTP_TIMEOUT="25",
    ):
        with rasterio.open(href) as src:
            proj_bounds = transform_bounds("EPSG:4326", src.crs, *wgs84_bbox)
            from rasterio.windows import from_bounds as window_from_bounds

            win = window_from_bounds(*proj_bounds, transform=src.transform)
            data = src.read(
                1,
                window=win,
                out_shape=(out_size, out_size),
                boundless=True,
                fill_value=src.nodata if src.nodata is not None else 0,
                resampling=Resampling.bilinear,
            )
            dst_transform = transform_from_bounds(*proj_bounds, out_size, out_size)
            return data, dst_transform, src.crs, src.nodata


def _extract_sentinel2_scene_ndvi(
    query: SatelliteQuery,
    provider_id: str = "sentinel2",
) -> Tuple[Dict[str, Any], bytes, np.ndarray]:
    """
    Fetch genuine Sentinel-2 B04 (Red) & B08 (NIR) spectral bands for `query` and compute
    a georeferenced NDVI product. Never uses RGB approximations.
    """
    pid = (provider_id or "sentinel2").strip().lower()
    if pid == "esri_wayback":
        raise MissingBandDataError(
            "Esri World Imagery Wayback provides 3-band RGB optical mosaics only and does not include "
            "Sentinel-2 B08 (NIR) or B04 (Red) bands. Switch to 'sentinel2' or authenticated 'copernicus_cdse'.",
            provider=pid,
            missing_bands=["B04", "B08"],
        )

    eff_res = 10.0 if query.resolution_m <= 15 else (20.0 if query.resolution_m <= 40 else 60.0)
    band_size = 256 if eff_res <= 20 else 128

    if pid == "copernicus_cdse":
        cdse = provider_registry.get("copernicus_cdse")
        assert isinstance(cdse, CopernicusCDSEProvider)
        if not cdse.is_authenticated_configured():
            raise MissingBandDataError(
                "Copernicus CDSE unauthenticated mode only exposes RGB quicklooks and cannot read B08 (NIR) / B04 (Red) bands. "
                "Configure CDSE_CLIENT_ID & CDSE_CLIENT_SECRET or select 'sentinel2' (Element84 L2A COGs) for genuine NDVI.",
                provider=pid,
                missing_bands=["B04", "B08"],
            )
        cdse_res = cdse.fetch_image(query)
        # Re-read Process API aligned grid directly via _ndvi_geotiff helper or re-fetch if needed:
        # Delegate to Copernicus OAuth Process API TIFF if credentials are present
        features = cdse._search_stac_raw(query, limit=6)
        best_scene = features[0] if features else None
        west, south, east, north = query.bbox
        transform = transform_from_bounds(west, south, east, north, 256, 256)
        # Fetch raw bands from Process API directly for lossless B04/B08 alignment
        import math
        import os
        try:
            from app.services.satellite_providers import CDSE_DEFAULT_PROCESS_URL, _CDSE_EVALSCRIPT, request_with_retry
        except ImportError:
            from backend.app.services.satellite_providers import CDSE_DEFAULT_PROCESS_URL, _CDSE_EVALSCRIPT, request_with_retry

        process_url = os.getenv("CDSE_PROCESS_URL", CDSE_DEFAULT_PROCESS_URL).strip() or CDSE_DEFAULT_PROCESS_URL
        width_m = max(100.0, (east - west) * 111320.0 * max(0.1, math.cos(math.radians(query.lat))))
        height_m = max(100.0, (north - south) * 111320.0)
        req_w = int(max(64, min(512, round(width_m / eff_res))))
        req_h = int(max(64, min(512, round(height_m / eff_res))))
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
        token = cdse._get_access_token()
        resp = request_with_retry(
            "POST",
            process_url,
            provider=pid,
            json=body,
            headers={"Authorization": f"Bearer {token}", "Accept": "image/tiff"},
        )
        with MemoryFile(resp.content) as memfile:
            with memfile.open() as src:
                arr = src.read()
                src_transform = src.transform
                src_crs = src.crs or "EPSG:4326"
        red = np.clip(arr[2], 0.0, 2.0).astype(np.float32)
        nir = np.clip(arr[3], 0.0, 2.0).astype(np.float32)
        mask_invalid = arr[4] <= 0
        red[mask_invalid] = np.nan
        nir[mask_invalid] = np.nan

        ndvi_prod = compute_georeferenced_ndvi_from_bands(
            red, src_transform, src_crs, nir, src_transform, src_crs, reproject_to_wgs84=True
        )
        acq_date = cdse_res["acquisitionDate"]
        payload = {
            "provider": pid,
            "providerName": cdse.provider_name,
            "sceneId": best_scene["id"] if best_scene else cdse_res["sceneId"],
            "acquisitionDate": acq_date,
            "acquisitionDatetime": cdse_res["acquisitionDatetime"],
            "cloudCoverPct": cdse_res["cloudCoverPct"],
            "lat": query.lat,
            "lng": query.lng,
            "resolutionMeters": eff_res,
            "formula": "NDVI = (B08 - B04) / (B08 + B04)",
            "bandProvenance": {
                "redBand": "B04 (10m)",
                "nirBand": "B08 (10m)",
                "sourceMode": "oauth_process_api",
                "missingBands": [],
            },
            "ndvi": ndvi_prod["stats"],
            "vegetationDensity": ndvi_prod["vegetationDensity"],
            "catchmentHealth": ndvi_prod["catchmentHealth"],
            "legend": NDVI_LEGEND_CLASSES,
            "georeference": ndvi_prod["georeference"],
            "alignment": ndvi_prod["alignment"],
            "ndviImageDataUrl": ndvi_prod["ndviImageDataUrl"],
            "trueColorImageDataUrl": cdse_res["imageDataUrl"],
            "assetReferences": cdse_res["assetReferences"],
        }
        return payload, ndvi_prod["geotiffBytes"], ndvi_prod["ndviArray"]

    # Default / Primary Open Spectral Source: Element84 Sentinel-2 L2A STAC COGs
    s2 = provider_registry.get("sentinel2")
    assert isinstance(s2, EarthSearchSentinel2Provider)
    features = s2._search_raw(query, limit=15)
    if not features:
        raise SceneNotFoundError(
            f"No Sentinel-2 L2A spectral scenes found at ({query.lat:.4f}, {query.lng:.4f}) "
            f"between {query.start_date} and {query.end_date} with cloud cover <= {query.max_cloud}%.",
            provider=s2.provider_id,
        )

    feat = features[0]
    props = feat["properties"]
    assets = feat["assets"]

    red_asset = assets.get("red")
    nir_asset = assets.get("nir")
    missing = []
    if not red_asset or not red_asset.get("href"):
        missing.append("B04 (red)")
    if not nir_asset or not nir_asset.get("href"):
        missing.append("B08 (nir)")
    if missing:
        raise MissingBandDataError(
            f"Sentinel-2 scene '{feat['id']}' is missing required spectral band assets: {', '.join(missing)}. "
            "NDVI cannot be computed without genuine B04 and B08 bands.",
            provider=s2.provider_id,
            missing_bands=missing,
        )

    visual_asset = assets.get("visual")

    with ThreadPoolExecutor(max_workers=3) as pool:
        red_fut = pool.submit(_read_cog_band_georeferenced, red_asset["href"], query.bbox, band_size)
        nir_fut = pool.submit(_read_cog_band_georeferenced, nir_asset["href"], query.bbox, band_size)
        vis_fut = (
            pool.submit(_read_cog_band_georeferenced, visual_asset["href"], query.bbox, 256)
            if visual_asset and visual_asset.get("href")
            else None
        )
        raw_red, red_tf, red_crs, red_nd = red_fut.result()
        raw_nir, nir_tf, nir_crs, nir_nd = nir_fut.result()

        # Also fetch RGB preview if available (display only — never used in NDVI math)
        true_color_url: Optional[str] = None
        if vis_fut is not None:
            try:
                from backend.app.services.satellite_providers import _read_cog_window, encode_bgr_to_data_url
            except ImportError:
                from app.services.satellite_providers import _read_cog_window, encode_bgr_to_data_url
            try:
                vis_rgb = _read_cog_window(visual_asset["href"], query.bbox, [1, 2, 3], 512)
                rgb_u8 = np.clip(np.transpose(vis_rgb, (1, 2, 0)), 0, 255).astype(np.uint8)
                true_color_url = encode_bgr_to_data_url(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), fmt="png")
            except Exception:
                true_color_url = None

    red_invalid = (raw_red <= 0) | (~np.isfinite(raw_red))
    if red_nd is not None and not np.isnan(red_nd):
        red_invalid |= raw_red == red_nd
    nir_invalid = (raw_nir <= 0) | (~np.isfinite(raw_nir))
    if nir_nd is not None and not np.isnan(nir_nd):
        nir_invalid |= raw_nir == nir_nd

    red_refl = _extract_band_reflectance(raw_red, red_asset)
    nir_refl = _extract_band_reflectance(raw_nir, nir_asset)
    red_refl[red_invalid] = np.nan
    nir_refl[nir_invalid] = np.nan

    ndvi_prod = compute_georeferenced_ndvi_from_bands(
        red_refl,
        red_tf,
        red_crs,
        nir_refl,
        nir_tf,
        nir_crs,
        b04_nodata=np.nan,
        b08_nodata=np.nan,
        reproject_to_wgs84=True,
    )

    acq_dt = props.get("datetime", "")
    acq_date = acq_dt[:10]
    cloud = round(float(props.get("eo:cloud_cover", 0.0)), 2)

    payload = {
        "provider": s2.provider_id,
        "providerName": s2.provider_name,
        "sceneId": feat["id"],
        "acquisitionDate": acq_date,
        "acquisitionDatetime": acq_dt,
        "cloudCoverPct": cloud,
        "lat": query.lat,
        "lng": query.lng,
        "resolutionMeters": eff_res,
        "formula": "NDVI = (B08 - B04) / (B08 + B04)",
        "bandProvenance": {
            "redBand": "B04 (10m Sentinel-2 Red)",
            "nirBand": "B08 (10m Sentinel-2 NIR)",
            "sourceMode": "public_stac_cog",
            "missingBands": [],
        },
        "ndvi": ndvi_prod["stats"],
        "vegetationDensity": ndvi_prod["vegetationDensity"],
        "catchmentHealth": ndvi_prod["catchmentHealth"],
        "legend": NDVI_LEGEND_CLASSES,
        "georeference": ndvi_prod["georeference"],
        "alignment": ndvi_prod["alignment"],
        "ndviImageDataUrl": ndvi_prod["ndviImageDataUrl"],
        "trueColorImageDataUrl": true_color_url,
        "assetReferences": s2._extract_asset_refs(feat),
    }
    return payload, ndvi_prod["geotiffBytes"], ndvi_prod["ndviArray"]


def _cache_key_for_ndvi(query: SatelliteQuery, provider_id: str) -> str:
    return (
        f"ndvi:{provider_id}:{query.lat:.4f}:{query.lng:.4f}:"
        f"{query.bbox[0]:.4f},{query.bbox[1]:.4f},{query.bbox[2]:.4f},{query.bbox[3]:.4f}:"
        f"{query.start_date}:{query.end_date}:{query.max_cloud:.0f}:{query.resolution_m:.0f}"
    )


def analyze_location_ndvi(
    *,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    bbox: Optional[Union[str, Sequence[float]]] = None,
    geometry: Optional[Dict[str, Any]] = None,
    date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    provider: str = "sentinel2",
    radius_km: float = 1.5,
    max_cloud: float = 25.0,
    resolution_m: float = 10.0,
) -> Dict[str, Any]:
    """Compute genuine location-specific NDVI from Sentinel-2 B08 & B04 bands with GeoTIFF export metadata."""
    if not date and not (start_date and end_date):
        from datetime import datetime, timedelta, timezone

        now = datetime.now(timezone.utc)
        end_date = now.strftime("%Y-%m-%d")
        start_date = (now - timedelta(days=90)).strftime("%Y-%m-%d")

    query = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        geometry=geometry,
        date=date,
        start_date=start_date,
        end_date=end_date,
        window_days=45,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
    )
    key = _cache_key_for_ndvi(query, provider)
    now_ts = time.time()
    cached = _ndvi_cache.get(key)
    if cached and (now_ts - cached[0]) < IMAGE_CACHE_TTL_S:
        return cached[1]

    payload, geotiff_bytes, _ = _extract_sentinel2_scene_ndvi(query, provider_id=provider)
    payload["geotiffDownloadUrl"] = (
        f"/api/ndvi/raster?lat={query.lat}&lng={query.lng}"
        f"&start_date={query.start_date}&end_date={query.end_date}"
        f"&radius_km={query.radius_km}&max_cloud={query.max_cloud}"
        f"&resolution_m={query.resolution_m}&provider={payload['provider']}"
        f"&bbox={','.join(str(x) for x in query.bbox)}"
    )
    _ndvi_cache[key] = (now_ts, payload)
    _geotiff_cache[key] = (now_ts, geotiff_bytes)
    try:
        try:
            from app.services.supabase_db import persist_spectral_index_record
        except ImportError:
            from backend.app.services.supabase_db import persist_spectral_index_record
        persist_spectral_index_record(
            index_type="ndvi",
            formula=payload.get("formula", "NDVI = (B08 - B04) / (B08 + B04)"),
            provider=payload.get("provider", provider),
            acquisition_date=payload.get("acquisitionDate"),
            lat=query.lat,
            lng=query.lng,
            bbox=payload.get("georeference", {}).get("bbox") or list(query.bbox),
            stats=payload.get("ndvi", {}),
            summary={"vegetationDensity": payload.get("vegetationDensity"), "catchmentHealth": payload.get("catchmentHealth")},
            raster_bytes=geotiff_bytes,
            overlay_image_base64=payload.get("ndviImageDataUrl"),
        )
    except Exception:
        pass
    return payload


def export_location_ndvi_geotiff(
    *,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    bbox: Optional[Union[str, Sequence[float]]] = None,
    date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    provider: str = "sentinel2",
    radius_km: float = 1.5,
    max_cloud: float = 25.0,
    resolution_m: float = 10.0,
) -> Tuple[bytes, str]:
    """Return (geotiff_bytes, filename) for a genuine georeferenced Sentinel-2 NDVI raster."""
    if not date and not (start_date and end_date):
        from datetime import datetime, timedelta, timezone

        now = datetime.now(timezone.utc)
        end_date = now.strftime("%Y-%m-%d")
        start_date = (now - timedelta(days=90)).strftime("%Y-%m-%d")

    query = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        date=date,
        start_date=start_date,
        end_date=end_date,
        window_days=45,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
    )
    key = _cache_key_for_ndvi(query, provider)
    now_ts = time.time()
    cached_tif = _geotiff_cache.get(key)
    cached_meta = _ndvi_cache.get(key)
    if cached_tif and (now_ts - cached_tif[0]) < IMAGE_CACHE_TTL_S:
        acq = cached_meta[1]["acquisitionDate"] if cached_meta else query.requested_date
        return cached_tif[1], f"jaldrishti_ndvi_{query.lat:.4f}_{query.lng:.4f}_{acq}.tif"

    payload, geotiff_bytes, _ = _extract_sentinel2_scene_ndvi(query, provider_id=provider)
    _ndvi_cache[key] = (now_ts, payload)
    _geotiff_cache[key] = (now_ts, geotiff_bytes)
    fname = f"jaldrishti_ndvi_{query.lat:.4f}_{query.lng:.4f}_{payload['acquisitionDate']}.tif"
    return geotiff_bytes, fname


def compare_historical_ndvi(
    *,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    bbox: Optional[Union[str, Sequence[float]]] = None,
    before_date: Optional[str] = "2020-02-15",
    after_date: Optional[str] = "2025-02-15",
    before_start_date: Optional[str] = None,
    before_end_date: Optional[str] = None,
    after_start_date: Optional[str] = None,
    after_end_date: Optional[str] = None,
    provider: str = "sentinel2",
    radius_km: float = 1.5,
    max_cloud: float = 25.0,
    resolution_m: float = 10.0,
) -> Dict[str, Any]:
    """Compare historical Sentinel-2 NDVI rasters on a synchronized geographic grid."""
    q_before = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        date=None if (before_start_date and before_end_date) else before_date,
        start_date=before_start_date,
        end_date=before_end_date,
        window_days=45,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
    )
    q_after = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        date=None if (after_start_date and after_end_date) else after_date,
        start_date=after_start_date,
        end_date=after_end_date,
        window_days=45,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_before = pool.submit(_extract_sentinel2_scene_ndvi, q_before, provider)
        f_after = pool.submit(_extract_sentinel2_scene_ndvi, q_after, provider)
        before_payload, before_tif, before_arr = f_before.result()
        after_payload, after_tif, after_arr = f_after.result()

    if before_arr.shape != after_arr.shape:
        after_arr = cv2.resize(after_arr, (before_arr.shape[1], before_arr.shape[0]), interpolation=cv2.INTER_NEAREST)

    valid_both = np.isfinite(before_arr) & np.isfinite(after_arr)
    delta = np.full(before_arr.shape, np.nan, dtype=np.float32)
    delta[valid_both] = after_arr[valid_both] - before_arr[valid_both]

    try:
        from app.services.satellite_providers import render_index_delta_heatmap
    except ImportError:
        from backend.app.services.satellite_providers import render_index_delta_heatmap

    delta_up = cv2.resize(np.where(valid_both, delta, 0.0), (512, 512), interpolation=cv2.INTER_NEAREST)
    valid_up = cv2.resize(valid_both.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    delta_heatmap_url = render_index_delta_heatmap(delta_up, valid_up, "ndvi")

    mean_before = before_payload["ndvi"]["mean"]
    mean_after = after_payload["ndvi"]["mean"]
    mean_change = round(float(mean_after - mean_before), 4) if (mean_before is not None and mean_after is not None) else None
    valid_cnt = int(np.sum(valid_both))
    gain_pct = round(float(np.sum(valid_both & (delta >= 0.08)) / max(1, valid_cnt) * 100.0), 2) if valid_cnt else 0.0
    loss_pct = round(float(np.sum(valid_both & (delta <= -0.08)) / max(1, valid_cnt) * 100.0), 2) if valid_cnt else 0.0

    # Cache GeoTIFFs so download URLs return instantly
    k_b = _cache_key_for_ndvi(q_before, provider)
    k_a = _cache_key_for_ndvi(q_after, provider)
    now_ts = time.time()
    _geotiff_cache[k_b] = (now_ts, before_tif)
    _geotiff_cache[k_a] = (now_ts, after_tif)
    before_payload["geotiffDownloadUrl"] = (
        f"/api/ndvi/raster?lat={q_before.lat}&lng={q_before.lng}"
        f"&start_date={q_before.start_date}&end_date={q_before.end_date}"
        f"&radius_km={q_before.radius_km}&max_cloud={q_before.max_cloud}"
        f"&resolution_m={q_before.resolution_m}&provider={before_payload['provider']}"
        f"&bbox={','.join(str(x) for x in q_before.bbox)}"
    )
    after_payload["geotiffDownloadUrl"] = (
        f"/api/ndvi/raster?lat={q_after.lat}&lng={q_after.lng}"
        f"&start_date={q_after.start_date}&end_date={q_after.end_date}"
        f"&radius_km={q_after.radius_km}&max_cloud={q_after.max_cloud}"
        f"&resolution_m={q_after.resolution_m}&provider={after_payload['provider']}"
        f"&bbox={','.join(str(x) for x in q_after.bbox)}"
    )

    return {
        "location": {"lat": q_before.lat, "lng": q_before.lng, "bbox": q_before.bbox},
        "formula": "NDVI = (B08 - B04) / (B08 + B04)",
        "before": before_payload,
        "after": after_payload,
        "delta": {
            "meanChange": mean_change,
            "vegetationGainPct": gain_pct,
            "vegetationLossPct": loss_pct,
            "deltaHeatmapDataUrl": delta_heatmap_url,
            "summary": (
                f"Vegetation Gain (+{gain_pct}% area)"
                if (mean_change or 0.0) >= 0.05
                else (
                    f"Vegetation Stress (-{loss_pct}% area)"
                    if (mean_change or 0.0) <= -0.05
                    else "Stable Catchment Vegetation"
                )
            ),
        },
        "legend": NDVI_LEGEND_CLASSES,
    }
