"""
Shared Georeferenced Raster Alignment, RGBA LUT Rendering, GeoTIFF Export & COG Reader.

Used by both Sentinel-2 NDVI (B08/B04) and McFeeters NDWI (B03/B08) pipelines so
spatial validation, reprojection, nodata masking, GeoTIFF writing, and visualization
share a single audited implementation.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import Affine, array_bounds, from_bounds as transform_from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds


def _resolution_from_transform(transform: Affine) -> float:
    return float(max(abs(transform.a), abs(transform.e)))


def align_band_pair(
    primary_arr: np.ndarray,
    primary_transform: Affine,
    primary_crs: Any,
    secondary_arr: np.ndarray,
    secondary_transform: Affine,
    secondary_crs: Any,
    *,
    primary_nodata: Optional[float] = None,
    secondary_nodata: Optional[float] = None,
    primary_label: str = "Band A",
    secondary_label: str = "Band B",
    max_resolution_ratio: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Spatially align `secondary_arr` onto `primary_arr`'s georeferenced grid while
    checking CRS, affine transform, nodata masks, and resolution compatibility.
    """
    if primary_crs is None or secondary_crs is None:
        raise ValueError(f"Missing CRS metadata for {primary_label}/{secondary_label} spatial alignment.")
    if primary_transform is None or secondary_transform is None:
        raise ValueError(f"Missing affine transform metadata for {primary_label}/{secondary_label} alignment.")

    arr_a = np.asarray(primary_arr, dtype=np.float32).copy()
    arr_b = np.asarray(secondary_arr, dtype=np.float32).copy()

    if primary_nodata is not None:
        if np.isnan(primary_nodata):
            arr_a[np.isnan(arr_a)] = np.nan
        else:
            arr_a[arr_a == float(primary_nodata)] = np.nan
    if secondary_nodata is not None:
        if np.isnan(secondary_nodata):
            arr_b[np.isnan(arr_b)] = np.nan
        else:
            arr_b[arr_b == float(secondary_nodata)] = np.nan

    res_a = _resolution_from_transform(primary_transform)
    res_b = _resolution_from_transform(secondary_transform)
    if res_a <= 0 or res_b <= 0:
        raise ValueError("Invalid non-positive spatial resolution in band transform.")

    crs_a = CRS.from_user_input(primary_crs)
    crs_b = CRS.from_user_input(secondary_crs)

    if crs_a == crs_b:
        res_ratio = max(res_a / res_b, res_b / res_a)
        if res_ratio > max_resolution_ratio:
            raise ValueError(
                f"Incompatible spatial resolution between {primary_label} ({res_a:.3f}) and "
                f"{secondary_label} ({res_b:.3f}); ratio {res_ratio:.2f}x exceeds {max_resolution_ratio:.1f}x limit."
            )

    reprojected = False
    if arr_a.shape != arr_b.shape or crs_a != crs_b or primary_transform != secondary_transform:
        aligned_b = np.full(arr_a.shape, np.nan, dtype=np.float32)
        reproject(
            source=arr_b,
            destination=aligned_b,
            src_transform=secondary_transform,
            src_crs=crs_b,
            src_nodata=np.nan,
            dst_transform=primary_transform,
            dst_crs=crs_a,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        arr_b = aligned_b
        reprojected = True

    nodata_mask = (~np.isfinite(arr_a)) | (~np.isfinite(arr_b))
    alignment_info = {
        "crs": crs_a.to_string(),
        "width": int(arr_a.shape[1]),
        "height": int(arr_a.shape[0]),
        "transform": list(primary_transform)[:6],
        "reprojected": reprojected,
        "primaryPixelSize": round(res_a, 6),
        "secondaryPixelSize": round(res_b, 6),
    }
    return arr_a, arr_b, nodata_mask, alignment_info


def reproject_index_to_wgs84(
    index_arr: np.ndarray,
    src_transform: Affine,
    src_crs: CRS,
    *,
    clamp_range: Tuple[float, float] = (-1.0, 1.0),
) -> Tuple[np.ndarray, Affine, CRS, bool]:
    """Reproject an index grid to EPSG:4326 if its native CRS differs."""
    if src_crs == CRS.from_epsg(4326):
        return index_arr, src_transform, src_crs, False

    h, w = index_arr.shape
    raw_bounds = array_bounds(h, w, src_transform)
    wgs_bounds = transform_bounds(src_crs, "EPSG:4326", *raw_bounds)
    dst_transform = transform_from_bounds(*wgs_bounds, w, h)
    dst_arr = np.full((h, w), np.nan, dtype=np.float32)
    reproject(
        source=index_arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    valid = np.isfinite(dst_arr)
    low, high = clamp_range
    dst_arr[valid] = np.clip(dst_arr[valid], low, high)
    return dst_arr, dst_transform, CRS.from_epsg(4326), True


def render_rgba_lut_data_url(
    index_arr: np.ndarray,
    stops_bgr: List[Tuple[float, Tuple[int, int, int]]],
    *,
    alpha: int = 232,
) -> str:
    """Render scalar index values onto a piecewise BGR color ramp with transparent nodata."""
    h, w = index_arr.shape
    valid_mask = np.isfinite(index_arr)
    clipped = np.clip(np.where(valid_mask, index_arr, 0.0), stops_bgr[0][0], stops_bgr[-1][0])

    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    b_out = np.zeros((h, w), dtype=np.float32)
    g_out = np.zeros((h, w), dtype=np.float32)
    r_out = np.zeros((h, w), dtype=np.float32)

    for (v0, c0), (v1, c1) in zip(stops_bgr[:-1], stops_bgr[1:]):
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
    bgra[valid_mask, 3] = int(alpha)

    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("Failed to encode raster PNG visualization.")
    return f"data:image/png;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def export_float32_geotiff_bytes(
    arr: np.ndarray,
    transform: Affine,
    crs: Any,
    *,
    description: str,
    nodata: float = -9999.0,
) -> bytes:
    """Serialize a float32 raster with CRS, transform, nodata, and deflate compression."""
    data = np.asarray(arr, dtype=np.float32)
    out = np.where(np.isfinite(data), data, np.float32(nodata)).astype(np.float32)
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
            dst.set_band_description(1, description)
        return memfile.read()


def compute_basic_raster_stats(arr: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute min, max, mean, median, std, validPixelPct, nodataPixelPct over finite pixels."""
    total_pixels = int(arr.size)
    valid_mask = np.isfinite(arr)
    valid_vals = arr[valid_mask]
    valid_count = int(valid_vals.size)

    if valid_count == 0:
        return (
            {
                "min": None,
                "max": None,
                "mean": None,
                "median": None,
                "std": None,
                "validPixels": 0,
                "totalPixels": total_pixels,
                "validPixelPct": 0.0,
                "nodataPixelPct": 100.0 if total_pixels > 0 else 0.0,
            },
            valid_vals,
        )

    stats = {
        "min": round(float(np.min(valid_vals)), 4),
        "max": round(float(np.max(valid_vals)), 4),
        "mean": round(float(np.mean(valid_vals)), 4),
        "median": round(float(np.median(valid_vals)), 4),
        "std": round(float(np.std(valid_vals)), 4),
        "validPixels": valid_count,
        "totalPixels": total_pixels,
        "validPixelPct": round(valid_count / max(1, total_pixels) * 100.0, 2),
        "nodataPixelPct": round((total_pixels - valid_count) / max(1, total_pixels) * 100.0, 2),
    }
    return stats, valid_vals


def read_cog_band_georeferenced(
    href: str,
    wgs84_bbox: List[float],
    out_size: int,
) -> Tuple[np.ndarray, Affine, CRS, Optional[float]]:
    """Read a clipped single-band COG window over HTTP alongside its CRS, affine transform, and nodata."""
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.jp2,.JP2",
        GDAL_HTTP_TIMEOUT="25",
    ):
        with rasterio.open(href) as src:
            proj_bounds = transform_bounds("EPSG:4326", src.crs, *wgs84_bbox)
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
