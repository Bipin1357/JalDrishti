"""
Scientifically Rigorous Sentinel-2 Change Detection Service.

Implements pixel-aligned multi-temporal NDVI (B08/B04) and McFeeters NDWI (B03/B08)
change detection on an equal-area/metric UTM CRS for exact hectare (ha) calculations,
with Sentinel-2 SCL cloud/shadow masking, nodata exclusion, isolated-pixel speckle
filtering, and seasonal uncertainty thresholds.
"""

from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds, from_bounds as transform_from_bounds
from rasterio.warp import reproject, transform_bounds

try:
    from app.services.indices import calculate_ndvi, calculate_ndwi
    from app.services.ndvi_service import MissingBandDataError
    from app.services.satellite_providers import (
        EarthSearchSentinel2Provider,
        IMAGE_CACHE_TTL_S,
        SatelliteQuery,
        SceneNotFoundError,
        _extract_band_reflectance,
        build_satellite_query,
        provider_registry,
    )
    from app.services.spectral_raster import (
        export_float32_geotiff_bytes,
        read_cog_band_georeferenced,
        render_rgba_lut_data_url,
        reproject_index_to_wgs84,
    )
except ImportError:
    from backend.app.services.indices import calculate_ndvi, calculate_ndwi
    from backend.app.services.ndvi_service import MissingBandDataError
    from backend.app.services.satellite_providers import (
        EarthSearchSentinel2Provider,
        IMAGE_CACHE_TTL_S,
        SatelliteQuery,
        SceneNotFoundError,
        _extract_band_reflectance,
        build_satellite_query,
        provider_registry,
    )
    from backend.app.services.spectral_raster import (
        export_float32_geotiff_bytes,
        read_cog_band_georeferenced,
        render_rgba_lut_data_url,
        reproject_index_to_wgs84,
    )


# Sentinel-2 L2A Scene Classification Layer (SCL) classes to exclude from valid change analysis:
# 0: No Data, 1: Saturated/Defective, 3: Cloud Shadow, 8: Cloud Medium Prob,
# 9: Cloud High Prob, 10: Thin Cirrus, 11: Snow/Ice
SCL_INVALID_CLASSES = (0, 1, 3, 8, 9, 10, 11)

CHANGE_LEGEND_CLASSES: List[Dict[str, Any]] = [
    {"key": "veg_gain", "label": "Vegetation Increase (+ΔNDVI)", "color": "#16a34a"},
    {"key": "veg_loss", "label": "Vegetation Decrease (−ΔNDVI)", "color": "#dc2626"},
    {"key": "water_gain", "label": "Water Extent Gain (+ΔNDWI)", "color": "#0284c7"},
    {"key": "water_loss", "label": "Water Extent Loss (−ΔNDWI)", "color": "#ea580c"},
    {"key": "stable", "label": "Stable / Within Uncertainty", "color": "#94a3b8"},
]

DELTA_NDVI_STOPS_BGR: List[Tuple[float, Tuple[int, int, int]]] = [
    (-0.50, (38, 38, 220)),    # Strong veg loss (#dc2626)
    (-0.12, (110, 135, 240)),
    (0.00, (184, 163, 148)),   # Stable (#94a3b8)
    (0.12, (120, 210, 110)),
    (0.50, (74, 163, 22)),     # Strong veg gain (#16a34a)
]

DELTA_NDWI_STOPS_BGR: List[Tuple[float, Tuple[int, int, int]]] = [
    (-0.50, (12, 88, 234)),    # Strong water loss (#ea580c)
    (-0.12, (100, 165, 245)),
    (0.00, (184, 163, 148)),   # Stable (#94a3b8)
    (0.12, (235, 185, 85)),
    (0.50, (199, 132, 2)),     # Strong water gain (#0284c7)
]

_change_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_change_geotiff_cache: Dict[str, Tuple[float, Dict[str, bytes]]] = {}


def utm_crs_for_latlng(lat: float, lng: float) -> CRS:
    """Determine the local UTM WGS84 CRS (metric units) for accurate pixel area calculation."""
    zone = int(((float(lng) + 180.0) // 6.0) % 60) + 1
    epsg = (32600 if float(lat) >= 0.0 else 32700) + zone
    return CRS.from_epsg(epsg)


def compute_seasonal_uncertainty_profile(
    before_date: str,
    after_date: str,
    *,
    before_cloud_pct: Optional[float] = None,
    after_cloud_pct: Optional[float] = None,
    common_valid_pct: float = 100.0,
    same_scene: bool = False,
) -> Dict[str, Any]:
    """
    Assess seasonal offset, cloud contamination, and valid-pixel coverage to set
    scientifically calibrated change deadbands and confidence ratings.
    """
    dt_b = datetime.strptime(before_date[:10], "%Y-%m-%d")
    dt_a = datetime.strptime(after_date[:10], "%Y-%m-%d")
    doy_b = dt_b.timetuple().tm_yday
    doy_a = dt_a.timetuple().tm_yday
    raw_diff = abs(doy_a - doy_b)
    seasonal_offset_days = int(min(raw_diff, 365 - raw_diff))

    warnings: List[str] = []
    if same_scene:
        warnings.append("Both target periods resolved to the same Sentinel-2 acquisition.")

    if seasonal_offset_days <= 45:
        seasonal_status = "Matched Season (Low Phenological Bias)"
        ndvi_deadband = 0.12
        ndwi_deadband = 0.12
        season_penalty = 0
    elif seasonal_offset_days <= 90:
        seasonal_status = "Moderate Seasonal Shift (Transition Window)"
        ndvi_deadband = 0.15
        ndwi_deadband = 0.14
        season_penalty = 1
        warnings.append(
            f"{seasonal_offset_days}-day day-of-year offset between acquisitions introduces moderate seasonal phenology variation; deadband widened to ±{ndvi_deadband}."
        )
    else:
        seasonal_status = "High Seasonal Contrast (Cross-Season Comparison)"
        ndvi_deadband = 0.20
        ndwi_deadband = 0.18
        season_penalty = 2
        warnings.append(
            f"{seasonal_offset_days}-day seasonal offset (e.g., monsoon vs dry season) may reflect natural crop/moisture cycles; deadband raised to ±{ndvi_deadband}."
        )

    max_scene_cloud = max(
        float(before_cloud_pct or 0.0),
        float(after_cloud_pct or 0.0),
    )
    if max_scene_cloud > 25.0:
        warnings.append(
            f"High scene cloud cover ({max_scene_cloud:.1f}%) increases atmospheric adjacency uncertainty outside masked pixels."
        )
    if common_valid_pct < 60.0:
        warnings.append(
            f"Only {common_valid_pct:.1f}% of pixels are cloud-free and valid across both dates."
        )

    score = 100 - (season_penalty * 18)
    if common_valid_pct < 85.0:
        score -= int((85.0 - common_valid_pct) * 0.6)
    if max_scene_cloud > 20.0:
        score -= int((max_scene_cloud - 20.0) * 0.5)
    if same_scene:
        score = min(score, 35)
    score = max(10, min(100, score))

    confidence_level = "High" if score >= 75 else ("Moderate" if score >= 45 else "Low")

    return {
        "confidenceLevel": confidence_level,
        "confidenceScore": score,
        "seasonalOffsetDays": seasonal_offset_days,
        "seasonalStatus": seasonal_status,
        "noiseDeadbandNdvi": ndvi_deadband,
        "noiseDeadbandNdwi": ndwi_deadband,
        "sameSnapshot": same_scene,
        "warnings": warnings,
    }


def _filter_isolated_pixels(mask: np.ndarray, min_component_pixels: int = 2) -> np.ndarray:
    """Remove isolated single-pixel salt-and-pepper noise caused by sub-pixel co-registration jitter."""
    if min_component_pixels <= 1 or not np.any(mask):
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(mask, dtype=bool)
    for label_id in range(1, num_labels):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_component_pixels:
            cleaned |= labels == label_id
    return cleaned


def _render_classified_change_rgba(
    veg_gain: np.ndarray,
    veg_loss: np.ndarray,
    water_gain: np.ndarray,
    water_loss: np.ndarray,
    common_valid: np.ndarray,
) -> str:
    """Render composite environmental change map with transparent cloud/nodata pixels."""
    h, w = common_valid.shape
    bgra = np.zeros((h, w, 4), dtype=np.uint8)

    # Neutral subtle slate for valid-but-stable pixels (within deadband)
    bgra[common_valid] = (184, 163, 148, 85)
    # Priority order: Vegetation changes first, Water extent changes on top
    bgra[veg_loss] = (38, 38, 220, 225)     # Red (#dc2626)
    bgra[veg_gain] = (74, 163, 22, 225)     # Green (#16a34a)
    bgra[water_loss] = (12, 88, 234, 230)   # Orange (#ea580c)
    bgra[water_gain] = (199, 132, 2, 235)   # Blue (#0284c7)

    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("Failed to encode classified change PNG.")
    return f"data:image/png;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def _warp_to_reference_grid(
    src_arr: np.ndarray,
    src_transform: Affine,
    src_crs: Any,
    dst_transform: Affine,
    dst_crs: CRS,
    dst_shape: Tuple[int, int],
    *,
    src_nodata: Optional[float] = None,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Reproject any single-band array onto the target equal-area/metric grid."""
    src_crs_obj = CRS.from_user_input(src_crs)
    arr = np.asarray(src_arr, dtype=np.float32).copy()
    if src_nodata is not None:
        if np.isnan(src_nodata):
            arr[np.isnan(arr)] = np.nan
        else:
            arr[arr == float(src_nodata)] = np.nan

    if arr.shape == dst_shape and src_crs_obj == dst_crs and src_transform == dst_transform:
        return arr

    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=arr,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs_obj,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst


def compute_change_detection_from_arrays(
    *,
    before_b03: np.ndarray,
    before_b04: np.ndarray,
    before_b08: np.ndarray,
    before_transform: Affine,
    before_crs: Any,
    before_date: str,
    after_b03: np.ndarray,
    after_b04: np.ndarray,
    after_b08: np.ndarray,
    after_transform: Affine,
    after_crs: Any,
    after_date: str,
    before_scl: Optional[np.ndarray] = None,
    after_scl: Optional[np.ndarray] = None,
    before_scl_transform: Optional[Affine] = None,
    after_scl_transform: Optional[Affine] = None,
    before_nodata: Optional[float] = None,
    after_nodata: Optional[float] = None,
    before_cloud_pct: Optional[float] = None,
    after_cloud_pct: Optional[float] = None,
    ndvi_threshold_override: Optional[float] = None,
    ndwi_threshold_override: Optional[float] = None,
    min_patch_pixels: int = 2,
    same_scene: bool = False,
) -> Dict[str, Any]:
    """
    Core scientific change detection engine operating on georeferenced spectral bands.

    Aligns both dates onto a single projected UTM metric grid so every pixel represents
    an exact metric area in hectares, excludes cloud/shadow/nodata pixels in either period,
    applies seasonal + uncertainty thresholds, and emits ΔNDVI/ΔNDWI GeoTIFF rasters.
    """
    ref_crs = CRS.from_user_input(before_crs)
    h_ref, w_ref = before_b04.shape
    bounds_ref = array_bounds(h_ref, w_ref, before_transform)

    # Ensure metric projected CRS for exact geospatial hectare area calculations
    if ref_crs.is_projected and len(ref_crs.linear_units_factor) > 1 and abs(float(ref_crs.linear_units_factor[1]) - 1.0) < 1e-6:
        target_crs = ref_crs
        target_transform = before_transform
        target_shape = (h_ref, w_ref)
    else:
        wgs = transform_bounds(ref_crs, "EPSG:4326", *bounds_ref) if ref_crs != CRS.from_epsg(4326) else bounds_ref
        center_lat = (wgs[1] + wgs[3]) / 2.0
        center_lng = (wgs[0] + wgs[2]) / 2.0
        target_crs = utm_crs_for_latlng(center_lat, center_lng)
        utm_bounds = transform_bounds(ref_crs, target_crs, *bounds_ref)
        target_shape = (h_ref, w_ref)
        target_transform = transform_from_bounds(*utm_bounds, w_ref, h_ref)

    # Align all bands from BOTH dates onto the identical metric grid
    b_b03 = _warp_to_reference_grid(before_b03, before_transform, before_crs, target_transform, target_crs, target_shape, src_nodata=before_nodata)
    b_b04 = _warp_to_reference_grid(before_b04, before_transform, before_crs, target_transform, target_crs, target_shape, src_nodata=before_nodata)
    b_b08 = _warp_to_reference_grid(before_b08, before_transform, before_crs, target_transform, target_crs, target_shape, src_nodata=before_nodata)

    a_b03 = _warp_to_reference_grid(after_b03, after_transform, after_crs, target_transform, target_crs, target_shape, src_nodata=after_nodata)
    a_b04 = _warp_to_reference_grid(after_b04, after_transform, after_crs, target_transform, target_crs, target_shape, src_nodata=after_nodata)
    a_b08 = _warp_to_reference_grid(after_b08, after_transform, after_crs, target_transform, target_crs, target_shape, src_nodata=after_nodata)

    # Cloud & invalid pixel masks via Sentinel-2 SCL when available
    b_cloud_mask = np.zeros(target_shape, dtype=bool)
    a_cloud_mask = np.zeros(target_shape, dtype=bool)
    cloud_mask_source = "spectral_nodata_only"

    if before_scl is not None:
        b_scl_aligned = _warp_to_reference_grid(
            before_scl,
            before_scl_transform or before_transform,
            before_crs,
            target_transform,
            target_crs,
            target_shape,
            resampling=Resampling.nearest,
        )
        b_cloud_mask = np.isin(np.nan_to_num(b_scl_aligned, nan=0.0).astype(np.int32), SCL_INVALID_CLASSES)
        cloud_mask_source = "sentinel2_scl"

    if after_scl is not None:
        a_scl_aligned = _warp_to_reference_grid(
            after_scl,
            after_scl_transform or after_transform,
            after_crs,
            target_transform,
            target_crs,
            target_shape,
            resampling=Resampling.nearest,
        )
        a_cloud_mask = np.isin(np.nan_to_num(a_scl_aligned, nan=0.0).astype(np.int32), SCL_INVALID_CLASSES)
        cloud_mask_source = "sentinel2_scl"

    b_nodata = (~np.isfinite(b_b03)) | (~np.isfinite(b_b04)) | (~np.isfinite(b_b08)) | b_cloud_mask
    a_nodata = (~np.isfinite(a_b03)) | (~np.isfinite(a_b04)) | (~np.isfinite(a_b08)) | a_cloud_mask

    b_ndvi = calculate_ndvi(b04=b_b04, b08=b_b08, nodata_mask=b_nodata, clamp_range=(-1.0, 1.0), fill_value=float("nan"))
    b_ndwi = calculate_ndwi(b03=b_b03, b08=b_b08, nodata_mask=b_nodata, clamp_range=(-1.0, 1.0), fill_value=float("nan"))
    a_ndvi = calculate_ndvi(b04=a_b04, b08=a_b08, nodata_mask=a_nodata, clamp_range=(-1.0, 1.0), fill_value=float("nan"))
    a_ndwi = calculate_ndwi(b03=a_b03, b08=a_b08, nodata_mask=a_nodata, clamp_range=(-1.0, 1.0), fill_value=float("nan"))

    common_valid = (
        np.isfinite(b_ndvi)
        & np.isfinite(a_ndvi)
        & np.isfinite(b_ndwi)
        & np.isfinite(a_ndwi)
    )

    total_pixels = int(target_shape[0] * target_shape[1])
    valid_pixels = int(np.sum(common_valid))
    common_valid_pct = round(valid_pixels / max(1, total_pixels) * 100.0, 2)
    b_masked_pct = round(float(np.sum(b_nodata) / max(1, total_pixels) * 100.0), 2)
    a_masked_pct = round(float(np.sum(a_nodata) / max(1, total_pixels) * 100.0), 2)

    uncertainty = compute_seasonal_uncertainty_profile(
        before_date,
        after_date,
        before_cloud_pct=before_cloud_pct,
        after_cloud_pct=after_cloud_pct,
        common_valid_pct=common_valid_pct,
        same_scene=same_scene,
    )
    ndvi_thresh = float(ndvi_threshold_override) if ndvi_threshold_override is not None else uncertainty["noiseDeadbandNdvi"]
    ndwi_thresh = float(ndwi_threshold_override) if ndwi_threshold_override is not None else uncertainty["noiseDeadbandNdwi"]
    uncertainty["appliedNdviThreshold"] = round(ndvi_thresh, 3)
    uncertainty["appliedNdwiThreshold"] = round(ndwi_thresh, 3)
    uncertainty["cloudMaskSource"] = cloud_mask_source
    uncertainty["beforeCloudOrInvalidMaskedPct"] = b_masked_pct
    uncertainty["afterCloudOrInvalidMaskedPct"] = a_masked_pct
    uncertainty["commonValidPct"] = common_valid_pct

    # Exact metric area per pixel in hectares (1 ha = 10,000 m^2)
    pixel_area_m2 = abs(float(target_transform.a) * float(target_transform.e))
    pixel_area_ha = pixel_area_m2 / 10000.0

    delta_ndvi = np.full(target_shape, np.nan, dtype=np.float32)
    delta_ndwi = np.full(target_shape, np.nan, dtype=np.float32)
    delta_ndvi[common_valid] = (a_ndvi[common_valid] - b_ndvi[common_valid]).astype(np.float32)
    delta_ndwi[common_valid] = (a_ndwi[common_valid] - b_ndwi[common_valid]).astype(np.float32)

    # Raw thresholded change masks + isolated-pixel speckle denoising
    # Surface water extent change requires pixels to be wet/inundated (NDWI > -0.05) in at least one period,
    # avoiding false "water loss" flags when dry upland vegetation increases NIR reflectance.
    raw_veg_gain = common_valid & (delta_ndvi >= ndvi_thresh)
    raw_veg_loss = common_valid & (delta_ndvi <= -ndvi_thresh)
    raw_water_gain = common_valid & (delta_ndwi >= ndwi_thresh) & (a_ndwi > -0.05)
    raw_water_loss = common_valid & (delta_ndwi <= -ndwi_thresh) & (b_ndwi > -0.05)

    veg_gain_mask = _filter_isolated_pixels(raw_veg_gain, min_component_pixels=min_patch_pixels)
    veg_loss_mask = _filter_isolated_pixels(raw_veg_loss, min_component_pixels=min_patch_pixels)
    water_gain_mask = _filter_isolated_pixels(raw_water_gain, min_component_pixels=min_patch_pixels)
    water_loss_mask = _filter_isolated_pixels(raw_water_loss, min_component_pixels=min_patch_pixels)

    any_change_mask = veg_gain_mask | veg_loss_mask | water_gain_mask | water_loss_mask

    def _px_to_ha(mask_arr: np.ndarray) -> float:
        return round(float(np.sum(mask_arr)) * pixel_area_ha, 3)

    def _px_to_pct(mask_arr: np.ndarray) -> float:
        if valid_pixels == 0:
            return 0.0
        return round(float(np.sum(mask_arr)) / valid_pixels * 100.0, 2)

    total_ha = round(total_pixels * pixel_area_ha, 3)
    valid_ha = round(valid_pixels * pixel_area_ha, 3)
    excluded_ha = round((total_pixels - valid_pixels) * pixel_area_ha, 3)

    veg_gain_ha = _px_to_ha(veg_gain_mask)
    veg_loss_ha = _px_to_ha(veg_loss_mask)
    veg_stable_ha = round(max(0.0, valid_ha - veg_gain_ha - veg_loss_ha), 3)

    water_gain_ha = _px_to_ha(water_gain_mask)
    water_loss_ha = _px_to_ha(water_loss_mask)
    water_stable_ha = round(max(0.0, valid_ha - water_gain_ha - water_loss_ha), 3)

    water_before_ha = _px_to_ha(common_valid & (b_ndwi > 0.0))
    water_after_ha = _px_to_ha(common_valid & (a_ndwi > 0.0))

    changed_total_ha = _px_to_ha(any_change_mask)
    unchanged_ha = round(max(0.0, valid_ha - changed_total_ha), 3)

    if valid_pixels > 0:
        b_ndvi_mean = round(float(np.mean(b_ndvi[common_valid])), 4)
        a_ndvi_mean = round(float(np.mean(a_ndvi[common_valid])), 4)
        d_ndvi_mean = round(float(np.mean(delta_ndvi[common_valid])), 4)
        b_ndwi_mean = round(float(np.mean(b_ndwi[common_valid])), 4)
        a_ndwi_mean = round(float(np.mean(a_ndwi[common_valid])), 4)
        d_ndwi_mean = round(float(np.mean(delta_ndwi[common_valid])), 4)
    else:
        b_ndvi_mean = a_ndvi_mean = d_ndvi_mean = None
        b_ndwi_mean = a_ndwi_mean = d_ndwi_mean = None

    net_veg_ha = round(veg_gain_ha - veg_loss_ha, 3)
    net_water_ha = round(water_gain_ha - water_loss_ha, 3)

    if _px_to_pct(any_change_mask) < 1.5:
        classification = "Stable / Within Seasonal Uncertainty Margin"
    elif net_water_ha > 0 and net_veg_ha > 0 and _px_to_pct(water_gain_mask) >= 2.0 and _px_to_pct(veg_gain_mask) >= 2.0:
        classification = "Combined Water Retention & Vegetation Recovery"
    elif net_water_ha > 0 and _px_to_pct(water_gain_mask) >= max(2.0, _px_to_pct(water_loss_mask)):
        classification = "Surface Water Extent Increasing"
    elif net_water_ha < 0 and _px_to_pct(water_loss_mask) >= 2.0:
        classification = "Surface Water Extent Decreasing"
    elif net_veg_ha > 0 and _px_to_pct(veg_gain_mask) >= _px_to_pct(veg_loss_mask):
        classification = "Catchment Vegetation Increasing"
    elif net_veg_ha < 0 and _px_to_pct(veg_loss_mask) >= 2.0:
        classification = "Catchment Vegetation Decreasing"
    else:
        classification = "Mixed Localized Land-Cover Dynamics"

    # Build discrete classified map raster for GeoTIFF export:
    # 0=Stable, 1=Veg Gain, 2=Veg Loss, 3=Water Gain, 4=Water Loss, -9999=Masked/Nodata
    classified_arr = np.full(target_shape, np.nan, dtype=np.float32)
    classified_arr[common_valid] = 0.0
    classified_arr[veg_loss_mask] = 2.0
    classified_arr[veg_gain_mask] = 1.0
    classified_arr[water_loss_mask] = 4.0
    classified_arr[water_gain_mask] = 3.0

    # Export georeferenced change rasters (both UTM native metric and WGS84 visualization bounds)
    tif_ndvi = export_float32_geotiff_bytes(
        delta_ndvi, target_transform, target_crs,
        description="Sentinel-2 Delta NDVI (After - Before)",
    )
    tif_ndwi = export_float32_geotiff_bytes(
        delta_ndwi, target_transform, target_crs,
        description="Sentinel-2 McFeeters Delta NDWI (After - Before)",
    )
    tif_classified = export_float32_geotiff_bytes(
        classified_arr, target_transform, target_crs,
        description="Environmental Change Classes (0=Stable,1=VegGain,2=VegLoss,3=WaterGain,4=WaterLoss)",
    )

    # Reproject change maps to WGS84 for exact Leaflet L.imageOverlay alignment
    wgs_ndvi, wgs_tf, _, _ = reproject_index_to_wgs84(delta_ndvi, target_transform, target_crs, clamp_range=(-2.0, 2.0))
    wgs_ndwi, _, _, _ = reproject_index_to_wgs84(delta_ndwi, target_transform, target_crs, clamp_range=(-2.0, 2.0))

    # Nearest-neighbor alignment for discrete visual masks onto WGS84 display
    wgs_bounds = transform_bounds(target_crs, "EPSG:4326", *array_bounds(target_shape[0], target_shape[1], target_transform))
    wgs_shape = (512, 512)
    wgs_vis_tf = transform_from_bounds(*wgs_bounds, 512, 512)

    def _mask_to_wgs(m: np.ndarray) -> np.ndarray:
        out = np.zeros(wgs_shape, dtype=np.uint8)
        reproject(
            source=m.astype(np.uint8),
            destination=out,
            src_transform=target_transform,
            src_crs=target_crs,
            dst_transform=wgs_vis_tf,
            dst_crs="EPSG:4326",
            resampling=Resampling.nearest,
        )
        return out > 0

    delta_ndvi_url = render_rgba_lut_data_url(cv2.resize(wgs_ndvi, (512, 512), interpolation=cv2.INTER_NEAREST), DELTA_NDVI_STOPS_BGR)
    delta_ndwi_url = render_rgba_lut_data_url(cv2.resize(wgs_ndwi, (512, 512), interpolation=cv2.INTER_NEAREST), DELTA_NDWI_STOPS_BGR)
    classified_url = _render_classified_change_rgba(
        _mask_to_wgs(veg_gain_mask),
        _mask_to_wgs(veg_loss_mask),
        _mask_to_wgs(water_gain_mask),
        _mask_to_wgs(water_loss_mask),
        _mask_to_wgs(common_valid),
    )

    wgs84_bbox = [round(float(v), 6) for v in wgs_bounds]

    return {
        "classification": classification,
        "areaStats": {
            "totalAreaHectares": total_ha,
            "validComparedHectares": valid_ha,
            "maskedExcludedHectares": excluded_ha,
            "pixelAreaM2": round(pixel_area_m2, 2),
            "vegetationIncreaseHectares": veg_gain_ha,
            "vegetationDecreaseHectares": veg_loss_ha,
            "vegetationStableHectares": veg_stable_ha,
            "netVegetationChangeHectares": net_veg_ha,
            "vegetationIncreasePct": _px_to_pct(veg_gain_mask),
            "vegetationDecreasePct": _px_to_pct(veg_loss_mask),
            "waterGainHectares": water_gain_ha,
            "waterLossHectares": water_loss_ha,
            "waterStableHectares": water_stable_ha,
            "netWaterChangeHectares": net_water_ha,
            "waterBeforeHectares": water_before_ha,
            "waterAfterHectares": water_after_ha,
            "waterGainPct": _px_to_pct(water_gain_mask),
            "waterLossPct": _px_to_pct(water_loss_mask),
            "totalChangedHectares": changed_total_ha,
            "unchangedHectares": unchanged_ha,
            "changedAreaPct": _px_to_pct(any_change_mask),
        },
        "spectralSummary": {
            "ndviBeforeMean": b_ndvi_mean,
            "ndviAfterMean": a_ndvi_mean,
            "ndviDeltaMean": d_ndvi_mean,
            "ndwiBeforeMean": b_ndwi_mean,
            "ndwiAfterMean": a_ndwi_mean,
            "ndwiDeltaMean": d_ndwi_mean,
        },
        "uncertainty": uncertainty,
        "georeference": {
            "metricCrs": target_crs.to_string(),
            "displayCrs": "EPSG:4326",
            "bbox": wgs84_bbox,
            "leafletBounds": [
                [wgs84_bbox[1], wgs84_bbox[0]],
                [wgs84_bbox[3], wgs84_bbox[2]],
            ],
            "width": int(target_shape[1]),
            "height": int(target_shape[0]),
            "pixelResolutionMeters": round(float(abs(target_transform.a)), 2),
        },
        "visualizations": {
            "classifiedChangeImageDataUrl": classified_url,
            "deltaNdviImageDataUrl": delta_ndvi_url,
            "deltaNdwiImageDataUrl": delta_ndwi_url,
        },
        "legend": CHANGE_LEGEND_CLASSES,
        "geotiffs": {
            "ndvi": tif_ndvi,
            "ndwi": tif_ndwi,
            "classified": tif_classified,
        },
    }


def _fetch_scene_spectral_bundle(query: SatelliteQuery) -> Dict[str, Any]:
    """Retrieve B03, B04, B08, SCL (optional), and RGB preview for one Sentinel-2 L2A scene."""
    s2 = provider_registry.get("sentinel2")
    assert isinstance(s2, EarthSearchSentinel2Provider)
    features = s2._search_raw(query, limit=15)
    if not features:
        raise SceneNotFoundError(
            f"No Sentinel-2 L2A scenes found at ({query.lat:.4f}, {query.lng:.4f}) "
            f"between {query.start_date} and {query.end_date} with cloud cover <= {query.max_cloud}%.",
            provider=s2.provider_id,
        )

    feat = features[0]
    props = feat["properties"]
    assets = feat["assets"]

    green_asset = assets.get("green")
    red_asset = assets.get("red")
    nir_asset = assets.get("nir")
    scl_asset = assets.get("scl")
    visual_asset = assets.get("visual")

    missing = []
    if not green_asset or not green_asset.get("href"):
        missing.append("B03 (green)")
    if not red_asset or not red_asset.get("href"):
        missing.append("B04 (red)")
    if not nir_asset or not nir_asset.get("href"):
        missing.append("B08 (nir)")
    if missing:
        raise MissingBandDataError(
            f"Scene '{feat['id']}' lacks required Sentinel-2 bands ({', '.join(missing)}) for change detection.",
            provider=s2.provider_id,
            missing_bands=missing,
        )

    eff_res = 10.0 if query.resolution_m <= 15 else (20.0 if query.resolution_m <= 40 else 60.0)
    band_size = 256 if eff_res <= 20 else 128

    with ThreadPoolExecutor(max_workers=5) as pool:
        grn_fut = pool.submit(read_cog_band_georeferenced, green_asset["href"], query.bbox, band_size)
        red_fut = pool.submit(read_cog_band_georeferenced, red_asset["href"], query.bbox, band_size)
        nir_fut = pool.submit(read_cog_band_georeferenced, nir_asset["href"], query.bbox, band_size)
        scl_fut = (
            pool.submit(read_cog_band_georeferenced, scl_asset["href"], query.bbox, band_size)
            if scl_asset and scl_asset.get("href")
            else None
        )

        raw_g, tf_g, crs_g, nd_g = grn_fut.result()
        raw_r, tf_r, crs_r, nd_r = red_fut.result()
        raw_n, tf_n, crs_n, nd_n = nir_fut.result()
        raw_scl, tf_scl = (scl_fut.result()[0], scl_fut.result()[1]) if scl_fut else (None, None)

    true_color_url: Optional[str] = None
    if visual_asset and visual_asset.get("href"):
        try:
            try:
                from app.services.satellite_providers import _read_cog_window, encode_bgr_to_data_url
            except ImportError:
                from backend.app.services.satellite_providers import _read_cog_window, encode_bgr_to_data_url
            vis_rgb = _read_cog_window(visual_asset["href"], query.bbox, [1, 2, 3], 512)
            rgb_u8 = np.clip(np.transpose(vis_rgb, (1, 2, 0)), 0, 255).astype(np.uint8)
            true_color_url = encode_bgr_to_data_url(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), fmt="png")
        except Exception:
            true_color_url = None

    g_invalid = (raw_g <= 0) | (~np.isfinite(raw_g)) | ((raw_g == nd_g) if nd_g is not None and not np.isnan(nd_g) else False)
    r_invalid = (raw_r <= 0) | (~np.isfinite(raw_r)) | ((raw_r == nd_r) if nd_r is not None and not np.isnan(nd_r) else False)
    n_invalid = (raw_n <= 0) | (~np.isfinite(raw_n)) | ((raw_n == nd_n) if nd_n is not None and not np.isnan(nd_n) else False)

    b03 = _extract_band_reflectance(raw_g, green_asset)
    b04 = _extract_band_reflectance(raw_r, red_asset)
    b08 = _extract_band_reflectance(raw_n, nir_asset)
    b03[g_invalid] = np.nan
    b04[r_invalid] = np.nan
    b08[n_invalid] = np.nan

    return {
        "sceneId": feat["id"],
        "acquisitionDate": props.get("datetime", "")[:10],
        "acquisitionDatetime": props.get("datetime", ""),
        "cloudCoverPct": round(float(props.get("eo:cloud_cover", 0.0)), 2),
        "b03": b03,
        "b04": b04,
        "b08": b08,
        "scl": raw_scl,
        "sclTransform": tf_scl,
        "transform": tf_r,
        "crs": crs_r,
        "trueColorImageDataUrl": true_color_url,
    }


def analyze_environmental_change(
    *,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    bbox: Optional[Union[str, Sequence[float]]] = None,
    geometry: Optional[Dict[str, Any]] = None,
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
    ndvi_threshold: Optional[float] = None,
    ndwi_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Run full Sentinel-2 NDVI + NDWI georeferenced environmental change detection for two periods."""
    pid = (provider or "sentinel2").strip().lower()
    if pid == "esri_wayback":
        raise MissingBandDataError(
            "Esri Wayback provides RGB mosaics without B03/B04/B08 spectral bands or SCL cloud masks. "
            "Use Sentinel-2 L2A ('sentinel2') for quantitative NDVI & NDWI change detection in hectares.",
            provider=pid,
            missing_bands=["B03", "B04", "B08"],
        )

    q_before = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        geometry=geometry,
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
        geometry=geometry,
        date=None if (after_start_date and after_end_date) else after_date,
        start_date=after_start_date,
        end_date=after_end_date,
        window_days=45,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
    )

    cache_key = _build_change_cache_key(q_before, q_after, pid, ndvi_threshold, ndwi_threshold)
    now_ts = time.time()
    cached = _change_cache.get(cache_key)
    if cached and (now_ts - cached[0]) < IMAGE_CACHE_TTL_S:
        return cached[1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_b = pool.submit(_fetch_scene_spectral_bundle, q_before)
        f_a = pool.submit(_fetch_scene_spectral_bundle, q_after)
        b_scene = f_b.result()
        a_scene = f_a.result()

    res = compute_change_detection_from_arrays(
        before_b03=b_scene["b03"],
        before_b04=b_scene["b04"],
        before_b08=b_scene["b08"],
        before_transform=b_scene["transform"],
        before_crs=b_scene["crs"],
        before_date=b_scene["acquisitionDate"],
        after_b03=a_scene["b03"],
        after_b04=a_scene["b04"],
        after_b08=a_scene["b08"],
        after_transform=a_scene["transform"],
        after_crs=a_scene["crs"],
        after_date=a_scene["acquisitionDate"],
        before_scl=b_scene["scl"],
        after_scl=a_scene["scl"],
        before_scl_transform=b_scene["sclTransform"],
        after_scl_transform=a_scene["sclTransform"],
        before_cloud_pct=b_scene["cloudCoverPct"],
        after_cloud_pct=a_scene["cloudCoverPct"],
        ndvi_threshold_override=ndvi_threshold,
        ndwi_threshold_override=ndwi_threshold,
        same_scene=b_scene["sceneId"] == a_scene["sceneId"],
    )

    geotiffs = res.pop("geotiffs")
    _change_geotiff_cache[cache_key] = (now_ts, geotiffs)

    base_qs = (
        f"lat={q_before.lat}&lng={q_before.lng}&bbox={','.join(str(x) for x in q_before.bbox)}"
        f"&before_start_date={q_before.start_date}&before_end_date={q_before.end_date}"
        f"&after_start_date={q_after.start_date}&after_end_date={q_after.end_date}"
        f"&radius_km={q_before.radius_km}&max_cloud={q_before.max_cloud}&resolution_m={q_before.resolution_m}"
    )

    payload = {
        "provider": "sentinel2",
        "location": {"lat": q_before.lat, "lng": q_before.lng, "bbox": q_before.bbox},
        "before": {
            "sceneId": b_scene["sceneId"],
            "acquisitionDate": b_scene["acquisitionDate"],
            "acquisitionDatetime": b_scene["acquisitionDatetime"],
            "cloudCoverPct": b_scene["cloudCoverPct"],
            "trueColorImageDataUrl": b_scene["trueColorImageDataUrl"],
        },
        "after": {
            "sceneId": a_scene["sceneId"],
            "acquisitionDate": a_scene["acquisitionDate"],
            "acquisitionDatetime": a_scene["acquisitionDatetime"],
            "cloudCoverPct": a_scene["cloudCoverPct"],
            "trueColorImageDataUrl": a_scene["trueColorImageDataUrl"],
        },
        **res,
        "geotiffDownloadUrls": {
            "classified": f"/api/change-detection/raster?kind=classified&{base_qs}",
            "ndvi": f"/api/change-detection/raster?kind=ndvi&{base_qs}",
            "ndwi": f"/api/change-detection/raster?kind=ndwi&{base_qs}",
        },
    }
    _change_cache[cache_key] = (now_ts, payload)
    try:
        try:
            from app.services.supabase_db import persist_change_detection_record
        except ImportError:
            from backend.app.services.supabase_db import persist_change_detection_record
        persist_change_detection_record(
            before_date=b_scene["acquisitionDate"],
            after_date=a_scene["acquisitionDate"],
            provider="sentinel2",
            lat=q_before.lat,
            lng=q_before.lng,
            bbox=list(q_before.bbox),
            classification=res.get("classification", "Change Detection"),
            area_stats=res.get("areaStats", {}),
            uncertainty=res.get("uncertainty", {}),
            classified_raster_bytes=geotiffs.get("classified"),
        )
    except Exception:
        pass
    return payload


def _build_change_cache_key(
    q_before: SatelliteQuery,
    q_after: SatelliteQuery,
    pid: str,
    ndvi_threshold: Optional[float],
    ndwi_threshold: Optional[float],
) -> str:
    return (
        f"chg:{pid}:{q_before.lat:.4f}:{q_before.lng:.4f}:"
        f"{q_before.bbox[0]:.4f},{q_before.bbox[1]:.4f},{q_before.bbox[2]:.4f},{q_before.bbox[3]:.4f}:"
        f"{q_before.start_date}:{q_before.end_date}:{q_after.start_date}:{q_after.end_date}:"
        f"{q_before.max_cloud:.0f}:{q_before.resolution_m:.0f}:{ndvi_threshold}:{ndwi_threshold}"
    )


def export_change_detection_geotiff(
    *,
    kind: str = "classified",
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
) -> Tuple[bytes, str]:
    """Return (geotiff_bytes, filename) for ΔNDVI, ΔNDWI, or classified change detection rasters."""
    raster_kind = (kind or "classified").strip().lower()
    if raster_kind not in ("classified", "ndvi", "ndwi"):
        raise ValueError("kind must be one of 'classified', 'ndvi', or 'ndwi'.")

    result = analyze_environmental_change(
        lat=lat,
        lng=lng,
        bbox=bbox,
        before_date=before_date,
        after_date=after_date,
        before_start_date=before_start_date,
        before_end_date=before_end_date,
        after_start_date=after_start_date,
        after_end_date=after_end_date,
        provider=provider,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
    )

    q_b = build_satellite_query(
        lat=lat, lng=lng, bbox=bbox,
        date=None if (before_start_date and before_end_date) else before_date,
        start_date=before_start_date, end_date=before_end_date,
        window_days=45, radius_km=radius_km, max_cloud=max_cloud, resolution_m=resolution_m,
    )
    q_a = build_satellite_query(
        lat=lat, lng=lng, bbox=bbox,
        date=None if (after_start_date and after_end_date) else after_date,
        start_date=after_start_date, end_date=after_end_date,
        window_days=45, radius_km=radius_km, max_cloud=max_cloud, resolution_m=resolution_m,
    )
    cache_key = _build_change_cache_key(q_b, q_a, (provider or "sentinel2").strip().lower(), None, None)
    tif_entry = _change_geotiff_cache.get(cache_key)
    if not tif_entry:
        raise RuntimeError("Change detection raster cache miss.")
    b_dt = result["before"]["acquisitionDate"]
    a_dt = result["after"]["acquisitionDate"]
    fname = f"jaldrishti_change_{raster_kind}_{b_dt}_to_{a_dt}.tif"
    return tif_entry[1][raster_kind], fname
