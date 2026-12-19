"""
Location-Based Satellite Orchestration, Comparison & Change Detection Service.

Built on top of the unified `provider_registry` abstraction in
`satellite_providers.py`, supporting provider switching (`copernicus_cdse`,
`esri_wayback`, `sentinel2`), bounding boxes, date ranges, cloud filtering,
spatial resolution filtering, temporal before/after comparisons, and change detection.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

try:
    from app.services.satellite_providers import (
        SatelliteQuery,
        build_satellite_query,
        decode_data_url_to_bgr,
        encode_bgr_to_data_url,
        get_cached_spectral_grid,
        get_wayback_releases,
        make_grid_cache_key,
        provider_registry,
        render_index_delta_heatmap,
        request_with_retry,
    )
except ImportError:
    from backend.app.services.satellite_providers import (
        SatelliteQuery,
        build_satellite_query,
        decode_data_url_to_bgr,
        encode_bgr_to_data_url,
        get_cached_spectral_grid,
        get_wayback_releases,
        make_grid_cache_key,
        provider_registry,
        render_index_delta_heatmap,
        request_with_retry,
    )

NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"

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


# ---------------------------------------------------------------------------
# Unified Provider Delegation Helpers
# ---------------------------------------------------------------------------

def search_satellite_scenes(
    *,
    provider: str = "copernicus_cdse",
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    bbox: Optional[Union[str, Sequence[float]]] = None,
    geometry: Optional[Dict[str, Any]] = None,
    date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    radius_km: float = 2.0,
    max_cloud: float = 25.0,
    resolution_m: float = 10.0,
) -> Dict[str, Any]:
    """Search scenes across any registered satellite imagery provider."""
    query = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        geometry=geometry,
        date=date,
        start_date=start_date,
        end_date=end_date,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
    )
    impl = provider_registry.get(provider)
    scenes = impl.search_scenes(query)
    return {
        "provider": impl.provider_id,
        "providerName": impl.provider_name,
        "query": {
            "lat": query.lat,
            "lng": query.lng,
            "bbox": query.bbox,
            "startDate": query.start_date,
            "endDate": query.end_date,
            "maxCloudPct": query.max_cloud,
            "resolutionMeters": query.resolution_m,
        },
        "count": len(scenes),
        "scenes": scenes,
    }


def fetch_satellite_image(
    *,
    provider: str = "copernicus_cdse",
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
) -> Dict[str, Any]:
    """Fetch location-based satellite imagery through the unified provider registry."""
    query = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        geometry=geometry,
        date=date,
        start_date=start_date,
        end_date=end_date,
        window_days=window_days,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
        zoom=zoom,
    )
    return provider_registry.get(provider).fetch_image(query)


def fetch_sentinel2_location_image(
    lat: float,
    lng: float,
    target_date: str,
    radius_km: float = 2.5,
    window_days: int = 45,
    max_cloud: float = 25.0,
    resolution_m: float = 10.0,
) -> Dict[str, Any]:
    """Backwards-compatible wrapper for Element84 Sentinel-2 L2A fetching."""
    return fetch_satellite_image(
        provider="sentinel2",
        lat=lat,
        lng=lng,
        date=target_date,
        window_days=window_days,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
    )


def fetch_esri_wayback_location_image(
    lat: float,
    lng: float,
    target_date: str,
    radius_km: float = 1.2,
    zoom: Optional[int] = None,
    resolution_m: float = 1.5,
) -> Dict[str, Any]:
    """Backwards-compatible wrapper for Esri World Imagery Wayback fetching."""
    return fetch_satellite_image(
        provider="esri_wayback",
        lat=lat,
        lng=lng,
        date=target_date,
        radius_km=radius_km,
        resolution_m=resolution_m,
        zoom=zoom,
    )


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
    """Compute Sobel edge magnitude to detect structural changes (dams, bunds, channels)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _run_visual_change_detection(before_url: str, after_url: str) -> Dict[str, Any]:
    """Illumination-normalized Lab + Sobel structural change detection with hotspot boxes."""
    img_before = decode_data_url_to_bgr(before_url)
    img_after = decode_data_url_to_bgr(after_url)
    if img_before.shape != img_after.shape:
        img_after = cv2.resize(img_after, (img_before.shape[1], img_before.shape[0]))

    h, w = img_before.shape[:2]
    total_pixels = float(h * w)

    gray_before = cv2.cvtColor(img_before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_after = cv2.cvtColor(img_after, cv2.COLOR_BGR2GRAY).astype(np.float32)
    raw_abs_diff = np.abs(gray_after - gray_before)
    mean_diff_pct = float(np.mean(raw_abs_diff) / 255.0 * 100.0)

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

    dynamic_thresh = max(24.0, float(np.mean(combined_blurred) + 0.85 * np.std(combined_blurred)))
    binary_mask = (combined_blurred > dynamic_thresh).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel)

    changed_area_pct = float(np.mean(cleaned_mask > 0) * 100.0)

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

    norm_diff = np.clip((combined_blurred / 95.0) * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm_diff, cv2.COLORMAP_INFERNO)
    blended = cv2.addWeighted(img_after, 0.55, heatmap, 0.45, 0)
    heatmap_url = encode_bgr_to_data_url(blended, fmt="png")

    overlay = img_after.copy()
    mask_tint = np.zeros_like(img_after)
    mask_tint[cleaned_mask > 0] = (0, 140, 255)
    overlay = cv2.addWeighted(overlay, 0.78, mask_tint, 0.35, 0)
    for reg in regions:
        rx = int(reg["xPct"] / 100.0 * w)
        ry = int(reg["yPct"] / 100.0 * h)
        rw = int(reg["widthPct"] / 100.0 * w)
        rh = int(reg["heightPct"] / 100.0 * h)
        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (56, 189, 248), 2)
        label = f"#{reg['id']} ({reg['areaPct']}%)"
        cv2.rectangle(overlay, (rx, max(0, ry - 18)), (min(w, rx + 96), ry), (15, 23, 42), -1)
        cv2.putText(
            overlay, label, (rx + 4, max(13, ry - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (248, 250, 252), 1, cv2.LINE_AA,
        )
    overlay_url = encode_bgr_to_data_url(overlay, fmt="png")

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
    provider_id: str,
    before_query: SatelliteQuery,
    after_query: SatelliteQuery,
    before_img: Dict[str, Any],
    after_img: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Compute pixel-aligned ΔNDVI and ΔNDWI change rasters, hectares, and uncertainty metrics."""
    if not (before_img.get("ndvi") and after_img.get("ndvi")):
        return None

    try:
        from app.services.change_detection_service import compute_seasonal_uncertainty_profile
    except ImportError:
        from backend.app.services.change_detection_service import compute_seasonal_uncertainty_profile

    b_ndvi = before_img["ndvi"].get("mean")
    a_ndvi = after_img["ndvi"].get("mean")
    b_ndwi = before_img["ndwi"].get("mean")
    a_ndwi = after_img["ndwi"].get("mean")

    ndvi_change = round(a_ndvi - b_ndvi, 4) if (a_ndvi is not None and b_ndvi is not None) else None
    ndwi_change = round(a_ndwi - b_ndwi, 4) if (a_ndwi is not None and b_ndwi is not None) else None

    b_grid = get_cached_spectral_grid(
        make_grid_cache_key(provider_id, before_query, before_img["acquisitionDate"])
    )
    a_grid = get_cached_spectral_grid(
        make_grid_cache_key(provider_id, after_query, after_img["acquisitionDate"])
    )

    veg_gain_pct: Optional[float] = None
    veg_loss_pct: Optional[float] = None
    water_gain_pct: Optional[float] = None
    water_loss_pct: Optional[float] = None
    veg_gain_ha: Optional[float] = None
    veg_loss_ha: Optional[float] = None
    water_gain_ha: Optional[float] = None
    water_loss_ha: Optional[float] = None
    valid_ha: Optional[float] = None
    ndvi_change_url: Optional[str] = None
    ndwi_change_url: Optional[str] = None
    common_valid_pct = 100.0

    if b_grid is not None and a_grid is not None:
        common_valid = b_grid["valid"] & a_grid["valid"]
        valid_count = int(np.sum(common_valid))
        common_valid_pct = round(valid_count / max(1, int(common_valid.size)) * 100.0, 2)

    uncertainty = compute_seasonal_uncertainty_profile(
        before_img["acquisitionDate"],
        after_img["acquisitionDate"],
        before_cloud_pct=before_img.get("cloudCoverPct"),
        after_cloud_pct=after_img.get("cloudCoverPct"),
        common_valid_pct=common_valid_pct,
        same_scene=before_img.get("sceneId") == after_img.get("sceneId"),
    )
    thresh_ndvi = uncertainty["noiseDeadbandNdvi"]
    thresh_ndwi = uncertainty["noiseDeadbandNdwi"]

    if b_grid is not None and a_grid is not None:
        common_valid = b_grid["valid"] & a_grid["valid"]
        valid_count = int(np.sum(common_valid))
        d_ndvi = (a_grid["ndvi"] - b_grid["ndvi"]).astype(np.float32)
        d_ndwi = (a_grid["ndwi"] - b_grid["ndwi"]).astype(np.float32)

        west, south, east, north = before_query.bbox
        import math
        mid_lat = (south + north) / 2.0
        width_m = max(10.0, (east - west) * 111320.0 * max(0.1, math.cos(math.radians(mid_lat))))
        height_m = max(10.0, (north - south) * 110540.0)
        pixel_area_ha = (width_m * height_m / max(1, int(common_valid.size))) / 10000.0

        if valid_count > 0:
            vg_px = int(np.sum(common_valid & (d_ndvi >= thresh_ndvi)))
            vl_px = int(np.sum(common_valid & (d_ndvi <= -thresh_ndvi)))
            wg_px = int(np.sum(common_valid & (d_ndwi >= thresh_ndwi)))
            wl_px = int(np.sum(common_valid & (d_ndwi <= -thresh_ndwi)))

            veg_gain_pct = round(vg_px / valid_count * 100.0, 2)
            veg_loss_pct = round(vl_px / valid_count * 100.0, 2)
            water_gain_pct = round(wg_px / valid_count * 100.0, 2)
            water_loss_pct = round(wl_px / valid_count * 100.0, 2)

            valid_ha = round(valid_count * pixel_area_ha, 3)
            veg_gain_ha = round(vg_px * pixel_area_ha, 3)
            veg_loss_ha = round(vl_px * pixel_area_ha, 3)
            water_gain_ha = round(wg_px * pixel_area_ha, 3)
            water_loss_ha = round(wl_px * pixel_area_ha, 3)

        d_ndvi_up = cv2.resize(d_ndvi, (512, 512), interpolation=cv2.INTER_NEAREST)
        d_ndwi_up = cv2.resize(d_ndwi, (512, 512), interpolation=cv2.INTER_NEAREST)
        valid_up = cv2.resize(common_valid.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
        ndvi_change_url = render_index_delta_heatmap(d_ndvi_up, valid_up, mode="ndvi")
        ndwi_change_url = render_index_delta_heatmap(d_ndwi_up, valid_up, mode="ndwi")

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
        "vegetationGainHectares": veg_gain_ha,
        "vegetationLossHectares": veg_loss_ha,
        "waterGainHectares": water_gain_ha,
        "waterLossHectares": water_loss_ha,
        "validComparedHectares": valid_ha,
        "uncertainty": uncertainty,
        "ndviChangeImageDataUrl": ndvi_change_url,
        "ndwiChangeImageDataUrl": ndwi_change_url,
        "changeClassification": classification,
    }


def _compare_single_provider(
    provider_id: str,
    before_query: SatelliteQuery,
    after_query: SatelliteQuery,
) -> Dict[str, Any]:
    """Fetch before and after imagery through a unified provider and run change detection."""
    impl = provider_registry.get(provider_id)
    with ThreadPoolExecutor(max_workers=2) as pool:
        before_fut = pool.submit(impl.fetch_image, before_query)
        after_fut = pool.submit(impl.fetch_image, after_query)
        before_img = before_fut.result()
        after_img = after_fut.result()

    visual_change = _run_visual_change_detection(before_img["imageDataUrl"], after_img["imageDataUrl"])
    spectral_delta = _compute_spectral_change_analysis(
        provider_id, before_query, after_query, before_img, after_img
    )

    return {
        "provider": provider_id,
        "providerName": before_img["providerName"],
        "resolution": before_img["resolution"],
        "before": before_img,
        "after": after_img,
        "comparison": {
            **visual_change,
            "sameSnapshot": before_img.get("sceneId") == after_img.get("sceneId"),
            "spectralDelta": spectral_delta,
        },
    }


def compare_satellite_imagery(
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    before_date: Optional[str] = None,
    after_date: Optional[str] = None,
    provider: str = "both",
    radius_km: float = 2.0,
    zoom: Optional[int] = None,
    max_cloud: float = 25.0,
    resolution_m: float = 10.0,
    bbox: Optional[Union[str, Sequence[float]]] = None,
    before_start_date: Optional[str] = None,
    before_end_date: Optional[str] = None,
    after_start_date: Optional[str] = None,
    after_end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare before-and-after satellite imagery across one or more registered
    providers using unified query parameters.
    """
    selected = provider_registry.resolve_selection(provider)

    before_query = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        date=before_date,
        start_date=before_start_date,
        end_date=before_end_date,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
        zoom=zoom,
    )
    after_query = build_satellite_query(
        lat=lat,
        lng=lng,
        bbox=bbox,
        date=after_date,
        start_date=after_start_date,
        end_date=after_end_date,
        radius_km=radius_km,
        max_cloud=max_cloud,
        resolution_m=resolution_m,
        zoom=zoom,
    )

    results: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        future_map = {
            pid: pool.submit(_compare_single_provider, pid, before_query, after_query)
            for pid in selected
        }
        for pid, fut in future_map.items():
            try:
                results[pid] = fut.result()
            except Exception as exc:
                errors[pid] = str(exc)

    if not results:
        combined_err = "; ".join(f"{k}: {v}" for k, v in errors.items())
        raise RuntimeError(f"All satellite providers failed: {combined_err}")

    return {
        "lat": before_query.lat,
        "lng": before_query.lng,
        "bbox": before_query.bbox,
        "beforeDate": before_query.requested_date,
        "afterDate": after_query.requested_date,
        "radiusKm": before_query.radius_km,
        "maxCloudPct": before_query.max_cloud,
        "resolutionMeters": before_query.resolution_m,
        "providers": results,
        "errors": errors or None,
    }


def geocode_location(query: str) -> List[Dict[str, Any]]:
    """
    Resolve a village/watershed/place name to geographic coordinates.
    Checks curated Indian watershed sites first, then queries OpenStreetMap Nominatim.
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
        resp = request_with_retry(
            "GET",
            NOMINATIM_SEARCH_URL,
            provider="nominatim",
            timeout_s=8.0,
            max_retries=1,
            params={"q": q, "format": "json", "limit": 5},
            headers={"User-Agent": "JalDrishti-Watershed-Monitor/1.1"},
        )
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
