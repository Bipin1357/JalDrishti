"""
Scientific McFeeters Sentinel-2 NDWI Calculation, Raster Alignment & Georeferenced Visualization Service.

Implements McFeeters (1996) Normalized Difference Water Index strictly from Sentinel-2 Level-2A
10m spectral bands B03 (Green, 560 nm) and B08 (NIR, 842 nm):
    NDWI = (B03 - B08) / (B03 + B08)

Scientific Distinction from MNDWI (Xu 2006):
- McFeeters NDWI uses B03 (Green, 10m) and B08 (NIR, 10m): ideal for native 10m water delineation
  in rural reservoirs, check dams, and vegetated catchments without resampling coarse SWIR bands.
- Xu MNDWI substitutes B11 (SWIR-1, 20m) for B08 (NIR): better suppresses dense urban built-up noise,
  whereas McFeeters NDWI maintains native 10m boundary sharpness for rural watershed storage assets.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.transform import Affine, array_bounds, from_bounds as transform_from_bounds
from rasterio.warp import transform_bounds

try:
    from app.services.indices import calculate_ndwi
    from app.services.ndvi_service import MissingBandDataError
    from app.services.satellite_providers import (
        CDSE_DEFAULT_PROCESS_URL,
        CopernicusCDSEProvider,
        EarthSearchSentinel2Provider,
        IMAGE_CACHE_TTL_S,
        SatelliteQuery,
        SceneNotFoundError,
        _CDSE_EVALSCRIPT,
        _extract_band_reflectance,
        build_satellite_query,
        encode_bgr_to_data_url,
        provider_registry,
        render_index_delta_heatmap,
        request_with_retry,
    )
    from app.services.spectral_raster import (
        align_band_pair,
        compute_basic_raster_stats,
        export_float32_geotiff_bytes,
        read_cog_band_georeferenced,
        render_rgba_lut_data_url,
        reproject_index_to_wgs84,
    )
except ImportError:
    from backend.app.services.indices import calculate_ndwi
    from backend.app.services.ndvi_service import MissingBandDataError
    from backend.app.services.satellite_providers import (
        CDSE_DEFAULT_PROCESS_URL,
        CopernicusCDSEProvider,
        EarthSearchSentinel2Provider,
        IMAGE_CACHE_TTL_S,
        SatelliteQuery,
        SceneNotFoundError,
        _CDSE_EVALSCRIPT,
        _extract_band_reflectance,
        build_satellite_query,
        encode_bgr_to_data_url,
        provider_registry,
        render_index_delta_heatmap,
        request_with_retry,
    )
    from backend.app.services.spectral_raster import (
        align_band_pair,
        compute_basic_raster_stats,
        export_float32_geotiff_bytes,
        read_cog_band_georeferenced,
        render_rgba_lut_data_url,
        reproject_index_to_wgs84,
    )


NDWI_LEGEND_CLASSES: List[Dict[str, Any]] = [
    {
        "key": "dry_upland",
        "label": "Dry Upland / Dense Canopy",
        "rangeLabel": "< -0.30",
        "min": -1.0,
        "max": -0.30,
        "color": "#9b694b",
    },
    {
        "key": "low_moisture",
        "label": "Bare Soil / Low Moisture",
        "rangeLabel": "-0.30 – -0.05",
        "min": -0.30,
        "max": -0.05,
        "color": "#b8ab96",
    },
    {
        "key": "wet_margin",
        "label": "Moist Margin / Wetland Soil",
        "rangeLabel": "-0.05 – 0.05",
        "min": -0.05,
        "max": 0.05,
        "color": "#67e8f9",
    },
    {
        "key": "shallow_water",
        "label": "Shallow / Turbid Surface Water",
        "rangeLabel": "0.05 – 0.25",
        "min": 0.05,
        "max": 0.25,
        "color": "#38bdf8",
    },
    {
        "key": "open_water",
        "label": "Open / Deep Surface Water",
        "rangeLabel": "0.25 – 1.00",
        "min": 0.25,
        "max": 1.0,
        "color": "#0f4bb9",
    },
]

# Piecewise BGR ramp stops aligned with NDWI_LEGEND_CLASSES
NDWI_BGR_STOPS: List[Tuple[float, Tuple[int, int, int]]] = [
    (-0.55, (75, 105, 155)),   # Dry upland / dense vegetation (#9b694b)
    (-0.18, (150, 171, 184)),  # Bare soil / low moisture (#b8ab96)
    (0.00, (249, 232, 103)),   # Moist margin transition (#67e8f9)
    (0.15, (248, 189, 56)),    # Shallow surface water (#38bdf8)
    (0.45, (185, 75, 15)),     # Open / deep surface water (#0f4bb9)
]

NDWI_VS_MNDWI_DISTINCTION: Dict[str, Any] = {
    "indexType": "McFeeters NDWI (1996)",
    "ndwiFormula": "NDWI = (B03 - B08) / (B03 + B08)",
    "ndwiBands": "Green (B03, 560 nm, 10m) & NIR (B08, 842 nm, 10m)",
    "mndwiFormula": "MNDWI = (B03 - B11) / (B03 + B11)",
    "mndwiBands": "Green (B03, 10m) & SWIR-1 (B11, 1610 nm, 20m)",
    "summary": (
        "This module computes McFeeters NDWI using 10m Sentinel-2 Green (B03) and NIR (B08) bands. "
        "Unlike Xu's MNDWI (which swaps NIR B08 for 20m SWIR B11 to suppress urban built-up glare), "
        "McFeeters NDWI preserves full 10m spatial detail for rural water bodies, check dams, and riparian margins."
    ),
}

_ndwi_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_ndwi_geotiff_cache: Dict[str, Tuple[float, bytes]] = {}


def compute_ndwi_statistics_and_classes(ndwi: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, float], float, str]:
    """Compute NDWI statistics, 5-class surface water distribution, water % (>0), and summary."""
    stats, valid_vals = compute_basic_raster_stats(ndwi)
    valid_count = int(valid_vals.size)

    if valid_count == 0:
        empty = {item["key"]: 0.0 for item in NDWI_LEGEND_CLASSES}
        return stats, empty, 0.0, "Insufficient Valid Pixels (Masked / Cloudy)"

    dry = valid_vals < -0.30
    low = (valid_vals >= -0.30) & (valid_vals < -0.05)
    wet = (valid_vals >= -0.05) & (valid_vals < 0.05)
    shallow = (valid_vals >= 0.05) & (valid_vals < 0.25)
    deep = valid_vals >= 0.25

    breakdown = {
        "dry_upland": round(float(np.sum(dry) / valid_count * 100.0), 2),
        "low_moisture": round(float(np.sum(low) / valid_count * 100.0), 2),
        "wet_margin": round(float(np.sum(wet) / valid_count * 100.0), 2),
        "shallow_water": round(float(np.sum(shallow) / valid_count * 100.0), 2),
        "open_water": round(float(np.sum(deep) / valid_count * 100.0), 2),
    }
    water_extent_pct = round(float(np.sum(valid_vals > 0.0) / valid_count * 100.0), 2)
    mean_val = float(stats["mean"])

    if water_extent_pct >= 15.0 or mean_val >= 0.15:
        assessment = "Significant Open Surface Water Present"
    elif water_extent_pct >= 3.0 or mean_val >= -0.05:
        assessment = "Moderate Water Storage / Moist Riparian Margins"
    elif mean_val >= -0.25:
        assessment = "Low Surface Water / Transitional Moisture"
    else:
        assessment = "Dry Upland / Dense Vegetative Canopy"

    return stats, breakdown, water_extent_pct, assessment


def compute_georeferenced_ndwi_from_bands(
    b03_arr: np.ndarray,
    b03_transform: Affine,
    b03_crs: Any,
    b08_arr: np.ndarray,
    b08_transform: Affine,
    b08_crs: Any,
    *,
    b03_nodata: Optional[float] = None,
    b08_nodata: Optional[float] = None,
    reproject_to_wgs84: bool = False,
) -> Dict[str, Any]:
    """
    Spatially align Sentinel-2 B03 (Green) & B08 (NIR), compute McFeeters NDWI,
    and produce georeferenced GeoTIFF bytes, RGBA heatmap, and water statistics.
    """
    aligned_b03, aligned_b08, nodata_mask, alignment_info = align_band_pair(
        b03_arr,
        b03_transform,
        b03_crs,
        b08_arr,
        b08_transform,
        b08_crs,
        primary_nodata=b03_nodata,
        secondary_nodata=b08_nodata,
        primary_label="B03",
        secondary_label="B08",
    )

    ndwi = calculate_ndwi(
        b03=aligned_b03,
        b08=aligned_b08,
        nodata_mask=nodata_mask,
        clamp_range=(-1.0, 1.0),
        fill_value=float("nan"),
    )

    out_transform = b03_transform
    out_crs = CRS.from_user_input(b03_crs)
    if reproject_to_wgs84:
        ndwi, out_transform, out_crs, did_reproj = reproject_index_to_wgs84(
            ndwi, out_transform, out_crs, clamp_range=(-1.0, 1.0)
        )
        alignment_info["reprojected"] = alignment_info["reprojected"] or did_reproj

    h, w = ndwi.shape
    native_bounds = array_bounds(h, w, out_transform)
    if out_crs == CRS.from_epsg(4326):
        wgs84_bbox = [round(float(v), 6) for v in native_bounds]
    else:
        wgs84_bbox = [round(float(v), 6) for v in transform_bounds(out_crs, "EPSG:4326", *native_bounds)]

    stats, breakdown, water_pct, assessment = compute_ndwi_statistics_and_classes(ndwi)
    geotiff_bytes = export_float32_geotiff_bytes(
        ndwi,
        out_transform,
        out_crs,
        description="McFeeters Sentinel-2 NDWI (B03 - B08) / (B03 + B08)",
    )

    upscaled = cv2.resize(ndwi, (512, 512), interpolation=cv2.INTER_NEAREST)
    ndwi_png_url = render_rgba_lut_data_url(upscaled, NDWI_BGR_STOPS)

    return {
        "ndwiArray": ndwi,
        "stats": stats,
        "waterDistribution": breakdown,
        "waterSurfacePct": water_pct,
        "waterAssessment": assessment,
        "ndwiImageDataUrl": ndwi_png_url,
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


def _extract_sentinel2_scene_ndwi(
    query: SatelliteQuery,
    provider_id: str = "sentinel2",
) -> Tuple[Dict[str, Any], bytes, np.ndarray]:
    """
    Fetch genuine Sentinel-2 B03 (Green) & B08 (NIR) spectral bands and compute
    a georeferenced McFeeters NDWI product. Never classifies water from RGB.
    """
    pid = (provider_id or "sentinel2").strip().lower()
    if pid == "esri_wayback":
        raise MissingBandDataError(
            "Esri World Imagery Wayback provides 3-band RGB optical mosaics only and does not include "
            "Sentinel-2 B03 (Green) or B08 (NIR) spectral bands required for McFeeters NDWI.",
            provider=pid,
            missing_bands=["B03", "B08"],
        )

    eff_res = 10.0 if query.resolution_m <= 15 else (20.0 if query.resolution_m <= 40 else 60.0)
    band_size = 256 if eff_res <= 20 else 128

    if pid == "copernicus_cdse":
        cdse = provider_registry.get("copernicus_cdse")
        assert isinstance(cdse, CopernicusCDSEProvider)
        if not cdse.is_authenticated_configured():
            raise MissingBandDataError(
                "Copernicus CDSE unauthenticated mode returns RGB quicklooks without B03 (Green) or B08 (NIR) bands. "
                "Configure CDSE_CLIENT_ID & CDSE_CLIENT_SECRET or select 'sentinel2' for genuine McFeeters NDWI.",
                provider=pid,
                missing_bands=["B03", "B08"],
            )
        cdse_res = cdse.fetch_image(query)
        features = cdse._search_stac_raw(query, limit=6)
        best_scene = features[0] if features else None
        west, south, east, north = query.bbox

        import math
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
                arr = src.read()  # [B02, B03, B04, B08, dataMask]
                src_transform = src.transform
                src_crs = src.crs or "EPSG:4326"
        green = np.clip(arr[1], 0.0, 2.0).astype(np.float32)
        nir = np.clip(arr[3], 0.0, 2.0).astype(np.float32)
        mask_invalid = arr[4] <= 0
        green[mask_invalid] = np.nan
        nir[mask_invalid] = np.nan

        ndwi_prod = compute_georeferenced_ndwi_from_bands(
            green, src_transform, src_crs, nir, src_transform, src_crs, reproject_to_wgs84=True
        )
        payload = {
            "provider": pid,
            "providerName": cdse.provider_name,
            "sceneId": best_scene["id"] if best_scene else cdse_res["sceneId"],
            "acquisitionDate": cdse_res["acquisitionDate"],
            "acquisitionDatetime": cdse_res["acquisitionDatetime"],
            "cloudCoverPct": cdse_res["cloudCoverPct"],
            "lat": query.lat,
            "lng": query.lng,
            "resolutionMeters": eff_res,
            "indexName": "McFeeters NDWI",
            "formula": "NDWI = (B03 - B08) / (B03 + B08)",
            "spectralDistinction": NDWI_VS_MNDWI_DISTINCTION,
            "bandProvenance": {
                "greenBand": "B03 (10m Sentinel-2 Green)",
                "nirBand": "B08 (10m Sentinel-2 NIR)",
                "sourceMode": "oauth_process_api",
                "missingBands": [],
            },
            "ndwi": ndwi_prod["stats"],
            "waterDistribution": ndwi_prod["waterDistribution"],
            "waterSurfacePct": ndwi_prod["waterSurfacePct"],
            "waterAssessment": ndwi_prod["waterAssessment"],
            "legend": NDWI_LEGEND_CLASSES,
            "georeference": ndwi_prod["georeference"],
            "alignment": ndwi_prod["alignment"],
            "ndwiImageDataUrl": ndwi_prod["ndwiImageDataUrl"],
            "trueColorImageDataUrl": cdse_res["imageDataUrl"],
            "assetReferences": cdse_res["assetReferences"],
        }
        return payload, ndwi_prod["geotiffBytes"], ndwi_prod["ndwiArray"]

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
    nir_asset = assets.get("nir")
    missing: List[str] = []
    if not green_asset or not green_asset.get("href"):
        missing.append("B03 (green)")
    if not nir_asset or not nir_asset.get("href"):
        missing.append("B08 (nir)")
    if missing:
        raise MissingBandDataError(
            f"Sentinel-2 scene '{feat['id']}' is missing required spectral band assets: {', '.join(missing)}. "
            "McFeeters NDWI cannot be computed without genuine B03 and B08 bands.",
            provider=s2.provider_id,
            missing_bands=missing,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        grn_fut = pool.submit(read_cog_band_georeferenced, green_asset["href"], query.bbox, band_size)
        nir_fut = pool.submit(read_cog_band_georeferenced, nir_asset["href"], query.bbox, band_size)
        raw_green, grn_tf, grn_crs, grn_nd = grn_fut.result()
        raw_nir, nir_tf, nir_crs, nir_nd = nir_fut.result()

    grn_invalid = (raw_green <= 0) | (~np.isfinite(raw_green))
    if grn_nd is not None and not np.isnan(grn_nd):
        grn_invalid |= raw_green == grn_nd
    nir_invalid = (raw_nir <= 0) | (~np.isfinite(raw_nir))
    if nir_nd is not None and not np.isnan(nir_nd):
        nir_invalid |= raw_nir == nir_nd

    green_refl = _extract_band_reflectance(raw_green, green_asset)
    nir_refl = _extract_band_reflectance(raw_nir, nir_asset)
    green_refl[grn_invalid] = np.nan
    nir_refl[nir_invalid] = np.nan

    ndwi_prod = compute_georeferenced_ndwi_from_bands(
        green_refl,
        grn_tf,
        grn_crs,
        nir_refl,
        nir_tf,
        nir_crs,
        b03_nodata=np.nan,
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
        "indexName": "McFeeters NDWI",
        "formula": "NDWI = (B03 - B08) / (B03 + B08)",
        "spectralDistinction": NDWI_VS_MNDWI_DISTINCTION,
        "bandProvenance": {
            "greenBand": "B03 (10m Sentinel-2 Green)",
            "nirBand": "B08 (10m Sentinel-2 NIR)",
            "sourceMode": "public_stac_cog",
            "missingBands": [],
        },
        "ndwi": ndwi_prod["stats"],
        "waterDistribution": ndwi_prod["waterDistribution"],
        "waterSurfacePct": ndwi_prod["waterSurfacePct"],
        "waterAssessment": ndwi_prod["waterAssessment"],
        "legend": NDWI_LEGEND_CLASSES,
        "georeference": ndwi_prod["georeference"],
        "alignment": ndwi_prod["alignment"],
        "ndwiImageDataUrl": ndwi_prod["ndwiImageDataUrl"],
        "assetReferences": s2._extract_asset_refs(feat),
    }
    return payload, ndwi_prod["geotiffBytes"], ndwi_prod["ndwiArray"]


def _cache_key_for_ndwi(query: SatelliteQuery, provider_id: str) -> str:
    return (
        f"ndwi:{provider_id}:{query.lat:.4f}:{query.lng:.4f}:"
        f"{query.bbox[0]:.4f},{query.bbox[1]:.4f},{query.bbox[2]:.4f},{query.bbox[3]:.4f}:"
        f"{query.start_date}:{query.end_date}:{query.max_cloud:.0f}:{query.resolution_m:.0f}"
    )


def analyze_location_ndwi(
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
    """Compute location-specific McFeeters NDWI from Sentinel-2 B03 & B08 bands."""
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
    key = _cache_key_for_ndwi(query, provider)
    now_ts = time.time()
    cached = _ndwi_cache.get(key)
    if cached and (now_ts - cached[0]) < IMAGE_CACHE_TTL_S:
        return cached[1]

    payload, geotiff_bytes, _ = _extract_sentinel2_scene_ndwi(query, provider_id=provider)
    payload["geotiffDownloadUrl"] = (
        f"/api/ndwi/raster?lat={query.lat}&lng={query.lng}"
        f"&start_date={query.start_date}&end_date={query.end_date}"
        f"&radius_km={query.radius_km}&max_cloud={query.max_cloud}"
        f"&resolution_m={query.resolution_m}&provider={payload['provider']}"
        f"&bbox={','.join(str(x) for x in query.bbox)}"
    )
    _ndwi_cache[key] = (now_ts, payload)
    _ndwi_geotiff_cache[key] = (now_ts, geotiff_bytes)
    try:
        try:
            from app.services.supabase_db import persist_spectral_index_record
        except ImportError:
            from backend.app.services.supabase_db import persist_spectral_index_record
        persist_spectral_index_record(
            index_type="ndwi",
            formula=payload.get("formula", "NDWI = (B03 - B08) / (B03 + B08)"),
            provider=payload.get("provider", provider),
            acquisition_date=payload.get("acquisitionDate"),
            lat=query.lat,
            lng=query.lng,
            bbox=payload.get("georeference", {}).get("bbox") or list(query.bbox),
            stats=payload.get("ndwi", {}),
            water_surface_pct=payload.get("waterSurfacePct"),
            summary={"waterDistribution": payload.get("waterDistribution"), "waterAssessment": payload.get("waterAssessment")},
            raster_bytes=geotiff_bytes,
            overlay_image_base64=payload.get("ndwiImageDataUrl"),
        )
    except Exception:
        pass
    return payload


def export_location_ndwi_geotiff(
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
    """Return (geotiff_bytes, filename) for a georeferenced McFeeters NDWI raster."""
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
    key = _cache_key_for_ndwi(query, provider)
    now_ts = time.time()
    cached_tif = _ndwi_geotiff_cache.get(key)
    cached_meta = _ndwi_cache.get(key)
    if cached_tif and (now_ts - cached_tif[0]) < IMAGE_CACHE_TTL_S:
        acq = cached_meta[1]["acquisitionDate"] if cached_meta else query.requested_date
        return cached_tif[1], f"jaldrishti_ndwi_{query.lat:.4f}_{query.lng:.4f}_{acq}.tif"

    payload, geotiff_bytes, _ = _extract_sentinel2_scene_ndwi(query, provider_id=provider)
    _ndwi_cache[key] = (now_ts, payload)
    _ndwi_geotiff_cache[key] = (now_ts, geotiff_bytes)
    fname = f"jaldrishti_ndwi_{query.lat:.4f}_{query.lng:.4f}_{payload['acquisitionDate']}.tif"
    return geotiff_bytes, fname


def compare_historical_ndwi(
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
    """Compare historical McFeeters Sentinel-2 NDWI rasters on a synchronized geographic grid."""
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
        f_before = pool.submit(_extract_sentinel2_scene_ndwi, q_before, provider)
        f_after = pool.submit(_extract_sentinel2_scene_ndwi, q_after, provider)
        before_payload, before_tif, before_arr = f_before.result()
        after_payload, after_tif, after_arr = f_after.result()

    if before_arr.shape != after_arr.shape:
        after_arr = cv2.resize(after_arr, (before_arr.shape[1], before_arr.shape[0]), interpolation=cv2.INTER_NEAREST)

    valid_both = np.isfinite(before_arr) & np.isfinite(after_arr)
    delta = np.full(before_arr.shape, np.nan, dtype=np.float32)
    delta[valid_both] = after_arr[valid_both] - before_arr[valid_both]

    delta_up = cv2.resize(np.where(valid_both, delta, 0.0), (512, 512), interpolation=cv2.INTER_NEAREST)
    valid_up = cv2.resize(valid_both.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    delta_heatmap_url = render_index_delta_heatmap(delta_up, valid_up, "ndwi")

    mean_before = before_payload["ndwi"]["mean"]
    mean_after = after_payload["ndwi"]["mean"]
    mean_change = round(float(mean_after - mean_before), 4) if (mean_before is not None and mean_after is not None) else None
    valid_cnt = int(np.sum(valid_both))
    water_gain_pct = round(float(np.sum(valid_both & (delta >= 0.08)) / max(1, valid_cnt) * 100.0), 2) if valid_cnt else 0.0
    water_loss_pct = round(float(np.sum(valid_both & (delta <= -0.08)) / max(1, valid_cnt) * 100.0), 2) if valid_cnt else 0.0

    k_b = _cache_key_for_ndwi(q_before, provider)
    k_a = _cache_key_for_ndwi(q_after, provider)
    now_ts = time.time()
    _ndwi_geotiff_cache[k_b] = (now_ts, before_tif)
    _ndwi_geotiff_cache[k_a] = (now_ts, after_tif)

    before_payload["geotiffDownloadUrl"] = (
        f"/api/ndwi/raster?lat={q_before.lat}&lng={q_before.lng}"
        f"&start_date={q_before.start_date}&end_date={q_before.end_date}"
        f"&radius_km={q_before.radius_km}&max_cloud={q_before.max_cloud}"
        f"&resolution_m={q_before.resolution_m}&provider={before_payload['provider']}"
        f"&bbox={','.join(str(x) for x in q_before.bbox)}"
    )
    after_payload["geotiffDownloadUrl"] = (
        f"/api/ndwi/raster?lat={q_after.lat}&lng={q_after.lng}"
        f"&start_date={q_after.start_date}&end_date={q_after.end_date}"
        f"&radius_km={q_after.radius_km}&max_cloud={q_after.max_cloud}"
        f"&resolution_m={q_after.resolution_m}&provider={after_payload['provider']}"
        f"&bbox={','.join(str(x) for x in q_after.bbox)}"
    )

    return {
        "location": {"lat": q_before.lat, "lng": q_before.lng, "bbox": q_before.bbox},
        "indexName": "McFeeters NDWI",
        "formula": "NDWI = (B03 - B08) / (B03 + B08)",
        "spectralDistinction": NDWI_VS_MNDWI_DISTINCTION,
        "before": before_payload,
        "after": after_payload,
        "delta": {
            "meanChange": mean_change,
            "waterGainPct": water_gain_pct,
            "waterLossPct": water_loss_pct,
            "deltaHeatmapDataUrl": delta_heatmap_url,
            "summary": (
                f"Surface Water Expansion (+{water_gain_pct}% area)"
                if (mean_change or 0.0) >= 0.05
                else (
                    f"Surface Water Contraction (-{water_loss_pct}% area)"
                    if (mean_change or 0.0) <= -0.05
                    else "Stable Surface Water Extent"
                )
            ),
        },
        "legend": NDWI_LEGEND_CLASSES,
    }
