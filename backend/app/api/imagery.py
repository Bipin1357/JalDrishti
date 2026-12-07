"""Location-based Sentinel-2 imagery service."""
from datetime import date, timedelta
from math import cos, radians
import os




from ..services import copernicus_imagery as copernicus

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=["Imagery"])


class Comparison(BaseModel):
    latitude: float = Field(gt=-89, lt=89, allow_inf_nan=False)
    longitude: float = Field(gt=-180, lt=180, allow_inf_nan=False)
    use_both_providers: bool = True
    before: date
    after: date


def location_bounds(latitude, longitude):
    half_latitude = 1 / 111.32
    half_longitude = half_latitude / cos(radians(latitude))
    bounds = [
        longitude - half_longitude, latitude - half_latitude,
        longitude + half_longitude, latitude + half_latitude,
    ]
    if bounds[0] < -180 or bounds[2] > 180:
        raise ValueError("The selected area crosses the international date line.")
    return bounds


def preview(region, start, end):
    import ee

    scenes = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
              .filterBounds(region).filterDate(start.isoformat(), end.isoformat())
              .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 30))
              .sort("CLOUDY_PIXEL_PERCENTAGE"))
    if not scenes.limit(1).size().getInfo():
        raise HTTPException(status_code=404, detail="No suitable imagery in the selected date window.")
    scene = ee.Image(scenes.first())
    return {
        "capture_date": scene.date().format("YYYY-MM-dd").getInfo(),
        "source": "Google Earth Engine · Sentinel-2",
        "image_url": scene.visualize(bands=["B4", "B3", "B2"], min=0, max=3000).getThumbURL({
            "region": region, "dimensions": 512, "format": "png", "crs": "EPSG:4326",
        }),
    }


@router.post("/api/imagery/compare")
def compare(request: Comparison):
    if request.before >= request.after or request.before.year < 2017 or request.after >= date.today():
        raise HTTPException(status_code=422, detail="Choose two past dates in chronological order, from 2017 onward.")
    try:
        bounds = location_bounds(request.latitude, request.longitude)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    project = os.getenv("EE_PROJECT_ID")
    if not project:
        raise HTTPException(status_code=503, detail="The Earth Engine project is not configured.")
    try:
        import ee
    except ImportError as error:
        raise HTTPException(status_code=503, detail="Earth Engine SDK is unavailable.") from error
    try:
        ee.Initialize(project=project)
        region = ee.Geometry.Rectangle(bounds, proj="EPSG:4326", geodesic=False)
        # Exclusive upper bound keeps the before and after windows disjoint.
        before_end = min(request.before + timedelta(days=8), request.after)
        before = preview(region, request.before - timedelta(days=7), before_end)
    except ee.EEException as error:
        raise HTTPException(status_code=502, detail="Earth Engine imagery is unavailable. Check the project credentials and permissions.") from error


    after_end = request.after + timedelta(days=8)
    if request.use_both_providers:
        try:
            after = copernicus.preview(bounds, request.after, after_end)
        except KeyError as error:
            if error.args[0] in {"CDSE_CLIENT_ID", "CDSE_CLIENT_SECRET"}:
                raise HTTPException(status_code=503, detail="Copernicus credentials are not configured.") from error
            raise HTTPException(status_code=502, detail="Copernicus returned an incomplete response.") from error
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=502, detail="Copernicus imagery is unavailable.") from error
        if after is None:
            raise HTTPException(status_code=404, detail="No suitable Copernicus imagery in the after window.")
    else:
        try:
            after = preview(region, request.after, after_end)
        except ee.EEException as error:
            raise HTTPException(status_code=502, detail="Earth Engine imagery is unavailable.") from error
    return {"bounds": bounds, "before": before, "after": after}
