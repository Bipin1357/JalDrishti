/**
 * Frontend Satellite Imagery API Client & Validation Utilities.
 */

export function parseCoordinates(gpsStr) {
  if (!gpsStr) return [18.9186, 74.4172];
  const cleaned = String(gpsStr).replace(/[^\d.,\-\s]/g, '').trim();
  const parts = cleaned.split(/[,\s]+/).map(Number).filter((n) => !isNaN(n));
  if (parts.length >= 2) {
    const [lat, lng] = parts;
    if (lat >= -90 && lat <= 90 && lng >= -180 && lng <= 180) {
      return [lat, lng];
    }
  }
  return [18.9186, 74.4172];
}

export function validateLatLng(lat, lng) {
  const nLat = Number(lat);
  const nLng = Number(lng);
  if (isNaN(nLat) || isNaN(nLng)) {
    return 'Latitude and longitude must be valid numbers.';
  }
  if (nLat < -90 || nLat > 90) {
    return 'Latitude must be between -90 and 90 degrees.';
  }
  if (nLng < -180 || nLng > 180) {
    return 'Longitude must be between -180 and 180 degrees.';
  }
  return null;
}

export function validateBboxString(bboxStr) {
  if (!bboxStr || !bboxStr.trim()) return { bbox: null, error: null };
  const parts = bboxStr.split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  if (parts.length !== 4 || parts.some((n) => isNaN(n))) {
    return { bbox: null, error: 'Bounding box must be 4 comma-separated numbers: west,south,east,north.' };
  }
  const [west, south, east, north] = parts;
  if (west < -180 || east > 180 || west >= east) {
    return { bbox: null, error: 'Bounding box longitudes must satisfy -180 <= west < east <= 180.' };
  }
  if (south < -90 || north > 90 || south >= north) {
    return { bbox: null, error: 'Bounding box latitudes must satisfy -90 <= south < north <= 90.' };
  }
  return { bbox: [west, south, east, north], error: null };
}

export function validateDateRange(startDate, endDate) {
  if (!startDate || !endDate) {
    return 'Both start date and end date are required.';
  }
  if (startDate > endDate) {
    return 'Start date must be on or before end date.';
  }
  return null;
}

async function parseJsonOrThrow(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Backend returned HTTP ${response.status}`);
  }
  return data;
}

/**
 * Search available satellite acquisitions for coordinates, bbox, or GeoJSON boundary.
 */
export async function searchAvailableAcquisitions(apiBase, {
  lat,
  lng,
  bbox = null,
  geometry = null,
  startDate,
  endDate,
  provider = 'copernicus_cdse',
  radiusKm = 1.5,
  maxCloud = 25,
  resolutionM = 10,
}) {
  if (geometry) {
    const res = await fetch(`${apiBase}/api/satellite/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        lat: Number(lat),
        lng: Number(lng),
        bbox,
        geometry,
        start_date: startDate,
        end_date: endDate,
        provider,
        radius_km: Number(radiusKm),
        max_cloud: Number(maxCloud),
        resolution_m: Number(resolutionM),
      }),
    });
    return parseJsonOrThrow(res);
  }

  const params = new URLSearchParams({
    lat: String(lat),
    lng: String(lng),
    start_date: startDate,
    end_date: endDate,
    provider,
    radius_km: String(radiusKm),
    max_cloud: String(maxCloud),
    resolution_m: String(resolutionM),
  });
  if (bbox) {
    params.set('bbox', Array.isArray(bbox) ? bbox.join(',') : String(bbox));
  }
  const res = await fetch(`${apiBase}/api/satellite/search?${params.toString()}`);
  return parseJsonOrThrow(res);
}

/**
 * Fetch a satellite image for a point location, bbox, or GeoJSON boundary.
 */
export async function fetchLocationSatelliteImage(apiBase, {
  lat,
  lng,
  bbox = null,
  geometry = null,
  date = null,
  startDate = null,
  endDate = null,
  provider = 'copernicus_cdse',
  radiusKm = 1.5,
  maxCloud = 25,
  resolutionM = 10,
}) {
  if (geometry) {
    const res = await fetch(`${apiBase}/api/satellite/fetch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        lat: Number(lat),
        lng: Number(lng),
        bbox,
        geometry,
        date,
        start_date: startDate,
        end_date: endDate,
        provider,
        radius_km: Number(radiusKm),
        max_cloud: Number(maxCloud),
        resolution_m: Number(resolutionM),
      }),
    });
    return parseJsonOrThrow(res);
  }

  const params = new URLSearchParams({
    lat: String(lat),
    lng: String(lng),
    provider,
    radius_km: String(radiusKm),
    max_cloud: String(maxCloud),
    resolution_m: String(resolutionM),
  });
  if (date) params.set('date', date);
  if (startDate) params.set('start_date', startDate);
  if (endDate) params.set('end_date', endDate);
  if (bbox) {
    params.set('bbox', Array.isArray(bbox) ? bbox.join(',') : String(bbox));
  }
  const res = await fetch(`${apiBase}/api/satellite/fetch?${params.toString()}`);
  return parseJsonOrThrow(res);
}
