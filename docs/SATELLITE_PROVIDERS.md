# JalDrishti Satellite Imagery Providers

## Overview

JalDrishti integrates multiple satellite imagery APIs behind a unified `SatelliteImageryProvider` interface and `SatelliteProviderRegistry` in [`backend/app/services/satellite_providers.py`](../backend/app/services/satellite_providers.py), enabling provider switching and multi-provider before-and-after comparison without changing core application logic.

## Registered Providers

| Provider ID | Source | Auth Mode | Spatial Resolution | Spectral Indices |
|---|---|---|---|---|
| `copernicus_cdse` | Copernicus Data Space Ecosystem (Sentinel-2 L2A) | `oauth_process_api` (with `CDSE_CLIENT_ID` / `CDSE_CLIENT_SECRET`) or `stac_quicklook` fallback | `10m / 20m / 60m` (Process API) or `~320m` (Quicklook) | `NDVI`, `NDWI`, cover breakdown (Process API) |
| `esri_wayback` | Esri World Imagery Wayback | `public_wmts` (no key required) | `~0.6m–10m` (Zoom 12–18) | Optical RGB only (`null` for NDVI/NDWI) |
| `sentinel2` | Element84 Earth Search STAC (Sentinel-2 L2A COGs) | `public_stac` (no key required) | `10m / 20m / 60m` | `NDVI`, `NDWI`, cover breakdown |

## Environment Variables

Configure in `backend/.env` (see [`backend/.env.example`](../backend/.env.example)):

- `CDSE_CLIENT_ID`: Copernicus Data Space Ecosystem OAuth2 Client ID.
- `CDSE_CLIENT_SECRET`: Copernicus Data Space Ecosystem OAuth2 Client Secret.
- `CDSE_TOKEN_URL` *(optional)*: Defaults to `https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token`.
- `CDSE_PROCESS_URL` *(optional)*: Defaults to `https://sh.dataspace.copernicus.eu/api/v1/process`.
- `SATELLITE_REQUEST_TIMEOUT_S` *(optional)*: Per-request timeout in seconds (default `20`).
- `SATELLITE_MAX_RETRIES` *(optional)*: Retry attempts for `429` and `5xx`/network errors (default `3`).

## API Endpoints

Interactive OpenAPI/Swagger documentation is available at `/docs` on the running FastAPI backend.

- `GET /api/satellite/providers` — Lists registered providers, auth readiness, supported resolutions, and watershed presets.
- `GET /api/satellite/search` — Searches scenes by `lat`/`lng` or `bbox`, `date` or `start_date`+`end_date`, `max_cloud`, and `resolution_m`.
- `GET /api/satellite/fetch` — Fetches a single-date image conforming to `SatelliteImageResponse`.
- `GET /api/satellite/compare` — Fetches before/after imagery across one or more providers (`provider=both`, `copernicus_cdse,esri_wayback`, `sentinel2,esri_wayback`, etc.) and computes change metrics.
- `GET /api/satellite/change-detection` — Returns illumination-normalized visual change hotspots, structural edge delta, and Sentinel-2 `ΔNDVI`/`ΔNDWI` classification.
- `GET /api/satellite/geocode?q=...` — Resolves village or watershed names to coordinates.

## Canonical Response Schema (`SatelliteImageResponse`)

Every provider returns the same top-level structure:

`provider`, `providerName`, `authMode`, `resolution`, `resolutionMeters`, `sceneId`, `acquisitionDate`, `acquisitionDatetime`, `requestedDate`, `dateRange`, `cloudCoverPct`, `platform`, `lat`, `lng`, `radiusKm`, `bbox`, `width`, `height`, `imageDataUrl`, `ndviImageDataUrl`, `ndwiImageDataUrl`, `ndvi`, `ndwi`, `coverBreakdown`, `metadata`.

## Error Handling

- `400 Bad Request`: Invalid coordinates, malformed `bbox`, inverted date range, or unknown provider ID.
- `404 Not Found`: No scenes matched the spatial/temporal/cloud filters.
- `429 Too Many Requests`: Upstream rate limit exhausted (`Retry-After` propagated when supplied).
- `502 Bad Gateway`: Upstream service or OAuth2 authentication failure.
- `504 Gateway Timeout`: Upstream provider timed out after configured retries.
