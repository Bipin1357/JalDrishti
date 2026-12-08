import React, { useEffect, useRef, useState } from 'react';

function parseCoords(gpsStr) {
  if (!gpsStr) return [18.9186, 74.4172];
  const cleaned = String(gpsStr).replace(/[^\d.,\-\s]/g, '').trim();
  const parts = cleaned.split(/[,\s]+/).map(Number).filter((n) => !isNaN(n));
  if (parts.length >= 2) {
    const [lat, lng] = parts;
    if (lat >= -85 && lat <= 85 && lng >= -180 && lng <= 180) {
      return [lat, lng];
    }
  }
  return [18.9186, 74.4172];
}

const PRESET_TIMELINES = [
  { label: '5-Yr Change (2019 → 2025)', before: '2019-09-18', after: '2025-02-15' },
  { label: 'Pre vs Post Monsoon (2024)', before: '2024-05-15', after: '2024-11-15' },
  { label: 'Seasonal (2024 → 2025)', before: '2024-02-15', after: '2025-02-15' },
];

const QUICK_SITES = [
  { label: 'Ralegan Siddhi (MH)', lat: 18.9186, lng: 74.4172 },
  { label: 'Kothapally ICRISAT (TS)', lat: 17.3667, lng: 78.1167 },
  { label: 'Hiware Bazar (MH)', lat: 19.0345, lng: 74.5986 },
  { label: 'Nagod, Satna (MP)', lat: 24.5748, lng: 80.8321 },
  { label: 'Arvari Johad, Alwar (RJ)', lat: 27.1856, lng: 76.2418 },
  { label: 'Sukhomajri (HR)', lat: 30.7932, lng: 76.9048 },
];

/**
 * Interactive Before/After swipe slider for two aligned satellite images.
 */
function BeforeAfterSlider({ beforeSrc, afterSrc, beforeLabel, afterLabel }) {
  const [splitPct, setSplitPct] = useState(50);
  const [isDragging, setIsDragging] = useState(false);
  const stageRef = useRef(null);

  const updateSplitFromClientX = (clientX) => {
    if (!stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    if (!rect.width) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.round(Math.max(0, Math.min(100, pct))));
  };

  const handlePointerDown = (e) => {
    setIsDragging(true);
    if (e.currentTarget.setPointerCapture) {
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture is unsupported
      }
    }
    updateSplitFromClientX(e.clientX);
  };

  const handlePointerMove = (e) => {
    if (!isDragging) return;
    updateSplitFromClientX(e.clientX);
  };

  const handlePointerUp = () => {
    setIsDragging(false);
  };

  return (
    <div className="sat-slider-wrap">
      <div
        ref={stageRef}
        className="sat-slider-stage"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      >
        <img src={afterSrc} alt={afterLabel} className="sat-slider-img" draggable={false} />
        <div
          className="sat-slider-before-layer"
          style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
        >
          <img src={beforeSrc} alt={beforeLabel} className="sat-slider-img" draggable={false} />
        </div>

        <div className="sat-slider-divider" style={{ left: `${splitPct}%` }}>
          <div className="sat-slider-handle">⇄</div>
        </div>

        <div className="sat-center-reticle" title="Target GPS Coordinate" />

        <span className="sat-tag sat-tag-before">BEFORE · {beforeLabel}</span>
        <span className="sat-tag sat-tag-after">AFTER · {afterLabel}</span>
      </div>

      <div className="sat-slider-controls">
        <span>Before</span>
        <input
          type="range"
          min={0}
          max={100}
          value={splitPct}
          onChange={(e) => setSplitPct(Number(e.target.value))}
          aria-label="Before and after comparison slider"
        />
        <span>After ({splitPct}%)</span>
      </div>
    </div>
  );
}

function IndexLegend({ mode }) {
  if (mode === 'ndvi') {
    return (
      <div className="sat-legend">
        <span><i style={{ background: '#195faa' }} /> Water (&lt;0)</span>
        <span><i style={{ background: '#a57d5a' }} /> Bare Soil</span>
        <span><i style={{ background: '#e1b94b' }} /> Sparse</span>
        <span><i style={{ background: '#73c33c' }} /> Moderate Veg</span>
        <span><i style={{ background: '#147d2d' }} /> Dense Canopy</span>
      </div>
    );
  }
  if (mode === 'ndwi') {
    return (
      <div className="sat-legend">
        <span><i style={{ background: '#9b694b' }} /> Dry Land</span>
        <span><i style={{ background: '#a5a091' }} /> Low Moisture</span>
        <span><i style={{ background: '#8ccdd7' }} /> Moist Bank</span>
        <span><i style={{ background: '#37a5eb' }} /> Shallow Water</span>
        <span><i style={{ background: '#0f4bb9' }} /> Deep Water</span>
      </div>
    );
  }
  return (
    <div className="sat-legend">
      <span><i style={{ background: '#dc2d2d' }} /> Loss / Drying</span>
      <span><i style={{ background: '#dcd7d2' }} /> Stable</span>
      <span><i style={{ background: '#2d9114' }} /> Veg Gain</span>
      <span><i style={{ background: '#0f55be' }} /> Water Gain</span>
    </div>
  );
}

/**
 * Renders comparison results for a single satellite API provider.
 */
function ProviderComparisonCard({ data }) {
  const [viewMode, setViewMode] = useState('slider'); // 'slider' | 'side' | 'change' | 'ndvi' | 'ndwi'
  const { providerName, resolution, before, after, comparison } = data;
  const isSentinel = data.provider === 'sentinel2';
  const hasNdviImages = isSentinel && before?.ndviImageDataUrl && after?.ndviImageDataUrl;
  const hasNdwiImages = isSentinel && before?.ndwiImageDataUrl && after?.ndwiImageDataUrl;
  const spectralDelta = comparison?.spectralDelta;
  const regions = comparison?.detectedRegions || [];

  const beforeImg =
    viewMode === 'ndvi' && hasNdviImages
      ? before.ndviImageDataUrl
      : viewMode === 'ndwi' && hasNdwiImages
        ? before.ndwiImageDataUrl
        : before.imageDataUrl;

  const afterImg =
    viewMode === 'ndvi' && hasNdviImages
      ? after.ndviImageDataUrl
      : viewMode === 'ndwi' && hasNdwiImages
        ? after.ndwiImageDataUrl
        : after.imageDataUrl;

  const afterCover = after?.coverBreakdown;
  const beforeCover = before?.coverBreakdown;

  return (
    <article className="panel sat-provider-card">
      <div className="sat-provider-header">
        <div>
          <span className="eyebrow">{resolution}</span>
          <h3>{providerName}</h3>
        </div>
        <div className="sat-view-pills" role="tablist">
          <button
            type="button"
            className={`sat-pill-btn ${viewMode === 'slider' ? 'active' : ''}`}
            onClick={() => setViewMode('slider')}
          >
            Swipe
          </button>
          <button
            type="button"
            className={`sat-pill-btn ${viewMode === 'side' ? 'active' : ''}`}
            onClick={() => setViewMode('side')}
          >
            Side-by-Side
          </button>
          <button
            type="button"
            className={`sat-pill-btn ${viewMode === 'change' ? 'active' : ''}`}
            onClick={() => setViewMode('change')}
          >
            Change Detect
          </button>
          {hasNdviImages && (
            <button
              type="button"
              className={`sat-pill-btn ${viewMode === 'ndvi' ? 'active' : ''}`}
              onClick={() => setViewMode('ndvi')}
            >
              NDVI
            </button>
          )}
          {hasNdwiImages && (
            <button
              type="button"
              className={`sat-pill-btn ${viewMode === 'ndwi' ? 'active' : ''}`}
              onClick={() => setViewMode('ndwi')}
            >
              NDWI
            </button>
          )}
        </div>
      </div>

      {comparison?.sameSnapshot && (
        <div className="status-pill needs-review" style={{ marginBottom: '0.5rem' }}>
          ℹ️ Both requested dates resolved to the same archive snapshot ({before.acquisitionDate}). Try widening the date span.
        </div>
      )}

      {spectralDelta?.changeClassification && (
        <div className="sat-classification-bar">
          <span className="status-pill verified">🛰️ {spectralDelta.changeClassification}</span>
          <span className="sat-severity-pill">
            Change Severity: <strong>{comparison.changeSeverity || 'Moderate'}</strong>
          </span>
        </div>
      )}

      {!spectralDelta && comparison?.changeSeverity && (
        <div className="sat-classification-bar">
          <span className="sat-severity-pill">
            Visual Change Severity: <strong>{comparison.changeSeverity}</strong> ({regions.length} hotspot{regions.length === 1 ? '' : 's'})
          </span>
        </div>
      )}

      {(viewMode === 'slider' || viewMode === 'ndvi' || viewMode === 'ndwi') && (
        <>
          <BeforeAfterSlider
            beforeSrc={beforeImg}
            afterSrc={afterImg}
            beforeLabel={before.acquisitionDate}
            afterLabel={after.acquisitionDate}
          />
          {viewMode === 'ndvi' && <IndexLegend mode="ndvi" />}
          {viewMode === 'ndwi' && <IndexLegend mode="ndwi" />}
        </>
      )}

      {(viewMode === 'ndvi' || viewMode === 'ndwi') && spectralDelta && (
        <div className="sat-delta-panel">
          <div className="sat-side-grid">
            <div className="sat-frame">
              <img
                src={
                  viewMode === 'ndvi'
                    ? spectralDelta.ndviChangeImageDataUrl || after.ndviImageDataUrl
                    : spectralDelta.ndwiChangeImageDataUrl || after.ndwiImageDataUrl
                }
                alt={`${viewMode.toUpperCase()} temporal change map`}
              />
              <div className="sat-frame-caption">
                <strong>{viewMode === 'ndvi' ? 'ΔNDVI Vegetation Change' : 'ΔNDWI Surface Water Change'}</strong>
                <span>
                  {viewMode === 'ndvi'
                    ? `+${spectralDelta.vegetationGainPct ?? 0}% gain / -${spectralDelta.vegetationLossPct ?? 0}% loss`
                    : `+${spectralDelta.waterGainPct ?? 0}% gain / -${spectralDelta.waterLossPct ?? 0}% loss`}
                </span>
              </div>
            </div>
            <div className="sat-frame">
              <img src={after.imageDataUrl} alt={`True color ${after.acquisitionDate}`} />
              <div className="sat-frame-caption">
                <strong>True Color Reference ({after.acquisitionDate})</strong>
                <span>Mean {viewMode.toUpperCase()}: {viewMode === 'ndvi' ? spectralDelta.ndviAfter : spectralDelta.ndwiAfter}</span>
              </div>
            </div>
          </div>
          <IndexLegend mode="delta" />
        </div>
      )}

      {viewMode === 'side' && (
        <div className="sat-side-grid">
          <div className="sat-frame">
            <img src={before.imageDataUrl} alt={`Before ${before.acquisitionDate}`} />
            <div className="sat-frame-caption">
              <strong>Before: {before.acquisitionDate}</strong>
              {before.cloudCoverPct !== undefined && <span>Cloud: {before.cloudCoverPct}%</span>}
            </div>
          </div>
          <div className="sat-frame">
            <img src={after.imageDataUrl} alt={`After ${after.acquisitionDate}`} />
            <div className="sat-frame-caption">
              <strong>After: {after.acquisitionDate}</strong>
              {after.cloudCoverPct !== undefined && <span>Cloud: {after.cloudCoverPct}%</span>}
            </div>
          </div>
        </div>
      )}

      {viewMode === 'change' && (
        <div className="sat-delta-panel">
          <div className="sat-side-grid">
            <div className="sat-frame">
              <img
                src={comparison.changeOverlayDataUrl || comparison.changeHeatmapDataUrl}
                alt="Detected change hotspot regions"
              />
              <div className="sat-frame-caption">
                <strong>Detected Change Hotspots ({regions.length})</strong>
                <span>Structural edge Δ: {comparison.structuralChangePct ?? 0}%</span>
              </div>
            </div>
            <div className="sat-frame">
              <img src={comparison.changeHeatmapDataUrl} alt="Visual change intensity heatmap" />
              <div className="sat-frame-caption">
                <strong>Illumination-Normalized Heatmap</strong>
                <span>{comparison.significantChangeAreaPct}% changed</span>
              </div>
            </div>
          </div>
          {regions.length > 0 && (
            <div className="sat-hotspot-list">
              {regions.map((reg) => (
                <span key={reg.id} className="sat-hotspot-chip">
                  Zone #{reg.id}: <strong>{reg.areaPct}%</strong> area · {reg.intensity}% intensity
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {afterCover && (
        <div className="sat-cover-strip">
          <div className="sat-cover-bar" title="After-period land & water cover distribution">
            <span style={{ width: `${afterCover.waterSurfacePct}%`, background: '#0284c7' }} />
            <span style={{ width: `${afterCover.moistZonePct}%`, background: '#38bdf8' }} />
            <span style={{ width: `${afterCover.denseVegetationPct}%`, background: '#15803d' }} />
            <span style={{ width: `${afterCover.moderateVegetationPct}%`, background: '#4ade80' }} />
            <span style={{ width: `${afterCover.barrenSoilPct}%`, background: '#cbd5e1' }} />
          </div>
          <div className="sat-cover-labels">
            <span>💧 Water: <strong>{afterCover.waterSurfacePct}%</strong>{beforeCover ? ` (was ${beforeCover.waterSurfacePct}%)` : ''}</span>
            <span>🌿 Dense Veg: <strong>{afterCover.denseVegetationPct}%</strong>{beforeCover ? ` (was ${beforeCover.denseVegetationPct}%)` : ''}</span>
            <span>🌱 Mod Veg: <strong>{afterCover.moderateVegetationPct}%</strong></span>
            <span>🏜️ Barren: <strong>{afterCover.barrenSoilPct}%</strong></span>
          </div>
        </div>
      )}

      <div className="sat-stats-row">
        <div className="sat-stat">
          <span>Before Acquisition</span>
          <strong>{before.acquisitionDate}</strong>
          <small>{isSentinel ? `Cloud ${before.cloudCoverPct}%` : `Release #${before.releaseId}`}</small>
        </div>
        <div className="sat-stat">
          <span>After Acquisition</span>
          <strong>{after.acquisitionDate}</strong>
          <small>{isSentinel ? `Cloud ${after.cloudCoverPct}%` : `Release #${after.releaseId}`}</small>
        </div>
        <div className="sat-stat">
          <span>Changed Area</span>
          <strong>{comparison.significantChangeAreaPct}%</strong>
          <small>Structural Δ: {comparison.structuralChangePct ?? 0}%</small>
        </div>
        {spectralDelta ? (
          <div className="sat-stat">
            <span>NDVI / NDWI Delta</span>
            <strong style={{ color: (spectralDelta.ndviChange ?? 0) >= 0 ? '#15803d' : '#b45309' }}>
              {spectralDelta.ndviChange !== null
                ? `${spectralDelta.ndviChange >= 0 ? '+' : ''}${spectralDelta.ndviChange}`
                : '—'}
            </strong>
            <small>
              NDWI:{' '}
              {spectralDelta.ndwiChange !== null
                ? `${spectralDelta.ndwiChange >= 0 ? '+' : ''}${spectralDelta.ndwiChange}`
                : '—'}
            </small>
          </div>
        ) : (
          <div className="sat-stat">
            <span>Hotspots Found</span>
            <strong>{regions.length} zones</strong>
            <small>Zoom {before.zoom}</small>
          </div>
        )}
      </div>
    </article>
  );
}

/**
 * Location-based Satellite Image Fetcher & Dual-API Before/After Comparator.
 */
export default function SatelliteComparePanel({
  apiBase = '',
  gps,
  onLocationChange,
  onSentinelTelemetry,
}) {
  const [initLat, initLng] = parseCoords(gps);
  const [latInput, setLatInput] = useState(initLat.toFixed(4));
  const [lngInput, setLngInput] = useState(initLng.toFixed(4));
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [searchingPlace, setSearchingPlace] = useState(false);

  const [mode, setMode] = useState('compare'); // 'compare' | 'single'
  const [provider, setProvider] = useState('both'); // 'both' | 'sentinel2' | 'esri_wayback'
  const [beforeDate, setBeforeDate] = useState('2019-09-18');
  const [afterDate, setAfterDate] = useState('2025-02-15');
  const [singleDate, setSingleDate] = useState('2025-02-15');
  const [radiusKm, setRadiusKm] = useState(1.5);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [compareData, setCompareData] = useState(null);
  const [singleData, setSingleData] = useState(null);

  // Sync coordinate inputs when external GPS changes (e.g. from Geo Map click)
  useEffect(() => {
    const [newLat, newLng] = parseCoords(gps);
    setLatInput(newLat.toFixed(4));
    setLngInput(newLng.toFixed(4));
  }, [gps]);

  const runSatelliteFetch = async (overrideLat, overrideLng, overrideMode) => {
    const lat = Number(overrideLat ?? latInput);
    const lng = Number(overrideLng ?? lngInput);
    const activeMode = overrideMode ?? mode;

    if (isNaN(lat) || isNaN(lng) || lat < -85 || lat > 85 || lng < -180 || lng > 180) {
      setError('Enter valid coordinates (Latitude -85..85, Longitude -180..180).');
      return;
    }

    setLoading(true);
    setError('');

    try {
      if (activeMode === 'compare') {
        const params = new URLSearchParams({
          lat: String(lat),
          lng: String(lng),
          before_date: beforeDate,
          after_date: afterDate,
          provider,
          radius_km: String(radiusKm),
        });
        const res = await fetch(`${apiBase}/api/satellite/compare?${params.toString()}`);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `Backend returned HTTP ${res.status}`);
        }
        setCompareData(data);
        setSingleData(null);
        if (onSentinelTelemetry && data.providers?.sentinel2) {
          onSentinelTelemetry(data.providers.sentinel2);
        }
      } else {
        const singleProvider = provider === 'both' ? 'sentinel2' : provider;
        const params = new URLSearchParams({
          lat: String(lat),
          lng: String(lng),
          date: singleDate,
          provider: singleProvider,
          radius_km: String(radiusKm),
        });
        const res = await fetch(`${apiBase}/api/satellite/fetch?${params.toString()}`);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `Backend returned HTTP ${res.status}`);
        }
        setSingleData(data);
        setCompareData(null);
      }
    } catch (err) {
      setError(err.message || 'Failed to fetch satellite imagery.');
    } finally {
      setLoading(false);
    }
  };

  // Auto-load initial comparison once when mounted
  useEffect(() => {
    runSatelliteFetch(initLat, initLng, 'compare');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handlePlaceSearch = async (e) => {
    e.preventDefault();
    if (!searchQuery.trim() || searchQuery.trim().length < 2) return;
    setSearchingPlace(true);
    setError('');
    try {
      const res = await fetch(`${apiBase}/api/satellite/geocode?q=${encodeURIComponent(searchQuery.trim())}`);
      const data = await res.json();
      setSearchResults(data.results || []);
      if (!data.results || data.results.length === 0) {
        setError(`No locations matched "${searchQuery}". Try coordinates or a nearby town.`);
      }
    } catch {
      setError('Location search failed. Enter latitude and longitude directly.');
    } finally {
      setSearchingPlace(false);
    }
  };

  const selectLocation = (lat, lng, name) => {
    const latStr = Number(lat).toFixed(4);
    const lngStr = Number(lng).toFixed(4);
    setLatInput(latStr);
    setLngInput(lngStr);
    if (name) setSearchQuery(name);
    setSearchResults([]);
    if (onLocationChange) {
      onLocationChange(`${latStr}, ${lngStr}`);
    }
    runSatelliteFetch(latStr, lngStr, mode);
  };

  const handleUseBrowserGps = () => {
    if (!('geolocation' in navigator)) {
      setError('Browser geolocation is unavailable.');
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => selectLocation(pos.coords.latitude, pos.coords.longitude, 'Current GPS Location'),
      () => setError('Unable to read device GPS permission. Select a watershed site or enter coordinates.')
    );
  };

  return (
    <section className="sat-section">
      <div className="panel wide">
        <div className="panel-heading" style={{ flexWrap: 'wrap' }}>
          <div>
            <span className="eyebrow">Dual Satellite Imagery Integration</span>
            <h2>Location-Based Before &amp; After Satellite Comparison</h2>
          </div>
          <div className="sat-mode-switch">
            <button
              type="button"
              className={`sat-pill-btn ${mode === 'compare' ? 'active' : ''}`}
              onClick={() => setMode('compare')}
            >
              Before / After Compare
            </button>
            <button
              type="button"
              className={`sat-pill-btn ${mode === 'single' ? 'active' : ''}`}
              onClick={() => setMode('single')}
            >
              Single-Date Fetch
            </button>
          </div>
        </div>

        <p className="muted-copy" style={{ marginBottom: '1rem' }}>
          Fetches live location-centered imagery from <strong>Sentinel-2 L2A (Element84 Earth Search STAC)</strong> and{' '}
          <strong>Esri World Imagery Wayback</strong> for temporal check dam, pond, and catchment change analysis.
        </p>

        {/* Location Search + Coordinates Bar */}
        <div className="sat-controls-grid">
          <form className="sat-search-box" onSubmit={handlePlaceSearch}>
            <label className="form-label">Search Village / Watershed Location</label>
            <div className="gps-input-row">
              <input
                className="form-input"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="e.g. Ralegan Siddhi, Satna, Kothapally..."
              />
              <button type="submit" className="secondary-action" disabled={searchingPlace}>
                {searchingPlace ? 'Searching...' : '🔍 Locate'}
              </button>
            </div>
            {searchResults.length > 0 && (
              <div className="sat-geocode-dropdown">
                {searchResults.map((item, idx) => (
                  <button
                    key={`${item.lat}-${item.lng}-${idx}`}
                    type="button"
                    className="sat-geocode-item"
                    onClick={() => selectLocation(item.lat, item.lng, item.name)}
                  >
                    <strong>{item.name}</strong>
                    <span>
                      {item.lat.toFixed(4)}, {item.lng.toFixed(4)} • {item.source}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </form>

          <div>
            <label className="form-label">Coordinates (Lat, Lng) &amp; Radius</label>
            <div className="sat-coord-row">
              <input
                className="form-input"
                type="number"
                step="0.0001"
                value={latInput}
                onChange={(e) => setLatInput(e.target.value)}
                aria-label="Latitude"
                placeholder="Latitude"
              />
              <input
                className="form-input"
                type="number"
                step="0.0001"
                value={lngInput}
                onChange={(e) => setLngInput(e.target.value)}
                aria-label="Longitude"
                placeholder="Longitude"
              />
              <select
                className="form-select"
                value={radiusKm}
                onChange={(e) => setRadiusKm(Number(e.target.value))}
                aria-label="Radius in km"
              >
                <option value={0.8}>0.8 km radius</option>
                <option value={1.5}>1.5 km radius</option>
                <option value={2.5}>2.5 km radius</option>
                <option value={5.0}>5.0 km radius</option>
              </select>
              <button type="button" className="btn-gps" onClick={handleUseBrowserGps} title="Use current device GPS">
                📍 GPS
              </button>
            </div>
          </div>
        </div>

        {/* Quick Site Chips */}
        <div className="gis-presets-bar" style={{ marginTop: '0.75rem' }}>
          <strong style={{ color: '#334155' }}>Watershed Presets:</strong>
          {QUICK_SITES.map((site) => (
            <button
              key={site.label}
              type="button"
              className={`gis-preset-chip ${
                Math.abs(Number(latInput) - site.lat) < 0.002 && Math.abs(Number(lngInput) - site.lng) < 0.002
                  ? 'active'
                  : ''
              }`}
              onClick={() => selectLocation(site.lat, site.lng, site.label)}
            >
              {site.label}
            </button>
          ))}
        </div>

        {/* Provider + Date Range Controls */}
        <div className="sat-query-bar">
          <div className="sat-field">
            <label className="form-label">Satellite API Provider</label>
            <select
              className="form-select"
              value={provider}
              onChange={(e) => setProvider(e.target.value)}
            >
              <option value="both">Both APIs (Sentinel-2 + Esri Wayback)</option>
              <option value="sentinel2">Sentinel-2 L2A (Element84 STAC · 10m + NDVI)</option>
              <option value="esri_wayback">Esri World Imagery Wayback (~0.5–1m Historical)</option>
            </select>
          </div>

          {mode === 'compare' ? (
            <>
              <div className="sat-field">
                <label className="form-label">Before Date</label>
                <input
                  type="date"
                  className="form-input"
                  value={beforeDate}
                  onChange={(e) => setBeforeDate(e.target.value)}
                />
              </div>
              <div className="sat-field">
                <label className="form-label">After Date</label>
                <input
                  type="date"
                  className="form-input"
                  value={afterDate}
                  onChange={(e) => setAfterDate(e.target.value)}
                />
              </div>
            </>
          ) : (
            <div className="sat-field">
              <label className="form-label">Target Date</label>
              <input
                type="date"
                className="form-input"
                value={singleDate}
                onChange={(e) => setSingleDate(e.target.value)}
              />
            </div>
          )}

          <div className="sat-field sat-submit-wrap">
            <button
              type="button"
              className="primary-action"
              disabled={loading}
              onClick={() => runSatelliteFetch()}
            >
              {loading ? '⏳ Fetching Imagery...' : mode === 'compare' ? '🛰️ Compare Before & After' : '🛰️ Fetch Satellite Image'}
            </button>
          </div>
        </div>

        {mode === 'compare' && (
          <div className="sat-timeline-presets">
            <span>Timeline Presets:</span>
            {PRESET_TIMELINES.map((preset) => (
              <button
                key={preset.label}
                type="button"
                className="gis-preset-chip"
                onClick={() => {
                  setBeforeDate(preset.before);
                  setAfterDate(preset.after);
                }}
              >
                {preset.label}
              </button>
            ))}
          </div>
        )}

        {error && (
          <div className="status-pill needs-review" style={{ marginTop: '0.85rem', padding: '0.65rem 1rem' }}>
            ⚠️ {error}
          </div>
        )}
      </div>

      {/* Comparison Results */}
      {compareData?.errors && (
        <div className="status-pill needs-review" style={{ padding: '0.65rem 1rem' }}>
          {Object.entries(compareData.errors).map(([prov, msg]) => (
            <span key={prov}>
              ⚠️ {prov}: {msg}{' '}
            </span>
          ))}
        </div>
      )}

      {compareData?.providers && (
        <div className={`sat-results-grid ${Object.keys(compareData.providers).length === 1 ? 'single-col' : ''}`}>
          {Object.values(compareData.providers).map((provData) => (
            <ProviderComparisonCard key={provData.provider} data={provData} />
          ))}
        </div>
      )}

      {/* Single-Date Fetch Result */}
      {singleData && (
        <article className="panel sat-provider-card">
          <div className="sat-provider-header">
            <div>
              <span className="eyebrow">{singleData.resolution}</span>
              <h3>{singleData.providerName} — Location Snapshot</h3>
            </div>
            <span className="status-pill verified">Acquired {singleData.acquisitionDate}</span>
          </div>

          <div className={singleData.ndviImageDataUrl ? 'sat-triptych-grid' : ''}>
            <div className="sat-frame">
              <img src={singleData.imageDataUrl} alt={`Satellite view at ${singleData.lat}, ${singleData.lng}`} />
              <div className="sat-frame-caption">
                <strong>True Color ({singleData.acquisitionDate})</strong>
                <span>
                  {singleData.lat.toFixed(4)}, {singleData.lng.toFixed(4)}
                </span>
              </div>
            </div>

            {singleData.ndviImageDataUrl && (
              <div className="sat-frame">
                <img src={singleData.ndviImageDataUrl} alt="Sentinel-2 NDVI heatmap" />
                <div className="sat-frame-caption">
                  <strong>NDVI Vegetation Index</strong>
                  <span>Mean: {singleData.ndvi?.mean ?? '—'}</span>
                </div>
              </div>
            )}

            {singleData.ndwiImageDataUrl && (
              <div className="sat-frame">
                <img src={singleData.ndwiImageDataUrl} alt="Sentinel-2 NDWI heatmap" />
                <div className="sat-frame-caption">
                  <strong>NDWI Surface Water Index</strong>
                  <span>Mean: {singleData.ndwi?.mean ?? '—'}</span>
                </div>
              </div>
            )}
          </div>

          {singleData.coverBreakdown && (
            <div className="sat-cover-strip">
              <div className="sat-cover-bar">
                <span style={{ width: `${singleData.coverBreakdown.waterSurfacePct}%`, background: '#0284c7' }} />
                <span style={{ width: `${singleData.coverBreakdown.moistZonePct}%`, background: '#38bdf8' }} />
                <span style={{ width: `${singleData.coverBreakdown.denseVegetationPct}%`, background: '#15803d' }} />
                <span style={{ width: `${singleData.coverBreakdown.moderateVegetationPct}%`, background: '#4ade80' }} />
                <span style={{ width: `${singleData.coverBreakdown.barrenSoilPct}%`, background: '#cbd5e1' }} />
              </div>
              <div className="sat-cover-labels">
                <span>💧 Water: <strong>{singleData.coverBreakdown.waterSurfacePct}%</strong></span>
                <span>🌿 Dense Veg: <strong>{singleData.coverBreakdown.denseVegetationPct}%</strong></span>
                <span>🌱 Mod Veg: <strong>{singleData.coverBreakdown.moderateVegetationPct}%</strong></span>
                <span>🏜️ Barren: <strong>{singleData.coverBreakdown.barrenSoilPct}%</strong></span>
              </div>
            </div>
          )}
        </article>
      )}
    </section>
  );
}
