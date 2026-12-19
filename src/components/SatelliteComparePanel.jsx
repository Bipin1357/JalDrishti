import React, { useEffect, useRef, useState } from 'react';
import {
  fetchLocationSatelliteImage,
  parseCoordinates,
  searchAvailableAcquisitions,
  validateBboxString,
  validateDateRange,
  validateLatLng,
} from '../utils/satelliteClient';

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
function BeforeAfterSlider({ beforeSrc, afterSrc, beforeLabel, afterLabel, zoom = 1 }) {
  const [splitPct, setSplitPct] = useState(50);
  const [isDragging, setIsDragging] = useState(false);
  const stageRef = useRef(null);

  const imgZoomStyle =
    zoom > 1
      ? {
          transform: `scale(${zoom})`,
          transformOrigin: 'center center',
          transition: isDragging ? 'none' : 'transform 0.16s ease-out',
        }
      : undefined;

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
        <img
          src={afterSrc}
          alt={afterLabel}
          className="sat-slider-img"
          style={imgZoomStyle}
          draggable={false}
        />
        <div
          className="sat-slider-before-layer"
          style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
        >
          <img
            src={beforeSrc}
            alt={beforeLabel}
            className="sat-slider-img"
            style={imgZoomStyle}
            draggable={false}
          />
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
      <div className="sat-legend" aria-label="NDVI vegetation density legend">
        <span><i style={{ background: '#195faa' }} /> Water (&lt;0.00)</span>
        <span><i style={{ background: '#b4825a' }} /> Barren Soil (0.00–0.15)</span>
        <span><i style={{ background: '#eab308' }} /> Sparse Veg (0.15–0.30)</span>
        <span><i style={{ background: '#4ade80' }} /> Moderate Veg (0.30–0.55)</span>
        <span><i style={{ background: '#147d2d' }} /> Dense Canopy (0.55–1.00)</span>
      </div>
    );
  }
  if (mode === 'ndwi') {
    return (
      <div className="sat-legend" aria-label="McFeeters NDWI water index legend">
        <span><i style={{ background: '#9b694b' }} /> Dry Upland (&lt;-0.30)</span>
        <span><i style={{ background: '#b8ab96' }} /> Bare Soil (-0.30–-0.05)</span>
        <span><i style={{ background: '#67e8f9' }} /> Moist Margin (-0.05–0.05)</span>
        <span><i style={{ background: '#38bdf8' }} /> Shallow Water (0.05–0.25)</span>
        <span><i style={{ background: '#0f4bb9' }} /> Open Water (0.25–1.00)</span>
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
function ProviderComparisonCard({ data, apiBase = '' }) {
  const [viewMode, setViewMode] = useState('slider'); // 'slider' | 'side' | 'change' | 'ndvi' | 'ndwi'
  const [syncZoom, setSyncZoom] = useState(1);
  const { providerName, resolution, before, after, comparison } = data;
  const isSentinel = data.provider === 'sentinel2' || data.provider === 'copernicus_cdse';
  const hasNdviImages = isSentinel && before?.ndviImageDataUrl && after?.ndviImageDataUrl;
  const hasNdwiImages = isSentinel && before?.ndwiImageDataUrl && after?.ndwiImageDataUrl;
  const spectralDelta = comparison?.spectralDelta;
  const regions = comparison?.detectedRegions || [];

  const sharedLat = before?.lat ?? after?.lat ?? comparison?.lat;
  const sharedLng = before?.lng ?? after?.lng ?? comparison?.lng;
  const sharedBbox = before?.bbox || after?.bbox;
  const adjustSyncZoom = (delta) =>
    setSyncZoom((prev) => Math.max(1, Math.min(3, Number((prev + delta).toFixed(1)))));
  const formatCloudOrSource = (scene) =>
    scene?.cloudCoverPct !== null && scene?.cloudCoverPct !== undefined
      ? `Cloud: ${scene.cloudCoverPct}%`
      : scene?.releaseId
        ? `Release #${scene.releaseId}`
        : scene?.platform || providerName;
  const sideZoomStyle =
    syncZoom > 1
      ? {
          transform: `scale(${syncZoom})`,
          transformOrigin: 'center center',
          transition: 'transform 0.16s ease-out',
        }
      : undefined;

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

      {before?.metadata?.note && (
        <div className="status-pill pending" style={{ marginBottom: '0.5rem', lineHeight: 1.4 }}>
          ℹ️ {before.metadata.note}
        </div>
      )}

      {!hasNdviImages && (
        <div className="status-pill needs-review" style={{ marginBottom: '0.5rem', lineHeight: 1.4 }}>
          ⚠️ Spectral bands B04 (Red) &amp; B08 (NIR) unavailable for this RGB-only source; NDVI is not approximated from RGB. Select <strong>Sentinel-2 L2A (Element84 STAC)</strong> for genuine B08/B04 NDVI.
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

      <div className="sat-sync-bar">
        <div className="sat-sync-geo">
          {sharedLat != null && sharedLng != null && (
            <span>
              📍 {Number(sharedLat).toFixed(4)}, {Number(sharedLng).toFixed(4)}
            </span>
          )}
          {Array.isArray(sharedBbox) && sharedBbox.length === 4 && (
            <code>
              Bounds [{sharedBbox.map((n) => Number(n).toFixed(3)).join(', ')}]
            </code>
          )}
        </div>
        <div className="sat-zoom-controls" aria-label="Synchronized zoom controls">
          <span className="sat-zoom-label">Sync Zoom</span>
          <button
            type="button"
            className="sat-zoom-btn"
            aria-label="Zoom out synchronized view"
            disabled={syncZoom <= 1}
            onClick={() => adjustSyncZoom(-0.5)}
          >
            −
          </button>
          <span className="sat-zoom-readout">{syncZoom.toFixed(1)}×</span>
          <button
            type="button"
            className="sat-zoom-btn"
            aria-label="Zoom in synchronized view"
            disabled={syncZoom >= 3}
            onClick={() => adjustSyncZoom(0.5)}
          >
            +
          </button>
          {syncZoom > 1 && (
            <button
              type="button"
              className="sat-zoom-btn"
              onClick={() => setSyncZoom(1)}
            >
              Reset
            </button>
          )}
        </div>
      </div>

      {(viewMode === 'slider' || viewMode === 'ndvi' || viewMode === 'ndwi') && (
        <>
          <BeforeAfterSlider
            beforeSrc={beforeImg}
            afterSrc={afterImg}
            beforeLabel={before.acquisitionDate}
            afterLabel={after.acquisitionDate}
            zoom={syncZoom}
          />
          {viewMode === 'ndvi' && (
            <>
              <IndexLegend mode="ndvi" />
              {sharedLat != null && sharedLng != null && (
                <div className="sat-ndvi-meta-bar">
                  <span>
                    Formula: <code>NDVI = (B08 − B04) / (B08 + B04)</code> · Mean:{' '}
                    <strong>{before.ndvi?.mean ?? '—'}</strong> → <strong>{after.ndvi?.mean ?? '—'}</strong>
                  </span>
                  <a
                    className="gis-preset-chip"
                    style={{ textDecoration: 'none' }}
                    href={`${apiBase}/api/ndvi/raster?lat=${sharedLat}&lng=${sharedLng}&date=${after.acquisitionDate}&provider=sentinel2`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    ⬇ Download Georeferenced NDVI GeoTIFF
                  </a>
                </div>
              )}
            </>
          )}
          {viewMode === 'ndwi' && (
            <>
              <IndexLegend mode="ndwi" />
              {sharedLat != null && sharedLng != null && (
                <div className="sat-ndvi-meta-bar">
                  <span>
                    McFeeters <code>NDWI = (B03 − B08) / (B03 + B08)</code> · Mean:{' '}
                    <strong>{before.ndwi?.mean ?? '—'}</strong> → <strong>{after.ndwi?.mean ?? '—'}</strong>{' '}
                    <small>(10m Green/NIR; vs SWIR-based MNDWI B03/B11)</small>
                  </span>
                  <a
                    className="gis-preset-chip"
                    style={{ textDecoration: 'none' }}
                    href={`${apiBase}/api/ndwi/raster?lat=${sharedLat}&lng=${sharedLng}&date=${after.acquisitionDate}&provider=sentinel2`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    ⬇ Download Georeferenced NDWI GeoTIFF
                  </a>
                </div>
              )}
            </>
          )}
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
            <div className="sat-frame-viewport">
              <img
                src={before.imageDataUrl}
                alt={`Before ${before.acquisitionDate}`}
                style={sideZoomStyle}
              />
            </div>
            <div className="sat-frame-caption">
              <strong>Before: {before.acquisitionDate}</strong>
              <span>{formatCloudOrSource(before)}</span>
            </div>
          </div>
          <div className="sat-frame">
            <div className="sat-frame-viewport">
              <img
                src={after.imageDataUrl}
                alt={`After ${after.acquisitionDate}`}
                style={sideZoomStyle}
              />
            </div>
            <div className="sat-frame-caption">
              <strong>After: {after.acquisitionDate}</strong>
              <span>{formatCloudOrSource(after)}</span>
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
          {spectralDelta && (
            <div className="sat-ndvi-meta-bar">
              <span>
                Valid Area: <strong>{spectralDelta.validComparedHectares ?? '—'} ha</strong> · Veg Gain:{' '}
                <strong>+{spectralDelta.vegetationGainHectares ?? 0} ha</strong> · Veg Loss:{' '}
                <strong>−{spectralDelta.vegetationLossHectares ?? 0} ha</strong> · Water Gain:{' '}
                <strong>+{spectralDelta.waterGainHectares ?? 0} ha</strong> · Water Loss:{' '}
                <strong>−{spectralDelta.waterLossHectares ?? 0} ha</strong>
                {spectralDelta.uncertainty && (
                  <>
                    {' '}· Confidence: <strong>{spectralDelta.uncertainty.confidenceLevel}</strong> (
                    {spectralDelta.uncertainty.seasonalStatus})
                  </>
                )}
              </span>
              {sharedLat != null && sharedLng != null && (
                <a
                  className="gis-preset-chip"
                  style={{ textDecoration: 'none' }}
                  href={`${apiBase}/api/change-detection/raster?kind=classified&lat=${sharedLat}&lng=${sharedLng}&before_date=${before.acquisitionDate}&after_date=${after.acquisitionDate}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  ⬇ Download Change GeoTIFF
                </a>
              )}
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
          <small>{formatCloudOrSource(before)} · {before.providerName || providerName}</small>
        </div>
        <div className="sat-stat">
          <span>After Acquisition</span>
          <strong>{after.acquisitionDate}</strong>
          <small>{formatCloudOrSource(after)} · {after.providerName || providerName}</small>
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
  defaultMode = 'compare',
  autoLoad = true,
  selectedBoundary = null,
  onClearBoundary,
}) {
  const [initLat, initLng] = parseCoordinates(gps);
  const [latInput, setLatInput] = useState(initLat.toFixed(4));
  const [lngInput, setLngInput] = useState(initLng.toFixed(4));
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [searchingPlace, setSearchingPlace] = useState(false);

  const [mode, setMode] = useState(defaultMode); // 'compare' | 'single'
  const [provider, setProvider] = useState(
    defaultMode === 'single' ? 'copernicus_cdse' : 'copernicus_cdse,esri_wayback'
  );
  const [beforeDate, setBeforeDate] = useState('2019-09-18');
  const [afterDate, setAfterDate] = useState('2025-02-15');
  const [useTimeRanges, setUseTimeRanges] = useState(false);
  const [beforeStartDate, setBeforeStartDate] = useState('2019-09-01');
  const [beforeEndDate, setBeforeEndDate] = useState('2019-09-30');
  const [afterStartDate, setAfterStartDate] = useState('2025-02-01');
  const [afterEndDate, setAfterEndDate] = useState('2025-02-28');
  const [rangeStartDate, setRangeStartDate] = useState('2025-01-01');
  const [rangeEndDate, setRangeEndDate] = useState('2025-02-28');
  const [radiusKm, setRadiusKm] = useState(1.5);
  const [maxCloud, setMaxCloud] = useState(25);
  const [resolutionM, setResolutionM] = useState(10);
  const [bboxInput, setBboxInput] = useState('');

  const [loading, setLoading] = useState(false);
  const [searchingScenes, setSearchingScenes] = useState(false);
  const [availableScenes, setAvailableScenes] = useState(null);
  const [selectedSceneDate, setSelectedSceneDate] = useState('');
  const [error, setError] = useState('');
  const [compareData, setCompareData] = useState(null);
  const [singleData, setSingleData] = useState(null);

  // Sync coordinate inputs when external GPS changes (e.g. from Geo Map click)
  useEffect(() => {
    const [newLat, newLng] = parseCoordinates(gps);
    setLatInput(newLat.toFixed(4));
    setLngInput(newLng.toFixed(4));
  }, [gps]);

  // Sync bounding box input when a geographical boundary is selected from the map
  useEffect(() => {
    if (selectedBoundary?.bbox?.length === 4) {
      setBboxInput(selectedBoundary.bbox.map((v) => Number(v).toFixed(4)).join(', '));
    }
  }, [selectedBoundary]);

  const getValidatedGeoInputs = () => {
    const coordErr = validateLatLng(latInput, lngInput);
    if (coordErr) return { error: coordErr };
    const { bbox, error: bboxErr } = validateBboxString(bboxInput);
    if (bboxErr) return { error: bboxErr };
    return { lat: Number(latInput), lng: Number(lngInput), bbox, error: null };
  };

  const handleFindAcquisitions = async () => {
    const geo = getValidatedGeoInputs();
    if (geo.error) {
      setError(geo.error);
      return;
    }
    const dateErr = validateDateRange(rangeStartDate, rangeEndDate);
    if (dateErr) {
      setError(dateErr);
      return;
    }

    const singleProvider = provider.includes(',') ? provider.split(',')[0] : provider === 'both' ? 'copernicus_cdse' : provider;
    setSearchingScenes(true);
    setError('');
    try {
      const data = await searchAvailableAcquisitions(apiBase, {
        lat: geo.lat,
        lng: geo.lng,
        bbox: geo.bbox,
        geometry: selectedBoundary?.geometry || null,
        startDate: rangeStartDate,
        endDate: rangeEndDate,
        provider: singleProvider,
        radiusKm,
        maxCloud,
        resolutionM,
      });
      setAvailableScenes(data);
      if (data.scenes?.length > 0) {
        setSelectedSceneDate(data.scenes[0].acquisitionDate);
      } else {
        setSelectedSceneDate('');
      }
    } catch (err) {
      setError(err.message || 'Unable to retrieve available acquisition dates.');
      setAvailableScenes(null);
    } finally {
      setSearchingScenes(false);
    }
  };

  const runSatelliteFetch = async (overrideLat, overrideLng, overrideMode, overrideDate = null) => {
    const lat = Number(overrideLat ?? latInput);
    const lng = Number(overrideLng ?? lngInput);
    const activeMode = overrideMode ?? mode;

    const coordErr = validateLatLng(lat, lng);
    if (coordErr) {
      setError(coordErr);
      return;
    }
    const { bbox, error: bboxErr } = validateBboxString(bboxInput);
    if (bboxErr) {
      setError(bboxErr);
      return;
    }

    if (activeMode === 'single' && !overrideDate) {
      const dateErr = validateDateRange(rangeStartDate, rangeEndDate);
      if (dateErr) {
        setError(dateErr);
        return;
      }
    }

    if (activeMode === 'compare' && useTimeRanges) {
      const beforeRangeErr = validateDateRange(beforeStartDate, beforeEndDate);
      if (beforeRangeErr) {
        setError(`Before period: ${beforeRangeErr}`);
        return;
      }
      const afterRangeErr = validateDateRange(afterStartDate, afterEndDate);
      if (afterRangeErr) {
        setError(`After period: ${afterRangeErr}`);
        return;
      }
    }

    setLoading(true);
    setError('');

    try {
      if (activeMode === 'compare') {
        const params = new URLSearchParams({
          lat: String(lat),
          lng: String(lng),
          provider,
          radius_km: String(radiusKm),
          max_cloud: String(maxCloud),
          resolution_m: String(resolutionM),
        });
        if (useTimeRanges) {
          params.set('before_start_date', beforeStartDate);
          params.set('before_end_date', beforeEndDate);
          params.set('after_start_date', afterStartDate);
          params.set('after_end_date', afterEndDate);
        } else {
          params.set('before_date', beforeDate);
          params.set('after_date', afterDate);
        }
        if (bbox) params.set('bbox', bbox.join(','));
        const res = await fetch(`${apiBase}/api/satellite/compare?${params.toString()}`);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `Backend returned HTTP ${res.status}`);
        }
        setCompareData(data);
        setSingleData(null);
        const spectralProvider = data.providers?.copernicus_cdse?.before?.ndvi
          ? data.providers.copernicus_cdse
          : data.providers?.sentinel2;
        if (onSentinelTelemetry && spectralProvider) {
          onSentinelTelemetry(spectralProvider);
        }
      } else {
        const singleProvider = provider.includes(',') ? provider.split(',')[0] : provider === 'both' ? 'copernicus_cdse' : provider;
        const data = await fetchLocationSatelliteImage(apiBase, {
          lat,
          lng,
          bbox,
          geometry: selectedBoundary?.geometry || null,
          date: overrideDate || selectedSceneDate || null,
          startDate: rangeStartDate,
          endDate: rangeEndDate,
          provider: singleProvider,
          radiusKm,
          maxCloud,
          resolutionM,
        });
        setSingleData(data);
        setCompareData(null);
      }
    } catch (err) {
      setError(err.message || 'Failed to fetch satellite imagery.');
    } finally {
      setLoading(false);
    }
  };

  // Auto-load initial imagery once when mounted if autoLoad is enabled
  useEffect(() => {
    if (autoLoad) {
      runSatelliteFetch(initLat, initLng, defaultMode);
    }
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
          Fetches live location-centered imagery via a unified provider registry supporting{' '}
          <strong>Copernicus Data Space Ecosystem (CDSE)</strong>, <strong>Esri World Imagery Wayback</strong>, and{' '}
          <strong>Sentinel-2 L2A (Element84 STAC)</strong>.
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
              <option value="copernicus_cdse,esri_wayback">Copernicus CDSE + Esri Wayback (Primary Pair)</option>
              <option value="sentinel2,esri_wayback">Element84 Sentinel-2 (10m) + Esri Wayback</option>
              <option value="copernicus_cdse">Copernicus Data Space Ecosystem (CDSE)</option>
              <option value="esri_wayback">Esri World Imagery Wayback (~0.6–10m)</option>
              <option value="sentinel2">Sentinel-2 L2A (Element84 STAC · 10m + NDVI)</option>
            </select>
          </div>

          {mode === 'compare' ? (
            <>
              <div className="sat-field">
                <label className="form-label">Date Selection</label>
                <div className="sat-view-pills" role="group" aria-label="Compare date selection mode">
                  <button
                    type="button"
                    className={`sat-pill-btn ${!useTimeRanges ? 'active' : ''}`}
                    onClick={() => setUseTimeRanges(false)}
                  >
                    Exact Dates
                  </button>
                  <button
                    type="button"
                    className={`sat-pill-btn ${useTimeRanges ? 'active' : ''}`}
                    onClick={() => setUseTimeRanges(true)}
                  >
                    Time Periods
                  </button>
                </div>
              </div>
              {!useTimeRanges ? (
                <>
                  <div className="sat-field">
                    <label className="form-label" htmlFor="sat-before-date">Before Date</label>
                    <input
                      id="sat-before-date"
                      type="date"
                      className="form-input"
                      value={beforeDate}
                      onChange={(e) => setBeforeDate(e.target.value)}
                    />
                  </div>
                  <div className="sat-field">
                    <label className="form-label" htmlFor="sat-after-date">After Date</label>
                    <input
                      id="sat-after-date"
                      type="date"
                      className="form-input"
                      value={afterDate}
                      onChange={(e) => setAfterDate(e.target.value)}
                    />
                  </div>
                </>
              ) : (
                <>
                  <div className="sat-field">
                    <label className="form-label" htmlFor="sat-before-start">Before Period Start</label>
                    <input
                      id="sat-before-start"
                      type="date"
                      className="form-input"
                      value={beforeStartDate}
                      onChange={(e) => setBeforeStartDate(e.target.value)}
                    />
                  </div>
                  <div className="sat-field">
                    <label className="form-label" htmlFor="sat-before-end">Before Period End</label>
                    <input
                      id="sat-before-end"
                      type="date"
                      className="form-input"
                      value={beforeEndDate}
                      onChange={(e) => setBeforeEndDate(e.target.value)}
                    />
                  </div>
                  <div className="sat-field">
                    <label className="form-label" htmlFor="sat-after-start">After Period Start</label>
                    <input
                      id="sat-after-start"
                      type="date"
                      className="form-input"
                      value={afterStartDate}
                      onChange={(e) => setAfterStartDate(e.target.value)}
                    />
                  </div>
                  <div className="sat-field">
                    <label className="form-label" htmlFor="sat-after-end">After Period End</label>
                    <input
                      id="sat-after-end"
                      type="date"
                      className="form-input"
                      value={afterEndDate}
                      onChange={(e) => setAfterEndDate(e.target.value)}
                    />
                  </div>
                </>
              )}
            </>
          ) : (
            <>
              <div className="sat-field">
                <label className="form-label">Start Date</label>
                <input
                  type="date"
                  className="form-input"
                  value={rangeStartDate}
                  onChange={(e) => setRangeStartDate(e.target.value)}
                />
              </div>
              <div className="sat-field">
                <label className="form-label">End Date</label>
                <input
                  type="date"
                  className="form-input"
                  value={rangeEndDate}
                  onChange={(e) => setRangeEndDate(e.target.value)}
                />
              </div>
            </>
          )}

          <div className="sat-field sat-submit-wrap" style={{ display: 'flex', gap: '0.5rem', flexDirection: 'row', flexWrap: 'wrap' }}>
            {mode === 'single' && (
              <button
                type="button"
                className="secondary-action"
                disabled={searchingScenes || loading}
                onClick={handleFindAcquisitions}
              >
                {searchingScenes ? '⏳ Searching...' : '🔍 Find Acquisitions'}
              </button>
            )}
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

        {selectedBoundary && (
          <div className="sat-boundary-banner">
            <div>
              <strong>🗺️ Geographical Boundary Active:</strong>{' '}
              <span>{selectedBoundary.name || selectedBoundary.code || 'Custom Region'}</span>{' '}
              {selectedBoundary.bbox && (
                <code>[{selectedBoundary.bbox.map((v) => Number(v).toFixed(4)).join(', ')}]</code>
              )}
            </div>
            {onClearBoundary && (
              <button type="button" className="gis-preset-chip" onClick={() => { onClearBoundary(); setBboxInput(''); }}>
                ✕ Clear Boundary
              </button>
            )}
          </div>
        )}

        {/* Cloud Cover, Spatial Resolution & Bounding Box Filters */}
        <div className="sat-filters-bar">
          <div className="sat-field">
            <label className="form-label">Max Cloud Cover (%)</label>
            <select
              className="form-select"
              value={maxCloud}
              onChange={(e) => setMaxCloud(Number(e.target.value))}
            >
              <option value={10}>≤ 10% (Clear Sky)</option>
              <option value={25}>≤ 25% (Default)</option>
              <option value={50}>≤ 50% (Monsoon)</option>
              <option value={80}>≤ 80% (All Available)</option>
            </select>
          </div>
          <div className="sat-field">
            <label className="form-label">Spatial Resolution</label>
            <select
              className="form-select"
              value={resolutionM}
              onChange={(e) => setResolutionM(Number(e.target.value))}
            >
              <option value={10}>10m (High Detail)</option>
              <option value={20}>20m (Watershed)</option>
              <option value={60}>60m (Regional)</option>
              <option value={1.5}>~1.5m (Optical Zoom 16)</option>
            </select>
          </div>
          <div className="sat-field">
            <label className="form-label">Optional BBox (W,S,E,N)</label>
            <input
              className="form-input"
              value={bboxInput}
              onChange={(e) => setBboxInput(e.target.value)}
              placeholder="e.g. 74.40,18.90,74.44,18.94"
            />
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

        {mode === 'single' && availableScenes && (
          <div className="sat-acquisitions-box">
            <div className="sat-acquisitions-head">
              <strong>Available Acquisition Dates ({availableScenes.count})</strong>
              <span>{availableScenes.providerName}</span>
            </div>
            {availableScenes.scenes?.length > 0 ? (
              <div className="sat-acquisition-chips">
                {availableScenes.scenes.map((scene) => (
                  <button
                    key={scene.sceneId}
                    type="button"
                    className={`gis-preset-chip ${selectedSceneDate === scene.acquisitionDate ? 'active' : ''}`}
                    onClick={() => {
                      setSelectedSceneDate(scene.acquisitionDate);
                      runSatelliteFetch(latInput, lngInput, 'single', scene.acquisitionDate);
                    }}
                    title={scene.sceneId}
                  >
                    {scene.acquisitionDate}
                    {scene.cloudCoverPct !== null && scene.cloudCoverPct !== undefined
                      ? ` · ${scene.cloudCoverPct}% cloud`
                      : ''}
                  </button>
                ))}
              </div>
            ) : (
              <p className="muted-copy" style={{ marginBottom: 0, fontSize: '0.84rem' }}>
                No satellite acquisitions matched your date range ({rangeStartDate} to {rangeEndDate}) and cloud filter (≤ {maxCloud}%). Try widening the dates or increasing max cloud cover.
              </p>
            )}
          </div>
        )}

        {error && (
          <div className="status-pill needs-review" style={{ marginTop: '0.85rem', padding: '0.65rem 1rem' }}>
            ⚠️ {error}
          </div>
        )}
      </div>

      {/* Loading Skeletons */}
      {loading && (
        <div
          className="sat-results-grid"
          role="status"
          aria-busy="true"
          aria-label="Loading satellite imagery"
        >
          {[0, 1].map((idx) => (
            <article key={idx} className="panel sat-provider-card sat-skeleton-card">
              <div className="sat-skeleton-header">
                <div className="sat-skeleton-line wide" />
                <div className="sat-skeleton-line narrow" />
              </div>
              <div className="sat-skeleton-box" />
              <div className="sat-stats-row">
                <div className="sat-skeleton-stat" />
                <div className="sat-skeleton-stat" />
                <div className="sat-skeleton-stat" />
                <div className="sat-skeleton-stat" />
              </div>
            </article>
          ))}
        </div>
      )}

      {/* Comparison Results */}
      {!loading && compareData?.errors && (
        <div className="status-pill needs-review" style={{ padding: '0.65rem 1rem' }}>
          {Object.entries(compareData.errors).map(([prov, msg]) => (
            <span key={prov}>
              ⚠️ {prov}: {msg}{' '}
            </span>
          ))}
        </div>
      )}

      {!loading && compareData?.providers && Object.keys(compareData.providers).length > 0 && (
        <div className={`sat-results-grid ${Object.keys(compareData.providers).length === 1 ? 'single-col' : ''}`}>
          {Object.values(compareData.providers).map((provData) => (
            <ProviderComparisonCard key={provData.provider} data={provData} apiBase={apiBase} />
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

          {singleData.metadata?.note && (
            <div className="status-pill pending" style={{ marginBottom: '0.5rem', lineHeight: 1.4 }}>
              ℹ️ {singleData.metadata.note}
            </div>
          )}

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
                  <strong>NDVI Vegetation Index (B08/B04)</strong>
                  <span>
                    Mean: {singleData.ndvi?.mean ?? '—'} ({singleData.ndvi?.min ?? '—'}..{singleData.ndvi?.max ?? '—'})
                  </span>
                </div>
              </div>
            )}

            {singleData.ndwiImageDataUrl && (
              <div className="sat-frame">
                <img src={singleData.ndwiImageDataUrl} alt="Sentinel-2 McFeeters NDWI heatmap" />
                <div className="sat-frame-caption">
                  <strong>McFeeters NDWI (B03/B08)</strong>
                  <span>
                    Mean: {singleData.ndwi?.mean ?? '—'} ({singleData.ndwi?.min ?? '—'}..{singleData.ndwi?.max ?? '—'})
                  </span>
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

          <div className="sat-stats-row">
            <div className="sat-stat">
              <span>Acquisition Timestamp</span>
              <strong>{singleData.acquisitionDatetime || singleData.acquisitionDate}</strong>
              <small>Scene: {singleData.sceneId}</small>
            </div>
            <div className="sat-stat">
              <span>Cloud Coverage</span>
              <strong>
                {singleData.cloudCoverPct !== null && singleData.cloudCoverPct !== undefined
                  ? `${singleData.cloudCoverPct}%`
                  : 'N/A (Mosaic)'}
              </strong>
              <small>Auth: {singleData.authMode}</small>
            </div>
            <div className="sat-stat">
              <span>Coordinates &amp; BBox</span>
              <strong>{singleData.lat.toFixed(4)}, {singleData.lng.toFixed(4)}</strong>
              <small>[{singleData.bbox?.map((n) => Number(n).toFixed(3)).join(', ')}]</small>
            </div>
            <div className="sat-stat">
              <span>Resolution &amp; Size</span>
              <strong>{singleData.resolutionMeters}m</strong>
              <small>{singleData.width}×{singleData.height}px</small>
            </div>
          </div>

          {singleData.ndviImageDataUrl && (
            <>
              <IndexLegend mode="ndvi" />
              <div className="sat-ndvi-meta-bar">
                <span>
                  Formula: <code>NDVI = (B08 − B04) / (B08 + B04)</code>
                </span>
                <a
                  className="gis-preset-chip"
                  style={{ textDecoration: 'none' }}
                  href={`${apiBase}/api/ndvi/raster?lat=${singleData.lat}&lng=${singleData.lng}&date=${singleData.acquisitionDate}&provider=sentinel2`}
                  target="_blank"
                  rel="noreferrer"
                >
                  ⬇ Download Georeferenced NDVI GeoTIFF
                </a>
              </div>
            </>
          )}

          {singleData.ndwiImageDataUrl && (
            <>
              <IndexLegend mode="ndwi" />
              <div className="sat-ndvi-meta-bar">
                <span>
                  McFeeters <code>NDWI = (B03 − B08) / (B03 + B08)</code>{' '}
                  <small>(distinct from Xu MNDWI B03/B11 SWIR)</small>
                </span>
                <a
                  className="gis-preset-chip"
                  style={{ textDecoration: 'none' }}
                  href={`${apiBase}/api/ndwi/raster?lat=${singleData.lat}&lng=${singleData.lng}&date=${singleData.acquisitionDate}&provider=sentinel2`}
                  target="_blank"
                  rel="noreferrer"
                >
                  ⬇ Download Georeferenced NDWI GeoTIFF
                </a>
              </div>
            </>
          )}

          {!singleData.ndviImageDataUrl && !singleData.ndwiImageDataUrl && (
            <div className="status-pill needs-review" style={{ marginTop: '0.5rem', lineHeight: 1.4 }}>
              ⚠️ Spectral bands B03 (Green), B04 (Red) &amp; B08 (NIR) missing on this RGB source; NDVI and McFeeters NDWI require genuine Sentinel-2 spectral bands.
            </div>
          )}

          {singleData.assetReferences && Object.keys(singleData.assetReferences).length > 0 && (
            <div className="sat-hotspot-list">
              {Object.entries(singleData.assetReferences).map(([key, href]) => (
                <a
                  key={key}
                  href={href}
                  target="_blank"
                  rel="noreferrer"
                  className="sat-hotspot-chip"
                  style={{ textDecoration: 'none' }}
                >
                  🔗 {key}
                </a>
              ))}
            </div>
          )}
        </article>
      )}

      {/* Empty State */}
      {!loading &&
        !error &&
        !singleData &&
        (!compareData ||
          (compareData.providers && Object.keys(compareData.providers).length === 0)) && (
          <div className="panel sat-empty-state">
            <span className="eyebrow">Ready for Imagery Retrieval</span>
            <h3>
              {compareData && Object.keys(compareData.providers || {}).length === 0
                ? 'No satellite imagery returned for the selected filters'
                : 'Select a location and time period to inspect satellite imagery'}
            </h3>
            <p className="muted-copy">
              {compareData && Object.keys(compareData.providers || {}).length === 0
                ? 'Try widening your date periods, raising the maximum cloud threshold, or switching providers.'
                : 'Pick coordinates, search a watershed place, or draw a boundary on the map, then fetch genuine imagery from Copernicus CDSE or Esri Wayback.'}
            </p>
            <button
              type="button"
              className="primary-action"
              onClick={() => runSatelliteFetch()}
            >
              {mode === 'compare' ? '🛰️ Load Before & After Imagery' : '🛰️ Load Location Snapshot'}
            </button>
          </div>
        )}
    </section>
  );
}
