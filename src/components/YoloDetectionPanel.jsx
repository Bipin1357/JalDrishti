import React, { useEffect, useMemo, useState } from 'react';

export const YOLO_TARGET_CLASSES = [
  { key: 'water_bodies', label: 'Water bodies', shortLabel: 'Water bodies', color: '#0284c7' },
  { key: 'garbage_waste', label: 'Garbage and waste accumulation', shortLabel: 'Garbage', color: '#dc2626' },
  { key: 'encroachment', label: 'Encroachment', shortLabel: 'Encroachment', color: '#ea580c' },
  { key: 'vegetation', label: 'Vegetation', shortLabel: 'Vegetation', color: '#16a34a' },
  { key: 'drainage_systems', label: 'Drainage systems', shortLabel: 'Drainage', color: '#7c3aed' },
];

export const YOLO_CLASS_COLORS = Object.fromEntries(
  YOLO_TARGET_CLASSES.map((c) => [c.key, c.color])
);

/**
 * Compute grouped category counts and KPI metrics purely from real detection records.
 */
export function computeDetectionMetrics(runs = []) {
  const countsMap = Object.fromEntries(
    YOLO_TARGET_CLASSES.map((c) => [c.key, { ...c, count: 0, confSum: 0, avgConfidence: null }])
  );
  let totalDetections = 0;
  let geoReferencedCount = 0;
  let confSumAll = 0;

  const flattened = [];
  for (const run of runs) {
    for (const det of run.detections || []) {
      totalDetections += 1;
      const conf = Number(det.confidence || 0);
      confSumAll += conf;
      if (det.geo && det.geo.centerLat != null && det.geo.centerLng != null) {
        geoReferencedCount += 1;
      }
      if (det.targetClassKey && countsMap[det.targetClassKey]) {
        countsMap[det.targetClassKey].count += 1;
        countsMap[det.targetClassKey].confSum += conf;
      }
      flattened.push({
        ...det,
        runId: run.runId,
        timestamp: run.timestamp,
        source: run.source,
        imageDimensions: run.imageDimensions,
        previewDataUrl: run.previewDataUrl || null,
      });
    }
  }

  const categorySummaries = YOLO_TARGET_CLASSES.map((spec) => {
    const entry = countsMap[spec.key];
    return {
      key: spec.key,
      label: spec.label,
      shortLabel: spec.shortLabel,
      color: spec.color,
      count: entry.count,
      avgConfidence: entry.count > 0 ? entry.confSum / entry.count : null,
    };
  });

  return {
    runsCount: runs.length,
    totalDetections,
    geoReferencedCount,
    avgConfidencePct: totalDetections > 0 ? (confSumAll / totalDetections) * 100 : null,
    categorySummaries,
    flattened,
  };
}

/**
 * Extensible YOLOv11 Computer Vision Inspection, Inference & Analytics Panel.
 * Connects to /api/yolo/status, /api/yolo/detect, and /api/yolo/detections.
 */
export default function YoloDetectionPanel({
  apiBase = '',
  gps = '18.9186, 74.4172',
  externalRuns = null,
  externalCategoryFilter = null,
  onCategoryFilterChange = null,
  onDetectionComplete = null,
  onViewOnMap = null,
  title = 'Environmental & Watershed Feature Detection',
  eyebrow = 'YOLOv11 Object Detection Pipeline',
}) {
  const [statusData, setStatusData] = useState(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [statusError, setStatusError] = useState('');

  const [sourceMode, setSourceMode] = useState('upload'); // 'upload' | 'satellite'
  const [imagePreview, setImagePreview] = useState('');
  const [satProvider, setSatProvider] = useState('sentinel2');
  const [satDate, setSatDate] = useState('2025-02-15');
  const [gpsInput, setGpsInput] = useState(gps || '18.9186, 74.4172');
  const [confThreshold, setConfThreshold] = useState(0.25);

  const [detectLoading, setDetectLoading] = useState(false);
  const [detectError, setDetectError] = useState('');
  const [localRuns, setLocalRuns] = useState([]);
  const [internalFilter, setInternalFilter] = useState('all');

  const activeCategoryFilter = externalCategoryFilter ?? internalFilter;
  const setCategoryFilter = (cat) => {
    setInternalFilter(cat);
    if (onCategoryFilterChange) onCategoryFilterChange(cat);
  };

  useEffect(() => {
    if (gps) setGpsInput(gps);
  }, [gps]);

  const fetchYoloStatusAndHistory = async () => {
    setStatusLoading(true);
    setStatusError('');
    try {
      const [statusRes, detRes] = await Promise.all([
        fetch(`${apiBase}/api/yolo/status`),
        fetch(`${apiBase}/api/yolo/detections`),
      ]);
      const statusJson = await statusRes.json().catch(() => ({}));
      if (!statusRes.ok) throw new Error(statusJson.detail || `HTTP ${statusRes.status}`);
      setStatusData(statusJson);
      if (statusJson.defaultConfThreshold != null) {
        setConfThreshold(Number(statusJson.defaultConfThreshold));
      }
      if (detRes && detRes.ok) {
        const detJson = await detRes.json().catch(() => null);
        if (detJson?.runs && Array.isArray(detJson.runs) && detJson.runs.length > 0) {
          setLocalRuns((prev) => {
            const localById = new Map(prev.map((r) => [r.runId, r]));
            return detJson.runs.map((r) => ({
              ...r,
              previewDataUrl: r.previewDataUrl || localById.get(r.runId)?.previewDataUrl || null,
            }));
          });
        }
      }
    } catch (err) {
      setStatusError(err.message || 'Unable to inspect YOLOv11 status.');
    } finally {
      setStatusLoading(false);
    }
  };

  useEffect(() => {
    fetchYoloStatusAndHistory();
  }, [apiBase]);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onloadend = () => {
      setImagePreview(String(reader.result || ''));
      setDetectError('');
    };
    reader.readAsDataURL(file);
  };

  const runYoloInference = async () => {
    setDetectLoading(true);
    setDetectError('');

    const parts = gpsInput.split(',').map((s) => Number(s.trim()));
    const hasCoords = parts.length === 2 && !isNaN(parts[0]) && !isNaN(parts[1]);

    const payload =
      sourceMode === 'upload'
        ? {
            imageBase64: imagePreview,
            gps: gpsInput,
            confThreshold: Number(confThreshold),
          }
        : {
            satelliteProvider: satProvider,
            lat: hasCoords ? parts[0] : 18.9186,
            lng: hasCoords ? parts[1] : 74.4172,
            date: satDate,
            confThreshold: Number(confThreshold),
          };

    try {
      const res = await fetch(`${apiBase}/api/yolo/detect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      const enrichedRun = {
        ...data,
        runId: data.runId || `RUN-${Date.now()}`,
        previewDataUrl: data.previewDataUrl || (sourceMode === 'upload' ? imagePreview : null),
      };
      setLocalRuns((prev) => [enrichedRun, ...prev].slice(0, 50));
      if (onDetectionComplete) {
        onDetectionComplete(enrichedRun);
      }
      // Refresh model loaded state without overwriting current preview/runs
      fetch(`${apiBase}/api/yolo/status`)
        .then((r) => (r.ok ? r.json() : null))
        .then((s) => { if (s) setStatusData(s); })
        .catch(() => {});
    } catch (err) {
      setDetectError(err.message || 'YOLOv11 inference failed.');
    } finally {
      setDetectLoading(false);
    }
  };

  const runsToDisplay = useMemo(() => {
    if (Array.isArray(externalRuns) && externalRuns.length > 0) {
      // Merge local runs with preview URLs if present
      const previewById = new Map(localRuns.map((r) => [r.runId, r.previewDataUrl]));
      return externalRuns.map((r) => ({
        ...r,
        previewDataUrl: r.previewDataUrl || previewById.get(r.runId) || null,
      }));
    }
    return localRuns;
  }, [externalRuns, localRuns]);

  const metrics = useMemo(() => computeDetectionMetrics(runsToDisplay), [runsToDisplay]);

  const filteredDetections = useMemo(() => {
    if (activeCategoryFilter === 'all') return metrics.flattened;
    return metrics.flattened.filter(
      (det) =>
        det.targetClassKey === activeCategoryFilter ||
        det.label?.toLowerCase().replace(/[^a-z0-9]+/g, '_') === activeCategoryFilter
    );
  }, [metrics.flattened, activeCategoryFilter]);

  const latestRun = runsToDisplay[0] || null;
  const activePreviewSrc = latestRun?.previewDataUrl || (sourceMode === 'upload' ? imagePreview : '');
  const latestRunFilteredBoxes = useMemo(() => {
    if (!latestRun?.detections) return [];
    if (activeCategoryFilter === 'all') return latestRun.detections;
    return latestRun.detections.filter(
      (det) => det.targetClassKey === activeCategoryFilter
    );
  }, [latestRun, activeCategoryFilter]);

  const coverage = statusData?.classCoverage;
  const supportedKeys = new Set((coverage?.supportedTargetClasses || []).map((c) => c.key));

  return (
    <section className="sat-section" aria-label="YOLOv11 computer vision detection">
      <div className="panel wide">
        <div className="panel-heading" style={{ flexWrap: 'wrap' }}>
          <div>
            <span className="eyebrow">{eyebrow}</span>
            <h2>{title}</h2>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
            <span
              className={`status-pill ${statusData?.modelLoaded ? 'verified' : 'needs-review'}`}
            >
              {statusLoading
                ? '⏳ Inspecting...'
                : statusData?.modelLoaded
                  ? `✓ Loaded (${statusData.architecture?.backend})`
                  : '⚠️ Weights Not Loaded'}
            </span>
            <button
              type="button"
              className="gis-preset-chip"
              onClick={fetchYoloStatusAndHistory}
              disabled={statusLoading}
            >
              🔄 Refresh Status
            </button>
          </div>
        </div>

        {statusError && (
          <div className="status-pill needs-review" style={{ marginBottom: '0.75rem' }}>
            ⚠️ {statusError}
          </div>
        )}

        {statusData && (
          <div className="yolo-status-grid">
            <div className="sat-stat">
              <span>Weights &amp; Architecture</span>
              <strong>{statusData.weightsAvailable ? statusData.architecture?.architectureHint : 'Missing .pt / .onnx'}</strong>
              <small>
                {statusData.weightsPath || 'Set YOLO_WEIGHTS_PATH or add yolo/weights/best.pt'}
              </small>
            </div>
            <div className="sat-stat">
              <span>Compute Accelerator</span>
              <strong>{statusData.compute?.device?.toUpperCase()}</strong>
              <small>{statusData.compute?.accelerator}</small>
            </div>
            <div className="sat-stat">
              <span>Dataset YAML (`yolo/data.yaml`)</span>
              <strong>{Object.values(statusData.dataset?.configuredNames || {}).join(', ') || 'None'}</strong>
              <small>Trained classes mapped: {coverage?.trainedClassCount ?? 0}</small>
            </div>
            <div className="sat-stat">
              <span>5 Target Classes Coverage</span>
              <strong>{coverage?.supportedTargetClasses?.length || 0} / 5 Supported</strong>
              <small>
                {coverage?.allTargetClassesCovered
                  ? 'All target environmental classes trained'
                  : `Missing ${coverage?.missingTargetClasses?.length || 5} target classes`}
              </small>
            </div>
          </div>
        )}

        {/* Dynamic Live Dashboard Summary Calculated Purely from Real Detections */}
        <div className="sat-stats-row" style={{ marginTop: '0.85rem' }} aria-label="YOLO detection dashboard statistics">
          <div className="sat-stat">
            <span>Total Detected Objects</span>
            <strong>{metrics.totalDetections}</strong>
            <small>Across {metrics.runsCount} inference run{metrics.runsCount === 1 ? '' : 's'}</small>
          </div>
          <div className="sat-stat">
            <span>Geo-Referenced Objects</span>
            <strong>{metrics.geoReferencedCount}</strong>
            <small>Mapped to GIS coordinates</small>
          </div>
          <div className="sat-stat">
            <span>Mean Confidence Score</span>
            <strong>{metrics.avgConfidencePct != null ? `${metrics.avgConfidencePct.toFixed(1)}%` : '—'}</strong>
            <small>{metrics.totalDetections > 0 ? 'Computed from active detections' : 'Awaiting detection run'}</small>
          </div>
          <div className="sat-stat">
            <span>Active Filter Results</span>
            <strong>{filteredDetections.length}</strong>
            <small>{activeCategoryFilter === 'all' ? 'Showing all classes' : `Filtered: ${activeCategoryFilter}`}</small>
          </div>
        </div>

        {/* Grouped Category Summary + 5-Class Interactive Filters */}
        <div className="yolo-category-section">
          <div className="yolo-filter-bar" role="group" aria-label="Filter detections by environmental category">
            <button
              type="button"
              className={`gis-preset-chip ${activeCategoryFilter === 'all' ? 'active' : ''}`}
              onClick={() => setCategoryFilter('all')}
            >
              All ({metrics.totalDetections})
            </button>
            {metrics.categorySummaries.map((cat) => {
              const isTrained = statusData ? supportedKeys.has(cat.key) : true;
              return (
                <button
                  key={cat.key}
                  type="button"
                  className={`gis-preset-chip ${activeCategoryFilter === cat.key ? 'active' : ''}`}
                  onClick={() => setCategoryFilter(cat.key)}
                  title={isTrained ? `${cat.label}: ${cat.count} detected` : `${cat.label}: Not trained in current weights`}
                >
                  <i className="yolo-dot" style={{ background: cat.color }} />
                  {cat.shortLabel} ({cat.count})
                  {statusData && !isTrained ? ' · Not Trained' : ''}
                </button>
              );
            })}
          </div>
        </div>

        {/* Detection Controls */}
        <div className="sat-query-bar" style={{ marginTop: '0.9rem' }}>
          <div className="sat-field">
            <label className="form-label">Input Imagery Source</label>
            <div className="sat-view-pills" role="group" aria-label="YOLO input source">
              <button
                type="button"
                className={`sat-pill-btn ${sourceMode === 'upload' ? 'active' : ''}`}
                onClick={() => setSourceMode('upload')}
              >
                Geo-Tagged Field Upload
              </button>
              <button
                type="button"
                className={`sat-pill-btn ${sourceMode === 'satellite' ? 'active' : ''}`}
                onClick={() => setSourceMode('satellite')}
              >
                Satellite Imagery
              </button>
            </div>
          </div>

          {sourceMode === 'upload' ? (
            <div className="sat-field">
              <label className="form-label" htmlFor="yolo-file-input">Field Photo or GeoTIFF</label>
              <input
                id="yolo-file-input"
                type="file"
                accept="image/*,.tif,.tiff"
                className="form-input"
                onChange={handleFileChange}
              />
            </div>
          ) : (
            <>
              <div className="sat-field">
                <label className="form-label" htmlFor="yolo-sat-provider">Satellite Provider</label>
                <select
                  id="yolo-sat-provider"
                  className="form-select"
                  value={satProvider}
                  onChange={(e) => setSatProvider(e.target.value)}
                >
                  <option value="sentinel2">Sentinel-2 L2A (Element84 10m)</option>
                  <option value="esri_wayback">Esri World Imagery Wayback (~1.5m)</option>
                  <option value="copernicus_cdse">Copernicus CDSE</option>
                </select>
              </div>
              <div className="sat-field">
                <label className="form-label" htmlFor="yolo-sat-date">Target Date</label>
                <input
                  id="yolo-sat-date"
                  type="date"
                  className="form-input"
                  value={satDate}
                  onChange={(e) => setSatDate(e.target.value)}
                />
              </div>
            </>
          )}

          <div className="sat-field">
            <label className="form-label" htmlFor="yolo-gps-input">Geotag (Lat, Lng)</label>
            <input
              id="yolo-gps-input"
              type="text"
              className="form-input"
              value={gpsInput}
              onChange={(e) => setGpsInput(e.target.value)}
              placeholder="18.9186, 74.4172"
            />
          </div>

          <div className="sat-field">
            <label className="form-label" htmlFor="yolo-conf-slider">
              Confidence Threshold ({Math.round(confThreshold * 100)}%)
            </label>
            <input
              id="yolo-conf-slider"
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={confThreshold}
              onChange={(e) => setConfThreshold(Number(e.target.value))}
            />
          </div>

          <div className="sat-field sat-submit-wrap" style={{ display: 'flex', gap: '0.45rem', flexDirection: 'row', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="primary-action"
              disabled={detectLoading || (sourceMode === 'upload' && !imagePreview)}
              onClick={runYoloInference}
            >
              {detectLoading ? '⏳ Running Inference...' : '🔎 Run YOLOv11 Detection'}
            </button>
            {onViewOnMap && metrics.geoReferencedCount > 0 && (
              <button
                type="button"
                className="secondary-action"
                onClick={onViewOnMap}
              >
                🗺️ View on GIS Map
              </button>
            )}
          </div>
        </div>

        {/* Loading State */}
        {detectLoading && (
          <div className="status-pill pending" role="status" style={{ marginTop: '0.85rem', padding: '0.65rem 1rem' }}>
            ⏳ Preprocessing image &amp; executing YOLOv11 inference...
          </div>
        )}

        {/* Error State */}
        {detectError && (
          <div className="status-pill needs-review" style={{ marginTop: '0.85rem', padding: '0.65rem 1rem', lineHeight: 1.4 }}>
            ⚠️ {detectError}
          </div>
        )}

        {/* Results / Preview Overlay / Empty State */}
        {!detectLoading && runsToDisplay.length > 0 ? (
          <div className="yolo-results-wrap">
            {latestRun && (
              <div className="sat-ndvi-meta-bar">
                <span>
                  Latest Run (<strong>{latestRun.runId}</strong>): Image{' '}
                  <strong>{latestRun.imageDimensions?.width}×{latestRun.imageDimensions?.height}px</strong> ·{' '}
                  Showing <strong>{filteredDetections.length}</strong> matching detection{filteredDetections.length === 1 ? '' : 's'}
                </span>
              </div>
            )}

            <div className="yolo-detections-grid">
              {activePreviewSrc && latestRun?.imageDimensions && (
                <div className="yolo-bbox-stage">
                  <img src={activePreviewSrc} alt="YOLOv11 detection input preview" />
                  <svg
                    className="yolo-bbox-svg"
                    viewBox={`0 0 ${latestRun.imageDimensions.width} ${latestRun.imageDimensions.height}`}
                    preserveAspectRatio="none"
                    aria-label="Bounding box overlay"
                  >
                    {latestRunFilteredBoxes.map((det) => {
                      const [x1, y1, x2, y2] = det.bbox;
                      const color = YOLO_CLASS_COLORS[det.targetClassKey] || '#0284c7';
                      return (
                        <g key={det.id}>
                          <rect
                            x={x1}
                            y={y1}
                            width={Math.max(1, x2 - x1)}
                            height={Math.max(1, y2 - y1)}
                            fill="none"
                            stroke={color}
                            strokeWidth="3"
                          />
                          <text
                            x={x1 + 4}
                            y={Math.max(14, y1 - 4)}
                            fill={color}
                            fontSize="14"
                            fontWeight="bold"
                          >
                            {det.targetClassLabel || det.label} ({(det.confidence * 100).toFixed(1)}%)
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
              )}

              {filteredDetections.length > 0 ? (
                <div className="yolo-det-list">
                  {filteredDetections.map((det, idx) => (
                    <div key={`${det.runId}-${det.id}-${idx}`} className="sat-stat">
                      <span>{det.targetClassLabel || det.label}</span>
                      <strong>{(det.confidence * 100).toFixed(1)}% confidence</strong>
                      <small>
                        BBox px: [{det.bbox.join(', ')}]
                        {det.geo?.centerLat != null && (
                          <> · 📍 {det.geo.centerLat}, {det.geo.centerLng} ({det.geo.mode})</>
                        )}
                      </small>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="sat-empty-state" style={{ padding: '1rem' }}>
                  <h3>No detections match this filter</h3>
                  <p className="muted-copy">
                    No objects detected for category filter &ldquo;{activeCategoryFilter}&rdquo; at confidence threshold ≥ {Math.round(confThreshold * 100)}%.
                  </p>
                </div>
              )}
            </div>
          </div>
        ) : !detectLoading && !detectError ? (
          <div className="sat-empty-state" style={{ marginTop: '0.85rem', padding: '1.25rem' }}>
            <span className="eyebrow">No Detections Recorded Yet</span>
            <h3>Upload a geo-tagged image or select satellite imagery to run YOLOv11</h3>
            <p className="muted-copy">
              Detection statistics, grouped category summaries, and GIS map bounding boxes update live as inference results arrive.
            </p>
          </div>
        ) : null}
      </div>
    </section>
  );
}
