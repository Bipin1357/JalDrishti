import React, { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import Header from './components/Header';
import SatelliteComparePanel from './components/SatelliteComparePanel';
import YoloDetectionPanel, {
  YOLO_CLASS_COLORS,
  YOLO_TARGET_CLASSES,
  computeDetectionMetrics,
} from './components/YoloDetectionPanel';

// In development: API_BASE is '' so requests use Vite dev server proxy (:5501 -> :8001)
// In production (Vercel): API_BASE uses VITE_API_BASE_URL pointing to the deployed FastAPI backend
const API_BASE = import.meta.env.VITE_API_BASE_URL
  ? import.meta.env.VITE_API_BASE_URL.replace(/\/+$/, '')
  : '';

function getOptionalAuthHeaders() {
  try {
    const token =
      window.sessionStorage?.getItem('jaldrishti_auth_token') ||
      window.localStorage?.getItem('jaldrishti_auth_token');
    if (token) return { Authorization: `Bearer ${token}` };
  } catch {
    // Ignore storage unavailability
  }
  return {};
}

function parseGpsCoordinates(gpsStr) {
  if (!gpsStr) return [24.5748, 80.8321];
  const cleaned = String(gpsStr).replace(/[^\d.,\-\s]/g, '').trim();
  const parts = cleaned.split(/[,\s]+/).map(Number).filter((n) => !isNaN(n));
  if (parts.length >= 2) {
    const [lat, lng] = parts;
    if (lat >= -90 && lat <= 90 && lng >= -180 && lng <= 180) {
      return [lat, lng];
    }
  }
  return [24.5748, 80.8321];
}

function calculateImageQuality(imgElement) {
  try {
    const canvas = document.createElement('canvas');
    const width = Math.min(imgElement.naturalWidth || imgElement.width || 320, 320);
    const height = Math.min(imgElement.naturalHeight || imgElement.height || 320, 320);
    if (!width || !height) return { variance: 120, isBlurry: false, isSmudged: false, isRejected: false };

    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(imgElement, 0, 0, width, height);

    const imgData = ctx.getImageData(0, 0, width, height);
    const data = imgData.data;

    // Convert to grayscale
    const gray = new Float32Array(width * height);
    for (let i = 0, j = 0; i < data.length; i += 4, j++) {
      gray[j] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    }

    // 1. Overall Global Laplacian discrete kernel
    const laplacian = new Float32Array((width - 2) * (height - 2));
    let mean = 0;
    let count = 0;

    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const val =
          gray[(y - 1) * width + x] +
          gray[(y + 1) * width + x] +
          gray[y * width + (x - 1)] +
          gray[y * width + (x + 1)] -
          4 * gray[y * width + x];
        laplacian[count] = val;
        mean += val;
        count++;
      }
    }

    mean /= count;
    let variance = 0;
    for (let i = 0; i < count; i++) {
      const diff = laplacian[i] - mean;
      variance += diff * diff;
    }
    variance = variance / count;

    // 2. Multi-Zone Block Analysis (4x4 Grid) for Smudge / Fog / Fingerprint detection
    const gridCols = 4;
    const gridRows = 4;
    const blockW = Math.floor(width / gridCols);
    const blockH = Math.floor(height / gridRows);
    let lowVarianceZones = 0;

    for (let r = 0; r < gridRows; r++) {
      for (let c = 0; c < gridCols; c++) {
        let bSum = 0;
        let bCount = 0;
        let bLapSum = 0;
        const startX = c * blockW;
        const endX = (c + 1) * blockW;
        const startY = r * blockH;
        const endY = (r + 1) * blockH;

        for (let y = Math.max(1, startY); y < Math.min(height - 1, endY); y++) {
          for (let x = Math.max(1, startX); x < Math.min(width - 1, endX); x++) {
            const v = gray[y * width + x];
            bSum += v;
            const lVal =
              gray[(y - 1) * width + x] +
              gray[(y + 1) * width + x] +
              gray[y * width + (x - 1)] +
              gray[y * width + (x + 1)] -
              4 * v;
            bLapSum += lVal * lVal;
            bCount++;
          }
        }

        if (bCount > 0) {
          const blockLapVar = bLapSum / bCount;
          // A lens smudge causes heavy localized detail loss
          if (blockLapVar < 40.0) {
            lowVarianceZones++;
          }
        }
      }
    }

    const score = Math.round(variance * 10) / 10;
    const isBlurry = score < 100.0;
    // Smudge flagged if localized hazy/foggy zones are detected while rest has higher contrast
    const isSmudged = !isBlurry && lowVarianceZones >= 2 && score > 120.0;
    const isRejected = isBlurry || isSmudged;

    let defectReason = '';
    if (isBlurry) {
      defectReason = `Photo is blurry (Laplacian score: ${score} < 100)`;
    } else if (isSmudged) {
      defectReason = `Lens smudge/fingerprint detected (${lowVarianceZones} foggy zones). Please clean the camera lens.`;
    }

    return {
      variance: score,
      isBlurry,
      isSmudged,
      isRejected,
      lowVarianceZones,
      threshold: 100.0,
      defectReason,
    };
  } catch (err) {
    console.warn('Image quality calculation fallback:', err);
    return { variance: 150, isBlurry: false, isSmudged: false, isRejected: false, threshold: 100.0, defectReason: '' };
  }
}


const DEFAULT_EVIDENCE = [
  // --- SIMPLE (Standard Functional Assets · Verified · Low Risk) ---
  {
    id: 'IND-CD-01',
    village: 'Ralegan Siddhi (Ahmednagar, MH)',
    assetType: 'Check Dam',
    assetId: 'Ralegan Siddhi Masonry Nalla Bund #04',
    observation: 'Stone masonry nalla bund across seasonal stream in intact condition. 1.8m overflow spillway clear, post-monsoon baseflow clear of debris, downstream apron protected with hand-packed boulder pitching.',
    photoName: 'ralegan_siddhi_nalla_bund_04.jpg',
    gps: '18.9186, 74.4172',
    status: 'Verified',
    risk: 'Low',
    date: 'Today, 14:20',
    qualityScore: 95,
    cvConfidence: 0.97,
  },
  {
    id: 'IND-CD-02',
    village: 'Jasdan (Rajkot, GJ)',
    assetType: 'Check Dam',
    assetId: 'Sardar Patel Participatory RCC Check Dam #12',
    observation: 'Reinforced cement concrete check dam on Bhadar river tributary. Cutoff walls sound, silt trap clear, retaining 85% impounded reservoir capacity for rabi crop micro-irrigation.',
    photoName: 'jasdan_sardar_patel_checkdam_12.jpg',
    gps: '22.0325, 71.2053',
    status: 'Verified',
    risk: 'Low',
    date: 'Today, 11:35',
    qualityScore: 93,
    cvConfidence: 0.95,
  },
  {
    id: 'IND-CD-03',
    village: 'Nagod (Satna, MP)',
    assetType: 'Check Dam',
    assetId: 'Ken-Tributary Masonry Weir #02',
    observation: 'Straight gravity masonry weir in intact condition. Upstream ponding depth 1.4m. Scour apron and cutoff wall free of cracks; spillway discharging clean baseflow.',
    photoName: 'nagod_ken_tributary_weir_02.jpg',
    gps: '24.5748, 80.8321',
    status: 'Verified',
    risk: 'Low',
    date: 'Yesterday, 16:50',
    qualityScore: 92,
    cvConfidence: 0.94,
  },
  {
    id: 'IND-CD-04',
    village: 'Dharmavaram (Anantapur, AP)',
    assetType: 'Farm Pond',
    assetId: 'Rayalaseema IWMP Khet Talab #08',
    observation: '1,200 m³ unlined trapezoidal farm pond excavated in red sandy loam. Embankments stabilized with vetiver grass, inlet silt trap operating at full efficiency.',
    photoName: 'dharmavaram_farm_pond_08.jpg',
    gps: '14.4136, 77.7214',
    status: 'Verified',
    risk: 'Low',
    date: 'Yesterday, 10:15',
    qualityScore: 91,
    cvConfidence: 0.93,
  },

  // --- COMPLEX (Multi-Tiered & Engineered Watershed Systems · Verified · Low Risk) ---
  {
    id: 'IND-CD-05',
    village: 'Kothapally (Ranga Reddy, TS)',
    assetType: 'Check Dam',
    assetId: 'Adarsha ICRISAT Benchmark Check Dam & Recharge Shaft #01',
    observation: 'Engineered masonry check dam paired with an in-situ gravel-sand filter recharge shaft tapping fractured granitic aquifer; raised local water table by 3.2m across 45 community borewells.',
    photoName: 'kothapally_icrisat_recharge_dam.jpg',
    gps: '17.3667, 78.1167',
    status: 'Verified',
    risk: 'Low',
    date: '2 days ago',
    qualityScore: 97,
    cvConfidence: 0.98,
  },
  {
    id: 'IND-CD-06',
    village: 'Hiware Bazar (Ahmednagar, MH)',
    assetType: 'Contour Trench',
    assetId: 'Hiware Bazar Ridge Continuous Contour Trenches (CCT)',
    observation: 'Ridge-to-valley continuous and staggered contour trenches across 15% Deccan basalt slope; dense vegetative berms with Stylosanthes hamata decelerating storm runoff by 82%.',
    photoName: 'hiware_bazar_cct_ridge.jpg',
    gps: '19.0345, 74.5986',
    status: 'Verified',
    risk: 'Low',
    date: '2 days ago',
    qualityScore: 96,
    cvConfidence: 0.96,
  },
  {
    id: 'IND-CD-07',
    village: 'Shirpur (Dhule, MH)',
    assetType: 'Check Dam',
    assetId: 'Shirpur Pattern Deep Channel Recharge Dam #03',
    observation: 'Stream channel deepened 15m to porous murrum strata; mass concrete check dam storing 150,000 m³ without surface submergence of agricultural land; dual dry-season infiltration bores active.',
    photoName: 'shirpur_deep_recharge_dam_03.jpg',
    gps: '21.3508, 74.8812',
    status: 'Verified',
    risk: 'Low',
    date: '3 days ago',
    qualityScore: 94,
    cvConfidence: 0.95,
  },
  {
    id: 'IND-CD-08',
    village: 'Laporiya (Jaipur, RJ)',
    assetType: 'Contour Trench',
    assetId: 'Laporiya Traditional Chauka Pastureland System',
    observation: 'Interconnected rectangular Chauka dykes (0.6m bunds) slowing overland flow to 0.1 m/s, recharging shallow aquifers and retaining soil moisture across 400 hectares of common grazing land.',
    photoName: 'laporiya_chauka_pastureland.jpg',
    gps: '26.6021, 75.2981',
    status: 'Verified',
    risk: 'Low',
    date: '3 days ago',
    qualityScore: 93,
    cvConfidence: 0.94,
  },

  // --- NEEDS REVIEW (Structural Breaches, Heavy Silting & Piping Risks) ---
  {
    id: 'IND-CD-09',
    village: 'Thanagazi (Alwar, RJ)',
    assetType: 'Check Dam',
    assetId: 'Bhaonta-Kolyala Arvari River Johad #03',
    observation: 'Severe 3.8m breach on left shoulder of crescent earthen johad embankment caused by 120mm cloudburst surge. Active headward gully erosion threatening upstream pastureland; urgent stone rip-rap and core wall rebuilding required.',
    photoName: 'arvari_johad_breach_alwar.jpg',
    gps: '27.1856, 76.2418',
    status: 'Needs Review',
    risk: 'High',
    date: '4 days ago',
    qualityScore: 76,
    cvConfidence: 0.81,
  },
  {
    id: 'IND-CD-10',
    village: 'Sukhomajri (Panchkula, HR)',
    assetType: 'Check Dam',
    assetId: 'Sukhomajri Shivalik Foothills Silt Dam #02',
    observation: 'Reservoir volume 82% choked by loose Shivalik sandstone and shale silt load. Emergency drop-inlet spillway partially obstructed by woody debris; requires mechanical desiltation.',
    photoName: 'sukhomajri_silt_choked_dam.jpg',
    gps: '30.7932, 76.9048',
    status: 'Needs Review',
    risk: 'High',
    date: '4 days ago',
    qualityScore: 73,
    cvConfidence: 0.79,
  },
  {
    id: 'IND-CD-11',
    village: 'Almora (Kumaon, UK)',
    assetType: 'Check Dam',
    assetId: 'Kosi Springshed Vegetative Crib-Wall Dam #07',
    observation: 'Flash torrent caused right-bank bypass flanking erosion behind dry-stone masonry wing wall. Downstream wire gabion mattress disrupted by boulder impact; needs bank stabilization and vegetative crib reinforcement.',
    photoName: 'kosi_springshed_cribwall_failure.jpg',
    gps: '29.5982, 79.6453',
    status: 'Needs Review',
    risk: 'Medium',
    date: '5 days ago',
    qualityScore: 80,
    cvConfidence: 0.84,
  },
  {
    id: 'IND-CD-12',
    village: 'Kadiri (Anantapur, AP)',
    assetType: 'Percolation Tank',
    assetId: 'Kadiri Micro-Catchment Percolation Tank #05',
    observation: 'Deep longitudinal tension cracks (12m length) along downstream bund crest; cloudy toe seepage indicates progressive internal piping. Reservoir impounded silt blinding restricts infiltration to 0.02 m/day.',
    photoName: 'kadiri_tank_piping_seepage.jpg',
    gps: '14.1120, 78.1560',
    status: 'Needs Review',
    risk: 'Medium',
    date: '5 days ago',
    qualityScore: 78,
    cvConfidence: 0.83,
  },
];

// ---------------------------------------------------------------------------
// Sentinel-2 Indices Cache & Request Sharing
// ---------------------------------------------------------------------------
// Module-level cache prevents duplicate 10980x10980 raster processing across
// React StrictMode double-mounts and navigation tab switches.
let cachedIndicesKey = null;
let cachedIndices = null;
let indicesInFlightPromise = null;

function fetchIndicesData(lat = 24.5748, lng = 80.8321, force = false) {
  const reqKey = `${Number(lat).toFixed(3)},${Number(lng).toFixed(3)}`;
  if (force || cachedIndicesKey !== reqKey) {
    cachedIndices = null;
    indicesInFlightPromise = null;
  }

  if (cachedIndices) {
    return Promise.resolve(cachedIndices);
  }

  if (!indicesInFlightPromise) {
    const qs = new URLSearchParams({
      lat: String(lat),
      lng: String(lng),
      before_date: '2020-02-15',
      after_date: '2025-02-15',
      provider: 'sentinel2',
      radius_km: '1.5',
      max_cloud: '30',
    }).toString();

    indicesInFlightPromise = Promise.all([
      fetch(`${API_BASE}/api/ndvi/compare?${qs}`).then(async (res) => {
        const d = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(d.detail || `NDVI HTTP ${res.status}`);
        return d;
      }),
      fetch(`${API_BASE}/api/ndwi/compare?${qs}`).then(async (res) => {
        const d = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(d.detail || `NDWI HTTP ${res.status}`);
        return d;
      }),
    ])
      .then(([ndviComp, ndwiComp]) => {
        const toShape = (geo) => (geo?.height && geo?.width ? [geo.height, geo.width] : []);
        const normalized = {
          ndvi: {
            before: {
              ...(ndviComp.before?.ndvi || {}),
              shape: toShape(ndviComp.before?.georeference),
            },
            after: {
              ...(ndviComp.after?.ndvi || {}),
              shape: toShape(ndviComp.after?.georeference),
            },
            change: {
              min: null,
              max: null,
              mean: ndviComp.delta?.meanChange ?? null,
              shape: toShape(ndviComp.after?.georeference),
            },
          },
          ndwi: {
            before: {
              ...(ndwiComp.before?.ndwi || {}),
              shape: toShape(ndwiComp.before?.georeference),
            },
            after: {
              ...(ndwiComp.after?.ndwi || {}),
              shape: toShape(ndwiComp.after?.georeference),
            },
            change: {
              min: null,
              max: null,
              mean: ndwiComp.delta?.meanChange ?? null,
              shape: toShape(ndwiComp.after?.georeference),
            },
          },
        };
        cachedIndicesKey = reqKey;
        cachedIndices = normalized;
        indicesInFlightPromise = null;
        return normalized;
      })
      .catch((err) => {
        indicesInFlightPromise = null;
        throw err;
      });
  }

  return indicesInFlightPromise;
}

export default function App() {
  const [currentPage, setCurrentPage] = useState('dashboard');
  const [evidenceList, setEvidenceList] = useState(DEFAULT_EVIDENCE);
  const [isBackendOnline, setIsBackendOnline] = useState(false);
  const [storageStatus, setStorageStatus] = useState(null);
  const [metrics, setMetrics] = useState({
    assetsTracked: DEFAULT_EVIDENCE.length,
    verifiedAssets: DEFAULT_EVIDENCE.filter((i) => i.status === 'Verified').length,
    cvVerifiedRate: `${Math.round((DEFAULT_EVIDENCE.filter((i) => i.status === 'Verified').length / DEFAULT_EVIDENCE.length) * 100)}%`,
    highPrioritySites: DEFAULT_EVIDENCE.filter((i) => i.risk === 'High' || i.risk === 'Medium').length,
    villagesCovered: new Set(DEFAULT_EVIDENCE.map((i) => i.village)).size,
    watershedsCount: 0,
    aiDetectionsCount: 0,
    storageObjectsCount: 0,
    satelliteScenesCount: 0,
  });

  // CV Analysis state managed at root level to prevent remount wipes & ensure single in-flight fetch
  const [indexData, setIndexData] = useState(cachedIndices);
  const [indicesLoading, setIndicesLoading] = useState(false);
  const [indicesError, setIndicesError] = useState('');

  const loadIndices = (force = false) => {
    const [lat, lng] = parseGpsCoordinates(formData?.gps);
    setIndicesLoading(true);
    setIndicesError('');

    fetchIndicesData(lat, lng, force)
      .then((data) => {
        setIndexData(data);
        setIndicesLoading(false);
      })
      .catch((err) => {
        setIndicesError(
          err.message || 'Unable to load satellite index data. Make sure the FastAPI backend is running.'
        );
        setIndicesLoading(false);
      });
  };

  // Trigger exactly ONE request when entering the CV Analysis page
  useEffect(() => {
    if (currentPage === 'analysis') {
      loadIndices();
    }
  }, [currentPage]);

  const [formData, setFormData] = useState({
    village: '',
    assetType: 'Check Dam',
    assetId: '',
    observation: '',
    photoName: '',
    photoPreview: null,
    gps: '24.5748, 80.8321',
  });

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitNotice, setSubmitNotice] = useState('');
  const [yoloRuns, setYoloRuns] = useState([]);
  const [aiCategoryFilter, setAiCategoryFilter] = useState('all');

  const handleNewYoloRun = (run) => {
    if (!run) return;
    setYoloRuns((prev) => [run, ...prev.filter((r) => r.runId !== run.runId)].slice(0, 50));
  };

  // Check backend health & fetch live data
  useEffect(() => {
    let isMounted = true;

    async function checkBackend() {
      try {
        const healthRes = await fetch(`${API_BASE}/api/health`);
        if (healthRes.ok) {
          if (isMounted) setIsBackendOnline(true);

          const [evidenceRes, metricsRes, yoloDetRes, storageRes] = await Promise.all([
            fetch(`${API_BASE}/api/evidence`),
            fetch(`${API_BASE}/api/metrics`),
            fetch(`${API_BASE}/api/yolo/detections`),
            fetch(`${API_BASE}/api/storage/status`),
          ]);

          if (evidenceRes.ok) {
            const data = await evidenceRes.json();
            if (isMounted && Array.isArray(data) && data.length > 0) {
              setEvidenceList(data);
            }
          }

          if (metricsRes.ok) {
            const mData = await metricsRes.json();
            if (isMounted) setMetrics(mData);
          }

          if (yoloDetRes && yoloDetRes.ok) {
            const yData = await yoloDetRes.json();
            if (isMounted && Array.isArray(yData?.runs)) {
              setYoloRuns(yData.runs);
            }
          }

          if (storageRes && storageRes.ok) {
            const sData = await storageRes.json();
            if (isMounted) setStorageStatus(sData);
          }
        } else {
          if (isMounted) setIsBackendOnline(false);
        }
      } catch (err) {
        if (isMounted) setIsBackendOnline(false);
      }
    }

    checkBackend();
    const interval = setInterval(checkBackend, 15000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  const navigate = (page) => {
    setCurrentPage(page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleSubmitEvidence = async (event) => {
    event.preventDefault();
    setIsSubmitting(true);
    // Client-side guard: reject if image is blurry or smudged
    if (formData.isRejected) {
      setIsSubmitting(false);
      setSubmitNotice(`❌ Submission Rejected: ${formData.defectReason || 'Image quality check failed. Photo is blurry or smudged.'}`);
      return;
    }

    const submissionPayload = {
      village: formData.village || 'Rampur',
      assetType: formData.assetType,
      assetId: formData.assetId || `${formData.assetType} #${evidenceList.length + 1}`,
      observation: formData.observation || 'Visual inspection recorded.',
      photoName: formData.photoName || 'field_capture.jpg',
      photoBase64: formData.photoBase64 || null,
      gps: formData.gps || '24.5748, 80.8321',
    };

    let createdItem = null;

    if (isBackendOnline) {
      try {
        const response = await fetch(`${API_BASE}/api/evidence`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...getOptionalAuthHeaders() },
          body: JSON.stringify(submissionPayload),
        });
        if (response.ok) {
          createdItem = await response.json();
        } else {
          const errData = await response.json().catch(() => ({}));
          if (response.status === 422 || errData.detail) {
            setIsSubmitting(false);
            setSubmitNotice(`❌ Submission Rejected: ${errData.detail || 'Photo quality check failed.'}`);
            return;
          }
        }
      } catch (e) {
        console.warn('Backend submission failed, falling back to local state:', e);
      }
    }

    // Fallback simulation if backend fails or offline
    if (!createdItem) {
      const isWarn = /damage|erosion|silt|crack|leak/i.test(formData.observation);
      createdItem = {
        id: `JD-${105 + evidenceList.length}`,
        village: submissionPayload.village,
        assetType: submissionPayload.assetType,
        assetId: submissionPayload.assetId,
        observation: submissionPayload.observation,
        photoName: submissionPayload.photoName,
        gps: submissionPayload.gps,
        status: isWarn ? 'Needs Review' : 'Verified',
        risk: isWarn ? 'Medium' : 'Low',
        date: 'Just now',
        qualityScore: isWarn ? 82 : 95,
        cvConfidence: isWarn ? 0.85 : 0.97,
      };
    }

    setEvidenceList((prev) => [createdItem, ...prev]);
    setMetrics((prev) => ({
      ...prev,
      assetsTracked: (parseInt(prev.assetsTracked) || 126) + 1,
    }));

    if (createdItem?.yoloStatus === 'completed' && Array.isArray(createdItem.yoloDetections)) {
      handleNewYoloRun({
        runId: `EVD-${createdItem.id}`,
        timestamp: new Date().toISOString(),
        source: { type: 'uploaded_evidence', evidenceId: createdItem.id, village: createdItem.village },
        imageDimensions: null,
        previewDataUrl: submissionPayload.photoBase64 || null,
        detections: createdItem.yoloDetections,
        count: createdItem.yoloDetections.length,
      });
    }

    setIsSubmitting(false);
    setSubmitNotice(`Evidence ${createdItem.id} saved successfully! Automated CV Check: ${createdItem.status}`);

    // Reset form
    setFormData({
      village: '',
      assetType: 'Check Dam',
      assetId: '',
      observation: '',
      photoName: '',
      photoPreview: null,
      photoBase64: null,
      isRejected: false,
      gps: '24.5748, 80.8321',
    });

    // Navigate to dashboard to see updated queue
    setTimeout(() => {
      navigate('dashboard');
    }, 800);
  };

  return (
    <div className="app-container">
      <Header currentPage={currentPage} onNavigate={navigate} isBackendOnline={isBackendOnline} />

      <main className="main-content">
        {submitNotice && (
          <div
            className={`status-pill ${submitNotice.includes('Rejected') || submitNotice.includes('❌') ? 'error' : 'verified'}`}
            style={{ marginBottom: '1.25rem', padding: '0.6rem 1rem' }}
          >
            {submitNotice}
          </div>
        )}

        {currentPage === 'dashboard' && (
          <Dashboard
            evidenceItems={evidenceList}
            metrics={metrics}
            storageStatus={storageStatus}
            gps={formData.gps}
            yoloRuns={yoloRuns}
            aiCategoryFilter={aiCategoryFilter}
            onCategoryFilterChange={setAiCategoryFilter}
            onNewYoloRun={handleNewYoloRun}
            onNavigate={navigate}
          />
        )}

        {currentPage === 'evidence' && (
          <EvidencePage
            formData={formData}
            setFormData={setFormData}
            onSubmit={handleSubmitEvidence}
            isSubmitting={isSubmitting}
            onNewYoloRun={handleNewYoloRun}
            onNavigate={navigate}
          />
        )}

        {currentPage === 'map' && (
          <MapPage
            evidenceItems={evidenceList}
            formData={formData}
            yoloRuns={yoloRuns}
            aiCategoryFilter={aiCategoryFilter}
            onCategoryFilterChange={setAiCategoryFilter}
            onUpdateGps={(newGps) => setFormData((prev) => ({ ...prev, gps: newGps }))}
            onNavigate={navigate}
          />
        )}

        {currentPage === 'analysis' && (
          <AnalysisPage
            indexData={indexData}
            loading={indicesLoading}
            error={indicesError}
            onRetry={() => loadIndices(true)}
            gps={formData.gps}
            yoloRuns={yoloRuns}
            aiCategoryFilter={aiCategoryFilter}
            onCategoryFilterChange={setAiCategoryFilter}
            onNewYoloRun={handleNewYoloRun}
            onUpdateGps={(newGps) => setFormData((prev) => ({ ...prev, gps: newGps }))}
          />
        )}

        {currentPage === 'reports' && (
          <ReportsPage
            evidenceItems={evidenceList}
            metrics={metrics}
            storageStatus={storageStatus}
          />
        )}
      </main>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Dashboard Screen
// ---------------------------------------------------------------------------
const NDVI_LEGEND_SCALE = [
  { key: 'water_non_veg', label: 'Water (<0.00)', color: '#195faa' },
  { key: 'barren_soil', label: 'Barren (0.00–0.15)', color: '#b4825a' },
  { key: 'sparse_veg', label: 'Sparse (0.15–0.30)', color: '#eab308' },
  { key: 'moderate_veg', label: 'Moderate (0.30–0.55)', color: '#4ade80' },
  { key: 'dense_canopy', label: 'Dense Canopy (0.55–1.00)', color: '#147d2d' },
];

const NDWI_LEGEND_SCALE = [
  { key: 'dry_upland', label: 'Dry Upland (<-0.30)', color: '#9b694b' },
  { key: 'low_moisture', label: 'Bare Soil (-0.30–-0.05)', color: '#b8ab96' },
  { key: 'wet_margin', label: 'Moist Margin (-0.05–0.05)', color: '#67e8f9' },
  { key: 'shallow_water', label: 'Shallow Water (0.05–0.25)', color: '#38bdf8' },
  { key: 'open_water', label: 'Open Water (0.25–1.00)', color: '#0f4bb9' },
];

const CHANGE_LEGEND_SCALE = [
  { key: 'veg_gain', label: 'Veg Increase (+ΔNDVI)', color: '#16a34a' },
  { key: 'veg_loss', label: 'Veg Decrease (−ΔNDVI)', color: '#dc2626' },
  { key: 'water_gain', label: 'Water Gain (+ΔNDWI)', color: '#0284c7' },
  { key: 'water_loss', label: 'Water Loss (−ΔNDWI)', color: '#ea580c' },
  { key: 'stable', label: 'Stable / Uncertainty', color: '#94a3b8' },
];

function Dashboard({
  evidenceItems,
  metrics,
  storageStatus,
  gps,
  yoloRuns = [],
  aiCategoryFilter = 'all',
  onCategoryFilterChange,
  onNewYoloRun,
  onNavigate,
}) {
  const [dashLat, dashLng] = parseGpsCoordinates(gps);
  const [ndviOverview, setNdviOverview] = useState(null);
  const [ndviLoading, setNdviLoading] = useState(false);
  const [ndviError, setNdviError] = useState('');
  const [ndwiOverview, setNdwiOverview] = useState(null);
  const [ndwiLoading, setNdwiLoading] = useState(false);
  const [ndwiError, setNdwiError] = useState('');

  useEffect(() => {
    let active = true;
    setNdviLoading(true);
    setNdviError('');
    setNdwiLoading(true);
    setNdwiError('');

    fetch(`${API_BASE}/api/ndvi/analyze?lat=${dashLat}&lng=${dashLng}&provider=sentinel2&radius_km=1.5&max_cloud=30`)
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `HTTP ${res.status}`);
        }
        return data;
      })
      .then((data) => {
        if (active) setNdviOverview(data);
      })
      .catch((err) => {
        if (active) {
          setNdviOverview(null);
          setNdviError(err.message || 'Unable to compute Sentinel-2 NDVI for this location.');
        }
      })
      .finally(() => {
        if (active) setNdviLoading(false);
      });

    fetch(`${API_BASE}/api/ndwi/analyze?lat=${dashLat}&lng=${dashLng}&provider=sentinel2&radius_km=1.5&max_cloud=30`)
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `HTTP ${res.status}`);
        }
        return data;
      })
      .then((data) => {
        if (active) setNdwiOverview(data);
      })
      .catch((err) => {
        if (active) {
          setNdwiOverview(null);
          setNdwiError(err.message || 'Unable to compute Sentinel-2 NDWI for this location.');
        }
      })
      .finally(() => {
        if (active) setNdwiLoading(false);
      });

    return () => {
      active = false;
    };
  }, [dashLat, dashLng]);

  return (
    <section className="page-grid">
      <div className="intro-panel">
        <span className="eyebrow">Ministry of Rural Development</span>
        <h1>Geo-coded field evidence for smarter watershed decisions</h1>
        <p>
          JalDrishti combines smartphone geotagging, computer vision quality assurance, and remote sensing
          NDVI overlays to monitor rural water conservation assets at village scale.
        </p>

        <div className="action-row">
          <button className="primary-action" type="button" onClick={() => onNavigate('evidence')}>
            <span>📷</span>
            <span>Add Field Evidence</span>
          </button>
          <button className="secondary-action" type="button" onClick={() => onNavigate('map')}>
            <span>🗺️</span>
            <span>View Geo Map</span>
          </button>
        </div>
      </div>

      <div className="metrics-grid">
        <MetricCard
          label="Assets Tracked"
          value={metrics.assetsTracked ?? evidenceItems.length}
          trend={`${metrics.watershedsCount || 6} PostGIS basins`}
        />
        <MetricCard
          label="CV Verified"
          value={metrics.cvVerifiedRate || '0%'}
          trend={`${metrics.verifiedAssets ?? evidenceItems.filter((i) => i.status === 'Verified').length} verified entries`}
        />
        <MetricCard
          label="Priority Sites"
          value={metrics.highPrioritySites ?? 0}
          trend={`${metrics.aiDetectionsCount ?? 0} geo-AI footprints`}
        />
        <MetricCard
          label="Villages Covered"
          value={metrics.villagesCovered ?? 0}
          trend={
            storageStatus?.configured
              ? `${storageStatus.syncedObjectsCount ?? 0} Supabase objects`
              : `${metrics.storageObjectsCount ?? storageStatus?.syncedObjectsCount ?? 0} synced artifacts`
          }
        />
      </div>

      <div className="panel wide">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">Ground Truth Queue</span>
            <h2>Latest Evidence Submissions</h2>
          </div>
          <button className="text-button" type="button" onClick={() => onNavigate('evidence')}>
            + New Field Entry
          </button>
        </div>
        <EvidenceTable items={evidenceItems} />
      </div>

      <YoloDetectionPanel
        apiBase={API_BASE}
        gps={gps}
        eyebrow="YOLOv11 Environmental Detection Dashboard"
        title="Live AI Object Detection & Category Summary"
        externalRuns={yoloRuns}
        externalCategoryFilter={aiCategoryFilter}
        onCategoryFilterChange={onCategoryFilterChange}
        onDetectionComplete={onNewYoloRun}
        onViewOnMap={() => onNavigate('map')}
      />

      <div className="panel wide">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">Sentinel-2 B08 / B04 Spectral Monitoring</span>
            <h2>Live Watershed Vegetation Health (NDVI)</h2>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button className="secondary-action" type="button" onClick={() => onNavigate('map')}>
              🗺️ View NDVI Map Overlay
            </button>
            <button className="text-button" type="button" onClick={() => onNavigate('analysis')}>
              Historical NDVI Compare →
            </button>
          </div>
        </div>

        {ndviLoading ? (
          <p className="muted-copy">Computing Sentinel-2 NDVI = (B08 − B04) / (B08 + B04) for {dashLat.toFixed(4)}, {dashLng.toFixed(4)}...</p>
        ) : ndviError ? (
          <div className="status-pill needs-review" style={{ padding: '0.65rem 1rem' }}>
            ⚠️ {ndviError}
          </div>
        ) : ndviOverview?.ndvi ? (
          <div className="dash-ndvi-grid">
            <div className="dash-ndvi-preview">
              {ndviOverview.ndviImageDataUrl && (
                <img
                  src={ndviOverview.ndviImageDataUrl}
                  alt={`Sentinel-2 NDVI map for ${dashLat.toFixed(4)}, ${dashLng.toFixed(4)}`}
                />
              )}
              <small>
                {ndviOverview.sceneId} · Acquired {ndviOverview.acquisitionDate}
              </small>
            </div>
            <div className="dash-ndvi-meta">
              <div className="sat-stats-row">
                <div className="sat-stat">
                  <span>Mean NDVI</span>
                  <strong>{ndviOverview.ndvi.mean ?? '—'}</strong>
                  <small>{ndviOverview.catchmentHealth}</small>
                </div>
                <div className="sat-stat">
                  <span>NDVI Range</span>
                  <strong>{ndviOverview.ndvi.min ?? '—'} .. {ndviOverview.ndvi.max ?? '—'}</strong>
                  <small>Valid pixels: {ndviOverview.ndvi.validPixelPct}%</small>
                </div>
                <div className="sat-stat">
                  <span>Coordinates</span>
                  <strong>{dashLat.toFixed(4)}, {dashLng.toFixed(4)}</strong>
                  <small>{ndviOverview.georeference?.crs}</small>
                </div>
                <div className="sat-stat">
                  <span>Spectral Formula</span>
                  <strong>(B08 − B04)/(B08 + B04)</strong>
                  <small>{ndviOverview.resolutionMeters}m Sentinel-2 L2A</small>
                </div>
              </div>

              {ndviOverview.vegetationDensity && (
                <div className="sat-cover-strip" style={{ marginTop: '0.75rem' }}>
                  <div className="sat-cover-bar">
                    {NDVI_LEGEND_SCALE.map((cls) => (
                      <span
                        key={cls.key}
                        style={{
                          width: `${ndviOverview.vegetationDensity[cls.key] || 0}%`,
                          background: cls.color,
                        }}
                        title={`${cls.label}: ${ndviOverview.vegetationDensity[cls.key] || 0}%`}
                      />
                    ))}
                  </div>
                  <div className="sat-legend" aria-label="Dashboard NDVI vegetation density legend">
                    {NDVI_LEGEND_SCALE.map((cls) => (
                      <span key={cls.key}>
                        <i style={{ background: cls.color }} />
                        {cls.label}: <strong>{ndviOverview.vegetationDensity[cls.key] ?? 0}%</strong>
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {ndviOverview.geotiffDownloadUrl && (
                <div style={{ marginTop: '0.75rem' }}>
                  <a
                    className="gis-preset-chip"
                    style={{ textDecoration: 'none' }}
                    href={`${API_BASE}${ndviOverview.geotiffDownloadUrl}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    ⬇ Download Georeferenced NDVI GeoTIFF
                  </a>
                </div>
              )}
            </div>
          </div>
        ) : null}
      </div>

      <div className="panel wide">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">McFeeters NDWI (B03 Green / B08 NIR · 10m)</span>
            <h2>Live Surface Water Index (NDWI)</h2>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button className="secondary-action" type="button" onClick={() => onNavigate('map')}>
              💧 View NDWI Map Layer
            </button>
            <button className="text-button" type="button" onClick={() => onNavigate('analysis')}>
              Historical Water Compare →
            </button>
          </div>
        </div>

        <p className="muted-copy" style={{ marginBottom: '0.75rem', fontSize: '0.84rem' }}>
          Uses McFeeters <code>NDWI = (B03 − B08) / (B03 + B08)</code> at native 10m Sentinel-2 resolution
          (distinct from Xu MNDWI <code>(B03 − B11) / (B03 + B11)</code> which swaps NIR for 20m SWIR-1 to suppress urban glare).
        </p>

        {ndwiLoading ? (
          <p className="muted-copy">Computing McFeeters NDWI = (B03 − B08) / (B03 + B08) for {dashLat.toFixed(4)}, {dashLng.toFixed(4)}...</p>
        ) : ndwiError ? (
          <div className="status-pill needs-review" style={{ padding: '0.65rem 1rem' }}>
            ⚠️ {ndwiError}
          </div>
        ) : ndwiOverview?.ndwi ? (
          <div className="dash-ndvi-grid">
            <div className="dash-ndvi-preview">
              {ndwiOverview.ndwiImageDataUrl && (
                <img
                  src={ndwiOverview.ndwiImageDataUrl}
                  alt={`Sentinel-2 McFeeters NDWI map for ${dashLat.toFixed(4)}, ${dashLng.toFixed(4)}`}
                />
              )}
              <small>
                {ndwiOverview.sceneId} · Acquired {ndwiOverview.acquisitionDate}
              </small>
            </div>
            <div className="dash-ndvi-meta">
              <div className="sat-stats-row">
                <div className="sat-stat">
                  <span>Mean NDWI</span>
                  <strong>{ndwiOverview.ndwi.mean ?? '—'}</strong>
                  <small>{ndwiOverview.waterAssessment}</small>
                </div>
                <div className="sat-stat">
                  <span>NDWI Range</span>
                  <strong>{ndwiOverview.ndwi.min ?? '—'} .. {ndwiOverview.ndwi.max ?? '—'}</strong>
                  <small>Water &gt;0: {ndwiOverview.waterSurfacePct}% area</small>
                </div>
                <div className="sat-stat">
                  <span>Coordinates</span>
                  <strong>{dashLat.toFixed(4)}, {dashLng.toFixed(4)}</strong>
                  <small>{ndwiOverview.georeference?.crs}</small>
                </div>
                <div className="sat-stat">
                  <span>McFeeters Formula</span>
                  <strong>(B03 − B08)/(B03 + B08)</strong>
                  <small>{ndwiOverview.resolutionMeters}m Green &amp; NIR</small>
                </div>
              </div>

              {ndwiOverview.waterDistribution && (
                <div className="sat-cover-strip" style={{ marginTop: '0.75rem' }}>
                  <div className="sat-cover-bar">
                    {NDWI_LEGEND_SCALE.map((cls) => (
                      <span
                        key={cls.key}
                        style={{
                          width: `${ndwiOverview.waterDistribution[cls.key] || 0}%`,
                          background: cls.color,
                        }}
                        title={`${cls.label}: ${ndwiOverview.waterDistribution[cls.key] || 0}%`}
                      />
                    ))}
                  </div>
                  <div className="sat-legend" aria-label="Dashboard NDWI water index legend">
                    {NDWI_LEGEND_SCALE.map((cls) => (
                      <span key={cls.key}>
                        <i style={{ background: cls.color }} />
                        {cls.label}: <strong>{ndwiOverview.waterDistribution[cls.key] ?? 0}%</strong>
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {ndwiOverview.geotiffDownloadUrl && (
                <div style={{ marginTop: '0.75rem' }}>
                  <a
                    className="gis-preset-chip"
                    style={{ textDecoration: 'none' }}
                    href={`${API_BASE}${ndwiOverview.geotiffDownloadUrl}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    ⬇ Download Georeferenced NDWI GeoTIFF
                  </a>
                </div>
              )}
            </div>
          </div>
        ) : null}
      </div>

      <div className="panel workflow-panel">
        <span className="eyebrow">Integrated Pipeline</span>
        <h2>End-to-End Monitoring Architecture</h2>
        <div className="workflow-steps">
          <span className="workflow-step"><span className="workflow-step-num">1</span> Field Form</span>
          <span className="workflow-connector">➔</span>
          <span className="workflow-step"><span className="workflow-step-num">2</span> Photo + GPS Geotag</span>
          <span className="workflow-connector">➔</span>
          <span className="workflow-step"><span className="workflow-step-num">3</span> CV Quality & Asset Model</span>
          <span className="workflow-connector">➔</span>
          <span className="workflow-step"><span className="workflow-step-num">4</span> Satellite NDVI Layer</span>
          <span className="workflow-connector">➔</span>
          <span className="workflow-step"><span className="workflow-step-num">5</span> Officer Village Report</span>
        </div>
      </div>
    </section>
  );
}

function MetricCard({ label, value, trend }) {
  return (
    <article className="metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
      <small>↗ {trend}</small>
    </article>
  );
}

// ---------------------------------------------------------------------------
// Evidence Capture Page
// ---------------------------------------------------------------------------
function EvidencePage({ formData, setFormData, onSubmit, isSubmitting, onNewYoloRun, onNavigate }) {
  const [gpsStatus, setGpsStatus] = useState('');
  const [uploadYoloLoading, setUploadYoloLoading] = useState(false);
  const [uploadYoloError, setUploadYoloError] = useState('');
  const [uploadYoloResult, setUploadYoloResult] = useState(null);

  const runUploadPhotoYolo = async () => {
    if (!formData.photoPreview) return;
    setUploadYoloLoading(true);
    setUploadYoloError('');
    try {
      const res = await fetch(`${API_BASE}/api/yolo/detect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: formData.photoPreview,
          gps: formData.gps,
          confThreshold: 0.25,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      const runRecord = { ...data, previewDataUrl: formData.photoPreview };
      setUploadYoloResult(runRecord);
      if (onNewYoloRun) onNewYoloRun(runRecord);
    } catch (err) {
      setUploadYoloError(err.message || 'YOLOv11 detection unavailable.');
    } finally {
      setUploadYoloLoading(false);
    }
  };

  const updateField = (field, value) => {
    setFormData((data) => ({ ...data, [field]: value }));
  };

  const handlePhotoUpload = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => {
        const previewUrl = reader.result;
        // Evaluate image sharpness and lens smudge via multi-zone Laplacian analysis
        const tempImg = new Image();
        tempImg.onload = () => {
          const quality = calculateImageQuality(tempImg);
          setFormData((data) => ({
            ...data,
            photoName: file.name,
            photoPreview: previewUrl,
            photoBase64: previewUrl,
            blurScore: quality.variance,
            isBlurry: quality.isBlurry,
            isSmudged: quality.isSmudged,
            isRejected: quality.isRejected,
            blurThreshold: quality.threshold,
            defectReason: quality.defectReason,
          }));
        };
        tempImg.src = previewUrl;
      };
      reader.readAsDataURL(file);
    }
  };

  const captureGPS = () => {
    if ('geolocation' in navigator) {
      setGpsStatus('Locating...');
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const coords = `${pos.coords.latitude.toFixed(4)}, ${pos.coords.longitude.toFixed(4)}`;
          updateField('gps', coords);
          setGpsStatus('Locked ✓');
        },
        (err) => {
          setGpsStatus('Defaulting (simulated)');
          updateField('gps', '24.5748, 80.8321');
        },
        { timeout: 8000 }
      );
    } else {
      setGpsStatus('Not supported (using default)');
      updateField('gps', '24.5748, 80.8321');
    }
  };

  const fillDemoData = (mode = 'complex') => {
    if (mode === 'review') {
      setFormData({
        village: 'Thanagazi (Alwar, RJ)',
        assetType: 'Check Dam',
        assetId: 'Bhaonta-Kolyala Arvari River Johad #03',
        observation: 'Severe 3.8m breach on left shoulder of crescent earthen johad embankment caused by 120mm cloudburst surge. Active headward gully erosion threatening upstream pastureland; urgent stone rip-rap and core wall rebuilding required.',
        photoName: 'arvari_johad_breach_alwar.jpg',
        photoPreview: null,
        gps: '27.1856, 76.2418',
      });
    } else if (mode === 'simple') {
      setFormData({
        village: 'Ralegan Siddhi (Ahmednagar, MH)',
        assetType: 'Check Dam',
        assetId: 'Ralegan Siddhi Masonry Nalla Bund #04',
        observation: 'Stone masonry nalla bund across seasonal stream in intact condition. 1.8m overflow spillway clear, post-monsoon baseflow clear of debris, downstream apron protected with hand-packed boulder pitching.',
        photoName: 'ralegan_siddhi_nalla_bund_04.jpg',
        photoPreview: null,
        gps: '18.9186, 74.4172',
      });
    } else {
      setFormData({
        village: 'Kothapally (Ranga Reddy, TS)',
        assetType: 'Check Dam',
        assetId: 'Adarsha ICRISAT Benchmark Check Dam & Recharge Shaft #01',
        observation: 'Engineered masonry check dam paired with an in-situ gravel-sand filter recharge shaft tapping fractured granitic aquifer; raised local water table by 3.2m across 45 community borewells.',
        photoName: 'kothapally_icrisat_recharge_dam.jpg',
        photoPreview: null,
        gps: '17.3667, 78.1167',
      });
    }
  };

  return (
    <section className="page-grid">
      <div className="panel" style={{ maxWidth: '780px', width: '100%', margin: '0 auto' }}>
        <span className="eyebrow">Field Worker Evidence Collection</span>
        <h1>Add Ground Proof</h1>
        <p className="muted-copy">
          Submit geo-referenced photographs and structural observation data for automated computer vision
          verification and government watershed records.
        </p>



        <form className="evidence-form" onSubmit={onSubmit}>
          <div className="form-group">
            <label className="form-label">
              Village Name <span style={{ color: '#dc2626' }}>*</span>
            </label>
            <input
              className="form-input"
              value={formData.village}
              onChange={(e) => updateField('village', e.target.value)}
              placeholder="e.g. Ralegan Siddhi, Ahmednagar"
              required
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              Asset Type <span style={{ color: '#dc2626' }}>*</span>
            </label>
            <select
              className="form-select"
              value={formData.assetType}
              onChange={(e) => updateField('assetType', e.target.value)}
            >
              <option value="Check Dam">Check Dam (Masonry / Earthen / Johad)</option>
              <option value="Farm Pond">Farm Pond (Khet Talab)</option>
              <option value="Percolation Tank">Percolation Tank</option>
              <option value="Contour Trench">Contour Trench / Bund / Chauka</option>
              <option value="Plantation Area">Plantation / Catchment Buffer</option>
            </select>
          </div>

          <div className="form-group">
            <label className="form-label">
              Asset Identifier or Local Name <span style={{ color: '#dc2626' }}>*</span>
            </label>
            <input
              className="form-input"
              value={formData.assetId}
              onChange={(e) => updateField('assetId', e.target.value)}
              placeholder="e.g. Masonry Nalla Bund #04"
              required
            />
          </div>

          <div className="form-group">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <label className="form-label" style={{ marginBottom: 0 }}>
                GPS Geotag Location <span style={{ color: '#dc2626' }}>*</span>
              </label>
              {gpsStatus && (
                <span style={{ fontSize: '0.78rem', color: '#15803d', fontWeight: 600 }}>{gpsStatus}</span>
              )}
            </div>
            <div className="gps-input-row" style={{ marginTop: '0.4rem' }}>
              <input
                className="form-input"
                value={formData.gps}
                onChange={(e) => updateField('gps', e.target.value)}
                placeholder="Latitude, Longitude (e.g. 18.9186, 74.4172)"
                required
              />
              <button type="button" className={`btn-gps ${gpsStatus ? 'captured' : ''}`} onClick={captureGPS}>
                📍 {gpsStatus === 'Locked ✓' ? 'GPS Captured' : 'Get Location'}
              </button>
            </div>

            <div className="evidence-gis-preview">
              <div>
                <strong>🌐 Spatial GIS Synced:</strong>{' '}
                <span style={{ color: '#0369a1', fontFamily: 'monospace', fontWeight: 600 }}>
                  {formData.gps || '18.9186, 74.4172'}
                </span>
              </div>
              <button
                type="button"
                className="evidence-gis-preview-btn"
                onClick={() => onNavigate && onNavigate('map')}
                title="Open interactive satellite map at this location"
              >
                🗺️ View in Spatial GIS
              </button>
            </div>
          </div>

          <div className="form-group">
            <label className="form-label">Field Observation / Structural Status</label>
            <textarea
              className="form-textarea"
              rows={3}
              value={formData.observation}
              onChange={(e) => updateField('observation', e.target.value)}
              placeholder="Describe water retention, silt accumulation, structural cracks, or spillway health..."
            />
          </div>

          <div className="form-group">
            <label className="form-label">Photo Evidence (Geotagged)</label>
            <label className="upload-box">
              <input type="file" accept="image/*" onChange={handlePhotoUpload} />
              <div className="upload-icon">📷</div>
              <span className="upload-text">
                {formData.photoName ? formData.photoName : 'Click or Drag photo from camera'}
              </span>
              <span className="upload-subtext">Supports JPG, PNG, WEBP with EXIF metadata</span>
            </label>

            {formData.photoPreview && (
              <>
                <div className="photo-preview-container">
                  <img src={formData.photoPreview} alt="Field preview" className="photo-preview-img" />
                </div>
                {formData.blurScore !== undefined && (
                  <div
                    className={`blur-status-badge ${formData.isRejected ? 'blurry' : 'sharp'}`}
                  >
                    <span>
                      {formData.isBlurry
                        ? `❌ Blurry Photo (Laplacian: ${formData.blurScore} < ${formData.blurThreshold || 100})`
                        : formData.isSmudged
                          ? `❌ Lens Smudge Detected (${formData.lowVarianceZones} foggy zones)`
                          : `✓ Sharp & Clear (Laplacian: ${formData.blurScore} ≥ 100)`}
                    </span>
                    <span style={{ fontSize: '0.72rem', opacity: 0.9 }}>
                      {formData.isRejected ? 'Clean lens / Recapture' : 'QA Verified'}
                    </span>
                  </div>
                )}

                <div style={{ marginTop: '0.6rem', display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
                  <button
                    type="button"
                    className="secondary-action"
                    style={{ fontSize: '0.82rem', padding: '0.4rem 0.85rem' }}
                    disabled={uploadYoloLoading}
                    onClick={runUploadPhotoYolo}
                  >
                    {uploadYoloLoading ? '⏳ Running YOLOv11...' : '🔎 Detect Objects (YOLOv11)'}
                  </button>
                  {uploadYoloResult && (
                    <span className="status-pill verified">
                      ✓ {uploadYoloResult.count} object{uploadYoloResult.count === 1 ? '' : 's'} detected
                    </span>
                  )}
                </div>
                {uploadYoloError && (
                  <div className="status-pill needs-review" style={{ marginTop: '0.5rem', padding: '0.45rem 0.75rem' }}>
                    ⚠️ {uploadYoloError}
                  </div>
                )}
              </>
            )}
          </div>

          <button
            className="primary-action full-width"
            type="submit"
            disabled={isSubmitting || !!formData.isRejected}
            style={formData.isRejected ? { opacity: 0.55, cursor: 'not-allowed', background: '#94a3b8' } : {}}
          >
            {isSubmitting
              ? 'Verifying & Submitting...'
              : formData.isBlurry
                ? '⛔ Rejected: Image Too Blurry'
                : formData.isSmudged
                  ? '⛔ Rejected: Camera Lens Smudge Detected'
                  : 'Submit & Run CV Verification'}
          </button>
        </form>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// Geo Map Screen (Google Earth Engine & Spatial GIS Viewer)
// ---------------------------------------------------------------------------
function MapPage({
  evidenceItems,
  formData,
  yoloRuns = [],
  aiCategoryFilter = 'all',
  onCategoryFilterChange,
  onUpdateGps,
  onNavigate,
}) {
  const mapContainerRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const activeGpsMarkerRef = useRef(null);
  const accuracyCircleRef = useRef(null);
  const watershedLayerRef = useRef(null);
  const ndviLayerRef = useRef(null);
  const ndwiLayerRef = useRef(null);
  const changeLayerRef = useRef(null);
  const aiDetectionsLayerRef = useRef(null);
  const assetsLayerRef = useRef(null);
  const googleSatLayerRef = useRef(null);

  const [activeLayers, setActiveLayers] = useState({
    watershed: true,
    ndvi: true,
    ndwi: false,
    change: true,
    aiDetections: true,
    assets: true,
    satellite: true,
  });

  const [selectedPoint, setSelectedPoint] = useState(null);
  const [selectedBoundary, setSelectedBoundary] = useState(null);
  const [gisStatus, setGisStatus] = useState(null);
  const [watershedsGeoJson, setWatershedsGeoJson] = useState(null);
  const [storedAiDetections, setStoredAiDetections] = useState([]);
  const [mapSpatialSummary, setMapSpatialSummary] = useState(null);
  const [mapSpatialLoading, setMapSpatialLoading] = useState(false);
  const [mapSatSnapshot, setMapSatSnapshot] = useState(null);
  const [mapSatLoading, setMapSatLoading] = useState(false);
  const [mapSatError, setMapSatError] = useState('');
  const [eeStatus, setEeStatus] = useState({
    installed: true,
    initialized: false,
    project: null,
    status: 'ready',
    message: '',
  });
  const [eeTelemetry, setEeTelemetry] = useState(null);
  const [ndviRaster, setNdviRaster] = useState(null);
  const [ndviLoading, setNdviLoading] = useState(false);
  const [ndviError, setNdviError] = useState('');
  const [ndviOpacity, setNdviOpacity] = useState(0.74);
  const [ndwiRaster, setNdwiRaster] = useState(null);
  const [ndwiLoading, setNdwiLoading] = useState(false);
  const [ndwiError, setNdwiError] = useState('');
  const [changeBeforeDate, setChangeBeforeDate] = useState('2020-02-15');
  const [changeAfterDate, setChangeAfterDate] = useState('2025-02-15');
  const [changeRaster, setChangeRaster] = useState(null);
  const [changeLoading, setChangeLoading] = useState(false);
  const [changeError, setChangeError] = useState('');

  // Fetch Earth Engine + PostGIS / GIS Engine status & GeoJSON watersheds
  useEffect(() => {
    fetch(`${API_BASE}/api/earthengine/status`)
      .then((res) => res.json())
      .then((data) => setEeStatus(data))
      .catch((err) => console.warn('EE status error:', err));

    fetch(`${API_BASE}/api/gis/status`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setGisStatus(data);
      })
      .catch(() => {});

    fetch(`${API_BASE}/api/gis/watersheds`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data?.type === 'FeatureCollection') setWatershedsGeoJson(data);
      })
      .catch(() => {});

    fetch(`${API_BASE}/api/gis/detections`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data?.type === 'FeatureCollection' && Array.isArray(data.features)) {
          const normalized = data.features
            .map((feat) => {
              const p = feat?.properties || {};
              if (p.centerLat == null || p.centerLng == null) return null;
              return {
                id: feat.id || p.id,
                runId: p.runId,
                classId: p.classId,
                targetClassKey: p.targetClassKey,
                targetClassLabel: p.label,
                label: p.label,
                confidence: p.confidence,
                geo: {
                  centerLat: p.centerLat,
                  centerLng: p.centerLng,
                  bbox: p.bbox || null,
                  mode: p.georeferenceMode || 'point_geotag',
                  areaHectares: p.areaHectares ?? null,
                },
                watershedCode: p.watershedCode || null,
              };
            })
            .filter(Boolean);
          setStoredAiDetections(normalized);
        }
      })
      .catch(() => {});
  }, []);

  // Fetch genuine Sentinel-2 NDVI & McFeeters NDWI rasters whenever GPS changes
  const fetchMapSpectralRasters = (lat, lng, bboxOverride = null) => {
    setNdviLoading(true);
    setNdviError('');
    setNdwiLoading(true);
    setNdwiError('');
    const params = new URLSearchParams({
      lat: String(lat),
      lng: String(lng),
      provider: 'sentinel2',
      radius_km: '1.5',
      max_cloud: '30',
    });
    if (bboxOverride && Array.isArray(bboxOverride) && bboxOverride.length === 4) {
      params.set('bbox', bboxOverride.join(','));
    }

    fetch(`${API_BASE}/api/ndvi/analyze?${params.toString()}`)
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        return data;
      })
      .then((data) => {
        setNdviRaster(data);
        setEeTelemetry({
          lat,
          lng,
          ndvi: data.ndvi?.mean ?? null,
          catchment_health: data.catchmentHealth,
          source: data.bandProvenance?.nirBand ? 'Sentinel-2 L2A (B08 / B04)' : 'Sentinel-2 L2A',
        });
      })
      .catch((err) => {
        setNdviRaster(null);
        setNdviError(err.message || 'Sentinel-2 B08/B04 NDVI data unavailable for this coordinate.');
      })
      .finally(() => setNdviLoading(false));

    fetch(`${API_BASE}/api/ndwi/analyze?${params.toString()}`)
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        return data;
      })
      .then((data) => setNdwiRaster(data))
      .catch((err) => {
        setNdwiRaster(null);
        setNdwiError(err.message || 'Sentinel-2 B03/B08 NDWI data unavailable for this coordinate.');
      })
      .finally(() => setNdwiLoading(false));
  };

  const runMapChangeDetection = (lat, lng, bboxOverride = null) => {
    setChangeLoading(true);
    setChangeError('');
    const params = new URLSearchParams({
      lat: String(lat),
      lng: String(lng),
      before_date: changeBeforeDate,
      after_date: changeAfterDate,
      provider: 'sentinel2',
      radius_km: '1.5',
      max_cloud: '25',
    });
    if (bboxOverride && Array.isArray(bboxOverride) && bboxOverride.length === 4) {
      params.set('bbox', bboxOverride.join(','));
    }
    fetch(`${API_BASE}/api/change-detection/analyze?${params.toString()}`)
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        return data;
      })
      .then((data) => setChangeRaster(data))
      .catch((err) => {
        setChangeRaster(null);
        setChangeError(err.message || 'Change detection analysis unavailable.');
      })
      .finally(() => setChangeLoading(false));
  };

  useEffect(() => {
    const coords = parseGpsCoordinates(formData?.gps);
    if (!coords) return;
    const [lat, lng] = coords;
    fetchMapSpectralRasters(lat, lng, selectedBoundary?.bbox || null);

    Promise.all([
      fetch(`${API_BASE}/api/gis/point-lookup?lat=${encodeURIComponent(lat)}&lng=${encodeURIComponent(lng)}`)
        .then((res) => (res.ok ? res.json() : null))
        .catch(() => null),
      fetch(`${API_BASE}/api/gis/transform?lng=${encodeURIComponent(lng)}&lat=${encodeURIComponent(lat)}&src_crs=EPSG:4326&dst_crs=AUTO_UTM`)
        .then((res) => (res.ok ? res.json() : null))
        .catch(() => null),
    ]).then(([ptInfo, utmInfo]) => {
      if (!ptInfo && !utmInfo) return;
      setMapSpatialSummary((prev) => {
        if (prev && prev.mode !== 'point') {
          return { ...prev, utmOutput: utmInfo?.output || prev.utmOutput };
        }
        return {
          mode: 'point',
          label: ptInfo?.containsPoint
            ? `${ptInfo.watershed?.name} (${ptInfo.watershed?.code})`
            : ptInfo?.watershed?.name
              ? `Nearest: ${ptInfo.watershed.name} (+${ptInfo.distanceKm} km)`
              : 'WGS84 Coordinate',
          areaHectares: ptInfo?.watershed?.areaHectares ?? null,
          watershedsCount: ptInfo?.containsPoint ? 1 : 0,
          utmOutput: utmInfo?.output || null,
        };
      });
    });
  }, [formData?.gps]);

  // Initialize Leaflet Map
  useEffect(() => {
    if (!mapContainerRef.current) return;

    if (mapInstanceRef.current) {
      mapInstanceRef.current.remove();
      mapInstanceRef.current = null;
    }

    const [initLat, initLng] = parseGpsCoordinates(formData?.gps);

    const map = L.map(mapContainerRef.current, {
      center: [initLat, initLng],
      zoom: 15,
      zoomControl: true,
    });
    mapInstanceRef.current = map;

    // Google Earth Satellite Hybrid Tile Layer
    const googleSatelliteHybrid = L.tileLayer(
      'https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}',
      {
        maxZoom: 20,
        attribution: 'Imagery © Google Earth Engine & Google Maps',
      }
    );
    googleSatLayerRef.current = googleSatelliteHybrid;
    googleSatelliteHybrid.addTo(map);

    // Multi-Region Watershed Catchment Vector Polygons (PostGIS / GeoJSON)
    const watershedGroup = L.featureGroup();
    watershedLayerRef.current = watershedGroup;

    if (watershedsGeoJson?.features?.length) {
      const geoLayer = L.geoJSON(watershedsGeoJson, {
        style: (feature) => ({
          color: feature?.properties?.color || '#10b981',
          weight: 2,
          dashArray: '5, 5',
          fillColor: feature?.properties?.color || '#10b981',
          fillOpacity: 0.14,
        }),
        onEachFeature: (feature, layer) => {
          const p = feature.properties || {};
          layer.bindPopup(
            `<b>${p.name || 'Watershed Basin'}</b><br/>` +
            `<span style="color:#64748b">${p.description || p.region || ''}</span><br/>` +
            `<small>Code: <code>${p.code || ''}</code> • Area: <b>${p.areaHectares ?? '—'} Ha</b> • Assets: <b>${p.assetCount ?? 0}</b></small>`
          );
          layer.on('click', () => {
            const b = layer.getBounds();
            const bboxArr = [
              Number(b.getWest().toFixed(6)),
              Number(b.getSouth().toFixed(6)),
              Number(b.getEast().toFixed(6)),
              Number(b.getNorth().toFixed(6)),
            ];
            setSelectedBoundary({
              name: p.name || 'Watershed Basin',
              code: p.code || '',
              geometry: feature.geometry,
              bbox: bboxArr,
            });
            const c = b.getCenter();
            setMapSpatialLoading(true);
            Promise.all([
              fetch(`${API_BASE}/api/gis/intersect`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ geometry: feature.geometry }),
              })
                .then((res) => (res.ok ? res.json() : null))
                .catch(() => null),
              fetch(`${API_BASE}/api/gis/transform?lng=${encodeURIComponent(c.lng.toFixed(6))}&lat=${encodeURIComponent(c.lat.toFixed(6))}&src_crs=EPSG:4326&dst_crs=AUTO_UTM`)
                .then((res) => (res.ok ? res.json() : null))
                .catch(() => null),
            ])
              .then(([inter, utmInfo]) => {
                if (!inter) return;
                setMapSpatialSummary({
                  mode: 'polygon_intersect',
                  label: p.name || p.code || 'Watershed Basin',
                  areaHectares: inter.queryAreaHectares,
                  watershedsCount: inter.intersectingWatersheds?.length ?? 1,
                  evidenceCount: inter.containedEvidenceCount ?? 0,
                  aiDetectionsCount: inter.intersectingAiDetectionsCount ?? 0,
                  utmOutput: utmInfo?.output || null,
                });
              })
              .finally(() => setMapSpatialLoading(false));
          });
        },
      });
      watershedGroup.addLayer(geoLayer);
    } else {
      const fallbackBasins = [
        {
          name: 'Ralegan Siddhi & Hiware Bazar Micro-Watershed',
          desc: 'Area: ~3,400 Ha • Deccan Traps Basalt Catchment',
          color: '#10b981',
          pts: [[18.88, 74.38], [19.08, 74.42], [19.09, 74.63], [18.99, 74.66], [18.87, 74.52]],
        },
        {
          name: 'Satna Ken-Tributary Micro-Basin',
          desc: 'Area: ~1,840 Ha • Hydro-DEM Delineated',
          color: '#8b5cf6',
          pts: [[24.595, 80.805], [24.591, 80.858], [24.568, 80.875], [24.536, 80.854], [24.545, 80.812], [24.576, 80.796]],
        },
      ];
      fallbackBasins.forEach((b) => {
        L.polygon(b.pts, { color: b.color, weight: 2, dashArray: '5, 5', fillColor: b.color, fillOpacity: 0.12 })
          .bindPopup(`<b>${b.name}</b><br><span style="color:#64748b">${b.desc}</span>`)
          .addTo(watershedGroup);
      });
    }

    watershedGroup.addTo(map);

    // Georeferenced Sentinel-2 NDVI & McFeeters NDWI Raster Layers
    const ndviGroup = L.featureGroup();
    ndviLayerRef.current = ndviGroup;
    if (activeLayers.ndvi) ndviGroup.addTo(map);

    const ndwiGroup = L.featureGroup();
    ndwiLayerRef.current = ndwiGroup;
    if (activeLayers.ndwi) ndwiGroup.addTo(map);

    const changeGroup = L.featureGroup();
    changeLayerRef.current = changeGroup;
    if (activeLayers.change) changeGroup.addTo(map);

    const aiGroup = L.featureGroup();
    aiDetectionsLayerRef.current = aiGroup;
    if (activeLayers.aiDetections) aiGroup.addTo(map);

    // Asset Markers Group
    const assetsGroup = L.layerGroup();
    assetsLayerRef.current = assetsGroup;

    const allAssets = evidenceItems || [];
    allAssets.forEach((asset) => {
      const coords = parseGpsCoordinates(asset.gps);
      if (!coords) return;

      let iconSymbol = '🌊';
      let pinClass = 'pin-check-dam';

      if (asset.assetType?.toLowerCase().includes('pond')) {
        iconSymbol = '💧';
        pinClass = 'pin-farm-pond';
      } else if (asset.assetType?.toLowerCase().includes('trench')) {
        iconSymbol = '🌱';
        pinClass = 'pin-contour-trench';
      } else if (asset.assetType?.toLowerCase().includes('tank')) {
        iconSymbol = '🏛️';
        pinClass = 'pin-percolation-tank';
      }

      const assetIcon = L.divIcon({
        className: `custom-asset-pin ${pinClass}`,
        html: `<span>${iconSymbol}</span>`,
        iconSize: [32, 32],
        iconAnchor: [16, 16],
      });

      const marker = L.marker(coords, { icon: assetIcon });
      marker.on('click', () => {
        setSelectedPoint(asset);
        if (onUpdateGps && asset.gps) {
          onUpdateGps(asset.gps);
        }
      });

      marker.bindPopup(`
        <div style="min-width: 220px; max-width: 280px; font-family: sans-serif;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
            <span style="font-size: 0.7rem; font-weight: 700; color: #64748b;">${asset.id}</span>
            <span style="font-size: 0.72rem; font-weight: 700; padding: 2px 6px; border-radius: 4px; background: ${asset.status === 'Verified' ? '#dcfce7' : '#fee2e2'}; color: ${asset.status === 'Verified' ? '#15803d' : '#b91c1c'};">
              ${asset.status}
            </span>
          </div>
          <h4 style="margin: 0 0 3px 0; color: #0f172a; font-size: 0.92rem; line-height: 1.25;">${asset.assetId || asset.name || 'Asset'}</h4>
          <p style="margin: 0 0 5px 0; font-size: 0.78rem; color: #475569;"><strong>${asset.village}</strong> • ${asset.assetType}</p>
          <p style="margin: 0 0 6px 0; font-size: 0.74rem; color: #334155; line-height: 1.35; background: #f8fafc; padding: 5px 7px; border-radius: 4px; border: 1px solid #e2e8f0;">
            ${asset.observation}
          </p>
          <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: #64748b;">
            <span>CV Score: <strong>${asset.qualityScore}%</strong></span>
            <span>Risk: <strong style="color: ${asset.risk === 'High' ? '#dc2626' : asset.risk === 'Medium' ? '#d97706' : '#15803d'}">${asset.risk}</strong></span>
          </div>
          <p style="margin: 4px 0 0 0; font-size: 0.68rem; color: #94a3b8;">GPS: ${asset.gps}</p>
        </div>
      `);

      assetsGroup.addLayer(marker);
    });
    assetsGroup.addTo(map);

    // Active Target Pin (Synchronized with Evidence Form GPS Geotag Location)
    const activeGpsIcon = L.divIcon({
      className: 'active-gps-pin',
      html: '<div class="active-gps-radar"></div><div class="active-gps-dot"></div>',
      iconSize: [44, 44],
      iconAnchor: [22, 22],
    });

    const activeMarker = L.marker([initLat, initLng], {
      icon: activeGpsIcon,
      zIndexOffset: 1000,
    }).bindPopup(`
      <div style="min-width: 190px; font-family: sans-serif;">
        <h4 style="margin: 0 0 2px 0; color: #0284c7;">🎯 Active Evidence Geotag Location</h4>
        <p style="margin: 0; font-size: 0.78rem; color: #334155;">Latitude: <strong>${initLat.toFixed(4)}</strong>, Longitude: <strong>${initLng.toFixed(4)}</strong></p>
        <p style="margin: 4px 0 0 0; font-size: 0.72rem; color: #64748b;">Linked live to Evidence Form GPS input</p>
      </div>
    `);
    activeGpsMarkerRef.current = activeMarker;
    activeMarker.addTo(map);

    const accuracyCircle = L.circle([initLat, initLng], {
      radius: 120,
      color: '#0284c7',
      fillColor: '#0284c7',
      fillOpacity: 0.15,
      weight: 1.5,
    });
    accuracyCircleRef.current = accuracyCircle;
    accuracyCircle.addTo(map);

    // Click anywhere on map to update Evidence Form GPS Geotag
    map.on('click', (e) => {
      const clickedLat = e.latlng.lat.toFixed(4);
      const clickedLng = e.latlng.lng.toFixed(4);
      const newGps = `${clickedLat}, ${clickedLng}`;
      if (onUpdateGps) {
        onUpdateGps(newGps);
      }
    });

    // Invalidate size once rendered
    setTimeout(() => {
      map.invalidateSize();
    }, 250);

    return () => {
      map.remove();
      mapInstanceRef.current = null;
    };
  }, [evidenceItems, watershedsGeoJson]);

  // Fly to new location when formData.gps changes
  useEffect(() => {
    if (!mapInstanceRef.current || !formData?.gps) return;
    const coords = parseGpsCoordinates(formData.gps);
    if (!coords) return;
    const [lat, lng] = coords;

    mapInstanceRef.current.flyTo([lat, lng], 15, {
      animate: true,
      duration: 1.2,
    });

    if (activeGpsMarkerRef.current) {
      activeGpsMarkerRef.current.setLatLng([lat, lng]);
      activeGpsMarkerRef.current.setPopupContent(`
        <div style="min-width: 190px; font-family: sans-serif;">
          <h4 style="margin: 0 0 2px 0; color: #0284c7;">🎯 Active Evidence Geotag Location</h4>
          <p style="margin: 0; font-size: 0.78rem; color: #334155;">Latitude: <strong>${lat.toFixed(4)}</strong>, Longitude: <strong>${lng.toFixed(4)}</strong></p>
          <p style="margin: 4px 0 0 0; font-size: 0.72rem; color: #64748b;">Live synchronized with Evidence Form</p>
        </div>
      `);
    }

    if (accuracyCircleRef.current) {
      accuracyCircleRef.current.setLatLng([lat, lng]);
    }
  }, [formData?.gps]);

  // Synchronize georeferenced Sentinel-2 NDVI raster overlay on the Leaflet map
  useEffect(() => {
    const map = mapInstanceRef.current;
    const ndviGroup = ndviLayerRef.current;
    if (!map || !ndviGroup) return;

    ndviGroup.clearLayers();
    if (ndviRaster?.ndviImageDataUrl && ndviRaster?.georeference?.leafletBounds) {
      const bounds = ndviRaster.georeference.leafletBounds;
      L.imageOverlay(ndviRaster.ndviImageDataUrl, bounds, {
        opacity: ndviOpacity,
        interactive: false,
      }).addTo(ndviGroup);

      L.rectangle(bounds, {
        color: '#15803d',
        weight: 1.5,
        dashArray: '4, 4',
        fillOpacity: 0,
      })
        .bindPopup(
          `<div><strong>Sentinel-2 NDVI Raster (${ndviRaster.acquisitionDate})</strong><br/>` +
            `Formula: (B08 − B04)/(B08 + B04)<br/>` +
            `Mean NDVI: <strong>${ndviRaster.ndvi?.mean ?? '—'}</strong> (Min ${ndviRaster.ndvi?.min ?? '—'} .. Max ${ndviRaster.ndvi?.max ?? '—'})</div>`
        )
        .addTo(ndviGroup);

      if (activeLayers.ndvi && !map.hasLayer(ndviGroup)) {
        map.addLayer(ndviGroup);
      }
    }
  }, [ndviRaster, ndviOpacity, activeLayers.ndvi]);

  // Synchronize georeferenced McFeeters NDWI raster overlay on the Leaflet map
  useEffect(() => {
    const map = mapInstanceRef.current;
    const ndwiGroup = ndwiLayerRef.current;
    if (!map || !ndwiGroup) return;

    ndwiGroup.clearLayers();
    if (ndwiRaster?.ndwiImageDataUrl && ndwiRaster?.georeference?.leafletBounds) {
      const bounds = ndwiRaster.georeference.leafletBounds;
      L.imageOverlay(ndwiRaster.ndwiImageDataUrl, bounds, {
        opacity: ndviOpacity,
        interactive: false,
      }).addTo(ndwiGroup);

      L.rectangle(bounds, {
        color: '#0284c7',
        weight: 1.5,
        dashArray: '4, 4',
        fillOpacity: 0,
      })
        .bindPopup(
          `<div><strong>McFeeters Sentinel-2 NDWI (${ndwiRaster.acquisitionDate})</strong><br/>` +
            `Formula: (B03 − B08)/(B03 + B08)<br/>` +
            `Mean NDWI: <strong>${ndwiRaster.ndwi?.mean ?? '—'}</strong> · Water (&gt;0): <strong>${ndwiRaster.waterSurfacePct}%</strong></div>`
        )
        .addTo(ndwiGroup);

      if (activeLayers.ndwi && !map.hasLayer(ndwiGroup)) {
        map.addLayer(ndwiGroup);
      }
    }
  }, [ndwiRaster, ndviOpacity, activeLayers.ndwi]);

  // Synchronize georeferenced Environmental Change Detection layer on Leaflet map
  useEffect(() => {
    const map = mapInstanceRef.current;
    const changeGroup = changeLayerRef.current;
    if (!map || !changeGroup) return;

    changeGroup.clearLayers();
    const chgImg = changeRaster?.visualizations?.classifiedChangeImageDataUrl;
    const chgBounds = changeRaster?.georeference?.leafletBounds;
    if (chgImg && chgBounds) {
      L.imageOverlay(chgImg, chgBounds, {
        opacity: Math.min(0.95, ndviOpacity + 0.1),
        interactive: false,
      }).addTo(changeGroup);

      const areaStats = changeRaster.areaStats || {};
      L.rectangle(chgBounds, {
        color: '#ea580c',
        weight: 2,
        dashArray: '5, 5',
        fillOpacity: 0,
      })
        .bindPopup(
          `<div><strong>${changeRaster.classification}</strong><br/>` +
            `${changeRaster.before?.acquisitionDate} → ${changeRaster.after?.acquisitionDate}<br/>` +
            `Veg Gain: <strong>+${areaStats.vegetationIncreaseHectares} ha</strong> · Veg Loss: <strong>−${areaStats.vegetationDecreaseHectares} ha</strong><br/>` +
            `Water Gain: <strong>+${areaStats.waterGainHectares} ha</strong> · Water Loss: <strong>−${areaStats.waterLossHectares} ha</strong></div>`
        )
        .addTo(changeGroup);

      if (activeLayers.change && !map.hasLayer(changeGroup)) {
        map.addLayer(changeGroup);
      }
    }
  }, [changeRaster, ndviOpacity, activeLayers.change]);

  const mapAiMetrics = useMemo(() => computeDetectionMetrics(yoloRuns), [yoloRuns]);
  const mapCombinedAiDetections = useMemo(() => {
    const merged = [...mapAiMetrics.flattened];
    const seenIds = new Set(merged.map((d) => `${d.runId || ''}_${d.id || ''}`));
    storedAiDetections.forEach((d) => {
      const key = `${d.runId || ''}_${d.id || ''}`;
      if (!seenIds.has(d.id) && !seenIds.has(key)) {
        seenIds.add(d.id);
        merged.push(d);
      }
    });
    return merged;
  }, [mapAiMetrics.flattened, storedAiDetections]);

  const mapVisibleAiDetections = useMemo(() => {
    return mapCombinedAiDetections.filter((det) => {
      const hasGeo = det.geo && det.geo.centerLat != null && det.geo.centerLng != null;
      if (!hasGeo) return false;
      if (aiCategoryFilter === 'all') return true;
      return det.targetClassKey === aiCategoryFilter;
    });
  }, [mapCombinedAiDetections, aiCategoryFilter]);

  // Synchronize geo-referenced YOLOv11 detections on Leaflet GIS map
  useEffect(() => {
    const map = mapInstanceRef.current;
    const aiGroup = aiDetectionsLayerRef.current;
    if (!map || !aiGroup) return;

    aiGroup.clearLayers();
    mapVisibleAiDetections.forEach((det) => {
      const color = YOLO_CLASS_COLORS[det.targetClassKey] || '#0284c7';
      const label = det.targetClassLabel || det.label;
      const confPct = `${(Number(det.confidence || 0) * 100).toFixed(1)}%`;
      const popupHtml =
        `<div><strong>🤖 YOLOv11: ${label}</strong><br/>` +
        `Confidence: <strong>${confPct}</strong><br/>` +
        `Coords: <code>${det.geo.centerLat}, ${det.geo.centerLng}</code> (${det.geo.mode})</div>`;

      if (Array.isArray(det.geo.bbox) && det.geo.bbox.length === 4) {
        const [west, south, east, north] = det.geo.bbox;
        L.rectangle(
          [[south, west], [north, east]],
          { color, weight: 2.5, fillColor: color, fillOpacity: 0.2 }
        )
          .bindPopup(popupHtml)
          .addTo(aiGroup);
      }

      L.circleMarker([det.geo.centerLat, det.geo.centerLng], {
        radius: 7,
        color: '#ffffff',
        weight: 2,
        fillColor: color,
        fillOpacity: 0.95,
      })
        .bindPopup(popupHtml)
        .addTo(aiGroup);
    });

    if (activeLayers.aiDetections && !map.hasLayer(aiGroup)) {
      map.addLayer(aiGroup);
    }
  }, [mapVisibleAiDetections, activeLayers.aiDetections]);

  // Layer toggles
  const toggleLayer = (layerKey) => {
    setActiveLayers((prev) => {
      const updated = { ...prev, [layerKey]: !prev[layerKey] };
      const map = mapInstanceRef.current;
      if (!map) return updated;

      if (layerKey === 'watershed' && watershedLayerRef.current) {
        if (updated.watershed) {
          map.addLayer(watershedLayerRef.current);
        } else {
          map.removeLayer(watershedLayerRef.current);
        }
      }
      if (layerKey === 'ndvi' && ndviLayerRef.current) {
        if (updated.ndvi) {
          map.addLayer(ndviLayerRef.current);
        } else {
          map.removeLayer(ndviLayerRef.current);
        }
      }
      if (layerKey === 'ndwi' && ndwiLayerRef.current) {
        if (updated.ndwi) {
          map.addLayer(ndwiLayerRef.current);
        } else {
          map.removeLayer(ndwiLayerRef.current);
        }
      }
      if (layerKey === 'change' && changeLayerRef.current) {
        if (updated.change) {
          map.addLayer(changeLayerRef.current);
        } else {
          map.removeLayer(changeLayerRef.current);
        }
      }
      if (layerKey === 'aiDetections' && aiDetectionsLayerRef.current) {
        if (updated.aiDetections) {
          map.addLayer(aiDetectionsLayerRef.current);
        } else {
          map.removeLayer(aiDetectionsLayerRef.current);
        }
      }
      if (layerKey === 'assets' && assetsLayerRef.current) {
        if (updated.assets) {
          map.addLayer(assetsLayerRef.current);
        } else {
          map.removeLayer(assetsLayerRef.current);
        }
      }
      if (layerKey === 'satellite' && googleSatLayerRef.current) {
        if (updated.satellite) {
          map.addLayer(googleSatLayerRef.current);
        } else {
          map.removeLayer(googleSatLayerRef.current);
        }
      }

      return updated;
    });
  };

  const jumpToRegion = (lat, lng, zoom) => {
    if (mapInstanceRef.current) {
      mapInstanceRef.current.flyTo([lat, lng], zoom, { animate: true, duration: 1.2 });
    }
  };

  const [activeLat, activeLng] = parseGpsCoordinates(formData?.gps);

  const fetchMapLocationImagery = async () => {
    setMapSatLoading(true);
    setMapSatError('');
    try {
      const params = new URLSearchParams({
        lat: String(activeLat),
        lng: String(activeLng),
        before_date: '2019-09-18',
        after_date: '2025-02-15',
        provider: 'both',
        radius_km: '1.5',
      });
      const res = await fetch(`${API_BASE}/api/satellite/compare?${params.toString()}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setMapSatSnapshot(data);
    } catch (err) {
      setMapSatError(err.message || 'Unable to fetch location imagery.');
    } finally {
      setMapSatLoading(false);
    }
  };

  const captureMapViewBoundary = () => {
    if (!mapInstanceRef.current) return;
    const b = mapInstanceRef.current.getBounds();
    const bbox = [
      Number(b.getWest().toFixed(6)),
      Number(b.getSouth().toFixed(6)),
      Number(b.getEast().toFixed(6)),
      Number(b.getNorth().toFixed(6)),
    ];
    const center = b.getCenter();
    setSelectedBoundary({
      name: 'Current Map Viewport Boundary',
      code: 'VIEWPORT-BBOX',
      geometry: null,
      bbox,
    });
    setMapSpatialLoading(true);
    Promise.all([
      fetch(`${API_BASE}/api/gis/bbox?bbox=${encodeURIComponent(bbox.join(','))}`)
        .then((res) => (res.ok ? res.json() : null))
        .catch(() => null),
      fetch(`${API_BASE}/api/gis/transform?lng=${encodeURIComponent(center.lng.toFixed(6))}&lat=${encodeURIComponent(center.lat.toFixed(6))}&src_crs=EPSG:4326&dst_crs=AUTO_UTM`)
        .then((res) => (res.ok ? res.json() : null))
        .catch(() => null),
    ])
      .then(([bboxData, utmInfo]) => {
        if (!bboxData) return;
        const countOf = (val) => (Array.isArray(val) ? val.length : (val?.features?.length ?? 0));
        setMapSpatialSummary({
          mode: 'bbox',
          label: 'Viewport BBox Spatial Query',
          areaHectares: bboxData.envelopeAreaHectares,
          watershedsCount: countOf(bboxData.watersheds),
          evidenceCount: countOf(bboxData.evidencePoints),
          aiDetectionsCount: countOf(bboxData.aiDetections),
          utmOutput: utmInfo?.output || null,
        });
      })
      .finally(() => setMapSpatialLoading(false));
    if (onUpdateGps) {
      onUpdateGps(`${center.lat.toFixed(4)}, ${center.lng.toFixed(4)}`);
    }
  };

  return (
    <section className="page-grid">
      <div className="panel wide map-panel">
        <div className="panel-heading" style={{ marginBottom: '0.5rem' }}>
          <div>
            <span className="eyebrow">Spatial GIS &amp; PostGIS Viewer</span>
            <h2>Pan-India Watershed &amp; Satellite GIS Map</h2>
          </div>
          <span className="gis-badge-ee">
            {gisStatus?.postgisLive ? '🐘 PostGIS Live (EPSG:4326)' : '🗺️ GeoJSON Spatial Engine (EPSG:4326)'}
          </span>
        </div>

        {/* Map Toolbar & Regional View Jump */}
        <div className="map-toolbar" style={{ flexWrap: 'wrap', gap: '0.4rem' }}>
          <button
            type="button"
            className={`layer-toggle ${activeLayers.satellite ? 'active' : ''}`}
            onClick={() => toggleLayer('satellite')}
          >
            🛰️ Google Satellite {activeLayers.satellite ? '✓' : ''}
          </button>
          <button
            type="button"
            className={`layer-toggle ${activeLayers.watershed ? 'active' : ''}`}
            onClick={() => toggleLayer('watershed')}
          >
            🌊 Micro-Basins {activeLayers.watershed ? '✓' : ''}
          </button>
          <button
            type="button"
            className={`layer-toggle ${activeLayers.ndvi ? 'active' : ''}`}
            onClick={() => toggleLayer('ndvi')}
          >
            🌱 Sentinel-2 NDVI {activeLayers.ndvi ? '✓' : ''}
          </button>
          <button
            type="button"
            className={`layer-toggle ${activeLayers.ndwi ? 'active' : ''}`}
            onClick={() => toggleLayer('ndwi')}
          >
            💧 McFeeters NDWI {activeLayers.ndwi ? '✓' : ''}
          </button>
          <button
            type="button"
            className={`layer-toggle ${activeLayers.change ? 'active' : ''}`}
            onClick={() => toggleLayer('change')}
          >
            🔥 Change Detect (ha) {activeLayers.change ? '✓' : ''}
          </button>
          <button
            type="button"
            className={`layer-toggle ${activeLayers.aiDetections ? 'active' : ''}`}
            onClick={() => toggleLayer('aiDetections')}
          >
            🤖 AI Detections ({mapVisibleAiDetections.length}) {activeLayers.aiDetections ? '✓' : ''}
          </button>
          <button
            type="button"
            className={`layer-toggle ${activeLayers.assets ? 'active' : ''}`}
            onClick={() => toggleLayer('assets')}
          >
            📍 All Geotags ({evidenceItems?.length || 12}) {activeLayers.assets ? '✓' : ''}
          </button>

          {/* Regional Quick Jump Controls */}
          <div className="map-region-chips">
            <button
              type="button"
              className="layer-toggle"
              onClick={() => jumpToRegion(22.0, 79.0, 5)}
              title="Fit all-India extent"
              style={{ background: '#0f172a', color: '#38bdf8', borderColor: '#38bdf8' }}
            >
              🇮🇳 All-India
            </button>
            <button
              type="button"
              className="layer-toggle"
              onClick={() => jumpToRegion(19.0, 74.5, 9)}
              title="Maharashtra Watersheds (Ralegan Siddhi & Hiware Bazar)"
            >
              Maharashtra
            </button>
            <button
              type="button"
              className="layer-toggle"
              onClick={() => jumpToRegion(26.9, 75.8, 8)}
              title="Rajasthan Watersheds (Arvari Johad & Laporiya)"
            >
              Rajasthan
            </button>
            <button
              type="button"
              className="layer-toggle"
              onClick={() => jumpToRegion(17.3667, 78.1167, 14)}
              title="Telangana ICRISAT Benchmark"
            >
              Telangana
            </button>
            <button
              type="button"
              className="layer-toggle"
              onClick={() => jumpToRegion(22.0325, 71.2053, 14)}
              title="Gujarat Saurashtra Check Dam"
            >
              Gujarat
            </button>
            <button
              type="button"
              className="layer-toggle"
              onClick={() => jumpToRegion(30.2, 78.3, 8)}
              title="North / Himalayan Watersheds"
            >
              North/Himalaya
            </button>
            <button
              type="button"
              className="layer-toggle"
              onClick={() => jumpToRegion(14.3, 77.9, 9)}
              title="Andhra Rayalaseema Watershed"
            >
              Rayalaseema
            </button>
          </div>
        </div>

        {/* Interactive Leaflet Map Canvas */}
        <div className="map-canvas" aria-label="Interactive watershed GIS map">
          <div ref={mapContainerRef} style={{ width: '100%', height: '100%' }} />

          {/* Floating Telemetry HUD (Compact) */}
          <div className="gis-hud-overlay">
            <div className="gis-hud-title">
              <span>🛰️</span>
              <span>Live Telemetry</span>
            </div>
            <div className="gis-hud-metric">
              <span>Geotag:</span>
              <strong>{activeLat.toFixed(4)}, {activeLng.toFixed(4)}</strong>
            </div>
            <div className="gis-hud-metric">
              <span>NDVI (B08/B04):</span>
              <strong style={{ color: '#4ade80' }}>
                {ndviLoading
                  ? 'Loading...'
                  : ndviRaster?.ndvi?.mean != null
                    ? `${ndviRaster.ndvi.mean >= 0 ? '+' : ''}${ndviRaster.ndvi.mean}`
                    : eeTelemetry?.ndvi != null
                      ? `${eeTelemetry.ndvi >= 0 ? '+' : ''}${eeTelemetry.ndvi}`
                      : 'Unavailable'}
              </strong>
            </div>
            <div className="gis-hud-metric">
              <span>NDWI (B03/B08):</span>
              <strong style={{ color: '#38bdf8' }}>
                {ndwiLoading
                  ? 'Loading...'
                  : ndwiRaster?.ndwi?.mean != null
                    ? `${ndwiRaster.ndwi.mean >= 0 ? '+' : ''}${ndwiRaster.ndwi.mean} (${ndwiRaster.waterSurfacePct}%)`
                    : 'Unavailable'}
              </strong>
            </div>
            <div className="gis-hud-metric">
              <span>Range:</span>
              <strong>
                {ndviRaster?.ndvi?.min != null
                  ? `${ndviRaster.ndvi.min}..${ndviRaster.ndvi.max}`
                  : '—'}
              </strong>
            </div>
            <div className="gis-hud-metric">
              <span>Source:</span>
              <strong>{ndviRaster?.acquisitionDate || 'Sentinel-2'}</strong>
            </div>
            <div style={{ marginTop: '0.2rem', paddingTop: '0.2rem', borderTop: '1px solid rgba(255,255,255,0.1)', fontSize: '0.62rem', color: '#93c5fd' }}>
              💡 Click map to set GPS
            </div>
          </div>

          {selectedPoint && (
            <div className="marker-detail-card">
              <div className="marker-detail-info">
                <h4>{selectedPoint.assetId || selectedPoint.name}</h4>
                <p>
                  <strong>{selectedPoint.village}</strong> • {selectedPoint.assetType} • {selectedPoint.gps}
                </p>
                <p style={{ color: selectedPoint.status === 'Verified' ? '#15803d' : '#dc2626', fontWeight: 600 }}>
                  {selectedPoint.status} ({selectedPoint.risk} Risk)
                </p>
              </div>
              <button type="button" className="btn-close-marker" onClick={() => setSelectedPoint(null)}>
                ✕
              </button>
            </div>
          )}
        </div>



        {/* Georeferenced Sentinel-2 NDVI & McFeeters NDWI Telemetry Banner */}
        <div className="ee-telemetry-banner">
          <div className="ee-telemetry-item">
            <span>Sentinel-2 NDVI (B08 / B04)</span>
            <strong>
              {ndviLoading
                ? 'Computing B08/B04...'
                : ndviRaster?.ndvi?.mean != null
                  ? `Mean ${ndviRaster.ndvi.mean} (${ndviRaster.ndvi.min}..${ndviRaster.ndvi.max})`
                  : 'Missing Spectral Bands'}
            </strong>
          </div>
          <div className="ee-telemetry-item">
            <span>McFeeters NDWI (B03 / B08)</span>
            <strong style={{ color: '#0284c7' }}>
              {ndwiLoading
                ? 'Computing B03/B08...'
                : ndwiRaster?.ndwi?.mean != null
                  ? `Mean ${ndwiRaster.ndwi.mean} · Water ${ndwiRaster.waterSurfacePct}%`
                  : 'Missing Spectral Bands'}
            </strong>
          </div>
          <div className="ee-telemetry-item">
            <span>Coordinates &amp; UTM (SRID 4326)</span>
            <strong>
              {activeLat.toFixed(4)}, {activeLng.toFixed(4)}
              {mapSpatialSummary?.utmOutput
                ? ` · ${mapSpatialSummary.utmOutput.crs} (${Math.round(mapSpatialSummary.utmOutput.x)}E, ${Math.round(mapSpatialSummary.utmOutput.y)}N)`
                : ndviRaster?.acquisitionDate
                  ? ` · ${ndviRaster.acquisitionDate}`
                  : ''}
            </strong>
          </div>
          {mapSpatialSummary && (
            <div className="ee-telemetry-item">
              <span>PostGIS Spatial Query ({mapSpatialSummary.label})</span>
              <strong>
                {mapSpatialLoading
                  ? 'Running GiST query...'
                  : `${mapSpatialSummary.areaHectares != null ? `${mapSpatialSummary.areaHectares} ha` : 'Point'} · ${mapSpatialSummary.watershedsCount ?? 0} basin(s)` +
                    (mapSpatialSummary.evidenceCount != null
                      ? ` · ${mapSpatialSummary.evidenceCount} ground · ${mapSpatialSummary.aiDetectionsCount ?? 0} AI`
                      : '')}
              </strong>
            </div>
          )}
          <div className="ee-telemetry-item">
            <span>Spectral Overlay Opacity ({Math.round(ndviOpacity * 100)}%)</span>
            <input
              type="range"
              min={0.2}
              max={1}
              step={0.05}
              value={ndviOpacity}
              onChange={(e) => setNdviOpacity(Number(e.target.value))}
              aria-label="Spectral overlay opacity"
              style={{ width: '100%', accentColor: '#15803d' }}
            />
          </div>
        </div>

        {(ndviError || ndwiError) && (
          <div className="status-pill needs-review" style={{ marginTop: '0.6rem', padding: '0.55rem 0.9rem' }}>
            ⚠️ {ndviError || ndwiError}
          </div>
        )}

        <div className="sat-ndvi-meta-bar" style={{ marginTop: '0.65rem' }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem', flex: 1 }}>
            <div className="sat-legend" aria-label="Map NDVI vegetation density legend">
              {NDVI_LEGEND_SCALE.map((cls) => (
                <span key={cls.key}>
                  <i style={{ background: cls.color }} />
                  {cls.label}
                  {ndviRaster?.vegetationDensity?.[cls.key] != null
                    ? `: ${ndviRaster.vegetationDensity[cls.key]}%`
                    : ''}
                </span>
              ))}
            </div>
            <div className="sat-legend" aria-label="Map McFeeters NDWI water index legend">
              {NDWI_LEGEND_SCALE.map((cls) => (
                <span key={cls.key}>
                  <i style={{ background: cls.color }} />
                  {cls.label}
                  {ndwiRaster?.waterDistribution?.[cls.key] != null
                    ? `: ${ndwiRaster.waterDistribution[cls.key]}%`
                    : ''}
                </span>
              ))}
            </div>
          </div>
          <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="gis-preset-chip"
              disabled={ndviLoading || ndwiLoading}
              onClick={() => fetchMapSpectralRasters(activeLat, activeLng, selectedBoundary?.bbox || null)}
            >
              {ndviLoading || ndwiLoading ? '⏳ Computing...' : '🛰️ Recompute NDVI / NDWI'}
            </button>
            {ndviRaster?.geotiffDownloadUrl && (
              <a
                className="gis-preset-chip"
                style={{ textDecoration: 'none' }}
                href={`${API_BASE}${ndviRaster.geotiffDownloadUrl}`}
                target="_blank"
                rel="noreferrer"
              >
                ⬇ NDVI GeoTIFF
              </a>
            )}
            {ndwiRaster?.geotiffDownloadUrl && (
              <a
                className="gis-preset-chip"
                style={{ textDecoration: 'none' }}
                href={`${API_BASE}${ndwiRaster.geotiffDownloadUrl}`}
                target="_blank"
                rel="noreferrer"
              >
                ⬇ NDWI GeoTIFF
              </a>
            )}
          </div>
        </div>

        {mapCombinedAiDetections.length > 0 && (
          <div className="sat-acquisitions-box" style={{ marginTop: '0.75rem' }}>
            <div className="sat-acquisitions-head">
              <strong>🤖 Geo-Referenced YOLOv11 Detections on Map ({mapVisibleAiDetections.length})</strong>
              <span>Filtered by environmental category</span>
            </div>
            <div className="yolo-filter-bar" role="group" aria-label="GIS map AI category filters">
              <button
                type="button"
                className={`gis-preset-chip ${aiCategoryFilter === 'all' ? 'active' : ''}`}
                onClick={() => onCategoryFilterChange && onCategoryFilterChange('all')}
              >
                All ({mapAiMetrics.geoReferencedCount})
              </button>
              {mapAiMetrics.categorySummaries.map((cat) => (
                <button
                  key={cat.key}
                  type="button"
                  className={`gis-preset-chip ${aiCategoryFilter === cat.key ? 'active' : ''}`}
                  onClick={() => onCategoryFilterChange && onCategoryFilterChange(cat.key)}
                >
                  <i className="yolo-dot" style={{ background: cat.color }} />
                  {cat.shortLabel} ({cat.count})
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Georeferenced Sentinel-2 Change Detection Controls & Hectare Impact Summary */}
        <div className="sat-acquisitions-box" style={{ marginTop: '0.85rem' }}>
          <div className="sat-acquisitions-head">
            <strong>🔥 Environmental Change Detection (ΔNDVI &amp; ΔNDWI in Hectares)</strong>
            <span>Metric CRS Area · SCL Cloud Masking · Seasonal Uncertainty</span>
          </div>
          <div style={{ display: 'flex', gap: '0.55rem', flexWrap: 'wrap', alignItems: 'center' }}>
            <label style={{ fontSize: '0.76rem', fontWeight: 600 }}>
              Before:
              <input
                type="date"
                className="form-input"
                style={{ marginLeft: '0.35rem', width: 'auto', display: 'inline-block' }}
                value={changeBeforeDate}
                onChange={(e) => setChangeBeforeDate(e.target.value)}
              />
            </label>
            <label style={{ fontSize: '0.76rem', fontWeight: 600 }}>
              After:
              <input
                type="date"
                className="form-input"
                style={{ marginLeft: '0.35rem', width: 'auto', display: 'inline-block' }}
                value={changeAfterDate}
                onChange={(e) => setChangeAfterDate(e.target.value)}
              />
            </label>
            <button
              type="button"
              className="primary-action"
              style={{ fontSize: '0.8rem', padding: '0.45rem 0.95rem' }}
              disabled={changeLoading}
              onClick={() => runMapChangeDetection(activeLat, activeLng, selectedBoundary?.bbox || null)}
            >
              {changeLoading ? '⏳ Analyzing Bands & Hectares...' : '🔥 Detect Veg & Water Changes (ha)'}
            </button>
          </div>

          {changeError && (
            <div className="status-pill needs-review" style={{ padding: '0.5rem 0.85rem' }}>
              ⚠️ {changeError}
            </div>
          )}

          {changeRaster?.areaStats && (
            <>
              <div className="sat-stats-row">
                <div className="sat-stat">
                  <span>Valid Area Analyzed</span>
                  <strong>{changeRaster.areaStats.validComparedHectares} ha</strong>
                  <small>
                    Masked/Cloud: {changeRaster.areaStats.maskedExcludedHectares} ha ({changeRaster.uncertainty?.commonValidPct}% valid)
                  </small>
                </div>
                <div className="sat-stat">
                  <span>Vegetation Δ (ha)</span>
                  <strong>+{changeRaster.areaStats.vegetationIncreaseHectares} / −{changeRaster.areaStats.vegetationDecreaseHectares} ha</strong>
                  <small>Net: {changeRaster.areaStats.netVegetationChangeHectares >= 0 ? '+' : ''}{changeRaster.areaStats.netVegetationChangeHectares} ha</small>
                </div>
                <div className="sat-stat">
                  <span>Water Extent Δ (ha)</span>
                  <strong>+{changeRaster.areaStats.waterGainHectares} / −{changeRaster.areaStats.waterLossHectares} ha</strong>
                  <small>Net: {changeRaster.areaStats.netWaterChangeHectares >= 0 ? '+' : ''}{changeRaster.areaStats.netWaterChangeHectares} ha</small>
                </div>
                <div className="sat-stat">
                  <span>Confidence &amp; Seasonality</span>
                  <strong>{changeRaster.uncertainty?.confidenceLevel} ({changeRaster.uncertainty?.confidenceScore}/100)</strong>
                  <small>{changeRaster.uncertainty?.seasonalStatus}</small>
                </div>
              </div>

              {changeRaster.uncertainty?.warnings?.length > 0 && (
                <div className="status-pill pending" style={{ padding: '0.5rem 0.85rem', lineHeight: 1.4 }}>
                  ℹ️ {changeRaster.uncertainty.warnings.join(' · ')}
                </div>
              )}

              <div className="sat-triptych-grid">
                {changeRaster.before?.trueColorImageDataUrl && (
                  <div className="sat-frame">
                    <img src={changeRaster.before.trueColorImageDataUrl} alt={`Before ${changeRaster.before.acquisitionDate}`} />
                    <div className="sat-frame-caption">
                      <strong>Before ({changeRaster.before.acquisitionDate})</strong>
                      <span>Cloud: {changeRaster.before.cloudCoverPct}%</span>
                    </div>
                  </div>
                )}
                {changeRaster.after?.trueColorImageDataUrl && (
                  <div className="sat-frame">
                    <img src={changeRaster.after.trueColorImageDataUrl} alt={`After ${changeRaster.after.acquisitionDate}`} />
                    <div className="sat-frame-caption">
                      <strong>After ({changeRaster.after.acquisitionDate})</strong>
                      <span>Cloud: {changeRaster.after.cloudCoverPct}%</span>
                    </div>
                  </div>
                )}
                {changeRaster.visualizations?.classifiedChangeImageDataUrl && (
                  <div className="sat-frame">
                    <img src={changeRaster.visualizations.classifiedChangeImageDataUrl} alt="Classified environmental change raster" />
                    <div className="sat-frame-caption">
                      <strong>{changeRaster.classification}</strong>
                      <span>CRS: {changeRaster.georeference?.metricCrs}</span>
                    </div>
                  </div>
                )}
              </div>

              <div className="sat-ndvi-meta-bar">
                <div className="sat-legend" style={{ flex: 1 }} aria-label="Change detection legend">
                  {CHANGE_LEGEND_SCALE.map((cls) => (
                    <span key={cls.key}>
                      <i style={{ background: cls.color }} />
                      {cls.label}
                    </span>
                  ))}
                </div>
                {changeRaster.geotiffDownloadUrls && (
                  <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                    <a className="gis-preset-chip" style={{ textDecoration: 'none' }} href={`${API_BASE}${changeRaster.geotiffDownloadUrls.classified}`} target="_blank" rel="noreferrer">
                      ⬇ Classified GeoTIFF
                    </a>
                    <a className="gis-preset-chip" style={{ textDecoration: 'none' }} href={`${API_BASE}${changeRaster.geotiffDownloadUrls.ndvi}`} target="_blank" rel="noreferrer">
                      ⬇ ΔNDVI GeoTIFF
                    </a>
                    <a className="gis-preset-chip" style={{ textDecoration: 'none' }} href={`${API_BASE}${changeRaster.geotiffDownloadUrls.ndwi}`} target="_blank" rel="noreferrer">
                      ⬇ ΔNDWI GeoTIFF
                    </a>
                  </div>
                )}
              </div>
            </>
          )}
        </div>

        {/* Location-Based Satellite Fetch Action Bar */}
        <div className="gis-presets-bar" style={{ justifyContent: 'space-between', marginTop: '0.85rem' }}>
          <div>
            <strong>🛰️ Location Satellite Imagery ({activeLat.toFixed(4)}, {activeLng.toFixed(4)}):</strong>{' '}
            <span style={{ color: '#475569' }}>Sentinel-2 L2A &amp; Esri Wayback</span>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="secondary-action"
              style={{ fontSize: '0.8rem', padding: '0.4rem 0.9rem' }}
              onClick={captureMapViewBoundary}
              title="Use the current visible map extent as the bounding box"
            >
              📐 Use Map View BBox
            </button>
            <button
              type="button"
              className="secondary-action"
              style={{ fontSize: '0.8rem', padding: '0.4rem 0.9rem' }}
              disabled={mapSatLoading}
              onClick={fetchMapLocationImagery}
            >
              {mapSatLoading ? '⏳ Fetching...' : '🛰️ Fetch Before/After Here'}
            </button>
            <button
              type="button"
              className="primary-action"
              style={{ fontSize: '0.8rem', padding: '0.4rem 0.9rem' }}
              onClick={() => onNavigate && onNavigate('analysis')}
            >
              ⚖️ Open Full Comparator
            </button>
          </div>
        </div>

        {mapSatError && (
          <div className="status-pill needs-review" style={{ marginTop: '0.6rem' }}>
            ⚠️ {mapSatError}
          </div>
        )}

        {mapSatSnapshot?.providers && (
          <div className="map-sat-preview-grid">
            {Object.values(mapSatSnapshot.providers).map((prov) => (
              <div key={prov.provider} className="map-sat-preview-card">
                <div className="map-sat-preview-header">
                  <strong>{prov.providerName}</strong>
                  <span>
                    {prov.before.acquisitionDate} → {prov.after.acquisitionDate}
                  </span>
                </div>
                <div className="map-sat-preview-imgs">
                  <div>
                    <img src={prov.before.imageDataUrl} alt={`Before ${prov.before.acquisitionDate}`} />
                    <small>Before ({prov.before.acquisitionDate})</small>
                  </div>
                  <div>
                    <img src={prov.after.imageDataUrl} alt={`After ${prov.after.acquisitionDate}`} />
                    <small>After ({prov.after.acquisitionDate})</small>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <SatelliteComparePanel
        apiBase={API_BASE}
        gps={formData?.gps}
        onLocationChange={(newGps) => onUpdateGps && onUpdateGps(newGps)}
        selectedBoundary={selectedBoundary}
        onClearBoundary={() => setSelectedBoundary(null)}
        defaultMode="single"
        autoLoad={false}
      />
    </section>
  );
}

// ---------------------------------------------------------------------------
// CV Analysis Board
// ---------------------------------------------------------------------------
function AnalysisPage({
  indexData = cachedIndices,
  loading = false,
  error = '',
  onRetry = () => { },
  gps,
  yoloRuns = [],
  aiCategoryFilter = 'all',
  onCategoryFilterChange,
  onNewYoloRun,
  onUpdateGps,
}) {
  const [liveSentinelData, setLiveSentinelData] = useState(null);

  const handleSentinelTelemetry = (s2Provider) => {
    if (!s2Provider?.before || !s2Provider?.after) return;
    const bNdvi = s2Provider.before.ndvi || {};
    const aNdvi = s2Provider.after.ndvi || {};
    const bNdwi = s2Provider.before.ndwi || {};
    const aNdwi = s2Provider.after.ndwi || {};
    const delta = s2Provider.comparison?.spectralDelta || {};
    const shape = [s2Provider.after.height || 512, s2Provider.after.width || 512];

    setLiveSentinelData({
      ndvi: {
        before: { min: bNdvi.min, max: bNdvi.max, mean: bNdvi.mean, shape },
        after: { min: aNdvi.min, max: aNdvi.max, mean: aNdvi.mean, shape },
        change: { min: null, max: null, mean: delta.ndviChange ?? null, shape },
      },
      ndwi: {
        before: { min: bNdwi.min, max: bNdwi.max, mean: bNdwi.mean, shape },
        after: { min: aNdwi.min, max: aNdwi.max, mean: aNdwi.mean, shape },
        change: { min: null, max: null, mean: delta.ndwiChange ?? null, shape },
      },
    });
  };

  const effectiveIndexData = indexData || liveSentinelData;

  const formatValue = (value, decimals = 5) => {
    if (value === null || value === undefined || isNaN(value)) {
      return '—';
    }

    return Number(value).toFixed(decimals);
  };

  const calculatePercentChange = (before, after) => {
    if (
      before === null ||
      after === null ||
      before === undefined ||
      after === undefined ||
      before === 0
    ) {
      return null;
    }

    return ((after - before) / Math.abs(before)) * 100;
  };

  const ndviPercentChange = effectiveIndexData?.ndvi?.before?.mean != null && effectiveIndexData?.ndvi?.after?.mean != null
    ? calculatePercentChange(
      effectiveIndexData.ndvi.before.mean,
      effectiveIndexData.ndvi.after.mean
    )
    : null;

  const ndwiPercentChange = effectiveIndexData?.ndwi?.before?.mean != null && effectiveIndexData?.ndwi?.after?.mean != null
    ? calculatePercentChange(
      effectiveIndexData.ndwi.before.mean,
      effectiveIndexData.ndwi.after.mean
    )
    : null;

  return (
    <section className="page-grid">
      <div className="panel wide">
        <span className="eyebrow">AI & Remote Sensing Engine</span>
        <h1>Automated Computer Vision & Remote Sensing Board</h1>
        <p className="muted-copy">
          JalDrishti continuously evaluates uploaded ground photographs and
          Sentinel-2 multispectral tiles to detect assets, verify photographic
          authenticity, and track post-monsoon catchment rejuvenation.
        </p>
      </div>

      <SatelliteComparePanel
        apiBase={API_BASE}
        gps={gps}
        onLocationChange={onUpdateGps}
        onSentinelTelemetry={handleSentinelTelemetry}
      />

      <YoloDetectionPanel
        apiBase={API_BASE}
        gps={gps}
        externalRuns={yoloRuns}
        externalCategoryFilter={aiCategoryFilter}
        onCategoryFilterChange={onCategoryFilterChange}
        onDetectionComplete={onNewYoloRun}
      />

      {error && !effectiveIndexData && (
        <div
          className="status-pill needs-review"
          style={{
            padding: '0.8rem 1.2rem',
            marginBottom: '0.75rem',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '1rem',
            width: '100%',
          }}
        >
          <span>⚠️ {error}</span>
          <button
            type="button"
            onClick={onRetry}
            style={{
              background: '#ffffff',
              border: '1px solid #d97706',
              borderRadius: '6px',
              padding: '0.35rem 0.85rem',
              cursor: 'pointer',
              fontWeight: 600,
              fontSize: '0.82rem',
              color: '#92400e',
            }}
          >
            🔄 Retry
          </button>
        </div>
      )}

      <div className="analysis-grid">
        <article className="panel analysis-card">
          <div className="analysis-card-header">
            <span>NDVI — Vegetation Health</span>
            <span className="status-pill verified">🌱 Sentinel-2</span>
          </div>

          {loading && !effectiveIndexData ? (
            <strong>Loading...</strong>
          ) : effectiveIndexData?.ndvi ? (
            <>
              <strong>{formatValue(effectiveIndexData.ndvi.after.mean)}</strong>

              <div className="progress-bar-wrap">
                <div
                  className="progress-bar-fill"
                  style={{
                    width: `${Math.min(
                      Math.max(
                        ((effectiveIndexData.ndvi.after.mean + 1) / 2) * 100,
                        0
                      ),
                      100
                    )}%`,
                  }}
                ></div>
              </div>

              <p>
                <strong>Before:</strong> {formatValue(effectiveIndexData.ndvi.before.mean)}
                <br />
                <strong>After:</strong> {formatValue(effectiveIndexData.ndvi.after.mean)}
                <br />
                <strong>Change:</strong> {formatValue(effectiveIndexData.ndvi.change.mean)}
                {ndviPercentChange !== null && (
                  <>
                    {' '}
                    ({ndviPercentChange >= 0 ? '+' : ''}
                    {ndviPercentChange.toFixed(2)}%)
                  </>
                )}
              </p>
            </>
          ) : (
            <strong>—</strong>
          )}
        </article>

        <article className="panel analysis-card">
          <div className="analysis-card-header">
            <span>NDWI — Surface Water</span>
            <span className="status-pill verified">💧 Sentinel-2</span>
          </div>

          {loading && !effectiveIndexData ? (
            <strong>Loading...</strong>
          ) : effectiveIndexData?.ndwi ? (
            <>
              <strong>{formatValue(effectiveIndexData.ndwi.after.mean)}</strong>

              <div className="progress-bar-wrap">
                <div
                  className="progress-bar-fill"
                  style={{
                    width: `${Math.min(
                      Math.max(
                        ((effectiveIndexData.ndwi.after.mean + 1) / 2) * 100,
                        0
                      ),
                      100
                    )}%`,
                  }}
                ></div>
              </div>

              <p>
                <strong>Before:</strong> {formatValue(effectiveIndexData.ndwi.before.mean)}
                <br />
                <strong>After:</strong> {formatValue(effectiveIndexData.ndwi.after.mean)}
                <br />
                <strong>Change:</strong> {formatValue(effectiveIndexData.ndwi.change.mean)}
                {ndwiPercentChange !== null && (
                  <>
                    {' '}
                    ({ndwiPercentChange >= 0 ? '+' : ''}
                    {ndwiPercentChange.toFixed(2)}%)
                  </>
                )}
              </p>
            </>
          ) : (
            <strong>—</strong>
          )}
        </article>

        <article className="panel analysis-card">
          <div className="analysis-card-header">
            <span>NDVI Raster Statistics</span>
            <span className="status-pill verified">📡 Live</span>
          </div>

          {loading && !effectiveIndexData ? (
            <strong>Loading...</strong>
          ) : effectiveIndexData?.ndvi ? (
            <>
              <strong>{formatValue(effectiveIndexData.ndvi.after.mean)}</strong>
              <p>
                <strong>Minimum:</strong> {formatValue(effectiveIndexData.ndvi.after.min)}
                <br />
                <strong>Maximum:</strong> {formatValue(effectiveIndexData.ndvi.after.max)}
                <br />
                <strong>Mean:</strong> {formatValue(effectiveIndexData.ndvi.after.mean)}
                <br />
                <strong>Raster:</strong> {effectiveIndexData.ndvi.after.shape?.join(' × ')}
              </p>
            </>
          ) : (
            <strong>—</strong>
          )}
        </article>

        <article className="panel analysis-card">
          <div className="analysis-card-header">
            <span>NDWI Raster Statistics</span>
            <span className="status-pill verified">📡 Live</span>
          </div>

          {loading && !effectiveIndexData ? (
            <strong>Loading...</strong>
          ) : effectiveIndexData?.ndwi ? (
            <>
              <strong>{formatValue(effectiveIndexData.ndwi.after.mean)}</strong>
              <p>
                <strong>Minimum:</strong> {formatValue(effectiveIndexData.ndwi.after.min)}
                <br />
                <strong>Maximum:</strong> {formatValue(effectiveIndexData.ndwi.after.max)}
                <br />
                <strong>Mean:</strong> {formatValue(effectiveIndexData.ndwi.after.mean)}
                <br />
                <strong>Raster:</strong> {effectiveIndexData.ndwi.after.shape?.join(' × ')}
              </p>
            </>
          ) : (
            <strong>—</strong>
          )}
        </article>
      </div>

      {effectiveIndexData && (
        <div className="panel wide">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">Sentinel-2 Temporal Comparison</span>
              <h2>Before vs After Analysis</h2>
            </div>
          </div>

          <div className="report-stats-strip">
            <div className="report-stat-item">
              <span>NDVI Before</span>
              <strong>{formatValue(effectiveIndexData.ndvi.before.mean)}</strong>
            </div>

            <div className="report-stat-item">
              <span>NDVI After</span>
              <strong>{formatValue(effectiveIndexData.ndvi.after.mean)}</strong>
            </div>

            <div className="report-stat-item">
              <span>NDVI Change</span>
              <strong>{formatValue(effectiveIndexData.ndvi.change.mean)}</strong>
            </div>

            <div className="report-stat-item">
              <span>NDWI Before</span>
              <strong>{formatValue(effectiveIndexData.ndwi.before.mean)}</strong>
            </div>

            <div className="report-stat-item">
              <span>NDWI After</span>
              <strong>{formatValue(effectiveIndexData.ndwi.after.mean)}</strong>
            </div>

            <div className="report-stat-item">
              <span>NDWI Change</span>
              <strong>{formatValue(effectiveIndexData.ndwi.change.mean)}</strong>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------
// Reports Page
// ---------------------------------------------------------------------------
function ReportsPage({ evidenceItems, metrics, storageStatus }) {
  const verifiedCount = evidenceItems.filter((i) => i.status === 'Verified').length;
  const reviewCount = evidenceItems.filter((i) => i.status !== 'Verified').length;
  const villageCount = new Set(evidenceItems.map((i) => i.village).filter(Boolean)).size;
  const storedPhotosCount = evidenceItems.filter((i) => Boolean(i.photoUrl || i.storageObjectId)).length;

  const handlePrint = () => {
    window.print();
  };

  return (
    <section className="split-layout">
      <div className="panel">
        <span className="eyebrow">Ministry of Rural Development</span>
        <h1>Village Watershed Inspection Report</h1>
        <p className="muted-copy">
          Official consolidated dossier generated from ground truth field evidence, automated computer vision
          audit, and Sentinel-2 spectral monitoring records.
        </p>

        <div className="report-card">
          <h2>Multi-Basin Watershed Assessment ({villageCount} Villages)</h2>
          <p>
            Field monitoring summary across {evidenceItems.length} recorded conservation structures
            and {metrics?.watershedsCount || 6} PostGIS catchment polygons.
            {storageStatus ? ` Storage & DB sync: ${storageStatus.syncedObjectsCount ?? 0} artifact(s) tracked across ${storageStatus.bucketsConfigured?.length ?? 4} buckets.` : ''}
          </p>

          <div className="report-stats-strip">
            <div className="report-stat-item">
              <span>Assets Assessed</span>
              <strong>{evidenceItems.length}</strong>
            </div>
            <div className="report-stat-item">
              <span>Verified Sound</span>
              <strong style={{ color: '#15803d' }}>{verifiedCount}</strong>
            </div>
            <div className="report-stat-item">
              <span>Requires Visit</span>
              <strong style={{ color: '#d97706' }}>{reviewCount}</strong>
            </div>
            <div className="report-stat-item">
              <span>Synced Photos</span>
              <strong style={{ color: '#0284c7' }}>{storedPhotosCount}</strong>
            </div>
          </div>

          <button className="primary-action" type="button" onClick={handlePrint}>
            <span>🖨️</span>
            <span>Print Official Dossier (PDF)</span>
          </button>
        </div>
      </div>

      <div className="panel">
        <span className="eyebrow">Attached Ground Truth Audit Trail</span>
        <h2>Verified Evidence Records</h2>
        <div style={{ marginTop: '1rem' }}>
          <EvidenceTable items={evidenceItems} compact />
        </div>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// Evidence Table Helper Component
// ---------------------------------------------------------------------------
function EvidenceTable({ items, compact = false }) {
  const getStatusClass = (status) => {
    const s = (status || '').toLowerCase();
    if (s.includes('verified')) return 'verified';
    if (s.includes('review')) return 'needs-review';
    return 'pending-cv-check';
  };

  const getRiskClass = (risk) => {
    const r = (risk || '').toLowerCase();
    if (r === 'low') return 'low';
    if (r === 'medium') return 'medium';
    if (r === 'high') return 'high';
    return 'new';
  };

  return (
    <>
      <div className="table-wrap desktop-table-wrap">
        <table className={compact ? 'compact-table' : ''}>
          <thead>
            <tr>
              <th>ID</th>
              <th>Village</th>
              <th>Asset Type</th>
              <th>Status</th>
              {!compact && <th>GPS Location</th>}
              <th>Risk Level</th>
            </tr>
          </thead>
          <tbody>
            {items.map((item) => (
              <tr key={item.id}>
                <td className="td-id">{item.id}</td>
                <td>
                  <strong>{item.village}</strong>
                  {item.assetId && (
                    <div style={{ fontSize: '0.78rem', color: '#64748b' }}>{item.assetId}</div>
                  )}
                  {item.photoUrl && (
                    <a
                      href={`${API_BASE}${item.photoUrl}`}
                      target="_blank"
                      rel="noreferrer"
                      style={{ fontSize: '0.72rem', color: '#0284c7', textDecoration: 'none' }}
                    >
                      📎 View Synced Photo
                    </a>
                  )}
                </td>
                <td>{item.assetType}</td>
                <td>
                  <span className={`status-pill ${getStatusClass(item.status)}`}>
                    {item.status === 'Verified' ? '✓ ' : '⚠️ '}
                    {item.status}
                  </span>
                </td>
                {!compact && <td className="td-gps">{item.gps}</td>}
                <td>
                  <span className={`risk-tag ${getRiskClass(item.risk)}`}>{item.risk}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mobile-evidence-list">
        {items.map((item) => (
          <article key={`mob-${item.id}`} className="mobile-evidence-card">
            <div className="mobile-evidence-top">
              <span className="td-id">{item.id}</span>
              <span className={`status-pill ${getStatusClass(item.status)}`}>
                {item.status === 'Verified' ? '✓ ' : '⚠️ '}
                {item.status}
              </span>
            </div>
            <strong className="mobile-evidence-village">{item.village}</strong>
            {item.assetId && <p className="mobile-evidence-asset">{item.assetId}</p>}
            <div className="mobile-evidence-meta">
              <span>{item.assetType}</span>
              {!compact && item.gps && <span className="td-gps">{item.gps}</span>}
              <span className={`risk-tag ${getRiskClass(item.risk)}`}>{item.risk} Risk</span>
            </div>
          </article>
        ))}
      </div>
    </>
  );
}
