import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import YoloDetectionPanel from '../YoloDetectionPanel';

afterEach(() => {
  vi.restoreAllMocks();
});

const EMPTY_STATUS = {
  modelLoaded: false,
  weightsAvailable: false,
  weightsPath: null,
  dataset: { exists: true, configuredNames: { '0': 'watershed' } },
  architecture: { architectureHint: 'No YOLOv11 weight file loaded', device: 'cpu' },
  compute: { device: 'cpu', accelerator: 'CPU (OpenCV DNN / PyTorch Fallback)' },
  targetClasses: [
    { key: 'water_bodies', label: 'Water bodies' },
    { key: 'garbage_waste', label: 'Garbage and waste accumulation' },
    { key: 'encroachment', label: 'Encroachment' },
    { key: 'vegetation', label: 'Vegetation' },
    { key: 'drainage_systems', label: 'Drainage systems' },
  ],
  classCoverage: {
    trainedClassCount: 1,
    trainedClasses: { '0': 'watershed' },
    supportedTargetClasses: [],
    missingTargetClasses: [
      { key: 'water_bodies', label: 'Water bodies' },
      { key: 'garbage_waste', label: 'Garbage and waste accumulation' },
      { key: 'encroachment', label: 'Encroachment' },
      { key: 'vegetation', label: 'Vegetation' },
      { key: 'drainage_systems', label: 'Drainage systems' },
    ],
    allTargetClassesCovered: false,
  },
  defaultConfThreshold: 0.25,
};

const EMPTY_DETECTIONS = {
  summary: { runsCount: 0, totalDetections: 0, geoReferencedCount: 0, avgConfidence: null, countsByCategory: [] },
  categoryFilter: 'all',
  filteredCount: 0,
  detections: [],
  runs: [],
};

describe('YoloDetectionPanel Dashboard & Inference Integration', () => {
  it('renders honest missing-weights, 0-detection empty state, and real zeroed stats initially', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation((url) => {
      if (String(url).includes('/api/yolo/detections')) {
        return Promise.resolve({ ok: true, json: async () => EMPTY_DETECTIONS });
      }
      return Promise.resolve({ ok: true, json: async () => EMPTY_STATUS });
    });

    render(<YoloDetectionPanel gps="18.9186, 74.4172" />);

    expect(await screen.findByText(/Weights Not Loaded/i)).toBeInTheDocument();
    expect(screen.getByText(/0 \/ 5 Supported/i)).toBeInTheDocument();
    expect(screen.getByText(/Missing 5 target classes/i)).toBeInTheDocument();
    expect(screen.getByText(/No Detections Recorded Yet/i)).toBeInTheDocument();
    expect(screen.getByText(/Awaiting detection run/i)).toBeInTheDocument();
  });

  it('updates stats dynamically, groups categories, filters bounding boxes, and shows loading/error states', async () => {
    const loadedStatus = {
      ...EMPTY_STATUS,
      modelLoaded: true,
      weightsAvailable: true,
      weightsPath: 'yolo/weights/best.onnx',
      architecture: { backend: 'onnxruntime', architectureHint: 'YOLOv11 ONNX', device: 'cpu' },
      classCoverage: {
        trainedClassCount: 3,
        supportedTargetClasses: [
          { key: 'water_bodies', label: 'Water bodies', classId: 0 },
          { key: 'garbage_waste', label: 'Garbage and waste accumulation', classId: 1 },
          { key: 'vegetation', label: 'Vegetation', classId: 2 },
        ],
        missingTargetClasses: [
          { key: 'encroachment', label: 'Encroachment' },
          { key: 'drainage_systems', label: 'Drainage systems' },
        ],
        allTargetClassesCovered: false,
      },
      defaultConfThreshold: 0.3,
    };

    const runPayload = {
      status: 'ok',
      runId: 'YOLO-0001',
      imageDimensions: { width: 512, height: 512 },
      previewDataUrl: 'data:image/png;base64,iVBORw0KGgo=',
      confThreshold: 0.3,
      architecture: { device: 'cpu' },
      count: 3,
      detections: [
        {
          id: 1,
          classId: 0,
          label: 'water_bodies',
          targetClassKey: 'water_bodies',
          targetClassLabel: 'Water bodies',
          confidence: 0.90,
          bbox: [20, 30, 120, 140],
          geo: { mode: 'wgs84_bbox_grid', centerLat: 18.921, centerLng: 74.415 },
        },
        {
          id: 2,
          classId: 1,
          label: 'garbage_waste',
          targetClassKey: 'garbage_waste',
          targetClassLabel: 'Garbage and waste accumulation',
          confidence: 0.70,
          bbox: [200, 210, 280, 290],
          geo: { mode: 'wgs84_bbox_grid', centerLat: 18.917, centerLng: 74.421 },
        },
        {
          id: 3,
          classId: 2,
          label: 'vegetation',
          targetClassKey: 'vegetation',
          targetClassLabel: 'Vegetation',
          confidence: 0.80,
          bbox: [300, 100, 420, 250],
          geo: { mode: 'wgs84_bbox_grid', centerLat: 18.919, centerLng: 74.425 },
        },
      ],
    };

    let resolveDetect;
    const detectPromise = new Promise((resolve) => {
      resolveDetect = resolve;
    });
    const onViewMapSpy = vi.fn();

    vi.spyOn(globalThis, 'fetch').mockImplementation((url) => {
      const u = String(url);
      if (u.includes('/api/yolo/status')) {
        return Promise.resolve({ ok: true, json: async () => loadedStatus });
      }
      if (u.includes('/api/yolo/detections')) {
        return Promise.resolve({ ok: true, json: async () => EMPTY_DETECTIONS });
      }
      if (u.includes('/api/yolo/detect')) {
        return detectPromise;
      }
      return Promise.resolve({ ok: true, json: async () => ({}) });
    });

    const { container } = render(<YoloDetectionPanel gps="18.9186, 74.4172" onViewOnMap={onViewMapSpy} />);
    await screen.findByText(/3 \/ 5 Supported/i);

    fireEvent.click(screen.getByRole('button', { name: /^Satellite Imagery$/i }));
    fireEvent.click(screen.getByRole('button', { name: /Run YOLOv11 Detection/i }));

    // Loading state
    expect(screen.getByText(/Executing YOLOv11 inference/i)).toBeInTheDocument();

    resolveDetect({ ok: true, json: async () => runPayload });

    // Computed KPI stats (mean of 0.90, 0.70, 0.80 = 80.0%) & 3 bounding boxes
    await waitFor(() => {
      expect(screen.getByText('80.0%')).toBeInTheDocument();
      expect(screen.getByText(/90\.0% confidence/i)).toBeInTheDocument();
    });
    expect(container.querySelectorAll('.yolo-bbox-svg rect').length).toBe(3);

    // Filter to Garbage -> only 1 box & card remain
    fireEvent.click(screen.getByRole('button', { name: /Garbage \(1\)/i }));
    expect(container.querySelectorAll('.yolo-bbox-svg rect').length).toBe(1);
    expect(screen.getByText(/70\.0% confidence/i)).toBeInTheDocument();
    expect(screen.queryByText(/90\.0% confidence/i)).not.toBeInTheDocument();

    // Filter to Encroachment (0) -> clean empty-filter state
    fireEvent.click(screen.getByRole('button', { name: /Encroachment \(0\)/i }));
    expect(screen.getByText(/No detections match this filter/i)).toBeInTheDocument();

    // Jump to GIS Map callback wired
    fireEvent.click(screen.getByRole('button', { name: /View on GIS Map/i }));
    expect(onViewMapSpy).toHaveBeenCalledTimes(1);
  });

  it('surfaces backend 503 error state cleanly without faking detections', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation((url) => {
      const u = String(url);
      if (u.includes('/api/yolo/status')) {
        return Promise.resolve({ ok: true, json: async () => EMPTY_STATUS });
      }
      if (u.includes('/api/yolo/detections')) {
        return Promise.resolve({ ok: true, json: async () => EMPTY_DETECTIONS });
      }
      return Promise.resolve({
        ok: false,
        status: 503,
        json: async () => ({ detail: 'No trained YOLOv11 weights (.pt or .onnx) found.' }),
      });
    });

    render(<YoloDetectionPanel gps="18.9186, 74.4172" />);
    await screen.findByText(/Weights Not Loaded/i);

    fireEvent.click(screen.getByRole('button', { name: /^Satellite Imagery$/i }));
    fireEvent.click(screen.getByRole('button', { name: /Run YOLOv11 Detection/i }));

    expect(await screen.findByText(/No trained YOLOv11 weights/i)).toBeInTheDocument();
  });
});
