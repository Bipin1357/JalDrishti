import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import App from '../../App';

describe('App Frontend-Backend API Integration', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('fetches live dashboard endpoints, displays dynamic counts without dead /api/indices calls, and links storage status', async () => {
    const calledUrls = [];

    global.fetch = vi.fn(async (url) => {
      const target = String(url);
      calledUrls.push(target);

      if (target.endsWith('/api/health')) {
        return { ok: true, status: 200, json: async () => ({ status: 'ok', records_count: 2 }) };
      }
      if (target.endsWith('/api/evidence')) {
        return {
          ok: true,
          status: 200,
          json: async () => [
            {
              id: 'JD-201',
              village: 'Ralegan Siddhi',
              assetType: 'Check Dam',
              assetId: 'RS Masonry Bund #1',
              observation: 'Full storage',
              photoName: 'rs.png',
              gps: '18.9850, 74.5150',
              status: 'Verified',
              risk: 'Low',
              date: '2026-12-19',
              qualityScore: 96,
              cvConfidence: 0.97,
              storageObjectId: 'obj_12345',
              photoUrl: '/api/storage/objects/obj_12345/download',
            },
          ],
        };
      }
      if (target.endsWith('/api/metrics')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            assetsTracked: 19,
            verifiedAssets: 17,
            cvVerifiedRate: '89%',
            highPrioritySites: 2,
            villagesCovered: 8,
            watershedsCount: 6,
            aiDetectionsCount: 3,
            storageObjectsCount: 4,
          }),
        };
      }
      if (target.includes('/api/yolo/detections')) {
        return { ok: true, status: 200, json: async () => ({ runs: [], totalDetections: 0 }) };
      }
      if (target.includes('/api/yolo/status')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            modelLoaded: false,
            weightsAvailable: false,
            defaultConfThreshold: 0.25,
            compute: { device: 'cpu', label: 'CPU' },
            classCoverage: {
              trainedClasses: ['watershed'],
              supportedTargetClasses: [],
              missingTargetClasses: [],
            },
          }),
        };
      }
      if (target.endsWith('/api/storage/status')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            configured: true,
            serviceRoleIsolated: true,
            databaseConnected: true,
            storageConnected: true,
            syncedObjectsCount: 4,
            bucketsConfigured: ['satellite-imagery', 'evidence-uploads', 'processed-rasters', 'detection-outputs'],
          }),
        };
      }
      if (target.includes('/api/ndvi/analyze')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            sceneId: 'S2A_DASH',
            acquisitionDate: '2025-02-15',
            resolutionMeters: 10,
            ndvi: { mean: 0.44, min: -0.1, max: 0.82, validPixelPct: 99.1 },
            catchmentHealth: 'Moderate Canopy / Scrub Water Buffer',
            vegetationDensity: { dense_canopy: 25, moderate_veg: 45, sparse_veg: 20, barren_soil: 8, water_non_veg: 2 },
            georeference: { crs: 'EPSG:4326' },
            geotiffDownloadUrl: '/api/ndvi/raster?lat=24.5748&lng=80.8321',
          }),
        };
      }
      if (target.includes('/api/ndwi/analyze')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            sceneId: 'S2A_DASH',
            acquisitionDate: '2025-02-15',
            resolutionMeters: 10,
            ndwi: { mean: 0.12, min: -0.6, max: 0.72 },
            waterSurfacePct: 14.5,
            waterAssessment: 'Active Reservoir Storage',
            waterDistribution: { open_water: 8, shallow_water: 6.5, wet_margin: 15, low_moisture: 40, dry_upland: 30.5 },
            georeference: { crs: 'EPSG:4326' },
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    });

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText('19')).toBeInTheDocument();
      expect(screen.getByText('89%')).toBeInTheDocument();
      expect(screen.getByText(/4 Supabase objects/i)).toBeInTheDocument();
      expect(screen.getByText(/View Synced Photo/i)).toBeInTheDocument();
    });

    // Confirm dead /api/indices/before-after route is never invoked
    expect(calledUrls.some((u) => u.includes('/api/indices/before-after'))).toBe(false);
    expect(calledUrls.some((u) => u.includes('/api/storage/status'))).toBe(true);
    expect(calledUrls.some((u) => u.includes('/api/ndvi/analyze'))).toBe(true);
    expect(calledUrls.some((u) => u.includes('/api/ndwi/analyze'))).toBe(true);
  });
});
