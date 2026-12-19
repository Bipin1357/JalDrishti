import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import SatelliteComparePanel from '../SatelliteComparePanel';
import {
  validateBboxString,
  validateDateRange,
  validateLatLng,
} from '../../utils/satelliteClient';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('satelliteClient validation helpers', () => {
  it('validates latitude and longitude ranges', () => {
    expect(validateLatLng(18.9186, 74.4172)).toBeNull();
    expect(validateLatLng(91, 74.4)).toMatch(/Latitude/i);
    expect(validateLatLng(18.9, 181)).toMatch(/Longitude/i);
  });

  it('validates bounding box strings', () => {
    expect(validateBboxString('74.40, 18.90, 74.44, 18.94')).toEqual({
      bbox: [74.4, 18.9, 74.44, 18.94],
      error: null,
    });
    expect(validateBboxString('75,18,74,19').error).toMatch(/west < east/i);
    expect(validateBboxString('74,18,75').error).toMatch(/4 comma-separated/i);
  });

  it('validates custom date ranges', () => {
    expect(validateDateRange('2025-01-01', '2025-02-28')).toBeNull();
    expect(validateDateRange('2025-03-01', '2025-01-01')).toMatch(/before end date/i);
  });
});

describe('SatelliteComparePanel location-based satellite fetching', () => {
  it('rejects invalid coordinates before issuing network calls', () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    render(<SatelliteComparePanel gps="18.9186, 74.4172" defaultMode="single" autoLoad={false} />);

    fireEvent.change(screen.getByLabelText('Latitude'), { target: { value: '95' } });
    fireEvent.click(screen.getByRole('button', { name: /Fetch Satellite Image/i }));

    expect(screen.getByText(/Latitude must be between -90 and 90/i)).toBeInTheDocument();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('searches available acquisition dates, handles empty results, and fetches selected image with metadata', async () => {
    const mockFetch = vi.spyOn(globalThis, 'fetch')
      // 1st call: empty search result
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          provider: 'copernicus_cdse',
          providerName: 'Copernicus Data Space Ecosystem (Sentinel-2 L2A)',
          count: 0,
          scenes: [],
        }),
      })
      // 2nd call: populated acquisition list
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          provider: 'copernicus_cdse',
          providerName: 'Copernicus Data Space Ecosystem (Sentinel-2 L2A)',
          count: 2,
          scenes: [
            {
              sceneId: 'S2B_20250202',
              acquisitionDate: '2025-02-02',
              cloudCoverPct: 8.63,
            },
            {
              sceneId: 'S2A_20250123',
              acquisitionDate: '2025-01-23',
              cloudCoverPct: 2.15,
            },
          ],
        }),
      })
      // 3rd call: fetch image for clicked acquisition chip
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          provider: 'copernicus_cdse',
          providerName: 'Copernicus Data Space Ecosystem (Sentinel-2 L2A)',
          authMode: 'stac_quicklook',
          resolution: 'Tile Quicklook (~320m)',
          resolutionMeters: 320,
          sceneId: 'S2A_20250123',
          acquisitionDate: '2025-01-23',
          acquisitionDatetime: '2025-01-23T05:31:11Z',
          cloudCoverPct: 2.15,
          lat: 18.9186,
          lng: 74.4172,
          bbox: [74.4, 18.9, 74.44, 18.94],
          width: 343,
          height: 343,
          imageDataUrl: 'data:image/jpeg;base64,/9j/4AAQ',
          assetReferences: {
            thumbnail: 'https://datahub.creodias.eu/odata/v1/Assets(test)/$value',
          },
          metadata: {},
        }),
      });

    render(<SatelliteComparePanel gps="18.9186, 74.4172" defaultMode="single" autoLoad={false} />);

    // First search returns empty
    fireEvent.click(screen.getByRole('button', { name: /Find Acquisitions/i }));
    await waitFor(() => {
      expect(screen.getByText(/No satellite acquisitions matched/i)).toBeInTheDocument();
    });

    // Second search returns 2 acquisition dates
    fireEvent.click(screen.getByRole('button', { name: /Find Acquisitions/i }));
    const chip = await screen.findByRole('button', { name: /2025-01-23 · 2\.15% cloud/i });
    fireEvent.click(chip);

    await waitFor(() => {
      expect(screen.getByText('2025-01-23T05:31:11Z')).toBeInTheDocument();
      expect(screen.getByText('2.15%')).toBeInTheDocument();
      expect(screen.getByRole('link', { name: /thumbnail/i })).toHaveAttribute(
        'href',
        'https://datahub.creodias.eu/odata/v1/Assets(test)/$value'
      );
    });
    expect(mockFetch).toHaveBeenCalledTimes(3);
  });

  it('posts GeoJSON boundary geometry when a map boundary is active and surfaces API errors', async () => {
    const boundary = {
      name: 'Ralegan Siddhi Micro-Watershed',
      code: 'MH-AHM-01',
      bbox: [74.38, 18.87, 74.66, 19.09],
      geometry: {
        type: 'Polygon',
        coordinates: [[[74.38, 18.88], [74.42, 19.08], [74.63, 19.09], [74.38, 18.88]]],
      },
    };

    const mockFetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: false,
      status: 404,
      json: async () => ({ detail: 'No Sentinel-2 scenes matched boundary.' }),
    });

    render(
      <SatelliteComparePanel
        gps="18.9186, 74.4172"
        defaultMode="single"
        autoLoad={false}
        selectedBoundary={boundary}
      />
    );

    expect(screen.getByText(/Ralegan Siddhi Micro-Watershed/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Fetch Satellite Image/i }));

    await waitFor(() => {
      expect(screen.getByText(/No Sentinel-2 scenes matched boundary/i)).toBeInTheDocument();
    });
    expect(mockFetch).toHaveBeenCalledWith(
      '/api/satellite/fetch',
      expect.objectContaining({ method: 'POST' })
    );
  });
});

describe('SatelliteComparePanel before-and-after comparison integration', () => {
  const buildCompareResponse = () => ({
    location: { lat: 18.9186, lng: 74.4172, radiusKm: 1.5 },
    requested: {
      beforeDate: '2019-09-18',
      afterDate: '2025-02-15',
      providers: ['copernicus_cdse'],
    },
    providers: {
      copernicus_cdse: {
        provider: 'copernicus_cdse',
        providerName: 'Copernicus Data Space Ecosystem (Sentinel-2 L2A)',
        resolution: '10m Multispectral',
        before: {
          acquisitionDate: '2019-09-15',
          cloudCoverPct: 4.2,
          lat: 18.9186,
          lng: 74.4172,
          bbox: [74.404, 18.905, 74.433, 18.932],
          providerName: 'Copernicus Data Space Ecosystem (Sentinel-2 L2A)',
          imageDataUrl: 'data:image/jpeg;base64,/9j/BEFORE',
          ndviImageDataUrl: 'data:image/png;base64,NDVI_B',
          ndwiImageDataUrl: 'data:image/png;base64,NDWI_B',
          ndvi: { mean: 0.24 },
          ndwi: { mean: -0.18 },
        },
        after: {
          acquisitionDate: '2025-02-12',
          cloudCoverPct: 1.8,
          lat: 18.9186,
          lng: 74.4172,
          bbox: [74.404, 18.905, 74.433, 18.932],
          providerName: 'Copernicus Data Space Ecosystem (Sentinel-2 L2A)',
          imageDataUrl: 'data:image/jpeg;base64,/9j/AFTER',
          ndviImageDataUrl: 'data:image/png;base64,NDVI_A',
          ndwiImageDataUrl: 'data:image/png;base64,NDWI_A',
          ndvi: { mean: 0.48 },
          ndwi: { mean: 0.09 },
        },
        comparison: {
          sameSnapshot: false,
          significantChangeAreaPct: 31.4,
          structuralChangePct: 14.2,
          changeSeverity: 'High',
          detectedRegions: [{ label: 'Watershed Ridge', areaPct: 12.1 }],
          changeHeatmapDataUrl: 'data:image/png;base64,HEAT',
          changeOverlayDataUrl: 'data:image/png;base64,OVERLAY',
          spectralDelta: {
            ndviBefore: 0.24,
            ndviAfter: 0.48,
            ndviChange: 0.24,
            ndwiBefore: -0.18,
            ndwiAfter: 0.09,
            ndwiChange: 0.27,
            vegetationGainPct: 26.5,
            vegetationLossPct: 3.1,
            waterGainPct: 11.4,
            waterLossPct: 1.2,
            changeClassification: 'Strong Vegetation & Surface Water Recovery',
          },
        },
      },
    },
    errors: null,
  });

  it('shows empty state initially, renders loading skeletons while fetching, and renders slider & side-by-side sync zoom', async () => {
    let resolveFetch;
    const fetchPromise = new Promise((resolve) => {
      resolveFetch = resolve;
    });
    const mockFetch = vi.spyOn(globalThis, 'fetch').mockReturnValueOnce(fetchPromise);

    const { container } = render(
      <SatelliteComparePanel gps="18.9186, 74.4172" defaultMode="compare" autoLoad={false} />
    );

    // Empty state before initial load
    expect(
      screen.getByText(/Select a location and time period to inspect satellite imagery/i)
    ).toBeInTheDocument();

    // Trigger fetch -> loading skeletons appear
    fireEvent.click(screen.getByRole('button', { name: /Compare Before & After/i }));
    const skeletonStatus = screen.getByRole('status', { name: /Loading satellite imagery/i });
    expect(skeletonStatus).toHaveAttribute('aria-busy', 'true');
    expect(container.querySelectorAll('.sat-skeleton-card').length).toBe(2);

    // Resolve API response
    resolveFetch({
      ok: true,
      json: async () => buildCompareResponse(),
    });

    await waitFor(() => {
      expect(
        screen.getByText('Copernicus Data Space Ecosystem (Sentinel-2 L2A)')
      ).toBeInTheDocument();
    });

    // Metadata: acquisition dates, coordinates, bounds, cloud %, provider
    expect(screen.getByText('2019-09-15')).toBeInTheDocument();
    expect(screen.getByText('2025-02-12')).toBeInTheDocument();
    expect(screen.getByText(/18\.9186, 74\.4172/)).toBeInTheDocument();
    expect(screen.getByText(/Bounds \[74\.404, 18\.905, 74\.433, 18\.932\]/)).toBeInTheDocument();
    expect(screen.getByText(/Cloud:\s*4\.2%/i)).toBeInTheDocument();
    expect(screen.getByText(/Cloud:\s*1\.8%/i)).toBeInTheDocument();

    // Interactive swipe slider updates clipPath
    const slider = screen.getByRole('slider', { name: /Before and after comparison slider/i });
    fireEvent.change(slider, { target: { value: '72' } });
    const beforeLayer = container.querySelector('.sat-slider-before-layer');
    expect(beforeLayer.style.clipPath).toBe('inset(0 28% 0 0)');

    // Switch to Side-by-Side & apply synchronized zoom
    fireEvent.click(screen.getByRole('button', { name: /Side-by-Side/i }));
    const zoomInBtn = screen.getByRole('button', { name: /Zoom in synchronized view/i });
    fireEvent.click(zoomInBtn);
    expect(screen.getByText('1.5×')).toBeInTheDocument();

    const sideImages = container.querySelectorAll('.sat-frame-viewport img');
    expect(sideImages.length).toBe(2);
    expect(sideImages[0].style.transform).toBe('scale(1.5)');
    expect(sideImages[1].style.transform).toBe('scale(1.5)');
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it('supports two time-period ranges and validates inverted period dates', async () => {
    const mockFetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => buildCompareResponse(),
    });

    render(<SatelliteComparePanel gps="18.9186, 74.4172" defaultMode="compare" autoLoad={false} />);

    fireEvent.click(screen.getByRole('button', { name: /Time Periods/i }));
    fireEvent.change(screen.getByLabelText('Before Period Start'), {
      target: { value: '2019-10-15' },
    });
    fireEvent.change(screen.getByLabelText('Before Period End'), {
      target: { value: '2019-10-01' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Compare Before & After/i }));

    expect(screen.getByText(/Before period: Start date must be on or before end date/i)).toBeInTheDocument();
    expect(mockFetch).not.toHaveBeenCalled();

    // Fix date order and fetch
    fireEvent.change(screen.getByLabelText('Before Period End'), {
      target: { value: '2019-10-31' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Compare Before & After/i }));

    await waitFor(() => {
      expect(mockFetch).toHaveBeenCalledTimes(1);
    });
    const calledUrl = mockFetch.mock.calls[0][0];
    expect(calledUrl).toContain('before_start_date=2019-10-15');
    expect(calledUrl).toContain('before_end_date=2019-10-31');
    expect(calledUrl).toContain('after_start_date=2025-02-01');
    expect(calledUrl).toContain('after_end_date=2025-02-28');
  });

  it('renders empty-result feedback when providers return empty and handles API errors', async () => {
    vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ providers: {}, errors: null }),
      })
      .mockResolvedValueOnce({
        ok: false,
        status: 502,
        json: async () => ({ detail: 'Upstream Copernicus gateway timeout' }),
      });

    render(<SatelliteComparePanel gps="18.9186, 74.4172" defaultMode="compare" autoLoad={false} />);

    // Empty providers object
    fireEvent.click(screen.getByRole('button', { name: /Compare Before & After/i }));
    await waitFor(() => {
      expect(
        screen.getByText(/No satellite imagery returned for the selected filters/i)
      ).toBeInTheDocument();
    });

    // API error response
    fireEvent.click(screen.getByRole('button', { name: /Compare Before & After/i }));
    await waitFor(() => {
      expect(screen.getByText(/Upstream Copernicus gateway timeout/i)).toBeInTheDocument();
    });
  });

  it('displays NDVI vegetation density legend, B08/B04 formula, and GeoTIFF download link in NDVI mode', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => buildCompareResponse(),
    });

    render(<SatelliteComparePanel gps="18.9186, 74.4172" defaultMode="compare" autoLoad={false} />);

    fireEvent.click(screen.getByRole('button', { name: /Compare Before & After/i }));
    const ndviTab = await screen.findByRole('button', { name: /^NDVI$/i });
    fireEvent.click(ndviTab);

    expect(screen.getByLabelText(/NDVI vegetation density legend/i)).toBeInTheDocument();
    expect(screen.getByText(/Dense Canopy \(0\.55–1\.00\)/i)).toBeInTheDocument();
    expect(screen.getByText(/NDVI = \(B08 − B04\) \/ \(B08 \+ B04\)/i)).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: /Download Georeferenced NDVI GeoTIFF/i })
    ).toHaveAttribute('href', expect.stringContaining('/api/ndvi/raster'));
  });

  it('displays McFeeters NDWI legend, MNDWI distinction, and NDWI GeoTIFF link in NDWI mode', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => buildCompareResponse(),
    });

    render(<SatelliteComparePanel gps="18.9186, 74.4172" defaultMode="compare" autoLoad={false} />);

    fireEvent.click(screen.getByRole('button', { name: /Compare Before & After/i }));
    const ndwiTab = await screen.findByRole('button', { name: /^NDWI$/i });
    fireEvent.click(ndwiTab);

    expect(screen.getByLabelText(/McFeeters NDWI water index legend/i)).toBeInTheDocument();
    expect(screen.getByText(/Open Water \(0\.25–1\.00\)/i)).toBeInTheDocument();
    expect(screen.getByText(/NDWI = \(B03 − B08\) \/ \(B03 \+ B08\)/i)).toBeInTheDocument();
    expect(screen.getByText(/vs SWIR-based MNDWI B03\/B11/i)).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: /Download Georeferenced NDWI GeoTIFF/i })
    ).toHaveAttribute('href', expect.stringContaining('/api/ndwi/raster'));
  });

  it('displays hectare change stats, seasonal confidence, and Change GeoTIFF download link in Change Detect mode', async () => {
    const resp = buildCompareResponse();
    resp.providers.copernicus_cdse.comparison.spectralDelta = {
      ...resp.providers.copernicus_cdse.comparison.spectralDelta,
      validComparedHectares: 880.5,
      vegetationGainHectares: 142.3,
      vegetationLossHectares: 12.1,
      waterGainHectares: 38.4,
      waterLossHectares: 4.2,
      uncertainty: {
        confidenceLevel: 'High',
        seasonalStatus: 'Matched Season (Low Phenological Bias)',
      },
    };

    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => resp,
    });

    render(<SatelliteComparePanel gps="18.9186, 74.4172" defaultMode="compare" autoLoad={false} />);

    fireEvent.click(screen.getByRole('button', { name: /Compare Before & After/i }));
    const changeTab = await screen.findByRole('button', { name: /Change Detect/i });
    fireEvent.click(changeTab);

    expect(screen.getByText(/880\.5 ha/i)).toBeInTheDocument();
    expect(screen.getByText(/\+142\.3 ha/i)).toBeInTheDocument();
    expect(screen.getByText(/\+38\.4 ha/i)).toBeInTheDocument();
    expect(screen.getByText(/Matched Season \(Low Phenological Bias\)/i)).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: /Download Change GeoTIFF/i })
    ).toHaveAttribute('href', expect.stringContaining('/api/change-detection/raster'));
  });
});
