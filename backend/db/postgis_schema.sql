-- ============================================================================
-- JalDrishti PostGIS Spatial Schema & RPC Functions (EPSG:4326 / WGS84)
-- Compatible with PostgreSQL + PostGIS and Supabase SQL Editor
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS postgis;

-- ----------------------------------------------------------------------------
-- 1. Micro-Watershed Catchment Polygons Table
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.watersheds (
    id BIGSERIAL PRIMARY KEY,
    code TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    description TEXT DEFAULT '',
    color TEXT DEFAULT '#10b981',
    area_hectares DOUBLE PRECISION,
    geom GEOMETRY(Polygon, 4326) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_watersheds_geom
    ON public.watersheds
    USING GIST (geom);

-- Automatically compute geodesic area in hectares from PostGIS geography
CREATE OR REPLACE FUNCTION public.trg_watersheds_compute_area()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.geom IS NOT NULL THEN
        NEW.area_hectares := ROUND((ST_Area(NEW.geom::geography) / 10000.0)::numeric, 2);
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS watersheds_area_trigger ON public.watersheds;
CREATE TRIGGER watersheds_area_trigger
    BEFORE INSERT OR UPDATE OF geom ON public.watersheds
    FOR EACH ROW
    EXECUTE FUNCTION public.trg_watersheds_compute_area();

-- ----------------------------------------------------------------------------
-- 2. Geo-Coded Field Evidence Points Table
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.evidence_points (
    id TEXT PRIMARY KEY,
    village TEXT NOT NULL,
    asset_type TEXT NOT NULL,
    asset_id TEXT NOT NULL,
    observation TEXT DEFAULT '',
    photo_name TEXT DEFAULT '',
    lat DOUBLE PRECISION NOT NULL,
    lng DOUBLE PRECISION NOT NULL,
    geom GEOMETRY(Point, 4326),
    status TEXT DEFAULT 'Verified',
    risk TEXT DEFAULT 'Low',
    date_label TEXT DEFAULT '',
    quality_score INTEGER DEFAULT 90,
    cv_confidence DOUBLE PRECISION DEFAULT 0.92,
    watershed_code TEXT REFERENCES public.watersheds(code) ON DELETE SET NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_evidence_points_geom
    ON public.evidence_points
    USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_evidence_points_status_risk
    ON public.evidence_points (status, risk);

-- Automatically populate EPSG:4326 Point geometry & assign containing watershed
CREATE OR REPLACE FUNCTION public.trg_evidence_sync_geom()
RETURNS TRIGGER AS $$
BEGIN
    NEW.geom := ST_SetSRID(ST_MakePoint(NEW.lng, NEW.lat), 4326);
    SELECT w.code INTO NEW.watershed_code
    FROM public.watersheds w
    WHERE ST_Contains(w.geom, NEW.geom)
    LIMIT 1;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS evidence_sync_geom_trigger ON public.evidence_points;
CREATE TRIGGER evidence_sync_geom_trigger
    BEFORE INSERT OR UPDATE OF lat, lng ON public.evidence_points
    FOR EACH ROW
    EXECUTE FUNCTION public.trg_evidence_sync_geom();

-- ----------------------------------------------------------------------------
-- 3. Seed Indian Micro-Watershed Basins
-- ----------------------------------------------------------------------------
INSERT INTO public.watersheds (code, name, region, description, color, geom)
VALUES
    (
        'MH-AHM-01',
        'Ralegan Siddhi & Hiware Bazar Micro-Watershed',
        'Maharashtra',
        'Deccan Traps Basalt Catchment (~3,400 Ha)',
        '#10b981',
        ST_GeomFromText('POLYGON((74.38 18.88, 74.42 19.08, 74.63 19.09, 74.66 18.99, 74.52 18.87, 74.38 18.88))', 4326)
    ),
    (
        'RJ-ALW-02',
        'Arvari River Basin (Alwar)',
        'Rajasthan',
        'Tarun Bharat Sangh Johad Community Watershed',
        '#eab308',
        ST_GeomFromText('POLYGON((76.17 27.12, 76.20 27.26, 76.32 27.24, 76.29 27.14, 76.17 27.12))', 4326)
    ),
    (
        'TS-RNR-03',
        'Adarsha Watershed (Kothapally, ICRISAT)',
        'Telangana',
        'Semi-Arid Tropical Benchmark Watershed (465 Ha)',
        '#06b6d4',
        ST_GeomFromText('POLYGON((78.08 17.34, 78.09 17.41, 78.16 17.40, 78.14 17.33, 78.08 17.34))', 4326)
    ),
    (
        'GJ-RAJ-04',
        'Bhadar Tributary Catchment (Jasdan, Saurashtra)',
        'Gujarat',
        'Sardar Patel Water Conservation Project',
        '#3b82f6',
        ST_GeomFromText('POLYGON((71.16 22.00, 71.18 22.07, 71.26 22.06, 71.23 21.99, 71.16 22.00))', 4326)
    ),
    (
        'UK-ALM-05',
        'Kosi River Springshed Catchment (Almora, Kumaon)',
        'Uttarakhand',
        'Himalayan Spring Rejuvenation Zone',
        '#14b8a6',
        ST_GeomFromText('POLYGON((79.60 29.56, 79.62 29.64, 79.70 29.63, 79.67 29.55, 79.60 29.56))', 4326)
    ),
    (
        'AP-ATP-06',
        'Rayalaseema Drought-Prone Basin (Anantapur)',
        'Andhra Pradesh',
        'PMKSY-WDC Integrated Watershed',
        '#f97316',
        ST_GeomFromText('POLYGON((77.67 14.36, 77.70 14.47, 77.78 14.45, 77.75 14.35, 77.67 14.36))', 4326)
    ),
    (
        'MP-STN-07',
        'Satna Ken-Tributary Micro-Basin',
        'Madhya Pradesh',
        'Hydro-DEM Delineated Catchment (~1,840 Ha)',
        '#8b5cf6',
        ST_GeomFromText('POLYGON((80.805 24.595, 80.858 24.591, 80.875 24.568, 80.854 24.536, 80.812 24.545, 80.796 24.576, 80.805 24.595))', 4326)
    )
ON CONFLICT (code) DO NOTHING;

-- ----------------------------------------------------------------------------
-- 4. PostGIS Spatial RPC Functions (Supabase PostgREST & SQL Ready)
-- ----------------------------------------------------------------------------

-- Find geo-coded assets within radius_meters sorted by geodesic distance
CREATE OR REPLACE FUNCTION public.jaldrishti_find_nearby_assets(
    q_lat DOUBLE PRECISION,
    q_lng DOUBLE PRECISION,
    radius_meters DOUBLE PRECISION DEFAULT 25000.0,
    max_results INTEGER DEFAULT 25
)
RETURNS TABLE (
    id TEXT,
    village TEXT,
    asset_type TEXT,
    asset_id TEXT,
    observation TEXT,
    photo_name TEXT,
    lat DOUBLE PRECISION,
    lng DOUBLE PRECISION,
    status TEXT,
    risk TEXT,
    date_label TEXT,
    quality_score INTEGER,
    cv_confidence DOUBLE PRECISION,
    watershed_code TEXT,
    distance_meters DOUBLE PRECISION
) AS $$
    SELECT
        e.id,
        e.village,
        e.asset_type,
        e.asset_id,
        e.observation,
        e.photo_name,
        e.lat,
        e.lng,
        e.status,
        e.risk,
        e.date_label,
        e.quality_score,
        e.cv_confidence,
        e.watershed_code,
        ST_Distance(
            e.geom::geography,
            ST_SetSRID(ST_MakePoint(q_lng, q_lat), 4326)::geography
        ) AS distance_meters
    FROM public.evidence_points e
    WHERE ST_DWithin(
        e.geom::geography,
        ST_SetSRID(ST_MakePoint(q_lng, q_lat), 4326)::geography,
        radius_meters
    )
    ORDER BY distance_meters ASC
    LIMIT max_results;
$$ LANGUAGE sql STABLE;

-- Point-in-polygon lookup: identify containing micro-watershed basin
CREATE OR REPLACE FUNCTION public.jaldrishti_locate_watershed(
    q_lat DOUBLE PRECISION,
    q_lng DOUBLE PRECISION
)
RETURNS TABLE (
    code TEXT,
    name TEXT,
    region TEXT,
    description TEXT,
    color TEXT,
    area_hectares DOUBLE PRECISION,
    contains_point BOOLEAN,
    distance_meters DOUBLE PRECISION
) AS $$
    SELECT
        w.code,
        w.name,
        w.region,
        w.description,
        w.color,
        w.area_hectares,
        ST_Contains(w.geom, ST_SetSRID(ST_MakePoint(q_lng, q_lat), 4326)) AS contains_point,
        ST_Distance(
            w.geom::geography,
            ST_SetSRID(ST_MakePoint(q_lng, q_lat), 4326)::geography
        ) AS distance_meters
    FROM public.watersheds w
    ORDER BY contains_point DESC, distance_meters ASC
    LIMIT 1;
$$ LANGUAGE sql STABLE;

-- Export watersheds as GeoJSON FeatureCollection with spatially joined asset stats
CREATE OR REPLACE FUNCTION public.jaldrishti_watersheds_geojson()
RETURNS JSONB AS $$
    SELECT jsonb_build_object(
        'type', 'FeatureCollection',
        'features', COALESCE(jsonb_agg(feature), '[]'::jsonb)
    )
    FROM (
        SELECT jsonb_build_object(
            'type', 'Feature',
            'id', w.code,
            'geometry', ST_AsGeoJSON(w.geom)::jsonb,
            'properties', jsonb_build_object(
                'code', w.code,
                'name', w.name,
                'region', w.region,
                'description', w.description,
                'color', w.color,
                'areaHectares', w.area_hectares,
                'assetCount', COUNT(e.id),
                'verifiedCount', COUNT(e.id) FILTER (WHERE e.status = 'Verified'),
                'highRiskCount', COUNT(e.id) FILTER (WHERE e.risk IN ('High', 'Medium'))
            )
        ) AS feature
        FROM public.watersheds w
        LEFT JOIN public.evidence_points e
            ON ST_Contains(w.geom, e.geom)
        GROUP BY w.id
        ORDER BY w.code
    ) sub;
$$ LANGUAGE sql STABLE;

-- Export evidence points as GeoJSON FeatureCollection
CREATE OR REPLACE FUNCTION public.jaldrishti_evidence_geojson()
RETURNS JSONB AS $$
    SELECT jsonb_build_object(
        'type', 'FeatureCollection',
        'features', COALESCE(jsonb_agg(feature), '[]'::jsonb)
    )
    FROM (
        SELECT jsonb_build_object(
            'type', 'Feature',
            'id', e.id,
            'geometry', ST_AsGeoJSON(e.geom)::jsonb,
            'properties', jsonb_build_object(
                'id', e.id,
                'village', e.village,
                'assetType', e.asset_type,
                'assetId', e.asset_id,
                'observation', e.observation,
                'photoName', e.photo_name,
                'gps', ROUND(e.lat::numeric, 4) || ', ' || ROUND(e.lng::numeric, 4),
                'status', e.status,
                'risk', e.risk,
                'date', e.date_label,
                'qualityScore', e.quality_score,
                'cvConfidence', e.cv_confidence,
                'watershedCode', e.watershed_code
            )
        ) AS feature
        FROM public.evidence_points e
        ORDER BY e.created_at DESC
    ) sub;
$$ LANGUAGE sql STABLE;

-- ----------------------------------------------------------------------------
-- 5. Geo-Referenced AI Detections Table & Spatial Functions (Migration 002)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.ai_detections (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    class_id INTEGER NOT NULL,
    class_key TEXT,
    label TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    center_lat DOUBLE PRECISION NOT NULL,
    center_lng DOUBLE PRECISION NOT NULL,
    bbox_wgs84 DOUBLE PRECISION[],
    pixel_bbox DOUBLE PRECISION[],
    georeference_mode TEXT DEFAULT 'point_geotag',
    source_type TEXT DEFAULT 'uploaded_image',
    area_hectares DOUBLE PRECISION DEFAULT 0.0,
    geom GEOMETRY(Geometry, 4326) NOT NULL,
    watershed_code TEXT REFERENCES public.watersheds(code) ON DELETE SET NULL,
    detected_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_detections_geom
    ON public.ai_detections
    USING GIST (geom);

CREATE OR REPLACE FUNCTION public.trg_ai_detections_sync()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.bbox_wgs84 IS NOT NULL AND array_length(NEW.bbox_wgs84, 1) = 4 THEN
        NEW.geom := ST_MakeEnvelope(NEW.bbox_wgs84[1], NEW.bbox_wgs84[2], NEW.bbox_wgs84[3], NEW.bbox_wgs84[4], 4326);
        NEW.area_hectares := ROUND((ST_Area(NEW.geom::geography) / 10000.0)::numeric, 4);
    ELSE
        NEW.geom := ST_SetSRID(ST_MakePoint(NEW.center_lng, NEW.center_lat), 4326);
        NEW.area_hectares := 0.0;
    END IF;
    SELECT w.code INTO NEW.watershed_code
    FROM public.watersheds w
    WHERE ST_Intersects(w.geom, NEW.geom)
    LIMIT 1;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS ai_detections_sync_trigger ON public.ai_detections;
CREATE TRIGGER ai_detections_sync_trigger
    BEFORE INSERT OR UPDATE OF center_lat, center_lng, bbox_wgs84 ON public.ai_detections
    FOR EACH ROW
    EXECUTE FUNCTION public.trg_ai_detections_sync();

CREATE OR REPLACE FUNCTION public.jaldrishti_ai_detections_geojson()
RETURNS JSONB AS $$
    SELECT jsonb_build_object(
        'type', 'FeatureCollection',
        'features', COALESCE(jsonb_agg(feature), '[]'::jsonb)
    )
    FROM (
        SELECT jsonb_build_object(
            'type', 'Feature',
            'id', d.id,
            'geometry', ST_AsGeoJSON(d.geom)::jsonb,
            'properties', jsonb_build_object(
                'id', d.id,
                'runId', d.run_id,
                'classId', d.class_id,
                'targetClassKey', d.class_key,
                'label', d.label,
                'confidence', d.confidence,
                'centerLat', d.center_lat,
                'centerLng', d.center_lng,
                'areaHectares', d.area_hectares,
                'watershedCode', d.watershed_code,
                'sourceType', d.source_type,
                'detectedAt', d.detected_at
            )
        ) AS feature
        FROM public.ai_detections d
        ORDER BY d.detected_at DESC
    ) sub;
$$ LANGUAGE sql STABLE;

-- =========================================================================
-- 6. Supabase Storage Buckets, Metadata Sync, Analytics & RLS (Migration 003)
-- Note: Canonical versioned DDL lives in backend/db/migrations/003_supabase_storage_and_analytics.up.sql
-- =========================================================================

CREATE TABLE IF NOT EXISTS public.storage_objects (
    id TEXT PRIMARY KEY,
    bucket_id TEXT NOT NULL CHECK (
        bucket_id IN ('satellite-imagery', 'evidence-uploads', 'processed-rasters', 'detection-outputs', 'satellite-data')
    ),
    object_path TEXT NOT NULL,
    content_type TEXT NOT NULL DEFAULT 'application/octet-stream',
    byte_size BIGINT NOT NULL DEFAULT 0 CHECK (byte_size >= 0),
    sha256 TEXT,
    upload_status TEXT NOT NULL DEFAULT 'uploaded' CHECK (upload_status IN ('pending', 'uploaded', 'failed', 'deleted')),
    watershed_code TEXT REFERENCES public.watersheds(code) ON DELETE SET NULL,
    owner_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (bucket_id, object_path)
);

CREATE TABLE IF NOT EXISTS public.satellite_scenes (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    scene_id TEXT NOT NULL,
    acquisition_date DATE NOT NULL,
    cloud_cover_pct DOUBLE PRECISION CHECK (cloud_cover_pct >= 0.0 AND cloud_cover_pct <= 100.0),
    resolution_m DOUBLE PRECISION CHECK (resolution_m > 0.0),
    lat DOUBLE PRECISION NOT NULL,
    lng DOUBLE PRECISION NOT NULL,
    bbox_wgs84 DOUBLE PRECISION[] NOT NULL CHECK (array_length(bbox_wgs84, 1) = 4),
    geom GEOMETRY(Polygon, 4326),
    watershed_code TEXT REFERENCES public.watersheds(code) ON DELETE SET NULL,
    storage_object_id TEXT REFERENCES public.storage_objects(id) ON DELETE SET NULL,
    owner_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (provider, scene_id)
);

CREATE TABLE IF NOT EXISTS public.spectral_index_results (
    id TEXT PRIMARY KEY,
    index_type TEXT NOT NULL CHECK (index_type IN ('ndvi', 'ndwi')),
    formula TEXT NOT NULL,
    provider TEXT NOT NULL,
    acquisition_date DATE,
    lat DOUBLE PRECISION NOT NULL,
    lng DOUBLE PRECISION NOT NULL,
    bbox_wgs84 DOUBLE PRECISION[],
    geom GEOMETRY(Geometry, 4326),
    mean_value DOUBLE PRECISION CHECK (mean_value >= -1.0 AND mean_value <= 1.0),
    min_value DOUBLE PRECISION CHECK (min_value >= -1.0 AND min_value <= 1.0),
    max_value DOUBLE PRECISION CHECK (max_value >= -1.0 AND max_value <= 1.0),
    std_value DOUBLE PRECISION CHECK (std_value >= 0.0),
    water_surface_pct DOUBLE PRECISION CHECK (water_surface_pct >= 0.0 AND water_surface_pct <= 100.0),
    summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    scene_id TEXT REFERENCES public.satellite_scenes(id) ON DELETE SET NULL,
    watershed_code TEXT REFERENCES public.watersheds(code) ON DELETE SET NULL,
    raster_storage_id TEXT REFERENCES public.storage_objects(id) ON DELETE SET NULL,
    overlay_storage_id TEXT REFERENCES public.storage_objects(id) ON DELETE SET NULL,
    owner_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.change_detection_results (
    id TEXT PRIMARY KEY,
    before_date DATE NOT NULL,
    after_date DATE NOT NULL,
    provider TEXT NOT NULL,
    lat DOUBLE PRECISION NOT NULL,
    lng DOUBLE PRECISION NOT NULL,
    bbox_wgs84 DOUBLE PRECISION[],
    geom GEOMETRY(Geometry, 4326),
    classification TEXT NOT NULL,
    valid_compared_hectares DOUBLE PRECISION DEFAULT 0.0 CHECK (valid_compared_hectares >= 0.0),
    veg_increase_ha DOUBLE PRECISION DEFAULT 0.0 CHECK (veg_increase_ha >= 0.0),
    veg_decrease_ha DOUBLE PRECISION DEFAULT 0.0 CHECK (veg_decrease_ha >= 0.0),
    water_gain_ha DOUBLE PRECISION DEFAULT 0.0 CHECK (water_gain_ha >= 0.0),
    water_loss_ha DOUBLE PRECISION DEFAULT 0.0 CHECK (water_loss_ha >= 0.0),
    area_stats JSONB NOT NULL DEFAULT '{}'::jsonb,
    uncertainty JSONB NOT NULL DEFAULT '{}'::jsonb,
    watershed_code TEXT REFERENCES public.watersheds(code) ON DELETE SET NULL,
    classified_raster_storage_id TEXT REFERENCES public.storage_objects(id) ON DELETE SET NULL,
    ndvi_raster_storage_id TEXT REFERENCES public.storage_objects(id) ON DELETE SET NULL,
    ndwi_raster_storage_id TEXT REFERENCES public.storage_objects(id) ON DELETE SET NULL,
    owner_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
