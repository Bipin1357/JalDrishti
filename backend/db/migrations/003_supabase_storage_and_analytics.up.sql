-- Migration 003 UP: Supabase Storage buckets, metadata sync, satellite/spectral/change tables & RLS policies
-- Non-destructive additive migration preserving all existing watersheds, evidence_points, and ai_detections data.

-- 1. Storage Object Metadata Synchronization Table
CREATE TABLE IF NOT EXISTS public.storage_objects (
    id TEXT PRIMARY KEY,
    bucket_id TEXT NOT NULL CHECK (
        bucket_id IN (
            'satellite-imagery',
            'evidence-uploads',
            'processed-rasters',
            'detection-outputs',
            'satellite-data'
        )
    ),
    object_path TEXT NOT NULL,
    content_type TEXT NOT NULL DEFAULT 'application/octet-stream',
    byte_size BIGINT NOT NULL DEFAULT 0 CHECK (byte_size >= 0),
    sha256 TEXT,
    upload_status TEXT NOT NULL DEFAULT 'uploaded' CHECK (
        upload_status IN ('pending', 'uploaded', 'failed', 'deleted')
    ),
    watershed_code TEXT REFERENCES public.watersheds(code) ON DELETE SET NULL,
    owner_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (bucket_id, object_path)
);

CREATE INDEX IF NOT EXISTS idx_storage_objects_bucket_status
    ON public.storage_objects (bucket_id, upload_status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_storage_objects_owner
    ON public.storage_objects (owner_user_id);

CREATE INDEX IF NOT EXISTS idx_storage_objects_watershed
    ON public.storage_objects (watershed_code);

-- Link evidence_points & ai_detections safely to storage objects & authenticated owners
ALTER TABLE public.evidence_points
    ADD COLUMN IF NOT EXISTS storage_object_id TEXT REFERENCES public.storage_objects(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS owner_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL;

ALTER TABLE public.ai_detections
    ADD COLUMN IF NOT EXISTS storage_object_id TEXT REFERENCES public.storage_objects(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS owner_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL;

CREATE INDEX IF NOT EXISTS idx_evidence_points_storage_id ON public.evidence_points (storage_object_id);
CREATE INDEX IF NOT EXISTS idx_ai_detections_storage_id ON public.ai_detections (storage_object_id);

-- 2. Satellite Imagery Scene Metadata Table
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

CREATE INDEX IF NOT EXISTS idx_satellite_scenes_geom
    ON public.satellite_scenes
    USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_satellite_scenes_provider_date
    ON public.satellite_scenes (provider, acquisition_date DESC);

CREATE OR REPLACE FUNCTION public.trg_satellite_scenes_sync_geom()
RETURNS TRIGGER AS $$
BEGIN
    NEW.geom := ST_MakeEnvelope(
        NEW.bbox_wgs84[1], NEW.bbox_wgs84[2], NEW.bbox_wgs84[3], NEW.bbox_wgs84[4], 4326
    );
    SELECT w.code INTO NEW.watershed_code
    FROM public.watersheds w
    WHERE ST_Intersects(w.geom, NEW.geom)
    LIMIT 1;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS satellite_scenes_sync_geom_trigger ON public.satellite_scenes;
CREATE TRIGGER satellite_scenes_sync_geom_trigger
    BEFORE INSERT OR UPDATE OF bbox_wgs84 ON public.satellite_scenes
    FOR EACH ROW
    EXECUTE FUNCTION public.trg_satellite_scenes_sync_geom();

-- 3. NDVI & NDWI Spectral Analysis Results Table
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

CREATE INDEX IF NOT EXISTS idx_spectral_index_geom
    ON public.spectral_index_results
    USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_spectral_index_type_date
    ON public.spectral_index_results (index_type, created_at DESC);

-- 4. Environmental Change Detection Results Table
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

CREATE INDEX IF NOT EXISTS idx_change_detection_geom
    ON public.change_detection_results
    USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_change_detection_dates
    ON public.change_detection_results (before_date, after_date, created_at DESC);

-- 5. Provision Private Supabase Storage Buckets
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'storage' AND table_name = 'buckets') THEN
        INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
        VALUES
            ('satellite-imagery', 'satellite-imagery', false, 52428800, ARRAY['image/png', 'image/jpeg', 'image/tiff', 'application/octet-stream']),
            ('evidence-uploads', 'evidence-uploads', false, 20971520, ARRAY['image/jpeg', 'image/png', 'image/webp']),
            ('processed-rasters', 'processed-rasters', false, 52428800, ARRAY['image/tiff', 'image/png', 'application/octet-stream']),
            ('detection-outputs', 'detection-outputs', false, 20971520, ARRAY['image/png', 'image/jpeg', 'application/json'])
        ON CONFLICT (id) DO UPDATE SET
            public = EXCLUDED.public,
            file_size_limit = EXCLUDED.file_size_limit,
            allowed_mime_types = EXCLUDED.allowed_mime_types;
    END IF;
END $$;

-- 6. Row Level Security (RLS) Policies
ALTER TABLE public.watersheds ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.evidence_points ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.ai_detections ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.storage_objects ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.satellite_scenes ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.spectral_index_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.change_detection_results ENABLE ROW LEVEL SECURITY;

-- Watershed reference polygons: readable by authenticated/public clients, writable only by backend service_role
DROP POLICY IF EXISTS watersheds_public_read ON public.watersheds;
CREATE POLICY watersheds_public_read ON public.watersheds
    FOR SELECT USING (true);

DROP POLICY IF EXISTS watersheds_service_write ON public.watersheds;
CREATE POLICY watersheds_service_write ON public.watersheds
    FOR ALL USING (auth.role() = 'service_role')
    WITH CHECK (auth.role() = 'service_role');

-- Storage objects: owners can read/manage their paths; backend service_role manages all objects
DROP POLICY IF EXISTS storage_objects_owner_select ON public.storage_objects;
CREATE POLICY storage_objects_owner_select ON public.storage_objects
    FOR SELECT USING (auth.role() = 'service_role' OR auth.uid() = owner_user_id);

DROP POLICY IF EXISTS storage_objects_owner_insert ON public.storage_objects;
CREATE POLICY storage_objects_owner_insert ON public.storage_objects
    FOR INSERT WITH CHECK (auth.role() = 'service_role' OR auth.uid() = owner_user_id);

DROP POLICY IF EXISTS storage_objects_owner_delete ON public.storage_objects;
CREATE POLICY storage_objects_owner_delete ON public.storage_objects
    FOR DELETE USING (auth.role() = 'service_role' OR auth.uid() = owner_user_id);

-- Evidence points: verified monitoring rows visible to authenticated users; write scoped to owner or service_role
DROP POLICY IF EXISTS evidence_auth_select ON public.evidence_points;
CREATE POLICY evidence_auth_select ON public.evidence_points
    FOR SELECT USING (
        auth.role() = 'service_role'
        OR auth.role() = 'authenticated'
        OR status = 'Verified'
    );

DROP POLICY IF EXISTS evidence_owner_write ON public.evidence_points;
CREATE POLICY evidence_owner_write ON public.evidence_points
    FOR ALL USING (auth.role() = 'service_role' OR auth.uid() = owner_user_id)
    WITH CHECK (auth.role() = 'service_role' OR auth.uid() = owner_user_id);

-- Satellite scenes, spectral rasters, change detections & AI detections: authenticated/owner scoped + backend service_role
DROP POLICY IF EXISTS satellite_scenes_policy ON public.satellite_scenes;
CREATE POLICY satellite_scenes_policy ON public.satellite_scenes
    FOR ALL USING (auth.role() = 'service_role' OR auth.uid() = owner_user_id OR auth.role() = 'authenticated')
    WITH CHECK (auth.role() = 'service_role' OR auth.uid() = owner_user_id);

DROP POLICY IF EXISTS spectral_results_policy ON public.spectral_index_results;
CREATE POLICY spectral_results_policy ON public.spectral_index_results
    FOR ALL USING (auth.role() = 'service_role' OR auth.uid() = owner_user_id OR auth.role() = 'authenticated')
    WITH CHECK (auth.role() = 'service_role' OR auth.uid() = owner_user_id);

DROP POLICY IF EXISTS change_results_policy ON public.change_detection_results;
CREATE POLICY change_results_policy ON public.change_detection_results
    FOR ALL USING (auth.role() = 'service_role' OR auth.uid() = owner_user_id OR auth.role() = 'authenticated')
    WITH CHECK (auth.role() = 'service_role' OR auth.uid() = owner_user_id);

DROP POLICY IF EXISTS ai_detections_policy ON public.ai_detections;
CREATE POLICY ai_detections_policy ON public.ai_detections
    FOR ALL USING (auth.role() = 'service_role' OR auth.uid() = owner_user_id OR auth.role() = 'authenticated')
    WITH CHECK (auth.role() = 'service_role' OR auth.uid() = owner_user_id);

-- Storage bucket object-level RLS (`storage.objects`)
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'storage' AND table_name = 'objects') THEN
        DROP POLICY IF EXISTS jaldrishti_storage_read ON storage.objects;
        CREATE POLICY jaldrishti_storage_read ON storage.objects
            FOR SELECT USING (
                bucket_id IN ('satellite-imagery', 'evidence-uploads', 'processed-rasters', 'detection-outputs')
                AND (auth.role() = 'service_role' OR auth.uid()::text = (storage.foldername(name))[1])
            );

        DROP POLICY IF EXISTS jaldrishti_storage_write ON storage.objects;
        CREATE POLICY jaldrishti_storage_write ON storage.objects
            FOR INSERT WITH CHECK (
                bucket_id IN ('satellite-imagery', 'evidence-uploads', 'processed-rasters', 'detection-outputs')
                AND (auth.role() = 'service_role' OR auth.uid()::text = (storage.foldername(name))[1])
            );

        DROP POLICY IF EXISTS jaldrishti_storage_delete ON storage.objects;
        CREATE POLICY jaldrishti_storage_delete ON storage.objects
            FOR DELETE USING (
                bucket_id IN ('satellite-imagery', 'evidence-uploads', 'processed-rasters', 'detection-outputs')
                AND (auth.role() = 'service_role' OR auth.uid()::text = (storage.foldername(name))[1])
            );
    END IF;
END $$;

INSERT INTO public.schema_migrations (version, description)
VALUES (
    '003_supabase_storage_and_analytics',
    'Supabase Storage buckets, storage_objects metadata sync, satellite/NDVI/NDWI/change tables, and RLS policies'
)
ON CONFLICT (version) DO NOTHING;
