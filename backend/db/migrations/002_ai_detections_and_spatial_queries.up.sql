-- Migration 002 UP: Georeferenced AI Detections storage, GIST index, BBox & Intersection RPCs
-- Non-destructive additive migration preserving all existing watersheds and evidence_points rows.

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

CREATE INDEX IF NOT EXISTS idx_ai_detections_class_conf
    ON public.ai_detections (class_key, confidence DESC);

CREATE OR REPLACE FUNCTION public.trg_ai_detections_sync()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.bbox_wgs84 IS NOT NULL AND array_length(NEW.bbox_wgs84, 1) = 4 THEN
        NEW.geom := ST_MakeEnvelope(
            NEW.bbox_wgs84[1], NEW.bbox_wgs84[2], NEW.bbox_wgs84[3], NEW.bbox_wgs84[4], 4326
        );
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

-- Bounding box intersection query across watersheds, evidence points & AI detections
CREATE OR REPLACE FUNCTION public.jaldrishti_bbox_query(
    west DOUBLE PRECISION,
    south DOUBLE PRECISION,
    east DOUBLE PRECISION,
    north DOUBLE PRECISION
)
RETURNS JSONB AS $$
    WITH env AS (
        SELECT ST_MakeEnvelope(west, south, east, north, 4326) AS geom
    )
    SELECT jsonb_build_object(
        'bbox', jsonb_build_array(west, south, east, north),
        'srid', 4326,
        'watersheds', COALESCE((
            SELECT jsonb_agg(jsonb_build_object('code', w.code, 'name', w.name, 'areaHectares', w.area_hectares))
            FROM public.watersheds w, env
            WHERE ST_Intersects(w.geom, env.geom)
        ), '[]'::jsonb),
        'evidencePoints', COALESCE((
            SELECT jsonb_agg(jsonb_build_object('id', e.id, 'assetId', e.asset_id, 'lat', e.lat, 'lng', e.lng, 'status', e.status))
            FROM public.evidence_points e, env
            WHERE ST_Intersects(e.geom, env.geom)
        ), '[]'::jsonb),
        'aiDetections', COALESCE((
            SELECT jsonb_agg(jsonb_build_object('id', d.id, 'runId', d.run_id, 'classKey', d.class_key, 'label', d.label, 'confidence', d.confidence, 'lat', d.center_lat, 'lng', d.center_lng, 'areaHectares', d.area_hectares))
            FROM public.ai_detections d, env
            WHERE ST_Intersects(d.geom, env.geom)
        ), '[]'::jsonb)
    );
$$ LANGUAGE sql STABLE;

-- Polygon intersection with geodesic overlap area in hectares
CREATE OR REPLACE FUNCTION public.jaldrishti_intersect_polygon(
    query_geojson JSONB
)
RETURNS JSONB AS $$
    WITH q AS (
        SELECT ST_SetSRID(ST_GeomFromGeoJSON(query_geojson::text), 4326) AS geom
    )
    SELECT jsonb_build_object(
        'queryAreaHectares', ROUND((ST_Area((SELECT geom FROM q)::geography) / 10000.0)::numeric, 2),
        'intersectingWatersheds', COALESCE((
            SELECT jsonb_agg(jsonb_build_object(
                'code', w.code,
                'name', w.name,
                'watershedAreaHectares', w.area_hectares,
                'overlapHectares', ROUND((ST_Area(ST_Intersection(w.geom, q.geom)::geography) / 10000.0)::numeric, 2)
            ))
            FROM public.watersheds w, q
            WHERE ST_Intersects(w.geom, q.geom)
        ), '[]'::jsonb),
        'containedEvidenceCount', (
            SELECT COUNT(*) FROM public.evidence_points e, q WHERE ST_Intersects(e.geom, q.geom)
        ),
        'intersectingAiDetectionsCount', (
            SELECT COUNT(*) FROM public.ai_detections d, q WHERE ST_Intersects(d.geom, q.geom)
        )
    );
$$ LANGUAGE sql STABLE;

-- Export stored AI detections as GeoJSON FeatureCollection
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

INSERT INTO public.schema_migrations (version, description)
VALUES ('002_ai_detections_and_spatial_queries', 'Added ai_detections spatial table, GIST index, bbox/intersection RPCs & GeoJSON export')
ON CONFLICT (version) DO NOTHING;
