-- Migration 001 UP: Core PostGIS extension, watersheds, evidence_points & spatial RPCs
-- Safe & non-destructive: uses IF NOT EXISTS and ON CONFLICT DO NOTHING to preserve existing data.

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS public.schema_migrations (
    version TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TIMESTAMPTZ DEFAULT NOW()
);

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

INSERT INTO public.schema_migrations (version, description)
VALUES ('001_initial_postgis', 'Core PostGIS tables (watersheds, evidence_points), GIST indexes, and geodesic triggers')
ON CONFLICT (version) DO NOTHING;
