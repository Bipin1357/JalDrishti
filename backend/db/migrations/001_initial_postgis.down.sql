-- Migration 001 DOWN: Reversible cleanup of 001 objects without altering external tables.
-- Drops indexes/triggers/functions and removes tables only inside an explicit full reset rollback.

DROP TRIGGER IF EXISTS evidence_sync_geom_trigger ON public.evidence_points;
DROP FUNCTION IF EXISTS public.trg_evidence_sync_geom();
DROP TRIGGER IF EXISTS watersheds_area_trigger ON public.watersheds;
DROP FUNCTION IF EXISTS public.trg_watersheds_compute_area();

DROP INDEX IF EXISTS public.idx_evidence_points_status_risk;
DROP INDEX IF EXISTS public.idx_evidence_points_geom;
DROP INDEX IF EXISTS public.idx_watersheds_geom;

DROP TABLE IF EXISTS public.evidence_points;
DROP TABLE IF EXISTS public.watersheds;
DELETE FROM public.schema_migrations WHERE version = '001_initial_postgis';
