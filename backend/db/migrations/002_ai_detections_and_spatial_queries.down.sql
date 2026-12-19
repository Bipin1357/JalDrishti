-- Migration 002 DOWN: Clean non-destructive rollback of 002 additions only.
-- Preserves all public.watersheds and public.evidence_points records untouched.

DROP FUNCTION IF EXISTS public.jaldrishti_ai_detections_geojson();
DROP FUNCTION IF EXISTS public.jaldrishti_intersect_polygon(JSONB);
DROP FUNCTION IF EXISTS public.jaldrishti_bbox_query(DOUBLE PRECISION, DOUBLE PRECISION, DOUBLE PRECISION, DOUBLE PRECISION);

DROP TRIGGER IF EXISTS ai_detections_sync_trigger ON public.ai_detections;
DROP FUNCTION IF EXISTS public.trg_ai_detections_sync();

DROP INDEX IF EXISTS public.idx_ai_detections_class_conf;
DROP INDEX IF EXISTS public.idx_ai_detections_geom;
DROP TABLE IF EXISTS public.ai_detections;

DELETE FROM public.schema_migrations WHERE version = '002_ai_detections_and_spatial_queries';
