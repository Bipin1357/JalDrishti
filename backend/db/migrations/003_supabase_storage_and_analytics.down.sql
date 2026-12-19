-- Migration 003 DOWN: Non-destructive rollback of 003 storage/analytics tables & policies only.
-- Preserves all public.watersheds, public.evidence_points, and public.ai_detections base rows.

DROP POLICY IF EXISTS watersheds_public_read ON public.watersheds;
DROP POLICY IF EXISTS watersheds_service_write ON public.watersheds;
DROP POLICY IF EXISTS evidence_auth_select ON public.evidence_points;
DROP POLICY IF EXISTS evidence_owner_write ON public.evidence_points;
DROP POLICY IF EXISTS ai_detections_policy ON public.ai_detections;
DROP POLICY IF EXISTS satellite_scenes_policy ON public.satellite_scenes;
DROP POLICY IF EXISTS spectral_results_policy ON public.spectral_index_results;
DROP POLICY IF EXISTS change_results_policy ON public.change_detection_results;
DROP POLICY IF EXISTS storage_objects_owner_select ON public.storage_objects;
DROP POLICY IF EXISTS storage_objects_owner_insert ON public.storage_objects;
DROP POLICY IF EXISTS storage_objects_owner_delete ON public.storage_objects;

ALTER TABLE IF EXISTS public.evidence_points DROP COLUMN IF EXISTS storage_object_id;
ALTER TABLE IF EXISTS public.evidence_points DROP COLUMN IF EXISTS owner_user_id;
ALTER TABLE IF EXISTS public.ai_detections DROP COLUMN IF EXISTS storage_object_id;
ALTER TABLE IF EXISTS public.ai_detections DROP COLUMN IF EXISTS owner_user_id;

DROP TABLE IF EXISTS public.change_detection_results;
DROP TABLE IF EXISTS public.spectral_index_results;
DROP TRIGGER IF EXISTS satellite_scenes_sync_geom_trigger ON public.satellite_scenes;
DROP FUNCTION IF EXISTS public.trg_satellite_scenes_sync_geom();
DROP TABLE IF EXISTS public.satellite_scenes;
DROP TABLE IF EXISTS public.storage_objects;

DELETE FROM public.schema_migrations WHERE version = '003_supabase_storage_and_analytics';
