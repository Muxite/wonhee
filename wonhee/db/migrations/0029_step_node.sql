-- Which node each step ran (Muk, 2026-12-13: log which nodes each reel uses). Stage names are chain ids ("t1",
-- "render"), not node names, and non-cacheable nodes (viz, publish, slop) leave no node_cache row, so until now
-- node usage could not be counted. NULL = a pipeline stage that is not a node (scout, spawn).
ALTER TABLE step ADD COLUMN node TEXT;
ALTER TABLE step ADD COLUMN node_version INTEGER;
-- Backfill from the chain each run was compiled from: its nodes[].id is the step's stage.
UPDATE step SET node = (
  SELECT json_extract(n.value, '$.node')
  FROM run r JOIN project p ON p.id = r.project_id JOIN intent i ON i.id = p.intent_id,
       json_each(i.compiled_json, '$.nodes') n
  WHERE r.id = step.run_id AND i.schema_name = 'chain' AND json_extract(n.value, '$.id') = step.stage)
WHERE node IS NULL;
CREATE INDEX step_node ON step(node);
