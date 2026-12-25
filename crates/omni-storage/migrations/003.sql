BEGIN;
-- 3. 知识库/告警检索热路径索引
CREATE INDEX IF NOT EXISTS idx_resources_kind ON resources(kind);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_kb_id ON kb_chunks(kb, id);
CREATE INDEX IF NOT EXISTS idx_alerts_pipeline ON resources(kind, json_extract(body, '$.pipeline_id'))
  WHERE kind = 'alerts';
PRAGMA user_version=3;
COMMIT;
