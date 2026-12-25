PRAGMA busy_timeout=5000;
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
BEGIN;
-- Each resource type has a separate ID namespace. Only administrators can write configuration.
CREATE TABLE IF NOT EXISTS resources(
  kind TEXT NOT NULL, id TEXT NOT NULL, body TEXT NOT NULL CHECK(json_valid(body)),
  PRIMARY KEY(kind,id)
);
CREATE INDEX IF NOT EXISTS idx_deliveries_pending
  ON resources(kind, json_extract(body, '$.status'), json_extract(body, '$.next'))
  WHERE kind = 'deliveries';
CREATE INDEX IF NOT EXISTS idx_devices_gb_id
  ON resources(kind, json_extract(body, '$.gb_device_id'))
  WHERE kind = 'devices';
CREATE INDEX IF NOT EXISTS idx_streams_device_id
  ON resources(kind, json_extract(body, '$.device_id'))
  WHERE kind = 'streams';
CREATE INDEX IF NOT EXISTS idx_jobs_status
  ON resources(kind, json_extract(body, '$.status'))
  WHERE kind = 'jobs';
CREATE INDEX IF NOT EXISTS idx_alerts_created
  ON resources(kind, json_extract(body, '$.created') DESC)
  WHERE kind = 'alerts';
CREATE INDEX IF NOT EXISTS idx_alerts_status
  ON resources(kind, json_extract(body, '$.status'), json_extract(body, '$.triage_result'))
  WHERE kind = 'alerts';
CREATE INDEX IF NOT EXISTS idx_alerts_stream
  ON resources(kind, json_extract(body, '$.stream_id'))
  WHERE kind = 'alerts';
CREATE INDEX IF NOT EXISTS idx_feedback_created
  ON resources(kind, json_extract(body, '$.created') DESC)
  WHERE kind = 'feedback_samples';
CREATE TABLE IF NOT EXISTS counters(kind TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS kb_chunks(
  id INTEGER PRIMARY KEY, kb TEXT NOT NULL, document TEXT NOT NULL, title TEXT NOT NULL,
  ordinal INTEGER NOT NULL, content TEXT NOT NULL, vector TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS by_kb ON kb_chunks(kb,document);
CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(terms);
CREATE TRIGGER IF NOT EXISTS remove_chunk AFTER DELETE ON kb_chunks BEGIN
 DELETE FROM kb_fts WHERE rowid=old.id;
END;
CREATE TRIGGER IF NOT EXISTS remove_library AFTER DELETE ON resources WHEN old.kind='knowledge-bases' BEGIN
 DELETE FROM kb_chunks WHERE kb=old.id;
END;
PRAGMA user_version=1;
COMMIT;
