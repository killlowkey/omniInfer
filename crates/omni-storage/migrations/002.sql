BEGIN;
-- 1. 控制台管理员账号与登录会话（替代统一 OMNI_ADMIN_KEY）
CREATE TABLE IF NOT EXISTS admin_users(
  username TEXT PRIMARY KEY,
  password_salt TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'admin',
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS admin_sessions(
  token_hash TEXT PRIMARY KEY,
  username TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  FOREIGN KEY(username) REFERENCES admin_users(username) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_admin_sessions_expires ON admin_sessions(expires_at);

-- 2. 业务上下文与租户索引
CREATE INDEX IF NOT EXISTS idx_devices_tenant
  ON resources(kind, json_extract(body, '$.tenant_id')) WHERE kind = 'devices';
CREATE INDEX IF NOT EXISTS idx_devices_external_id
  ON resources(kind, json_extract(body, '$.external_id')) WHERE kind = 'devices';
CREATE INDEX IF NOT EXISTS idx_streams_tenant
  ON resources(kind, json_extract(body, '$.tenant_id')) WHERE kind = 'streams';
CREATE INDEX IF NOT EXISTS idx_streams_external_id
  ON resources(kind, json_extract(body, '$.external_id')) WHERE kind = 'streams';
CREATE INDEX IF NOT EXISTS idx_alerts_tenant
  ON resources(kind, json_extract(body, '$.tenant_id')) WHERE kind = 'alerts';
CREATE INDEX IF NOT EXISTS idx_alerts_external_id
  ON resources(kind, json_extract(body, '$.external_id')) WHERE kind = 'alerts';
CREATE INDEX IF NOT EXISTS idx_webhooks_tenant
  ON resources(kind, json_extract(body, '$.tenant_id')) WHERE kind = 'webhooks';
CREATE INDEX IF NOT EXISTS idx_deliveries_webhook_status
  ON resources(kind, json_extract(body, '$.webhook_id'), json_extract(body, '$.status'))
  WHERE kind = 'deliveries';
CREATE INDEX IF NOT EXISTS idx_app_requests_status
  ON resources(kind, json_extract(body, '$.status'))
  WHERE kind = 'app_requests';

-- 3. 写接口幂等键缓存
CREATE TABLE IF NOT EXISTS idempotency_keys(
  principal_id TEXT NOT NULL,
  route_key TEXT NOT NULL,
  idem_key TEXT NOT NULL,
  request_hash TEXT NOT NULL,
  status INTEGER NOT NULL,
  response_body TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'in_progress',
  created_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  PRIMARY KEY(principal_id, route_key, idem_key)
);
CREATE INDEX IF NOT EXISTS idx_idempotency_expires ON idempotency_keys(expires_at);

-- 4. 应用维度每日用量汇总
CREATE TABLE IF NOT EXISTS app_usage_daily(
  app_id TEXT NOT NULL,
  day TEXT NOT NULL,
  scope TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  errors_4xx INTEGER NOT NULL DEFAULT 0,
  errors_5xx INTEGER NOT NULL DEFAULT 0,
  rate_limited INTEGER NOT NULL DEFAULT 0,
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(app_id, day, scope)
);

PRAGMA user_version=2;
COMMIT;
