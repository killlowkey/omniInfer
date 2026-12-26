use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

const READER_POOL_SIZE: usize = 8;

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

pub trait MetadataStore: Clone + Send + Sync {
    fn get(&self, kind: &str, id: &str) -> Result<Value>;
    fn list(&self, kind: &str) -> Result<Vec<Value>>;
    fn put(&self, kind: &str, item: &Value) -> Result<()>;
    fn delete(&self, kind: &str, id: &str) -> Result<bool>;
}

/// Structured JSON field predicate for indexed resource queries.
pub enum JsonFilter<'a> {
    /// `json_extract(body, '$.field') = value`
    Eq { field: &'a str, value: &'a str },
    /// OR across multiple field/value pairs (e.g. external_id or stream_external_id).
    OrEq { pairs: &'a [(&'a str, &'a str)] },
}

fn validate_json_field(field: &str) -> Result<()> {
    ensure!(
        !field.is_empty()
            && field
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_'),
        "invalid json field name"
    );
    Ok(())
}

fn validate_json_path(path: &str) -> Result<()> {
    ensure!(
        !path.is_empty()
            && path.len() <= 128
            && path.split('.').all(|seg| {
                !seg.is_empty()
                    && seg
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            }),
        "invalid json path"
    );
    Ok(())
}

fn sqlite_value_to_json(v: rusqlite::types::Value) -> Value {
    use rusqlite::types::Value as SqlValue;
    match v {
        SqlValue::Null => Value::Null,
        SqlValue::Integer(i) => Value::from(i),
        SqlValue::Real(f) => serde_json::Number::from_f64(f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        SqlValue::Text(s) => Value::String(s),
        SqlValue::Blob(b) => Value::Array(b.into_iter().map(Value::from).collect::<Vec<_>>()),
    }
}

fn sql_string(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn build_where(
    kind: &str,
    filters: &[JsonFilter<'_>],
    params: &mut Vec<rusqlite::types::Value>,
) -> Result<String> {
    let mut sql = format!("kind={}", sql_string(kind));
    for filter in filters {
        match filter {
            JsonFilter::Eq { field, value } => {
                validate_json_field(field)?;
                params.push(rusqlite::types::Value::Text((*value).to_owned()));
                sql.push_str(&format!(
                    " AND json_extract(body, '$.{field}')=?{}",
                    params.len()
                ));
            }
            JsonFilter::OrEq { pairs } => {
                if pairs.is_empty() {
                    continue;
                }
                let mut clauses = Vec::with_capacity(pairs.len());
                for (field, value) in *pairs {
                    validate_json_field(field)?;
                    params.push(rusqlite::types::Value::Text((*value).to_owned()));
                    clauses.push(format!(
                        "json_extract(body, '$.{field}')=?{}",
                        params.len()
                    ));
                }
                sql.push_str(" AND (");
                sql.push_str(&clauses.join(" OR "));
                sql.push(')');
            }
        }
    }
    Ok(sql)
}

#[derive(Clone)]
pub struct Sqlite {
    instance_id: u64,
    writer: Arc<Mutex<Connection>>,
    readers: Arc<Vec<Mutex<Connection>>>,
    reader_idx: Arc<AtomicUsize>,
    counters: Arc<RwLock<HashMap<String, Arc<AtomicU64>>>>,
}

fn is_memory_path(path: &str) -> bool {
    path == ":memory:" || path.starts_with("file::memory:")
}

#[derive(Debug, Clone)]
pub struct IdempotencyRecord {
    pub state: String,
    pub request_hash: String,
    pub status: u16,
    pub response_body: String,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AppUsageDelta {
    pub requests: u64,
    pub errors_4xx: u64,
    pub errors_5xx: u64,
    pub rate_limited: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Sqlite {
    pub fn open(path: &str) -> Result<Self> {
        let db = Connection::open(path)?;
        db.busy_timeout(std::time::Duration::from_millis(5000))?;
        let user_version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if user_version < 1 {
            db.execute_batch(include_str!("../migrations/001.sql"))?;
        }
        let user_version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if user_version < 2 {
            db.execute_batch(include_str!("../migrations/002.sql"))?;
        }
        let user_version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if user_version < 3 {
            db.execute_batch(include_str!("../migrations/003.sql"))?;
        }
        // Ensure WAL + relaxed sync for write-heavy pipelines even when the schema already existed.
        let _ = db.execute_batch(
            "PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA temp_store=MEMORY; PRAGMA foreign_keys=ON;",
        );

        let mut readers = Vec::new();
        if !is_memory_path(path) {
            let mut flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            if path.starts_with("file:") {
                flags |= OpenFlags::SQLITE_OPEN_URI;
            }
            for _ in 0..READER_POOL_SIZE {
                if let Ok(rc) = Connection::open_with_flags(path, flags) {
                    let _ = rc.busy_timeout(std::time::Duration::from_millis(5000));
                    let _ = rc.execute_batch(
                        "PRAGMA query_only=ON; PRAGMA cache_size=-16000; PRAGMA temp_store=MEMORY;",
                    );
                    readers.push(Mutex::new(rc));
                }
            }
        }

        Ok(Self {
            instance_id: NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            writer: Arc::new(Mutex::new(db)),
            readers: Arc::new(readers),
            reader_idx: Arc::new(AtomicUsize::new(0)),
            counters: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    /// Unique identity for this open database handle (used by upper-layer query caches).
    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Runs a read-only query on a pooled WAL reader connection when backed by disk,
    /// falling back to the writer connection for in-memory databases.
    pub fn with_read<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        if self.readers.is_empty() {
            let db = self
                .writer
                .lock()
                .map_err(|_| anyhow::anyhow!("storage unavailable"))?;
            return f(&db);
        }
        let len = self.readers.len();
        let start = self.reader_idx.fetch_add(1, Ordering::Relaxed) % len;
        // Prefer an idle reader instead of queueing behind one that is busy with a slow query.
        for offset in 0..len {
            let idx = (start + offset) % len;
            if let Ok(db) = self.readers[idx].try_lock() {
                return f(&db);
            }
        }
        let db = self.readers[start]
            .lock()
            .map_err(|_| anyhow::anyhow!("storage reader unavailable"))?;
        f(&db)
    }

    pub fn with<T>(&self, f: impl FnOnce(&mut Connection) -> Result<T>) -> Result<T> {
        let mut db = self
            .writer
            .lock()
            .map_err(|_| anyhow::anyhow!("storage unavailable"))?;
        f(&mut db)
    }

    pub fn list_limit(&self, kind: &str, limit: usize) -> Result<Vec<Value>> {
        self.with_read(|db| {
            let mut stmt = db
                .prepare("SELECT body FROM resources WHERE kind=?1 ORDER BY rowid DESC LIMIT ?2")?;
            let rows = stmt.query_map(params![kind, limit as i64], |r| r.get::<_, String>(0))?;
            rows.map(|s| Ok(serde_json::from_str(&s?)?)).collect()
        })
    }

    /// Reads up to `limit` latest resource JSON bodies and assembles a JSON array directly
    /// without intermediate `serde_json::Value` parsing and re-serialization.
    pub fn list_limit_raw_json(&self, kind: &str, limit: usize) -> Result<String> {
        self.with_read(|db| {
            let mut stmt = db
                .prepare("SELECT body FROM resources WHERE kind=?1 ORDER BY rowid DESC LIMIT ?2")?;
            let rows = stmt.query_map(params![kind, limit as i64], |r| r.get::<_, String>(0))?;
            let mut items = Vec::new();
            let mut total_bytes = 2usize;
            for raw in rows {
                let s = raw?;
                total_bytes += s.len() + 1;
                items.push(s);
            }
            let mut out = String::with_capacity(total_bytes);
            out.push('[');
            for (idx, s) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(s);
            }
            out.push(']');
            Ok(out)
        })
    }

    /// Reads all resource JSON bodies of `kind` directly as a JSON array without intermediate
    /// `serde_json::Value` parsing and re-serialization.
    pub fn list_raw_json(&self, kind: &str) -> Result<String> {
        self.with_read(|db| {
            let mut stmt =
                db.prepare("SELECT body FROM resources WHERE kind=?1 ORDER BY rowid DESC")?;
            let rows = stmt.query_map(params![kind], |r| r.get::<_, String>(0))?;
            let mut items = Vec::new();
            let mut total_bytes = 2usize;
            for raw in rows {
                let s = raw?;
                total_bytes += s.len() + 1;
                items.push(s);
            }
            let mut out = String::with_capacity(total_bytes);
            out.push('[');
            for (idx, s) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(s);
            }
            out.push(']');
            Ok(out)
        })
    }

    /// Counts all resource kinds in a single indexed GROUP BY scan.
    pub fn count_all_kinds(&self) -> Result<HashMap<String, usize>> {
        self.with_read(|db| {
            let mut stmt = db.prepare("SELECT kind, COUNT(*) FROM resources GROUP BY kind")?;
            let rows = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
            })?;
            let mut map = HashMap::new();
            for row in rows {
                let (k, cnt) = row?;
                map.insert(k, cnt);
            }
            Ok(map)
        })
    }

    /// Queries up to `limit` latest resources matching JSON field filters in a single SQL statement.
    pub fn query_list(
        &self,
        kind: &str,
        filters: &[JsonFilter<'_>],
        limit: usize,
    ) -> Result<Vec<Value>> {
        let mut params = Vec::new();
        let where_sql = build_where(kind, filters, &mut params)?;
        let limit_idx = params.len() + 1;
        params.push(rusqlite::types::Value::Integer(limit as i64));
        let sql = format!(
            "SELECT body FROM resources WHERE {where_sql} ORDER BY rowid DESC LIMIT ?{limit_idx}"
        );
        self.with_read(|db| {
            let mut stmt = db.prepare(&sql)?;
            let rows = stmt.query_map(
                rusqlite::params_from_iter(params.iter()),
                |r| r.get::<_, String>(0),
            )?;
            let mut out = Vec::new();
            for raw in rows {
                out.push(serde_json::from_str(&raw?)?);
            }
            Ok(out)
        })
    }

    /// Projects only selected JSON paths from the newest `limit` rows of `kind` (optionally
    /// filtered by an equality field), avoiding parsing large nested payloads such as images.
    pub fn project_rows(
        &self,
        kind: &str,
        paths: &[&str],
        filter: Option<(&str, &str)>,
        limit: usize,
    ) -> Result<Vec<Vec<Value>>> {
        ensure!(!paths.is_empty(), "at least one projection path is required");
        for p in paths {
            validate_json_path(p)?;
        }
        let mut cols = Vec::with_capacity(paths.len());
        for p in paths {
            cols.push(format!("json_extract(body, '$.{p}')"));
        }
        let mut sql = format!(
            "SELECT {} FROM resources WHERE kind={}",
            cols.join(", "),
            sql_string(kind)
        );
        let mut params: Vec<rusqlite::types::Value> = Vec::new();
        if let Some((field, value)) = filter {
            validate_json_field(field)?;
            params.push(rusqlite::types::Value::Text(value.to_owned()));
            sql.push_str(&format!(" AND json_extract(body, '$.{field}')=?1"));
        }
        let limit_idx = params.len() + 1;
        sql.push_str(&format!(" ORDER BY rowid DESC LIMIT ?{limit_idx}"));
        params.push(rusqlite::types::Value::Integer(limit as i64));
        self.with_read(|db| {
            let mut stmt = db.prepare(&sql)?;
            let col_count = paths.len();
            let rows = stmt.query_map(
                rusqlite::params_from_iter(params.iter()),
                |r| {
                    let mut row = Vec::with_capacity(col_count);
                    for i in 0..col_count {
                        row.push(sqlite_value_to_json(r.get::<_, rusqlite::types::Value>(i)?));
                    }
                    Ok(row)
                },
            )?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
    }

    /// Paginated indexed query with total count, ordered by newest row first.
    pub fn query_page(
        &self,
        kind: &str,
        filters: &[JsonFilter<'_>],
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<Value>, usize)> {
        let mut params = Vec::new();
        let where_sql = build_where(kind, filters, &mut params)?;
        let count_sql = format!("SELECT COUNT(*) FROM resources WHERE {where_sql}");
        let limit_idx = params.len() + 1;
        let offset_idx = params.len() + 2;
        let page_sql = format!(
            "SELECT body FROM resources WHERE {where_sql} ORDER BY rowid DESC LIMIT ?{limit_idx} OFFSET ?{offset_idx}"
        );
        self.with_read(|db| {
            let total: i64 = db.query_row(
                &count_sql,
                rusqlite::params_from_iter(params.iter()),
                |r| r.get(0),
            )?;
            let mut page_params: Vec<rusqlite::types::Value> = params.clone();
            page_params.push(rusqlite::types::Value::Integer(limit as i64));
            page_params.push(rusqlite::types::Value::Integer(offset as i64));
            let mut stmt = db.prepare(&page_sql)?;
            let rows = stmt.query_map(
                rusqlite::params_from_iter(page_params.iter()),
                |r| r.get::<_, String>(0),
            )?;
            let mut out = Vec::new();
            for raw in rows {
                out.push(serde_json::from_str(&raw?)?);
            }
            Ok((out, total.max(0) as usize))
        })
    }

    /// Indexed JSON field lookup (e.g. `find_by_json_eq("devices", "gb_device_id", gid)`).
    pub fn find_by_json_eq(&self, kind: &str, field: &str, value: &str) -> Result<Vec<Value>> {
        validate_json_field(field)?;
        self.with_read(|db| {
            // Interpolate the validated field name as a SQL literal so SQLite can use the
            // partial expression indexes (`json_extract(body, '$.field')`).
            let sql = format!(
                "SELECT body FROM resources WHERE kind={} AND json_extract(body, '$.{field}')=?1 ORDER BY rowid DESC",
                sql_string(kind)
            );
            let mut stmt = db.prepare(&sql)?;
            let rows = stmt.query_map(params![value], |r| r.get::<_, String>(0))?;
            rows.map(|s| Ok(serde_json::from_str(&s?)?)).collect()
        })
    }

    /// Returns which of `ids` exist for `kind` in a single indexed query (chunked to stay
    /// under SQLite's parameter limit).
    pub fn existing_ids(&self, kind: &str, ids: &[String]) -> Result<std::collections::HashSet<String>> {
        use std::collections::HashSet;
        let mut found = HashSet::with_capacity(ids.len());
        for chunk in ids.chunks(400) {
            let placeholders = chunk.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            let sql = format!(
                "SELECT id FROM resources WHERE kind={} AND id IN ({placeholders})",
                sql_string(kind)
            );
            self.with_read(|db| {
                let mut stmt = db.prepare(&sql)?;
                let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter()), |r| {
                    r.get::<_, String>(0)
                })?;
                for row in rows {
                    found.insert(row?);
                }
                Ok(())
            })?;
        }
        Ok(found)
    }

    pub fn count_kind(&self, kind: &str) -> Result<usize> {
        self.with_read(|db| {
            let n: i64 = db.query_row(
                "SELECT count(*) FROM resources WHERE kind=?1",
                [kind],
                |r| r.get(0),
            )?;
            Ok(n.max(0) as usize)
        })
    }

    pub fn prune(&self, kind: &str, keep: usize) -> Result<usize> {
        self.with(|db| {
            let removed = if matches!(kind, "deliveries" | "jobs") {
                db.execute(
                    "DELETE FROM resources WHERE kind=?1 AND COALESCE(json_extract(body,'$.status'),'') != 'pending' AND rowid NOT IN (SELECT rowid FROM resources WHERE kind=?1 ORDER BY rowid DESC LIMIT ?2)",
                    params![kind, keep as i64],
                )?
            } else {
                db.execute(
                    "DELETE FROM resources WHERE kind=?1 AND rowid NOT IN (SELECT rowid FROM resources WHERE kind=?1 ORDER BY rowid DESC LIMIT ?2)",
                    params![kind, keep as i64],
                )?
            };
            Ok(removed)
        })
    }

    pub fn prune_all(&self, keep: usize) -> Result<usize> {
        let mut total = 0usize;
        for kind in ["events", "runs", "jobs", "deliveries"] {
            total += self.prune(kind, keep)?;
        }
        Ok(total)
    }

    pub fn prune_deliveries(&self, keep: usize, protect_failed_since: u64) -> Result<usize> {
        self.with(|db| {
            let removed = db.execute(
                "DELETE FROM resources
                 WHERE kind='deliveries'
                   AND COALESCE(json_extract(body,'$.status'),'') != 'pending'
                   AND NOT (
                     COALESCE(json_extract(body,'$.status'),'') = 'failed'
                     AND COALESCE(json_extract(body,'$.created'), 0) >= ?2
                   )
                   AND rowid NOT IN (
                     SELECT rowid FROM resources WHERE kind='deliveries' ORDER BY rowid DESC LIMIT ?1
                   )",
                params![keep as i64, protect_failed_since as i64],
            )?;
            Ok(removed)
        })
    }

    pub fn count_by_json_eq(&self, kind: &str, field: &str, value: &str) -> Result<usize> {
        validate_json_field(field)?;
        self.with_read(|db| {
            let sql = format!(
                "SELECT count(*) FROM resources WHERE kind={} AND json_extract(body, '$.{field}')=?1",
                sql_string(kind)
            );
            let n: i64 = db.query_row(&sql, params![value], |r| r.get(0))?;
            Ok(n.max(0) as usize)
        })
    }

    pub fn ensure_admin_user(
        &self,
        username: &str,
        salt: &str,
        password_hash: &str,
        created_at: u64,
    ) -> Result<bool> {
        self.with(|db| {
            let count: i64 =
                db.query_row("SELECT count(*) FROM admin_users", [], |r| r.get(0))?;
            if count > 0 {
                return Ok(false);
            }
            db.execute(
                "INSERT INTO admin_users(username, password_salt, password_hash, role, created_at, updated_at)
                 VALUES(?1, ?2, ?3, 'admin', ?4, ?4)",
                params![username, salt, password_hash, created_at as i64],
            )?;
            Ok(true)
        })
    }

    pub fn get_admin_user(&self, username: &str) -> Result<Option<(String, String, String)>> {
        self.with_read(|db| {
            let row = db
                .query_row(
                    "SELECT password_salt, password_hash, role FROM admin_users WHERE username=?1",
                    [username],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                        ))
                    },
                )
                .optional()?;
            Ok(row)
        })
    }

    pub fn update_admin_password(
        &self,
        username: &str,
        salt: &str,
        password_hash: &str,
        updated_at: u64,
    ) -> Result<()> {
        self.with(|db| {
            let affected = db.execute(
                "UPDATE admin_users SET password_salt=?2, password_hash=?3, updated_at=?4 WHERE username=?1",
                params![username, salt, password_hash, updated_at as i64],
            )?;
            ensure!(affected > 0, "admin user not found");
            Ok(())
        })
    }

    pub fn create_session(
        &self,
        token_hash: &str,
        username: &str,
        created_at: u64,
        expires_at: u64,
    ) -> Result<()> {
        self.with(|db| {
            db.execute(
                "INSERT INTO admin_sessions(token_hash, username, created_at, expires_at)
                 VALUES(?1, ?2, ?3, ?4)",
                params![token_hash, username, created_at as i64, expires_at as i64],
            )?;
            Ok(())
        })
    }

    pub fn get_session(&self, token_hash: &str, now_ts: u64) -> Result<Option<String>> {
        self.with_read(|db| {
            let row = db
                .query_row(
                    "SELECT username FROM admin_sessions WHERE token_hash=?1 AND expires_at > ?2",
                    params![token_hash, now_ts as i64],
                    |r| r.get::<_, String>(0),
                )
                .optional()?;
            Ok(row)
        })
    }

    pub fn delete_session(&self, token_hash: &str) -> Result<()> {
        self.with(|db| {
            db.execute(
                "DELETE FROM admin_sessions WHERE token_hash=?1",
                [token_hash],
            )?;
            Ok(())
        })
    }

    pub fn delete_user_sessions(
        &self,
        username: &str,
        except_token_hash: Option<&str>,
    ) -> Result<()> {
        self.with(|db| {
            if let Some(keep) = except_token_hash {
                db.execute(
                    "DELETE FROM admin_sessions WHERE username=?1 AND token_hash != ?2",
                    params![username, keep],
                )?;
            } else {
                db.execute("DELETE FROM admin_sessions WHERE username=?1", [username])?;
            }
            Ok(())
        })
    }

    pub fn prune_sessions(&self, now_ts: u64) -> Result<usize> {
        self.with(|db| {
            Ok(db.execute(
                "DELETE FROM admin_sessions WHERE expires_at <= ?1",
                [now_ts as i64],
            )?)
        })
    }

    pub fn idempotency_begin(
        &self,
        principal_id: &str,
        route_key: &str,
        idem_key: &str,
        request_hash: &str,
        now_ts: u64,
        expires_at: u64,
    ) -> Result<Option<IdempotencyRecord>> {
        self.with(|db| {
            let tx = db.transaction()?;
            tx.execute(
                "DELETE FROM idempotency_keys WHERE principal_id=?1 AND route_key=?2 AND idem_key=?3 AND expires_at <= ?4",
                params![principal_id, route_key, idem_key, now_ts as i64],
            )?;
            let existing = tx
                .query_row(
                    "SELECT state, request_hash, status, response_body FROM idempotency_keys
                     WHERE principal_id=?1 AND route_key=?2 AND idem_key=?3",
                    params![principal_id, route_key, idem_key],
                    |r| {
                        Ok(IdempotencyRecord {
                            state: r.get(0)?,
                            request_hash: r.get(1)?,
                            status: r.get::<_, i64>(2)?.clamp(100, 599) as u16,
                            response_body: r.get(3)?,
                        })
                    },
                )
                .optional()?;
            if let Some(rec) = existing {
                tx.commit()?;
                return Ok(Some(rec));
            }
            tx.execute(
                "INSERT INTO idempotency_keys(principal_id, route_key, idem_key, request_hash, status, response_body, state, created_at, expires_at)
                 VALUES(?1, ?2, ?3, ?4, 0, '', 'in_progress', ?5, ?6)",
                params![
                    principal_id,
                    route_key,
                    idem_key,
                    request_hash,
                    now_ts as i64,
                    expires_at as i64
                ],
            )?;
            tx.commit()?;
            Ok(None)
        })
    }

    pub fn idempotency_complete(
        &self,
        principal_id: &str,
        route_key: &str,
        idem_key: &str,
        status: u16,
        response_body: &str,
    ) -> Result<()> {
        self.with(|db| {
            db.execute(
                "UPDATE idempotency_keys SET status=?4, response_body=?5, state='completed'
                 WHERE principal_id=?1 AND route_key=?2 AND idem_key=?3",
                params![
                    principal_id,
                    route_key,
                    idem_key,
                    i64::from(status),
                    response_body
                ],
            )?;
            Ok(())
        })
    }

    pub fn idempotency_abort(
        &self,
        principal_id: &str,
        route_key: &str,
        idem_key: &str,
    ) -> Result<()> {
        self.with(|db| {
            db.execute(
                "DELETE FROM idempotency_keys WHERE principal_id=?1 AND route_key=?2 AND idem_key=?3 AND state='in_progress'",
                params![principal_id, route_key, idem_key],
            )?;
            Ok(())
        })
    }

    pub fn prune_idempotency_keys(&self, now_ts: u64) -> Result<usize> {
        self.with(|db| {
            Ok(db.execute(
                "DELETE FROM idempotency_keys WHERE expires_at <= ?1",
                [now_ts as i64],
            )?)
        })
    }

    pub fn record_app_usage(
        &self,
        app_id: &str,
        day: &str,
        scope: &str,
        delta: AppUsageDelta,
    ) -> Result<()> {
        self.with(|db| {
            db.execute(
                "INSERT INTO app_usage_daily(app_id, day, scope, requests, errors_4xx, errors_5xx, rate_limited, input_tokens, output_tokens)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(app_id, day, scope) DO UPDATE SET
                   requests = requests + excluded.requests,
                   errors_4xx = errors_4xx + excluded.errors_4xx,
                   errors_5xx = errors_5xx + excluded.errors_5xx,
                   rate_limited = rate_limited + excluded.rate_limited,
                   input_tokens = input_tokens + excluded.input_tokens,
                   output_tokens = output_tokens + excluded.output_tokens",
                params![
                    app_id,
                    day,
                    scope,
                    delta.requests as i64,
                    delta.errors_4xx as i64,
                    delta.errors_5xx as i64,
                    delta.rate_limited as i64,
                    delta.input_tokens as i64,
                    delta.output_tokens as i64,
                ],
            )?;
            Ok(())
        })
    }

    pub fn query_app_usage(&self, app_id: &str, max_rows: usize) -> Result<Vec<Value>> {
        self.with_read(|db| {
            let mut stmt = db.prepare(
                "SELECT day, scope, requests, errors_4xx, errors_5xx, rate_limited, input_tokens, output_tokens
                 FROM app_usage_daily
                 WHERE app_id=?1
                 ORDER BY day DESC, scope ASC
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![app_id, max_rows as i64], |r| {
                Ok(serde_json::json!({
                    "day": r.get::<_, String>(0)?,
                    "scope": r.get::<_, String>(1)?,
                    "requests": r.get::<_, u64>(2)?,
                    "errors_4xx": r.get::<_, u64>(3)?,
                    "errors_5xx": r.get::<_, u64>(4)?,
                    "rate_limited": r.get::<_, u64>(5)?,
                    "input_tokens": r.get::<_, u64>(6)?,
                    "output_tokens": r.get::<_, u64>(7)?,
                }))
            })?;
            rows.collect::<std::result::Result<Vec<_>, _>>()
                .map_err(anyhow::Error::from)
        })
    }

    pub fn query_all_app_usage_totals(&self) -> Result<Vec<(String, u64, u64)>> {
        self.with_read(|db| {
            let mut stmt = db.prepare(
                "SELECT app_id, COALESCE(SUM(requests), 0), COALESCE(SUM(rate_limited), 0)
                 FROM app_usage_daily
                 GROUP BY app_id
                 ORDER BY app_id ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, u64>(1)?,
                    r.get::<_, u64>(2)?,
                ))
            })?;
            rows.collect::<std::result::Result<Vec<_>, _>>()
                .map_err(anyhow::Error::from)
        })
    }

    /// Lock-free atomic counter increment (flushed periodically to SQLite by background task).
    pub fn count(&self, kind: &str) -> Result<()> {
        self.count_by(kind, 1)
    }

    /// Lock-free atomic counter increment by an arbitrary delta (for tokens, latencies, etc.).
    pub fn count_by(&self, kind: &str, delta: u64) -> Result<()> {
        if delta == 0 {
            return Ok(());
        }
        if let Ok(guard) = self.counters.read()
            && let Some(atom) = guard.get(kind)
        {
            atom.fetch_add(delta, Ordering::Relaxed);
            return Ok(());
        }
        let mut guard = self
            .counters
            .write()
            .map_err(|_| anyhow::anyhow!("counter map poisoned"))?;
        guard
            .entry(kind.to_owned())
            .or_insert_with(|| Arc::new(AtomicU64::new(0)))
            .fetch_add(delta, Ordering::Relaxed);
        Ok(())
    }

    /// Atomically drains pending in-memory counters into SQLite in a single transaction.
    pub fn flush_counters(&self) -> Result<()> {
        let deltas: Vec<(String, u64)> = {
            let guard = self
                .counters
                .read()
                .map_err(|_| anyhow::anyhow!("counter map poisoned"))?;
            guard
                .iter()
                .filter_map(|(k, atom)| {
                    let v = atom.swap(0, Ordering::AcqRel);
                    (v > 0).then(|| (k.clone(), v))
                })
                .collect()
        };
        if deltas.is_empty() {
            return Ok(());
        }
        let write_res = self.with(|db| {
            let tx = db.transaction()?;
            {
                let mut stmt = tx.prepare(
                    "INSERT INTO counters(kind, value) VALUES (?1, ?2) ON CONFLICT(kind) DO UPDATE SET value = value + excluded.value",
                )?;
                for (k, v) in &deltas {
                    stmt.execute(params![k, *v as i64])?;
                }
            }
            tx.commit()?;
            Ok(())
        });
        if write_res.is_err()
            && let Ok(guard) = self.counters.read()
        {
            for (k, v) in deltas {
                if let Some(atom) = guard.get(&k) {
                    atom.fetch_add(v, Ordering::Relaxed);
                }
            }
        }
        write_res
    }

    pub fn metrics(&self) -> Result<Value> {
        let mut map = self.with_read(|db| {
            let mut m = HashMap::<String, u64>::new();
            let mut stmt = db.prepare("SELECT kind,value FROM counters")?;
            for pair in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, u64>(1)?)))? {
                let (k, v) = pair?;
                m.insert(k, v);
            }
            Ok(m)
        })?;
        if let Ok(guard) = self.counters.read() {
            for (k, atom) in guard.iter() {
                let pending = atom.load(Ordering::Relaxed);
                if pending > 0 {
                    let entry = map.entry(k.clone()).or_insert(0);
                    *entry = entry.saturating_add(pending);
                }
            }
        }
        let obj: serde_json::Map<String, Value> =
            map.into_iter().map(|(k, v)| (k, Value::from(v))).collect();
        Ok(Value::Object(obj))
    }
}

impl MetadataStore for Sqlite {
    fn get(&self, kind: &str, id: &str) -> Result<Value> {
        self.with_read(|db| {
            let raw = db
                .query_row(
                    "SELECT body FROM resources WHERE kind=? AND id=?",
                    [kind, id],
                    |r| r.get::<_, String>(0),
                )
                .optional()?
                .with_context(|| format!("{kind}/{id} not found"))?;
            Ok(serde_json::from_str(&raw)?)
        })
    }

    fn list(&self, kind: &str) -> Result<Vec<Value>> {
        self.with_read(|db| {
            let mut stmt =
                db.prepare("SELECT body FROM resources WHERE kind=? ORDER BY rowid DESC")?;
            let rows = stmt.query_map([kind], |r| r.get::<_, String>(0))?;
            rows.map(|s| Ok(serde_json::from_str(&s?)?)).collect()
        })
    }

    fn put(&self, kind: &str, item: &Value) -> Result<()> {
        let id = item["id"].as_str().context("id")?;
        self.with(|db| {
            db.execute(
                "INSERT INTO resources(kind,id,body) VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET body=excluded.body",
                params![kind, id, item.to_string()],
            )?;
            Ok(())
        })
    }

    fn delete(&self, kind: &str, id: &str) -> Result<bool> {
        self.with(|db| {
            let affected = db.execute("DELETE FROM resources WHERE kind=? AND id=?", [kind, id])?;
            Ok(affected > 0)
        })
    }
}

#[test]
fn restartable_schema_counters_and_json_index() {
    let db = Sqlite::open(":memory:").unwrap();
    db.with(|c| Ok(c.execute_batch(include_str!("../migrations/001.sql"))?))
        .unwrap();
    db.put("models", &serde_json::json!({"id":"x"})).unwrap();
    assert!(db.get("apps", "x").is_err());
    assert_eq!(db.list("models").unwrap().len(), 1);
    assert!(db.delete("models", "x").unwrap());
    assert!(!db.delete("models", "x").unwrap());

    db.count("requests").unwrap();
    db.count("requests").unwrap();
    assert_eq!(db.metrics().unwrap()["requests"], 2);
    db.flush_counters().unwrap();
    assert_eq!(db.metrics().unwrap()["requests"], 2);
    db.count("requests").unwrap();
    assert_eq!(db.metrics().unwrap()["requests"], 3);

    db.put(
        "devices",
        &serde_json::json!({"id":"gb-1","protocol":"gb28181","gb_device_id":"34020000001320000001"}),
    )
    .unwrap();
    let found = db
        .find_by_json_eq("devices", "gb_device_id", "34020000001320000001")
        .unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0]["id"], "gb-1");

    // Indexed multi-filter query, pagination, projection, and batch existence check.
    for i in 0..5 {
        db.put(
            "alerts",
            &serde_json::json!({"id":format!("a{i}"),"status":if i % 2 == 0 {"pending"} else {"confirmed"},"nested":{"score":i}}),
        )
        .unwrap();
    }
    let pending = db
        .query_list(
            "alerts",
            &[JsonFilter::Eq {
                field: "status",
                value: "pending",
            }],
            10,
        )
        .unwrap();
    assert_eq!(pending.len(), 3);
    let (page, total) = db
        .query_page(
            "alerts",
            &[JsonFilter::Eq {
                field: "status",
                value: "pending",
            }],
            2,
            1,
        )
        .unwrap();
    assert_eq!(total, 3);
    assert_eq!(page.len(), 2);
    assert_eq!(page[0]["id"], "a2");
    let projected = db
        .project_rows("alerts", &["status", "nested.score"], None, 10)
        .unwrap();
    assert_eq!(projected.len(), 5);
    assert_eq!(projected[0][1], 4);
    let existing = db
        .existing_ids("alerts", &["a0".into(), "missing".into()])
        .unwrap();
    assert!(existing.contains("a0"));
    assert!(!existing.contains("missing"));

    let raw_limited = db.list_limit_raw_json("alerts", 2).unwrap();
    let parsed_limited: Vec<Value> = serde_json::from_str(&raw_limited).unwrap();
    assert_eq!(parsed_limited.len(), 2);
    assert_eq!(parsed_limited[0]["id"], "a4");
    assert_eq!(parsed_limited[1]["id"], "a3");
    let raw_all = db.list_raw_json("alerts").unwrap();
    let parsed_all: Vec<Value> = serde_json::from_str(&raw_all).unwrap();
    assert_eq!(parsed_all.len(), 5);
    let counts = db.count_all_kinds().unwrap();
    assert_eq!(counts.get("alerts").copied(), Some(5));
    assert_eq!(counts.get("devices").copied(), Some(1));
}

#[test]
fn wal_reader_pool_reads_concurrently_on_file_db() {
    let dir = std::env::temp_dir().join(format!(
        "omni-storage-wal-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test.sqlite");
    let db = Sqlite::open(path.to_str().unwrap()).unwrap();
    assert_eq!(db.readers.len(), READER_POOL_SIZE);
    db.put("models", &serde_json::json!({"id":"m1","name":"demo"}))
        .unwrap();
    for _ in 0..8 {
        assert_eq!(db.get("models", "m1").unwrap()["name"], "demo");
    }
    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v2_migration_sessions_idempotency_and_usage() {
    let db = Sqlite::open(":memory:").unwrap();
    assert!(
        db.ensure_admin_user("admin", "salt1", "hash1", 100)
            .unwrap()
    );
    assert!(
        !db.ensure_admin_user("admin", "salt2", "hash2", 200)
            .unwrap()
    );
    let (salt, hash, role) = db.get_admin_user("admin").unwrap().unwrap();
    assert_eq!(
        (salt.as_str(), hash.as_str(), role.as_str()),
        ("salt1", "hash1", "admin")
    );

    db.create_session("tokhash", "admin", 100, 500).unwrap();
    assert_eq!(
        db.get_session("tokhash", 200).unwrap().as_deref(),
        Some("admin")
    );
    assert_eq!(db.get_session("tokhash", 500).unwrap(), None);
    assert_eq!(db.prune_sessions(500).unwrap(), 1);

    assert!(
        db.idempotency_begin("app1", "POST:/open/v1/jobs", "k1", "h1", 100, 500)
            .unwrap()
            .is_none()
    );
    let inflight = db
        .idempotency_begin("app1", "POST:/open/v1/jobs", "k1", "h1", 101, 500)
        .unwrap()
        .unwrap();
    assert_eq!(inflight.state, "in_progress");
    db.idempotency_complete("app1", "POST:/open/v1/jobs", "k1", 200, "{\"ok\":true}")
        .unwrap();
    let done = db
        .idempotency_begin("app1", "POST:/open/v1/jobs", "k1", "h1", 102, 500)
        .unwrap()
        .unwrap();
    assert_eq!(done.state, "completed");
    assert_eq!(done.status, 200);
    assert_eq!(done.response_body, "{\"ok\":true}");

    db.record_app_usage(
        "app1",
        "2026-12-25",
        "alerts:read",
        AppUsageDelta {
            requests: 3,
            rate_limited: 1,
            ..Default::default()
        },
    )
    .unwrap();
    db.record_app_usage(
        "app1",
        "2026-12-25",
        "alerts:read",
        AppUsageDelta {
            requests: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let rows = db.query_app_usage("app1", 10).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["requests"], 5);
    assert_eq!(rows[0]["rate_limited"], 1);
    let totals = db.query_all_app_usage_totals().unwrap();
    assert_eq!(totals, vec![("app1".to_owned(), 5, 1)]);
}
