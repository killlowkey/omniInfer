use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

const READER_POOL_SIZE: usize = 4;

pub trait MetadataStore: Clone + Send + Sync {
    fn get(&self, kind: &str, id: &str) -> Result<Value>;
    fn list(&self, kind: &str) -> Result<Vec<Value>>;
    fn put(&self, kind: &str, item: &Value) -> Result<()>;
    fn delete(&self, kind: &str, id: &str) -> Result<bool>;
}

#[derive(Clone)]
pub struct Sqlite {
    writer: Arc<Mutex<Connection>>,
    readers: Arc<Vec<Mutex<Connection>>>,
    reader_idx: Arc<AtomicUsize>,
    counters: Arc<RwLock<HashMap<String, Arc<AtomicU64>>>>,
}

fn is_memory_path(path: &str) -> bool {
    path == ":memory:" || path.starts_with("file::memory:")
}

impl Sqlite {
    pub fn open(path: &str) -> Result<Self> {
        let db = Connection::open(path)?;
        db.busy_timeout(std::time::Duration::from_millis(5000))?;
        db.execute_batch(include_str!("../migrations/001.sql"))?;

        let mut readers = Vec::new();
        if !is_memory_path(path) {
            let mut flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            if path.starts_with("file:") {
                flags |= OpenFlags::SQLITE_OPEN_URI;
            }
            for _ in 0..READER_POOL_SIZE {
                if let Ok(rc) = Connection::open_with_flags(path, flags) {
                    let _ = rc.busy_timeout(std::time::Duration::from_millis(5000));
                    let _ = rc.execute_batch("PRAGMA query_only=ON; PRAGMA cache_size=-8000;");
                    readers.push(Mutex::new(rc));
                }
            }
        }

        Ok(Self {
            writer: Arc::new(Mutex::new(db)),
            readers: Arc::new(readers),
            reader_idx: Arc::new(AtomicUsize::new(0)),
            counters: Arc::new(RwLock::new(HashMap::new())),
        })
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
        let idx = self.reader_idx.fetch_add(1, Ordering::Relaxed) % self.readers.len();
        let db = self.readers[idx]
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

    /// Indexed JSON field lookup (e.g. `find_by_json_eq("devices", "gb_device_id", gid)`).
    pub fn find_by_json_eq(&self, kind: &str, field: &str, value: &str) -> Result<Vec<Value>> {
        ensure!(
            !field.is_empty()
                && field
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_'),
            "invalid json field name"
        );
        let path = format!("$.{field}");
        self.with_read(|db| {
            let mut stmt = db.prepare(
                "SELECT body FROM resources WHERE kind=?1 AND json_extract(body, ?2)=?3 ORDER BY rowid DESC",
            )?;
            let rows = stmt.query_map(params![kind, path, value], |r| r.get::<_, String>(0))?;
            rows.map(|s| Ok(serde_json::from_str(&s?)?)).collect()
        })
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
