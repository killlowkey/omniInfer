use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use std::sync::{Arc, Mutex};

pub trait MetadataStore: Clone + Send + Sync {
    fn get(&self, kind: &str, id: &str) -> Result<Value>;
    fn list(&self, kind: &str) -> Result<Vec<Value>>;
    fn put(&self, kind: &str, item: &Value) -> Result<()>;
    fn delete(&self, kind: &str, id: &str) -> Result<bool>;
}
#[derive(Clone)]
pub struct Sqlite(Arc<Mutex<Connection>>);
impl Sqlite {
    pub fn open(path: &str) -> Result<Self> {
        let db = Connection::open(path)?;
        db.busy_timeout(std::time::Duration::from_millis(5000))?;
        db.execute_batch(include_str!("../migrations/001.sql"))?;
        Ok(Self(Arc::new(Mutex::new(db))))
    }
    pub fn list_limit(&self, kind: &str, limit: usize) -> Result<Vec<Value>> {
        self.with(|db| {
            let mut stmt = db
                .prepare("SELECT body FROM resources WHERE kind=?1 ORDER BY rowid DESC LIMIT ?2")?;
            let rows = stmt.query_map(params![kind, limit as i64], |r| r.get::<_, String>(0))?;
            rows.map(|s| Ok(serde_json::from_str(&s?)?)).collect()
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
    pub fn with<T>(&self, f: impl FnOnce(&mut Connection) -> Result<T>) -> Result<T> {
        let mut db = self
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("storage unavailable"))?;
        f(&mut db)
    }
    pub fn metrics(&self) -> Result<Value> {
        self.with(|db| {
            let mut map = serde_json::Map::new();
            let mut stmt = db.prepare("SELECT kind,value FROM counters")?;
            for pair in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, u64>(1)?)))? {
                let (k, v) = pair?;
                map.insert(k, v.into());
            }
            Ok(Value::Object(map))
        })
    }
    pub fn count(&self, kind: &str) -> Result<()> {
        self.with(|db| {
            db.execute(
                "INSERT INTO counters VALUES (?1,1) ON CONFLICT(kind) DO UPDATE SET value=value+1",
                [kind],
            )?;
            Ok(())
        })
    }
}
impl MetadataStore for Sqlite {
    fn get(&self, kind: &str, id: &str) -> Result<Value> {
        self.with(|db| {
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
        self.with(|db| {
            let mut stmt =
                db.prepare("SELECT body FROM resources WHERE kind=? ORDER BY rowid DESC")?;
            let rows = stmt.query_map([kind], |r| r.get::<_, String>(0))?;
            rows.map(|s| Ok(serde_json::from_str(&s?)?)).collect()
        })
    }
    fn put(&self, kind: &str, item: &Value) -> Result<()> {
        let id = item["id"].as_str().context("id")?;
        self.with(|db|{
 db.execute("INSERT INTO resources(kind,id,body) VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET body=excluded.body",params![kind,id,item.to_string()])?;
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
fn restartable_schema() {
    let db = Sqlite::open(":memory:").unwrap();
    db.with(|c| Ok(c.execute_batch(include_str!("../migrations/001.sql"))?))
        .unwrap();
    db.put("models", &serde_json::json!({"id":"x"})).unwrap();
    assert!(db.get("apps", "x").is_err());
    assert_eq!(db.list("models").unwrap().len(), 1);
    assert!(db.delete("models", "x").unwrap());
    assert!(!db.delete("models", "x").unwrap());
}
