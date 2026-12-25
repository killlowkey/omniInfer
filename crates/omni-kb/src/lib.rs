use anyhow::{Result, bail, ensure};
use omni_storage::Sqlite;
use rusqlite::{params, types::ValueRef};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Process-wide index generation bumped on every write so cached decoded vectors stay fresh.
static KB_INDEX_GEN: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
struct CachedVector {
    id: i64,
    values: Vec<f32>,
    norm: f32,
}

type VectorCacheKey = (u64, String);
type VectorCacheMap = std::collections::HashMap<VectorCacheKey, (u64, Arc<Vec<CachedVector>>)>;

fn vector_cache() -> &'static Mutex<VectorCacheMap> {
    static CACHE: OnceLock<Mutex<VectorCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(VectorCacheMap::new()))
}

fn bump_index_gen() {
    KB_INDEX_GEN.fetch_add(1, Ordering::Release);
}

pub trait Chunker {
    fn split(&self, text: &str) -> Result<Vec<String>>;
}
pub struct Paragraphs {
    pub size: usize,
    pub overlap: usize,
}
impl Chunker for Paragraphs {
    fn split(&self, text: &str) -> Result<Vec<String>> {
        ensure!(
            (8..=8192).contains(&self.size) && self.overlap < self.size / 2,
            "invalid chunk size/overlap"
        );
        let chars: Vec<_> = text.trim().chars().collect();
        let mut out = vec![];
        let mut start = 0;
        while start < chars.len() {
            let mut end = (start + self.size).min(chars.len());
            if end < chars.len() {
                for boundary in ["\n", "。！？.!?", " "] {
                    if let Some(i) = (start + self.size / 2..end)
                        .rev()
                        .find(|&i| boundary.contains(chars[i]))
                    {
                        end = i + 1;
                        break;
                    }
                }
            }
            out.push(chars[start..end].iter().collect());
            if end == chars.len() {
                break;
            }
            start = end - self.overlap;
            ensure!(out.len() < 4096, "too many chunks");
        }
        ensure!(!out.is_empty(), "empty document");
        Ok(out)
    }
}

// Keep words and adjacent CJK pairs so FTS5 can match Chinese without a system tokenizer.
fn terms(input: &str) -> Vec<String> {
    let mut out = vec![];
    let mut word = String::new();
    let mut prev = None;
    for c in input.to_lowercase().chars().chain([' ']) {
        if c.is_ascii_alphanumeric() {
            word.push(c);
            prev = None;
            continue;
        }
        if !word.is_empty() {
            out.push(std::mem::take(&mut word))
        }
        if c.is_alphanumeric() {
            if let Some(p) = prev {
                out.push(format!("{p}{c}"))
            }
            out.push(c.to_string());
            prev = Some(c);
        } else {
            prev = None
        }
    }
    out
}

pub fn local_vector(s: &str) -> Vec<f32> {
    let mut v = vec![0f32; 512];
    for token in terms(s) {
        let idx = token
            .bytes()
            .fold(2166136261u32, |a, b| (a ^ b as u32).wrapping_mul(16777619));
        v[idx as usize % 512] += 1.;
    }
    v
}

fn encode_vector_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn decode_vector_value(val: ValueRef<'_>) -> Result<Vec<f32>> {
    match val {
        ValueRef::Blob(bytes) => {
            ensure!(bytes.len() % 4 == 0, "corrupt binary vector");
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        ValueRef::Text(bytes) => {
            let s = std::str::from_utf8(bytes)?;
            Ok(serde_json::from_str::<Vec<f32>>(s)?)
        }
        _ => bail!("invalid vector column type"),
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(f32::EPSILON)
}

pub trait VectorStore {
    fn add(
        &self,
        kb: &str,
        doc: &str,
        title: &str,
        chunks: &[String],
        vectors: &[Vec<f32>],
    ) -> Result<()>;
    fn search(&self, kb: &str, query: &str, vector: &[f32], limit: usize) -> Result<Vec<Value>>;
    fn chunks(&self, kb: &str) -> Result<Vec<Value>>;
    fn documents(&self, kb: &str) -> Result<Vec<Value>>;
    fn delete_document(&self, kb: &str, doc: &str) -> Result<usize>;
}

pub struct SqliteHybridVectorStore(pub Sqlite);

fn item(r: &rusqlite::Row<'_>) -> rusqlite::Result<Value> {
    Ok(json!({
        "id": r.get::<_, i64>(0)?,
        "document": r.get::<_, String>(1)?,
        "title": r.get::<_, String>(2)?,
        "index": r.get::<_, usize>(3)?,
        "content": r.get::<_, String>(4)?,
    }))
}

impl VectorStore for SqliteHybridVectorStore {
    fn add(
        &self,
        kb: &str,
        doc: &str,
        title: &str,
        chunks: &[String],
        vectors: &[Vec<f32>],
    ) -> Result<()> {
        ensure!(
            chunks.len() == vectors.len()
                && !chunks.is_empty()
                && vectors
                    .iter()
                    .all(|v| !v.is_empty() && v.len() == vectors[0].len()),
            "invalid embeddings"
        );
        // Pre-encode blobs and FTS terms before acquiring the writer lock.
        let prepared: Vec<(usize, &str, Vec<u8>, String)> = chunks
            .iter()
            .zip(vectors)
            .enumerate()
            .map(|(i, (chunk, vector))| {
                (
                    i,
                    chunk.as_str(),
                    encode_vector_blob(vector),
                    terms(&format!("{title} {chunk}")).join(" "),
                )
            })
            .collect();

        self.0.with(|db| {
            let tx = db.transaction()?;
            ensure!(
                kb == "__alerts__"
                    || tx.query_row(
                        "SELECT count(*) FROM resources WHERE kind='knowledge-bases' AND id=?",
                        [kb],
                        |r| r.get::<_, usize>(0)
                    )? == 1,
                "missing knowledge base"
            );
            // Upsert per (kb, document) so re-indexing never leaves duplicate chunks behind.
            {
                let old_ids: Vec<i64> = {
                    let mut stmt =
                        tx.prepare("SELECT id FROM kb_chunks WHERE kb=? AND document=?")?;
                    let rows = stmt.query_map(params![kb, doc], |r| r.get::<_, i64>(0))?;
                    rows.collect::<rusqlite::Result<Vec<_>>>()?
                };
                for id in &old_ids {
                    tx.execute("DELETE FROM kb_fts WHERE rowid=?", [id])?;
                }
                tx.execute(
                    "DELETE FROM kb_chunks WHERE kb=? AND document=?",
                    params![kb, doc],
                )?;
                let mut ins_chunk = tx.prepare(
                    "INSERT INTO kb_chunks(kb,document,title,ordinal,content,vector) VALUES(?,?,?,?,?,?)",
                )?;
                let mut ins_fts = tx.prepare("INSERT INTO kb_fts(rowid,terms) VALUES(?,?)")?;
                for (i, chunk, blob, fts_terms) in &prepared {
                    ins_chunk.execute(params![kb, doc, title, *i, *chunk, blob.as_slice()])?;
                    ins_fts.execute(params![tx.last_insert_rowid(), fts_terms])?;
                }
            }
            tx.commit()?;
            bump_index_gen();
            Ok(())
        })
    }

    fn chunks(&self, kb: &str) -> Result<Vec<Value>> {
        self.0.with_read(|db| {
            let mut stmt = db.prepare(
                "SELECT id,document,title,ordinal,content FROM kb_chunks WHERE kb=? ORDER BY id",
            )?;
            Ok(stmt
                .query_map([kb], item)?
                .collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    fn documents(&self, kb: &str) -> Result<Vec<Value>> {
        self.0.with_read(|db| {
            // Aggregate chunk counts and character totals in SQL, then fetch only the 120-char
            // preview of each document's first chunk (never load every chunk body).
            let mut stmt = db.prepare(
                "SELECT document, COUNT(*), SUM(length(CAST(content AS BLOB))), MIN(id) FROM kb_chunks WHERE kb=? GROUP BY document ORDER BY MIN(id) ASC",
            )?;
            let mut order = Vec::<String>::new();
            let mut stats =
                std::collections::HashMap::<String, (usize, usize, i64)>::new();
            for row in stmt.query_map([kb], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })? {
                let (doc, chunks, chars, first_id) = row?;
                order.push(doc.clone());
                stats.insert(
                    doc,
                    (chunks.max(0) as usize, chars.max(0) as usize, first_id),
                );
            }
            if order.is_empty() {
                return Ok(vec![]);
            }
            let first_ids: Vec<i64> = order
                .iter()
                .filter_map(|doc| stats.get(doc).map(|(_, _, id)| *id))
                .collect();
            let placeholders = first_ids
                .iter()
                .map(|_| "?")
                .collect::<Vec<_>>()
                .join(",");
            let sql = format!(
                "SELECT id, title, substr(content, 1, 120) FROM kb_chunks WHERE id IN ({placeholders})"
            );
            let mut preview_stmt = db.prepare(&sql)?;
            let mut previews = std::collections::HashMap::<i64, (String, String)>::new();
            for row in preview_stmt.query_map(rusqlite::params_from_iter(first_ids.iter()), |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })? {
                let (id, title, preview) = row?;
                previews.insert(id, (title, preview));
            }
            order.reverse();
            Ok(order
                .into_iter()
                .filter_map(|doc| {
                    let (chunks, chars, first_id) = stats.remove(&doc)?;
                    let (title, preview) = previews.remove(&first_id)?;
                    Some(json!({
                        "id": doc,
                        "title": title,
                        "chunks": chunks,
                        "chars": chars,
                        "preview": preview,
                    }))
                })
                .collect())
        })
    }

    fn delete_document(&self, kb: &str, doc: &str) -> Result<usize> {
        self.0.with(|db| {
            let tx = db.transaction()?;
            // Explicitly purge FTS rows as well (legacy databases may lack the delete trigger).
            let ids: Vec<i64> = {
                let mut stmt = tx.prepare("SELECT id FROM kb_chunks WHERE kb=? AND document=?")?;
                let rows = stmt.query_map(params![kb, doc], |r| r.get::<_, i64>(0))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            for id in &ids {
                tx.execute("DELETE FROM kb_fts WHERE rowid=?", [id])?;
            }
            let removed = tx.execute(
                "DELETE FROM kb_chunks WHERE kb=? AND document=?",
                params![kb, doc],
            )?;
            tx.commit()?;
            bump_index_gen();
            Ok(removed)
        })
    }

    fn search(&self, kb: &str, query: &str, vector: &[f32], limit: usize) -> Result<Vec<Value>> {
        let expr = terms(query)
            .into_iter()
            .take(128)
            .map(|t| format!("\"{t}\""))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
            .join(" OR ");

        // Phase 1: fast read-only scan using pooled WAL reader, then immediately release the DB lock.
        // Only fetch vector rows when a query vector is supplied; otherwise FTS alone answers.
        let has_query_vector = vector.iter().any(|v| *v != 0.0);
        let cache_gen = KB_INDEX_GEN.load(Ordering::Acquire);
        let cache_key = (self.0.instance_id(), kb.to_owned());
        let mut cached_vectors: Option<Arc<Vec<CachedVector>>> = None;
        if has_query_vector
            && let Ok(cache) = vector_cache().lock()
            && let Some((cached_gen, list)) = cache.get(&cache_key)
            && *cached_gen == cache_gen
        {
            cached_vectors = Some(list.clone());
        }
        let (fts_ids, raw_vectors) = self.0.with_read(|db| {
            let mut fts_ids = Vec::<i64>::new();
            if !expr.is_empty() {
                let mut stmt = db.prepare(
                    "SELECT c.id FROM kb_fts JOIN kb_chunks c ON c.id=kb_fts.rowid WHERE kb_fts MATCH ? AND c.kb=? ORDER BY bm25(kb_fts) LIMIT 100",
                )?;
                for r in stmt.query_map([&expr, kb], |r| r.get::<_, i64>(0))? {
                    fts_ids.push(r?);
                }
            }
            let mut vecs = Vec::<(i64, Vec<f32>)>::new();
            if has_query_vector && cached_vectors.is_none() {
                let mut stmt = db.prepare("SELECT id, vector FROM kb_chunks WHERE kb=?")?;
                let mut rows = stmt.query([kb])?;
                while let Some(row) = rows.next()? {
                    let id: i64 = row.get(0)?;
                    let v = decode_vector_value(row.get_ref(1)?)?;
                    vecs.push((id, v));
                }
            }
            Ok((fts_ids, vecs))
        })?;

        // Phase 2: pure CPU cosine similarity + RRF fusion completely outside any database lock.
        let mut ranks = BTreeMap::<i64, f64>::new();
        let mut fts_set = BTreeSet::<i64>::new();
        for (i, id) in fts_ids.into_iter().enumerate() {
            fts_set.insert(id);
            ranks.insert(id, 1. / (61. + i as f64));
        }
        let mut cos_map = BTreeMap::<i64, f32>::new();
        if has_query_vector {
            let q_norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cached: Arc<Vec<CachedVector>> = if let Some(existing) = cached_vectors.clone() {
                existing
            } else {
                // Decode + precompute L2 norms once and cache per (db instance, kb, index generation).
                let list: Vec<CachedVector> = raw_vectors
                    .iter()
                    .map(|(id, v)| CachedVector {
                        id: *id,
                        norm: v.iter().map(|x| x * x).sum::<f32>().sqrt(),
                        values: v.clone(),
                    })
                    .collect();
                let shared = Arc::new(list);
                if let Ok(mut cache) = vector_cache().lock() {
                    if cache.len() > 32 {
                        cache.retain(|k, _| k.0 == self.0.instance_id());
                    }
                    cache.insert(cache_key, (cache_gen, shared.clone()));
                }
                shared
            };
            let mut sims = Vec::with_capacity(cached.len());
            for item in cached.iter() {
                ensure!(vector.len() == item.values.len(), "embedding dimensions changed");
                // Vectors are sparse frequency histograms: skip full cosine when dot product is zero.
                let dot: f32 = vector.iter().zip(item.values.iter()).map(|(a, b)| a * b).sum();
                if dot <= 0.0 {
                    continue;
                }
                let sim = dot / (q_norm * item.norm).max(f32::EPSILON);
                if sim > 0. {
                    cos_map.insert(item.id, sim);
                    if fts_set.contains(&item.id) || sim >= 0.05 {
                        sims.push((item.id, sim));
                    }
                }
            }
            sims.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (i, (id, _)) in sims.into_iter().take(100).enumerate() {
                *ranks.entry(id).or_default() += 1. / (61. + i as f64);
            }
        }
        let mut hits: Vec<_> = ranks.into_iter().collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1));
        hits.truncate(limit.min(50));
        if hits.is_empty() {
            return Ok(vec![]);
        }

        // Phase 3: fetch only the top-K chunk bodies in one IN query via pooled reader.
        let ids: Vec<i64> = hits.iter().map(|(id, _)| *id).collect();
        let placeholders = ids
            .iter()
            .map(|_| "?")
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT id,document,title,ordinal,content FROM kb_chunks WHERE id IN ({placeholders})"
        );
        self.0.with_read(|db| {
            let mut stmt = db.prepare(&sql)?;
            let mut by_id = BTreeMap::<i64, Value>::new();
            let rows = stmt.query_map(rusqlite::params_from_iter(ids.iter()), item)?;
            for row in rows {
                let hit = row?;
                if let Some(id) = hit["id"].as_i64() {
                    by_id.insert(id, hit);
                }
            }
            Ok(hits
                .into_iter()
                .filter_map(|(id, score)| {
                    let mut hit = by_id.remove(&id)?;
                    hit["score"] = json!(score);
                    hit["cosine"] = json!(cos_map.get(&id).copied().unwrap_or(0.0));
                    hit["fts_matched"] = json!(fts_set.contains(&id));
                    Some(hit)
                })
                .collect())
        })
    }
}

#[test]
fn mixed_retrieval_and_isolation() {
    use omni_storage::MetadataStore;
    let store = SqliteHybridVectorStore(Sqlite::open(":memory:").unwrap());
    let chunks = Paragraphs {
        size: 9,
        overlap: 2,
    }
    .split("发现烟火立即通知值班人员。再去安全地点等待")
    .unwrap();
    assert!(chunks.len() > 1);
    assert!(
        chunks[1].starts_with(
            &chunks[0]
                .chars()
                .skip(chunks[0].chars().count() - 2)
                .collect::<String>()
        )
    );
    for id in ["a", "b"] {
        store.0.put("knowledge-bases", &json!({"id":id})).unwrap();
        store
            .add(
                id,
                id,
                "SOP",
                &chunks,
                &chunks.iter().map(|c| local_vector(c)).collect::<Vec<_>>(),
            )
            .unwrap();
    }
    let results = store.search("a", "烟火", &local_vector("烟火"), 3).unwrap();
    assert_eq!(results[0]["document"], "a");
    assert!(results[0]["score"].as_f64().unwrap() > 0.03);
    assert_eq!(store.documents("a").unwrap().len(), 1);
    assert!(store.delete_document("a", "a").unwrap() > 0);
    assert!(store.chunks("a").unwrap().is_empty());
    assert!(store.documents("a").unwrap().is_empty());
    store.0.delete("knowledge-bases", "a").unwrap();
    assert!(!store.chunks("b").unwrap().is_empty());
}

#[test]
fn supports_legacy_json_and_binary_vectors() {
    use omni_storage::MetadataStore;
    let store = SqliteHybridVectorStore(Sqlite::open(":memory:").unwrap());
    store
        .0
        .put("knowledge-bases", &json!({"id":"legacy"}))
        .unwrap();
    let vec_json = serde_json::to_string(&local_vector("消防应急")).unwrap();
    store
        .0
        .with(|db| {
            db.execute(
                "INSERT INTO kb_chunks(kb,document,title,ordinal,content,vector) VALUES('legacy','d1','旧文档',0,'消防应急预案',?1)",
                [vec_json],
            )?;
            Ok(())
        })
        .unwrap();
    let hits = store
        .search("legacy", "消防", &local_vector("消防"), 3)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["document"], "d1");
}
