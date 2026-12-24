use anyhow::{Result, ensure};
use omni_storage::Sqlite;
use rusqlite::params;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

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
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / (norm(a) * norm(b)).max(f32::EPSILON)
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
    Ok(
        json!({"id":r.get::<_,i64>(0)?,"document":r.get::<_,String>(1)?,"title":r.get::<_,String>(2)?,"index":r.get::<_,usize>(3)?,"content":r.get::<_,String>(4)?}),
    )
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
        self.0.with(|db|{
 let tx=db.transaction()?;
 ensure!(tx.query_row("SELECT count(*) FROM resources WHERE kind='knowledge-bases' AND id=?",[kb],|r|r.get::<_,usize>(0))?==1,"missing knowledge base");
 for (i,(chunk,vector)) in chunks.iter().zip(vectors).enumerate(){
 tx.execute("INSERT INTO kb_chunks(kb,document,title,ordinal,content,vector) VALUES(?,?,?,?,?,?)",params![kb,doc,title,i,chunk,serde_json::to_string(vector)?])?;
 tx.execute("INSERT INTO kb_fts(rowid,terms) VALUES(?,?)",params![tx.last_insert_rowid(),terms(&format!("{title} {chunk}")).join(" ")])?;
 }
 tx.commit()?;Ok(())
 })
    }
    fn chunks(&self, kb: &str) -> Result<Vec<Value>> {
        self.0.with(|db| {
            let mut stmt = db.prepare(
                "SELECT id,document,title,ordinal,content FROM kb_chunks WHERE kb=? ORDER BY id",
            )?;
            Ok(stmt
                .query_map([kb], item)?
                .collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }
    fn documents(&self, kb: &str) -> Result<Vec<Value>> {
        self.0.with(|db| {
            let mut stmt = db.prepare(
                "SELECT document,title,content FROM kb_chunks WHERE kb=? ORDER BY id ASC",
            )?;
            let mut order = Vec::<String>::new();
            let mut map =
                std::collections::HashMap::<String, (String, usize, usize, String)>::new();
            for row in stmt.query_map([kb], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })? {
                let (doc, title, content) = row?;
                let chars = content.chars().count();
                if let Some(entry) = map.get_mut(&doc) {
                    entry.1 += 1;
                    entry.2 += chars;
                } else {
                    order.push(doc.clone());
                    let preview: String = content.chars().take(120).collect();
                    map.insert(doc, (title, 1, chars, preview));
                }
            }
            order.reverse();
            Ok(order
                .into_iter()
                .filter_map(|doc| {
                    map.remove(&doc).map(|(title, chunks, chars, preview)| {
                        json!({
                            "id": doc,
                            "title": title,
                            "chunks": chunks,
                            "chars": chars,
                            "preview": preview,
                        })
                    })
                })
                .collect())
        })
    }
    fn delete_document(&self, kb: &str, doc: &str) -> Result<usize> {
        self.0.with(|db| {
            let removed = db.execute(
                "DELETE FROM kb_chunks WHERE kb=? AND document=?",
                params![kb, doc],
            )?;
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
        self.0.with(|db|{
 let mut ranks=BTreeMap::<i64,f64>::new();
 if !expr.is_empty(){
 let mut stmt=db.prepare("SELECT c.id FROM kb_fts JOIN kb_chunks c ON c.id=kb_fts.rowid WHERE kb_fts MATCH ? AND c.kb=? ORDER BY bm25(kb_fts) LIMIT 100")?;
 for(i,r) in stmt.query_map([&expr,kb],|r|r.get::<_,i64>(0))?.enumerate(){ranks.insert(r?,1./(61.+i as f64));}
 }
 let mut stmt=db.prepare("SELECT id,vector FROM kb_chunks WHERE kb=?")?;
 let mut sims=vec![];
 for row in stmt.query_map([kb],|r|Ok((r.get::<_,i64>(0)?,r.get::<_,String>(1)?)))?{
 let(id,raw)=row?;let v:Vec<f32>=serde_json::from_str(&raw)?;
 ensure!(vector.len()==v.len(),"embedding dimensions changed");
 let sim=cosine(&v,vector);if sim>0.{sims.push((id,sim));}
 }
 sims.sort_by(|a,b|b.1.total_cmp(&a.1));
 for(i,(id,_)) in sims.into_iter().take(100).enumerate(){*ranks.entry(id).or_default()+=1./(61.+i as f64);}
 let mut hits:Vec<_>=ranks.into_iter().collect();
 hits.sort_by(|a,b|b.1.total_cmp(&a.1));
 let mut stmt=db.prepare("SELECT id,document,title,ordinal,content FROM kb_chunks WHERE id=?")?;
 hits.into_iter().take(limit.min(50)).map(|(id,score)|{
 let mut hit=stmt.query_row([id],item)?;hit["score"]=json!(score);Ok(hit)
 }).collect()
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
