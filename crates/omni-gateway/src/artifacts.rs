use super::*;
use axum::body::Body;
use axum::http::header;
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use std::path::{Path as FsPath, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub const MAX_WEIGHT_BYTES: usize = 512 * 1024 * 1024;
const STREAM_CHUNK_SIZE: usize = 64 * 1024;

/// Pull-based control-plane artifact store for model weights and custom Python plugins.
///
/// Uploads stream straight to disk (no 512 MB RAM buffering in control plane) with SHA-256
/// integrity digests. Workers observe `artifact_version` via heartbeat and pull deltas from
/// `/internal/artifacts/*`, keeping multi-node / K8s HPA replicas consistent automatically.
#[derive(Clone)]
pub struct ArtifactStore {
    root: PathBuf,
    version: Arc<AtomicU64>,
}

impl ArtifactStore {
    pub fn new(db_path: &str) -> anyhow::Result<Self> {
        let root = if let Ok(dir) = std::env::var("OMNI_DATA_DIR")
            && !dir.trim().is_empty()
        {
            PathBuf::from(dir.trim()).join("artifacts")
        } else if db_path == ":memory:" || db_path.starts_with("file::memory:") {
            std::env::temp_dir().join(format!("omni-artifacts-{}", id()))
        } else {
            let parent = FsPath::new(db_path)
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| FsPath::new("."));
            parent.join("omni-artifacts")
        };
        std::fs::create_dir_all(root.join("weights"))?;
        std::fs::create_dir_all(root.join("plugins"))?;
        Ok(Self {
            root,
            version: Arc::new(AtomicU64::new(1)),
        })
    }

    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    pub fn bump(&self) -> u64 {
        self.version.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn weights_dir(&self) -> PathBuf {
        self.root.join("weights")
    }

    pub fn plugins_dir(&self) -> PathBuf {
        self.root.join("plugins")
    }

    pub fn weight_path(&self, safe_name: &str) -> PathBuf {
        self.weights_dir().join(safe_name)
    }

    pub fn plugin_path(&self, safe_name: &str) -> PathBuf {
        self.plugins_dir().join(format!("{safe_name}.py"))
    }

    /// Streams an uploaded weight file directly to disk without buffering the entire body in RAM.
    pub async fn save_weight_stream(&self, safe_name: &str, body: Body) -> Result<Value, Error> {
        let dir = self.weights_dir();
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(anyhow::Error::from)?;
        let tmp = dir.join(format!(".{safe_name}.{}.part", id()));
        let dest = dir.join(safe_name);

        let mut file = tokio::fs::File::create(&tmp)
            .await
            .map_err(anyhow::Error::from)?;
        let mut hasher = Sha256::new();
        let mut written: usize = 0;
        let mut stream = body.into_data_stream();

        while let Some(chunk) = stream.next().await {
            let bytes = match chunk {
                Ok(b) => b,
                Err(e) => {
                    drop(file);
                    let _ = tokio::fs::remove_file(&tmp).await;
                    return Err(Error(
                        StatusCode::BAD_REQUEST,
                        format!("upload stream error: {e}"),
                    ));
                }
            };
            if bytes.is_empty() {
                continue;
            }
            written = written.saturating_add(bytes.len());
            if written > MAX_WEIGHT_BYTES {
                drop(file);
                let _ = tokio::fs::remove_file(&tmp).await;
                return Err(Error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "weight file exceeds 512 MB limit".into(),
                ));
            }
            hasher.update(&bytes);
            if let Err(e) = file.write_all(&bytes).await {
                drop(file);
                let _ = tokio::fs::remove_file(&tmp).await;
                return Err(anyhow::Error::from(e).into());
            }
        }
        if written == 0 {
            drop(file);
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(anyhow::anyhow!("empty weight file").into());
        }
        file.flush().await.map_err(anyhow::Error::from)?;
        drop(file);

        if let Err(e) = tokio::fs::rename(&tmp, &dest).await {
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(anyhow::Error::from(e).into());
        }

        let sha256 = hex::encode(hasher.finalize());
        let ext = FsPath::new(safe_name)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let version = self.bump();
        Ok(json!({
            "name": safe_name,
            "path": format!("weights/{safe_name}"),
            "size": written,
            "format": ext,
            "sha256": sha256,
            "modified": now(),
            "artifact_version": version,
        }))
    }

    pub async fn delete_weight(&self, safe_name: &str) -> anyhow::Result<bool> {
        let target = self.weight_path(safe_name);
        if tokio::fs::try_exists(&target).await.unwrap_or(false) {
            tokio::fs::remove_file(&target).await?;
            self.bump();
            return Ok(true);
        }
        Ok(false)
    }

    pub async fn save_plugin_source(&self, safe_name: &str, code: &str) -> anyhow::Result<Value> {
        let dir = self.plugins_dir();
        tokio::fs::create_dir_all(&dir).await?;
        let tmp = dir.join(format!(".{safe_name}.{}.part", id()));
        let dest = self.plugin_path(safe_name);
        tokio::fs::write(&tmp, code.as_bytes()).await?;
        tokio::fs::rename(&tmp, &dest).await?;
        let sha256 = hex::encode(Sha256::digest(code.as_bytes()));
        let version = self.bump();
        Ok(json!({
            "name": safe_name,
            "size": code.len(),
            "sha256": sha256,
            "modified": now(),
            "artifact_version": version,
        }))
    }

    pub async fn delete_plugin_source(&self, safe_name: &str) -> anyhow::Result<bool> {
        let target = self.plugin_path(safe_name);
        if tokio::fs::try_exists(&target).await.unwrap_or(false) {
            tokio::fs::remove_file(&target).await?;
            self.bump();
            return Ok(true);
        }
        Ok(false)
    }

    pub fn list_weights(&self) -> Vec<Value> {
        let mut out = Vec::new();
        let Ok(entries) = std::fs::read_dir(self.weights_dir()) else {
            return out;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let sha256 = file_sha256(&path).unwrap_or_default();
            out.push(json!({
                "name": name,
                "path": format!("weights/{name}"),
                "size": meta.len(),
                "format": ext,
                "sha256": sha256,
                "modified": modified,
            }));
        }
        out.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        out
    }

    pub fn list_plugins(&self) -> Vec<Value> {
        let mut out = Vec::new();
        let Ok(entries) = std::fs::read_dir(self.plugins_dir()) else {
            return out;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() || path.extension().and_then(|s| s.to_str()) != Some("py") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if stem.starts_with('.') {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            let sha256 = file_sha256(&path).unwrap_or_default();
            out.push(json!({
                "name": stem,
                "size": meta.len(),
                "sha256": sha256,
                "modified": modified,
            }));
        }
        out.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        out
    }

    pub fn manifest(&self) -> Value {
        json!({
            "version": self.version(),
            "weights": self.list_weights(),
            "plugins": self.list_plugins(),
        })
    }
}

fn file_sha256(path: &FsPath) -> anyhow::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub async fn get_manifest(State(app): State<App>) -> Api {
    let store = app.artifacts.clone();
    let manifest = tokio::task::spawn_blocking(move || store.manifest())
        .await
        .map_err(|e| anyhow::anyhow!("manifest task failed: {e}"))?;
    Ok(Json(manifest))
}

pub async fn download_weight(
    State(app): State<App>,
    Path(name): Path<String>,
) -> Result<Response, Error> {
    let safe = admin::validate_weight_name(&name)?;
    let path = app.artifacts.weight_path(&safe);
    stream_file_response(path, "application/octet-stream").await
}

pub async fn download_plugin(
    State(app): State<App>,
    Path(name): Path<String>,
) -> Result<Response, Error> {
    admin::validate_slug(&name)?;
    let path = app.artifacts.plugin_path(&name);
    stream_file_response(path, "text/x-python; charset=utf-8").await
}

async fn stream_file_response(
    path: PathBuf,
    content_type: &'static str,
) -> Result<Response, Error> {
    let mut file = tokio::fs::File::open(&path)
        .await
        .map_err(|_| Error(StatusCode::NOT_FOUND, "artifact not found".into()))?;
    let meta = file.metadata().await.map_err(anyhow::Error::from)?;
    let len = meta.len();
    let stream = async_stream::stream! {
        let mut buf = vec![0u8; STREAM_CHUNK_SIZE];
        loop {
            match file.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => yield Ok::<_, std::io::Error>(axum::body::Bytes::copy_from_slice(&buf[..n])),
                Err(e) => {
                    yield Err(e);
                    break;
                }
            }
        }
    };
    let body = Body::from_stream(stream);
    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CONTENT_LENGTH, len.to_string())
        .body(body)
        .map_err(|e| Error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(resp)
}
