use super::*;
use axum::body::Body;
use axum::http::header;
use futures_util::StreamExt;
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use std::path::{Path as FsPath, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub fn sign_evidence_token(signing_key: &str, alert_id: &str, filename: &str, exp: u64) -> String {
    let mut mac =
        Hmac::<Sha256>::new_from_slice(signing_key.as_bytes()).expect("any HMAC key length");
    mac.update(format!("{alert_id}/{filename}:{exp}").as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

pub fn verify_evidence_token(
    signing_key: &str,
    alert_id: &str,
    filename: &str,
    exp: u64,
    sig: &str,
) -> bool {
    if exp < now() {
        return false;
    }
    let expected = sign_evidence_token(signing_key, alert_id, filename, exp);
    auth::ct_eq(&expected, sig)
}

impl App {
    pub fn sign_evidence_url(
        &self,
        alert_id: &str,
        filename: &str,
        ttl_sec: Option<u64>,
    ) -> (String, u64) {
        let ttl = ttl_sec
            .unwrap_or(self.evidence_url_ttl_sec)
            .clamp(60, 86_400);
        let exp = now() + ttl;
        let sig = sign_evidence_token(&self.evidence_signing_key, alert_id, filename, exp);
        let rel = format!("/open/v1/evidence/{alert_id}/{filename}?exp={exp}&sig={sig}");
        let full = match self.public_base_url.as_deref() {
            Some(base) if !base.is_empty() => format!("{}{rel}", base.trim_end_matches('/')),
            _ => rel,
        };
        (full, exp)
    }

    pub fn enrich_alert_evidence(&self, alert: &mut Value, ttl_sec: Option<u64>) {
        let Some(alert_id) = alert["id"].as_str().map(str::to_owned) else {
            return;
        };
        let Some(ev) = alert["evidence"].as_object() else {
            return;
        };
        if ev.is_empty() {
            return;
        }
        let mut signed = serde_json::Map::new();
        let mut exp_out = 0u64;
        let sign_path = |raw: &str| -> Option<(String, u64)> {
            let fname = raw.rsplit('/').next()?;
            Some(self.sign_evidence_url(&alert_id, fname, ttl_sec))
        };
        for key in ["full", "annotated", "strip"] {
            if let Some(raw) = ev.get(key).and_then(Value::as_str)
                && let Some((url, exp)) = sign_path(raw)
            {
                signed.insert(key.into(), json!(url));
                exp_out = exp;
            }
        }
        if let Some(crops) = ev.get("crops").and_then(Value::as_array) {
            let mut crop_urls = Vec::new();
            for c in crops {
                if let Some(raw) = c.as_str()
                    && let Some((url, exp)) = sign_path(raw)
                {
                    crop_urls.push(json!(url));
                    exp_out = exp;
                }
            }
            if !crop_urls.is_empty() {
                signed.insert("crops".into(), Value::Array(crop_urls));
            }
        }
        if !signed.is_empty() {
            signed.insert("expires_at".into(), json!(exp_out));
            alert["evidence_urls"] = Value::Object(signed);
        }
    }
}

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
        std::fs::create_dir_all(root.join("evidence"))?;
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

    pub fn evidence_dir(&self) -> PathBuf {
        self.root.join("evidence")
    }

    pub fn evidence_path(&self, alert_id: &str, filename: &str) -> anyhow::Result<PathBuf> {
        ensure!(is_safe_evidence_token(alert_id), "invalid alert id");
        ensure!(is_safe_evidence_filename(filename), "invalid evidence file");
        Ok(self.evidence_dir().join(alert_id).join(filename))
    }

    pub fn save_evidence_bytes(
        &self,
        alert_id: &str,
        filename: &str,
        bytes: &[u8],
    ) -> anyhow::Result<String> {
        ensure!(!bytes.is_empty(), "empty evidence payload");
        ensure!(
            bytes.len() <= 16 * 1024 * 1024,
            "evidence file exceeds 16 MB"
        );
        let path = self.evidence_path(alert_id, filename)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, bytes)?;
        Ok(format!("/api/v1/evidence/{alert_id}/{filename}"))
    }

    pub fn save_evidence_base64(
        &self,
        alert_id: &str,
        filename: &str,
        raw: &str,
    ) -> anyhow::Result<String> {
        let bytes = decode_base64_image(raw)?;
        self.save_evidence_bytes(alert_id, filename, &bytes)
    }

    pub fn read_evidence_bytes(&self, alert_id: &str, filename: &str) -> anyhow::Result<Vec<u8>> {
        let path = self.evidence_path(alert_id, filename)?;
        Ok(std::fs::read(path)?)
    }

    /// Prunes evidence directories older than `retention_days` and enforces `max_bytes` cap.
    pub fn prune_evidence(&self, retention_days: u64, max_bytes: u64) -> usize {
        let dir = self.evidence_dir();
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return 0;
        };
        let cutoff = now().saturating_sub(retention_days.saturating_mul(86_400));
        let mut folders: Vec<(u64, u64, PathBuf)> = Vec::new();
        let mut removed = 0usize;

        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let modified = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            if retention_days > 0 && modified > 0 && modified < cutoff {
                if std::fs::remove_dir_all(&path).is_ok() {
                    removed += 1;
                }
                continue;
            }
            let size = dir_size(&path);
            folders.push((modified, size, path));
        }

        let mut total_size: u64 = folders.iter().map(|(_, s, _)| *s).sum();
        if max_bytes > 0 && total_size > max_bytes {
            folders.sort_by_key(|(m, _, _)| *m);
            for (_, size, path) in folders {
                if total_size <= max_bytes {
                    break;
                }
                if std::fs::remove_dir_all(&path).is_ok() {
                    total_size = total_size.saturating_sub(size);
                    removed += 1;
                }
            }
        }
        removed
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

pub async fn serve_evidence(
    State(app): State<App>,
    axum::Extension(principal): axum::Extension<auth::Principal>,
    Path((alert_id, filename)): Path<(String, String)>,
) -> Result<Response, Error> {
    if !principal.is_admin() && principal.id != auth::SIGNED_EVIDENCE_PRINCIPAL {
        let alert = app.db.get("alerts", &alert_id)?;
        principal.enforce_tenant(alert["tenant_id"].as_str())?;
    }
    let path = app.artifacts.evidence_path(&alert_id, &filename)?;
    let content_type = if filename.ends_with(".png") {
        "image/png"
    } else if filename.ends_with(".webp") {
        "image/webp"
    } else if filename.ends_with(".mp4") {
        "video/mp4"
    } else {
        "image/jpeg"
    };
    let mut resp = stream_file_response(path, content_type).await?;
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("private, max-age=3600"),
    );
    Ok(resp)
}

fn is_safe_evidence_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn is_safe_evidence_filename(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && !s.contains("..")
        && !s.contains('/')
        && !s.contains('\\')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

fn dir_size(path: &FsPath) -> u64 {
    std::fs::read_dir(path)
        .ok()
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

/// Decodes a standard base64 string (with optional `data:...;base64,` URI prefix).
pub fn decode_base64_image(raw: &str) -> anyhow::Result<Vec<u8>> {
    let trimmed = raw.trim();
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(";base64,")
            .context("expected base64 data URI")?;
        b64
    } else {
        trimmed
    };

    let mut out = Vec::with_capacity((payload.len() / 4) * 3);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in payload.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => anyhow::bail!("invalid base64 character"),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    ensure!(!out.is_empty(), "empty decoded base64 data");
    Ok(out)
}

/// Encodes raw bytes as standard RFC 4648 base64 (with `=` padding).
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}
