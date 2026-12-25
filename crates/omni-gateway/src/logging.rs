use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::VecDeque,
    fmt::Write as FmtWrite,
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::broadcast;
use tracing::{Event, Id, Subscriber, field::Visit, span};
use tracing_subscriber::{
    EnvFilter, Layer,
    layer::{Context as LayerContext, SubscriberExt},
    registry::LookupSpan,
    reload,
    util::SubscriberInitExt,
};

pub const DEFAULT_LOG_FILTER: &str = "info,tower_http=warn";
pub const DEFAULT_RING_CAPACITY: usize = 2000;
pub const DEFAULT_MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;
pub const DEFAULT_MAX_FILES: usize = 5;
const MAX_FIELD_LEN: usize = 2048;
const TRUNCATE_PREFIX_LEN: usize = 512;

tokio::task_local! {
    pub static CURRENT_REQUEST_ID: String;
}

pub fn current_request_id() -> Option<String> {
    CURRENT_REQUEST_ID
        .try_with(Clone::clone)
        .ok()
        .filter(|s| !s.is_empty())
}

pub fn sanitize_request_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return None;
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        Some(trimmed.to_owned())
    } else {
        None
    }
}

pub fn new_request_id() -> String {
    let full = omni_core::id();
    format!("req-{}", &full[..16.min(full.len())])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    Text,
    Json,
}

impl LogFormat {
    pub fn parse(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("json") {
            Self::Json
        } else {
            Self::Text
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
        }
    }
}

#[derive(Debug, Clone)]
pub struct LogConfig {
    pub filter: String,
    pub format: LogFormat,
    pub log_file: Option<PathBuf>,
    pub max_bytes: u64,
    pub max_files: usize,
    pub ring_capacity: usize,
    pub service: String,
    pub write_stdout: bool,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            filter: DEFAULT_LOG_FILTER.to_owned(),
            format: LogFormat::Text,
            log_file: None,
            max_bytes: DEFAULT_MAX_FILE_BYTES,
            max_files: DEFAULT_MAX_FILES,
            ring_capacity: DEFAULT_RING_CAPACITY,
            service: "server".to_owned(),
            write_stdout: true,
        }
    }
}

impl LogConfig {
    pub fn from_env() -> Self {
        let filter = std::env::var("OMNI_LOG_LEVEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("RUST_LOG")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_else(|| DEFAULT_LOG_FILTER.to_owned());

        let format = std::env::var("OMNI_LOG_FORMAT")
            .map(|v| LogFormat::parse(&v))
            .unwrap_or(LogFormat::Text);

        let log_file = std::env::var("OMNI_LOG_FILE")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("OMNI_LOG_DIR")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .map(|dir| PathBuf::from(dir).join("omni-server.log"))
            });

        let max_bytes = std::env::var("OMNI_LOG_MAX_BYTES")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n >= 4096)
            .unwrap_or(DEFAULT_MAX_FILE_BYTES);

        let max_files = std::env::var("OMNI_LOG_MAX_FILES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(DEFAULT_MAX_FILES);

        Self {
            filter,
            format,
            log_file,
            max_bytes,
            max_files,
            ring_capacity: DEFAULT_RING_CAPACITY,
            service: "server".to_owned(),
            write_stdout: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntry {
    pub seq: u64,
    pub ts_ms: u64,
    pub ts: String,
    pub level: String,
    pub service: String,
    pub target: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub message: String,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub fields: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub struct LogQuery {
    pub level: Option<String>,
    pub target: Option<String>,
    pub request_id: Option<String>,
    pub q: Option<String>,
    pub since: Option<u64>,
    pub limit: Option<usize>,
}

pub fn level_rank(level: &str) -> u8 {
    match level.trim().to_ascii_uppercase().as_str() {
        "TRACE" => 0,
        "DEBUG" => 1,
        "INFO" => 2,
        "WARN" | "WARNING" => 3,
        "ERROR" | "CRITICAL" | "FATAL" => 4,
        _ => 2,
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Formats Unix epoch milliseconds into an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub fn format_iso8601_utc(ts_ms: u64) -> String {
    let total_secs = ts_ms / 1000;
    let millis = ts_ms % 1000;
    let days = (total_secs / 86_400) as i64;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;

    // Howard Hinnant civil-from-days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "password"
            | "passwd"
            | "secret"
            | "token"
            | "api_key"
            | "apikey"
            | "authorization"
            | "x-api-key"
            | "digest"
            | "key"
            | "admin_key"
            | "worker_token"
            | "credential"
    ) || lower.ends_with("_password")
        || lower.ends_with("_secret")
        || lower.ends_with("_token")
        || lower.ends_with("_api_key")
}

fn is_heavy_media_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "image" | "annotated_image" | "frame" | "raw_image"
    )
}

fn redact_bearer_tokens(input: &str) -> String {
    let bytes = input.as_bytes();
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        if lower[i..].starts_with("bearer ") {
            out.push_str(&input[i..i + 7]);
            out.push_str("[REDACTED]");
            i += 7;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b'"' | b'\'' | b',' | b'}' | b']' | b')')
            {
                i += 1;
            }
        } else {
            let ch = input[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn redact_url_credentials(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(scheme_pos) = rest.find("://") {
        let prefix_end = scheme_pos + 3;
        out.push_str(&rest[..prefix_end]);
        let after = &rest[prefix_end..];
        let auth_end = after
            .find(|c: char| c.is_ascii_whitespace() || matches!(c, '/' | '?' | '#' | '"' | '\''))
            .unwrap_or(after.len());
        let authority = &after[..auth_end];
        if let Some(at_pos) = authority.rfind('@') {
            let userinfo = &authority[..at_pos];
            if let Some(colon) = userinfo.find(':') {
                out.push_str(&userinfo[..colon]);
                out.push_str(":[REDACTED]@");
            } else {
                out.push_str("[REDACTED]@");
            }
            out.push_str(&authority[at_pos + 1..]);
        } else {
            out.push_str(authority);
        }
        rest = &after[auth_end..];
    }
    out.push_str(rest);
    out
}

fn redact_kv_secrets(input: &str) -> String {
    const KEYS: &[&str] = &["password=", "secret=", "token=", "api_key=", "apikey="];
    let mut current = input.to_owned();
    for key in KEYS {
        let lower = current.to_ascii_lowercase();
        if !lower.contains(key) {
            continue;
        }
        let mut out = String::with_capacity(current.len());
        let bytes = current.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let at_boundary =
                i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_';
            if at_boundary && lower[i..].starts_with(key) {
                out.push_str(&current[i..i + key.len()]);
                out.push_str("[REDACTED]");
                i += key.len();
                while i < bytes.len()
                    && !bytes[i].is_ascii_whitespace()
                    && !matches!(bytes[i], b'&' | b',' | b'"' | b'\'' | b';' | b')' | b'}')
                {
                    i += 1;
                }
            } else {
                let ch = current[i..].chars().next().unwrap_or('\0');
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        current = out;
    }
    current
}

pub fn redact_text(input: &str) -> String {
    let mut s = redact_bearer_tokens(input);
    s = redact_url_credentials(&s);
    s = redact_kv_secrets(&s);
    if s.chars().count() > MAX_FIELD_LEN {
        let prefix: String = s.chars().take(TRUNCATE_PREFIX_LEN).collect();
        let total = s.chars().count();
        return format!("{prefix}...[truncated {total} chars]");
    }
    s
}

fn redact_field(key: &str, value: Value) -> Value {
    if is_sensitive_key(key) {
        return Value::String("[REDACTED]".to_owned());
    }
    if is_heavy_media_key(key)
        && let Value::String(ref s) = value
        && s.len() > 64
    {
        return Value::String(format!("[media {} bytes]", s.len()));
    }
    match value {
        Value::String(s) => Value::String(redact_text(&s)),
        other => other,
    }
}

pub struct RotatingFileWriter {
    path: PathBuf,
    max_bytes: u64,
    max_files: usize,
    writer: Option<BufWriter<File>>,
    written: u64,
}

impl RotatingFileWriter {
    pub fn open(path: PathBuf, max_bytes: u64, max_files: usize) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("create log directory {}", parent.display()))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("open log file {}", path.display()))?;
        let written = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            path,
            max_bytes: max_bytes.max(4096),
            max_files: max_files.max(1),
            writer: Some(BufWriter::new(file)),
            written,
        })
    }

    fn rotated_path(&self, idx: usize) -> PathBuf {
        let mut s = self.path.as_os_str().to_os_string();
        s.push(format!(".{idx}"));
        PathBuf::from(s)
    }

    fn rotate(&mut self) -> Result<()> {
        if let Some(mut w) = self.writer.take() {
            let _ = w.flush();
        }
        let oldest = self.rotated_path(self.max_files);
        if oldest.exists() {
            let _ = fs::remove_file(&oldest);
        }
        for idx in (1..self.max_files).rev() {
            let src = self.rotated_path(idx);
            if src.exists() {
                let dst = self.rotated_path(idx + 1);
                let _ = fs::rename(&src, &dst);
            }
        }
        if self.path.exists() {
            let _ = fs::rename(&self.path, self.rotated_path(1));
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)?;
        self.writer = Some(BufWriter::new(file));
        self.written = 0;
        Ok(())
    }

    pub fn write_line(&mut self, line: &str) -> Result<()> {
        let bytes_needed = line.len() as u64 + 1;
        if self.written > 0 && self.written.saturating_add(bytes_needed) > self.max_bytes {
            self.rotate()?;
        }
        if self.writer.is_none() {
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)?;
            self.written = file.metadata().map(|m| m.len()).unwrap_or(0);
            self.writer = Some(BufWriter::new(file));
        }
        if let Some(w) = self.writer.as_mut() {
            w.write_all(line.as_bytes())?;
            w.write_all(b"\n")?;
            w.flush()?;
            self.written = self.written.saturating_add(bytes_needed);
        }
        Ok(())
    }
}

type ReloadFn = Box<dyn Fn(&str) -> Result<()> + Send + Sync>;

struct LogHubInner {
    entries: RwLock<VecDeque<LogEntry>>,
    capacity: usize,
    seq: AtomicU64,
    tx: broadcast::Sender<LogEntry>,
    format: LogFormat,
    service: String,
    file_path: Option<PathBuf>,
    filter_str: RwLock<String>,
    reload_fn: RwLock<Option<ReloadFn>>,
}

#[derive(Clone)]
pub struct LogHub {
    inner: Arc<LogHubInner>,
}

impl Default for LogHub {
    fn default() -> Self {
        Self::new(LogConfig::default())
    }
}

impl LogHub {
    pub fn new(config: LogConfig) -> Self {
        let (tx, _) = broadcast::channel(512);
        Self {
            inner: Arc::new(LogHubInner {
                entries: RwLock::new(VecDeque::with_capacity(config.ring_capacity.min(2048))),
                capacity: config.ring_capacity.max(16),
                seq: AtomicU64::new(0),
                tx,
                format: config.format,
                service: config.service,
                file_path: config.log_file,
                filter_str: RwLock::new(config.filter),
                reload_fn: RwLock::new(None),
            }),
        }
    }

    fn set_reload_fn(&self, f: ReloadFn) {
        if let Ok(mut guard) = self.inner.reload_fn.write() {
            *guard = Some(f);
        }
    }

    pub fn format(&self) -> LogFormat {
        self.inner.format
    }

    pub fn service(&self) -> &str {
        &self.inner.service
    }

    pub fn file_path(&self) -> Option<&Path> {
        self.inner.file_path.as_deref()
    }

    pub fn current_filter(&self) -> String {
        self.inner
            .filter_str
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| DEFAULT_LOG_FILTER.to_owned())
    }

    pub fn set_filter(&self, directive: &str) -> Result<String> {
        let cleaned = directive.trim();
        ensure!(!cleaned.is_empty(), "log filter directive cannot be empty");
        ensure!(cleaned.len() <= 256, "log filter directive too long");
        // Validate syntax before applying
        let _ = cleaned
            .parse::<EnvFilter>()
            .map_err(|e| anyhow::anyhow!("invalid log filter directive '{cleaned}': {e}"))?;
        if let Ok(guard) = self.inner.reload_fn.read()
            && let Some(reloader) = guard.as_ref()
        {
            reloader(cleaned)?;
        }
        if let Ok(mut guard) = self.inner.filter_str.write() {
            *guard = cleaned.to_owned();
        }
        Ok(cleaned.to_owned())
    }

    pub fn record(&self, mut entry: LogEntry) -> LogEntry {
        entry.seq = self.inner.seq.fetch_add(1, Ordering::Relaxed) + 1;
        if let Ok(mut ring) = self.inner.entries.write() {
            if ring.len() >= self.inner.capacity {
                ring.pop_front();
            }
            ring.push_back(entry.clone());
        }
        let _ = self.inner.tx.send(entry.clone());
        entry
    }

    pub fn subscribe(&self) -> broadcast::Receiver<LogEntry> {
        self.inner.tx.subscribe()
    }

    pub fn query(&self, q: &LogQuery) -> Vec<LogEntry> {
        let min_rank = q.level.as_deref().map(level_rank);
        let target_filter = q
            .target
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let rid_filter = q
            .request_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let text_filter =
            q.q.as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase);
        let since = q.since;
        let limit = q.limit.unwrap_or(200).clamp(1, 1000);

        let Ok(ring) = self.inner.entries.read() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(limit.min(ring.len()));
        for entry in ring.iter().rev() {
            if matches_query(
                entry,
                min_rank,
                target_filter.as_deref(),
                rid_filter,
                text_filter.as_deref(),
                since,
            ) {
                out.push(entry.clone());
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        self.inner.entries.read().map(|r| r.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub fn matches_query(
    entry: &LogEntry,
    min_rank: Option<u8>,
    target_lower: Option<&str>,
    rid_filter: Option<&str>,
    text_lower: Option<&str>,
    since: Option<u64>,
) -> bool {
    if let Some(min) = min_rank
        && level_rank(&entry.level) < min
    {
        return false;
    }
    if let Some(since_ms) = since
        && entry.ts_ms < since_ms
    {
        return false;
    }
    if let Some(rid) = rid_filter
        && entry.request_id.as_deref() != Some(rid)
    {
        return false;
    }
    if let Some(tgt) = target_lower
        && !entry.target.to_ascii_lowercase().contains(tgt)
    {
        return false;
    }
    if let Some(needle) = text_lower {
        let in_msg = entry.message.to_ascii_lowercase().contains(needle);
        let in_target = entry.target.to_ascii_lowercase().contains(needle);
        let in_rid = entry
            .request_id
            .as_deref()
            .is_some_and(|r| r.to_ascii_lowercase().contains(needle));
        let in_fields = !entry.fields.is_empty()
            && Value::Object(entry.fields.clone())
                .to_string()
                .to_ascii_lowercase()
                .contains(needle);
        if !in_msg && !in_target && !in_rid && !in_fields {
            return false;
        }
    }
    true
}

pub fn format_entry_line(entry: &LogEntry, format: LogFormat) -> String {
    match format {
        LogFormat::Json => serde_json::to_string(entry).unwrap_or_else(|_| entry.message.clone()),
        LogFormat::Text => {
            let mut line = String::with_capacity(160);
            let _ = write!(line, "{} {:<5}", entry.ts, entry.level);
            if let Some(rid) = entry.request_id.as_deref() {
                let _ = write!(line, " [{rid}]");
            }
            let _ = write!(line, " {}: {}", entry.target, entry.message);
            for (k, v) in &entry.fields {
                match v {
                    Value::String(s) => {
                        if s.contains(' ') || s.is_empty() {
                            let _ = write!(line, " {k}={s:?}");
                        } else {
                            let _ = write!(line, " {k}={s}");
                        }
                    }
                    other => {
                        let _ = write!(line, " {k}={other}");
                    }
                }
            }
            line
        }
    }
}

#[derive(Default)]
struct FieldCollector {
    message: Option<String>,
    fields: Map<String, Value>,
}

impl Visit for FieldCollector {
    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.fields.insert(
            field.name().to_owned(),
            redact_field(field.name(), Value::from(value)),
        );
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.fields.insert(
            field.name().to_owned(),
            redact_field(field.name(), Value::from(value)),
        );
    }

    fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
        self.fields.insert(
            field.name().to_owned(),
            redact_field(field.name(), Value::from(value)),
        );
    }

    fn record_f64(&mut self, field: &tracing::field::Field, value: f64) {
        if let Some(n) = serde_json::Number::from_f64(value) {
            self.fields.insert(
                field.name().to_owned(),
                redact_field(field.name(), Value::Number(n)),
            );
        }
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(redact_text(value));
        } else {
            self.fields.insert(
                field.name().to_owned(),
                redact_field(field.name(), Value::String(value.to_owned())),
            );
        }
    }

    fn record_error(
        &mut self,
        field: &tracing::field::Field,
        value: &(dyn std::error::Error + 'static),
    ) {
        let msg = redact_text(&format!("{value:#}"));
        if field.name() == "message" {
            self.message = Some(msg);
        } else {
            self.fields.insert(
                field.name().to_owned(),
                redact_field(field.name(), Value::String(msg)),
            );
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        let raw = format!("{value:?}");
        let cleaned = raw
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(&raw);
        let redacted = redact_text(cleaned);
        if field.name() == "message" {
            self.message = Some(redacted);
        } else {
            self.fields.insert(
                field.name().to_owned(),
                redact_field(field.name(), Value::String(redacted)),
            );
        }
    }
}

#[derive(Default)]
struct SpanFields {
    fields: Map<String, Value>,
}

struct OmniLogLayer {
    hub: LogHub,
    write_stdout: bool,
    file: Option<Arc<Mutex<RotatingFileWriter>>>,
}

impl<S> Layer<S> for OmniLogLayer
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &Id, ctx: LayerContext<'_, S>) {
        if let Some(span) = ctx.span(id) {
            let mut collector = FieldCollector::default();
            attrs.record(&mut collector);
            span.extensions_mut().insert(SpanFields {
                fields: collector.fields,
            });
        }
    }

    fn on_record(&self, id: &Id, values: &span::Record<'_>, ctx: LayerContext<'_, S>) {
        if let Some(span) = ctx.span(id) {
            let mut collector = FieldCollector::default();
            values.record(&mut collector);
            let mut exts = span.extensions_mut();
            if let Some(existing) = exts.get_mut::<SpanFields>() {
                for (k, v) in collector.fields {
                    existing.fields.insert(k, v);
                }
            } else {
                exts.insert(SpanFields {
                    fields: collector.fields,
                });
            }
        }
    }

    fn on_event(&self, event: &Event<'_>, ctx: LayerContext<'_, S>) {
        let meta = event.metadata();
        let mut collector = FieldCollector::default();
        event.record(&mut collector);

        let mut request_id = collector
            .fields
            .remove("request_id")
            .and_then(|v| v.as_str().map(str::to_owned))
            .filter(|s| !s.is_empty());

        if let Some(scope) = ctx.event_scope(event) {
            for span in scope.from_root() {
                if let Some(sf) = span.extensions().get::<SpanFields>() {
                    if request_id.is_none()
                        && let Some(rid) = sf
                            .fields
                            .get("request_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                    {
                        request_id = Some(rid.to_owned());
                    }
                    for key in ["run_id", "stream_id", "node_id", "job_id", "delivery_id"] {
                        if !collector.fields.contains_key(key)
                            && let Some(val) = sf.fields.get(key)
                        {
                            collector.fields.insert(key.to_owned(), val.clone());
                        }
                    }
                }
            }
        }

        if request_id.is_none() {
            request_id = current_request_id();
        }

        let ts_ms = now_ms();
        let entry = LogEntry {
            seq: 0,
            ts_ms,
            ts: format_iso8601_utc(ts_ms),
            level: meta.level().as_str().to_owned(),
            service: self.hub.service().to_owned(),
            target: meta.target().to_owned(),
            request_id,
            message: collector.message.unwrap_or_default(),
            fields: collector.fields,
        };

        let recorded = self.hub.record(entry);
        let line = format_entry_line(&recorded, self.hub.format());

        if self.write_stdout {
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            let _ = writeln!(lock, "{line}");
        }
        if let Some(file_arc) = &self.file
            && let Ok(mut writer) = file_arc.lock()
            && let Err(e) = writer.write_line(&line)
        {
            eprintln!("omni-log file write error: {e}");
        }
    }
}

pub fn init_logging(config: LogConfig) -> Result<LogHub> {
    let filter = config
        .filter
        .parse::<EnvFilter>()
        .unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG_FILTER));
    let file_writer = match &config.log_file {
        Some(path) => Some(Arc::new(Mutex::new(RotatingFileWriter::open(
            path.clone(),
            config.max_bytes,
            config.max_files,
        )?))),
        None => None,
    };
    let write_stdout = config.write_stdout;
    let hub = LogHub::new(config);
    let (filter_layer, reload_handle) = reload::Layer::new(filter);
    hub.set_reload_fn(Box::new(move |directive: &str| {
        let parsed = directive
            .parse::<EnvFilter>()
            .map_err(|e| anyhow::anyhow!("invalid log filter '{directive}': {e}"))?;
        reload_handle
            .reload(parsed)
            .map_err(|e| anyhow::anyhow!("failed to reload log filter: {e}"))
    }));
    let layer = OmniLogLayer {
        hub: hub.clone(),
        write_stdout,
        file: file_writer,
    };
    let _ = tracing_subscriber::registry()
        .with(filter_layer)
        .with(layer)
        .try_init();
    Ok(hub)
}

pub fn init_from_env() -> Result<LogHub> {
    init_logging(LogConfig::from_env())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_secrets_urls_and_long_payloads() {
        assert_eq!(
            redact_text("Authorization: Bearer super-secret-token-123 failed"),
            "Authorization: Bearer [REDACTED] failed"
        );
        assert_eq!(
            redact_text("rtsp://admin:hunter2@192.168.1.10:554/stream1"),
            "rtsp://admin:[REDACTED]@192.168.1.10:554/stream1"
        );
        assert_eq!(
            redact_text("connect failed password=mysecret&user=bob token=abc123"),
            "connect failed password=[REDACTED]&user=bob token=[REDACTED]"
        );
        let huge = "A".repeat(3000);
        let trimmed = redact_text(&huge);
        assert!(trimmed.contains("[truncated 3000 chars]"));
        assert!(trimmed.len() < 700);
        assert_eq!(
            redact_field("password", Value::String("1234".into())),
            Value::String("[REDACTED]".into())
        );
        assert_eq!(
            redact_field("image", Value::String("x".repeat(200))),
            Value::String("[media 200 bytes]".into())
        );
    }

    #[test]
    fn iso8601_and_request_id_sanitization() {
        assert_eq!(format_iso8601_utc(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            format_iso8601_utc(1_735_113_600_123),
            "2024-12-25T08:00:00.123Z"
        );
        assert_eq!(
            sanitize_request_id("  req-abc_123.4  "),
            Some("req-abc_123.4".to_owned())
        );
        assert_eq!(sanitize_request_id("bad\nid"), None);
        assert_eq!(sanitize_request_id(&"a".repeat(65)), None);
        assert!(new_request_id().starts_with("req-"));
    }

    #[test]
    fn ring_buffer_query_and_eviction() {
        let hub = LogHub::new(LogConfig {
            ring_capacity: 16,
            ..Default::default()
        });
        for i in 0..24u64 {
            hub.record(LogEntry {
                seq: 0,
                ts_ms: 1000 + i,
                ts: format_iso8601_utc(1000 + i),
                level: if i % 2 == 0 { "INFO" } else { "WARN" }.into(),
                service: "server".into(),
                target: "omni_gateway::dispatch".into(),
                request_id: Some(format!("req-{i}")),
                message: format!("event-{i}"),
                fields: Map::new(),
            });
        }
        assert_eq!(hub.len(), 16);
        let warns = hub.query(&LogQuery {
            level: Some("warn".into()),
            limit: Some(10),
            ..Default::default()
        });
        assert_eq!(warns.len(), 8);
        assert_eq!(warns[0].message, "event-23");
        let by_rid = hub.query(&LogQuery {
            request_id: Some("req-20".into()),
            ..Default::default()
        });
        assert_eq!(by_rid.len(), 1);
        assert_eq!(by_rid[0].message, "event-20");
    }

    #[test]
    fn rotating_file_writer_rotates_and_caps_files() {
        let dir = std::env::temp_dir().join(format!("omni-log-rot-{}", omni_core::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.log");
        let mut w = RotatingFileWriter::open(path.clone(), 4096, 2).unwrap();
        let payload = "x".repeat(1500);
        for _ in 0..10 {
            w.write_line(&payload).unwrap();
        }
        assert!(path.exists());
        assert!(dir.join("test.log.1").exists());
        assert!(dir.join("test.log.2").exists());
        assert!(!dir.join("test.log.3").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
