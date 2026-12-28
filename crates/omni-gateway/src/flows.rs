use super::*;
use auth::Principal;
use axum::Extension;
use omni_kb::{Chunker, Paragraphs, SqliteHybridVectorStore, VectorStore};
use omni_orchestrator::{Graph, NodeExecutor};

fn strip_heavy_images(v: &Value) -> Value {
    let mut out = v.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.remove("image");
        obj.remove("annotated_image");
        obj.remove("full_image");
        obj.remove("crop_images");
        obj.remove("keyframes_strip");
        if let Some(trace) = obj.get_mut("trace").and_then(Value::as_array_mut) {
            for step in trace {
                if let Some(step_out) = step.get_mut("output").and_then(Value::as_object_mut) {
                    if step_out.remove("annotated_image").is_some() {
                        step_out.insert("annotated_image_present".into(), json!(true));
                    }
                    step_out.remove("full_image");
                    step_out.remove("crop_images");
                    step_out.remove("keyframes_strip");
                }
            }
        }
    }
    out
}

pub(crate) struct VlmDedupEntry {
    created: Instant,
    primary_box: Option<[f64; 4]>,
    confirmed: bool,
    description: Value,
    reason: Option<String>,
    risk_level: Option<String>,
    vlm_confidence: Option<f64>,
    scene_tags: Vec<String>,
}

/// Bounded short-term stream-level cache to avoid hammering the VLM on identical static scenes.
/// Controlled by `OMNI_VLM_DEDUP_SEC` (default 12s, `0` disables). Never applies without `stream_id`.
#[derive(Default)]
pub(crate) struct VlmReviewCache {
    entries: HashMap<String, VlmDedupEntry>,
}

impl VlmReviewCache {
    const MAX_ENTRIES: usize = 512;

    fn window() -> Duration {
        let secs = std::env::var("OMNI_VLM_DEDUP_SEC")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(12);
        Duration::from_secs(secs.min(120))
    }

    fn get(&mut self, key: &str, primary_box: Option<[f64; 4]>) -> Option<&VlmDedupEntry> {
        let window = Self::window();
        if window.is_zero() {
            return None;
        }
        let expired = self
            .entries
            .get(key)
            .is_some_and(|e| e.created.elapsed() > window);
        if expired {
            self.entries.remove(key);
            return None;
        }
        let entry = self.entries.get(key)?;
        match (entry.primary_box, primary_box) {
            (Some(a), Some(b)) if box_iou(&a, &b) >= 0.65 => Some(entry),
            (None, None) => Some(entry),
            _ => None,
        }
    }

    fn insert(&mut self, key: String, entry: VlmDedupEntry) {
        let window = Self::window();
        if window.is_zero() {
            return;
        }
        if self.entries.len() >= Self::MAX_ENTRIES {
            self.entries.retain(|_, v| v.created.elapsed() <= window);
            if self.entries.len() >= Self::MAX_ENTRIES
                && let Some(oldest_key) = self
                    .entries
                    .iter()
                    .min_by_key(|(_, v)| v.created)
                    .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_key);
            }
        }
        self.entries.insert(key, entry);
    }
}

fn parse_box(val: &Value) -> Option<[f64; 4]> {
    let arr = val.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    let coords = [
        arr[0].as_f64()?,
        arr[1].as_f64()?,
        arr[2].as_f64()?,
        arr[3].as_f64()?,
    ];
    if coords.iter().all(|v| v.is_finite()) && coords[2] > coords[0] && coords[3] > coords[1] {
        Some(coords)
    } else {
        None
    }
}

fn box_iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (area_a + area_b - inter).max(f64::EPSILON)
}

fn select_diverse_crop_boxes(dets: &[Value], max_crops: usize) -> Vec<Value> {
    let mut ranked: Vec<(f64, [f64; 4], &Value)> = dets
        .iter()
        .filter_map(|d| {
            let bval = d.get("box")?;
            let coords = parse_box(bval)?;
            let score = d.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            Some((score, coords, bval))
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut chosen: Vec<[f64; 4]> = Vec::with_capacity(max_crops);
    let mut out: Vec<Value> = Vec::with_capacity(max_crops);
    for (_, coords, bval) in ranked {
        if chosen.len() >= max_crops {
            break;
        }
        if chosen.iter().all(|c| box_iou(c, &coords) < 0.5) {
            chosen.push(coords);
            out.push(bval.clone());
        }
    }
    out
}

pub(crate) fn format_detections_compact(val: &Value) -> String {
    let Some(dets) = val.as_array() else {
        return val.to_string();
    };
    if dets.is_empty() {
        return String::new();
    }
    let mut lines = Vec::with_capacity(dets.len().min(12));
    for (idx, d) in dets.iter().take(12).enumerate() {
        let label = d["label"].as_str().unwrap_or("unknown");
        let mut parts = vec![format!("{}. {label}", idx + 1)];
        if let Some(sc) = d["score"].as_f64().filter(|v| v.is_finite()) {
            parts.push(format!("{}%", (sc.clamp(0.0, 1.0) * 100.0).round() as i64));
        }
        if let Some(b) = d.get("box").and_then(parse_box) {
            parts.push(format!(
                "[{},{},{},{}]",
                b[0].round() as i64,
                b[1].round() as i64,
                b[2].round() as i64,
                b[3].round() as i64
            ));
        }
        if let Some(dwell) = d["dwell_sec"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            parts.push(format!("停留{dwell:.1}s"));
        }
        lines.push(parts.join(" "));
    }
    if dets.len() > 12 {
        lines.push(format!("...共{}个目标", dets.len()));
    }
    lines.join("\n")
}

pub(crate) fn normalize_scene_tags(raw: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_tag = |s: &str| {
        if out.len() >= 12 {
            return;
        }
        let cleaned: String = s
            .trim()
            .trim_matches(|c| matches!(c, '"' | '\'' | '[' | ']'))
            .trim()
            .chars()
            .take(24)
            .collect();
        if cleaned.is_empty() || out.iter().any(|x: &String| x == &cleaned) {
            return;
        }
        out.push(cleaned);
    };
    match raw {
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_tag(s);
                }
            }
        }
        Some(Value::String(text)) => {
            for part in text.split(|c: char| {
                matches!(c, ',' | '，' | '、' | ';' | '；' | '\n' | '\r' | '｜' | '|')
            }) {
                push_tag(part);
            }
        }
        _ => {}
    }
    out
}

fn vlm_dedup_key(
    stream_id: &str,
    model: &str,
    prompt: &str,
    state: &Value,
) -> (String, Option<[f64; 4]>) {
    let mut labels: Vec<String> = state["detections"]
        .as_array()
        .map(|dets| {
            dets.iter()
                .filter_map(|d| d["label"].as_str().map(|s| s.trim().to_ascii_lowercase()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    labels.sort();
    labels.dedup();
    let primary_box = state["detections"].as_array().and_then(|dets| {
        dets.iter()
            .filter_map(|d| {
                let b = parse_box(d.get("box")?)?;
                let sc = d.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                Some((sc, b))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, b)| b)
    });
    let key = format!(
        "{stream_id}\0{model}\0{}\0{}",
        prompt.trim(),
        labels.join(",")
    );
    (key, primary_box)
}

const VLM_REVIEW_SYSTEM_PROMPT: &str = "你是工业安防视觉复核专家。请严格遵循：\n\
1. 一切以画面真实视觉事实为准，不得盲信小模型检测标签。\n\
2. 警惕误报：排查海报/广告牌人物、显示器/电视屏幕画面、玻璃/水面倒影、树影/灯光阴影、正常办公或生活场景（如拿手机、穿白衣、坐着看电脑）。\n\
3. 若提示中包含【历史防误报记忆】且当前场景匹配，必须判 confirmed=false。\n\
4. 仅输出单个合法 JSON 对象，字段：confirmed(bool), description(简洁中文,≤40字), reason(简短依据,≤40字), risk_level(low|medium|high), confidence(0~1), scene_tags(逗号分隔的3~6个不重复中文短标签，每个≤6字，总长≤36字，严禁重复词，模糊时只写“模糊”)。";

const VLM_REVIEW_RETRY_SYSTEM_PROMPT: &str = "你是工业安防视觉复核专家。仅输出单个合法 JSON 对象，严禁重复词语，字段：confirmed(bool), description(简洁中文,≤30字), reason(简短依据,≤30字), risk_level(low|medium|high), confidence(0~1)。";

pub(crate) struct QueuedTrigger {
    pub stream_id: String,
    pub pipeline_id: String,
    pub algorithm_id: Option<String>,
    pub priority: f64,
    pub input: Value,
    pub request_id: String,
}

#[derive(Default)]
pub(crate) struct TriggerQueue {
    items: Mutex<Vec<QueuedTrigger>>,
    notify: tokio::sync::Notify,
}

impl TriggerQueue {
    pub const CAPACITY: usize = 64;

    pub fn push(&self, item: QueuedTrigger) -> bool {
        let mut guard = match self.items.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };
        // Deduplicate same stream in queue by keeping higher priority / newer frame
        if let Some(pos) = guard.iter().position(|x| x.stream_id == item.stream_id) {
            guard[pos] = item;
            self.notify.notify_one();
            return true;
        }
        let mut dropped = false;
        if guard.len() >= Self::CAPACITY {
            if let Some((min_idx, min_item)) = guard
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.priority.total_cmp(&b.priority))
            {
                if item.priority <= min_item.priority {
                    return false;
                }
                guard.remove(min_idx);
                dropped = true;
            }
        }
        guard.push(item);
        self.notify.notify_one();
        !dropped
    }

    pub fn pop_highest(&self) -> Option<QueuedTrigger> {
        let mut guard = self.items.lock().ok()?;
        let (idx, _) = guard
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.priority.total_cmp(&b.priority))?;
        Some(guard.remove(idx))
    }

    pub async fn notified(&self) {
        self.notify.notified().await;
    }
}

fn repair_json_candidate(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_string = false;
    let mut escaped = false;
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if in_string {
            if escaped {
                escaped = false;
                if ch == '\'' {
                    out.push('\'');
                } else {
                    out.push('\\');
                    out.push(ch);
                }
            } else if ch == '\\' {
                escaped = true;
            } else {
                if ch == '"' {
                    in_string = false;
                }
                out.push(ch);
            }
        } else {
            if ch == '"' {
                in_string = true;
                out.push(ch);
            } else if ch == ',' {
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < chars.len() && matches!(chars[j], '}' | ']') {
                    i += 1;
                    continue;
                }
                out.push(ch);
            } else {
                out.push(ch);
            }
        }
        i += 1;
    }
    if escaped {
        out.push('\\');
    }
    out
}

fn try_parse_json_object(s: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(s)
        && v.is_object()
    {
        return Some(v);
    }
    let repaired = repair_json_candidate(s);
    if repaired != s
        && let Ok(v) = serde_json::from_str::<Value>(&repaired)
        && v.is_object()
    {
        return Some(v);
    }
    None
}

fn collect_json_objects_with_raw(trimmed: &str) -> Vec<(&str, Value)> {
    let mut found = Vec::new();
    if let Some(v) = try_parse_json_object(trimmed) {
        found.push((trimmed, v));
        return found;
    }
    // Extract fenced markdown code blocks cleanly without clobbering prose
    let mut rest = trimmed;
    while let Some(open) = rest.find("```") {
        let after_ticks = &rest[open + 3..];
        let body = match after_ticks.find('\n') {
            Some(nl) => &after_ticks[nl + 1..],
            None => after_ticks,
        };
        let candidate = match body.find("```") {
            Some(close) => body[..close].trim(),
            None => body.trim(),
        };
        if let Some(v) = try_parse_json_object(candidate) {
            found.push((candidate, v));
        }
        match body.find("```") {
            Some(close) => rest = &body[close + 3..],
            None => break,
        }
    }
    // Balanced `{...}` scan respecting JSON strings and escapes
    let mut depth = 0usize;
    let mut start = None;
    let mut in_string = false;
    let mut escaped = false;
    for (idx, ch) in trimmed.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => {
                if depth == 0 {
                    start = Some(idx);
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0
                    && let Some(s) = start.take()
                    && let slice = &trimmed[s..=idx]
                    && let Some(v) = try_parse_json_object(slice)
                {
                    found.push((slice, v));
                }
            }
            _ => {}
        }
    }
    found
}

fn collect_json_objects(trimmed: &str) -> Vec<Value> {
    collect_json_objects_with_raw(trimmed)
        .into_iter()
        .map(|(_, v)| v)
        .collect()
}

fn pick_best_vlm_object_with_raw(candidates: Vec<(&str, Value)>) -> Option<(&str, Value)> {
    if let Some((raw, v)) = candidates
        .iter()
        .find(|(_, v)| v.get("confirmed").is_some())
        .cloned()
    {
        return Some((raw, v));
    }
    candidates.into_iter().next()
}

fn pick_best_vlm_object(candidates: Vec<Value>) -> Option<Value> {
    if let Some(v) = candidates
        .iter()
        .find(|v| v.get("confirmed").is_some())
        .cloned()
    {
        return Some(v);
    }
    candidates.into_iter().next()
}

pub(crate) fn parse_vlm_json(text: &str) -> anyhow::Result<Value> {
    let trimmed = text.trim();
    if let Some(end_think) = trimmed.rfind("</think>") {
        let after = trimmed[end_think + "</think>".len()..].trim();
        if !after.is_empty()
            && let Some(v) = pick_best_vlm_object(collect_json_objects(after))
        {
            return Ok(v);
        }
    }
    if let Some(v) = pick_best_vlm_object(collect_json_objects(trimmed)) {
        return Ok(v);
    }
    anyhow::bail!("VLM response did not contain valid JSON object")
}

/// Skip whitespace and return remaining slice.
fn skip_ws(s: &str) -> &str {
    s.trim_start_matches([' ', '\t', '\n', '\r'])
}

/// Parse a complete JSON string literal at the start of `s`.
/// Returns `Ok(Some((decoded, rest)))` when complete, `Ok(None)` when truncated at EOF,
/// and `Err(())` when syntactically malformed.
fn scan_json_string(s: &str) -> Result<Option<(String, &str)>, ()> {
    let rest = s.strip_prefix('"').ok_or(())?;
    let mut i = 0usize;
    let bytes = rest.as_bytes();
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    return Ok(None);
                }
                match bytes[i] {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => i += 1,
                    b'u' => {
                        if i + 4 >= bytes.len() {
                            return Ok(None);
                        }
                        if !bytes[i + 1..=i + 4].iter().all(|b| b.is_ascii_hexdigit()) {
                            return Err(());
                        }
                        i += 5;
                    }
                    _ => return Err(()),
                }
            }
            b'"' => {
                let raw = &s[..=i + 1];
                let decoded: String = serde_json::from_str(raw).map_err(|_| ())?;
                return Ok(Some((decoded, &rest[i + 1..])));
            }
            b if b < 0x20 => return Err(()),
            _ => {
                let ch = rest[i..].chars().next().ok_or(())?;
                i += ch.len_utf8();
            }
        }
    }
    Ok(None)
}

/// Decode the complete prefix of a truncated JSON string (after the opening `"`),
/// stopping before any trailing incomplete escape sequence.
fn decode_truncated_string_prefix(after_quote: &str) -> String {
    let mut out = String::new();
    let mut chars = after_quote.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            break;
        }
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some('b') => out.push('\x08'),
                Some('f') => out.push('\x0c'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('u') => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        if let Some(h) = chars.next() {
                            hex.push(h);
                        }
                    }
                    if hex.len() == 4
                        && let Ok(code) = u32::from_str_radix(&hex, 16)
                        && let Some(c) = char::from_u32(code)
                    {
                        out.push(c);
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        } else if (ch as u32) < 0x20 {
            break;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Scan a single complete JSON value at the start of `s`.
/// Returns `Ok(Some((value, rest)))` if complete, `Ok(None)` if truncated at EOF,
/// or `Err(())` if malformed.
fn scan_json_value(s: &str) -> Result<Option<(Value, &str)>, ()> {
    let s = skip_ws(s);
    if s.is_empty() {
        return Ok(None);
    }
    let first = s.as_bytes()[0];
    match first {
        b'"' => match scan_json_string(s)? {
            Some((v, rest)) => Ok(Some((Value::String(v), rest))),
            None => Ok(None),
        },
        b't' => {
            if let Some(rest) = s.strip_prefix("true") {
                Ok(Some((Value::Bool(true), rest)))
            } else if "true".starts_with(s) {
                Ok(None)
            } else {
                Err(())
            }
        }
        b'f' => {
            if let Some(rest) = s.strip_prefix("false") {
                Ok(Some((Value::Bool(false), rest)))
            } else if "false".starts_with(s) {
                Ok(None)
            } else {
                Err(())
            }
        }
        b'n' => {
            if let Some(rest) = s.strip_prefix("null") {
                Ok(Some((Value::Null, rest)))
            } else if "null".starts_with(s) {
                Ok(None)
            } else {
                Err(())
            }
        }
        b'-' | b'0'..=b'9' => {
            let end = s
                .find([',', '}', ']', ' ', '\t', '\n', '\r'])
                .unwrap_or(s.len());
            if end == s.len() {
                // Number ran right to EOF without delimiter -> treat as potentially truncated
                return Ok(None);
            }
            let num_slice = &s[..end];
            let v: Value = serde_json::from_str(num_slice).map_err(|_| ())?;
            Ok(Some((v, &s[end..])))
        }
        b'[' | b'{' => {
            let mut de = serde_json::Deserializer::from_str(s).into_iter::<Value>();
            match de.next() {
                Some(Ok(v)) => Ok(Some((v, &s[de.byte_offset()..]))),
                Some(Err(e)) if e.is_eof() => Ok(None),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

/// Strictly detect duplicate conflicting `confirmed` keys at top-level JSON object.
fn has_conflicting_confirmed_key(raw_obj: &str) -> bool {
    let mut rest = skip_ws(raw_obj);
    let Some(after_open) = rest.strip_prefix('{') else {
        return false;
    };
    rest = skip_ws(after_open);
    let mut seen_confirmed: Option<Value> = None;
    while !rest.is_empty() && !rest.starts_with('}') {
        let Ok(Some((key, after_key))) = scan_json_string(rest) else {
            break;
        };
        rest = skip_ws(after_key);
        let Some(after_colon) = rest.strip_prefix(':') else {
            break;
        };
        let Ok(Some((val, after_val))) = scan_json_value(after_colon) else {
            break;
        };
        if key == "confirmed" {
            if let Some(ref prev) = seen_confirmed
                && prev != &val
            {
                return true;
            }
            seen_confirmed = Some(val);
        }
        rest = skip_ws(after_val);
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = skip_ws(after_comma);
        } else {
            break;
        }
    }
    false
}

/// Strictly recover a VLM review object ONLY when the JSON was truncated inside the
/// optional trailing `scene_tags` string while all required fields (`confirmed` as bool
/// and `description` as non-empty string) are already complete, valid, and unambiguous.
fn recover_truncated_vlm_review(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    let body = if let Some(end_think) = trimmed.rfind("</think>") {
        let after = trimmed[end_think + "</think>".len()..].trim();
        if !after.is_empty() { after } else { trimmed }
    } else {
        trimmed
    };
    let candidate = if let Some(after_ticks) = body.strip_prefix("```") {
        let inner = {
            let nl = after_ticks.find('\n')?;
            &after_ticks[nl + 1..]
        };
        inner.strip_suffix("```").unwrap_or(inner).trim()
    } else {
        body
    };
    let mut rest = skip_ws(candidate.strip_prefix('{')?);
    let mut fields = serde_json::Map::new();
    let mut truncated_scene_tags: Option<String> = None;

    while !rest.is_empty() {
        let (key, after_key) = match scan_json_string(rest) {
            Ok(Some(pair)) => pair,
            // Truncated inside key name or malformed -> fail safely
            _ => return None,
        };
        rest = skip_ws(after_key);
        rest = skip_ws(rest.strip_prefix(':')?);

        if key == "scene_tags" && rest.starts_with('"') {
            match scan_json_string(rest) {
                Ok(Some((val, after_val))) => {
                    fields.insert(key, Value::String(val));
                    rest = skip_ws(after_val);
                    if let Some(after_comma) = rest.strip_prefix(',') {
                        rest = skip_ws(after_comma);
                        continue;
                    }
                    // Complete object after scene_tags shouldn't reach recovery, reject ambiguity
                    return None;
                }
                Ok(None) => {
                    let prefix = decode_truncated_string_prefix(&rest[1..]);
                    // Drop the potentially cut-off trailing tag after the last delimiter
                    let safe_prefix = match prefix.rfind(|c: char| {
                        matches!(c, ',' | '，' | '、' | ';' | '；' | '\n' | '\r' | '｜' | '|')
                    }) {
                        Some(pos) => prefix[..pos].trim().to_owned(),
                        None => String::new(),
                    };
                    truncated_scene_tags = Some(safe_prefix);
                    break;
                }
                Err(()) => return None,
            }
        }

        let (val, after_val) = match scan_json_value(rest) {
            Ok(Some(pair)) => pair,
            // Any non-scene_tags field truncated or malformed -> reject so retry/error runs
            _ => return None,
        };
        if let Some(prev) = fields.get(&key)
            && prev != &val
        {
            // Conflicting duplicate key -> ambiguous, reject
            return None;
        }
        fields.insert(key, val);
        rest = skip_ws(after_val);
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = skip_ws(after_comma);
            continue;
        }
        return None;
    }

    let safe_tags = truncated_scene_tags?;
    // Required fields must be strictly complete, typed, and non-empty
    if !matches!(fields.get("confirmed"), Some(Value::Bool(_))) {
        return None;
    }
    if !matches!(fields.get("description"), Some(Value::String(s)) if !s.trim().is_empty()) {
        return None;
    }
    if let Some(r) = fields.get("reason")
        && !r.is_string()
    {
        return None;
    }
    if let Some(rl) = fields.get("risk_level")
        && !matches!(rl.as_str(), Some("low" | "medium" | "high"))
    {
        return None;
    }
    if let Some(c) = fields.get("confidence")
        && !matches!(c.as_f64(), Some(n) if n.is_finite())
    {
        return None;
    }

    let normalized = normalize_scene_tags(Some(&Value::String(safe_tags)));
    if !normalized.is_empty() {
        fields.insert("scene_tags".to_owned(), json!(normalized));
    }
    Some(Value::Object(fields))
}

fn coerce_vlm_confirmed(val: &Value) -> Option<bool> {
    val.as_bool()
        .or_else(|| {
            val.as_str()
                .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" => Some(true),
                    "false" | "0" | "no" => Some(false),
                    _ => None,
                })
        })
        .or_else(|| {
            val.as_i64().and_then(|n| match n {
                1 => Some(true),
                0 => Some(false),
                _ => None,
            })
        })
}

/// Parse VLM review JSON strictly, never falling back into `<think>...</think>` examples.
/// Complete JSON requires valid `confirmed` (bool or protocol-compatible bool) and non-empty
/// string `description`, and rejects conflicting duplicate `confirmed` keys (including fenced
/// or prose-prefixed objects). Truncated recovery is restricted solely to a truncated trailing
/// `scene_tags` string when `confirmed` (strict bool) and non-empty `description` are complete.
/// Returns `(parsed_object, recovered_from_truncation)`.
pub(crate) fn parse_vlm_review_json(text: &str) -> anyhow::Result<(Value, bool)> {
    let trimmed = text.trim();
    // Only inspect content after the last </think> tag so echoed examples inside <think> never leak
    let candidate = if let Some(end_think) = trimmed.rfind("</think>") {
        let after = trimmed[end_think + "</think>".len()..].trim();
        if after.is_empty() {
            anyhow::bail!("VLM response ended inside thinking block without final JSON");
        }
        after
    } else {
        trimmed
    };
    if let Some((raw_slice, v)) =
        pick_best_vlm_object_with_raw(collect_json_objects_with_raw(candidate))
    {
        if has_conflicting_confirmed_key(raw_slice) {
            anyhow::bail!("VLM response contains conflicting duplicate 'confirmed' keys");
        }
        if coerce_vlm_confirmed(&v["confirmed"]).is_none() {
            anyhow::bail!("VLM response missing valid 'confirmed' boolean");
        }
        if !v["description"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
        {
            anyhow::bail!("VLM response missing non-empty 'description' string");
        }
        return Ok((v, false));
    }
    if let Some(recovered) = recover_truncated_vlm_review(candidate) {
        return Ok((recovered, true));
    }
    anyhow::bail!("VLM response did not contain valid JSON object")
}

impl App {
    pub fn emit(&self, name: &str, data: Value, target: Option<&str>) -> anyhow::Result<Value> {
        let clean = strip_heavy_images(&data);
        let e = json!({"id":id(),"event":name,"created":now(),"data":clean});
        self.db.put("events", &e)?;
        let _ = self.events.send(e.clone());
        if let Some(hook) = target {
            self.outbox.enqueue(hook, &e)?;
        } else if name != "alert.filtered" {
            self.outbox.publish(&e)?;
        }
        if name == "alert.confirmed" {
            self.db.count("alerts")?;
        }
        Ok(e)
    }
    pub async fn search(&self, kb: &str, q: &str, k: usize) -> anyhow::Result<Vec<Value>> {
        let config = self.db.get("knowledge-bases", kb)?;
        let vectors = self
            .vectors(config["embedding_model"].as_str(), &[q.into()])
            .await?;
        let db = self.db.clone();
        let kb_owned = kb.to_owned();
        let q_owned = q.to_owned();
        let vec0 = vectors.into_iter().next().context("missing query vector")?;
        tokio::task::spawn_blocking(move || {
            SqliteHybridVectorStore(db).search(&kb_owned, &q_owned, &vec0, k)
        })
        .await
        .map_err(|e| anyhow::anyhow!("kb search task failed: {e}"))?
    }
    pub async fn answer(
        &self,
        model: &str,
        prompt: &str,
        state: &Value,
        vision: bool,
    ) -> anyhow::Result<String> {
        self.answer_with_options(model, prompt, state, vision, Value::Null)
            .await
    }
    pub async fn answer_with_options(
        &self,
        model: &str,
        prompt: &str,
        state: &Value,
        vision: bool,
        extra: Value,
    ) -> anyhow::Result<String> {
        Ok(self
            .answer_with_meta(model, prompt, state, vision, extra)
            .await?
            .text)
    }

    pub async fn answer_with_meta(
        &self,
        model: &str,
        prompt: &str,
        state: &Value,
        vision: bool,
        extra: Value,
    ) -> anyhow::Result<omni_core::UnifiedChatResponse> {
        let mut sections = vec![prompt.to_owned()];
        if let Some(sname) = state["stream_name"]
            .as_str()
            .or_else(|| state["stream_id"].as_str())
            .filter(|s| !s.trim().is_empty())
        {
            sections.push(format!("监控点位：{sname}"));
        }
        if let Some(dwell) = state["max_dwell_sec"].as_f64().filter(|d| *d > 0.0) {
            sections.push(format!("目标最长停留时长：{dwell:.1}秒"));
        }
        for (label, key) in [
            ("输入", "query"),
            ("检测", "detections"),
            ("复核", "description"),
            ("参考资料", "citations"),
        ] {
            let val = &state[key];
            let empty = val.is_null()
                || val.as_str().is_some_and(|s| s.trim().is_empty())
                || val.as_array().is_some_and(Vec::is_empty);
            if !empty {
                if vision && key == "detections" {
                    let compact = format_detections_compact(val);
                    if !compact.is_empty() {
                        sections.push(format!("{label}：\n{compact}"));
                    }
                } else {
                    sections.push(format!("{label}：{val}"));
                }
            }
        }
        let text = sections.join("\n");
        let mut content = vec![json!({"type":"text","text":text})];
        if vision {
            let to_data_url = |img: &str| {
                if img.starts_with("data:") {
                    img.to_owned()
                } else {
                    format!("data:image/jpeg;base64,{img}")
                }
            };
            let primary = state["full_image"]
                .as_str()
                .or_else(|| state["image"].as_str());
            if let Some(img) = primary {
                content.push(json!({"type":"image_url","image_url":{"url":to_data_url(img)}}));
            }
            if let Some(crops) = state["crop_images"].as_array() {
                for crop in crops.iter().take(4) {
                    if let Some(c) = crop.as_str() {
                        content
                            .push(json!({"type":"image_url","image_url":{"url":to_data_url(c)}}));
                    }
                }
            }
            if let Some(strip) = state["keyframes_strip"].as_str() {
                content.push(json!({"type":"text","text":"附：触发前后时序关键帧拼接图（左→右按时间顺序），请结合前后变化判断是否为真实持续异常。"}));
                content.push(json!({"type":"image_url","image_url":{"url":to_data_url(strip)}}));
            }
        }
        let mut messages = Vec::with_capacity(2);
        let mut system_prompt: Option<String> = None;
        let mut extra_map = extra.as_object().cloned();
        if let Some(src) = extra_map.as_mut()
            && let Some(sys) = src
                .remove("system")
                .and_then(|v| v.as_str().map(str::to_owned))
            && !sys.trim().is_empty()
        {
            system_prompt = Some(sys);
        }
        if let Some(sys) = system_prompt {
            messages.push(json!({"role": "system", "content": sys}));
        }
        messages.push(json!({"role": "user", "content": content}));
        let mut payload = json!({
            "model": model,
            "messages": messages,
            "max_tokens": 1024,
            "stream": false
        });
        if let (Some(dst), Some(src)) = (payload.as_object_mut(), extra_map.as_ref()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        let response = self.chat(payload).await?;
        let output: omni_core::UnifiedChatResponse = response.json().await?;
        Ok(output)
    }
    pub async fn run(
        &self,
        pipeline: &str,
        input: Value,
        precomputed: Option<String>,
    ) -> anyhow::Result<Value> {
        let p = self.db.get("pipelines", pipeline)?;
        let graph = Graph::parse(&p)?;
        let run_id = id();
        let start = Instant::now();
        let input_snapshot = input.clone();
        let span = tracing::info_span!("pipeline", run_id = %run_id, pipeline_id = %pipeline);
        let executor = Executor {
            app: self,
            precomputed,
            run_id: &run_id,
        };
        let res = graph.run(&executor, input).instrument(span.clone()).await;
        let duration_ms = start.elapsed().as_millis() as u64;
        match res {
            Ok(mut result) => {
                result["pipeline_id"] = json!(pipeline);
                result["run_id"] = json!(run_id);

                // Persist evidence images & create structured Alert record BEFORE stripping heavy images
                if let Ok(Some(alert)) =
                    self.record_pipeline_alert(pipeline, &run_id, &input_snapshot, &result)
                {
                    result["alert_id"] = alert["id"].clone();
                    result["evidence"] = alert["evidence"].clone();
                    if !alert["evidence_urls"].is_null() {
                        result["evidence_urls"] = alert["evidence_urls"].clone();
                    }
                    result["triage_result"] = alert["triage_result"].clone();
                    result["risk_level"] = alert["risk_level"].clone();
                    for k in [
                        "tenant_id",
                        "external_id",
                        "stream_external_id",
                        "region",
                        "metadata",
                    ] {
                        if !alert[k].is_null() {
                            result[k] = alert[k].clone();
                        }
                    }
                } else {
                    for k in [
                        "tenant_id",
                        "external_id",
                        "stream_external_id",
                        "region",
                        "metadata",
                    ] {
                        if !input_snapshot[k].is_null() && result[k].is_null() {
                            result[k] = input_snapshot[k].clone();
                        }
                    }
                }

                let obj = result.as_object_mut().context("object")?;
                obj.remove("image");
                obj.remove("full_image");
                obj.remove("crop_images");
                obj.remove("keyframes_strip");
                let persisted = strip_heavy_images(&result);
                self.db.put(
                    "runs",
                    &json!({"id":run_id,"created":now(),"result":persisted}),
                )?;
                if persisted["filtered"] == true {
                    self.emit("alert.filtered", persisted.clone(), None)?;
                } else if persisted["confirmed"] == true
                    && persisted["trace"]
                        .as_array()
                        .is_some_and(|a| a.iter().any(|step| step["type"] == "vlm_analyze"))
                {
                    self.emit("alert.confirmed", persisted.clone(), None)?;
                }
                if persisted["filtered"] != true {
                    self.emit("pipeline.completed", persisted.clone(), None)?;
                }
                let _enter = span.enter();
                tracing::info!(
                    duration_ms,
                    filtered = persisted["filtered"].as_bool().unwrap_or(false),
                    confirmed = persisted["confirmed"].as_bool().unwrap_or(false),
                    "pipeline run completed"
                );
                Ok(result)
            }
            Err(e) => {
                let _enter = span.enter();
                tracing::error!(
                    duration_ms,
                    error = %e,
                    "pipeline run failed"
                );
                let fail = json!({"id":run_id,"pipeline_id":pipeline,"created":now(),"error":format!("{e:#}")});
                self.db.put("runs", &fail)?;
                self.emit("pipeline.failed", fail, None)?;
                Err(e)
            }
        }
    }
    pub(crate) async fn execute_roi_crop(
        &self,
        state: &mut Value,
        max_crops: usize,
        pad_ratio: f64,
        keep_full: bool,
    ) {
        let source_img = state["full_image"]
            .as_str()
            .or_else(|| state["image"].as_str())
            .map(str::to_owned);
        let Some(img_str) = source_img else {
            return;
        };
        if state["full_image"].is_null() {
            state["full_image"] = json!(img_str);
        }
        let limit = max_crops.clamp(1, 4);
        let boxes = state["detections"]
            .as_array()
            .map(|dets| select_diverse_crop_boxes(dets, limit))
            .unwrap_or_default();
        if boxes.is_empty() {
            return;
        }
        let pad = pad_ratio.clamp(0.0, 0.5);
        let mut crops: Vec<Value> = Vec::new();
        // Fast path: single round-trip batch crop
        if let Ok(batch) = self
            .call_with_timeout(
                &Value::Null,
                "/crop/batch",
                json!({
                    "image": img_str,
                    "boxes": boxes,
                    "pad_ratio": pad,
                    "max_side": 384,
                }),
                Duration::from_secs(10),
            )
            .await
            && let Some(images) = batch["images"].as_array()
        {
            for img in images.iter().take(limit) {
                if img.is_string() {
                    crops.push(img.clone());
                }
            }
        }
        // Smooth fallback to sequential /crop when worker lacks /crop/batch (e.g. 404 or error)
        if crops.is_empty() {
            for bx in boxes {
                if let Ok(crop) = self
                    .call_with_timeout(
                        &Value::Null,
                        "/crop",
                        json!({"image": img_str, "box": bx, "pad_ratio": pad, "max_side": 384}),
                        Duration::from_secs(8),
                    )
                    .await
                    && crop["image"].is_string()
                {
                    crops.push(crop["image"].clone());
                }
            }
        }
        if !crops.is_empty() {
            if !keep_full {
                state["image"] = crops[0].clone();
            }
            state["crop_images"] = Value::Array(crops);
        }
    }

    pub(crate) async fn execute_vlm_review(
        &self,
        model: &str,
        prompt: &str,
        state: &mut Value,
    ) -> anyhow::Result<u64> {
        let model_spec = self.db.get("models", model)?;
        self.ensure_model_enabled(&model_spec)?;
        self.ensure_model_supports_vision(&model_spec)?;

        let stream_id = state["stream_id"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let algo_id = state["algorithm_id"].as_str().filter(|s| !s.is_empty());
        let memories = self.negative_memories_for(stream_id.as_deref(), algo_id);
        let mut base_prompt = prompt.to_owned();
        if !memories.is_empty() {
            base_prompt.push_str("\n\n【历史防误报记忆（以下场景已被人工确认为误报，若匹配请判 confirmed=false）】\n");
            for (i, m) in memories.iter().enumerate() {
                base_prompt.push_str(&format!("{}. {m}\n", i + 1));
            }
        }

        // Short-term stream-level dedup cache for repeated identical static scenes
        let dedup_info = stream_id
            .as_deref()
            .filter(|_| !VlmReviewCache::window().is_zero())
            .map(|sid| vlm_dedup_key(sid, model, &base_prompt, state));
        // Wait for identical in-flight reviews before looking up the result or taking a
        // global VLM slot. Different boxes can still run concurrently. On error or
        // cancellation the guard drops without publishing a result, so a waiter retries.
        let _review_guard = if let Some((key, primary_box)) = &dedup_info {
            let lock_key = format!("{key}\0{primary_box:?}");
            Some(self.vlm_review_locks.lock_for(&lock_key).await)
        } else {
            None
        };
        if let Some((ref key, primary_box)) = dedup_info
            && let Ok(mut cache) = self.vlm_review_cache.lock()
            && let Some(hit) = cache.get(key, primary_box)
        {
            state["confirmed"] = json!(hit.confirmed);
            state["description"] = hit.description.clone();
            if let Some(ref reason) = hit.reason {
                state["reason"] = json!(reason);
            }
            if let Some(ref rl) = hit.risk_level {
                state["risk_level"] = json!(rl);
            }
            if let Some(conf) = hit.vlm_confidence {
                state["vlm_confidence"] = json!(conf);
            }
            if !hit.scene_tags.is_empty() {
                state["scene_tags"] = json!(hit.scene_tags);
            }
            state["vlm_model"] = json!(model);
            state["vlm_latency_ms"] = json!(0);
            state["vlm_input_tokens"] = json!(0);
            state["vlm_output_tokens"] = json!(0);
            state["vlm_dedup_hit"] = json!(true);
            return Ok(0);
        }

        let _vlm_permit = self
            .vlm_semaphore
            .acquire()
            .await
            .map_err(|_| anyhow::anyhow!("vlm concurrency limiter closed"))?;
        let vlm_started = Instant::now();
        let opts = json!({
            "system": VLM_REVIEW_SYSTEM_PROMPT,
            "max_tokens": 320,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "vlm_review",
                    "strict": false,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "confirmed": { "type": "boolean" },
                            "description": { "type": "string" },
                            "reason": { "type": "string" },
                            "risk_level": { "type": "string", "enum": ["low", "medium", "high"] },
                            "confidence": { "type": "number" },
                            "scene_tags": { "type": "string", "maxLength": 60 }
                        },
                        "required": ["confirmed", "description"]
                    }
                }
            },
            "reasoning_effort": "none",
            "temperature": 0.1
        });
        let resp = self
            .answer_with_meta(model, &base_prompt, state, true, opts)
            .await?;
        let mut total_input_tokens = resp.input_tokens;
        let mut total_output_tokens = resp.output_tokens;
        let (result, recovered_truncation) = match parse_vlm_review_json(&resp.text) {
            Ok((v, recovered)) => {
                if recovered {
                    tracing::warn!(
                        model = %model,
                        "vlm_analyze recovered complete required fields after truncated scene_tags"
                    );
                }
                (v, recovered)
            }
            Err(first_err) => {
                let preview: String = resp.text.trim().chars().take(240).collect();
                tracing::warn!(
                    model = %model,
                    raw_preview = %preview,
                    error = %first_err,
                    "vlm_analyze response invalid, retrying once without scene_tags"
                );
                let retry_opts = json!({
                    "system": VLM_REVIEW_RETRY_SYSTEM_PROMPT,
                    "max_tokens": 180,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "vlm_review_compact",
                            "strict": false,
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "confirmed": { "type": "boolean" },
                                    "description": { "type": "string" },
                                    "reason": { "type": "string" },
                                    "risk_level": { "type": "string", "enum": ["low", "medium", "high"] },
                                    "confidence": { "type": "number" }
                                },
                                "required": ["confirmed", "description"]
                            }
                        }
                    },
                    "reasoning_effort": "none",
                    "temperature": 0.1
                });
                let retry_resp = self
                    .answer_with_meta(model, &base_prompt, state, true, retry_opts)
                    .await?;
                total_input_tokens = total_input_tokens.saturating_add(retry_resp.input_tokens);
                total_output_tokens = total_output_tokens.saturating_add(retry_resp.output_tokens);
                match parse_vlm_review_json(&retry_resp.text) {
                    Ok((v, _)) => (v, false),
                    Err(retry_err) => {
                        let retry_preview: String =
                            retry_resp.text.trim().chars().take(240).collect();
                        tracing::warn!(
                            model = %model,
                            raw_preview = %retry_preview,
                            error = %retry_err,
                            "vlm_analyze retry response did not contain valid JSON object"
                        );
                        return Err(retry_err);
                    }
                }
            }
        };
        let vlm_latency_ms = vlm_started.elapsed().as_millis() as u64;
        if recovered_truncation {
            state["vlm_scene_tags_truncated"] = json!(true);
        }
        let confirmed =
            coerce_vlm_confirmed(&result["confirmed"]).context("expected boolean confirmed")?;
        let description = result["description"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .map(Value::String)
            .context("expected non-empty string description")?;
        let reason = result["reason"].as_str().map(str::to_owned);
        let risk_level = result["risk_level"]
            .as_str()
            .filter(|rl| matches!(*rl, "low" | "medium" | "high"))
            .map(str::to_owned);
        let vlm_confidence = result["confidence"].as_f64().map(|c| c.clamp(0.0, 1.0));
        let scene_tags = normalize_scene_tags(result.get("scene_tags"));

        state["confirmed"] = json!(confirmed);
        state["description"] = description.clone();
        if let Some(ref r) = reason {
            state["reason"] = json!(r);
        }
        if let Some(ref rl) = risk_level {
            state["risk_level"] = json!(rl);
        }
        if let Some(conf) = vlm_confidence {
            state["vlm_confidence"] = json!(conf);
        }
        if !scene_tags.is_empty() {
            state["scene_tags"] = json!(scene_tags);
        }
        state["vlm_model"] = json!(model);
        state["vlm_latency_ms"] = json!(vlm_latency_ms);
        state["vlm_input_tokens"] = json!(total_input_tokens);
        state["vlm_output_tokens"] = json!(total_output_tokens);

        if let Some((key, primary_box)) = dedup_info
            && let Ok(mut cache) = self.vlm_review_cache.lock()
        {
            cache.insert(
                key,
                VlmDedupEntry {
                    created: Instant::now(),
                    primary_box,
                    confirmed,
                    description,
                    reason,
                    risk_level,
                    vlm_confidence,
                    scene_tags,
                },
            );
        }
        Ok(vlm_latency_ms)
    }

    pub async fn execute_stream_trigger(
        &self,
        stream: &Value,
        mut state: Value,
    ) -> anyhow::Result<Value> {
        let run_id = id();
        let start = Instant::now();
        let sid = stream["id"].as_str().unwrap_or("");
        let analysis_mode = stream["analysis_mode"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if stream["detect_mode"].as_str() == Some("zero_shot") {
                    "large_only"
                } else {
                    "hybrid"
                }
            });
        let engine = state["engine"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                stream["engine_config"]["engine"]
                    .as_str()
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| stream["engine"].as_str().filter(|s| !s.is_empty()))
            .unwrap_or("onnx")
            .to_owned();
        let active_plugins: Vec<String> = state["active_plugins"]
            .as_array()
            .or_else(|| stream["plugins"].as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        if let Some(s) = item.as_str() {
                            Some(s.to_owned())
                        } else if item["enabled"].as_bool().unwrap_or(true) {
                            item["plugin"].as_str().map(str::to_owned)
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let small_score = state["score"].as_f64().unwrap_or(0.0);
        state["analysis_mode"] = json!(analysis_mode);
        state["engine"] = json!(engine);
        state["active_plugins"] = json!(active_plugins);
        let input_snapshot = state.clone();

        let span = tracing::info_span!(
            "stream_analysis",
            run_id = %run_id,
            stream_id = %sid,
            analysis_mode = %analysis_mode
        );

        let vlm_cfg = &stream["vlm_review"];
        let mut trace: Vec<Value> = Vec::new();
        let mut filtered = false;

        let exec_res: anyhow::Result<()> = async {
            match analysis_mode {
                "small_only" => {
                    trace.push(json!({
                        "id": "small_infer",
                        "type": "algorithm",
                        "duration_ms": 0,
                        "output": {
                            "engine": engine,
                            "plugins": active_plugins,
                            "score": small_score,
                            "detection_count": state["detections"].as_array().map_or(0, Vec::len),
                        }
                    }));
                    state["trigger_route"] = json!("small_only");
                    filtered = false;
                }
                "large_only" => {
                    let model = vlm_cfg["model"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .or_else(|| admin::pick_default_vlm_model(self))
                        .context("no enabled VLM model configured for large_only stream")?;
                    let evidence_mode = vlm_cfg["evidence_mode"]
                        .as_str()
                        .unwrap_or("full_and_temporal");
                    if matches!(evidence_mode, "full" | "full_and_crops")
                        && let Some(obj) = state.as_object_mut()
                    {
                        obj.remove("keyframes_strip");
                    }
                    let prompt = vlm_cfg["prompt"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            stream["zero_shot_prompt"]
                                .as_str()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                        })
                        .or_else(|| state["query"].as_str().map(str::trim).filter(|s| !s.is_empty()))
                        .unwrap_or("请作为现场视觉巡检专家检查画面是否存在安全隐患或异常事件，返回 JSON {confirmed, confidence, risk_level, description, reason}。")
                        .to_owned();
                    let vlm_ms = self.execute_vlm_review(&model, &prompt, &mut state).await?;
                    let confirmed = state["confirmed"].as_bool().unwrap_or(false);
                    filtered = !confirmed;
                    state["trigger_route"] = json!("large_only");
                    state["evidence_mode"] = json!(evidence_mode);
                    trace.push(json!({
                        "id": "vlm_patrol",
                        "type": "vlm_analyze",
                        "duration_ms": vlm_ms,
                        "output": {
                            "model": model,
                            "confirmed": confirmed,
                            "description": state["description"].clone(),
                            "risk_level": state["risk_level"].clone(),
                        }
                    }));
                }
                _ => {
                    // Hybrid mode: small model screening + configurable VLM compounding strategy
                    trace.push(json!({
                        "id": "small_infer",
                        "type": "algorithm",
                        "duration_ms": 0,
                        "output": {
                            "engine": engine,
                            "plugins": active_plugins,
                            "score": small_score,
                            "detection_count": state["detections"].as_array().map_or(0, Vec::len),
                        }
                    }));

                    let trigger_strategy = vlm_cfg["trigger_strategy"]
                        .as_str()
                        .unwrap_or("gray_zone");
                    let low_thres = vlm_cfg["low_threshold"].as_f64().unwrap_or(0.35);
                    let high_thres = vlm_cfg["high_threshold"].as_f64().unwrap_or(0.80);
                    let evidence_mode = vlm_cfg["evidence_mode"]
                        .as_str()
                        .unwrap_or("full_and_crops");
                    let max_crops = vlm_cfg["max_crops"].as_u64().unwrap_or(2).clamp(1, 4) as usize;
                    let pad_ratio = vlm_cfg["pad_ratio"].as_f64().unwrap_or(0.15).clamp(0.0, 0.5);
                    let decision_mode = vlm_cfg["decision_mode"].as_str().unwrap_or("vlm_veto");
                    let vlm_weight = vlm_cfg["vlm_weight"].as_f64().unwrap_or(0.6).clamp(0.0, 1.0);
                    let consensus_thres = vlm_cfg["consensus_threshold"]
                        .as_f64()
                        .unwrap_or(0.6)
                        .clamp(0.0, 1.0);

                    let should_call_vlm: bool;
                    let route_label: &str;

                    match trigger_strategy {
                        "gray_zone" => {
                            if small_score < low_thres {
                                should_call_vlm = false;
                                filtered = true;
                                route_label = "gray_zone_drop";
                            } else if small_score >= high_thres {
                                should_call_vlm = false;
                                filtered = false;
                                route_label = "gray_zone_direct";
                            } else {
                                should_call_vlm = true;
                                route_label = "gray_zone_vlm";
                            }
                        }
                        "by_label" => {
                            let target_labels: Vec<String> = vlm_cfg["trigger_labels"]
                                .as_array()
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|x| x.as_str().map(|s| s.trim().to_ascii_lowercase()))
                                        .filter(|s| !s.is_empty())
                                        .collect()
                                })
                                .unwrap_or_default();
                            let matched = if target_labels.is_empty() {
                                true
                            } else {
                                state["detections"].as_array().is_some_and(|dets| {
                                    dets.iter().any(|d| {
                                        d["label"]
                                            .as_str()
                                            .map(|l| l.trim().to_ascii_lowercase())
                                            .is_some_and(|l| target_labels.contains(&l))
                                    })
                                })
                            };
                            if matched {
                                should_call_vlm = true;
                                route_label = "label_vlm";
                            } else {
                                should_call_vlm = false;
                                filtered = false;
                                route_label = "label_direct";
                            }
                        }
                        _ => {
                            should_call_vlm = true;
                            route_label = "always_vlm";
                        }
                    }

                    state["trigger_route"] = json!(route_label);
                    state["evidence_mode"] = json!(evidence_mode);
                    state["decision_mode"] = json!(decision_mode);
                    trace.push(json!({
                        "id": "route_gate",
                        "type": "condition",
                        "condition": should_call_vlm,
                        "duration_ms": 0,
                        "output": {
                            "strategy": trigger_strategy,
                            "route": route_label,
                            "score": small_score,
                            "low_threshold": low_thres,
                            "high_threshold": high_thres,
                        }
                    }));

                    if should_call_vlm {
                        if matches!(evidence_mode, "full_and_crops" | "all") {
                            let t_crop = Instant::now();
                            self.execute_roi_crop(&mut state, max_crops, pad_ratio, true)
                                .await;
                            let crop_cnt = state["crop_images"].as_array().map_or(0, Vec::len);
                            trace.push(json!({
                                "id": "roi_crop",
                                "type": "roi_crop",
                                "duration_ms": t_crop.elapsed().as_millis() as u64,
                                "output": {"crops_count": crop_cnt, "pad_ratio": pad_ratio}
                            }));
                        }
                        if matches!(evidence_mode, "full" | "full_and_crops")
                            && let Some(obj) = state.as_object_mut()
                        {
                            obj.remove("keyframes_strip");
                        }

                        let model = vlm_cfg["model"]
                            .as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .or_else(|| admin::pick_default_vlm_model(self))
                            .context("no enabled VLM model configured for hybrid stream")?;

                        let custom_prompt = vlm_cfg["prompt"]
                            .as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty());
                        let auto_prompt = build_auto_vlm_prompt(
                            &active_plugins,
                            trigger_strategy,
                            small_score,
                            low_thres,
                            high_thres,
                        );
                        let effective_prompt = custom_prompt.unwrap_or(&auto_prompt);

                        let vlm_ms = self
                            .execute_vlm_review(&model, effective_prompt, &mut state)
                            .await?;
                        let vlm_raw_confirmed = state["confirmed"].as_bool().unwrap_or(false);
                        let vlm_conf = state["vlm_confidence"].as_f64().unwrap_or(0.85);
                        state["vlm_raw_confirmed"] = json!(vlm_raw_confirmed);

                        let final_confirmed = match decision_mode {
                            "vlm_enhance" => {
                                state["confirmed"] = json!(true);
                                true
                            }
                            "consensus" => {
                                let vlm_pos = if vlm_raw_confirmed {
                                    vlm_conf
                                } else {
                                    1.0 - vlm_conf
                                };
                                let fused = ((1.0 - vlm_weight) * small_score
                                    + vlm_weight * vlm_pos)
                                    .clamp(0.0, 1.0);
                                let fused_rounded = (fused * 10_000.0).round() / 10_000.0;
                                let ok = fused_rounded >= consensus_thres;
                                state["fused_score"] = json!(fused_rounded);
                                state["confirmed"] = json!(ok);
                                ok
                            }
                            _ => vlm_raw_confirmed,
                        };
                        filtered = !final_confirmed;

                        trace.push(json!({
                            "id": "vlm_review",
                            "type": "vlm_analyze",
                            "duration_ms": vlm_ms,
                            "output": {
                                "model": model,
                                "decision_mode": decision_mode,
                                "vlm_raw_confirmed": vlm_raw_confirmed,
                                "confirmed": final_confirmed,
                                "fused_score": state["fused_score"].clone(),
                                "description": state["description"].clone(),
                                "risk_level": state["risk_level"].clone(),
                            }
                        }));
                    }
                }
            }
            Ok(())
        }
        .instrument(span.clone())
        .await;

        let duration_ms = start.elapsed().as_millis() as u64;
        match exec_res {
            Ok(()) => {
                state["pipeline_id"] = json!("");
                state["run_id"] = json!(run_id);
                state["trace"] = json!(trace);
                state["filtered"] = json!(filtered);

                let mut alert_triage = String::new();
                if let Ok(Some(alert)) =
                    self.record_pipeline_alert("", &run_id, &input_snapshot, &state)
                {
                    state["alert_id"] = alert["id"].clone();
                    state["evidence"] = alert["evidence"].clone();
                    if !alert["evidence_urls"].is_null() {
                        state["evidence_urls"] = alert["evidence_urls"].clone();
                    }
                    state["triage_result"] = alert["triage_result"].clone();
                    state["risk_level"] = alert["risk_level"].clone();
                    alert_triage = alert["triage_result"].as_str().unwrap_or("").to_owned();
                    for k in [
                        "tenant_id",
                        "external_id",
                        "stream_external_id",
                        "region",
                        "metadata",
                    ] {
                        if !alert[k].is_null() {
                            state[k] = alert[k].clone();
                        }
                    }
                }

                if let Some(obj) = state.as_object_mut() {
                    obj.remove("image");
                    obj.remove("full_image");
                    obj.remove("crop_images");
                    obj.remove("keyframes_strip");
                }
                let persisted = strip_heavy_images(&state);
                self.db.put(
                    "runs",
                    &json!({"id": run_id, "created": now(), "result": persisted}),
                )?;
                if filtered {
                    self.emit("alert.filtered", persisted.clone(), None)?;
                } else if matches!(alert_triage.as_str(), "confirmed" | "direct_confirmed") {
                    self.emit("alert.confirmed", persisted.clone(), None)?;
                }
                if !filtered {
                    self.emit("pipeline.completed", persisted.clone(), None)?;
                }
                let _enter = span.enter();
                tracing::info!(
                    duration_ms,
                    analysis_mode,
                    route = %persisted["trigger_route"].as_str().unwrap_or(""),
                    filtered,
                    "self-contained stream trigger completed"
                );
                Ok(state)
            }
            Err(e) => {
                let _enter = span.enter();
                tracing::error!(duration_ms, error = %e, "self-contained stream trigger failed");
                let fail = json!({
                    "id": run_id,
                    "stream_id": sid,
                    "pipeline_id": "",
                    "created": now(),
                    "error": format!("{e:#}")
                });
                self.db.put("runs", &fail)?;
                self.emit("pipeline.failed", fail, None)?;
                Err(e)
            }
        }
    }
}

fn build_auto_vlm_prompt(
    plugins: &[String],
    trigger_strategy: &str,
    score: f64,
    low: f64,
    high: f64,
) -> String {
    let mut focus = Vec::new();
    for p in plugins {
        let desc = match p.as_str() {
            "ppe_safety" => "作业人员安全帽与反光背心佩戴合规性",
            "fire_smoke" => "明火与烟雾火灾隐患（排除反光、灯光、蒸汽误报）",
            "intrusion" => "禁区人员或车辆越界入侵行为",
            "defect_inspect" => "产线产品表面划痕与异物缺陷",
            "traffic_count" => "道路人车密度与交通异常",
            "object_detect" => "检出目标的真实性与异常风险",
            other => other,
        };
        focus.push(desc);
    }
    let scope = if focus.is_empty() {
        "画面中的视觉异常与安全风险".to_owned()
    } else {
        focus.join("、")
    };
    let prefix = if trigger_strategy == "gray_zone" {
        format!("当前小模型置信度处于灰区({score:.2}，设定灰区 {low:.2}~{high:.2})，")
    } else {
        format!("当前小模型触发置信度为 {score:.2}，")
    };
    format!(
        "{prefix}请结合提供的画面重点复核【{scope}】是否存在真实异常，返回 JSON {{confirmed, confidence, risk_level, description, reason}}。"
    )
}
struct Executor<'a> {
    app: &'a App,
    precomputed: Option<String>,
    run_id: &'a str,
}
impl NodeExecutor for Executor<'_> {
    async fn execute(&self, node: &Value, state: &mut Value) -> anyhow::Result<()> {
        let app = self.app;
        match field(node, "type")? {
            "algorithm" => {
                let aid = field(node, "algorithm_id")?;
                if self.precomputed.as_deref() != Some(aid) {
                    let out = app.infer(&app.db.get("algorithms", aid)?, state).await?;
                    state
                        .as_object_mut()
                        .context("state")?
                        .extend(out.as_object().context("algorithm response")?.clone());
                    app.emit(
                        "algorithm.detected",
                        json!({"algorithm_id":aid,"score":state["score"],"run_id":self.run_id}),
                        None,
                    )?;
                }
            }
            "roi_crop" => {
                let max_crops = node["max_crops"].as_u64().unwrap_or(2).clamp(1, 4) as usize;
                let pad_ratio = node["pad_ratio"].as_f64().unwrap_or(0.15).clamp(0.0, 0.5);
                let keep_full = node["keep_full_image"].as_bool().unwrap_or(true);
                app.execute_roi_crop(state, max_crops, pad_ratio, keep_full)
                    .await;
            }
            "kb_retrieve" => {
                let query = state["description"]
                    .as_str()
                    .or(state["query"].as_str())
                    .or(state["detections"][0]["label"].as_str())
                    .unwrap_or("安防 质检");
                let hits = app
                    .search(
                        field(node, "kb_id")?,
                        query,
                        node["top_k"].as_u64().unwrap_or(3) as usize,
                    )
                    .await?;
                state["citations"] = json!(hits);
            }
            "vlm_analyze" => {
                let model = field(node, "model")?;
                let base_prompt = node["prompt"]
                    .as_str()
                    .unwrap_or("返回 JSON {confirmed:bool,description:string,reason?:string,risk_level?:low|medium|high,confidence?:0..1}");
                app.execute_vlm_review(model, base_prompt, state).await?;
            }
            "llm_reason" => {
                let _vlm_permit = app
                    .vlm_semaphore
                    .acquire()
                    .await
                    .map_err(|_| anyhow::anyhow!("vlm concurrency limiter closed"))?;
                state["answer"] = json!(
                    app.answer(
                        field(node, "model")?,
                        node["prompt"].as_str().unwrap_or("依据材料回答"),
                        state,
                        false
                    )
                    .await?
                )
            }
            "webhook_push" => {
                let mut data = strip_heavy_images(state);
                data["run_id"] = json!(self.run_id);
                app.emit(
                    node["event"].as_str().unwrap_or("pipeline.push"),
                    data,
                    Some(field(node, "webhook_id")?),
                )?;
            }
            _ => anyhow::bail!("unknown node"),
        }
        Ok(())
    }
}
pub async fn documents(
    State(app): State<App>,
    Path(kb): Path<String>,
    Json(v): Json<Value>,
) -> Api {
    let config = app.db.get("knowledge-bases", &kb)?;
    let title = field(&v, "title")?.to_owned();
    let chunks = Paragraphs {
        size: v["chunk_size"].as_u64().unwrap_or(512) as usize,
        overlap: v["overlap"].as_u64().unwrap_or(48) as usize,
    }
    .split(field(&v, "content")?)?;
    let vectors = app
        .vectors(config["embedding_model"].as_str(), &chunks)
        .await?;
    let doc = id();
    let chunk_count = chunks.len();
    let db = app.db.clone();
    let doc_id = doc.clone();
    tokio::task::spawn_blocking(move || {
        SqliteHybridVectorStore(db).add(&kb, &doc_id, &title, &chunks, &vectors)
    })
    .await
    .map_err(|e| anyhow::anyhow!("kb add task failed: {e}"))??;
    Ok(Json(json!({"id":doc,"chunks":chunk_count})))
}
pub async fn list_documents(State(app): State<App>, Path(kb): Path<String>) -> Api {
    app.db.get("knowledge-bases", &kb)?;
    let db = app.db.clone();
    let docs = tokio::task::spawn_blocking(move || SqliteHybridVectorStore(db).documents(&kb))
        .await
        .map_err(|e| anyhow::anyhow!("kb list task failed: {e}"))??;
    Ok(Json(json!(docs)))
}
pub async fn delete_document(
    State(app): State<App>,
    Path((kb, doc_id)): Path<(String, String)>,
) -> Api {
    app.db.get("knowledge-bases", &kb)?;
    let db = app.db.clone();
    let removed = tokio::task::spawn_blocking(move || {
        SqliteHybridVectorStore(db).delete_document(&kb, &doc_id)
    })
    .await
    .map_err(|e| anyhow::anyhow!("kb delete task failed: {e}"))??;
    if removed == 0 {
        return Err(anyhow::anyhow!("document not found").into());
    }
    Ok(Json(json!({"ok": true, "removed_chunks": removed})))
}
pub async fn chunks(State(app): State<App>, Path(kb): Path<String>) -> Api {
    app.db.get("knowledge-bases", &kb)?;
    let db = app.db.clone();
    let rows = tokio::task::spawn_blocking(move || SqliteHybridVectorStore(db).chunks(&kb))
        .await
        .map_err(|e| anyhow::anyhow!("kb chunks task failed: {e}"))??;
    Ok(Json(json!(rows)))
}
pub async fn search(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(kb): Path<String>,
    uri: axum::extract::OriginalUri,
    Json(v): Json<Value>,
) -> Api {
    user.enforce_allowlist("allowed_kbs", &kb)?;
    let q = field(&v, "query")?;
    let citations = app
        .search(&kb, q, v["top_k"].as_u64().unwrap_or(5) as usize)
        .await?;
    if uri.path().ends_with("/ask") {
        let model = v["model"].as_str().unwrap_or("demo");
        user.enforce_allowlist("allowed_models", model)?;
        let answer = app
            .answer(
                model,
                "结合以下资料回答，并标注出处。",
                &json!({"query":q,"citations":citations}),
                false,
            )
            .await?;
        return Ok(Json(json!({"answer":answer,"citations":citations})));
    }
    Ok(Json(json!(citations)))
}
pub async fn run(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(pid): Path<String>,
    headers: axum::http::HeaderMap,
    Json(mut input): Json<Value>,
) -> Result<Response, Error> {
    user.enforce_allowlist("allowed_pipelines", &pid)?;
    if let Some(obj) = input.as_object_mut()
        && let Some(ref tid) = user.tenant_id
    {
        obj.insert("tenant_id".into(), json!(tid));
    }
    let body_clone = input.clone();
    let route_key = format!("POST:/open/v1/pipelines/{pid}/run");
    let app_c = app.clone();
    idempotency::run_idempotent(
        &app_c,
        &user,
        &route_key,
        &headers,
        &body_clone,
        || async move { Ok(Json(app.run(&pid, input, None).await?)) },
    )
    .await
}
pub async fn job(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    headers: axum::http::HeaderMap,
    Json(v): Json<Value>,
) -> Result<Response, Error> {
    let body_clone = v.clone();
    let app_c = app.clone();
    let user_c = user.clone();
    idempotency::run_idempotent(&app_c, &user_c, "POST:/open/v1/jobs", &headers, &body_clone, || async move {
        let pid = field(&v, "pipeline_id")?.to_owned();
        user.enforce_allowlist("allowed_pipelines", &pid)?;
        app.db.get("pipelines", &pid)?;

        let ephemeral_target = if let Some(cb_url) = v["callback_url"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            admin::validate_url(cb_url)?;
            if let Some(hmap) = v["callback_headers"].as_object() {
                for (k, val) in hmap {
                    if k.trim().is_empty()
                        || omni_webhook::is_reserved_header(k)
                        || !val.is_string()
                    {
                        return Err(Error(
                            StatusCode::BAD_REQUEST,
                            format!("invalid callback_headers entry '{k}'"),
                        ));
                    }
                }
            }
            Some(json!({
                "url": cb_url,
                "format": "json",
                "secret": v["callback_secret"].as_str().unwrap_or(""),
                "headers": v["callback_headers"].clone(),
                "tenant_id": user.tenant_id.clone(),
                "timeout_sec": 10,
                "max_attempts": 8,
            }))
        } else {
            None
        };

        let mut ctx = json!({
            "tenant_id": user.tenant_id.clone().or_else(|| v["tenant_id"].as_str().map(str::to_owned)),
            "external_id": v["external_id"].clone(),
            "metadata": v["metadata"].clone(),
        });
        admin::validate_business_context(&mut ctx)?;

        let permit = app.bg_semaphore.clone().try_acquire_owned().map_err(|_| {
            tracing::warn!(pipeline_id = %pid, owner = %user.id, "background job rejected: concurrency limit reached");
            Error(
                StatusCode::TOO_MANY_REQUESTS,
                "too many concurrent background pipeline jobs".into(),
            )
        })?;
        let job_id = id();
        let mut job = json!({
            "id": job_id,
            "owner": user.id,
            "tenant_id": ctx["tenant_id"],
            "external_id": ctx["external_id"],
            "metadata": ctx["metadata"],
            "status": "pending",
            "created": now(),
            "pipeline_id": pid,
        });
        app.db.put("jobs", &job)?;
        let response = job.clone();

        let mut run_input = v.get("input").cloned().unwrap_or_else(|| json!({}));
        if let Some(obj) = run_input.as_object_mut() {
            for k in ["tenant_id", "external_id", "metadata"] {
                if !ctx[k].is_null() && obj.get(k).is_none_or(Value::is_null) {
                    obj.insert(k.to_owned(), ctx[k].clone());
                }
            }
        }

        let rid = logging::current_request_id().unwrap_or_else(logging::new_request_id);
        let span =
            tracing::info_span!("bg_job", request_id = %rid, job_id = %job_id, pipeline_id = %pid);
        tokio::spawn(
            logging::CURRENT_REQUEST_ID
                .scope(rid, async move {
                    let _permit = permit;
                    let event_name = match app.run(&pid, run_input, None).await {
                        Ok(result) => {
                            job["status"] = json!("completed");
                            job["result"] = strip_heavy_images(&result);
                            "job.completed"
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "background pipeline job failed");
                            job["status"] = json!("failed");
                            job["error"] = json!(format!("{e:#}"));
                            "job.failed"
                        }
                    };
                    if let Err(e) = app.db.put("jobs", &job) {
                        tracing::warn!(error = %e, "job audit write failed");
                        return;
                    }
                    if let Some(target) = ephemeral_target {
                        let ev = json!({
                            "id": id(),
                            "event": event_name,
                            "created": now(),
                            "data": strip_heavy_images(&job),
                        });
                        if let Err(e) = app.outbox.enqueue_ephemeral(target, &ev) {
                            tracing::warn!(error = %e, "ephemeral job callback enqueue failed");
                        }
                    } else if let Err(e) =
                        app.emit(event_name, job, user.app["callback_id"].as_str())
                    {
                        tracing::warn!(error = %e, "job event emit failed");
                    }
                })
                .instrument(span),
        );
        Ok(Json(response))
    })
    .await
}
pub async fn status(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Api {
    let j = app.db.get("jobs", &id)?;
    if !user.is_admin() && j["owner"] != user.id {
        return Err(Error(StatusCode::FORBIDDEN, "forbidden".into()));
    }
    Ok(Json(j))
}
struct ActiveStreamGuard {
    active: Arc<Mutex<HashSet<String>>>,
    stream_id: String,
}
impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        if let Ok(mut set) = self.active.lock() {
            set.remove(&self.stream_id);
        }
    }
}
pub async fn trigger(State(app): State<App>, Json(v): Json<Value>) -> Api {
    let stream = app.db.get("streams", field(&v, "stream_id")?)?;
    let stream_pid = stream["pipeline_id"].as_str().unwrap_or("").trim();
    let req_pid = v["pipeline_id"].as_str().unwrap_or("").trim();
    if stream["running"] != true || stream_pid != req_pid {
        return Err(anyhow::anyhow!("stream inactive").into());
    }
    let sid = field(&stream, "id")?.to_owned();
    let inserted = app
        .active_stream_pipelines
        .lock()
        .map_err(|_| anyhow::anyhow!("active stream lock poisoned"))?
        .insert(sid.clone());
    if !inserted {
        tracing::debug!(
            stream_id = %sid,
            "stream trigger skipped: previous pipeline run still in flight"
        );
        return Ok(Json(json!({"ok": true, "skipped": "in_flight"})));
    }
    let active_guard = ActiveStreamGuard {
        active: app.active_stream_pipelines.clone(),
        stream_id: sid.clone(),
    };
    let pid = stream_pid.to_owned();
    let aid = stream["algorithm_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut trigger_input = v["input"].clone();
    if let Some(obj) = trigger_input.as_object_mut() {
        obj.entry("stream_id".to_owned())
            .or_insert_with(|| json!(sid));
        if let Some(sname) = stream["name"].as_str() {
            obj.entry("stream_name".to_owned())
                .or_insert_with(|| json!(sname));
        }
        if let Some(ref a) = aid {
            obj.entry("algorithm_id".to_owned())
                .or_insert_with(|| json!(a));
        }
        if let Some(tid) = stream["tenant_id"].as_str().filter(|s| !s.is_empty()) {
            obj.entry("tenant_id".to_owned())
                .or_insert_with(|| json!(tid));
        }
        if let Some(eid) = stream["external_id"].as_str().filter(|s| !s.is_empty()) {
            obj.entry("stream_external_id".to_owned())
                .or_insert_with(|| json!(eid));
        }
        if let Some(reg) = stream["region"].as_str().filter(|s| !s.is_empty()) {
            obj.entry("region".to_owned()).or_insert_with(|| json!(reg));
        }
        if stream["metadata"].is_object() {
            obj.entry("metadata".to_owned())
                .or_insert_with(|| stream["metadata"].clone());
        }
    }
    app.db.count("algorithm")?;
    app.emit(
        "stream.triggered",
        json!({
            "stream_id": sid,
            "pipeline_id": pid,
            "analysis_mode": stream["analysis_mode"].clone(),
            "tenant_id": stream["tenant_id"].clone(),
            "stream_external_id": stream["external_id"].clone(),
            "region": stream["region"].clone(),
            "metadata": stream["metadata"].clone(),
            "score": trigger_input["score"],
            "detections": trigger_input["detections"]
        }),
        None,
    )?;
    let rid = logging::current_request_id().unwrap_or_else(logging::new_request_id);

    if let Ok(permit) = app.bg_semaphore.clone().try_acquire_owned() {
        let span = tracing::info_span!(
            "stream_trigger",
            request_id = %rid,
            stream_id = %sid,
            pipeline_id = %pid
        );
        let stream_owned = stream.clone();
        tokio::spawn(
            logging::CURRENT_REQUEST_ID
                .scope(rid, async move {
                    let _active_guard = active_guard;
                    let _permit = permit;
                    let res = if pid.is_empty() {
                        app.execute_stream_trigger(&stream_owned, trigger_input)
                            .await
                    } else {
                        app.run(&pid, trigger_input, aid).await
                    };
                    if let Err(e) = res {
                        tracing::warn!(stream_id = %sid, pipeline = %pid, error = %e, "stream analysis failed");
                    }
                })
                .instrument(span),
        );
        return Ok(Json(json!({"ok": true, "queued": false})));
    }

    // Backpressure: enqueue into bounded priority queue instead of dropping with 429
    drop(active_guard);
    let priority = trigger_input["score"].as_f64().unwrap_or(0.5);
    let accepted = app.trigger_queue.push(QueuedTrigger {
        stream_id: sid.clone(),
        pipeline_id: pid,
        algorithm_id: aid,
        priority,
        input: trigger_input,
        request_id: rid,
    });
    if !accepted {
        let _ = app.db.count("vlm_queue_dropped");
        tracing::warn!(stream_id = %sid, priority, "stream trigger dropped: priority queue full");
        return Ok(Json(json!({"ok": true, "dropped": "queue_full"})));
    }
    Ok(Json(json!({"ok": true, "queued": true})))
}

pub(crate) async fn run_trigger_queue_worker(app: App) {
    loop {
        if let Some(item) = app.trigger_queue.pop_highest() {
            let Ok(permit) = app.bg_semaphore.clone().acquire_owned().await else {
                return;
            };
            let inserted = app
                .active_stream_pipelines
                .lock()
                .map(|mut s| s.insert(item.stream_id.clone()))
                .unwrap_or(false);
            if !inserted {
                drop(permit);
                continue;
            }
            let active_guard = ActiveStreamGuard {
                active: app.active_stream_pipelines.clone(),
                stream_id: item.stream_id.clone(),
            };
            let run_app = app.clone();
            let span = tracing::info_span!(
                "stream_trigger_queued",
                request_id = %item.request_id,
                stream_id = %item.stream_id,
                pipeline_id = %item.pipeline_id
            );
            tokio::spawn(
                logging::CURRENT_REQUEST_ID
                    .scope(item.request_id, async move {
                        let _active_guard = active_guard;
                        let _permit = permit;
                        let res = if item.pipeline_id.is_empty() {
                            match run_app.db.get("streams", &item.stream_id) {
                                Ok(s) => run_app.execute_stream_trigger(&s, item.input).await,
                                Err(e) => Err(e),
                            }
                        } else {
                            run_app
                                .run(&item.pipeline_id, item.input, item.algorithm_id)
                                .await
                        };
                        if let Err(e) = res {
                            tracing::warn!(
                                stream_id = %item.stream_id,
                                pipeline = %item.pipeline_id,
                                error = %e,
                                "queued stream analysis failed"
                            );
                        }
                    })
                    .instrument(span),
            );
        } else {
            app.trigger_queue.notified().await;
        }
    }
}
