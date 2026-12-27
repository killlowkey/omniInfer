use super::*;
use axum::extract::Query;
use omni_kb::{SqliteHybridVectorStore, VectorStore};
use omni_storage::JsonFilter;
use std::collections::{BTreeMap, HashMap, HashSet};

pub const ALERTS_KB_ID: &str = "__alerts__";
const VLM_CAPTION_VERSION: u64 = 2;

fn extract_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn localize_detection_label(label: &str) -> Option<&'static str> {
    let key = label.trim().to_ascii_lowercase().replace('_', " ");
    match key.as_str() {
        // Industrial / PPE / Defect labels
        "human" => Some("人 人员 人体 工人"),
        "pedestrian" => Some("行人 人 人员"),
        "worker" => Some("作业人员 工人 人 人员"),
        "helmet ok" | "helmet" => Some("佩戴安全帽 安全帽 头盔"),
        "no helmet" => Some("未戴安全帽 未带安全帽 没戴安全帽 无安全帽"),
        "vest ok" | "vest" => Some("穿反光衣 反光背心 安全背心"),
        "no vest" => Some("未穿反光衣 未穿反光背心 没穿反光衣"),
        "fire" | "flame" => Some("明火 火焰 着火"),
        "smoke" => Some("烟雾 冒烟"),
        "scratch" => Some("划痕 刮痕 划痕缺陷"),
        "surface anomaly" => Some("表面异常 缺陷"),
        "defect" => Some("缺陷 异常"),

        // Full COCO 80 classes
        "person" => Some("人 人员 人体 工人"),
        "bicycle" => Some("自行车 单车"),
        "car" => Some("汽车 车辆 小车 轿车"),
        "motorcycle" => Some("摩托车 电动车 机车"),
        "airplane" => Some("飞机"),
        "bus" => Some("公交车 大巴 巴士 车辆"),
        "train" => Some("火车 列车"),
        "truck" => Some("货车 卡车 车辆"),
        "boat" => Some("船 船只 小船"),
        "traffic light" => Some("红绿灯 交通灯 信号灯"),
        "fire hydrant" => Some("消防栓 消火栓"),
        "stop sign" => Some("停车标志 交通标志"),
        "parking meter" => Some("停车计时器"),
        "bench" => Some("长椅 座椅 椅子"),
        "bird" => Some("鸟 小鸟"),
        "cat" => Some("猫 小猫"),
        "dog" => Some("狗 犬类 小狗"),
        "horse" => Some("马"),
        "sheep" => Some("羊"),
        "cow" => Some("牛"),
        "elephant" => Some("大象"),
        "bear" => Some("熊"),
        "zebra" => Some("斑马"),
        "giraffe" => Some("长颈鹿"),
        "backpack" => Some("背包 双肩包 书包 包"),
        "umbrella" => Some("雨伞 伞"),
        "handbag" => Some("手提包 拎包 挎包 包"),
        "tie" => Some("领带"),
        "suitcase" => Some("行李箱 拉杆箱 箱子"),
        "frisbee" => Some("飞盘"),
        "skis" => Some("滑雪板"),
        "snowboard" => Some("单板滑雪板"),
        "sports ball" => Some("球 运动球 球类"),
        "kite" => Some("风筝"),
        "baseball bat" => Some("棒球棒"),
        "baseball glove" => Some("棒球手套"),
        "skateboard" => Some("滑板"),
        "surfboard" => Some("冲浪板"),
        "tennis racket" => Some("网球拍 球拍"),
        "bottle" => Some("水瓶 瓶子 塑料瓶 矿泉水瓶"),
        "wine glass" => Some("酒杯 高脚杯 杯子"),
        "cup" => Some("杯子 水杯 茶杯"),
        "fork" => Some("叉子 餐叉"),
        "knife" => Some("刀 刀具 小刀"),
        "spoon" => Some("勺子 汤匙"),
        "bowl" => Some("碗"),
        "banana" => Some("香蕉"),
        "apple" => Some("苹果"),
        "sandwich" => Some("三明治"),
        "orange" => Some("橙子 橘子"),
        "broccoli" => Some("西兰花"),
        "carrot" => Some("胡萝卜"),
        "hot dog" => Some("热狗"),
        "pizza" => Some("披萨"),
        "donut" => Some("甜甜圈"),
        "cake" => Some("蛋糕"),
        "chair" => Some("椅子 座椅"),
        "couch" => Some("沙发"),
        "potted plant" => Some("盆栽 绿植 植物"),
        "bed" => Some("床"),
        "dining table" => Some("餐桌 桌子 办公桌"),
        "toilet" => Some("马桶"),
        "tv" => Some("显示器 屏幕 电视 电视机"),
        "laptop" => Some("电脑 笔记本 笔记本电脑"),
        "mouse" => Some("鼠标"),
        "remote" => Some("遥控器"),
        "keyboard" => Some("键盘"),
        "cell phone" | "cellphone" | "phone" => Some("手机 手持手机 移动电话"),
        "microwave" => Some("微波炉"),
        "oven" => Some("烤箱"),
        "toaster" => Some("烤面包机"),
        "sink" => Some("水槽 洗手池"),
        "refrigerator" => Some("冰箱"),
        "book" => Some("书 书本 书籍"),
        "clock" => Some("时钟 钟表"),
        "vase" => Some("花瓶"),
        "scissors" => Some("剪刀"),
        "teddy bear" => Some("泰迪熊 毛绒玩具"),
        "hair drier" | "hair dryer" => Some("吹风机"),
        "toothbrush" => Some("牙刷"),
        _ => None,
    }
}

fn push_unique_str(dst: &mut Vec<String>, s: &str) {
    let trimmed = s.trim();
    if !trimmed.is_empty() && !dst.iter().any(|x| x == trimmed) {
        dst.push(trimmed.to_owned());
    }
}

fn has_meaningful_visual_index(alert: &Value) -> bool {
    let vi = &alert["visual_index"];
    let Some(obj) = vi.as_object() else {
        return false;
    };
    if obj.get("source").and_then(Value::as_str) == Some("vlm_tags") {
        return false;
    }
    let has_caption = obj
        .get("caption")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let has_objects = obj
        .get("objects")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let has_object_zh = obj
        .get("object_zh")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let has_colors = obj
        .get("colors")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let has_attrs = obj
        .get("person_attributes")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let has_tags = obj
        .get("tags")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    has_caption || has_objects || has_object_zh || has_colors || has_attrs || has_tags
}

fn has_vlm_caption(alert: &Value) -> bool {
    let vi = &alert["visual_index"];
    vi["vlm_indexed"].as_bool() == Some(true)
        || vi["vlm_caption"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
}

fn vlm_caption_version(alert: &Value) -> u64 {
    alert["visual_index"]["vlm_caption_version"]
        .as_u64()
        .unwrap_or(0)
}

fn has_current_vlm_caption(alert: &Value) -> bool {
    has_vlm_caption(alert) && vlm_caption_version(alert) >= VLM_CAPTION_VERSION
}

fn has_any_visual_tags(alert: &Value) -> bool {
    has_meaningful_visual_index(alert)
        || has_vlm_caption(alert)
        || alert["visual_index"]["tags"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
        || alert["vlm_review"]["scene_tags"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
}

const MAX_SEARCH_IMAGE_BYTES: usize = 8 * 1024 * 1024;
const MAX_COLOR_HIST_LEN: usize = 128;

fn parse_dhash(vi: &Value) -> Option<u64> {
    let raw = vi.get("dhash").and_then(Value::as_str)?.trim();
    if raw.len() != 16 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(raw, 16).ok()
}

fn parse_color_hist(vi: &Value) -> Option<Vec<f64>> {
    let arr = vi.get("color_hist").and_then(Value::as_array)?;
    if arr.is_empty() || arr.len() > MAX_COLOR_HIST_LEN {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut sum = 0.0f64;
    for item in arr {
        let v = item.as_f64()?;
        if !v.is_finite() || v < 0.0 || v > 1.0 {
            return None;
        }
        sum += v;
        out.push(v);
    }
    if sum <= 1e-6 {
        return None;
    }
    Some(out)
}

fn has_visual_image_features(alert: &Value) -> bool {
    let vi = &alert["visual_index"];
    parse_dhash(vi).is_some() || parse_color_hist(vi).is_some()
}

fn normalize_visual_index(raw: &Value) -> Option<Value> {
    let obj = raw.as_object()?;
    let to_str_vec = |k: &str| -> Vec<String> {
        let mut out = Vec::new();
        if let Some(arr) = obj.get(k).and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_unique_str(&mut out, s);
                }
            }
        }
        out
    };
    let objects = to_str_vec("objects");
    let object_zh = to_str_vec("object_zh");
    let colors = to_str_vec("colors");
    let tags = to_str_vec("tags");
    let person_attributes = obj
        .get("person_attributes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let caption = obj
        .get("caption")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_owned();
    let source = obj
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut normalized = json!({
        "objects": objects,
        "object_zh": object_zh,
        "colors": colors,
        "person_attributes": person_attributes,
        "tags": tags,
        "caption": caption,
    });
    if let Some(src) = source {
        normalized["source"] = json!(src);
    }
    if let Some(vlm_cap) = obj
        .get("vlm_caption")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        normalized["vlm_caption"] = json!(vlm_cap);
    }
    if obj.get("vlm_indexed").and_then(Value::as_bool) == Some(true) {
        normalized["vlm_indexed"] = json!(true);
    }
    if let Some(ver) = obj.get("vlm_caption_version").and_then(Value::as_u64) {
        normalized["vlm_caption_version"] = json!(ver);
    }
    if let Some(ms) = obj.get("latency_ms").and_then(Value::as_f64) {
        normalized["latency_ms"] = json!(ms);
    }
    if let Some(ver) = obj.get("image_feature_version").and_then(Value::as_u64) {
        normalized["image_feature_version"] = json!(ver);
    }
    if let Some(raw_dhash) = obj.get("dhash").and_then(Value::as_str).map(str::trim)
        && raw_dhash.len() == 16
        && raw_dhash.bytes().all(|b| b.is_ascii_hexdigit())
    {
        normalized["dhash"] = json!(raw_dhash.to_ascii_lowercase());
    }
    if let Some(hist) = parse_color_hist(raw) {
        normalized["color_hist"] = json!(hist);
    }
    Some(normalized)
}

fn merge_scene_tags_into_visual_index(visual_index: &mut Value, scene_tags: &[String]) {
    if scene_tags.is_empty() {
        return;
    }
    if !visual_index.is_object() {
        *visual_index = json!({
            "objects": [],
            "object_zh": [],
            "colors": [],
            "person_attributes": [],
            "tags": scene_tags,
            "caption": "",
            "source": "vlm_tags",
        });
        return;
    }
    let mut tags: Vec<String> = Vec::new();
    if let Some(existing) = visual_index["tags"].as_array() {
        for item in existing {
            if let Some(s) = item.as_str() {
                push_unique_str(&mut tags, s);
            }
        }
    }
    for t in scene_tags {
        push_unique_str(&mut tags, t);
    }
    visual_index["tags"] = json!(tags);
}

fn collect_visual_feature_tokens(alert: &Value) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let vi = &alert["visual_index"];
    if vi.is_object() {
        if let Some(arr) = vi["tags"].as_array() {
            for t in arr.iter().filter_map(Value::as_str) {
                push_unique_str(&mut tokens, t);
            }
        }
        if let Some(arr) = vi["object_zh"].as_array() {
            for t in arr.iter().filter_map(Value::as_str) {
                push_unique_str(&mut tokens, t);
            }
        }
        if let Some(arr) = vi["colors"].as_array() {
            for t in arr.iter().filter_map(Value::as_str) {
                push_unique_str(&mut tokens, t);
            }
        }
        if let Some(attrs) = vi["person_attributes"].as_array() {
            for pa in attrs {
                if let Some(uc) = extract_str(pa, "upper_color") {
                    push_unique_str(&mut tokens, &format!("{uc}上衣"));
                    push_unique_str(&mut tokens, &format!("{uc}衣服"));
                }
                if let Some(suc) = extract_str(pa, "secondary_upper_color") {
                    push_unique_str(&mut tokens, &format!("{suc}上衣"));
                    push_unique_str(&mut tokens, &format!("{suc}衣服"));
                }
                if let Some(lc) = extract_str(pa, "lower_color") {
                    push_unique_str(&mut tokens, &format!("{lc}裤子"));
                    push_unique_str(&mut tokens, &format!("{lc}下装"));
                }
                if pa["has_phone"].as_bool() == Some(true) {
                    push_unique_str(&mut tokens, "手持手机");
                    push_unique_str(&mut tokens, "手机");
                }
                if pa["has_bag"].as_bool() == Some(true) {
                    push_unique_str(&mut tokens, "背包");
                    push_unique_str(&mut tokens, "手提包");
                }
            }
        }
        if let Some(cap) = extract_str(vi, "caption") {
            push_unique_str(&mut tokens, cap);
        }
        if let Some(vcap) = extract_str(vi, "vlm_caption") {
            push_unique_str(&mut tokens, vcap);
        }
    }
    if let Some(scene_tags) = alert["vlm_review"]["scene_tags"].as_array() {
        for t in scene_tags.iter().filter_map(Value::as_str) {
            push_unique_str(&mut tokens, t);
        }
    }
    tokens
}

fn collect_detection_labels(alert: &Value) -> Vec<String> {
    let mut labels: Vec<String> = Vec::new();
    if let Some(dets) = alert["small_model"]["detections"].as_array() {
        for d in dets {
            if let Some(lbl) = extract_str(d, "label")
                && !labels.iter().any(|x| x == lbl)
            {
                labels.push(lbl.to_owned());
            }
        }
    }
    labels
}

fn build_alert_scene_text(alert: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(s) = extract_str(alert, "stream_name") {
        parts.push(format!("点位:{s}"));
    }
    let labels = collect_detection_labels(alert);
    if !labels.is_empty() {
        let mut label_tokens: Vec<String> = Vec::new();
        for lbl in &labels {
            push_unique_str(&mut label_tokens, lbl);
            if let Some(zh) = localize_detection_label(lbl) {
                for tok in zh.split_whitespace() {
                    push_unique_str(&mut label_tokens, tok);
                }
            }
        }
        parts.push(format!("目标:{}", label_tokens.join(" ")));
    }
    let vi = &alert["visual_index"];
    if vi.is_object() {
        if let Some(cap) = extract_str(vi, "caption") {
            parts.push(format!("视觉:{cap}"));
        }
        if let Some(vcap) = extract_str(vi, "vlm_caption") {
            parts.push(format!("语义:{vcap}"));
        }
        let mut vis_tokens: Vec<String> = Vec::new();
        for key in ["tags", "object_zh", "colors"] {
            if let Some(arr) = vi[key].as_array() {
                for item in arr.iter().filter_map(Value::as_str) {
                    push_unique_str(&mut vis_tokens, item);
                }
            }
        }
        if let Some(attrs) = vi["person_attributes"].as_array() {
            for pa in attrs {
                if let Some(uc) = extract_str(pa, "upper_color") {
                    push_unique_str(&mut vis_tokens, &format!("{uc}上衣"));
                    push_unique_str(&mut vis_tokens, &format!("{uc}衣服"));
                }
                if let Some(suc) = extract_str(pa, "secondary_upper_color") {
                    push_unique_str(&mut vis_tokens, &format!("{suc}上衣"));
                    push_unique_str(&mut vis_tokens, &format!("{suc}衣服"));
                }
                if let Some(lc) = extract_str(pa, "lower_color") {
                    push_unique_str(&mut vis_tokens, &format!("{lc}裤子"));
                    push_unique_str(&mut vis_tokens, &format!("{lc}下装"));
                }
                if pa["has_phone"].as_bool() == Some(true) {
                    push_unique_str(&mut vis_tokens, "手持手机");
                    push_unique_str(&mut vis_tokens, "手机");
                }
                if pa["has_bag"].as_bool() == Some(true) {
                    push_unique_str(&mut vis_tokens, "背包");
                    push_unique_str(&mut vis_tokens, "手提包");
                }
            }
        }
        if !vis_tokens.is_empty() {
            parts.push(format!("特征:{}", vis_tokens.join(" ")));
        }
    }
    if let Some(scene_tags) = alert["vlm_review"]["scene_tags"].as_array() {
        let mut st: Vec<String> = Vec::new();
        for t in scene_tags.iter().filter_map(Value::as_str) {
            push_unique_str(&mut st, t);
        }
        if !st.is_empty() {
            parts.push(format!("标签:{}", st.join(" ")));
        }
    }
    let vlm_desc = extract_str(&alert["vlm_review"], "description");
    if let Some(s) = vlm_desc {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(&alert["vlm_review"], "reason") {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(alert, "answer")
        && Some(s) != vlm_desc
    {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(&alert["human_feedback"], "corrected_label") {
        parts.push(format!("修正标签:{s}"));
    }
    if let Some(s) = extract_str(&alert["human_feedback"], "note") {
        parts.push(format!("备注:{s}"));
    }
    if parts.is_empty() {
        parts.push("视觉告警事件".to_owned());
    }
    parts.join(" | ")
}

fn build_alert_search_text(alert: &Value) -> String {
    let mut parts: Vec<String> = vec![build_alert_scene_text(alert)];
    if let Some(s) = extract_str(alert, "id") {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(alert, "stream_id") {
        parts.push(s.to_owned());
    }
    if let Some(s) = extract_str(alert, "external_id") {
        parts.push(format!("外部ID:{s}"));
    }
    if let Some(s) = extract_str(alert, "stream_external_id") {
        parts.push(format!("点位外部ID:{s}"));
    }
    if let Some(s) = extract_str(alert, "pipeline_id") {
        parts.push(format!("流程:{s}"));
    }
    if let Some(plugins) = alert["active_plugins"].as_array() {
        let pnames: Vec<&str> = plugins.iter().filter_map(Value::as_str).collect();
        if !pnames.is_empty() {
            parts.push(format!("插件:{}", pnames.join(" ")));
        }
    }
    if let Some(s) = extract_str(alert, "risk_level") {
        parts.push(format!("风险:{s}"));
    }
    parts.join(" | ")
}

/// Bounded in-memory cache of pre-normalized alert search texts & local vectors.
/// Avoids rebuilding strings for thousands of alerts on every search request.
/// Values are stored behind `Arc` so concurrent readers share entries without deep cloning.
#[derive(Default)]
pub(crate) struct AlertTextCache {
    entries: HashMap<String, Arc<CachedAlertText>>,
}

struct CachedAlertText {
    scene: String,
    norm_scene: String,
    norm_full: String,
    scene_vec: Vec<f32>,
    has_visual_index: bool,
    visual_tokens: Vec<String>,
}

fn build_cached_alert_text(alert: &Value) -> Arc<CachedAlertText> {
    let scene = build_alert_scene_text(alert);
    let full = build_alert_search_text(alert);
    let norm_scene = normalize_semantic_text(&scene);
    let norm_full = normalize_semantic_text(&full);
    let scene_vec = omni_kb::local_vector(&norm_scene);
    let has_visual_index = has_any_visual_tags(alert);
    let visual_tokens = collect_visual_feature_tokens(alert);
    Arc::new(CachedAlertText {
        scene,
        norm_scene,
        norm_full,
        scene_vec,
        has_visual_index,
        visual_tokens,
    })
}

impl AlertTextCache {
    const MAX_ENTRIES: usize = 6000;

    fn invalidate(&mut self, alert_id: &str) {
        self.entries.remove(alert_id);
    }

    fn get(&self, alert_id: &str) -> Option<Arc<CachedAlertText>> {
        self.entries.get(alert_id).cloned()
    }

    fn insert_batch(&mut self, built: Vec<(String, Arc<CachedAlertText>)>) {
        if built.is_empty() {
            return;
        }
        if self.entries.len().saturating_add(built.len()) > Self::MAX_ENTRIES {
            self.entries.clear();
        }
        for (aid, entry) in built {
            self.entries.insert(aid, entry);
        }
    }
}

/// Resolves cached alert texts in batch with minimal lock hold time:
/// 1) Shared read lock copies cheap `Arc` pointers for cache hits.
/// 2) Cache misses are computed completely outside any lock.
/// 3) Brief write lock inserts only the newly built misses.
fn resolve_alert_text_batch<'a>(
    cache: &RwLock<AlertTextCache>,
    items: impl IntoIterator<Item = (&'a str, &'a Value)>,
) -> HashMap<String, Arc<CachedAlertText>> {
    let items: Vec<(&str, &Value)> = items.into_iter().collect();
    let mut resolved: HashMap<String, Arc<CachedAlertText>> = HashMap::with_capacity(items.len());
    let mut misses: Vec<(&str, &Value)> = Vec::new();
    {
        let guard = cache.read().unwrap_or_else(|e| e.into_inner());
        for &(aid, alert) in &items {
            if let Some(hit) = guard.get(aid) {
                resolved.insert(aid.to_owned(), hit);
            } else {
                misses.push((aid, alert));
            }
        }
    }
    if !misses.is_empty() {
        let mut to_insert: Vec<(String, Arc<CachedAlertText>)> = Vec::with_capacity(misses.len());
        for (aid, alert) in misses {
            let entry = build_cached_alert_text(alert);
            resolved.insert(aid.to_owned(), entry.clone());
            to_insert.push((aid.to_owned(), entry));
        }
        let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
        guard.insert_batch(to_insert);
    }
    resolved
}

struct ForegroundLlmGuard {
    counter: Arc<AtomicUsize>,
    notify: Arc<Notify>,
}

impl ForegroundLlmGuard {
    fn enter(app: &App) -> Self {
        app.foreground_llm_inflight.fetch_add(1, Ordering::AcqRel);
        Self {
            counter: app.foreground_llm_inflight.clone(),
            notify: app.foreground_llm_notify.clone(),
        }
    }
}

impl Drop for ForegroundLlmGuard {
    fn drop(&mut self) {
        if self.counter.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.notify.notify_waiters();
        }
    }
}

struct VlmBackfillGuard {
    inflight: Arc<Mutex<HashSet<String>>>,
    alert_id: String,
}

impl VlmBackfillGuard {
    fn try_enter(app: &App, alert_id: &str) -> Option<Self> {
        let mut guard = app
            .vlm_backfill_inflight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.insert(alert_id.to_owned()) {
            return None;
        }
        Some(Self {
            inflight: app.vlm_backfill_inflight.clone(),
            alert_id: alert_id.to_owned(),
        })
    }
}

impl Drop for VlmBackfillGuard {
    fn drop(&mut self) {
        let mut guard = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&self.alert_id);
    }
}

impl App {
    pub(crate) fn invalidate_alert_text_cache(&self, alert_id: &str) {
        if let Ok(mut cache) = self.alert_text_cache.write() {
            cache.invalidate(alert_id);
        }
    }

    async fn wait_for_foreground_llm(&self) {
        let deadline = Instant::now() + Duration::from_secs(3);
        while self.foreground_llm_inflight.load(Ordering::Acquire) > 0 {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let notified = self.foreground_llm_notify.notified();
            if self.foreground_llm_inflight.load(Ordering::Acquire) == 0 {
                break;
            }
            if tokio::time::timeout(remaining, notified).await.is_err() {
                break;
            }
        }
    }

    pub fn index_alert_record(&self, alert: &Value) -> anyhow::Result<()> {
        let alert_id = field(alert, "id")?;
        self.invalidate_alert_text_cache(alert_id);
        let text = build_alert_search_text(alert);
        let normalized = normalize_semantic_text(&text);
        let title = extract_str(alert, "stream_name")
            .or_else(|| extract_str(alert, "pipeline_id"))
            .unwrap_or("告警事件");
        let vec = omni_kb::local_vector(&normalized);
        let store = SqliteHybridVectorStore(self.db.clone());
        // `add` replaces any previous chunks for the same document atomically in one transaction.
        store.add(ALERTS_KB_ID, alert_id, title, &[normalized], &[vec])?;
        Ok(())
    }

    /// Calls worker `POST /vision/describe` on the saved `full.jpg` for one alert,
    /// merges existing `vlm_review.scene_tags`, persists `visual_index`, and re-indexes KB.
    pub(crate) async fn describe_and_update_alert(
        &self,
        alert_id: &str,
    ) -> Result<bool, anyhow::Error> {
        let app_read = self.clone();
        let aid_read = alert_id.to_owned();
        let b64_opt = tokio::task::spawn_blocking(move || -> Option<String> {
            let bytes = match app_read
                .artifacts
                .read_evidence_bytes(&aid_read, "full.jpg")
            {
                Ok(b) if !b.is_empty() => b,
                _ => return None,
            };
            if app_read.db.get("alerts", &aid_read).is_err() {
                return None;
            }
            Some(artifacts::encode_base64(&bytes))
        })
        .await
        .map_err(|e| anyhow::anyhow!("describe read task failed: {e}"))?;
        let Some(b64) = b64_opt else {
            return Ok(false);
        };
        // Intentionally send ONLY `image` (never plugin-filtered `small_model.detections` like
        // `no_helmet`/`no_vest` or class-restricted subsets) so the worker runs full COCO 80-class
        // detection and extracts complete person clothing colors & handheld objects.
        let payload = json!({ "image": b64 });
        let resp = self
            .call_with_timeout(
                &Value::Null,
                "/vision/describe",
                payload,
                Duration::from_secs(15),
            )
            .await?;
        let Some(mut vi) = normalize_visual_index(&resp) else {
            anyhow::bail!("worker /vision/describe returned non-object payload");
        };
        let app_write = self.clone();
        let aid_write = alert_id.to_owned();
        tokio::task::spawn_blocking(move || -> anyhow::Result<bool> {
            // Re-read latest alert to avoid clobbering concurrent human triage or VLM caption updates.
            let mut alert = app_write.db.get("alerts", &aid_write)?;
            let prev_vlm_cap =
                extract_str(&alert["visual_index"], "vlm_caption").map(str::to_owned);
            let prev_vlm_indexed = alert["visual_index"]["vlm_indexed"].as_bool() == Some(true);
            let prev_vlm_version = alert["visual_index"]["vlm_caption_version"].as_u64();
            let mut merged_tags: Vec<String> = Vec::new();
            if let Some(existing_tags) = alert["visual_index"]["tags"].as_array() {
                for t in existing_tags.iter().filter_map(Value::as_str) {
                    push_unique_str(&mut merged_tags, t);
                }
            }
            let scene_tags = flows::normalize_scene_tags(alert["vlm_review"].get("scene_tags"));
            if !scene_tags.is_empty() {
                merge_scene_tags_into_visual_index(&mut vi, &scene_tags);
            }
            if !merged_tags.is_empty() {
                merge_scene_tags_into_visual_index(&mut vi, &merged_tags);
            }
            if let Some(vcap) = prev_vlm_cap {
                vi["vlm_caption"] = json!(vcap);
            }
            if prev_vlm_indexed {
                vi["vlm_indexed"] = json!(true);
            }
            if let Some(ver) = prev_vlm_version {
                vi["vlm_caption_version"] = json!(ver);
            }
            alert["visual_index"] = vi;
            app_write.db.put("alerts", &alert)?;
            app_write.index_alert_record(&alert)?;
            Ok(true)
        })
        .await
        .map_err(|e| anyhow::anyhow!("describe write task failed: {e}"))?
    }

    fn pick_real_vlm_model(&self) -> Option<String> {
        let models = self.db.list("models").ok()?;
        for m in models {
            if self.ensure_model_enabled(&m).is_err() {
                continue;
            }
            let engine = m["engine"].as_str().unwrap_or("");
            if matches!(engine, "mock" | "local_vision") {
                continue;
            }
            if m["type"].as_str().unwrap_or("") != "vlm" {
                continue;
            }
            if self.worker_for(&m).is_err() {
                continue;
            }
            if let Some(mid) = m["id"].as_str().filter(|s| !s.is_empty()) {
                return Some(mid.to_owned());
            }
        }
        None
    }

    /// Lightweight background VLM full-scene semantic tagger for open-vocabulary alert search
    /// (e.g. "拿着手机的人", "红色凳子", "戴眼镜"). Uses an array-free JSON schema verified to run
    /// fast without repeat loops on `qwen3-vl:2b`.
    pub(crate) async fn describe_alert_with_vlm(
        &self,
        alert_id: &str,
    ) -> Result<bool, anyhow::Error> {
        self.describe_alert_with_vlm_inner(alert_id, false).await
    }

    pub(crate) async fn describe_alert_with_vlm_inner(
        &self,
        alert_id: &str,
        force: bool,
    ) -> Result<bool, anyhow::Error> {
        let Some(_inflight_guard) = VlmBackfillGuard::try_enter(self, alert_id) else {
            return Ok(false);
        };
        let Some(model_id) = self.pick_real_vlm_model() else {
            return Ok(false);
        };
        let app_read = self.clone();
        let aid_read = alert_id.to_owned();
        let b64_opt = tokio::task::spawn_blocking(move || -> Option<String> {
            let alert = app_read.db.get("alerts", &aid_read).ok()?;
            if !force && has_current_vlm_caption(&alert) {
                return None;
            }
            let bytes = match app_read
                .artifacts
                .read_evidence_bytes(&aid_read, "full.jpg")
            {
                Ok(b) if !b.is_empty() => b,
                _ => return None,
            };
            Some(artifacts::encode_base64(&bytes))
        })
        .await
        .map_err(|e| anyhow::anyhow!("vlm describe read task failed: {e}"))?;
        let Some(b64) = b64_opt else {
            return Ok(false);
        };
        // Yield to interactive foreground search reranks so background captioning never starves search latency.
        self.wait_for_foreground_llm().await;
        let _permit = self
            .vlm_semaphore
            .acquire()
            .await
            .map_err(|_| anyhow::anyhow!("vlm semaphore closed"))?;
        let data_url = format!("data:image/jpeg;base64,{b64}");
        let prompt = "客观描述这张监控画面，禁止编造未看到的物体。用简洁中文填写JSON：scene(环境位置)、people(仅描述画面里实际看到的人：性别与发型特征、上衣和下装颜色款式、具体动作；无人填无)、objects(实际可见的关键物品，逗号分隔，不超过6个)。";
        let payload = json!({
            "model": model_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }],
            "max_tokens": 180,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "stream": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "alert_visual_caption",
                    "strict": false,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "scene": { "type": "string" },
                            "people": { "type": "string" },
                            "objects": { "type": "string" }
                        },
                        "required": ["scene", "people", "objects"]
                    }
                }
            }
        });
        let resp = tokio::time::timeout(Duration::from_secs(12), self.chat(payload))
            .await
            .map_err(|_| anyhow::anyhow!("vlm visual describe timed out"))??;
        let parsed_resp: omni_core::UnifiedChatResponse =
            tokio::time::timeout(Duration::from_secs(6), resp.json())
                .await
                .map_err(|_| anyhow::anyhow!("vlm visual describe body read timed out"))??;
        let obj = flows::parse_vlm_json(&parsed_resp.text)?;
        let scene = obj["scene"].as_str().unwrap_or("").trim();
        let people = obj["people"].as_str().unwrap_or("").trim();
        let objects = obj["objects"].as_str().unwrap_or("").trim();
        let mut cap_parts: Vec<String> = Vec::new();
        if !scene.is_empty() && scene != "无" {
            cap_parts.push(scene.to_owned());
        }
        if !people.is_empty() && people != "无" {
            cap_parts.push(people.to_owned());
        }
        if !objects.is_empty() && objects != "无" {
            cap_parts.push(format!("可见：{objects}"));
        }
        let vlm_caption = cap_parts.join("；");
        if vlm_caption.is_empty() {
            return Ok(false);
        }
        let mut new_tags: Vec<String> = Vec::new();
        for field_val in [obj.get("objects"), obj.get("people"), obj.get("scene")] {
            for t in flows::normalize_scene_tags(field_val) {
                if t != "无" {
                    push_unique_str(&mut new_tags, &t);
                }
            }
        }

        let app_write = self.clone();
        let aid_write = alert_id.to_owned();
        tokio::task::spawn_blocking(move || -> anyhow::Result<bool> {
            // Re-read latest alert to preserve concurrent triage or local `/vision/describe` fields.
            let mut alert = app_write.db.get("alerts", &aid_write)?;
            let mut vi = if alert["visual_index"].is_object() {
                alert["visual_index"].clone()
            } else {
                json!({
                    "objects": [],
                    "object_zh": [],
                    "colors": [],
                    "person_attributes": [],
                    "tags": [],
                    "caption": "",
                })
            };
            let prev_vlm_cap = vi["vlm_caption"].as_str().map(str::to_owned);
            vi["vlm_caption"] = json!(vlm_caption);
            vi["vlm_indexed"] = json!(true);
            vi["vlm_caption_version"] = json!(VLM_CAPTION_VERSION);
            if vi["caption"]
                .as_str()
                .is_none_or(|s| s.trim().is_empty() || Some(s) == prev_vlm_cap.as_deref())
            {
                vi["caption"] = json!(vlm_caption);
            }
            if !new_tags.is_empty() {
                merge_scene_tags_into_visual_index(&mut vi, &new_tags);
            }
            alert["visual_index"] = vi;
            app_write.db.put("alerts", &alert)?;
            app_write.index_alert_record(&alert)?;
            Ok(true)
        })
        .await
        .map_err(|e| anyhow::anyhow!("vlm describe write task failed: {e}"))?
    }

    /// Backfills `visual_index` for historical alerts using bounded worker concurrency.
    /// Local `/vision/describe` completes synchronously; open-vocab VLM captioning is queued async.
    pub async fn reindex_alert_visuals(&self, force: bool, limit: usize) -> Value {
        let start = Instant::now();
        let cap = limit.clamp(1, 2000);
        let scan_limit = cap.saturating_mul(5).clamp(500, 5000);
        let db = self.db.clone();
        let alerts =
            match tokio::task::spawn_blocking(move || db.list_limit("alerts", scan_limit)).await {
                Ok(Ok(list)) => list,
                Ok(Err(e)) => {
                    return json!({
                        "ok": false,
                        "error": e.to_string(),
                        "processed": 0,
                        "updated": 0,
                        "skipped": 0,
                        "failed": 0,
                        "vlm_queued": 0,
                        "latency_ms": start.elapsed().as_millis() as u64,
                    });
                }
                Err(e) => {
                    return json!({
                        "ok": false,
                        "error": e.to_string(),
                        "processed": 0,
                        "updated": 0,
                        "skipped": 0,
                        "failed": 0,
                        "vlm_queued": 0,
                        "latency_ms": start.elapsed().as_millis() as u64,
                    });
                }
            };
        let mut targets: Vec<String> = Vec::new();
        let mut vlm_targets: Vec<String> = Vec::new();
        let mut skipped = 0usize;
        for a in &alerts {
            let Some(aid) = a["id"].as_str() else {
                continue;
            };
            if vlm_targets.len() < cap
                && a["evidence"]["full"].is_string()
                && (force || !has_current_vlm_caption(a))
            {
                vlm_targets.push(aid.to_owned());
            }
            if targets.len() >= cap {
                continue;
            }
            if !force && has_meaningful_visual_index(a) && has_visual_image_features(a) {
                skipped += 1;
                continue;
            }
            targets.push(aid.to_owned());
        }
        let processed = targets.len();
        let mut updated = 0usize;
        let mut failed = 0usize;
        let sem = Arc::new(Semaphore::new(4));
        let mut join_set = tokio::task::JoinSet::new();
        for aid in targets {
            let app = self.clone();
            let sem = sem.clone();
            join_set.spawn(async move {
                let Ok(_permit) = sem.acquire_owned().await else {
                    return Err(anyhow::anyhow!("reindex semaphore closed"));
                };
                app.describe_and_update_alert(&aid).await
            });
        }
        while let Some(res) = join_set.join_next().await {
            match res {
                Ok(Ok(true)) => updated += 1,
                Ok(Ok(false)) => skipped += 1,
                Ok(Err(e)) => {
                    failed += 1;
                    tracing::debug!(error = %e, "visual alert reindex item failed");
                }
                Err(e) => {
                    failed += 1;
                    tracing::warn!(error = %e, "visual alert reindex join error");
                }
            }
        }
        let vlm_queued = if self.pick_real_vlm_model().is_some() && !vlm_targets.is_empty() {
            // Skip alerts that already have an active background VLM caption task in flight.
            let pending_vlm: Vec<String> = {
                let inflight = self
                    .vlm_backfill_inflight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                vlm_targets
                    .into_iter()
                    .filter(|aid| !inflight.contains(aid))
                    .collect()
            };
            let count = pending_vlm.len();
            if count > 0 {
                let bg_app = self.clone();
                tokio::spawn(async move {
                    for aid in pending_vlm {
                        if let Err(e) = bg_app.describe_alert_with_vlm_inner(&aid, force).await {
                            tracing::debug!(
                                alert_id = %aid,
                                error = %e,
                                "background VLM alert caption failed"
                            );
                        }
                    }
                });
            }
            count
        } else {
            0
        };
        json!({
            "ok": true,
            "processed": processed,
            "updated": updated,
            "skipped": skipped,
            "failed": failed,
            "vlm_queued": vlm_queued,
            "latency_ms": start.elapsed().as_millis() as u64,
        })
    }

    /// Persists visual evidence images and creates a structured Alert record for pipeline runs
    /// involving vision algorithms, streams, or VLM review.
    pub fn record_pipeline_alert(
        &self,
        pipeline_id: &str,
        run_id: &str,
        input: &Value,
        raw_result: &Value,
    ) -> anyhow::Result<Option<Value>> {
        let trace = raw_result["trace"].as_array();
        let has_vlm = trace.is_some_and(|steps| {
            steps
                .iter()
                .any(|s| s["type"].as_str() == Some("vlm_analyze"))
        });
        let has_algo = trace.is_some_and(|steps| {
            steps
                .iter()
                .any(|s| s["type"].as_str() == Some("algorithm"))
        });
        let stream_id = extract_str(input, "stream_id")
            .or_else(|| extract_str(raw_result, "stream_id"))
            .map(str::to_owned);

        if !has_vlm && !has_algo && stream_id.is_none() {
            return Ok(None);
        }

        let alert_id = format!("al_{}", id());
        let mut evidence = serde_json::Map::new();

        // Full original frame
        let full_b64 = extract_str(raw_result, "full_image")
            .or_else(|| extract_str(input, "image"))
            .or_else(|| extract_str(raw_result, "image"));
        if let Some(b64) = full_b64
            && let Ok(url) = self
                .artifacts
                .save_evidence_base64(&alert_id, "full.jpg", b64)
        {
            evidence.insert("full".into(), json!(url));
        }

        // Annotated frame from small model
        if let Some(b64) = extract_str(raw_result, "annotated_image")
            && let Ok(url) = self
                .artifacts
                .save_evidence_base64(&alert_id, "annotated.jpg", b64)
        {
            evidence.insert("annotated".into(), json!(url));
        }

        // Multi-frame temporal strip
        if let Some(b64) = extract_str(input, "keyframes_strip")
            .or_else(|| extract_str(raw_result, "keyframes_strip"))
            && let Ok(url) = self
                .artifacts
                .save_evidence_base64(&alert_id, "strip.jpg", b64)
        {
            evidence.insert("strip".into(), json!(url));
        }

        // Target crops (Top-K)
        let mut crop_urls: Vec<Value> = Vec::new();
        if let Some(crops) = raw_result["crop_images"].as_array() {
            for (idx, crop) in crops.iter().take(4).enumerate() {
                if let Some(b64) = crop.as_str()
                    && let Ok(url) = self.artifacts.save_evidence_base64(
                        &alert_id,
                        &format!("crop_{idx}.jpg"),
                        b64,
                    )
                {
                    crop_urls.push(json!(url));
                }
            }
        }
        if !crop_urls.is_empty() {
            evidence.insert("crops".into(), Value::Array(crop_urls));
        }

        let stream_row = stream_id
            .as_deref()
            .and_then(|sid| self.db.get("streams", sid).ok());
        let stream_name = stream_row
            .as_ref()
            .and_then(|s| s["name"].as_str().map(str::to_owned))
            .or_else(|| extract_str(input, "stream_name").map(str::to_owned))
            .or_else(|| stream_id.clone());
        let tenant_id = extract_str(input, "tenant_id")
            .or_else(|| extract_str(raw_result, "tenant_id"))
            .or_else(|| {
                stream_row
                    .as_ref()
                    .and_then(|s| extract_str(s, "tenant_id"))
            })
            .map(str::to_owned);
        let external_id = extract_str(input, "external_id")
            .or_else(|| extract_str(raw_result, "external_id"))
            .map(str::to_owned);
        let stream_external_id = extract_str(input, "stream_external_id")
            .or_else(|| {
                stream_row
                    .as_ref()
                    .and_then(|s| extract_str(s, "external_id"))
            })
            .map(str::to_owned);
        let region = extract_str(input, "region")
            .or_else(|| stream_row.as_ref().and_then(|s| extract_str(s, "region")))
            .map(str::to_owned);
        let metadata = if input["metadata"].is_object() {
            input["metadata"].clone()
        } else if let Some(sr) = stream_row.as_ref()
            && sr["metadata"].is_object()
        {
            sr["metadata"].clone()
        } else {
            Value::Null
        };

        let detections = raw_result["detections"]
            .as_array()
            .or_else(|| input["detections"].as_array())
            .cloned()
            .unwrap_or_default();
        let small_score = raw_result["score"]
            .as_f64()
            .or_else(|| input["score"].as_f64())
            .unwrap_or(0.0);
        let algorithm_id = trace
            .and_then(|steps| {
                steps
                    .iter()
                    .find(|s| s["type"].as_str() == Some("algorithm"))
                    .and_then(|s| s["output"]["algorithm_id"].as_str())
            })
            .or_else(|| extract_str(input, "algorithm_id"))
            .or_else(|| extract_str(raw_result, "algorithm_id"))
            .unwrap_or_default()
            .to_owned();

        let vlm_confirmed = raw_result["confirmed"].as_bool();
        let is_rule_filtered = raw_result["filtered"] == true;
        let triage_result = if has_vlm {
            if vlm_confirmed == Some(true) {
                "confirmed"
            } else {
                "filtered"
            }
        } else if is_rule_filtered {
            "rule_filtered"
        } else if !detections.is_empty() || small_score > 0.0 {
            "direct_confirmed"
        } else {
            "screened"
        };

        let initial_status = match triage_result {
            "confirmed" | "direct_confirmed" => "pending",
            "filtered" | "rule_filtered" => "auto_filtered",
            _ => "pending",
        };

        let risk_level = extract_str(raw_result, "risk_level")
            .unwrap_or_else(|| {
                if triage_result == "filtered" || triage_result == "rule_filtered" {
                    "low"
                } else if small_score >= 0.75 || vlm_confirmed == Some(true) {
                    "high"
                } else {
                    "medium"
                }
            })
            .to_owned();

        let vlm_latency_ms = raw_result["vlm_latency_ms"].as_u64().unwrap_or(0);
        let vlm_in_tokens = raw_result["vlm_input_tokens"].as_u64().unwrap_or(0);
        let vlm_out_tokens = raw_result["vlm_output_tokens"].as_u64().unwrap_or(0);
        let vlm_scene_tags = flows::normalize_scene_tags(raw_result.get("scene_tags"));
        let vlm_review = if has_vlm {
            let mut obj = json!({
                "model": raw_result["vlm_model"].as_str().unwrap_or(""),
                "confirmed": vlm_confirmed.unwrap_or(false),
                "confidence": raw_result["vlm_confidence"].as_f64(),
                "risk_level": risk_level,
                "description": raw_result["description"].as_str().unwrap_or(""),
                "reason": raw_result["reason"].as_str().unwrap_or(""),
                "latency_ms": vlm_latency_ms,
                "input_tokens": vlm_in_tokens,
                "output_tokens": vlm_out_tokens,
            });
            if !vlm_scene_tags.is_empty() {
                obj["scene_tags"] = json!(vlm_scene_tags);
            }
            obj
        } else {
            Value::Null
        };

        let mut visual_index = raw_result
            .get("visual_index")
            .and_then(normalize_visual_index)
            .or_else(|| input.get("visual_index").and_then(normalize_visual_index))
            .unwrap_or(Value::Null);
        if !vlm_scene_tags.is_empty() {
            merge_scene_tags_into_visual_index(&mut visual_index, &vlm_scene_tags);
        }

        let analysis_mode = extract_str(raw_result, "analysis_mode")
            .or_else(|| extract_str(input, "analysis_mode"))
            .or_else(|| {
                stream_row
                    .as_ref()
                    .and_then(|s| extract_str(s, "analysis_mode"))
            })
            .map(str::to_owned);
        let engine = extract_str(raw_result, "engine")
            .or_else(|| extract_str(input, "engine"))
            .or_else(|| stream_row.as_ref().and_then(|s| extract_str(s, "engine")))
            .map(str::to_owned);
        let active_plugins = raw_result["active_plugins"]
            .as_array()
            .or_else(|| input["active_plugins"].as_array())
            .cloned()
            .unwrap_or_default();
        let trigger_route = extract_str(raw_result, "trigger_route").map(str::to_owned);
        let evidence_mode = extract_str(raw_result, "evidence_mode").map(str::to_owned);
        let decision_mode = extract_str(raw_result, "decision_mode").map(str::to_owned);
        let fused_score = raw_result["fused_score"].as_f64();

        let created = now();
        let mut alert = json!({
            "id": alert_id,
            "run_id": run_id,
            "pipeline_id": pipeline_id,
            "stream_id": stream_id,
            "stream_name": stream_name,
            "analysis_mode": analysis_mode,
            "engine": engine,
            "active_plugins": active_plugins,
            "trigger_route": trigger_route,
            "evidence_mode": evidence_mode,
            "decision_mode": decision_mode,
            "fused_score": fused_score,
            "tenant_id": tenant_id,
            "external_id": external_id,
            "stream_external_id": stream_external_id,
            "region": region,
            "metadata": metadata,
            "created": created,
            "triage_result": triage_result,
            "status": initial_status,
            "risk_level": risk_level,
            "small_model": {
                "algorithm_id": algorithm_id,
                "engine": engine,
                "plugins": active_plugins,
                "score": small_score,
                "detections": detections,
                "detection_count": detections.len(),
                "frame_width": input["frame_width"].as_u64().or_else(|| raw_result["frame_width"].as_u64()),
                "frame_height": input["frame_height"].as_u64().or_else(|| raw_result["frame_height"].as_u64()),
            },
            "vlm_review": vlm_review,
            "visual_index": visual_index,
            "answer": raw_result["answer"].as_str().unwrap_or(""),
            "evidence": Value::Object(evidence),
            "human_feedback": Value::Null,
        });

        self.db.put("alerts", &alert)?;
        self.enrich_alert_evidence(&mut alert, None);

        // Non-blocking async visual description backfill when `visual_index` or `vlm_caption` is missing.
        let need_local = (!has_meaningful_visual_index(&alert)
            || !has_visual_image_features(&alert))
            && self.worker_for(&Value::Null).is_ok();
        let need_vlm =
            !cfg!(test) && !has_current_vlm_caption(&alert) && self.pick_real_vlm_model().is_some();
        if alert["evidence"]["full"].is_string()
            && (need_local || need_vlm)
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let bg_app = self.clone();
            let bg_alert_id = alert_id.clone();
            handle.spawn(async move {
                if need_local && let Err(e) = bg_app.describe_and_update_alert(&bg_alert_id).await {
                    tracing::debug!(
                        alert_id = %bg_alert_id,
                        error = %e,
                        "background visual_index backfill skipped"
                    );
                }
                if need_vlm && let Err(e) = bg_app.describe_alert_with_vlm(&bg_alert_id).await {
                    tracing::debug!(
                        alert_id = %bg_alert_id,
                        error = %e,
                        "background VLM caption backfill skipped"
                    );
                }
            });
        }

        // Update funnel counters
        self.db.count("alerts_screened")?;
        if has_vlm {
            self.db.count("alerts_vlm_reviewed")?;
            self.db.count_by("vlm_latency_ms_total", vlm_latency_ms)?;
            self.db
                .count_by("vlm_tokens_total", vlm_in_tokens + vlm_out_tokens)?;
            if triage_result == "filtered" {
                self.db.count("alerts_vlm_filtered")?;
            }
        }
        match triage_result {
            "confirmed" => {
                self.db.count("alerts_confirmed")?;
            }
            "direct_confirmed" => {
                self.db.count("alerts_confirmed")?;
                self.db.count("alerts_direct_confirmed")?;
            }
            _ => {}
        }

        // Auto-mine hard negatives when VLM filters out a mid/high-score small-model trigger
        if triage_result == "filtered" && small_score >= 0.45 {
            let _ = self.upsert_feedback_sample(
                &alert,
                "false_positive",
                "auto_hard_negative",
                None,
                raw_result["reason"]
                    .as_str()
                    .or_else(|| raw_result["description"].as_str()),
            );
        }

        // Index for semantic alert search ("以文搜告警")
        if let Err(e) = self.index_alert_record(&alert) {
            tracing::warn!(alert_id = %alert_id, error = %e, "failed to index alert semantics");
        }

        let _ = self.events.send(json!({
            "id": id(),
            "event": "alert.recorded",
            "created": created,
            "data": {
                "alert_id": alert_id,
                "tenant_id": tenant_id,
                "external_id": external_id,
                "stream_external_id": stream_external_id,
                "region": region,
                "triage_result": triage_result,
                "status": initial_status,
                "risk_level": risk_level,
                "stream_id": stream_id,
                "stream_name": stream_name,
                "pipeline_id": pipeline_id,
                "evidence_urls": alert["evidence_urls"].clone(),
            }
        }));

        Ok(Some(alert))
    }
}

pub async fn list_alerts(State(app): State<App>, Query(q): Query<HashMap<String, String>>) -> Api {
    let app_for_blocking = app.clone();
    let payload = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
        let status = q.get("status").map(|s| s.trim()).filter(|s| !s.is_empty());
        let triage = q
            .get("triage_result")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        let stream_id = q
            .get("stream_id")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        let pipeline_id = q
            .get("pipeline_id")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        let risk_level = q
            .get("risk_level")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        let tenant_id = q
            .get("tenant_id")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        let external_id = q
            .get("external_id")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        let keyword = q
            .get("q")
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let page = q
            .get("page")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        let page_size = q
            .get("page_size")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(24)
            .clamp(1, 200);

        // Fast path: push all structured filters into indexed SQL and paginate in the database,
        // avoiding loading thousands of alert JSON bodies on every page change.
        if keyword.is_none() {
            let mut filters: Vec<JsonFilter<'_>> = Vec::new();
            if let Some(st) = status {
                filters.push(JsonFilter::Eq {
                    field: "status",
                    value: st,
                });
            }
            if let Some(tr) = triage {
                filters.push(JsonFilter::Eq {
                    field: "triage_result",
                    value: tr,
                });
            }
            if let Some(sid) = stream_id {
                filters.push(JsonFilter::Eq {
                    field: "stream_id",
                    value: sid,
                });
            }
            if let Some(pid) = pipeline_id {
                filters.push(JsonFilter::Eq {
                    field: "pipeline_id",
                    value: pid,
                });
            }
            if let Some(rl) = risk_level {
                filters.push(JsonFilter::Eq {
                    field: "risk_level",
                    value: rl,
                });
            }
            if let Some(tid) = tenant_id {
                filters.push(JsonFilter::Eq {
                    field: "tenant_id",
                    value: tid,
                });
            }
            let ext_pairs =
                external_id.map(|eid| [("external_id", eid), ("stream_external_id", eid)]);
            if let Some(ref pairs) = ext_pairs {
                filters.push(JsonFilter::OrEq { pairs });
            }
            let offset = (page - 1).saturating_mul(page_size);
            let (mut items, total) = app_for_blocking
                .db
                .query_page("alerts", &filters, page_size, offset)?;
            for item in &mut items {
                app_for_blocking.enrich_alert_evidence(item, None);
            }
            return Ok(json!({
                "items": items,
                "total": total,
                "page": page,
                "page_size": page_size,
            }));
        }

        let all = app_for_blocking.db.list_limit("alerts", 5000)?;
        let filtered: Vec<Value> = all
            .into_iter()
            .filter(|a| {
                if let Some(st) = status
                    && a["status"].as_str() != Some(st)
                {
                    return false;
                }
                if let Some(tr) = triage
                    && a["triage_result"].as_str() != Some(tr)
                {
                    return false;
                }
                if let Some(sid) = stream_id
                    && a["stream_id"].as_str() != Some(sid)
                {
                    return false;
                }
                if let Some(pid) = pipeline_id
                    && a["pipeline_id"].as_str() != Some(pid)
                {
                    return false;
                }
                if let Some(rl) = risk_level
                    && a["risk_level"].as_str() != Some(rl)
                {
                    return false;
                }
                if let Some(tid) = tenant_id
                    && a["tenant_id"].as_str() != Some(tid)
                {
                    return false;
                }
                if let Some(eid) = external_id
                    && a["external_id"].as_str() != Some(eid)
                    && a["stream_external_id"].as_str() != Some(eid)
                {
                    return false;
                }
                if let Some(ref kw) = keyword {
                    let hay = build_alert_search_text(a).to_ascii_lowercase();
                    if !hay.contains(kw) {
                        return false;
                    }
                }
                true
            })
            .collect();

        let total = filtered.len();
        let offset = (page - 1).saturating_mul(page_size);
        let mut items: Vec<Value> = filtered.into_iter().skip(offset).take(page_size).collect();
        for item in &mut items {
            app_for_blocking.enrich_alert_evidence(item, None);
        }

        Ok(json!({
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        }))
    })
    .await
    .map_err(|e| anyhow::anyhow!("list alerts task failed: {e}"))??;
    Ok(Json(payload))
}

pub async fn get_alert(State(app): State<App>, Path(alert_id): Path<String>) -> Api {
    let mut alert = app.db.get("alerts", &alert_id)?;
    app.enrich_alert_evidence(&mut alert, None);
    Ok(Json(alert))
}

pub async fn alert_stats(State(app): State<App>) -> Api {
    tokio::task::spawn_blocking(move || alert_stats_for_tenant(&app, None))
        .await
        .map_err(|e| anyhow::anyhow!("alert stats task failed: {e}"))?
}

pub(crate) fn alert_stats_for_tenant(app: &App, tenant_id: Option<&str>) -> Api {
    // Only project the small scalar fields needed for aggregation; alert bodies contain
    // evidence maps and VLM payloads that are costly to deserialize on every dashboard refresh.
    const FIELDS: &[&str] = &[
        "triage_result",
        "status",
        "stream_name",
        "stream_id",
        "risk_level",
        "vlm_review.latency_ms",
        "vlm_review.input_tokens",
        "vlm_review.output_tokens",
    ];
    let filter = tenant_id.map(|tid| ("tenant_id", tid));
    let rows = app.db.project_rows("alerts", FIELDS, filter, 5000)?;
    let metrics = if tenant_id.is_none() {
        app.db.metrics()?
    } else {
        json!({})
    };

    let mut screened = 0u64;
    let mut vlm_reviewed = 0u64;
    let mut vlm_filtered = 0u64;
    let mut confirmed = 0u64;
    let mut direct_confirmed = 0u64;
    let mut rule_filtered = 0u64;
    let mut pending = 0u64;
    let mut human_confirmed = 0u64;
    let mut human_fp = 0u64;
    let mut human_ignored = 0u64;
    let mut total_vlm_latency = 0u64;
    let mut total_vlm_tokens = 0u64;
    let mut by_stream: BTreeMap<String, u64> = BTreeMap::new();
    let mut by_risk: BTreeMap<String, u64> = BTreeMap::new();

    for row in &rows {
        screened += 1;
        let tr = row[0].as_str().unwrap_or("");
        match tr {
            "confirmed" => {
                vlm_reviewed += 1;
                confirmed += 1;
            }
            "filtered" => {
                vlm_reviewed += 1;
                vlm_filtered += 1;
            }
            "direct_confirmed" => {
                confirmed += 1;
                direct_confirmed += 1;
            }
            "rule_filtered" => {
                rule_filtered += 1;
            }
            _ => {}
        }
        match row[1].as_str().unwrap_or("") {
            "pending" => pending += 1,
            "confirmed" => human_confirmed += 1,
            "false_positive" => human_fp += 1,
            "ignored" => human_ignored += 1,
            _ => {}
        }
        total_vlm_latency += row[5].as_u64().unwrap_or(0);
        total_vlm_tokens += row[6].as_u64().unwrap_or(0) + row[7].as_u64().unwrap_or(0);
        if let Some(sname) = row[2]
            .as_str()
            .or_else(|| row[3].as_str())
            .filter(|s| !s.is_empty())
        {
            *by_stream.entry(sname.to_owned()).or_default() += 1;
        }
        let risk = row[4].as_str().unwrap_or("medium");
        *by_risk.entry(risk.to_owned()).or_default() += 1;
    }

    let eff_screened = screened.max(metrics["alerts_screened"].as_u64().unwrap_or(0));
    let eff_vlm_reviewed = vlm_reviewed.max(metrics["alerts_vlm_reviewed"].as_u64().unwrap_or(0));
    let eff_vlm_filtered = vlm_filtered.max(metrics["alerts_vlm_filtered"].as_u64().unwrap_or(0));
    let eff_confirmed = confirmed.max(metrics["alerts_confirmed"].as_u64().unwrap_or(0));
    let eff_direct_confirmed =
        direct_confirmed.max(metrics["alerts_direct_confirmed"].as_u64().unwrap_or(0));
    let eff_vlm_tokens = total_vlm_tokens.max(metrics["vlm_tokens_total"].as_u64().unwrap_or(0));
    let eff_vlm_latency =
        total_vlm_latency.max(metrics["vlm_latency_ms_total"].as_u64().unwrap_or(0));

    let fp_reduction_rate = if eff_vlm_reviewed > 0 {
        ((eff_vlm_filtered as f64 / eff_vlm_reviewed as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let avg_vlm_latency_ms = eff_vlm_latency.checked_div(eff_vlm_reviewed).unwrap_or(0);

    let sample_count = app.db.count_kind("feedback_samples").unwrap_or(0);
    let memory_count = app.db.count_kind("negative_memories").unwrap_or(0);

    Ok(Json(json!({
        "screened": eff_screened,
        "vlm_reviewed": eff_vlm_reviewed,
        "vlm_filtered": eff_vlm_filtered,
        "confirmed": eff_confirmed,
        "direct_confirmed": eff_direct_confirmed,
        "rule_filtered": rule_filtered,
        "false_positive_reduction_rate": fp_reduction_rate,
        "avg_vlm_latency_ms": avg_vlm_latency_ms,
        "vlm_tokens_total": eff_vlm_tokens,
        "pending": pending,
        "human_confirmed": human_confirmed,
        "human_false_positive": human_fp,
        "human_ignored": human_ignored,
        "feedback_samples": sample_count,
        "negative_memories": memory_count,
        "by_stream": by_stream,
        "by_risk": by_risk,
    })))
}

#[derive(Deserialize)]
pub struct TriageBody {
    pub verdict: String,
    #[serde(default)]
    pub corrected_label: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub add_to_negative_memory: Option<bool>,
}

pub async fn triage_alert(
    State(app): State<App>,
    Path(alert_id): Path<String>,
    Json(body): Json<TriageBody>,
) -> Api {
    let verdict = body.verdict.trim();
    if !matches!(
        verdict,
        "confirmed" | "false_positive" | "ignored" | "pending"
    ) {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "invalid verdict: expected confirmed|false_positive|ignored|pending".into(),
        ));
    }
    let mut alert = app.db.get("alerts", &alert_id)?;
    let ts = now();
    alert["status"] = json!(verdict);
    alert["human_feedback"] = json!({
        "verdict": verdict,
        "corrected_label": body.corrected_label,
        "note": body.note,
        "updated_at": ts,
    });
    app.db.put("alerts", &alert)?;

    // Record into Data Flywheel feedback samples
    if matches!(verdict, "confirmed" | "false_positive") {
        let _ = app.upsert_feedback_sample(
            &alert,
            verdict,
            "human_triage",
            body.corrected_label.as_deref(),
            body.note.as_deref(),
        );
    }

    // Immediate loop: append negative memory rule on human false_positive
    if verdict == "false_positive" && body.add_to_negative_memory.unwrap_or(true) {
        let _ = app.record_negative_memory_from_alert(&alert, body.note.as_deref());
    }

    // Re-index alert with human note / corrected label
    let _ = app.index_alert_record(&alert);
    let _ = app.emit(
        "alert.triaged",
        json!({
            "alert_id": alert_id,
            "verdict": verdict,
            "tenant_id": alert["tenant_id"].clone(),
            "external_id": alert["external_id"].clone(),
            "stream_id": alert["stream_id"].clone(),
            "stream_external_id": alert["stream_external_id"].clone(),
        }),
        None,
    );

    app.enrich_alert_evidence(&mut alert, None);
    Ok(Json(alert))
}

#[derive(Deserialize)]
pub struct BatchTriageBody {
    pub ids: Vec<String>,
    pub verdict: String,
    #[serde(default)]
    pub note: Option<String>,
}

pub async fn batch_triage(State(app): State<App>, Json(body): Json<BatchTriageBody>) -> Api {
    let verdict = body.verdict.trim();
    if !matches!(
        verdict,
        "confirmed" | "false_positive" | "ignored" | "pending"
    ) {
        return Err(Error(StatusCode::BAD_REQUEST, "invalid verdict".into()));
    }
    if body.ids.is_empty() || body.ids.len() > 200 {
        return Err(Error(StatusCode::BAD_REQUEST, "1..200 ids required".into()));
    }
    let ts = now();
    let mut updated = 0usize;
    for alert_id in &body.ids {
        if let Ok(mut alert) = app.db.get("alerts", alert_id) {
            alert["status"] = json!(verdict);
            alert["human_feedback"] = json!({
                "verdict": verdict,
                "note": body.note,
                "updated_at": ts,
            });
            app.db.put("alerts", &alert)?;
            if matches!(verdict, "confirmed" | "false_positive") {
                let _ = app.upsert_feedback_sample(
                    &alert,
                    verdict,
                    "human_triage",
                    None,
                    body.note.as_deref(),
                );
            }
            if verdict == "false_positive" {
                let _ = app.record_negative_memory_from_alert(&alert, body.note.as_deref());
            }
            let _ = app.index_alert_record(&alert);
            updated += 1;
        }
    }
    Ok(Json(json!({"ok": true, "updated": updated})))
}

#[derive(Deserialize, Default)]
pub struct ReindexAlertsBody {
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub limit: Option<usize>,
}

pub async fn reindex_alerts(State(app): State<App>, body: Option<Json<ReindexAlertsBody>>) -> Api {
    let opts = body.map(|Json(b)| b).unwrap_or_default();
    let limit = opts.limit.unwrap_or(500).clamp(1, 2000);
    Ok(Json(app.reindex_alert_visuals(opts.force, limit).await))
}

#[derive(Deserialize, Clone)]
pub struct SearchAlertsBody {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub image: Option<String>,
    #[serde(default)]
    pub source_alert_id: Option<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stream_id: Option<String>,
    #[serde(default)]
    pub triage_result: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub external_id: Option<String>,
    #[serde(default)]
    pub rerank: Option<bool>,
}

fn normalize_semantic_text(input: &str) -> String {
    let mut s = input.trim().to_lowercase();
    for (from, to) in [
        ("没有带", "没有戴"),
        ("未带", "未戴"),
        ("没带", "没戴"),
        ("不带", "不戴"),
        ("安全头盔", "安全帽"),
        ("工程头盔", "安全帽"),
        ("头盔", "安全帽"),
        ("反光背心", "反光衣"),
        ("反光服", "反光衣"),
        ("安全背心", "反光衣"),
        ("着火", "明火"),
        ("起火", "明火"),
        ("火苗", "明火"),
        ("火焰", "明火"),
        ("冒烟", "烟雾"),
        ("no_helmet", "未戴安全帽"),
        ("helmet_ok", "佩戴安全帽"),
        ("no_vest", "未穿反光衣"),
        ("vest_ok", "穿反光衣"),
        ("cell_phone", "手机"),
        ("cell phone", "手机"),
        ("cellphone", "手机"),
        ("白t恤", "白色上衣"),
        ("白t", "白色上衣"),
        ("白衬衫", "白色上衣"),
        ("白外套", "白色上衣"),
        ("白卫衣", "白色上衣"),
        ("白上衣", "白色上衣"),
        ("白衣服", "白色衣服"),
        ("穿白衣", "白色衣服"),
        ("白衣", "白色衣服"),
        ("黑t恤", "黑色上衣"),
        ("黑t", "黑色上衣"),
        ("黑衬衫", "黑色上衣"),
        ("黑外套", "黑色上衣"),
        ("黑卫衣", "黑色上衣"),
        ("黑上衣", "黑色上衣"),
        ("黑衣服", "黑色衣服"),
        ("穿黑衣", "黑色衣服"),
        ("黑衣", "黑色衣服"),
        ("灰外套", "灰色上衣"),
        ("灰上衣", "灰色上衣"),
        ("灰衣服", "灰色衣服"),
        ("灰衣", "灰色衣服"),
        ("红外套", "红色上衣"),
        ("红上衣", "红色上衣"),
        ("红衣服", "红色衣服"),
        ("红衣", "红色衣服"),
        ("蓝外套", "蓝色上衣"),
        ("蓝上衣", "蓝色上衣"),
        ("蓝衣服", "蓝色衣服"),
        ("蓝衣", "蓝色衣服"),
        ("绿外套", "绿色上衣"),
        ("绿上衣", "绿色上衣"),
        ("绿衣服", "绿色衣服"),
        ("绿衣", "绿色衣服"),
        ("黄外套", "黄色上衣"),
        ("黄上衣", "黄色上衣"),
        ("黄衣服", "黄色衣服"),
        ("黄衣", "黄色衣服"),
        ("白裤", "白色裤子"),
        ("黑裤", "黑色裤子"),
        ("蓝裤", "蓝色裤子"),
        ("灰裤", "灰色裤子"),
        ("玩手机", "手持手机"),
        ("拿手机", "手持手机"),
        ("打电话", "手持手机"),
        ("看手机", "手持手机"),
        ("看电脑", "电脑"),
        ("笔记本电脑", "电脑"),
        ("笔记本", "电脑"),
    ] {
        if s.contains(from) {
            s = s.replace(from, to);
        }
    }
    s
}

struct ColorDef {
    canonical: &'static str,
    aliases: &'static [&'static str],
    short_char: &'static str,
}

const COLOR_DEFS: &[ColorDef] = &[
    ColorDef {
        canonical: "白色",
        aliases: &["白色", "纯白", "米白", "浅白", "乳白"],
        short_char: "白",
    },
    ColorDef {
        canonical: "黑色",
        aliases: &["黑色", "纯黑", "深黑", "墨黑"],
        short_char: "黑",
    },
    ColorDef {
        canonical: "灰色",
        aliases: &["灰色", "浅灰", "深灰", "银灰"],
        short_char: "灰",
    },
    ColorDef {
        canonical: "红色",
        aliases: &["红色", "深红", "暗红", "大红"],
        short_char: "红",
    },
    ColorDef {
        canonical: "蓝色",
        aliases: &["蓝色", "深蓝", "浅蓝", "天蓝", "藏蓝", "牛仔蓝"],
        short_char: "蓝",
    },
    ColorDef {
        canonical: "绿色",
        aliases: &["绿色", "深绿", "浅绿", "军绿", "墨绿"],
        short_char: "绿",
    },
    ColorDef {
        canonical: "黄色",
        aliases: &["黄色", "亮黄", "明黄", "浅黄"],
        short_char: "黄",
    },
    ColorDef {
        canonical: "橙色",
        aliases: &["橙色", "橘色", "橘黄", "橙红"],
        short_char: "橙",
    },
    ColorDef {
        canonical: "棕色",
        aliases: &["棕色", "褐色", "咖啡色", "卡其色", "米色"],
        short_char: "棕",
    },
    ColorDef {
        canonical: "紫色",
        aliases: &["紫色", "深紫", "浅紫"],
        short_char: "紫",
    },
    ColorDef {
        canonical: "粉色",
        aliases: &["粉色", "粉红", "浅粉"],
        short_char: "粉",
    },
];

struct ConceptDef {
    canonical: &'static str,
    aliases: &'static [&'static str],
    kind: ConceptKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConceptKind {
    UpperWear,
    LowerWear,
    Phone,
    Bag,
    Female,
    Male,
    General,
}

const CONCEPT_DEFS: &[ConceptDef] = &[
    ConceptDef {
        canonical: "衣服",
        aliases: &[
            "白色衣服",
            "黑色衣服",
            "灰色衣服",
            "红色衣服",
            "蓝色衣服",
            "绿色衣服",
            "黄色衣服",
            "橙色衣服",
            "棕色衣服",
            "紫色衣服",
            "粉色衣服",
            "衣服",
            "上衣",
            "外套",
            "羽绒服",
            "夹克",
            "卫衣",
            "毛衣",
            "风衣",
            "大衣",
            "着装",
            "衬衫",
            "t恤",
            "服装",
            "衣着",
            "上装",
            "白衣",
            "黑衣",
            "灰衣",
            "红衣",
            "蓝衣",
            "绿衣",
            "黄衣",
        ],
        kind: ConceptKind::UpperWear,
    },
    ConceptDef {
        canonical: "裤子",
        aliases: &["裤子", "下装", "长裤", "短裤", "牛仔裤", "西裤"],
        kind: ConceptKind::LowerWear,
    },
    ConceptDef {
        canonical: "手机",
        aliases: &[
            "拿着手机",
            "手持手机",
            "拿手机",
            "玩手机",
            "打电话",
            "看手机",
            "用手机",
            "手机",
            "cell phone",
            "cellphone",
            "phone",
            "移动电话",
        ],
        kind: ConceptKind::Phone,
    },
    ConceptDef {
        canonical: "电脑",
        aliases: &[
            "操作电脑",
            "笔记本电脑",
            "看电脑",
            "用电脑",
            "笔记本",
            "电脑",
            "laptop",
            "computer",
        ],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "显示器",
        aliases: &[
            "显示器",
            "屏幕",
            "电视机",
            "电视",
            "monitor",
            "screen",
            "tv",
        ],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "背包",
        aliases: &["背背包", "双肩包", "单肩包", "书包", "背包", "backpack"],
        kind: ConceptKind::Bag,
    },
    ConceptDef {
        canonical: "手提包",
        aliases: &["手提包", "拎着包", "拎包", "挎包", "包包", "handbag"],
        kind: ConceptKind::Bag,
    },
    ConceptDef {
        canonical: "安全帽",
        aliases: &["安全帽", "头盔", "工程帽", "helmet"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "反光衣",
        aliases: &["反光衣", "反光背心", "安全背心", "背心", "马甲", "vest"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "眼镜",
        aliases: &["戴着眼镜", "戴眼镜", "眼镜", "glasses"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "抽烟",
        aliases: &["抽烟", "吸烟", "香烟", "烟头", "smoking", "cigarette"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "汽车",
        aliases: &["汽车", "车辆", "轿车", "小车", "car"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "货车",
        aliases: &["货车", "卡车", "truck"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "公交车",
        aliases: &["公交车", "大巴", "巴士", "bus"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "自行车",
        aliases: &["自行车", "单车", "bicycle"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "摩托车",
        aliases: &["摩托车", "电动车", "机车", "motorcycle"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "明火",
        aliases: &["明火", "火焰", "着火", "起火", "fire", "flame"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "烟雾",
        aliases: &["烟雾", "冒烟", "浓烟", "smoke"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "划痕",
        aliases: &["划痕", "刮痕", "scratch"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "缺陷",
        aliases: &["表面异常", "缺陷", "anomaly", "defect"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "水瓶",
        aliases: &["矿泉水瓶", "塑料瓶", "水瓶", "瓶子", "bottle"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "杯子",
        aliases: &["水杯", "茶杯", "杯子", "cup"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "椅子",
        aliases: &["椅子", "凳子", "座椅", "板凳", "chair"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "桌子",
        aliases: &["办公桌", "会议桌", "餐桌", "书桌", "桌子", "desk", "table"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "键盘",
        aliases: &["键盘", "keyboard"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "鼠标",
        aliases: &["鼠标", "mouse"],
        kind: ConceptKind::General,
    },
    ConceptDef {
        canonical: "行李箱",
        aliases: &["行李箱", "拉杆箱", "suitcase"],
        kind: ConceptKind::Bag,
    },
    ConceptDef {
        canonical: "女性",
        aliases: &[
            "女孩",
            "女生",
            "女子",
            "女性",
            "女士",
            "女人",
            "姑娘",
            "小姐姐",
            "女员工",
            "女工人",
            "女的",
            "她",
            "woman",
            "female",
            "girl",
        ],
        kind: ConceptKind::Female,
    },
    ConceptDef {
        canonical: "男性",
        aliases: &[
            "男孩",
            "男生",
            "男子",
            "男性",
            "男士",
            "男人",
            "小伙",
            "男员工",
            "男工人",
            "男的",
            "他",
            "man",
            "male",
            "boy",
        ],
        kind: ConceptKind::Male,
    },
    ConceptDef {
        canonical: "人",
        aliases: &[
            "作业人员",
            "工作人员",
            "人员",
            "人体",
            "工人",
            "行人",
            "员工",
            "人",
            "person",
            "human",
            "pedestrian",
            "worker",
        ],
        kind: ConceptKind::General,
    },
];

fn find_alias_in_text(norm: &str, alias: &str) -> Option<usize> {
    let is_ascii_alias = alias.is_ascii();
    let mut from = 0usize;
    while let Some(rel) = norm[from..].find(alias) {
        let pos = from + rel;
        let end = pos + alias.len();
        if is_ascii_alias {
            let prev_ok = norm[..pos]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_ascii_alphanumeric());
            let next_ok = norm[end..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_ascii_alphanumeric());
            if prev_ok && next_ok {
                return Some(pos);
            }
        } else if alias == "他" {
            // Avoid matching non-pronoun compounds such as "其他"/"吉他"/"利他"/"排他".
            let prev_ch = norm[..pos].chars().next_back();
            if !matches!(prev_ch, Some('其' | '吉' | '利' | '排' | '无')) {
                return Some(pos);
            }
        } else {
            return Some(pos);
        }
        let step = norm[pos..].chars().next().map_or(1, char::len_utf8);
        from = pos + step;
    }
    None
}

fn concept_matches_text(def: &ConceptDef, norm_text: &str) -> Option<&'static str> {
    for alias in def.aliases {
        if find_alias_in_text(norm_text, alias).is_some() {
            return Some(*alias);
        }
    }
    None
}

fn color_matches_value(color: &ColorDef, raw: &str) -> bool {
    let low = raw.trim().to_lowercase();
    low.contains(color.canonical)
        || color.aliases.iter().any(|a| low.contains(a))
        || low == color.short_char
}

#[derive(Clone)]
struct QueryClause {
    raw: String,
    color: Option<&'static ColorDef>,
    concept: Option<&'static ConceptDef>,
}

fn split_query_clauses(norm_query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut buf = String::new();
    for ch in norm_query.chars() {
        let is_sep = matches!(
            ch,
            ' ' | '\t'
                | '\n'
                | '\r'
                | '，'
                | ','
                | '、'
                | ';'
                | '；'
                | '+'
                | '/'
                | '和'
                | '与'
                | '且'
                | '并'
                | '|'
        );
        if is_sep {
            let trimmed = buf.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
            buf.clear();
        } else {
            buf.push(ch);
        }
    }
    let trimmed = buf.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_owned());
    }
    out
}

fn find_color_spans(norm: &str) -> Vec<(usize, usize, &'static ColorDef)> {
    let mut spans: Vec<(usize, usize, &'static ColorDef)> = Vec::new();
    for c in COLOR_DEFS {
        let mut best: Option<(usize, usize)> = None;
        for a in c.aliases {
            if let Some(pos) = norm.find(a) {
                let end = pos + a.len();
                if best.is_none_or(|(bp, be)| pos < bp || (pos == bp && end > be)) {
                    best = Some((pos, end));
                }
            }
        }
        if best.is_none() {
            for noun in [
                "帽", "衣", "衫", "裤", "裙", "包", "车", "鞋", "凳", "椅", "桌",
            ] {
                let pair = format!("{}{}", c.short_char, noun);
                if let Some(pos) = norm.find(&pair) {
                    best = Some((pos, pos + c.short_char.len()));
                    break;
                }
            }
        }
        if let Some((start, end)) = best {
            spans.push((start, end, c));
        }
    }
    spans.sort_by_key(|(s, _, _)| *s);
    spans
}

fn find_concept_matches_in_text(norm: &str) -> Vec<(usize, usize, &'static ConceptDef)> {
    let mut matches: Vec<(usize, usize, &'static ConceptDef)> = Vec::new();
    for def in CONCEPT_DEFS {
        // Avoid "反光衣" also triggering generic "衣服"
        if def.canonical == "衣服"
            && norm.contains("反光衣")
            && !norm.contains("衣服")
            && !norm.contains("上衣")
        {
            continue;
        }
        let mut best: Option<(usize, usize)> = None;
        for alias in def.aliases {
            if let Some(pos) = find_alias_in_text(norm, alias) {
                let end = pos + alias.len();
                if best.is_none_or(|(bp, be)| {
                    (end - pos) > (be - bp) || ((end - pos) == (be - bp) && pos < bp)
                }) {
                    best = Some((pos, end));
                }
            }
        }
        if let Some((start, end)) = best {
            matches.push((start, end, def));
        }
    }
    // Sort by byte position ascending, then longer span first
    matches.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| (b.1 - b.0).cmp(&(a.1 - a.0))));
    // Drop spans strictly contained in an earlier/longer matched concept (e.g. "作业人员" vs "人")
    let mut filtered: Vec<(usize, usize, &'static ConceptDef)> = Vec::new();
    for m in matches {
        if filtered.iter().any(|k| m.0 >= k.0 && m.1 <= k.1) {
            continue;
        }
        if filtered.iter().any(|k| k.2.canonical == m.2.canonical) {
            continue;
        }
        filtered.push(m);
    }
    filtered
}

fn strip_clause_fillers(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        let next = cur
            .trim_start_matches("正在")
            .trim_start_matches("一个")
            .trim_start_matches("一名")
            .trim_start_matches("一位")
            .trim_start_matches("的")
            .trim_start_matches("在")
            .trim_start_matches("着")
            .trim_start_matches("正")
            .trim_start_matches("里")
            .trim_start_matches("中")
            .trim_start_matches("有")
            .trim_end_matches("正在")
            .trim_end_matches("一个")
            .trim_end_matches("一名")
            .trim_end_matches("一位")
            .trim_end_matches("的")
            .trim_end_matches("在")
            .trim_end_matches("着")
            .trim_end_matches("正")
            .trim_end_matches("里")
            .trim_end_matches("中")
            .trim_end_matches("有")
            .trim();
        if next == cur {
            break;
        }
        cur = next;
    }
    cur
}

fn is_effective_open_term(s: &str) -> bool {
    let mut cjk = 0usize;
    let mut ascii = 0usize;
    for ch in s.chars() {
        if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            cjk += 1;
        } else if ch.is_ascii_alphanumeric() {
            ascii += 1;
        }
    }
    cjk >= 1 || ascii >= 2
}

fn parse_query_clauses(norm_query: &str) -> Vec<QueryClause> {
    let raw_parts = split_query_clauses(norm_query);
    let mut clauses = Vec::new();
    for part in raw_parts {
        // Strip leading neutral action / filler words while preserving the full phrase for open-vocab fallback
        let mut effective = part.as_str();
        loop {
            let trimmed = effective
                .trim_start_matches("正在")
                .trim_start_matches("穿着")
                .trim_start_matches("穿戴")
                .trim_start_matches("戴着")
                .trim_start_matches("佩戴")
                .trim_start_matches("手持")
                .trim_start_matches("拿着")
                .trim_start_matches("坐着")
                .trim_start_matches("坐在")
                .trim_start_matches("站着")
                .trim_start_matches("站在")
                .trim_start_matches("看着")
                .trim_start_matches("玩着")
                .trim_start_matches("穿")
                .trim_start_matches("戴")
                .trim_start_matches("拿")
                .trim_start_matches("的")
                .trim_start_matches("在")
                .trim();
            if trimmed == effective {
                break;
            }
            effective = trimmed;
        }
        if effective.is_empty() {
            effective = part.as_str();
        }
        let color_spans = find_color_spans(effective);
        let concept_matches = find_concept_matches_in_text(effective);

        if !concept_matches.is_empty() {
            let mut used_color_indices: HashSet<usize> = HashSet::new();
            let mut covered: Vec<(usize, usize)> = Vec::new();
            for (c_start, c_end, cdef) in &concept_matches {
                covered.push((*c_start, *c_end));
                // Bind a color if it overlaps the concept span (e.g. "白色衣服") or immediately precedes it within 6 bytes (e.g. "红色的凳子")
                let bound_color = color_spans
                    .iter()
                    .enumerate()
                    .find(|(idx, (col_s, col_e, _))| {
                        if used_color_indices.contains(idx) {
                            return false;
                        }
                        let overlaps = *col_s >= *c_start && *col_s < *c_end;
                        let precedes = *col_e <= *c_start && (*c_start - *col_e) <= 6;
                        overlaps || precedes
                    })
                    .map(|(idx, (col_s, col_e, col))| {
                        used_color_indices.insert(idx);
                        covered.push((*col_s, *col_e));
                        *col
                    });
                let raw_label = if let Some(col) = bound_color {
                    let slice = effective[*c_start..*c_end].to_owned();
                    if slice.contains(col.canonical) || slice.contains(col.short_char) {
                        slice
                    } else {
                        format!("{}{}", col.canonical, slice)
                    }
                } else {
                    effective[*c_start..*c_end].to_owned()
                };
                clauses.push(QueryClause {
                    raw: raw_label,
                    color: bound_color,
                    concept: Some(*cdef),
                });
            }
            // Any leftover unbound color (e.g. "白色" with no noun)
            for (idx, (col_s, col_e, col)) in color_spans.into_iter().enumerate() {
                if !used_color_indices.contains(&idx) {
                    covered.push((col_s, col_e));
                    clauses.push(QueryClause {
                        raw: col.canonical.to_owned(),
                        color: Some(col),
                        concept: None,
                    });
                }
            }
            // Never silently discard unmatched substrings: append meaningful leftovers as open-vocab clauses.
            covered.sort_by_key(|(s, e)| (*s, *e));
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (s, e) in covered {
                if let Some(last) = merged.last_mut()
                    && s <= last.1
                {
                    last.1 = last.1.max(e);
                } else {
                    merged.push((s, e));
                }
            }
            let mut cursor = 0usize;
            for (s, e) in merged
                .into_iter()
                .chain(std::iter::once((effective.len(), effective.len())))
            {
                if cursor < s {
                    let remainder = strip_clause_fillers(&effective[cursor..s]);
                    if is_effective_open_term(remainder) {
                        clauses.push(QueryClause {
                            raw: remainder.to_owned(),
                            color: None,
                            concept: None,
                        });
                    }
                }
                cursor = cursor.max(e);
            }
            continue;
        }

        // No preset concept matched: keep color (if any) + open-vocab phrase cleanly
        let color = color_spans.first().map(|(_, _, c)| *c);
        clauses.push(QueryClause {
            raw: effective.to_owned(),
            color,
            concept: None,
        });
    }
    clauses
}

#[cfg(test)]
pub(crate) fn parse_query_clauses_for_test(query: &str) -> Vec<String> {
    parse_query_clauses(&normalize_semantic_text(query))
        .into_iter()
        .map(|c| {
            if let Some(def) = c.concept {
                if let Some(col) = c.color {
                    format!("{}+{}", col.canonical, def.canonical)
                } else {
                    def.canonical.to_owned()
                }
            } else {
                c.raw
            }
        })
        .collect()
}

fn is_clause_delim(c: char) -> bool {
    matches!(
        c,
        ' ' | '\t'
            | '\n'
            | '\r'
            | '，'
            | ','
            | '。'
            | '.'
            | '！'
            | '!'
            | '？'
            | '?'
            | '；'
            | ';'
            | '|'
            | '：'
            | ':'
            | '、'
            | '('
            | ')'
            | '（'
            | '）'
            | '「'
            | '」'
            | '"'
            | '\''
    )
}

fn is_stop_char(c: char) -> bool {
    matches!(
        c,
        '的' | '了'
            | '在'
            | '是'
            | '有'
            | '和'
            | '与'
            | '或'
            | '及'
            | '个'
            | '名'
            | '一'
            | '中'
            | '内'
            | '处'
            | '着'
            | '被'
            | '把'
            | '将'
            | '向'
            | '到'
            | '为'
            | '于'
    )
}

fn clean_target_stem(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    for verb in [
        "佩戴着",
        "穿着",
        "穿戴着",
        "戴着",
        "佩戴",
        "穿戴",
        "携带",
        "使用",
        "系着",
        "戴",
        "穿",
        "系",
        "有",
    ] {
        if let Some(rest) = s.strip_prefix(verb) {
            s = rest.trim();
            break;
        }
    }
    for color in [
        "黄色的",
        "红色的",
        "蓝色的",
        "白色的",
        "橙色的",
        "绿色的",
        "黑色的",
        "黄色",
        "红色",
        "蓝色",
        "白色",
        "橙色",
        "绿色",
        "黑色",
        "黄",
        "红",
        "蓝",
        "白",
        "橙",
        "绿",
        "黑",
    ] {
        if let Some(rest) = s.strip_prefix(color)
            && rest.chars().count() >= 2
        {
            s = rest.trim();
            break;
        }
    }
    let mut stem = String::new();
    for c in s.chars() {
        if is_clause_delim(c) || matches!(c, '的' | '和' | '与' | '或' | '及' | '且' | '但' | '而')
        {
            break;
        }
        stem.push(c);
    }
    let mut cleaned = stem.trim().to_owned();
    for suffix in ["作业人员", "工作人员", "人员", "工人", "员工", "行人", "人"] {
        if let Some(prefix) = cleaned.strip_suffix(suffix)
            && prefix.chars().count() >= 2
        {
            cleaned = prefix.to_owned();
            break;
        }
    }
    if cleaned.is_empty() || cleaned.chars().all(is_stop_char) {
        None
    } else {
        Some(cleaned)
    }
}

fn extract_negated_targets(norm_q: &str) -> Vec<String> {
    const NEG_PREFIXES: &[&str] = &[
        "没有佩戴",
        "未佩戴",
        "没有戴",
        "没有穿",
        "未穿着",
        "未穿戴",
        "不佩戴",
        "不穿戴",
        "未戴",
        "没戴",
        "不戴",
        "未穿",
        "没穿",
        "不穿",
        "缺少",
        "没有",
        "未见",
        "未发现",
        "without ",
        "missing ",
        "no ",
        "无",
        "未",
        "没",
        "不",
        "非",
    ];
    let mut targets = Vec::new();
    let mut byte_idx = 0usize;
    while byte_idx < norm_q.len() {
        let rest = &norm_q[byte_idx..];
        let matched = NEG_PREFIXES
            .iter()
            .find(|&&pref| rest.starts_with(pref))
            .copied();
        if let Some(pref) = matched {
            let after = &rest[pref.len()..];
            if let Some(stem) = clean_target_stem(after)
                && !targets.contains(&stem)
            {
                targets.push(stem);
            }
            byte_idx += pref.len();
        } else if let Some(ch) = rest.chars().next() {
            byte_idx += ch.len_utf8();
        } else {
            break;
        }
    }
    targets
}

fn extract_affirmative_wearable_targets(norm_q: &str) -> Vec<String> {
    const POS_VERBS: &[&str] = &[
        "佩戴着",
        "佩戴",
        "戴着",
        "穿着",
        "穿戴着",
        "穿戴",
        "戴",
        "穿",
    ];
    let mut targets = Vec::new();
    let mut byte_idx = 0usize;
    while byte_idx < norm_q.len() {
        let rest = &norm_q[byte_idx..];
        let matched = POS_VERBS
            .iter()
            .find(|&&verb| rest.starts_with(verb))
            .copied();
        if let Some(verb) = matched {
            let prev_window: String = norm_q[..byte_idx]
                .chars()
                .rev()
                .take_while(|&c| !is_clause_delim(c))
                .take(4)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let negated_before = prev_window.contains('未')
                || prev_window.contains('没')
                || prev_window.contains('无')
                || prev_window.contains('不')
                || prev_window.contains('非')
                || prev_window.contains('缺');
            if !negated_before {
                let after = &rest[verb.len()..];
                if let Some(stem) = clean_target_stem(after)
                    && stem.chars().count() >= 2
                    && !targets.contains(&stem)
                {
                    targets.push(stem);
                }
            }
            byte_idx += verb.len();
        } else if let Some(ch) = rest.chars().next() {
            byte_idx += ch.len_utf8();
        } else {
            break;
        }
    }
    targets
}

/// Returns `(has_negated_occurrence, has_affirmative_occurrence)` for `target` inside `norm_text`.
fn analyze_target_polarity(norm_text: &str, target: &str) -> (bool, bool) {
    let mut has_neg = false;
    let mut has_aff = false;
    let mut search_from = 0usize;
    while let Some(rel) = norm_text[search_from..].find(target) {
        let start = search_from + rel;
        let prev_window: String = norm_text[..start]
            .chars()
            .rev()
            .take_while(|&c| !is_clause_delim(c))
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let is_neg = prev_window.contains('未')
            || prev_window.contains('没')
            || prev_window.contains('无')
            || prev_window.contains('不')
            || prev_window.contains('非')
            || prev_window.contains('缺')
            || prev_window.contains("without")
            || prev_window.contains("missing")
            || prev_window.contains("no_")
            || prev_window.ends_with("no ");
        if is_neg {
            has_neg = true;
        } else {
            has_aff = true;
        }
        search_from = start + target.len();
    }
    (has_neg, has_aff)
}

fn extract_search_tokens(norm_s: &str) -> (Vec<String>, Vec<String>) {
    let mut bigrams_and_words: Vec<String> = Vec::new();
    let mut unigrams: Vec<String> = Vec::new();
    let mut ascii_word = String::new();
    let mut prev_cjk: Option<char> = None;

    for c in norm_s.chars().chain([' ']) {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            ascii_word.push(c);
            prev_cjk = None;
            continue;
        }
        if !ascii_word.is_empty() {
            let w = std::mem::take(&mut ascii_word);
            if w.len() >= 2 && !bigrams_and_words.contains(&w) {
                bigrams_and_words.push(w.clone());
            }
            if !unigrams.contains(&w) {
                unigrams.push(w);
            }
        }
        if c.is_alphanumeric() && !is_stop_char(c) {
            if let Some(p) = prev_cjk {
                let bg = format!("{p}{c}");
                if !bigrams_and_words.contains(&bg) {
                    bigrams_and_words.push(bg);
                }
            }
            let ug = c.to_string();
            if !unigrams.contains(&ug) {
                unigrams.push(ug);
            }
            prev_cjk = Some(c);
        } else {
            prev_cjk = None;
        }
    }
    (bigrams_and_words, unigrams)
}

struct LexicalQuery {
    norm: String,
    q_vec: Vec<f32>,
    negated_targets: Vec<String>,
    affirmative_targets: Vec<String>,
    tokens: (Vec<String>, Vec<String>),
    clauses: Vec<QueryClause>,
}

impl LexicalQuery {
    fn new(query: &str) -> Self {
        let norm = normalize_semantic_text(query);
        let q_vec = omni_kb::local_vector(&norm);
        let negated_targets = extract_negated_targets(&norm);
        let affirmative_targets = extract_affirmative_wearable_targets(&norm);
        let tokens = extract_search_tokens(&norm);
        let clauses = parse_query_clauses(&norm);
        Self {
            norm,
            q_vec,
            negated_targets,
            affirmative_targets,
            tokens,
            clauses,
        }
    }

    fn polarity_compatible(&self, norm_text: &str) -> bool {
        for target in &self.negated_targets {
            if !analyze_target_polarity(norm_text, target).0 {
                return false;
            }
        }
        for target in &self.affirmative_targets {
            if !analyze_target_polarity(norm_text, target).1 {
                return false;
            }
        }
        true
    }

    fn has_contradiction(&self, norm_text: &str) -> bool {
        for target in &self.negated_targets {
            let (has_neg, has_aff) = analyze_target_polarity(norm_text, target);
            if has_aff && !has_neg {
                return true;
            }
        }
        for target in &self.affirmative_targets {
            let (has_neg, has_aff) = analyze_target_polarity(norm_text, target);
            if has_neg && !has_aff {
                return true;
            }
        }
        false
    }

    /// Rejects explicit opposite-gender candidates (e.g. query asks for Female and candidate
    /// explicitly says Male with zero Female terms), while still letting gender-implicit
    /// descriptions (e.g. "平头青年") pass neural reranking.
    fn has_opposite_gender(&self, cached: &CachedAlertText) -> bool {
        let want_female = self
            .clauses
            .iter()
            .any(|c| c.concept.is_some_and(|d| d.kind == ConceptKind::Female));
        let want_male = self
            .clauses
            .iter()
            .any(|c| c.concept.is_some_and(|d| d.kind == ConceptKind::Male));
        if want_female == want_male {
            return false;
        }
        let female_def = CONCEPT_DEFS.iter().find(|d| d.kind == ConceptKind::Female);
        let male_def = CONCEPT_DEFS.iter().find(|d| d.kind == ConceptKind::Male);
        let has_female =
            female_def.is_some_and(|d| concept_matches_text(d, &cached.norm_full).is_some());
        let has_male =
            male_def.is_some_and(|d| concept_matches_text(d, &cached.norm_full).is_some());
        if want_female && has_male && !has_female {
            return true;
        }
        if want_male && has_female && !has_male {
            return true;
        }
        false
    }
    fn has_person_binding_conflict(&self, alert: &Value) -> bool {
        compute_person_binding(&self.clauses, alert)
            .is_some_and(|b| b.collective_hits > b.best_hits)
    }
}

struct PersonBinding {
    bound_flags: Vec<bool>,
    collective_hits: usize,
    best_hits: usize,
    evals: Vec<Option<(f64, String)>>,
}

fn is_person_bindable_clause(clause: &QueryClause) -> bool {
    let Some(cdef) = clause.concept else {
        return false;
    };
    match cdef.kind {
        ConceptKind::UpperWear | ConceptKind::LowerWear => true,
        ConceptKind::Phone | ConceptKind::Bag => clause.color.is_none(),
        _ => false,
    }
}

fn person_attr_has_positive_evidence(pa: &Value, clause: &QueryClause) -> bool {
    let Some(cdef) = clause.concept else {
        return false;
    };
    match cdef.kind {
        ConceptKind::UpperWear => {
            extract_str(pa, "upper_color").is_some()
                || extract_str(pa, "secondary_upper_color").is_some()
        }
        ConceptKind::LowerWear => extract_str(pa, "lower_color").is_some(),
        ConceptKind::Phone if clause.color.is_none() => pa["has_phone"].as_bool() == Some(true),
        ConceptKind::Bag if clause.color.is_none() => pa["has_bag"].as_bool() == Some(true),
        _ => false,
    }
}

fn eval_clause_on_person(clause: &QueryClause, pa: &Value) -> Option<(f64, String)> {
    let cdef = clause.concept?;
    if let Some(color) = clause.color {
        return match cdef.kind {
            ConceptKind::UpperWear => {
                if let Some(uc) = extract_str(pa, "upper_color")
                    && color_matches_value(color, uc)
                {
                    Some((1.0, format!("{}上衣", color.canonical)))
                } else if let Some(suc) = extract_str(pa, "secondary_upper_color")
                    && color_matches_value(color, suc)
                {
                    Some((1.0, format!("{}上衣", color.canonical)))
                } else {
                    None
                }
            }
            ConceptKind::LowerWear => {
                if let Some(lc) = extract_str(pa, "lower_color")
                    && color_matches_value(color, lc)
                {
                    Some((1.0, format!("{}裤子", color.canonical)))
                } else {
                    None
                }
            }
            _ => None,
        };
    }
    match cdef.kind {
        ConceptKind::Phone if pa["has_phone"].as_bool() == Some(true) => {
            Some((1.0, "手持手机".to_owned()))
        }
        ConceptKind::Bag if pa["has_bag"].as_bool() == Some(true) => {
            Some((0.96, cdef.canonical.to_owned()))
        }
        ConceptKind::UpperWear => extract_str(pa, "upper_color")
            .or_else(|| extract_str(pa, "secondary_upper_color"))
            .map(|c| (0.90, format!("{c}上衣"))),
        ConceptKind::LowerWear => {
            extract_str(pa, "lower_color").map(|c| (0.90, format!("{c}裤子")))
        }
        _ => None,
    }
}

/// Binds person-scoped query clauses to the single best matching `person_attributes` entry
/// only for multi-person scenes (`attrs.len() >= 2`) when >= 2 bindable clauses have positive
/// structured evidence (Phone/Bag require at least one `true` so missed YOLO detections keep
/// VLM/text fallback). Detects cross-person stitching via `collective_hits > best_hits`.
fn compute_person_binding(clauses: &[QueryClause], alert: &Value) -> Option<PersonBinding> {
    let attrs = alert["visual_index"]["person_attributes"]
        .as_array()
        .filter(|a| a.len() >= 2)?;
    let mut bound_flags = vec![false; clauses.len()];
    let mut bound_count = 0usize;
    for (idx, clause) in clauses.iter().enumerate() {
        if is_person_bindable_clause(clause)
            && attrs
                .iter()
                .any(|pa| person_attr_has_positive_evidence(pa, clause))
        {
            bound_flags[idx] = true;
            bound_count += 1;
        }
    }
    if bound_count < 2 {
        return None;
    }
    let mut collective_flags = vec![false; clauses.len()];
    let mut best_hits = 0usize;
    let mut best_sum = -1.0f64;
    let mut best_evals = vec![None; clauses.len()];
    for pa in attrs {
        let mut hits = 0usize;
        let mut sum = 0.0f64;
        let mut cur_evals = vec![None; clauses.len()];
        for (idx, clause) in clauses.iter().enumerate() {
            if !bound_flags[idx] {
                continue;
            }
            if let Some(res) = eval_clause_on_person(clause, pa) {
                collective_flags[idx] = true;
                hits += 1;
                sum += res.0;
                cur_evals[idx] = Some(res);
            }
        }
        if hits > best_hits || (hits == best_hits && sum > best_sum) {
            best_hits = hits;
            best_sum = sum;
            best_evals = cur_evals;
        }
    }
    let collective_hits = collective_flags.into_iter().filter(|&x| x).count();
    Some(PersonBinding {
        bound_flags,
        collective_hits,
        best_hits,
        evals: best_evals,
    })
}
/// Returns `Some((strength, reason_label))` on match, or `None` otherwise.
fn alert_has_color_for_concept(
    alert: &Value,
    norm_full: &str,
    color: &ColorDef,
    concept: Option<&ConceptDef>,
) -> Option<(f64, String)> {
    let vi = &alert["visual_index"];
    if let Some(cdef) = concept {
        // 1. Structured person_attributes check (highest precision!)
        if let Some(attrs) = vi["person_attributes"].as_array() {
            for pa in attrs {
                match cdef.kind {
                    ConceptKind::UpperWear => {
                        if let Some(uc) = extract_str(pa, "upper_color")
                            && color_matches_value(color, uc)
                        {
                            return Some((1.0, format!("{}上衣", color.canonical)));
                        }
                        if let Some(suc) = extract_str(pa, "secondary_upper_color")
                            && color_matches_value(color, suc)
                        {
                            return Some((1.0, format!("{}上衣", color.canonical)));
                        }
                    }
                    ConceptKind::LowerWear => {
                        if let Some(lc) = extract_str(pa, "lower_color")
                            && color_matches_value(color, lc)
                        {
                            return Some((1.0, format!("{}裤子", color.canonical)));
                        }
                    }
                    _ => {}
                }
            }
        }

        // 2. Explicit color+alias co-occurrence in tags / caption / description (e.g. "白色衣服", "白色羽绒服", "黄色安全帽")
        let mut color_variants: Vec<String> =
            vec![color.canonical.to_owned(), color.short_char.to_owned()];
        for a in color.aliases {
            color_variants.push((*a).to_owned());
        }
        for alias in cdef.aliases {
            for cv in &color_variants {
                let p1 = format!("{cv}{alias}");
                let p2 = format!("{cv}的{alias}");
                if norm_full.contains(&p1) || norm_full.contains(&p2) {
                    let strength = if has_any_visual_tags(alert) {
                        1.0
                    } else {
                        0.88
                    };
                    return Some((strength, format!("{}{}", color.canonical, cdef.canonical)));
                }
            }
        }

        // 2b. For white upper-wear queries, recall "浅色外套/羽绒服/上衣/衣服" at slightly lower strength
        // so pure white still ranks strictly above light-colored clothing.
        if color.canonical == "白色" && cdef.kind == ConceptKind::UpperWear {
            for light_phrase in ["浅色外套", "浅色羽绒服", "浅色上衣", "浅色衣服"]
            {
                if norm_full.contains(light_phrase) {
                    return Some((0.84, light_phrase.to_owned()));
                }
            }
        }

        // 3. For non-clothing objects, allow structured color + concept both present (with lower precision)
        if !matches!(cdef.kind, ConceptKind::UpperWear | ConceptKind::LowerWear) {
            let has_concept = concept_matches_text(cdef, norm_full).is_some();
            let has_color = vi["colors"].as_array().is_some_and(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .any(|s| color_matches_value(color, s))
            }) || color.aliases.iter().any(|a| norm_full.contains(a));
            if has_concept && has_color {
                return Some((0.88, format!("{}{}", color.canonical, cdef.canonical)));
            }
        }

        // 4. For clothing, if no `person_attributes` exist, check `tags` explicitly for `{color}衣`/`{color}上衣`/`{color}衣服`
        if matches!(cdef.kind, ConceptKind::UpperWear | ConceptKind::LowerWear)
            && !vi["person_attributes"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
            && let Some(tags) = vi["tags"].as_array()
        {
            for tag in tags.iter().filter_map(Value::as_str) {
                let nt = normalize_semantic_text(tag);
                if color_matches_value(color, &nt) && concept_matches_text(cdef, &nt).is_some() {
                    return Some((1.0, tag.trim().to_owned()));
                }
            }
        }
        None
    } else {
        // Pure color query (no target noun)
        if let Some(colors) = vi["colors"].as_array()
            && colors
                .iter()
                .filter_map(Value::as_str)
                .any(|s| color_matches_value(color, s))
        {
            return Some((1.0, color.canonical.to_owned()));
        }
        if color.aliases.iter().any(|a| norm_full.contains(a)) {
            return Some((0.88, color.canonical.to_owned()));
        }
        None
    }
}

/// Evaluates a single `QueryClause` against an alert.
/// Returns `(hit_strength: 0.0..=1.0, is_visual_hit: bool, reason_tag: Option<String>)`.
fn eval_query_clause(
    clause: &QueryClause,
    alert: &Value,
    cached: &CachedAlertText,
) -> (f64, bool, Option<String>) {
    let vi = &alert["visual_index"];
    // Color + optional concept clause (strict color enforcement!)
    if let Some(color) = clause.color {
        let Some((strength, label)) =
            alert_has_color_for_concept(alert, &cached.norm_full, color, clause.concept)
        else {
            return (0.0, false, None);
        };
        return (strength, cached.has_visual_index, Some(label));
    }

    // Concept clause without explicit color
    if let Some(cdef) = clause.concept {
        // Structured person_attributes fast-match for phone / bag / clothing
        if let Some(attrs) = vi["person_attributes"].as_array() {
            match cdef.kind {
                ConceptKind::Phone
                    if attrs.iter().any(|p| p["has_phone"].as_bool() == Some(true)) =>
                {
                    return (1.0, true, Some("手持手机".to_owned()));
                }
                ConceptKind::Bag if attrs.iter().any(|p| p["has_bag"].as_bool() == Some(true)) => {
                    return (0.96, true, Some(cdef.canonical.to_owned()));
                }
                ConceptKind::UpperWear
                    if attrs.iter().any(|p| {
                        extract_str(p, "upper_color").is_some()
                            || extract_str(p, "secondary_upper_color").is_some()
                    }) =>
                {
                    let lbl = attrs
                        .iter()
                        .find_map(|p| {
                            extract_str(p, "upper_color")
                                .or_else(|| extract_str(p, "secondary_upper_color"))
                        })
                        .map(|c| format!("{c}上衣"))
                        .unwrap_or_else(|| "上衣".to_owned());
                    return (0.90, true, Some(lbl));
                }
                ConceptKind::LowerWear
                    if attrs
                        .iter()
                        .any(|p| extract_str(p, "lower_color").is_some()) =>
                {
                    let lbl = attrs
                        .iter()
                        .find_map(|p| extract_str(p, "lower_color"))
                        .map(|c| format!("{c}裤子"))
                        .unwrap_or_else(|| "裤子".to_owned());
                    return (0.90, true, Some(lbl));
                }
                _ => {}
            }
        }
        // Check structured visual tags / object_zh
        if cached.visual_tokens.iter().any(|t| {
            let nt = normalize_semantic_text(t);
            concept_matches_text(cdef, &nt).is_some()
        }) {
            return (0.96, true, Some(cdef.canonical.to_owned()));
        }
        // Check localized detections
        if let Some(dets) = alert["small_model"]["detections"].as_array() {
            for d in dets {
                if let Some(lbl) = extract_str(d, "label") {
                    let loc = localize_detection_label(lbl).unwrap_or("");
                    let combined = normalize_semantic_text(&format!("{lbl} {loc}"));
                    if concept_matches_text(cdef, &combined).is_some() {
                        let pretty = loc.split_whitespace().next().unwrap_or(lbl);
                        return (0.92, false, Some(pretty.to_owned()));
                    }
                }
            }
        }
        // Fallback to normalized scene / full text (polarity check handled outside)
        if concept_matches_text(cdef, &cached.norm_scene).is_some() {
            return (0.86, false, Some(cdef.canonical.to_owned()));
        }
        if concept_matches_text(cdef, &cached.norm_full).is_some() {
            return (0.76, false, Some(cdef.canonical.to_owned()));
        }
        return (0.0, false, None);
    }

    // Generic text clause
    let norm_raw = normalize_semantic_text(&clause.raw);
    if norm_raw.is_empty() {
        return (0.0, false, None);
    }
    if cached.norm_scene.contains(&norm_raw) {
        let is_vis = cached
            .visual_tokens
            .iter()
            .any(|t| normalize_semantic_text(t).contains(&norm_raw));
        return (
            if is_vis { 0.96 } else { 0.88 },
            is_vis,
            Some(clause.raw.clone()),
        );
    }
    if cached.norm_full.contains(&norm_raw) {
        return (0.78, false, Some(clause.raw.clone()));
    }
    let (bgs, ugs) = extract_search_tokens(&norm_raw);
    if !bgs.is_empty() {
        let hit_bgs = bgs
            .iter()
            .filter(|t| cached.norm_full.contains(t.as_str()))
            .count();
        let bg_cov = hit_bgs as f64 / bgs.len() as f64;
        let ug_cov = if ugs.is_empty() {
            0.0
        } else {
            ugs.iter()
                .filter(|t| cached.norm_full.contains(t.as_str()))
                .count() as f64
                / ugs.len() as f64
        };
        if bg_cov >= 0.4 || ug_cov >= 0.8 {
            return (
                (0.65 * bg_cov + 0.35 * ug_cov).clamp(0.35, 0.82),
                false,
                None,
            );
        }
    } else if !ugs.is_empty() {
        let hit_ugs = ugs
            .iter()
            .filter(|t| cached.norm_full.contains(t.as_str()))
            .count();
        if hit_ugs == ugs.len() {
            return (0.72, false, Some(clause.raw.clone()));
        }
    }
    (0.0, false, None)
}

struct HybridScore {
    score: f64,
    reason: String,
    is_partial: bool,
}

/// Evaluates multi-dimensional visual + lexical + KB + confidence + recency score.
/// Returns `Some(HybridScore)` if relevant, or `None` to exclude.
fn score_alert_hybrid(
    q: &LexicalQuery,
    alert: &Value,
    cached: &CachedAlertText,
    kb_fts_rank: Option<usize>,
    kb_cos: f64,
    now_ts: u64,
) -> Option<HybridScore> {
    if q.norm.is_empty() {
        return None;
    }
    if q.has_contradiction(&cached.norm_full) {
        return None;
    }
    for target in &q.negated_targets {
        if !analyze_target_polarity(&cached.norm_full, target).0 {
            return None;
        }
    }

    let mut matched_clauses = 0usize;
    let mut sum_strength = 0.0f64;
    let mut visual_hit_count = 0usize;
    let mut hit_reasons: Vec<String> = Vec::new();
    let mut color_clause_total = 0usize;
    let mut color_clause_hits = 0usize;
    let mut gender_clause_total = 0usize;
    let mut gender_clause_hits = 0usize;

    let person_binding = compute_person_binding(&q.clauses, alert);
    if let Some(ref binding) = person_binding
        && binding.collective_hits > binding.best_hits
    {
        return None;
    }
    for (idx, clause) in q.clauses.iter().enumerate() {
        if clause.color.is_some() {
            color_clause_total += 1;
        }
        let is_gender = clause
            .concept
            .is_some_and(|c| matches!(c.kind, ConceptKind::Female | ConceptKind::Male));
        if is_gender {
            gender_clause_total += 1;
        }
        let (strength, is_vis, reason_opt) = if let Some(ref binding) = person_binding
            && binding.bound_flags[idx]
        {
            match &binding.evals[idx] {
                Some((s, lbl)) => (*s, true, Some(lbl.clone())),
                None => (0.0, false, None),
            }
        } else {
            eval_query_clause(clause, alert, cached)
        };
        if strength > 0.0 {
            matched_clauses += 1;
            sum_strength += strength;
            if is_vis {
                visual_hit_count += 1;
            }
            if clause.color.is_some() {
                color_clause_hits += 1;
            }
            if is_gender {
                gender_clause_hits += 1;
            }
            if let Some(r) = reason_opt {
                push_unique_str(&mut hit_reasons, &r);
            }
        }
    }

    // Hard gender exclusivity: if the query specifies Female/Male, candidates lacking that gender never match.
    if gender_clause_total > 0 && gender_clause_hits < gender_clause_total {
        return None;
    }

    // Hard single-color exclusion (applies to both strict AND and controlled fallback).
    if color_clause_total == 1 && color_clause_hits == 0 {
        return None;
    }

    let total_clauses = q.clauses.len().max(1);
    let is_partial = total_clauses > 1 && matched_clauses < total_clauses;
    // Strict / single-clause queries require full polarity compatibility (including affirmative wearables).
    // Controlled partial fallbacks already reject explicit contradictions and missing negated targets above.
    if !is_partial && !q.polarity_compatible(&cached.norm_full) {
        return None;
    }
    let clause_cov = matched_clauses as f64 / total_clauses as f64;
    let avg_strength = if matched_clauses > 0 {
        sum_strength / matched_clauses as f64
    } else {
        0.0
    };

    // Lexical bigram/unigram fallback signal (still polarity-gated above)
    let (bigrams, unigrams) = &q.tokens;
    let bigram_cov = if bigrams.is_empty() {
        0.0
    } else {
        bigrams
            .iter()
            .filter(|t| cached.norm_full.contains(t.as_str()))
            .count() as f64
            / bigrams.len() as f64
    };
    let unigram_cov = if unigrams.is_empty() {
        0.0
    } else {
        unigrams
            .iter()
            .filter(|t| cached.norm_full.contains(t.as_str()))
            .count() as f64
            / unigrams.len() as f64
    };

    // Reject alerts that neither match any query clause nor have strong lexical overlap
    if matched_clauses == 0 {
        if color_clause_total > 0 {
            return None;
        }
        if bigram_cov < 0.34 && unigram_cov < 0.75 {
            return None;
        }
    }

    // Compute vector cosine similarity between query and cached scene vector
    let scene_cos =
        f64::from(omni_kb::cosine_similarity(&q.q_vec, &cached.scene_vec)).clamp(0.0, 1.0);
    let vec_signal = scene_cos.max(kb_cos);

    // FTS5/BM25 rank signal (smooth decay across top 100)
    let fts_signal = match kb_fts_rank {
        Some(r) => (1.0 / (1.0 + 0.08 * r as f64)).clamp(0.15, 1.0),
        None => 0.0,
    };

    // Small-model confidence & verification tier differentiation (breaks identical 93% ties!)
    let det_conf = alert["small_model"]["score"]
        .as_f64()
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let vlm_bonus = match alert["triage_result"].as_str().unwrap_or("") {
        "confirmed" => 0.045,
        "direct_confirmed" => 0.025,
        "filtered" => -0.025,
        "rule_filtered" => -0.035,
        _ => 0.0,
    };
    let age_sec = now_ts.saturating_sub(alert["created"].as_u64().unwrap_or(now_ts));
    let recency_bonus = 0.015 * (1.0 - (age_sec as f64 / 86_400.0).clamp(0.0, 1.0));

    // Exact phrase bonus
    let exact_phrase_bonus = if cached.norm_scene.contains(&q.norm) {
        0.06
    } else if cached.norm_full.contains(&q.norm) {
        0.03
    } else {
        0.0
    };

    // Multi-dimensional weighted fusion
    let mut score = if matched_clauses > 0 {
        let visual_ratio = visual_hit_count as f64 / matched_clauses as f64;
        // Clause coverage dominates compound queries so 2/2 >> 1/2
        let base = 0.44 * clause_cov
            + 0.16 * avg_strength
            + 0.09 * visual_ratio
            + 0.09 * fts_signal
            + 0.09 * vec_signal
            + 0.05 * det_conf
            + 0.03 * bigram_cov;
        // Penalty if query had a color clause and this partial multi-clause hit missed the color
        let missing_color_penalty =
            if color_clause_total > 0 && color_clause_hits < color_clause_total {
                0.09 * ((color_clause_total - color_clause_hits) as f64 / color_clause_total as f64)
            } else {
                0.0
            };
        base + exact_phrase_bonus + vlm_bonus + recency_bonus - missing_color_penalty
    } else {
        0.46 * bigram_cov
            + 0.16 * unigram_cov
            + 0.12 * fts_signal
            + 0.14 * vec_signal
            + 0.05 * det_conf
            + vlm_bonus
            + recency_bonus
    };

    // Controlled fallback cap for partial multi-clause matches
    if is_partial {
        score = score.min(0.52);
    }

    if score < 0.36 {
        return None;
    }
    let final_score = if is_partial {
        score.clamp(0.36, 0.52)
    } else {
        score.clamp(0.36, 0.98)
    };

    // Build concise Chinese explainable search_reason
    let reason = if !hit_reasons.is_empty() {
        let joined = hit_reasons
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("、");
        if is_partial {
            format!("部分命中：{joined}")
        } else if visual_hit_count > 0 {
            format!("命中视觉特征：{joined}")
        } else if alert["small_model"]["detections"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
            && !has_any_visual_tags(alert)
        {
            format!("命中检测目标：{joined}")
        } else {
            format!("命中复核描述：{joined}")
        }
    } else if is_partial {
        format!("部分命中：{}", q.norm)
    } else if cached.norm_scene.contains(&q.norm) {
        format!("命中完整语义：{}", q.norm)
    } else {
        format!("命中相关关键词：{}", q.norm)
    };

    Some(HybridScore {
        score: final_score,
        reason,
        is_partial,
    })
}

fn alert_matches_filters(alert: &Value, body: &SearchAlertsBody) -> bool {
    if let Some(ref sid) = body.stream_id
        && !sid.is_empty()
        && alert["stream_id"].as_str() != Some(sid.as_str())
    {
        return false;
    }
    if let Some(ref tr) = body.triage_result
        && !tr.is_empty()
        && alert["triage_result"].as_str() != Some(tr.as_str())
    {
        return false;
    }
    if let Some(ref st) = body.status
        && !st.is_empty()
        && alert["status"].as_str() != Some(st.as_str())
    {
        return false;
    }
    if let Some(ref tid) = body.tenant_id
        && !tid.is_empty()
        && alert["tenant_id"].as_str() != Some(tid.as_str())
    {
        return false;
    }
    if let Some(ref eid) = body.external_id
        && !eid.is_empty()
        && alert["external_id"].as_str() != Some(eid.as_str())
        && alert["stream_external_id"].as_str() != Some(eid.as_str())
    {
        return false;
    }
    true
}

#[derive(Clone)]
struct RerankDecision {
    matched: bool,
    score: f64,
    reason: Option<String>,
}

/// Bounded TTL cache + per-model failure circuit-breaker for LLM alert reranking.
/// Prevents repeated queries or slow/unreachable local LLMs from stalling every search.
#[derive(Default)]
pub(crate) struct RerankCache {
    entries: HashMap<String, (Instant, HashMap<String, RerankDecision>)>,
    order: std::collections::VecDeque<String>,
    cooldowns: HashMap<String, Instant>,
}

impl RerankCache {
    const MAX_ENTRIES: usize = 256;
    const TTL: Duration = Duration::from_secs(120);
    const COOLDOWN: Duration = Duration::from_secs(45);

    fn is_cooling_down(&mut self, model_id: &str) -> bool {
        if let Some(&until) = self.cooldowns.get(model_id) {
            if Instant::now() < until {
                return true;
            }
            self.cooldowns.remove(model_id);
        }
        false
    }

    fn mark_failed(&mut self, model_id: &str) {
        self.cooldowns
            .insert(model_id.to_owned(), Instant::now() + Self::COOLDOWN);
    }

    fn get(&mut self, key: &str) -> Option<HashMap<String, RerankDecision>> {
        if let Some((stored_at, val)) = self.entries.get(key) {
            if stored_at.elapsed() <= Self::TTL {
                return Some(val.clone());
            }
            self.entries.remove(key);
        }
        None
    }

    fn insert(&mut self, key: String, val: HashMap<String, RerankDecision>) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.entries.entry(key.clone())
        {
            e.insert((Instant::now(), val));
            return;
        }
        while self.order.len() >= Self::MAX_ENTRIES {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, (Instant::now(), val));
    }
}

fn parse_rerank_hits_str(hits: &str, id_map: &[String]) -> HashMap<String, RerankDecision> {
    let mut map: HashMap<String, RerankDecision> = HashMap::new();
    for raw_part in hits.split([',', '，', ';', '；', '\n', '\r', ' ', '\t']) {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        let Some((idx_raw, score_raw)) = part.split_once(':').or_else(|| part.split_once('：'))
        else {
            continue;
        };
        let Ok(idx) = idx_raw.trim().parse::<usize>() else {
            continue;
        };
        if idx == 0 || idx > id_map.len() {
            continue;
        }
        let Ok(num) = score_raw.trim().parse::<f64>() else {
            continue;
        };
        let norm_score = if num > 1.0 { num / 100.0 } else { num };
        if norm_score < 0.45 {
            continue;
        }
        let clamped = norm_score.clamp(0.45, 0.99);
        let alert_id = &id_map[idx - 1];
        if map
            .get(alert_id)
            .is_none_or(|existing| clamped > existing.score)
        {
            map.insert(
                alert_id.clone(),
                RerankDecision {
                    matched: true,
                    score: clamped,
                    reason: None,
                },
            );
        }
    }
    map
}

fn parse_rerank_json(text: &str, id_map: &[String]) -> Option<HashMap<String, RerankDecision>> {
    let trimmed = text.trim();
    let candidate = if let Some(end_think) = trimmed.rfind("</think>") {
        let after = trimmed[end_think + "</think>".len()..].trim();
        if !after.is_empty() { after } else { trimmed }
    } else {
        trimmed
    };

    let parse_obj = |v: &Value| -> Option<HashMap<String, RerankDecision>> {
        if let Some(hits_str) = v.get("hits").and_then(Value::as_str) {
            return Some(parse_rerank_hits_str(hits_str, id_map));
        }
        let arr = v.get("results")?.as_array()?;
        let mut map = HashMap::new();
        for item in arr {
            let Some(id) = item.get("id").and_then(Value::as_str).map(str::trim) else {
                continue;
            };
            if id.is_empty() {
                continue;
            }
            let matched = item
                .get("match")
                .and_then(|m| {
                    m.as_bool()
                        .or_else(|| m.as_i64().map(|n| n != 0))
                        .or_else(|| {
                            m.as_str()
                                .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
                                    "true" | "1" | "yes" => Some(true),
                                    "false" | "0" | "no" => Some(false),
                                    _ => None,
                                })
                        })
                })
                .unwrap_or(false);
            let score = item
                .get("score")
                .and_then(|s| s.as_f64().or_else(|| s.as_str()?.parse::<f64>().ok()))
                .unwrap_or(if matched { 0.7 } else { 0.0 })
                .clamp(0.0, 1.0);
            let reason = item
                .get("reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            map.insert(
                id.to_owned(),
                RerankDecision {
                    matched,
                    score,
                    reason,
                },
            );
        }
        Some(map)
    };

    if let Ok(v) = serde_json::from_str::<Value>(candidate)
        && let Some(m) = parse_obj(&v)
    {
        return Some(m);
    }

    let bytes = candidate.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'{' {
            let mut de = serde_json::Deserializer::from_str(&candidate[idx..]).into_iter::<Value>();
            if let Some(Ok(v)) = de.next()
                && let Some(m) = parse_obj(&v)
            {
                return Some(m);
            }
        }
    }
    None
}

pub(crate) fn is_lightweight_rerank_model(m: &Value) -> bool {
    if m["type"].as_str().unwrap_or("") == "vlm" {
        return true;
    }
    let has_token = |s: &str, tok: &str, num_sensitive: bool| -> bool {
        let mut from = 0usize;
        while let Some(rel) = s[from..].find(tok) {
            let pos = from + rel;
            let end = pos + tok.len();
            let prev_ok = if num_sensitive {
                s[..pos]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !c.is_ascii_digit() && c != '.')
            } else {
                s[..pos]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !c.is_ascii_alphanumeric())
            };
            let next_ok = s[end..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_ascii_alphanumeric());
            if prev_ok && next_ok {
                return true;
            }
            from = pos + tok.len();
        }
        false
    };
    let id = m["id"].as_str().unwrap_or("").to_ascii_lowercase();
    let model = m["model"].as_str().unwrap_or("").to_ascii_lowercase();
    for field in [model.as_str(), id.as_str()] {
        for tok in ["1.5b", "2b", "3b", "4b"] {
            if has_token(field, tok, true) {
                return true;
            }
        }
        for tok in ["flash", "mini", "lite", "small", "fast"] {
            if has_token(field, tok, false) {
                return true;
            }
        }
    }
    false
}

impl App {
    /// Picks a fast, lightweight resident model (real VLM such as `qwen3-vl:2b`, or small
    /// `1.5b/2b/3b/4b/flash/mini/lite/small/fast` LLM) for default sub-second semantic reranking.
    /// Never selects heavy 14B/32B/72B LLMs automatically.
    fn pick_fast_semantic_rerank_model(&self) -> Option<String> {
        let models = self.db.list("models").ok()?;
        let mut fallback_light_llm: Option<String> = None;
        for m in models {
            if self.ensure_model_enabled(&m).is_err() {
                continue;
            }
            let engine = m["engine"].as_str().unwrap_or("");
            if matches!(engine, "mock" | "local_vision") {
                continue;
            }
            if self.worker_for(&m).is_err() {
                continue;
            }
            let mtype = m["type"].as_str().unwrap_or("");
            let Some(mid) = m["id"].as_str().filter(|s| !s.is_empty()) else {
                continue;
            };
            if mtype == "vlm" {
                return Some(mid.to_owned());
            }
            if mtype == "llm" && is_lightweight_rerank_model(&m) && fallback_light_llm.is_none() {
                fallback_light_llm = Some(mid.to_owned());
            }
        }
        fallback_light_llm
    }

    /// Explicit `rerank: true` selector: prefers fast resident models, otherwise falls back
    /// to any enabled real LLM (including heavy 14B/32B models).
    fn pick_semantic_rerank_model(&self) -> Option<String> {
        if let Some(fast) = self.pick_fast_semantic_rerank_model() {
            return Some(fast);
        }
        let models = self.db.list("models").ok()?;
        for m in models {
            if self.ensure_model_enabled(&m).is_err() {
                continue;
            }
            let engine = m["engine"].as_str().unwrap_or("");
            if matches!(engine, "mock" | "local_vision") {
                continue;
            }
            if self.worker_for(&m).is_err() {
                continue;
            }
            if m["type"].as_str().unwrap_or("") == "llm"
                && let Some(mid) = m["id"].as_str().filter(|s| !s.is_empty())
            {
                return Some(mid.to_owned());
            }
        }
        None
    }

    async fn llm_rerank_alerts_compact(
        &self,
        model_id: &str,
        query: &str,
        candidates: &[(String, String)],
    ) -> Option<HashMap<String, RerankDecision>> {
        if candidates.is_empty() {
            return Some(HashMap::new());
        }
        let mut cache_key = format!("{model_id}\0{query}");
        for (aid, summary) in candidates {
            cache_key.push('\0');
            cache_key.push_str(aid);
            cache_key.push(':');
            cache_key.push_str(&summary.len().to_string());
        }
        if let Ok(mut guard) = self.rerank_cache.lock() {
            if let Some(hit) = guard.get(&cache_key) {
                return Some(hit);
            }
            if guard.is_cooling_down(model_id) {
                tracing::debug!(
                    model = %model_id,
                    "skipping compact alert semantic rerank during slow/error cooldown"
                );
                return None;
            }
        }
        let mut id_map: Vec<String> = Vec::with_capacity(candidates.len());
        let mut list_text = String::new();
        for (i, (aid, summary)) in candidates.iter().enumerate() {
            id_map.push(aid.clone());
            let clean: String = summary
                .chars()
                .map(|c| {
                    if matches!(c, '\n' | '\r' | '\t') {
                        ' '
                    } else {
                        c
                    }
                })
                .take(110)
                .collect();
            list_text.push_str(&format!("{}. {}\n", i + 1, clean.trim()));
        }
        let prompt = format!(
            "从下面编号监控画面描述中严格选出完全符合「{query}」的编号，按匹配度从高到低输出 JSON {{\"hits\":\"编号:分数(0-100),...\"}}。要求：严格区分男女、颜色、肯定与否定语义，多人画面中所有服饰与随身物品属性必须同时属于同一个人，不符合的绝不输出，全不符输出空串\"\"。\n\n{list_text}"
        );
        let payload = json!({
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 96,
            "temperature": 0.0,
            "stream": false,
            "reasoning_effort": "none",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "alert_compact_rerank",
                    "strict": false,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "hits": { "type": "string" }
                        },
                        "required": ["hits"]
                    }
                }
            }
        });

        let _fg_guard = ForegroundLlmGuard::enter(self);
        let resp = match tokio::time::timeout(
            std::time::Duration::from_millis(2200),
            self.chat(payload),
        )
        .await
        {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                if let Ok(mut guard) = self.rerank_cache.lock() {
                    guard.mark_failed(model_id);
                }
                tracing::debug!(model = %model_id, error = %e, "compact alert semantic rerank failed, falling back to Stage 1");
                return None;
            }
            Err(_) => {
                if let Ok(mut guard) = self.rerank_cache.lock() {
                    guard.mark_failed(model_id);
                }
                tracing::warn!(model = %model_id, "compact alert semantic rerank timed out (>2200ms), falling back to Stage 1");
                return None;
            }
        };
        let parsed: omni_core::UnifiedChatResponse = match tokio::time::timeout(
            std::time::Duration::from_millis(1000),
            resp.json(),
        )
        .await
        {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                if let Ok(mut guard) = self.rerank_cache.lock() {
                    guard.mark_failed(model_id);
                }
                tracing::debug!(model = %model_id, error = %e, "compact alert semantic rerank response decode failed");
                return None;
            }
            Err(_) => {
                if let Ok(mut guard) = self.rerank_cache.lock() {
                    guard.mark_failed(model_id);
                }
                tracing::warn!(model = %model_id, "compact alert semantic rerank response read timed out");
                return None;
            }
        };
        let decisions = parse_rerank_json(&parsed.text, &id_map)?;
        if let Ok(mut guard) = self.rerank_cache.lock() {
            guard.insert(cache_key, decisions.clone());
        }
        Some(decisions)
    }
}

fn validate_search_image_base64(raw: &str) -> Result<Vec<u8>, Error> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error(StatusCode::BAD_REQUEST, "image is empty".into()));
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((mime, _)) = rest.split_once(";base64,") else {
            return Err(Error(
                StatusCode::BAD_REQUEST,
                "expected base64 image data URI".into(),
            ));
        };
        let mime_lower = mime.trim().to_ascii_lowercase();
        if !matches!(
            mime_lower.as_str(),
            "image/jpeg" | "image/jpg" | "image/png" | "image/webp" | "image/bmp"
        ) {
            return Err(Error(
                StatusCode::BAD_REQUEST,
                format!("unsupported image content type: {mime_lower}"),
            ));
        }
    }
    let max_encoded = MAX_SEARCH_IMAGE_BYTES * 4 / 3 + 512;
    if trimmed.len() > max_encoded {
        return Err(Error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "uploaded image exceeds 8 MiB limit".into(),
        ));
    }
    let bytes = artifacts::decode_base64_image(trimmed).map_err(|e| {
        Error(
            StatusCode::BAD_REQUEST,
            format!("invalid image base64: {e}"),
        )
    })?;
    if bytes.len() > MAX_SEARCH_IMAGE_BYTES {
        return Err(Error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "uploaded image exceeds 8 MiB limit".into(),
        ));
    }
    let is_jpeg = bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF;
    let is_png =
        bytes.len() >= 8 && bytes[0..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let is_webp = bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP";
    let is_bmp = bytes.len() >= 2 && &bytes[0..2] == b"BM";
    if !(is_jpeg || is_png || is_webp || is_bmp) {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "unsupported or invalid image format".into(),
        ));
    }
    Ok(bytes)
}

fn hist_intersection(a: &[f64], b: &[f64]) -> f64 {
    let inter: f64 = a.iter().zip(b.iter()).map(|(x, y)| x.min(*y)).sum();
    let norm = a.iter().sum::<f64>().max(b.iter().sum::<f64>());
    if norm <= 1e-9 {
        0.0
    } else {
        (inter / norm).clamp(0.0, 1.0)
    }
}

fn dhash_similarity(a: u64, b: u64) -> f64 {
    let raw = 1.0 - (a ^ b).count_ones() as f64 / 64.0;
    ((raw - 0.50) / 0.50).clamp(0.0, 1.0)
}

fn person_pair_similarity(qp: &Value, cp: &Value) -> Option<f64> {
    let mut total_w = 0.0f64;
    let mut hit_w = 0.0f64;
    if let Some(qu) = extract_str(qp, "upper_color") {
        total_w += 0.40;
        let cu = extract_str(cp, "upper_color");
        let csu = extract_str(cp, "secondary_upper_color");
        if cu == Some(qu) || csu == Some(qu) {
            hit_w += 0.40;
        }
    }
    if let Some(ql) = extract_str(qp, "lower_color") {
        total_w += 0.25;
        if extract_str(cp, "lower_color") == Some(ql) {
            hit_w += 0.25;
        }
    }
    if qp["has_phone"].as_bool() == Some(true) {
        total_w += 0.20;
        if cp["has_phone"].as_bool() == Some(true) {
            hit_w += 0.20;
        }
    }
    if qp["has_bag"].as_bool() == Some(true) {
        total_w += 0.15;
        if cp["has_bag"].as_bool() == Some(true) {
            hit_w += 0.15;
        }
    }
    if total_w <= 1e-6 {
        None
    } else {
        Some((hit_w / total_w).clamp(0.0, 1.0))
    }
}

fn best_person_similarity(q_persons: &[Value], c_persons: &[Value]) -> Option<f64> {
    if q_persons.is_empty() || c_persons.is_empty() {
        return None;
    }
    let mut best: Option<f64> = None;
    for qp in q_persons {
        for cp in c_persons {
            if let Some(sim) = person_pair_similarity(qp, cp) {
                best = Some(best.map_or(sim, |prev| prev.max(sim)));
            }
        }
    }
    best
}

fn json_str_set(vi: &Value, key: &str) -> HashSet<String> {
    vi.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn set_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> Option<f64> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union <= 0.0 {
        None
    } else {
        Some((inter / union).clamp(0.0, 1.0))
    }
}

fn score_alert_image_similarity(query_vi: &Value, cand_alert: &Value) -> Option<(f64, String)> {
    let c_vi = &cand_alert["visual_index"];
    if !c_vi.is_object() {
        return None;
    }
    let q_dhash = parse_dhash(query_vi);
    let q_hist = parse_color_hist(query_vi);
    let q_persons = query_vi
        .get("person_attributes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let q_objects = {
        let en = json_str_set(query_vi, "objects");
        if en.is_empty() {
            json_str_set(query_vi, "object_zh")
        } else {
            en
        }
    };
    let q_colors = json_str_set(query_vi, "colors");
    let q_tags = json_str_set(query_vi, "tags");

    let q_has_any = q_dhash.is_some()
        || q_hist.is_some()
        || !q_persons.is_empty()
        || !q_objects.is_empty()
        || !q_colors.is_empty()
        || !q_tags.is_empty();
    if !q_has_any {
        return None;
    }

    let c_dhash = parse_dhash(c_vi);
    let c_hist = parse_color_hist(c_vi);
    let c_persons = c_vi
        .get("person_attributes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let c_objects = {
        let en = json_str_set(c_vi, "objects");
        if en.is_empty() {
            json_str_set(c_vi, "object_zh")
        } else {
            en
        }
    };
    let c_colors = json_str_set(c_vi, "colors");
    let c_tags = json_str_set(c_vi, "tags");

    let c_has_any = c_dhash.is_some()
        || c_hist.is_some()
        || !c_persons.is_empty()
        || !c_objects.is_empty()
        || !c_colors.is_empty()
        || !c_tags.is_empty();
    if !c_has_any {
        return None;
    }

    let mut dhash_sim: Option<f64> = None;
    if let (Some(qd), Some(cd)) = (q_dhash, c_dhash) {
        // Uniform/flat images both produce 0x0; defer to color_hist so white!=black.
        if !(qd == 0 && cd == 0) {
            dhash_sim = Some(dhash_similarity(qd, cd));
        }
    }
    let hist_sim: Option<f64> = match (q_hist.as_deref(), c_hist.as_deref()) {
        (Some(qh), Some(ch)) if qh.len() == ch.len() && !qh.is_empty() => {
            Some(hist_intersection(qh, ch))
        }
        _ => None,
    };
    let person_sim = best_person_similarity(q_persons, c_persons);
    let obj_sim = set_jaccard(&q_objects, &c_objects);
    let color_sim = set_jaccard(&q_colors, &c_colors);
    let has_img_pair = dhash_sim.is_some() || hist_sim.is_some();

    let mut w_sum = 0.0f64;
    let mut w_tot = 0.0f64;
    let mut reason_parts: Vec<String> = Vec::new();

    if has_img_pair {
        // Reject clearly unrelated image pairs even if coarse tags/colors happen to overlap.
        if let (Some(ds), Some(hs)) = (dhash_sim, hist_sim)
            && ds < 0.10
            && hs < 0.45
        {
            return None;
        }
        if let Some(hs) = hist_sim
            && hs < 0.25
            && dhash_sim.is_none_or(|ds| ds < 0.35)
        {
            return None;
        }
        if let Some(ds) = dhash_sim {
            w_sum += 0.36 * ds;
            w_tot += 0.36;
            reason_parts.push(format!("结构 {}%", (ds * 100.0).round() as i64));
        }
        if let Some(hs) = hist_sim {
            w_sum += 0.30 * hs;
            w_tot += 0.30;
            reason_parts.push(format!("色彩布局 {}%", (hs * 100.0).round() as i64));
        }
        if let Some(ps) = person_sim {
            w_sum += 0.18 * ps;
            w_tot += 0.18;
            if ps >= 0.5 {
                reason_parts.push("同款人员属性".to_owned());
            }
        }
        if let Some(os) = obj_sim {
            w_sum += 0.11 * os;
            w_tot += 0.11;
            if os >= 0.4 {
                reason_parts.push("同类目标".to_owned());
            }
        }
        if let Some(cs) = color_sim {
            w_sum += 0.05 * cs;
            w_tot += 0.05;
        }
        if w_tot <= 1e-6 {
            return None;
        }
        let score = (w_sum / w_tot).clamp(0.0, 0.99);
        if score < 0.42 {
            return None;
        }
        let reason = format!("视觉特征相似：{}", reason_parts.join(" · "));
        Some((score, reason))
    } else {
        // Legacy fallback when either side lacks extracted image features (dhash/color_hist).
        let mut matched_signals = 0usize;
        if let Some(ps) = person_sim {
            w_sum += 0.50 * ps;
            w_tot += 0.50;
            if ps > 0.0 {
                matched_signals += 1;
                reason_parts.push(format!("人员属性 {}%", (ps * 100.0).round() as i64));
            }
        }
        if let Some(os) = obj_sim {
            w_sum += 0.32 * os;
            w_tot += 0.32;
            if os > 0.0 {
                matched_signals += 1;
                reason_parts.push(format!("物体重合 {}%", (os * 100.0).round() as i64));
            }
        }
        if let Some(cs) = color_sim {
            w_sum += 0.18 * cs;
            w_tot += 0.18;
            if cs > 0.0 {
                matched_signals += 1;
                reason_parts.push(format!("主色重合 {}%", (cs * 100.0).round() as i64));
            }
        }
        if matched_signals == 0 || w_tot <= 1e-6 {
            return None;
        }
        let score = (w_sum / w_tot).min(0.78);
        if score < 0.42 {
            return None;
        }
        let reason = format!("旧索引降级：{}", reason_parts.join(" · "));
        Some((score, reason))
    }
}

async fn search_alerts_by_image(
    app: App,
    body: SearchAlertsBody,
    query: String,
    image_raw: Option<String>,
    source_alert_id: Option<String>,
    top_k: usize,
    started: Instant,
) -> Api {
    let query_vi: Value = if let Some(ref raw_img) = image_raw {
        let bytes = validate_search_image_base64(raw_img)?;
        let payload = json!({ "image": artifacts::encode_base64(&bytes) });
        let resp = app
            .call_with_timeout(
                &Value::Null,
                "/vision/describe",
                payload,
                Duration::from_secs(15),
            )
            .await
            .map_err(|e| {
                if let Some(http_err) = e.downcast_ref::<crate::dispatch::WorkerHttpError>()
                    && http_err.status.is_client_error()
                {
                    return Error(
                        StatusCode::BAD_REQUEST,
                        format!("图片解码失败或格式无效：{}", http_err.message),
                    );
                }
                Error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("视觉特征服务暂不可用：{e}"),
                )
            })?;
        normalize_visual_index(&resp)
            .ok_or_else(|| Error(StatusCode::BAD_GATEWAY, "视觉特征服务返回了无效响应".into()))?
    } else if let Some(ref sid) = source_alert_id {
        let mut src = app
            .db
            .get("alerts", sid)
            .map_err(|_| Error(StatusCode::NOT_FOUND, "source alert not found".into()))?;
        if let Some(ref tid) = body.tenant_id
            && !tid.is_empty()
            && src["tenant_id"].as_str() != Some(tid.as_str())
        {
            return Err(Error(StatusCode::FORBIDDEN, "tenant access denied".into()));
        }
        // Best-effort single-alert backfill for legacy source alert lacking image features.
        if !has_visual_image_features(&src)
            && src["evidence"]["full"].is_string()
            && app.worker_for(&Value::Null).is_ok()
        {
            if let Err(e) = app.describe_and_update_alert(sid).await {
                tracing::debug!(
                    alert_id = %sid,
                    error = %e,
                    "source alert image feature backfill skipped; falling back to existing attributes"
                );
            } else if let Ok(refreshed) = app.db.get("alerts", sid) {
                src = refreshed;
            }
        }
        src["visual_index"].clone()
    } else {
        Value::Null
    };

    let db = app.db.clone();
    let text_cache = app.alert_text_cache.clone();
    let body_for_blocking = body.clone();
    let source_id_clone = source_alert_id.clone();
    let query_clone = query.clone();
    let query_vi_clone = query_vi.clone();

    let (mut alert_by_id, scored_pairs, visual_indexed_count, image_indexed_count, snippets) =
        tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            let mut filter_predicates: Vec<JsonFilter<'_>> = Vec::new();
            if let Some(sid) = body_for_blocking
                .stream_id
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                filter_predicates.push(JsonFilter::Eq {
                    field: "stream_id",
                    value: sid,
                });
            }
            if let Some(tr) = body_for_blocking
                .triage_result
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                filter_predicates.push(JsonFilter::Eq {
                    field: "triage_result",
                    value: tr,
                });
            }
            if let Some(st) = body_for_blocking
                .status
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                filter_predicates.push(JsonFilter::Eq {
                    field: "status",
                    value: st,
                });
            }
            if let Some(tid) = body_for_blocking
                .tenant_id
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                filter_predicates.push(JsonFilter::Eq {
                    field: "tenant_id",
                    value: tid,
                });
            }
            let ext_pairs: Option<[(&str, &str); 2]> = body_for_blocking
                .external_id
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|eid| [("external_id", eid), ("stream_external_id", eid)]);
            if let Some(ref pairs) = ext_pairs {
                filter_predicates.push(JsonFilter::OrEq { pairs });
            }
            let all_alerts = if filter_predicates.is_empty() {
                db.list_limit("alerts", 5000)?
            } else {
                db.query_list("alerts", &filter_predicates, 5000)?
            };

            let lex_opt = (!query_clone.is_empty()).then(|| LexicalQuery::new(&query_clone));
            let now_ts = now();
            let mut alert_by_id: HashMap<String, Value> = HashMap::new();
            let mut scored_pairs: Vec<(String, f64, String)> = Vec::new();
            let mut snippets: HashMap<String, String> = HashMap::new();
            let mut visual_indexed_count = 0usize;
            let mut image_indexed_count = 0usize;

            // Phase 1: filter & compute visual similarity completely outside the text cache lock.
            let mut matched_alerts: Vec<(String, Value, f64, String)> = Vec::new();
            for a in all_alerts {
                let Some(aid) = a["id"].as_str().map(str::to_owned) else {
                    continue;
                };
                if !alert_matches_filters(&a, &body_for_blocking) {
                    continue;
                }
                if source_id_clone.as_deref() == Some(aid.as_str()) {
                    continue;
                }
                if has_meaningful_visual_index(&a) {
                    visual_indexed_count += 1;
                }
                if has_visual_image_features(&a) {
                    image_indexed_count += 1;
                }
                let Some((img_score, img_reason)) =
                    score_alert_image_similarity(&query_vi_clone, &a)
                else {
                    continue;
                };
                matched_alerts.push((aid, a, img_score, img_reason));
            }

            // Phase 2: resolve cached texts in batch (brief read lock + lock-free miss build).
            let cached_map = resolve_alert_text_batch(
                &text_cache,
                matched_alerts
                    .iter()
                    .map(|(aid, a, _, _)| (aid.as_str(), a)),
            );

            // Phase 3: combine optional text score outside any lock.
            for (aid, a, img_score, img_reason) in matched_alerts {
                let Some(cached) = cached_map.get(&aid) else {
                    continue;
                };
                let (final_score, final_reason) = if let Some(ref lex_q) = lex_opt {
                    let Some(hs) = score_alert_hybrid(lex_q, &a, cached, None, 0.0, now_ts) else {
                        continue;
                    };
                    if hs.is_partial {
                        continue;
                    }
                    let blended = (0.72 * img_score + 0.28 * hs.score).clamp(0.0, 0.99);
                    let reason = if hs.reason.is_empty() {
                        img_reason
                    } else {
                        format!("{img_reason} · {}", hs.reason)
                    };
                    (blended, reason)
                } else {
                    (img_score, img_reason)
                };
                snippets.insert(aid.clone(), cached.scene.clone());
                scored_pairs.push((aid.clone(), final_score, final_reason));
                alert_by_id.insert(aid, a);
            }
            Ok((
                alert_by_id,
                scored_pairs,
                visual_indexed_count,
                image_indexed_count,
                snippets,
            ))
        })
        .await
        .map_err(|e| anyhow::anyhow!("image alert search task failed: {e}"))??;

    let mut final_scored = scored_pairs;
    final_scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| {
            let ca = alert_by_id
                .get(&a.0)
                .and_then(|v| v["created"].as_u64())
                .unwrap_or(0);
            let cb = alert_by_id
                .get(&b.0)
                .and_then(|v| v["created"].as_u64())
                .unwrap_or(0);
            cb.cmp(&ca)
        })
    });

    let mut results: Vec<Value> = Vec::new();
    for (aid, score, reason) in final_scored.into_iter().take(top_k) {
        let Some(mut alert) = alert_by_id.remove(&aid) else {
            continue;
        };
        app.enrich_alert_evidence(&mut alert, None);
        let rounded_score = (score * 1000.0).round() / 1000.0;
        alert["search_score"] = json!(rounded_score);
        alert["search_reason"] = json!(reason);
        if let Some(scene) = snippets.get(&aid) {
            alert["matched_snippet"] = json!(scene);
        }
        results.push(alert);
    }

    let latency_ms = started.elapsed().as_millis() as u64;
    Ok(Json(json!({
        "query": query,
        "source_alert_id": source_alert_id,
        "search_mode": "image_similarity",
        "rerank_model": Value::Null,
        "latency_ms": latency_ms,
        "visual_indexed": visual_indexed_count,
        "image_indexed": image_indexed_count,
        "total": results.len(),
        "items": results,
    })))
}

pub async fn search_alerts(State(app): State<App>, Json(body): Json<SearchAlertsBody>) -> Api {
    let started = Instant::now();
    let query = body.query.trim().to_owned();
    let image_raw = body
        .image
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let source_alert_id = body
        .source_alert_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if query.is_empty() && image_raw.is_none() && source_alert_id.is_none() {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "query, image, or source_alert_id is required".into(),
        ));
    }
    if image_raw.is_some() && source_alert_id.is_some() {
        return Err(Error(
            StatusCode::BAD_REQUEST,
            "provide either image or source_alert_id, not both".into(),
        ));
    }
    let top_k = body.top_k.unwrap_or(24).clamp(1, 100);
    if image_raw.is_some() || source_alert_id.is_some() {
        return search_alerts_by_image(
            app,
            body,
            query,
            image_raw,
            source_alert_id,
            top_k,
            started,
        )
        .await;
    }
    // Stage 1: Combine hybrid FTS+vector recall, filtered alert load, and lock-free hybrid
    // scoring into a single blocking task to eliminate extra thread hops and lock contention.
    let db = app.db.clone();
    let text_cache = app.alert_text_cache.clone();
    let query_for_blocking = query.clone();
    let body_for_blocking = body.clone();
    let (
        mut alert_by_id,
        filtered_order,
        hybrid_scores,
        cached_texts,
        kb_candidate_ids,
        visual_indexed_count,
        lex_query,
    ) = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let norm_query = normalize_semantic_text(&query_for_blocking);
        let q_vec = omni_kb::local_vector(&norm_query);
        let kb_hits_for_blocking =
            SqliteHybridVectorStore(db.clone()).search(ALERTS_KB_ID, &norm_query, &q_vec, 120)?;

        let mut filter_predicates: Vec<JsonFilter<'_>> = Vec::new();
        if let Some(sid) = body_for_blocking
            .stream_id
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            filter_predicates.push(JsonFilter::Eq {
                field: "stream_id",
                value: sid,
            });
        }
        if let Some(tr) = body_for_blocking
            .triage_result
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            filter_predicates.push(JsonFilter::Eq {
                field: "triage_result",
                value: tr,
            });
        }
        if let Some(st) = body_for_blocking
            .status
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            filter_predicates.push(JsonFilter::Eq {
                field: "status",
                value: st,
            });
        }
        if let Some(tid) = body_for_blocking
            .tenant_id
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            filter_predicates.push(JsonFilter::Eq {
                field: "tenant_id",
                value: tid,
            });
        }
        let ext_pairs: Option<[(&str, &str); 2]> = body_for_blocking
            .external_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|eid| [("external_id", eid), ("stream_external_id", eid)]);
        if let Some(ref pairs) = ext_pairs {
            filter_predicates.push(JsonFilter::OrEq { pairs });
        }
        let all_alerts = if filter_predicates.is_empty() {
            db.list_limit("alerts", 5000)?
        } else {
            db.query_list("alerts", &filter_predicates, 5000)?
        };
        let mut alert_by_id: HashMap<String, Value> = HashMap::with_capacity(all_alerts.len());
        let mut filtered_order: Vec<String> = Vec::with_capacity(all_alerts.len());
        let mut visual_indexed_count = 0usize;
        for a in all_alerts {
            if let Some(aid) = a["id"].as_str().map(str::to_owned)
                && alert_matches_filters(&a, &body_for_blocking)
            {
                if has_meaningful_visual_index(&a) {
                    visual_indexed_count += 1;
                }
                filtered_order.push(aid.clone());
                alert_by_id.insert(aid, a);
            }
        }

        // Lazily prune ghost alert entries in ALERTS_KB_ID whose records no longer exist.
        let kb_hit_ids: Vec<String> = kb_hits_for_blocking
            .iter()
            .filter_map(|hit| hit["document"].as_str().map(str::to_owned))
            .filter(|aid| !alert_by_id.contains_key(aid))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let mut stale_ids: Vec<String> = Vec::new();
        if !kb_hit_ids.is_empty() {
            let existing: HashSet<String> = db.existing_ids("alerts", &kb_hit_ids)?;
            for aid in kb_hit_ids {
                if !existing.contains(&aid) {
                    stale_ids.push(aid);
                }
            }
        }
        let mut kb_candidate_ids: Vec<String> = Vec::new();
        let mut kb_fts_rank_map: HashMap<String, usize> = HashMap::new();
        let mut kb_cos_map: HashMap<String, f64> = HashMap::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        for (pos, hit) in kb_hits_for_blocking.iter().enumerate() {
            let Some(aid) = hit["document"].as_str() else {
                continue;
            };
            if alert_by_id.contains_key(aid) && seen_ids.insert(aid.to_owned()) {
                kb_candidate_ids.push(aid.to_owned());
                let rank = hit["fts_rank"].as_u64().map(|r| r as usize).unwrap_or(pos);
                if hit["fts_matched"].as_bool().unwrap_or(false) {
                    kb_fts_rank_map.insert(aid.to_owned(), rank);
                }
                kb_cos_map.insert(
                    aid.to_owned(),
                    hit["cosine"].as_f64().unwrap_or(0.0).clamp(0.0, 1.0),
                );
            }
        }
        if !stale_ids.is_empty() {
            let store = SqliteHybridVectorStore(db.clone());
            for stale in &stale_ids {
                let _ = store.delete_document(ALERTS_KB_ID, stale);
            }
            if let Ok(mut cache_guard) = text_cache.write() {
                for stale in stale_ids {
                    cache_guard.invalidate(&stale);
                }
            }
        }

        // Batch-resolve cached alert texts (brief read lock + lock-free miss build + brief write lock).
        let cached_texts = resolve_alert_text_batch(
            &text_cache,
            filtered_order
                .iter()
                .filter_map(|aid| alert_by_id.get(aid).map(|a| (aid.as_str(), a))),
        );

        // Score all alerts completely outside any cache lock so concurrent searches scale linearly.
        let lex_query = LexicalQuery::new(&query_for_blocking);
        let now_ts = now();
        let mut hybrid_scores: HashMap<String, (f64, String, bool)> =
            HashMap::with_capacity(filtered_order.len());
        for aid in &filtered_order {
            if let (Some(alert), Some(cached)) = (alert_by_id.get(aid), cached_texts.get(aid)) {
                let kb_fts_rank = kb_fts_rank_map.get(aid).copied();
                let kb_cos = kb_cos_map.get(aid).copied().unwrap_or(0.0);
                let hs = score_alert_hybrid(&lex_query, alert, cached, kb_fts_rank, kb_cos, now_ts)
                    .unwrap_or(HybridScore {
                        score: 0.0,
                        reason: String::new(),
                        is_partial: false,
                    });
                hybrid_scores.insert(aid.clone(), (hs.score, hs.reason, hs.is_partial));
            }
        }
        Ok((
            alert_by_id,
            filtered_order,
            hybrid_scores,
            cached_texts,
            kb_candidate_ids,
            visual_indexed_count,
            lex_query,
        ))
    })
    .await
    .map_err(|e| anyhow::anyhow!("alert search scan task failed: {e}"))??;

    let mut final_scored: Vec<(String, f64, Option<String>)> = Vec::new();
    let default_mode = if visual_indexed_count > 0 {
        "visual_hybrid"
    } else {
        "lexical_hybrid"
    };
    let mut search_mode = default_mode;
    let mut used_model: Option<String> = None;

    // Stage 2: Fast resident neural semantic rerank enabled by default whenever a lightweight
    // VLM/LLM (e.g. `qwen3-vl:2b`) is available. Heavy 14B/32B LLMs are never selected unless
    // caller explicitly passes `rerank: true`; `rerank: false` disables Stage 2 completely.
    let rerank_model = match body.rerank {
        Some(false) => None,
        Some(true) => app.pick_semantic_rerank_model(),
        None => app.pick_fast_semantic_rerank_model(),
    };
    if !filtered_order.is_empty()
        && let Some(ref model_id) = rerank_model
    {
        const MAX_RERANK_CANDIDATES: usize = 24;
        let mut rerank_ids: Vec<String> = Vec::new();
        let mut added: HashSet<String> = HashSet::new();

        let mut lex_ranked: Vec<(&String, f64)> = hybrid_scores
            .iter()
            .filter(|(_, (sc, _, _))| *sc > 0.0)
            .map(|(id, (sc, _, _))| (id, *sc))
            .collect();
        lex_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (aid, _) in lex_ranked.into_iter().take(MAX_RERANK_CANDIDATES) {
            if added.insert(aid.clone()) {
                rerank_ids.push(aid.clone());
            }
        }
        for aid in &kb_candidate_ids {
            if rerank_ids.len() >= MAX_RERANK_CANDIDATES {
                break;
            }
            if added.insert(aid.clone()) {
                rerank_ids.push(aid.clone());
            }
        }
        // Backfill with VLM-captioned alerts so colloquial synonyms ("刷手机"/"小哥"/"穿棉服")
        // with zero literal overlap in Stage 1 still enter Stage 2 semantic rerank.
        for aid in &filtered_order {
            if rerank_ids.len() >= MAX_RERANK_CANDIDATES {
                break;
            }
            if alert_by_id.get(aid).is_some_and(has_vlm_caption) && added.insert(aid.clone()) {
                rerank_ids.push(aid.clone());
            }
        }
        for aid in &filtered_order {
            if rerank_ids.len() >= MAX_RERANK_CANDIDATES {
                break;
            }
            if added.insert(aid.clone()) {
                rerank_ids.push(aid.clone());
            }
        }

        let mut summary_by_id: HashMap<String, String> = HashMap::new();
        let candidates: Vec<(String, String)> = rerank_ids
            .iter()
            .filter_map(|aid| {
                let cached = cached_texts.get(aid)?;
                if lex_query.has_contradiction(&cached.norm_full) {
                    return None;
                }
                let alert = alert_by_id.get(aid)?;
                if lex_query.has_opposite_gender(cached)
                    || lex_query.has_person_binding_conflict(alert)
                {
                    return None;
                }
                let summary = extract_str(&alert["visual_index"], "vlm_caption")
                    .map(str::to_owned)
                    .unwrap_or_else(|| cached.scene.clone());
                summary_by_id.insert(aid.clone(), summary.clone());
                Some((aid.clone(), summary))
            })
            .collect();

        if let Some(decisions) = app
            .llm_rerank_alerts_compact(model_id, &query, &candidates)
            .await
        {
            search_mode = "llm_rerank";
            used_model = Some(model_id.clone());
            for (aid, dec) in decisions {
                if !dec.matched || dec.score < 0.45 {
                    continue;
                }
                if let (Some((_, stage1_reason, _)), Some(cached)) =
                    (hybrid_scores.get(&aid), cached_texts.get(&aid))
                {
                    if lex_query.has_contradiction(&cached.norm_full) {
                        continue;
                    }
                    if let Some(alert) = alert_by_id.get(&aid)
                        && (lex_query.has_opposite_gender(cached)
                            || lex_query.has_person_binding_conflict(alert))
                    {
                        continue;
                    }
                    let reason = dec.reason.or_else(|| {
                        if !stage1_reason.is_empty() {
                            Some(stage1_reason.clone())
                        } else {
                            summary_by_id.get(&aid).map(|s| {
                                let short: String = s.chars().take(36).collect();
                                format!("语义命中：{short}")
                            })
                        }
                    });
                    final_scored.push((aid, dec.score, reason));
                }
            }
        }
    }

    if search_mode != "llm_rerank" {
        let mut strict_results: Vec<(String, f64, Option<String>)> = Vec::new();
        let mut fallback_results: Vec<(String, f64, Option<String>)> = Vec::new();
        for (aid, (sc, reason, is_partial)) in &hybrid_scores {
            if *sc >= 0.36 {
                let reason_opt = if reason.is_empty() {
                    None
                } else {
                    Some(reason.clone())
                };
                if *is_partial {
                    fallback_results.push((aid.clone(), *sc, reason_opt));
                } else {
                    strict_results.push((aid.clone(), *sc, reason_opt));
                }
            }
        }
        final_scored = if !strict_results.is_empty() {
            strict_results
        } else {
            fallback_results
        };
    }

    final_scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| {
            let ca = alert_by_id
                .get(&a.0)
                .and_then(|v| v["created"].as_u64())
                .unwrap_or(0);
            let cb = alert_by_id
                .get(&b.0)
                .and_then(|v| v["created"].as_u64())
                .unwrap_or(0);
            cb.cmp(&ca)
        })
    });

    let mut results: Vec<Value> = Vec::new();
    for (aid, score, reason) in final_scored.into_iter().take(top_k) {
        let Some(mut alert) = alert_by_id.remove(&aid) else {
            continue;
        };
        app.enrich_alert_evidence(&mut alert, None);
        let rounded_score = (score * 1000.0).round() / 1000.0;
        alert["search_score"] = json!(rounded_score);
        if let Some(r) = reason {
            alert["search_reason"] = json!(r);
        }
        if let Some(cached) = cached_texts.get(&aid) {
            alert["matched_snippet"] = json!(cached.scene);
        }
        results.push(alert);
    }

    let latency_ms = started.elapsed().as_millis() as u64;
    Ok(Json(json!({
        "query": query,
        "search_mode": search_mode,
        "rerank_model": used_model,
        "latency_ms": latency_ms,
        "visual_indexed": visual_indexed_count,
        "total": results.len(),
        "items": results,
    })))
}
