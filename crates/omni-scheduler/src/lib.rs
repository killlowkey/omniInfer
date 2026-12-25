use omni_hal::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, RwLock};

pub trait SchedulerBackend {
    fn rank(&self, nodes: &[Value], spec: &Value, now: u64) -> Vec<Value>;
}

pub struct LocalPoolScheduler;

impl SchedulerBackend for LocalPoolScheduler {
    fn rank(&self, nodes: &[Value], spec: &Value, now: u64) -> Vec<Value> {
        let device = spec["device"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("auto")
            .split(':')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("auto");
        let min_mb = spec["min_free_mb"].as_u64().unwrap_or_default();
        let mut ranked = vec![];
        for node in nodes {
            if now.saturating_sub(node["seen"].as_u64().unwrap_or_default()) > 30
                || node["disabled_until"].as_u64().unwrap_or_default() > now
            {
                continue;
            }
            if let Some(id) = spec["deployed_on"]
                .as_str()
                .filter(|s| !s.is_empty())
                .or_else(|| spec["node_id"].as_str().filter(|s| !s.is_empty()))
                && node["id"] != id
            {
                continue;
            }
            if let Some(plugin) = spec["plugin"].as_str().filter(|s| !s.is_empty())
                && !node["plugins"]
                    .as_array()
                    .is_some_and(|p| p.iter().any(|v| v == plugin))
            {
                continue;
            }
            if let Some(req_plugins) = spec["plugins"].as_array()
                && !req_plugins.is_empty()
            {
                let node_plugins = node["plugins"].as_array();
                let all_present = req_plugins.iter().all(|rp| {
                    rp.as_str().is_none_or(|name| {
                        name.is_empty()
                            || node_plugins
                                .is_some_and(|np| np.iter().any(|v| v.as_str() == Some(name)))
                    })
                });
                if !all_present {
                    continue;
                }
            }
            let devices =
                serde_json::from_value::<Vec<Device>>(node["devices"].clone()).unwrap_or_default();
            let matched_mem = if devices.is_empty() {
                (device == "auto" && min_mb == 0).then_some(0u64)
            } else {
                devices
                    .iter()
                    .filter(|d| (device == "auto" || device == d.kind) && d.free_mb >= min_mb)
                    .map(|d| d.free_mb)
                    .max()
            };
            if let Some(mem) = matched_mem {
                let engine_bias = spec["engine"]
                    .as_str()
                    .and_then(|eng| node["capabilities"]["engines"][eng].as_str())
                    .map_or(0.0, |status| match status {
                        "native" => -2.0,
                        "onnx_compat" => -1.0,
                        "unavailable" => 10.0,
                        _ => 0.0,
                    });
                let load = node["load"].as_f64().unwrap_or(0.);
                let active = node["active_streams"].as_f64().unwrap_or(0.);
                let max_streams = node["max_streams"].as_f64().unwrap_or(10_000.).max(1.);
                let score =
                    engine_bias + load + (active / max_streams) * 0.6 - mem as f64 / 1_000_000.;
                ranked.push((score, node.clone()));
            }
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        ranked.into_iter().map(|(_, n)| n).collect()
    }
}

/// FNV-1a 64-bit hash with SplitMix64 avalanche finalizer for uniform consistent-hash distribution.
#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58476d1ce4e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d049bb133111eb);
    hash ^ (hash >> 31)
}

/// Consistent-hash shard ring supporting weighted virtual nodes across heterogeneous GPU/NPU clusters.
#[derive(Debug, Default, Clone)]
pub struct ConsistentHashRing {
    ring: BTreeMap<u64, String>,
    nodes: Vec<String>,
}

impl ConsistentHashRing {
    pub fn build(weighted_nodes: &[(String, u32)]) -> Self {
        let mut ring = BTreeMap::new();
        let mut seen = HashSet::with_capacity(weighted_nodes.len());
        let mut nodes = Vec::with_capacity(weighted_nodes.len());
        for (node_id, weight) in weighted_nodes {
            if !seen.insert(node_id.as_str()) {
                continue;
            }
            let vnodes = (*weight).clamp(8, 256);
            nodes.push(node_id.clone());
            for v in 0..vnodes {
                let key = format!("{node_id}#{v}");
                ring.insert(fnv1a64(key.as_bytes()), node_id.clone());
            }
        }
        Self { ring, nodes }
    }

    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn assign(&self, stream_id: &str) -> Option<&str> {
        if self.ring.is_empty() {
            return None;
        }
        let h = fnv1a64(stream_id.as_bytes());
        if let Some((_, node)) = self.ring.range(h..).next() {
            return Some(node.as_str());
        }
        self.ring.values().next().map(String::as_str)
    }
}

/// Compact stream descriptor stored in 64-shard in-memory registry for 100,000+ concurrent streams.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamEntry {
    pub id: String,
    pub name: String,
    pub url: String,
    pub algorithm_id: String,
    pub pipeline_id: String,
    #[serde(default = "default_engine")]
    pub engine: String,
    #[serde(default = "default_region")]
    pub region: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_fps")]
    pub fps: f32,
    #[serde(default = "default_threshold")]
    pub threshold: f32,
    #[serde(default = "default_cooldown")]
    pub cooldown: f32,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub node_id: Option<String>,
    #[serde(default)]
    pub created: u64,
    #[serde(default)]
    pub persisted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_id: Option<String>,
}

fn default_engine() -> String {
    "onnx".into()
}
fn default_region() -> String {
    "default".into()
}
fn default_mode() -> String {
    "realtime".into()
}
fn default_fps() -> f32 {
    1.0
}
fn default_threshold() -> f32 {
    0.5
}
fn default_cooldown() -> f32 {
    10.0
}

const SHARDS: usize = 64;

/// 64-shard partitioned in-memory registry capable of managing 100,000+ concurrent streams
/// with sub-millisecond lookups, parallel-safe updates, consistent-hash routing, and pagination.
#[derive(Clone)]
pub struct ShardedStreamRegistry {
    shards: Arc<Vec<RwLock<HashMap<String, StreamEntry>>>>,
}

impl Default for ShardedStreamRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Default, Clone)]
pub struct StreamFilter {
    pub query: Option<String>,
    pub status: Option<String>,
    pub node_id: Option<String>,
    pub region: Option<String>,
    pub engine: Option<String>,
    pub tenant_id: Option<String>,
    pub external_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamPage {
    pub items: Vec<StreamEntry>,
    pub total: usize,
    pub running_total: usize,
    pub page: usize,
    pub page_size: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClusterStreamStats {
    pub total_streams: usize,
    pub running_streams: usize,
    pub real_streams: usize,
    pub simulated_streams: usize,
    pub real_running_streams: usize,
    pub realtime_streams: usize,
    pub multiplexed_streams: usize,
    pub aggregate_fps: f64,
    pub by_node: BTreeMap<String, usize>,
    pub by_region: BTreeMap<String, usize>,
    pub by_engine: BTreeMap<String, usize>,
}

struct ByIdMax(StreamEntry);
impl PartialEq for ByIdMax {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }
}
impl Eq for ByIdMax {}
impl PartialOrd for ByIdMax {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ByIdMax {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.id.cmp(&other.0.id)
    }
}

impl ShardedStreamRegistry {
    pub fn new() -> Self {
        let mut shards = Vec::with_capacity(SHARDS);
        for _ in 0..SHARDS {
            shards.push(RwLock::new(HashMap::new()));
        }
        Self {
            shards: Arc::new(shards),
        }
    }

    #[inline]
    fn shard_index(id: &str) -> usize {
        (fnv1a64(id.as_bytes()) as usize) % SHARDS
    }

    pub fn upsert(&self, entry: StreamEntry) {
        let idx = Self::shard_index(&entry.id);
        if let Ok(mut map) = self.shards[idx].write() {
            map.insert(entry.id.clone(), entry);
        }
    }

    pub fn batch_upsert(&self, entries: Vec<StreamEntry>) -> usize {
        let mut grouped: Vec<Vec<StreamEntry>> = (0..SHARDS).map(|_| Vec::new()).collect();
        let count = entries.len();
        for e in entries {
            let idx = Self::shard_index(&e.id);
            grouped[idx].push(e);
        }
        for (idx, bucket) in grouped.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            if let Ok(mut map) = self.shards[idx].write() {
                map.reserve(bucket.len());
                for e in bucket {
                    map.insert(e.id.clone(), e);
                }
            }
        }
        count
    }

    pub fn batch_upsert_non_persisted(&self, entries: Vec<StreamEntry>) -> usize {
        let mut grouped: Vec<Vec<StreamEntry>> = (0..SHARDS).map(|_| Vec::new()).collect();
        for e in entries {
            let idx = Self::shard_index(&e.id);
            grouped[idx].push(e);
        }
        let mut inserted = 0usize;
        for (idx, bucket) in grouped.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            if let Ok(mut map) = self.shards[idx].write() {
                map.reserve(bucket.len());
                for mut e in bucket {
                    if map.get(&e.id).is_some_and(|existing| existing.persisted) {
                        continue;
                    }
                    e.persisted = false;
                    map.insert(e.id.clone(), e);
                    inserted += 1;
                }
            }
        }
        inserted
    }

    pub fn get(&self, id: &str) -> Option<StreamEntry> {
        let idx = Self::shard_index(id);
        self.shards[idx]
            .read()
            .ok()
            .and_then(|m| m.get(id).cloned())
    }

    pub fn remove(&self, id: &str) -> Option<StreamEntry> {
        let idx = Self::shard_index(id);
        self.shards[idx].write().ok().and_then(|mut m| m.remove(id))
    }

    pub fn set_running(&self, id: &str, running: bool, node_id: Option<String>) -> bool {
        let idx = Self::shard_index(id);
        if let Ok(mut map) = self.shards[idx].write()
            && let Some(entry) = map.get_mut(id)
        {
            entry.running = running;
            entry.node_id = if running { node_id } else { None };
            return true;
        }
        false
    }

    pub fn batch_set_running(
        &self,
        ids: Option<&[String]>,
        running: bool,
        ring: &ConsistentHashRing,
    ) -> usize {
        let mut affected = 0usize;
        if let Some(list) = ids {
            for id in list {
                let idx = Self::shard_index(id);
                if let Ok(mut map) = self.shards[idx].write()
                    && let Some(entry) = map.get_mut(id)
                    && !entry.persisted
                {
                    entry.running = running;
                    entry.node_id = if running {
                        ring.assign(id).map(str::to_owned)
                    } else {
                        None
                    };
                    affected += 1;
                }
            }
        } else {
            for shard in self.shards.iter() {
                if let Ok(mut map) = shard.write() {
                    for (id, entry) in map.iter_mut() {
                        if entry.persisted {
                            continue;
                        }
                        entry.running = running;
                        entry.node_id = if running {
                            ring.assign(id).map(str::to_owned)
                        } else {
                            None
                        };
                        affected += 1;
                    }
                }
            }
        }
        affected
    }

    pub fn clear_non_persisted(&self) -> usize {
        let mut removed = 0usize;
        for shard in self.shards.iter() {
            if let Ok(mut map) = shard.write() {
                let before = map.len();
                map.retain(|_, v| v.persisted);
                removed += before - map.len();
            }
        }
        removed
    }

    /// Reassign running non-persisted cluster streams across active cluster nodes with minimal churn.
    pub fn rebalance(&self, ring: &ConsistentHashRing) -> (usize, usize) {
        let mut total_running = 0usize;
        let mut migrated = 0usize;
        for shard in self.shards.iter() {
            if let Ok(mut map) = shard.write() {
                for (id, entry) in map.iter_mut() {
                    if !entry.running || entry.persisted {
                        continue;
                    }
                    total_running += 1;
                    let target = ring.assign(id).map(str::to_owned);
                    if entry.node_id != target {
                        entry.node_id = target;
                        migrated += 1;
                    }
                }
            }
        }
        (total_running, migrated)
    }

    pub fn stats(&self) -> ClusterStreamStats {
        let mut total_streams = 0usize;
        let mut running_streams = 0usize;
        let mut real_streams = 0usize;
        let mut simulated_streams = 0usize;
        let mut real_running_streams = 0usize;
        let mut realtime_streams = 0usize;
        let mut multiplexed_streams = 0usize;
        let mut aggregate_fps = 0.0f64;
        let mut by_node: BTreeMap<String, usize> = BTreeMap::new();
        let mut by_region: BTreeMap<String, usize> = BTreeMap::new();
        let mut by_engine: BTreeMap<String, usize> = BTreeMap::new();

        for shard in self.shards.iter() {
            if let Ok(map) = shard.read() {
                for e in map.values() {
                    total_streams += 1;
                    if e.persisted {
                        real_streams += 1;
                    } else {
                        simulated_streams += 1;
                    }
                    if e.mode == "multiplexed" {
                        multiplexed_streams += 1;
                    } else {
                        realtime_streams += 1;
                    }
                    *by_region.entry(e.region.clone()).or_default() += 1;
                    *by_engine.entry(e.engine.clone()).or_default() += 1;
                    if e.running {
                        running_streams += 1;
                        if e.persisted {
                            real_running_streams += 1;
                        }
                        aggregate_fps += f64::from(e.fps);
                        let node = e.node_id.clone().unwrap_or_else(|| "unassigned".to_owned());
                        *by_node.entry(node).or_default() += 1;
                    }
                }
            }
        }
        ClusterStreamStats {
            total_streams,
            running_streams,
            real_streams,
            simulated_streams,
            real_running_streams,
            realtime_streams,
            multiplexed_streams,
            aggregate_fps: (aggregate_fps * 10.0).round() / 10.0,
            by_node,
            by_region,
            by_engine,
        }
    }

    pub fn page(&self, filter: &StreamFilter, page: usize, page_size: usize) -> StreamPage {
        let page = page.clamp(1, 100_000);
        let page_size = page_size.clamp(1, 200);
        let q = filter
            .query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let mut total = 0usize;
        let mut running_total = 0usize;
        let skip = page.saturating_sub(1).saturating_mul(page_size);
        let take_end = skip.saturating_add(page_size);

        // First collect persisted (user-created real media) streams so they always appear first,
        // and keep the top `take_end` non-persisted cluster streams deterministically sorted by id.
        let mut persisted_items: Vec<StreamEntry> = Vec::new();
        let mut cluster_heap: BinaryHeap<ByIdMax> = BinaryHeap::new();

        for shard in self.shards.iter() {
            if let Ok(map) = shard.read() {
                for e in map.values() {
                    if let Some(st) = filter.status.as_deref() {
                        if st == "running" && !e.running {
                            continue;
                        }
                        if st == "stopped" && e.running {
                            continue;
                        }
                    }
                    if let Some(nid) = filter.node_id.as_deref().filter(|s| !s.is_empty())
                        && e.node_id.as_deref() != Some(nid)
                    {
                        continue;
                    }
                    if let Some(reg) = filter.region.as_deref().filter(|s| !s.is_empty())
                        && e.region != reg
                    {
                        continue;
                    }
                    if let Some(eng) = filter.engine.as_deref().filter(|s| !s.is_empty())
                        && e.engine != eng
                    {
                        continue;
                    }
                    if let Some(tid) = filter.tenant_id.as_deref().filter(|s| !s.is_empty())
                        && e.tenant_id.as_deref() != Some(tid)
                    {
                        continue;
                    }
                    if let Some(eid) = filter.external_id.as_deref().filter(|s| !s.is_empty())
                        && e.external_id.as_deref() != Some(eid)
                    {
                        continue;
                    }
                    if let Some(ref ql) = q
                        && !e.id.to_lowercase().contains(ql)
                        && !e.name.to_lowercase().contains(ql)
                        && !e.url.to_lowercase().contains(ql)
                        && !e.region.to_lowercase().contains(ql)
                        && !e
                            .external_id
                            .as_deref()
                            .is_some_and(|x| x.to_lowercase().contains(ql))
                    {
                        continue;
                    }
                    total += 1;
                    if e.running {
                        running_total += 1;
                    }
                    if e.persisted {
                        persisted_items.push(e.clone());
                    } else if cluster_heap.len() < take_end {
                        cluster_heap.push(ByIdMax(e.clone()));
                    } else if let Some(top) = cluster_heap.peek()
                        && e.id < top.0.id
                    {
                        cluster_heap.pop();
                        cluster_heap.push(ByIdMax(e.clone()));
                    }
                }
            }
        }

        persisted_items.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| a.id.cmp(&b.id)));
        let mut cluster_items: Vec<StreamEntry> = cluster_heap.into_iter().map(|w| w.0).collect();
        cluster_items.sort_by(|a, b| a.id.cmp(&b.id));

        let items = persisted_items
            .into_iter()
            .chain(cluster_items)
            .skip(skip)
            .take(page_size)
            .collect::<Vec<_>>();
        StreamPage {
            items,
            total,
            running_total,
            page,
            page_size,
        }
    }

    pub fn from_db_value(v: &Value) -> Option<StreamEntry> {
        let engine = v["engine_config"]["engine"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| v["engine"].as_str().filter(|s| !s.is_empty()))
            .unwrap_or("onnx")
            .to_owned();
        Some(StreamEntry {
            id: v["id"].as_str()?.to_owned(),
            name: v["name"].as_str().unwrap_or("Stream").to_owned(),
            url: v["url"].as_str().unwrap_or("").to_owned(),
            algorithm_id: v["algorithm_id"].as_str().unwrap_or("").to_owned(),
            pipeline_id: v["pipeline_id"].as_str().unwrap_or("").to_owned(),
            engine,
            region: v["region"].as_str().unwrap_or("default").to_owned(),
            mode: v["mode"].as_str().unwrap_or("realtime").to_owned(),
            fps: v["fps"].as_f64().unwrap_or(1.0) as f32,
            threshold: v["threshold"].as_f64().unwrap_or(0.5) as f32,
            cooldown: v["cooldown"].as_f64().unwrap_or(10.0) as f32,
            running: v["running"].as_bool().unwrap_or(false),
            node_id: v["node_id"].as_str().map(str::to_owned),
            created: v["created"].as_u64().unwrap_or_default(),
            persisted: true,
            tenant_id: v["tenant_id"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            external_id: v["external_id"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        })
    }
}

pub fn build_ring_from_nodes(nodes: &[Value], now: u64) -> ConsistentHashRing {
    let weighted: Vec<(String, u32)> = nodes
        .iter()
        .filter(|n| {
            now.saturating_sub(n["seen"].as_u64().unwrap_or_default()) <= 30
                && n["disabled_until"].as_u64().unwrap_or_default() <= now
        })
        .filter_map(|n| {
            let id = n["id"].as_str()?.to_owned();
            let cap = n["max_streams"].as_u64().unwrap_or(10_000);
            let weight = ((cap / 500).clamp(16, 256)) as u32;
            Some((id, weight))
        })
        .collect();
    ConsistentHashRing::build(&weighted)
}

pub fn node_distribution_json(stats: &ClusterStreamStats) -> Value {
    json!({
        "total_streams": stats.total_streams,
        "running_streams": stats.running_streams,
        "real_streams": stats.real_streams,
        "simulated_streams": stats.simulated_streams,
        "real_running_streams": stats.real_running_streams,
        "realtime_streams": stats.realtime_streams,
        "multiplexed_streams": stats.multiplexed_streams,
        "aggregate_fps": stats.aggregate_fps,
        "by_node": stats.by_node,
        "by_region": stats.by_region,
        "by_engine": stats.by_engine,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn affinity() {
        let a = serde_json::json!({"seen":5,"devices":[{"kind":"cuda","name":"gpu","free_mb":8000}],"plugins":["zone"]});
        let nodes = [a];
        let spec = serde_json::json!({"device":"cuda","plugin":"zone","min_free_mb":7000});
        assert_eq!(LocalPoolScheduler.rank(&nodes, &spec, 10).len(), 1);
        assert!(
            LocalPoolScheduler
                .rank(&nodes, &serde_json::json!({"min_free_mb":9000}), 10)
                .is_empty()
        );
    }

    #[test]
    fn scale_100k_concurrent_streams_sharding_and_failover() {
        let registry = ShardedStreamRegistry::new();
        let nodes: Vec<(String, u32)> = (0..16)
            .map(|i| (format!("npu-worker-{i:02}"), 64u32))
            .collect();
        let ring = ConsistentHashRing::build(&nodes);

        let t0 = Instant::now();
        let entries: Vec<StreamEntry> = (0..100_000)
            .map(|i| {
                let id = format!("cam-{i:06}");
                let assigned = ring.assign(&id).map(str::to_owned);
                StreamEntry {
                    id,
                    name: format!("工业监控 #{i}"),
                    url: format!("cluster://region-{}/cam-{i}", i % 8),
                    algorithm_id: "yolo-industrial".into(),
                    pipeline_id: "security".into(),
                    engine: match i % 4 {
                        0 => "ascend_cann",
                        1 => "onnx",
                        2 => "rknn",
                        _ => "sophgo",
                    }
                    .into(),
                    region: format!("zone-{}", i % 8),
                    mode: "multiplexed".into(),
                    fps: 1.0,
                    threshold: 0.5,
                    cooldown: 15.0,
                    running: true,
                    node_id: assigned,
                    created: 1_700_000_000,
                    persisted: false,
                    tenant_id: None,
                    external_id: None,
                }
            })
            .collect();
        let inserted = registry.batch_upsert(entries);
        let elapsed_ms = t0.elapsed().as_millis();
        assert_eq!(inserted, 100_000);
        assert!(
            elapsed_ms < 5_000,
            "100k insert took too long: {elapsed_ms}ms"
        );

        let stats = registry.stats();
        assert_eq!(stats.total_streams, 100_000);
        assert_eq!(stats.running_streams, 100_000);
        assert_eq!(stats.by_node.len(), 16);

        // Verify balanced shard spread across 16 nodes
        for count in stats.by_node.values() {
            assert!(
                *count > 4_000 && *count < 9_000,
                "unbalanced shard count: {count}"
            );
        }

        // Verify fast pagination across 100,000 streams
        let page = registry.page(
            &StreamFilter {
                region: Some("zone-3".into()),
                ..Default::default()
            },
            1,
            50,
        );
        assert_eq!(page.total, 12_500);
        assert_eq!(page.items.len(), 50);

        // Simulate 1 node failure -> consistent hashing moves only ~1/16 streams!
        let remaining_ring = ConsistentHashRing::build(&nodes[1..]);
        let (running, migrated) = registry.rebalance(&remaining_ring);
        assert_eq!(running, 100_000);
        assert!(
            migrated > 4_000 && migrated < 9_000,
            "consistent hash churn should be ~1/16, got {migrated}"
        );
    }

    #[test]
    fn page_overflow_batch_isolation_and_ring_dedup() {
        let ring =
            ConsistentHashRing::build(&[("n1".into(), 32), ("n1".into(), 32), ("n2".into(), 32)]);
        assert_eq!(ring.node_count(), 2);

        let reg = ShardedStreamRegistry::new();
        reg.upsert(StreamEntry {
            id: "real-cam".into(),
            name: "Real".into(),
            url: "rtsp://cam".into(),
            algorithm_id: "yolo".into(),
            pipeline_id: "security".into(),
            engine: "onnx".into(),
            region: "r1".into(),
            mode: "realtime".into(),
            fps: 2.0,
            threshold: 0.5,
            cooldown: 10.0,
            running: true,
            node_id: Some("real-worker".into()),
            created: 100,
            persisted: true,
            tenant_id: None,
            external_id: None,
        });
        // Non-persisted batch upsert must NOT overwrite persisted stream
        let added = reg.batch_upsert_non_persisted(vec![
            StreamEntry {
                id: "real-cam".into(),
                name: "Overwrite".into(),
                url: "gb28181://fake".into(),
                algorithm_id: "yolo".into(),
                pipeline_id: "security".into(),
                engine: "onnx".into(),
                region: "r1".into(),
                mode: "multiplexed".into(),
                fps: 1.0,
                threshold: 0.5,
                cooldown: 10.0,
                running: false,
                node_id: None,
                created: 200,
                persisted: false,
                tenant_id: None,
                external_id: None,
            },
            StreamEntry {
                id: "sim-1".into(),
                name: "Sim 1".into(),
                url: "gb28181://1".into(),
                algorithm_id: "yolo".into(),
                pipeline_id: "security".into(),
                engine: "onnx".into(),
                region: "r1".into(),
                mode: "multiplexed".into(),
                fps: 1.0,
                threshold: 0.5,
                cooldown: 10.0,
                running: true,
                node_id: Some("n1".into()),
                created: 200,
                persisted: false,
                tenant_id: None,
                external_id: None,
            },
        ]);
        assert_eq!(added, 1);
        assert_eq!(reg.get("real-cam").unwrap().name, "Real");

        // Batch stop with None must ONLY stop non-persisted virtual streams
        let affected = reg.batch_set_running(None, false, &ring);
        assert_eq!(affected, 1);
        assert!(reg.get("real-cam").unwrap().running);
        assert!(!reg.get("sim-1").unwrap().running);

        // Rebalance must NEVER reassign persisted real stream to virtual nodes
        let (running, migrated) = reg.rebalance(&ring);
        assert_eq!(running, 0);
        assert_eq!(migrated, 0);
        assert_eq!(
            reg.get("real-cam").unwrap().node_id.as_deref(),
            Some("real-worker")
        );

        // Page overflow must never panic
        let huge = reg.page(&StreamFilter::default(), usize::MAX, usize::MAX);
        assert_eq!(huge.page, 100_000);
        assert_eq!(huge.page_size, 200);
        assert!(huge.items.is_empty());

        // Empty devices live worker should not be dropped for auto device + 0 min_free_mb
        let empty_dev_node = json!({
            "id": "w-empty",
            "seen": 10,
            "devices": [],
            "capabilities": {"engines": {"onnx": "native"}}
        });
        let compat_node = json!({
            "id": "w-compat",
            "seen": 10,
            "devices": [{"kind": "cpu", "name": "cpu", "free_mb": 0}],
            "capabilities": {"engines": {"onnx": "onnx_compat"}}
        });
        let ranked = LocalPoolScheduler.rank(
            &[compat_node, empty_dev_node],
            &json!({"engine": "onnx"}),
            10,
        );
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0]["id"], "w-empty");
    }
}
