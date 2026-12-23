use omni_hal::Device;
use serde_json::Value;
pub trait SchedulerBackend {
    fn rank(&self, nodes: &[Value], spec: &Value, now: u64) -> Vec<Value>;
}
pub struct LocalPoolScheduler;
impl SchedulerBackend for LocalPoolScheduler {
    fn rank(&self, nodes: &[Value], spec: &Value, now: u64) -> Vec<Value> {
        let device = spec["device"]
            .as_str()
            .unwrap_or("auto")
            .split(':')
            .next()
            .unwrap_or("auto");
        let min_mb = spec["min_free_mb"].as_u64().unwrap_or_default();
        let mut ranked = vec![];
        for node in nodes {
            if now.saturating_sub(node["seen"].as_u64().unwrap_or_default()) > 20
                || node["disabled_until"].as_u64().unwrap_or_default() > now
            {
                continue;
            }
            if let Some(id) = spec["deployed_on"]
                .as_str()
                .or_else(|| spec["node_id"].as_str())
            {
                if node["id"] != id {
                    continue;
                }
            }
            if let Some(plugin) = spec["plugin"].as_str() {
                if !node["plugins"]
                    .as_array()
                    .is_some_and(|p| p.iter().any(|v| v == plugin))
                {
                    continue;
                }
            }
            let Ok(devices) = serde_json::from_value::<Vec<Device>>(node["devices"].clone()) else {
                continue;
            };
            if let Some(mem) = devices
                .iter()
                .filter(|d| (device == "auto" || device == d.kind) && d.free_mb >= min_mb)
                .map(|d| d.free_mb)
                .max()
            {
                let load = node["load"].as_f64().unwrap_or(0.);
                ranked.push((load - mem as f64 / 1_000_000., node.clone()));
            }
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        ranked.into_iter().map(|(_, n)| n).collect()
    }
}
#[test]
fn affinity() {
    let a = serde_json::json!({"seen":5,"devices":[{"kind":"cuda","name":"gpu","free_mb":8000}],"plugins":["zone"]});
    let nodes = [a];
    let spec = serde_json::json!({"device":"cuda","plugin":"zone","min_free_mb":7000});
    assert_eq!(LocalPoolScheduler.rank(&nodes, &spec, 10).len(), 1);
    assert!(LocalPoolScheduler.rank(&nodes, &spec, 30).is_empty());
    assert!(
        LocalPoolScheduler
            .rank(&nodes, &serde_json::json!({"plugin":"missing"}), 10)
            .is_empty()
    );
}
