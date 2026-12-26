use super::*;
use std::collections::HashMap;

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct ReconcileReport {
    pub checked: usize,
    pub recovered: usize,
    pub stopped_stale: usize,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 100)
        .unwrap_or(default)
}

pub fn start_background_tasks(app: App) {
    // 1. Periodic atomic metrics & per-app usage flusher (every 5s)
    let flush_app = app.clone();
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(5));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            let a = flush_app.clone();
            if let Err(e) = tokio::task::spawn_blocking(move || {
                let _ = a.db.flush_counters();
                let _ = a.flush_usage();
            })
            .await
            {
                tracing::warn!(error = %e, "metrics/usage flusher join error");
            }
        }
    });

    // 2. Periodic background janitor for configurable audit collections, sessions, idempotency & evidence TTL (every 60s)
    let janitor_db = app.db.clone();
    let janitor_artifacts = app.artifacts.clone();
    tokio::spawn(async move {
        let retention_days = std::env::var("OMNI_EVIDENCE_RETENTION_DAYS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(7);
        let max_bytes = std::env::var("OMNI_EVIDENCE_MAX_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(2048)
            .saturating_mul(1024 * 1024);
        let max_alerts = env_usize("OMNI_RETENTION_ALERTS_MAX", 50_000);
        let max_deliveries = env_usize("OMNI_RETENTION_DELIVERIES_MAX", 20_000);
        let max_jobs = env_usize("OMNI_RETENTION_JOBS_MAX", 10_000);
        let max_events = env_usize("OMNI_RETENTION_EVENTS_MAX", 10_000);
        let max_runs = env_usize("OMNI_RETENTION_RUNS_MAX", 10_000);
        let mut ticker = tokio::time::interval(Duration::from_secs(60));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            let db = janitor_db.clone();
            let artifacts = janitor_artifacts.clone();
            match tokio::task::spawn_blocking(move || {
                let ts = now();
                let mut removed = 0usize;
                removed += db.prune("events", max_events)?;
                removed += db.prune("runs", max_runs)?;
                removed += db.prune("jobs", max_jobs)?;
                removed += db.prune_deliveries(max_deliveries, ts.saturating_sub(86_400))?;
                removed += db.prune("alerts", max_alerts)?;
                removed += db.prune_sessions(ts)?;
                removed += db.prune_idempotency_keys(ts)?;
                let ev_pruned = artifacts.prune_evidence(retention_days, max_bytes);
                Ok::<_, anyhow::Error>((removed, ev_pruned))
            })
            .await
            {
                Ok(Ok((removed, ev_removed))) if removed > 0 || ev_removed > 0 => {
                    tracing::debug!(
                        removed,
                        evidence_removed = ev_removed,
                        "storage janitor pruned expired records and evidence"
                    );
                }
                Ok(Err(e)) => tracing::warn!(error = %e, "storage janitor prune failed"),
                Err(e) => tracing::warn!(error = %e, "storage janitor task failed"),
                _ => {}
            }
        }
    });

    // 2.5 Priority stream trigger queue worker (backpressure smoothing)
    tokio::spawn(flows::run_trigger_queue_worker(app.clone()));

    // 2.6 Low-priority startup visual index backfill for legacy alerts missing `visual_index`
    if !cfg!(test)
        && std::env::var("OMNI_AUTO_REINDEX_VISUALS").ok().as_deref() != Some("0")
    {
        let backfill_app = app.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(5)).await;
            for attempt in 0..6 {
                if backfill_app.worker_for(&Value::Null).is_ok() {
                    let summary = backfill_app.reindex_alert_visuals(false, 500).await;
                    if summary["updated"].as_u64().unwrap_or(0) > 0
                        || summary["failed"].as_u64().unwrap_or(0) > 0
                    {
                        tracing::info!(
                            processed = summary["processed"].as_u64().unwrap_or(0),
                            updated = summary["updated"].as_u64().unwrap_or(0),
                            skipped = summary["skipped"].as_u64().unwrap_or(0),
                            failed = summary["failed"].as_u64().unwrap_or(0),
                            latency_ms = summary["latency_ms"].as_u64().unwrap_or(0),
                            "startup visual alert index backfill completed"
                        );
                    }
                    break;
                }
                if attempt < 5 {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                }
            }
        });
    }

    // 3. Control-plane <-> Worker stream state reconciler (every 10s)
    let rec_app = app;
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(10));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;
        loop {
            ticker.tick().await;
            let report = rec_app.reconcile_streams().await;
            if report.recovered > 0 || report.stopped_stale > 0 {
                tracing::info!(
                    checked = report.checked,
                    recovered = report.recovered,
                    stopped_stale = report.stopped_stale,
                    "stream reconciliation completed"
                );
            }
        }
    });
}

impl App {
    /// Reconciles persisted `running=true` streams against live worker heartbeats and their
    /// reported `active_stream_ids`. Automatically recovers streams lost to worker restarts
    /// and clears stale state when a worker goes offline.
    pub async fn reconcile_streams(&self) -> ReconcileReport {
        let mut report = ReconcileReport::default();
        let Ok(streams) = self.db.list("streams") else {
            return report;
        };
        let Ok(nodes) = self.db.list("nodes") else {
            return report;
        };
        let ts = now();
        let node_map: HashMap<String, Value> = nodes
            .into_iter()
            .filter_map(|n| Some((n["id"].as_str()?.to_owned(), n)))
            .collect();

        for s in streams {
            if s["running"] != true {
                continue;
            }
            let Some(sid) = s["id"].as_str().map(str::to_owned) else {
                continue;
            };
            report.checked += 1;

            let assigned_nid = s["node_id"].as_str().map(str::to_owned);
            let node = assigned_nid.as_deref().and_then(|nid| node_map.get(nid));
            let is_online = node.is_some_and(|n| {
                ts.saturating_sub(n["seen"].as_u64().unwrap_or_default()) <= 30
                    && n["disabled_until"].as_u64().unwrap_or_default() <= ts
            });

            if !is_online {
                self.mark_stream_reconciled_stopped(&sid, assigned_nid.as_deref(), "node_offline")
                    .await;
                report.stopped_stale += 1;
                continue;
            }

            let Some(node) = node else {
                continue;
            };
            // Only treat `active_stream_ids` as authoritative if the worker reports it.
            let Some(active_ids) = node.get("active_stream_ids").and_then(Value::as_array) else {
                continue;
            };
            let present = active_ids.iter().any(|v| v.as_str() == Some(sid.as_str()));
            if present {
                continue;
            }

            // Worker is online but does not have this stream running (e.g. worker restarted).
            // Attempt automatic self-healing re-dispatch once.
            let recovered = self.try_recover_stream_on_node(&s, node).await;
            if recovered {
                report.recovered += 1;
                let _ = self.emit(
                    "stream.reconciled",
                    json!({
                        "stream_id": sid,
                        "node_id": assigned_nid,
                        "action": "recovered",
                    }),
                    None,
                );
            } else {
                self.mark_stream_reconciled_stopped(
                    &sid,
                    assigned_nid.as_deref(),
                    "worker_restart_recovery_failed",
                )
                .await;
                report.stopped_stale += 1;
            }
        }
        report
    }

    async fn try_recover_stream_on_node(&self, stream: &Value, node: &Value) -> bool {
        let sid = stream["id"].as_str().unwrap_or("unknown");
        let nid = node["id"].as_str().unwrap_or("unknown");
        let (source_config, _) = match devices::resolve_stream_source(self, stream) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(stream_id = %sid, node_id = %nid, error = %e, "stream recovery failed: source resolution error");
                return false;
            }
        };
        let (_, body) = match admin::build_worker_stream_payload(self, stream, source_config) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(stream_id = %sid, node_id = %nid, error = %e, "stream recovery skipped: invalid stream payload");
                return false;
            }
        };
        match self.post(node, "/streams/start", &body).await {
            Ok(_) => {
                tracing::info!(stream_id = %sid, node_id = %nid, "stream recovered on worker after restart");
                true
            }
            Err(e) => {
                tracing::warn!(stream_id = %sid, node_id = %nid, error = %e, "stream recovery dispatch failed");
                false
            }
        }
    }

    async fn mark_stream_reconciled_stopped(
        &self,
        sid: &str,
        expected_node: Option<&str>,
        reason: &str,
    ) {
        let _guard = self.stream_locks.lock_for(sid).await;
        let Ok(mut current) = self.db.get("streams", sid) else {
            return;
        };
        if current["running"] != true || current["node_id"].as_str() != expected_node {
            return;
        }
        current["running"] = json!(false);
        current["node_id"] = Value::Null;
        if self.db.put("streams", &current).is_ok() {
            self.streams.set_running(sid, false, None);
            let _ = self.emit(
                "stream.reconciled",
                json!({
                    "stream_id": sid,
                    "node_id": expected_node,
                    "action": "stopped",
                    "reason": reason,
                }),
                None,
            );
        }
    }
}
