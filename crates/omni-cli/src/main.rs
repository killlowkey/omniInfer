use anyhow::{Context, ensure};
use serde_json::{Value, json};
use std::time::Duration;

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn usage() -> &'static str {
    "omni health | list <resource> | run <pipeline> [query] | logs [--source all|server|workers|worker:<id>] [--level trace|debug|info|warn|error] [--request-id <id>] [--q <keyword>] [--limit <n>] [--json] | log-level [directive] | diagnostics"
}

fn print_log_entries(result: &Value) {
    if let Some(entries) = result["entries"].as_array() {
        for e in entries.iter().rev() {
            let ts = e["ts"].as_str().unwrap_or("");
            let level = e["level"].as_str().unwrap_or("INFO");
            let service = e["service"].as_str().unwrap_or("server");
            let target = e["target"].as_str().unwrap_or("");
            let msg = e["message"].as_str().unwrap_or("");
            let rid = e["request_id"]
                .as_str()
                .map(|r| format!(" [{r}]"))
                .unwrap_or_default();
            let fields = e["fields"]
                .as_object()
                .filter(|m| !m.is_empty())
                .map(|m| {
                    let parts: Vec<String> = m.iter().map(|(k, v)| format!("{k}={v}")).collect();
                    format!(" {}", parts.join(" "))
                })
                .unwrap_or_default();
            println!("{ts} {level:<5} ({service}){rid} {target}: {msg}{fields}");
        }
    }
    if let Some(warnings) = result["warnings"].as_array() {
        for w in warnings {
            if let Some(s) = w.as_str() {
                eprintln!("warning: {s}");
            }
        }
    }
}

async fn login_cookie(client: &reqwest::Client, server: &str) -> anyhow::Result<String> {
    let username = std::env::var("OMNI_ADMIN_USER").unwrap_or_else(|_| "admin".into());
    let password = std::env::var("OMNI_ADMIN_PASSWORD").unwrap_or_else(|_| "admin123".into());
    let resp = client
        .post(format!("{server}/api/v1/auth/login"))
        .json(&json!({"username": username, "password": password}))
        .send()
        .await?;
    ensure!(
        resp.status().is_success(),
        "admin login failed ({}): check OMNI_ADMIN_USER / OMNI_ADMIN_PASSWORD",
        resp.status()
    );
    let cookie = resp
        .headers()
        .get_all(reqwest::header::SET_COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .filter_map(|s| s.split(';').next())
        .find(|pair| pair.starts_with("omni_session="))
        .context("server did not issue session cookie")?
        .to_owned();
    Ok(cookie)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let server = std::env::var("OMNI_SERVER_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8080".into())
        .trim_end_matches('/')
        .to_owned();
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(60))
        .build()?;
    let mut format_logs_text = false;
    let cmd = args.first().map(String::as_str);
    let mut req = match cmd {
        Some("health") => client.get(format!("{server}/health")),
        Some("list") => client.get(format!(
            "{server}/api/v1/{}",
            percent_encode(args.get(1).context("resource")?)
        )),
        Some("run") => client
            .post(format!(
                "{server}/open/v1/pipelines/{}/run",
                percent_encode(args.get(1).context("pipeline")?)
            ))
            .json(&json!({"query": args.get(2)})),
        Some("logs") => {
            let mut query: Vec<(&str, String)> = Vec::new();
            let mut raw_json = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {
                        raw_json = true;
                        i += 1;
                    }
                    flag @ ("--source" | "--level" | "--request-id" | "--target" | "--q"
                    | "--limit") => {
                        let val = args
                            .get(i + 1)
                            .with_context(|| format!("missing value for {flag}"))?;
                        let key = match flag {
                            "--source" => "source",
                            "--level" => "level",
                            "--request-id" => "request_id",
                            "--target" => "target",
                            "--q" => "q",
                            "--limit" => "limit",
                            _ => unreachable!(),
                        };
                        query.push((key, val.clone()));
                        i += 2;
                    }
                    other => anyhow::bail!("unknown logs flag '{other}'\nusage: {}", usage()),
                }
            }
            format_logs_text = !raw_json;
            client.get(format!("{server}/api/v1/logs")).query(&query)
        }
        Some("log-level") => {
            if let Some(directive) = args.get(1) {
                client
                    .put(format!("{server}/api/v1/logs/level"))
                    .json(&json!({"directive": directive, "apply_workers": true}))
            } else {
                client.get(format!("{server}/api/v1/logs/level"))
            }
        }
        Some("diagnostics") => client.get(format!("{server}/api/v1/diagnostics")),
        _ => anyhow::bail!("{}", usage()),
    };
    if cmd == Some("run") {
        let app_key = std::env::var("OMNI_APP_KEY")
            .context("set OMNI_APP_KEY (per-application key) to call /open/v1/pipelines/*/run")?;
        req = req.bearer_auth(app_key);
    } else if cmd != Some("health") {
        let cookie = login_cookie(&client, &server).await?;
        req = req.header(reqwest::header::COOKIE, cookie);
    }
    let r = req.send().await?;
    let status = r.status();
    let raw = r.text().await?;
    match serde_json::from_str::<Value>(&raw) {
        Ok(result) => {
            if format_logs_text && status.is_success() {
                print_log_entries(&result);
            } else {
                println!("{}", serde_json::to_string_pretty(&result)?);
            }
        }
        Err(_) => {
            if status.is_success() {
                println!("{raw}");
            } else {
                eprintln!("HTTP {status}: {}", raw.trim());
            }
        }
    }
    ensure!(status.is_success(), "{status}");
    Ok(())
}
