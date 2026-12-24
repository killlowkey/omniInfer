use anyhow::{Context, ensure};
use serde_json::Value;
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
    let req = match args.first().map(String::as_str) {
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
            .json(&serde_json::json!({"query":args.get(2)})),
        _ => anyhow::bail!("omni health | list <resource> | run <pipeline> [query]"),
    };
    let r = req
        .bearer_auth(std::env::var("OMNI_ADMIN_KEY").unwrap_or_else(|_| "local-admin".into()))
        .send()
        .await?;
    let status = r.status();
    let raw = r.text().await?;
    match serde_json::from_str::<Value>(&raw) {
        Ok(result) => println!("{}", serde_json::to_string_pretty(&result)?),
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
