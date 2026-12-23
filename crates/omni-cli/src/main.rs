use anyhow::{Context, ensure};
use serde_json::Value;
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let server =
        std::env::var("OMNI_SERVER_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
    let client = reqwest::Client::new();
    let req = match args.first().map(String::as_str) {
        Some("health") => client.get(format!("{server}/health")),
        Some("list") => client.get(format!(
            "{server}/api/v1/{}",
            args.get(1).context("resource")?
        )),
        Some("run") => client
            .post(format!(
                "{server}/open/v1/pipelines/{}/run",
                args.get(1).context("pipeline")?
            ))
            .json(&serde_json::json!({"query":args.get(2)})),
        _ => anyhow::bail!("omni health | list <resource> | run <pipeline> [query]"),
    };
    let r = req
        .bearer_auth(std::env::var("OMNI_ADMIN_KEY").unwrap_or_else(|_| "local-admin".into()))
        .send()
        .await?;
    let status = r.status();
    let result = r.json::<Value>().await?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    ensure!(status.is_success(), "{status}");
    Ok(())
}
