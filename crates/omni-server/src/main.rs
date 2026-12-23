use anyhow::ensure;
use omni_gateway::App;
fn config(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.into())
}
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let bind = config("OMNI_BIND", "127.0.0.1:8080");
    let address: std::net::SocketAddr = bind.parse()?;
    let admin = config("OMNI_ADMIN_KEY", "local-admin");
    let worker = config("OMNI_WORKER_TOKEN", "local-worker");
    ensure!(
        address.ip().is_loopback() || (admin.len() >= 24 && worker.len() >= 24),
        "set non-default OMNI_ADMIN_KEY and OMNI_WORKER_TOKEN (24+ characters)"
    );
    let app = App::new(&config("OMNI_DB", "omni.sqlite"), admin, worker)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    println!("OmniInfer listening at http://{address}");
    axum::serve(listener, app.router(&config("OMNI_WEB", "web/dist")))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
