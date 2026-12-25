use anyhow::ensure;
use omni_gateway::App;
use tracing_subscriber::{EnvFilter, fmt};

fn config(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.into())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            let _ = sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,tower_http=info"));
    fmt().with_env_filter(filter).compact().init();

    let bind = config("OMNI_BIND", "127.0.0.1:8080");
    let address: std::net::SocketAddr = bind.parse()?;
    let admin = config("OMNI_ADMIN_KEY", "local-admin").trim().to_owned();
    let worker = config("OMNI_WORKER_TOKEN", "local-worker")
        .trim()
        .to_owned();
    ensure!(
        address.ip().is_loopback() || (admin.len() >= 24 && worker.len() >= 24),
        "set non-default OMNI_ADMIN_KEY and OMNI_WORKER_TOKEN (24+ characters)"
    );
    let app = App::new(&config("OMNI_DB", "omni.sqlite"), admin, worker)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    tracing::info!(%address, "OmniInfer control plane listening");
    axum::serve(listener, app.clone().router(&config("OMNI_WEB", "web/dist")))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    let _ = app.flush_counters();
    Ok(())
}
