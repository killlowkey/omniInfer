use anyhow::ensure;
use omni_gateway::{App, logging};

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
    let logs = logging::init_from_env()?;

    let bind = config("OMNI_BIND", "127.0.0.1:8080");
    let address: std::net::SocketAddr = bind.parse()?;
    let admin_user = config("OMNI_ADMIN_USER", "admin").trim().to_owned();
    let admin_password = config("OMNI_ADMIN_PASSWORD", "admin123").trim().to_owned();
    let worker = config("OMNI_WORKER_TOKEN", "local-worker")
        .trim()
        .to_owned();
    ensure!(
        address.ip().is_loopback() || (admin_password.len() >= 12 && worker.len() >= 24),
        "set non-default OMNI_ADMIN_PASSWORD (12+ chars) and OMNI_WORKER_TOKEN (24+ chars) on non-loopback bind"
    );
    let db_path = config("OMNI_DB", "omni.sqlite");
    let web_dir = config("OMNI_WEB", "web/dist");
    let app = App::new_with_logs(&db_path, admin_user, admin_password, worker, logs.clone())?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    tracing::info!(
        %address,
        db = %db_path,
        log_filter = %logs.current_filter(),
        log_format = %logs.format().as_str(),
        log_file = %logs
            .file_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "stdout-only".into()),
        "OmniInfer control plane listening"
    );
    axum::serve(listener, app.clone().router(&web_dir))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    tracing::info!("OmniInfer control plane shutting down");
    if let Err(e) = app.flush_counters() {
        tracing::warn!(error = %e, "failed to flush counters during shutdown");
    }
    Ok(())
}
