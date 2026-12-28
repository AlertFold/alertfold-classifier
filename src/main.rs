use std::{env, path::PathBuf};

use alertfold_classifier::{Classifier, Error, router};
use tokio::{net::TcpListener, signal};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Error> {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=warn"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let folder =
        PathBuf::from(env::var("CLASSIFIER_MODEL").unwrap_or_else(|_| "models/small".into()));
    let listen = env::var("CLASSIFIER_LISTEN").unwrap_or_else(|_| "127.0.0.1:8090".into());
    let name = folder
        .file_name()
        .map_or("model".into(), |n| n.to_string_lossy().into_owned());

    let classifier = Classifier::load(&folder)
        .map_err(|error| format!("can't read the model in {}: {error}", folder.display()))?;
    let listener = TcpListener::bind(&listen).await?;
    tracing::info!(model = name, address = %listener.local_addr()?, "ready");
    axum::serve(listener, router(classifier, &name))
        .with_graceful_shutdown(stopped())
        .await?;
    Ok(())
}

/// Ctrl+C, or the signal with which Docker stops a container.
async fn stopped() {
    #[cfg(unix)]
    if let Ok(mut terminate) = signal::unix::signal(signal::unix::SignalKind::terminate()) {
        tokio::select! {
            _ = signal::ctrl_c() => {}
            _ = terminate.recv() => {}
        }
        return;
    }
    let _ = signal::ctrl_c().await;
}
