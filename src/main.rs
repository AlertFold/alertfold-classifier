use std::{
    env,
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    time::Duration,
};

use alertfold_classifier::{Classifier, Error, router};
use tokio::{net::TcpListener, signal};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Error> {
    let listen = env::var("CLASSIFIER_LISTEN").unwrap_or_else(|_| "127.0.0.1:8090".into());
    match env::args().nth(1).as_deref() {
        None => {}
        Some("health") => return healthy(&listen),
        Some(other) => return Err(format!("unknown command: {other}. There is only health").into()),
    }

    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=warn"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let folder =
        PathBuf::from(env::var("CLASSIFIER_MODEL").unwrap_or_else(|_| "models/small".into()));
    let model_file = env::var("CLASSIFIER_MODEL_FILE").ok();
    let name = folder
        .file_name()
        .map_or("model".into(), |n| n.to_string_lossy().into_owned());

    let classifier = Classifier::load_with_model_file(&folder, model_file.as_deref())
        .map_err(|error| format!("can't read the model in {}: {error}", folder.display()))?;
    let listener = TcpListener::bind(&listen).await?;
    if let Some(manifest) = classifier.manifest() {
        tracing::info!(
            model = name,
            model_file = classifier.model_file(),
            kind_temperature = manifest.kind_temperature,
            dedup_threshold = manifest.dedup_threshold,
            issue_threshold = manifest.issue_threshold,
            address = %listener.local_addr()?,
            "ready"
        );
    } else {
        tracing::info!(
            model = name,
            model_file = classifier.model_file(),
            address = %listener.local_addr()?,
            "ready"
        );
    }
    axum::serve(listener, router(classifier, &name))
        .with_graceful_shutdown(stopped())
        .await?;
    Ok(())
}

/// `alertfold-classifier health`, for Docker: the image has no shell and no curl.
fn healthy(listen: &str) -> Result<(), Error> {
    const LONGEST: Duration = Duration::from_secs(2);
    let mut address: SocketAddr = listen.parse()?;
    if address.ip().is_unspecified() {
        address.set_ip(if address.is_ipv4() {
            std::net::Ipv4Addr::LOCALHOST.into()
        } else {
            std::net::Ipv6Addr::LOCALHOST.into()
        });
    }
    let mut stream = TcpStream::connect_timeout(&address, LONGEST)?;
    stream.set_read_timeout(Some(LONGEST))?;
    stream.write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
    let mut answer = String::new();
    stream.read_to_string(&mut answer)?;
    if answer.starts_with("HTTP/1.1 200") {
        Ok(())
    } else {
        Err("the service isn't well".into())
    }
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
