//! Model files (ggml format, from the whisper.cpp project): local list + download.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub struct CatalogEntry {
    pub name: &'static str,
    pub file: &'static str,
    pub approx_mb: u32,
    pub note: &'static str,
}

pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry { name: "large-v3-turbo (quantized q5_0)", file: "ggml-large-v3-turbo-q5_0.bin", approx_mb: 574, note: "best size/quality/speed balance" },
    CatalogEntry { name: "large-v3-turbo", file: "ggml-large-v3-turbo.bin", approx_mb: 1624, note: "fast, near large-v3 quality" },
    CatalogEntry { name: "large-v3 (quantized q5_0)", file: "ggml-large-v3-q5_0.bin", approx_mb: 1080, note: "most accurate, smaller file" },
    CatalogEntry { name: "large-v3", file: "ggml-large-v3.bin", approx_mb: 3095, note: "most accurate, slowest" },
    CatalogEntry { name: "medium", file: "ggml-medium.bin", approx_mb: 1533, note: "" },
    CatalogEntry { name: "small", file: "ggml-small.bin", approx_mb: 488, note: "quick tests" },
    CatalogEntry { name: "base", file: "ggml-base.bin", approx_mb: 148, note: "very fast, low accuracy" },
    CatalogEntry { name: "tiny", file: "ggml-tiny.bin", approx_mb: 78, note: "fastest, lowest accuracy" },
];

const BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/";

/// HTTP client. On Windows use the built-in SChannel TLS with the system certificate store
/// (works behind corporate proxies and needs no bundled crypto library).
fn make_agent() -> ureq::Agent {
    use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
    let mut builder = ureq::Agent::config_builder();
    if cfg!(windows) {
        let tls = TlsConfig::builder()
            .provider(TlsProvider::NativeTls)
            .root_certs(RootCerts::PlatformVerifier)
            .build();
        builder = builder.tls_config(tls);
    }
    ureq::Agent::new_with_config(builder.build())
}

/// `models` folder next to the executable (falls back to the current directory).
pub fn models_dir() -> PathBuf {
    let base = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("models")
}

pub fn list_local_models(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().map(|x| x.eq_ignore_ascii_case("bin")).unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

pub fn download(
    entry: &CatalogEntry,
    dir: &Path,
    cancel: &dyn Fn() -> bool,
    progress: &dyn Fn(f32, u64, u64),
) -> Result<PathBuf, String> {
    fs::create_dir_all(dir).map_err(|e| format!("Cannot create models folder: {e}"))?;
    let dest = dir.join(entry.file);
    let part = dir.join(format!("{}.part", entry.file));
    let url = format!("{BASE_URL}{}", entry.file);

    let mut resp = make_agent()
        .get(&url)
        .call()
        .map_err(|e| format!("Download failed: {e}"))?;
    let total = resp.body().content_length().unwrap_or(0);
    let mut reader = resp.body_mut().as_reader();

    let mut file = File::create(&part).map_err(|e| format!("Cannot write {}: {e}", part.display()))?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut done: u64 = 0;
    let mut last = std::time::Instant::now();
    loop {
        if cancel() {
            drop(file);
            let _ = fs::remove_file(&part);
            return Err("Download cancelled".into());
        }
        let n = reader.read(&mut buf).map_err(|e| format!("Download interrupted: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|e| format!("Disk write error: {e}"))?;
        done += n as u64;
        if last.elapsed().as_millis() > 150 {
            last = std::time::Instant::now();
            let p = if total > 0 { done as f32 / total as f32 } else { 0.0 };
            progress(p, done, total);
        }
    }
    file.flush().ok();
    drop(file);
    if total > 0 && done != total {
        let _ = fs::remove_file(&part);
        return Err("Download incomplete, please retry".into());
    }
    fs::rename(&part, &dest).map_err(|e| format!("Cannot finalise download: {e}"))?;
    progress(1.0, done, total);
    Ok(dest)
}
