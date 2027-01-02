//! Kokoro locale: download del modello, avvio del servizio Python e sintesi.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::api;

/// Cartella dei file Kokoro in %APPDATA%\\nokk\\kokoro\\.
pub fn kokoro_dir() -> PathBuf {
    let config = api::config_path();
    config
        .parent()
        .map(|parent| parent.join("kokoro"))
        .unwrap_or_else(|| PathBuf::from("kokoro"))
}

/// Vero se modello e voci sono presenti e non vuoti.
pub fn kokoro_ready(dir: &Path) -> bool {
    let model = dir.join("kokoro-v1.0.onnx");
    let voices = dir.join("voices-v1.0.bin");
    file_nonempty(&model) && file_nonempty(&voices)
}

fn file_nonempty(path: &Path) -> bool {
    fs::metadata(path).map(|meta| meta.is_file() && meta.len() > 0).unwrap_or(false)
}

/// URL del modello e delle voci (release pubblica).
const MODEL_URL: &str = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx";
const VOICES_URL: &str = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin";

/// Scarica modello e voci se mancano. Non sovrascrive file già presenti.
pub fn download_kokoro(dir: &Path, on_progress: &dyn Fn(u64, u64)) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|error| format!("Cartella non creabile: {error}"))?;
    let model = dir.join("kokoro-v1.0.onnx");
    let voices = dir.join("voices-v1.0.bin");
    let total = 326_000_000u64 + 28_000_000u64;
    let mut done = 0u64;
    if !file_nonempty(&model) {
        download_one(MODEL_URL, &model, &mut done, total, on_progress)?;
    } else {
        done += fs::metadata(&model).map(|m| m.len()).unwrap_or(0);
        on_progress(done, total);
    }
    if !file_nonempty(&voices) {
        download_one(VOICES_URL, &voices, &mut done, total, on_progress)?;
    } else {
        done += fs::metadata(&voices).map(|m| m.len()).unwrap_or(0);
        on_progress(done, total);
    }
    Ok(())
}

fn download_one(url: &str, target: &Path, done: &mut u64, total: u64, on_progress: &dyn Fn(u64, u64)) -> Result<(), String> {
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(600)))
        .build()
        .new_agent();
    let response = agent.get(url).call().map_err(|e| format!("Download non riuscito: {e}"))?;
    let status = response.status().as_u16();
    if status >= 400 {
        return Err(format!("Download non riuscito (HTTP {status})."));
    }
    let mut reader = response.into_body().into_reader();
    let mut file = fs::File::create(target).map_err(|e| format!("Salvataggio non riuscito: {e}"))?;
    use std::io::{Read, Write};
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => return Err(format!("Download non riuscito: {e}")),
        };
        file.write_all(&buffer[..read]).map_err(|e| format!("Salvataggio non riuscito: {e}"))?;
        *done += read as u64;
        on_progress(*done, total);
    }
    Ok(())
}

/// Porta del servizio Kokoro locale.
pub const KOKORO_PORT: u16 = 8020;

/// Indirizzo del servizio.
pub fn kokoro_url() -> String {
    format!("http://127.0.0.1:{}", KOKORO_PORT)
}

/// Vero se il servizio risponde.
pub fn kokoro_healthy() -> bool {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(800)))
        .build()
        .new_agent();
    let url = format!("{}/health", kokoro_url());
    matches!(agent.get(&url).call(), Ok(response) if response.status().as_u16() < 500)
}

/// Avvia il servizio Python se non è già attivo. Restituisce l'URL o un errore.
pub fn ensure_kokoro_server(dir: &Path) -> Result<String, String> {
    if kokoro_healthy() {
        return Ok(kokoro_url());
    }
    let Ok(exe) = std::env::current_exe() else {
        return Err("Eseguibile non trovato.".to_owned());
    };
    let Some(dock_dir) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) else {
        return Err("Cartella dock non trovata.".to_owned());
    };
    let voice_dir = dock_dir.join("voice");
    let script = voice_dir.join("kokoro_server.py");
    let python = voice_dir.join(".venv").join("Scripts").join("python.exe");
    if !script.is_file() || !python.is_file() {
        return Err("Servizio Kokoro non installato (python o script mancante).".to_owned());
    }
    let model = dir.join("kokoro-v1.0.onnx");
    let voices = dir.join("voices-v1.0.bin");
    if !kokoro_ready(dir) {
        return Err("Modello Kokoro mancante.".to_owned());
    }
    let mut command = std::process::Command::new(python);
    command
        .arg(&script)
        .arg(&model)
        .arg(&voices)
        .arg(KOKORO_PORT.to_string())
        .current_dir(&voice_dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    if command.spawn().is_err() {
        return Err("Avvio del servizio Kokoro non riuscito.".to_owned());
    }
    for _ in 0..120 {
        if kokoro_healthy() {
            return Ok(kokoro_url());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    Err("Servizio Kokoro non ha risposto.".to_owned())
}

/// Chiede al servizio di sintetizzare il testo; restituisce i byte WAV.
pub fn synthesize(text: &str, voice: &str, speed: f32) -> Result<Vec<u8>, String> {
    let url = format!("{}/tts", kokoro_url());
    let payload = serde_json::json!({
        "text": text,
        "voice": voice,
        "speed": speed,
    });
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(120)))
        .build()
        .new_agent();
    let body = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    let response = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "audio/wav")
        .header("User-Agent", "nokk-dock-rs/0.1")
        .send(body)
        .map_err(|e| format!("Kokoro non raggiungibile ({e})."))?;
    let status = response.status().as_u16();
    if status >= 400 {
        return Err(format!("Kokoro ha risposto {status}."));
    }
    let mut response = response;
    response
        .body_mut()
        .with_config()
        .limit(64 * 1024 * 1024)
        .read_to_vec()
        .map_err(|e| format!("Audio Kokoro non leggibile ({e})."))
}

/// Scrive una riga in %APPDATA%\\nokk\\tts.log.
pub fn append_tts_log(line: &str) {
    let config = api::config_path();
    let log_path = config
        .parent()
        .map(|parent| parent.join("tts.log"))
        .unwrap_or_else(|| PathBuf::from("tts.log"));
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let entry = format!("[{timestamp}] {line}\n");
    let _ = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .and_then(|mut file| std::io::Write::write_all(&mut file, entry.as_bytes()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kokoro_dir_is_next_to_config() {
        // Non crasha e restituisce un percorso con "kokoro".
        assert!(kokoro_dir().to_string_lossy().contains("kokoro"));
    }

    #[test]
    fn kokoro_not_ready_without_files() {
        let dir = std::env::temp_dir().join("nokk-kokoro-missing");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!kokoro_ready(&dir));
    }
}
