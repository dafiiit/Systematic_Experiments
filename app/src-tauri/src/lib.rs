//! Desktop shell for Systematic Experiments.
//!
//! The UI is the same React app as the web version. Instead of HTTP it calls the
//! `sx_request` command, which forwards the request to a Python sidecar
//! (`python -m sx serve --stdio`) over stdin/stdout: one JSON line per request and
//! per response. No network port is opened.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

struct Sidecar {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
struct Backend(Mutex<Option<Sidecar>>);

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
}

fn sx_home() -> PathBuf {
    std::env::var_os("SX_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".sx"))
}

/// `~/.sx/config.json` is written by `sx init` / the first `sx.init()`: it records
/// the Python interpreter that has `sx` installed and the known workspaces.
fn global_config() -> Value {
    std::fs::read_to_string(sx_home().join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(Value::Null)
}

fn python_path(cfg: &Value) -> String {
    if let Ok(p) = std::env::var("SX_PYTHON") {
        return p;
    }
    if let Some(p) = cfg.get("python").and_then(Value::as_str) {
        if PathBuf::from(p).exists() {
            return p.to_string();
        }
    }
    "python3".to_string()
}

fn workspace(cfg: &Value) -> Option<String> {
    if let Ok(w) = std::env::var("SX_DIR") {
        return Some(w);
    }
    cfg.get("workspaces")
        .and_then(Value::as_array)
        .and_then(|ws| ws.iter().filter_map(Value::as_str).find(|w| PathBuf::from(w).exists()))
        .map(str::to_string)
}

fn spawn() -> Result<Sidecar, String> {
    let cfg = global_config();
    let python = python_path(&cfg);
    let mut cmd = Command::new(&python);
    cmd.args(["-m", "sx", "serve", "--stdio"]);
    match workspace(&cfg) {
        Some(ws) => {
            cmd.args(["--workspace", &ws]);
        }
        None => {
            cmd.current_dir(home());
        }
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("could not start the sx backend with '{python}': {e}. Install sx (pip install -e .) and run `sx init`, or set SX_PYTHON."))?;
    let stdin = child.stdin.take().ok_or("no stdin")?;
    let mut stdout = BufReader::new(child.stdout.take().ok_or("no stdout")?);
    let mut ready = String::new();
    stdout
        .read_line(&mut ready)
        .map_err(|e| format!("sx backend did not start: {e}"))?;
    if ready.trim().is_empty() {
        return Err(format!("sx backend exited immediately (python: {python}). Is sx installed in that environment?"));
    }
    Ok(Sidecar { child, stdin, stdout, next_id: 1 })
}

fn call(sc: &mut Sidecar, method: &str, path: &str, body: &Value) -> Result<Value, String> {
    let id = sc.next_id;
    sc.next_id += 1;
    let line = json!({ "id": id, "method": method, "path": path, "body": body }).to_string();
    sc.stdin
        .write_all(line.as_bytes())
        .and_then(|_| sc.stdin.write_all(b"\n"))
        .and_then(|_| sc.stdin.flush())
        .map_err(|e| format!("backend write failed: {e}"))?;
    loop {
        let mut resp = String::new();
        let n = sc.stdout.read_line(&mut resp).map_err(|e| format!("backend read failed: {e}"))?;
        if n == 0 {
            return Err("backend closed the connection".into());
        }
        let v: Value = serde_json::from_str(&resp).map_err(|e| format!("bad backend response: {e}"))?;
        if v.get("id").and_then(Value::as_u64) == Some(id) {
            return Ok(json!({ "status": v.get("status").cloned().unwrap_or(json!(500)), "data": v.get("data").cloned().unwrap_or(Value::Null) }));
        }
    }
}

#[tauri::command]
async fn sx_request(state: tauri::State<'_, Backend>, method: String, path: String, body: Option<Value>) -> Result<Value, String> {
    let body = body.unwrap_or(Value::Null);
    // The sidecar is a simple sequential pipe; requests are serialized here.
    let mut guard = state.0.lock().map_err(|_| "backend lock poisoned".to_string())?;
    for attempt in 0..2 {
        if guard.is_none() {
            *guard = Some(spawn()?);
        }
        match call(guard.as_mut().unwrap(), &method, &path, &body) {
            Ok(v) => return Ok(v),
            Err(e) if attempt == 0 => {
                eprintln!("sx backend error ({e}); restarting");
                *guard = None; // drop → kill, then respawn
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(Backend::default())
        .invoke_handler(tauri::generate_handler![sx_request])
        .run(tauri::generate_context!())
        .expect("error while running the Systematic Experiments app");
}
