//! Single-instance OS file lock, restricted `runtime.json` metadata, and silent detached daemon spawn.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{bail, Context, Result};
use fs2::FileExt;
use rand::Rng;
use serde::{Deserialize, Serialize};
#[cfg(windows)]
use tracing::warn;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeInfo {
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub url: String,
    pub mcp_url: String,
    pub token: String,
    pub backend: String,
    pub started_at: String,
}

/// Holds an exclusive OS lock on `<data_dir>/server.lock` for the lifetime of the server process.
pub struct InstanceLock {
    _file: File,
    runtime_path: PathBuf,
}

impl InstanceLock {
    pub fn acquire(data_dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(data_dir)
            .with_context(|| format!("failed to create data dir {}", data_dir.display()))?;
        let lock_path = data_dir.join("server.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("failed to open lock file {}", lock_path.display()))?;
        file.try_lock_exclusive().map_err(|_| {
            anyhow::anyhow!(
                "another umeko-local instance is already holding {}",
                lock_path.display()
            )
        })?;
        Ok(Self {
            _file: file,
            runtime_path: data_dir.join("runtime.json"),
        })
    }

    pub fn write_runtime_info(&self, info: &RuntimeInfo) -> Result<()> {
        let tmp = self.runtime_path.with_extension("json.tmp");
        let json = serde_json::to_string_pretty(info)?;
        std::fs::write(&tmp, json.as_bytes())?;
        restrict_file_permissions(&tmp);
        std::fs::rename(&tmp, &self.runtime_path)?;
        restrict_file_permissions(&self.runtime_path);
        Ok(())
    }
}

impl Drop for InstanceLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.runtime_path);
    }
}

pub fn read_runtime_info(data_dir: &Path) -> Option<RuntimeInfo> {
    let raw = std::fs::read_to_string(data_dir.join("runtime.json")).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn generate_local_token() -> String {
    let mut bytes = [0u8; 24];
    rand::thread_rng().fill(&mut bytes);
    hex::encode(bytes)
}

/// Restrict sensitive local files (`runtime.json`, token files) to the current OS user only.
pub fn restrict_file_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }

    #[cfg(windows)]
    {
        if let Ok(user) = std::env::var("USERNAME") {
            let status = Command::new("icacls.exe")
                .arg(path)
                .arg("/inheritance:r")
                .arg("/grant:r")
                .arg(format!("{user}:(F)"))
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            if let Err(e) = status {
                warn!("icacls permission hardening skipped for {}: {e}", path.display());
            }
        }
    }
}

/// Spawn `umeko-local serve ...` silently in the background (zero console window on Windows, detached on Unix).
///
/// Clears `HANDLE_FLAG_INHERIT` on parent stdio handles on Windows so callers using
/// `subprocess.check_output(["umeko-local", "ensure"])` never block waiting for EOF on inherited pipes.
pub fn spawn_detached_daemon(
    exe: &Path,
    args: &[String],
    log_dir: &Path,
) -> Result<u32> {
    std::fs::create_dir_all(log_dir)?;
    let log_path = log_dir.join("daemon.log");

    let mut full_args = args.to_vec();
    full_args.push("--log-file".to_string());
    full_args.push(log_path.display().to_string());

    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{
            SetHandleInformation, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE,
        };
        use windows_sys::Win32::System::Console::{
            GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
        };
        unsafe {
            for std_id in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
                let h = GetStdHandle(std_id);
                if !h.is_null() && h != INVALID_HANDLE_VALUE {
                    SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
                }
            }
        }
    }

    let mut cmd = Command::new(exe);
    cmd.args(&full_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS (0x00000008) | CREATE_NO_WINDOW (0x08000000) | CREATE_NEW_PROCESS_GROUP (0x00000200)
        const DETACHED_NO_WINDOW: u32 = 0x0000_0008 | 0x0800_0000 | 0x0000_0200;
        cmd.creation_flags(DETACHED_NO_WINDOW);
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    let child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn detached daemon {}", exe.display()))?;
    Ok(child.id())
}

/// Gracefully terminate a local daemon PID recorded in `runtime.json`.
pub fn stop_pid(pid: u32) -> Result<()> {
    #[cfg(windows)]
    {
        let status = Command::new("taskkill.exe")
            .args(["/PID", &pid.to_string(), "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        if !status.success() {
            bail!("taskkill failed for PID {pid}");
        }
        Ok(())
    }

    #[cfg(unix)]
    {
        let rc = unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        if rc != 0 {
            bail!("kill(SIGTERM) failed for PID {pid}");
        }
        Ok(())
    }
}
