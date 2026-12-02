//! Two-stage idle monitor:
//! - Stage 1 (`idle_unload_secs`): unloads heavy ORT sessions (RoBERTa/T2S/VITS), dropping RAM to <15 MB.
//! - Stage 2 (`idle_exit_secs`): triggers graceful process shutdown, releasing 100% RAM.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::sync::Notify;
use tracing::info;

use crate::inference::InferenceBackend;

pub struct IdleController {
    last_activity_epoch: AtomicU64,
    active_requests: AtomicUsize,
    unloaded_since_activity: AtomicBool,
    shutdown_notify: Notify,
}

impl IdleController {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            last_activity_epoch: AtomicU64::new(now_secs()),
            active_requests: AtomicUsize::new(0),
            unloaded_since_activity: AtomicBool::new(false),
            shutdown_notify: Notify::new(),
        })
    }

    pub fn touch(&self) {
        self.last_activity_epoch.store(now_secs(), Ordering::Relaxed);
        self.unloaded_since_activity.store(false, Ordering::Relaxed);
    }

    pub fn begin_active(&self) {
        self.touch();
        self.active_requests.fetch_add(1, Ordering::AcqRel);
    }

    pub fn end_active(&self) {
        self.active_requests.fetch_sub(1, Ordering::AcqRel);
        self.touch();
    }

    pub fn idle_seconds(&self) -> u64 {
        if self.active_requests.load(Ordering::Acquire) > 0 {
            return 0;
        }
        now_secs().saturating_sub(self.last_activity_epoch.load(Ordering::Relaxed))
    }

    pub fn trigger_shutdown(&self) {
        self.shutdown_notify.notify_waiters();
    }

    pub async fn wait_shutdown(&self) {
        self.shutdown_notify.notified().await;
    }

    pub fn spawn_monitor(
        self: &Arc<Self>,
        backend: Arc<dyn InferenceBackend>,
        idle_unload_secs: u64,
        idle_exit_secs: u64,
    ) {
        if idle_unload_secs == 0 && idle_exit_secs == 0 {
            return;
        }
        let ctrl = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(5));
            loop {
                ticker.tick().await;
                let idle = ctrl.idle_seconds();
                if idle_unload_secs > 0
                    && idle >= idle_unload_secs
                    && !ctrl.unloaded_since_activity.swap(true, Ordering::AcqRel)
                {
                    info!(
                        "daemon idle for {idle}s (>= {idle_unload_secs}s): running Stage-1 session unload"
                    );
                    let b = Arc::clone(&backend);
                    let _ = tokio::task::spawn_blocking(move || b.unload_idle()).await;
                }
                if idle_exit_secs > 0 && idle >= idle_exit_secs {
                    info!(
                        "daemon idle for {idle}s (>= {idle_exit_secs}s): triggering Stage-2 graceful exit"
                    );
                    ctrl.trigger_shutdown();
                    break;
                }
            }
        });
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
