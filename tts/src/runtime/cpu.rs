//! CPU priority lowering so local TTS inference never lags the user's desktop apps.

use tracing::debug;

/// Lower the current worker thread's OS scheduling priority (best-effort).
pub fn set_current_thread_low_priority() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        unsafe {
            let ok = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            debug!("SetThreadPriority(BELOW_NORMAL) -> {ok}");
        }
    }

    #[cfg(unix)]
    {
        unsafe {
            let ret = libc::nice(10);
            debug!("nice(10) -> {ret}");
        }
    }
}
