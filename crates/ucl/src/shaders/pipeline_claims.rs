//! Claims on a pipeline between processes, and the permits of running builds.
use super::*;

pub(super) enum ClaimAcquire {
    Acquired(Claim),
    HeldElsewhere,
    Unavailable(std::io::Error),
}

/// Exclusive cross-process ownership of one driver-cache build (`<blob>.claim`). The kernel
/// deletes the file when the handle closes, including after forced process termination.
pub(super) struct Claim {
    _file: std::fs::File,
}

pub(super) fn claim_path_for(blob: &Path) -> PathBuf {
    let mut name = blob.as_os_str().to_owned();
    name.push(".claim");
    PathBuf::from(name)
}

impl Claim {
    pub(super) fn acquire(blob: &Path) -> ClaimAcquire {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, GENERIC_READ, GENERIC_WRITE};
        use windows_sys::Win32::Storage::FileSystem::{DELETE, FILE_ATTRIBUTE_TEMPORARY, FILE_FLAG_DELETE_ON_CLOSE};

        let path = claim_path_for(blob);
        if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            if let Err(e) = std::fs::create_dir_all(dir) {
                return ClaimAcquire::Unavailable(e);
            }
        }
        // OPEN_ALWAYS adopts an unlocked orphan from the old create/delete protocol. DELETE is
        // required to apply FILE_FLAG_DELETE_ON_CLOSE to that existing file.
        let open = || {
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .access_mode(GENERIC_READ | GENERIC_WRITE | DELETE)
                .share_mode(0)
                .attributes(FILE_ATTRIBUTE_TEMPORARY)
                .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
                .open(&path)
        };
        for attempt in 0..4 {
            match open() {
                Ok(file) => return ClaimAcquire::Acquired(Claim { _file: file }),
                Err(e) if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION as i32) => return ClaimAcquire::HeldElsewhere,
                // A just-closed delete-on-close handle can leave a brief delete-pending window.
                Err(e) if e.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) && attempt < 3 => {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(e) => return ClaimAcquire::Unavailable(e),
            }
        }
        unreachable!("claim acquisition loop always returns")
    }
}

pub(super) struct RunningPermit<'a> {
    state: &'a (Mutex<usize>, std::sync::Condvar),
}

impl<'a> RunningPermit<'a> {
    pub(super) fn enter(state: &'a (Mutex<usize>, std::sync::Condvar), most: usize) -> Self {
        let mut running = state.0.lock().unwrap_or_else(|e| e.into_inner());
        while *running >= most {
            running = state.1.wait(running).unwrap_or_else(|e| e.into_inner());
        }
        *running += 1;
        Self { state }
    }
}

impl Drop for RunningPermit<'_> {
    fn drop(&mut self) {
        let mut running = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        *running = running.saturating_sub(1);
        self.state.1.notify_one();
    }
}
