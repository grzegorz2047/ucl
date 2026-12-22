#![cfg(feature = "t-core-host")]
use super::*;
use std::path::PathBuf;
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, GENERIC_WRITE};
use windows_sys::Win32::Storage::FileSystem::{
    CopyFile2, CopyFileExW, CopyFileW, CreateFileW, MoveFileExW, COPYFILE2_EXTENDED_PARAMETERS,
    CREATE_ALWAYS, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, OPEN_ALWAYS,
};

struct HookFixture {
    dir: PathBuf,
    vfs: vfs::Vfs,
}

impl HookFixture {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("ucl_vfs_hooks_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let game = dir.join("game");
        let data = dir.join("ucldata");
        let temp = data.join("temp");
        std::fs::create_dir_all(game.join("data")).unwrap();
        std::fs::create_dir_all(&temp).unwrap();
        std::fs::write(game.join("data").join("hello.txt"), b"original").unwrap();
        std::fs::write(game.join("data").join("gone.txt"), b"bye").unwrap();
        let mounts = vec![
            ("G:".to_string(), game.to_string_lossy().to_string()),
            ("T:".to_string(), temp.to_string_lossy().to_string()),
        ];
        let vfs = vfs::Vfs::new(&game, &data, mounts);
        Self { dir, vfs }
    }

    fn game(&self) -> PathBuf {
        self.dir.join("game")
    }

    fn temp(&self) -> PathBuf {
        self.dir.join("ucldata").join("temp")
    }

    fn read_vfs(&self, path: &str) -> Option<Vec<u8>> {
        let real = self.vfs.real_path_for_read(path)?;
        std::fs::read(real).ok()
    }
}

impl Drop for HookFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

unsafe extern "system" fn quota_limited_host(
    _: *const u16,
    available: *mut u64,
    total: *mut u64,
    free: *mut u64,
) -> i32 {
    available.write(123);
    total.write(1024);
    free.write(2048); // Volume-wide free can exceed a caller's total.
    SetLastError(9123);
    1
}

#[test]
fn pls_disk_space_caps_auto_and_oversized_quotas_to_host_capacity() {
    let fixture = HookFixture::new("pls_host_limits");
    let root = fixture.temp();
    std::fs::write(root.join("existing.bin"), [0; 256]).unwrap();
    let path = wide(&root.to_string_lossy());
    for (mb, expected_quota) in [(0, 4096 << 20), (u64::MAX, u64::MAX)] {
        let config = crate::config::Config {
            pls_mb: mb,
            ..Default::default()
        };
        let quota = config.pls_quota_bytes();
        assert_eq!(quota, expected_quota);
        let (mut available, mut total, mut free) = (0, 0, 0);
        let ok = unsafe {
            pls_disk_free_ex(
                quota_limited_host,
                path.as_ptr(),
                &root,
                quota,
                [&mut available, &mut total, &mut free],
            )
        };
        let err = unsafe { GetLastError() };
        assert_eq!(ok, 1);
        assert_eq!(err, 9123);
        assert_eq!((available, total, free), (123, 1024, 2048));
    }
}

#[test]
fn create_always_reports_existing_game_file() {
    let f = HookFixture::new("create_always");
    let overwrite = |path| {
        let decision = f.vfs.open_decision_staged(path, GENERIC_WRITE, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL);
        let handle = apply_open_decision(
            &f.vfs,
            decision,
            CREATE_ALWAYS,
            || panic!("game paths must go through the overlay"),
            |p, disposition| unsafe {
                CreateFileW(
                    p,
                    GENERIC_WRITE,
                    0,
                    std::ptr::null(),
                    disposition,
                    FILE_ATTRIBUTE_NORMAL,
                    std::ptr::null_mut(),
                )
            },
        );
        let error = unsafe { GetLastError() };
        assert_ne!(handle, INVALID_HANDLE_VALUE, "CreateFileW({path}) failed with {error}");
        assert_ne!(unsafe { CloseHandle(handle) }, 0);
        error
    };

    let existing = r"G:\data\hello.txt";
    assert_eq!(overwrite(existing), vfs::ERROR_ALREADY_EXISTS, "first write to an existing game file");
    assert_eq!(overwrite(existing), vfs::ERROR_ALREADY_EXISTS, "next write to its overlay file");
    assert_eq!(f.read_vfs(existing).as_deref(), Some(&b""[..]));
    assert_eq!(std::fs::read(f.game().join("data/hello.txt")).unwrap(), b"original");

    assert_eq!(overwrite(r"G:\data\new.txt"), 0);
    let decision = f.vfs.open_decision_staged(r"G:\data\gone.txt", GENERIC_WRITE, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL);
    let handle = apply_open_decision(
        &f.vfs,
        decision,
        CREATE_ALWAYS,
        || panic!("expected overlay redirection"),
        |_, _| {
            unsafe { SetLastError(vfs::ERROR_ACCESS_DENIED) };
            INVALID_HANDLE_VALUE
        },
    );
    let error = unsafe { GetLastError() };
    assert_eq!(handle, INVALID_HANDLE_VALUE);
    assert_eq!(error, vfs::ERROR_ACCESS_DENIED);

    f.vfs.delete_file(r"data\gone.txt").unwrap();
    assert_eq!(overwrite(r"G:\data\gone.txt"), 0, "creating a whited-out file");
}

#[test]
fn failed_create_file_preserves_whiteout_and_last_error() {
    let f = HookFixture::new("failed_create_whiteout");
    f.vfs.delete_file(r"data\gone.txt").unwrap();
    assert!(f.vfs.is_whiteout(r"data\gone.txt"));

    let writes_before = f.vfs.redirected_writes();

    // A failed CreateFile* against a whited-out game file must not clear its whiteout
    // or resurrect the deleted original file.
    for disp in [CREATE_NEW, CREATE_ALWAYS, OPEN_ALWAYS] {
        let staged = f.vfs.open_decision_staged(r"G:\data\gone.txt", GENERIC_WRITE, disp, FILE_ATTRIBUTE_NORMAL);
        let handle = apply_open_decision(
            &f.vfs,
            staged,
            disp,
            || panic!("expected overlay redirection"),
            |_, _| {
                unsafe { SetLastError(vfs::ERROR_ACCESS_DENIED) };
                INVALID_HANDLE_VALUE
            },
        );
        assert_eq!(handle, INVALID_HANDLE_VALUE);
        assert_eq!(unsafe { GetLastError() }, vfs::ERROR_ACCESS_DENIED);
        assert!(f.vfs.is_whiteout(r"data\gone.txt"), "whiteout must remain after failed open (disp={disp})");
        assert_eq!(f.read_vfs(r"G:\data\gone.txt"), None, "deleted original must not resurrect (disp={disp})");
    }
    assert_eq!(f.vfs.redirected_writes(), writes_before);

    // Once CreateFileW actually succeeds, the whiteout clears and Win32 last-error is preserved.
    let staged = f.vfs.open_decision_staged(r"G:\data\gone.txt", GENERIC_WRITE, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL);
    let handle = apply_open_decision(
        &f.vfs,
        staged,
        CREATE_ALWAYS,
        || panic!("expected overlay redirection"),
        |p, d| unsafe {
            CreateFileW(p, GENERIC_WRITE, 0, std::ptr::null(), d, FILE_ATTRIBUTE_NORMAL, std::ptr::null_mut())
        },
    );
    let err = unsafe { GetLastError() };
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    assert_eq!(err, 0);
    assert_ne!(unsafe { CloseHandle(handle) }, 0);
    assert!(!f.vfs.is_whiteout(r"data\gone.txt"));
    assert_eq!(f.read_vfs(r"G:\data\gone.txt").as_deref(), Some(&b""[..]));

    // Re-opening the overlay file with OPEN_ALWAYS must preserve ERROR_ALREADY_EXISTS across commit_write.
    let staged = f.vfs.open_decision_staged(r"G:\data\gone.txt", GENERIC_WRITE, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL);
    let handle = apply_open_decision(
        &f.vfs,
        staged,
        OPEN_ALWAYS,
        || panic!("expected overlay redirection"),
        |p, d| unsafe {
            CreateFileW(p, GENERIC_WRITE, 0, std::ptr::null(), d, FILE_ATTRIBUTE_NORMAL, std::ptr::null_mut())
        },
    );
    let err = unsafe { GetLastError() };
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    assert_eq!(err, vfs::ERROR_ALREADY_EXISTS);
    assert_ne!(unsafe { CloseHandle(handle) }, 0);
}

fn real_move(s: *const u16, d: *const u16, f: u32) -> i32 {
    // SAFETY: callers pass valid NUL-terminated UTF-16 paths to Win32 MoveFileExW.
    unsafe { MoveFileExW(s, d, f) }
}

fn real_copy(s: *const u16, d: *const u16, fail: i32) -> i32 {
    // SAFETY: callers pass valid NUL-terminated UTF-16 paths to Win32 CopyFileW.
    unsafe { CopyFileW(s, d, fail) }
}

fn real_copy_ex(s: *const u16, d: *const u16, p: *const c_void, dt: *const c_void, c: *mut i32, f: u32) -> i32 {
    // SAFETY: callers pass valid NUL-terminated UTF-16 paths and null callbacks to Win32 CopyFileExW.
    unsafe { CopyFileExW(s, d, std::mem::transmute(p), dt, c, f) }
}

fn real_copy_2(s: *const u16, d: *const u16, params: *const c_void) -> i32 {
    // SAFETY: callers pass valid NUL-terminated UTF-16 paths and optional COPYFILE2_EXTENDED_PARAMETERS.
    unsafe { CopyFile2(s, d, params as *const COPYFILE2_EXTENDED_PARAMETERS) }
}

#[test]
fn move_case_only_and_self_rename_preserve_file() {
    let f = HookFixture::new("case_move");
    let v = &f.vfs;

    // Case-only rename on an un-overlaid game file must NOT delete or whiteout it.
    let ok = unsafe { move_file_vfs(v, "G:\\data\\hello.txt", "G:\\data\\HELLO.TXT", 0, real_move) };
    assert_eq!(ok, 1);
    assert!(!v.is_whiteout("data\\hello.txt"));
    assert!(!v.is_whiteout("data\\HELLO.TXT"));
    assert_eq!(f.read_vfs("G:\\data\\HELLO.TXT"), Some(b"original".to_vec()));
    assert_eq!(f.read_vfs("G:\\data\\hello.txt"), Some(b"original".to_vec()));
    assert_eq!(std::fs::read(f.game().join("data").join("hello.txt")).unwrap(), b"original");

    // Case-only rename on an already-overlaid file preserves modified overlay content.
    let ov = v.overlay_path("data\\HELLO.TXT");
    std::fs::write(&ov, b"modified").unwrap();
    let ok = unsafe { move_file_vfs(v, "G:\\data\\HELLO.TXT", "G:\\data\\Hello.txt", 0, real_move) };
    assert_eq!(ok, 1);
    assert!(!v.is_whiteout("data\\Hello.txt"));
    assert_eq!(f.read_vfs("G:\\data\\Hello.txt"), Some(b"modified".to_vec()));
    let ov_names: Vec<String> = std::fs::read_dir(v.overlay_path("data"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    if crate::util::under_wine() {
        // Wine's MoveFileExW succeeds on a case-only rename but keeps the old name
        assert_eq!(ov_names.len(), 1);
        assert!(ov_names[0].eq_ignore_ascii_case("Hello.txt"), "{ov_names:?}");
    } else {
        assert_eq!(ov_names, vec!["Hello.txt".to_string()]);
    }

    // Exact self-rename is a safe no-op.
    let ok = unsafe { move_file_vfs(v, "G:\\data\\gone.txt", "G:\\data\\gone.txt", 0, real_move) };
    assert_eq!(ok, 1);
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"bye".to_vec()));

    // Case-only rename of a nonexistent file fails with ERROR_FILE_NOT_FOUND.
    let ok = unsafe { move_file_vfs(v, "G:\\data\\missing.txt", "G:\\data\\MISSING.TXT", 0, real_move) };
    assert_eq!(ok, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_FILE_NOT_FOUND);
}

#[test]
fn move_enforces_replace_existing_and_overwrites_cleanly() {
    let f = HookFixture::new("move_replace");
    let v = &f.vfs;
    std::fs::write(f.temp().join("ext.txt"), b"from-ext").unwrap();

    // Moving onto an existing un-overlaid game file without MOVEFILE_REPLACE_EXISTING fails.
    let ok = unsafe { move_file_vfs(v, "G:\\data\\hello.txt", "G:\\data\\gone.txt", 0, real_move) };
    assert_eq!(ok, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_ALREADY_EXISTS);
    assert_eq!(f.read_vfs("G:\\data\\hello.txt"), Some(b"original".to_vec()));
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"bye".to_vec()));

    // Moving external file onto un-overlaid game file without MOVEFILE_REPLACE_EXISTING fails.
    let ok = unsafe { move_file_vfs(v, "T:\\ext.txt", "G:\\data\\hello.txt", 0, real_move) };
    assert_eq!(ok, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_ALREADY_EXISTS);
    assert_eq!(std::fs::read(f.temp().join("ext.txt")).unwrap(), b"from-ext");
    assert_eq!(f.read_vfs("G:\\data\\hello.txt"), Some(b"original".to_vec()));

    // Moving game file onto existing external file without MOVEFILE_REPLACE_EXISTING fails.
    let ok = unsafe { move_file_vfs(v, "G:\\data\\hello.txt", "T:\\ext.txt", 0, real_move) };
    assert_eq!(ok, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_ALREADY_EXISTS);
    assert_eq!(std::fs::read(f.temp().join("ext.txt")).unwrap(), b"from-ext");

    // With MOVEFILE_REPLACE_EXISTING, game->game overwrite succeeds and preserves source content.
    let ok = unsafe { move_file_vfs(v, "G:\\data\\hello.txt", "G:\\data\\gone.txt", MOVEFILE_REPLACE_EXISTING, real_move) };
    assert_eq!(ok, 1);
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"original".to_vec()));
    assert_eq!(f.read_vfs("G:\\data\\hello.txt"), None);
    assert_eq!(std::fs::read(f.game().join("data").join("gone.txt")).unwrap(), b"bye");

    // With MOVEFILE_REPLACE_EXISTING, external->game overwrite succeeds and reads back intact.
    let ok = unsafe { move_file_vfs(v, "T:\\ext.txt", "G:\\data\\gone.txt", MOVEFILE_REPLACE_EXISTING, real_move) };
    assert_eq!(ok, 1);
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"from-ext".to_vec()));
    assert!(!f.temp().join("ext.txt").exists());
}

#[test]
fn move_with_locked_overlay_source_preserves_destination() {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION;
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};

    let f = HookFixture::new("locked_move");
    let v = &f.vfs;
    let source = r"G:\data\hello.txt";
    let destination = r"G:\data\gone.txt";
    let overlay_source = v.prepare_write(r"data\hello.txt", false).unwrap();
    let overlay_destination = v.prepare_write(r"data\gone.txt", false).unwrap();
    std::fs::write(&overlay_source, b"overlay source").unwrap();
    std::fs::write(overlay_destination, b"old destination").unwrap();

    let held = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .open(overlay_source)
        .unwrap();
    let result = unsafe { move_file_vfs(v, source, destination, MOVEFILE_REPLACE_EXISTING, real_move) };
    let error = unsafe { GetLastError() };
    assert_eq!(result, 0, "the open source does not share delete access");
    assert_eq!(f.read_vfs(destination).as_deref(), Some(&b"old destination"[..]));
    assert_eq!(f.read_vfs(source).as_deref(), Some(&b"overlay source"[..]));
    assert_eq!(error, ERROR_SHARING_VIOLATION);

    drop(held);
    let result = unsafe { move_file_vfs(v, source, destination, MOVEFILE_REPLACE_EXISTING, real_move) };
    assert_ne!(result, 0, "move should succeed after the source handle closes");
    assert_eq!(f.read_vfs(destination).as_deref(), Some(&b"overlay source"[..]));
    assert_eq!(f.read_vfs(source), None, "the original stays hidden after the move");
    assert_eq!(std::fs::read(f.game().join("data/hello.txt")).unwrap(), b"original");
    assert_eq!(std::fs::read(f.game().join("data/gone.txt")).unwrap(), b"bye");
}

#[test]
fn locked_overlay_move_to_temp_preserves_destination() {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};

    let f = HookFixture::new("locked_move_temp");
    let source = r"G:\data\hello.txt";
    let destination = r"T:\destination.txt";
    let overlay_source = f.vfs.prepare_write(r"data\hello.txt", false).unwrap();
    std::fs::write(&overlay_source, b"overlay source").unwrap();
    std::fs::write(f.temp().join("destination.txt"), b"old destination").unwrap();
    let held = std::fs::OpenOptions::new().read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE).open(&overlay_source).unwrap();

    let result = unsafe { move_file_vfs(&f.vfs, source, destination, MOVEFILE_REPLACE_EXISTING, real_move) };
    assert_eq!(result, 0);
    assert_eq!(std::fs::read(f.temp().join("destination.txt")).unwrap(), b"old destination");
    assert_eq!(f.read_vfs(source).as_deref(), Some(&b"overlay source"[..]));
    drop(held);
    assert_ne!(unsafe { move_file_vfs(&f.vfs, source, destination, MOVEFILE_REPLACE_EXISTING, real_move) }, 0);
    assert_eq!(std::fs::read(f.temp().join("destination.txt")).unwrap(), b"overlay source");
    assert_eq!(f.read_vfs(source), None);
    assert_eq!(std::fs::read(f.game().join("data/hello.txt")).unwrap(), b"original");

    // A file that exists only in the overlay has no original to white out.
    let new_source = r"G:\data\new.txt";
    let new_overlay = f.vfs.prepare_write(r"data\new.txt", false).unwrap();
    std::fs::write(new_overlay, b"new file").unwrap();
    assert_ne!(unsafe { move_file_vfs(&f.vfs, new_source, r"T:\new.txt", 0, real_move) }, 0);
    assert_eq!(std::fs::read(f.temp().join("new.txt")).unwrap(), b"new file");
    assert_eq!(f.read_vfs(new_source), None);
}

#[test]
fn copy_enforces_fail_if_exists_and_overwrites_cleanly() {
    let f = HookFixture::new("copy_flags");
    let v = &f.vfs;

    // CopyFileW with bFailIfExists=TRUE onto un-overlaid original fails with ERROR_FILE_EXISTS.
    let ok = unsafe { copy_file_w_vfs(v, "G:\\data\\hello.txt", "G:\\data\\gone.txt", 1, real_copy) };
    assert_eq!(ok, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_FILE_EXISTS);
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"bye".to_vec()));

    // CopyFileExW with COPY_FILE_FAIL_IF_EXISTS onto un-overlaid original fails with ERROR_FILE_EXISTS.
    let ok = unsafe {
        copy_file_ex_w_vfs(
            v,
            "G:\\data\\hello.txt",
            "G:\\data\\gone.txt",
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            COPY_FILE_FAIL_IF_EXISTS,
            real_copy_ex,
        )
    };
    assert_eq!(ok, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_FILE_EXISTS);
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"bye".to_vec()));

    // CopyFile2 with COPY_FILE_FAIL_IF_EXISTS onto un-overlaid original returns HRESULT(ERROR_FILE_EXISTS).
    let params = COPYFILE2_EXTENDED_PARAMETERS {
        dwSize: std::mem::size_of::<COPYFILE2_EXTENDED_PARAMETERS>() as u32,
        dwCopyFlags: COPY_FILE_FAIL_IF_EXISTS,
        pfCancel: std::ptr::null_mut(),
        pProgressRoutine: None,
        pvCallbackContext: std::ptr::null_mut(),
    };
    let hr = unsafe {
        copy_file_2_vfs(
            v,
            "G:\\data\\hello.txt",
            "G:\\data\\gone.txt",
            &params as *const _ as *const c_void,
            real_copy_2,
        )
    };
    assert_eq!(hr, crate::util::hresult_from_win32(vfs::ERROR_FILE_EXISTS));
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"bye".to_vec()));

    // CopyFileW with bFailIfExists=FALSE overwrites cleanly and reads back intact.
    let ok = unsafe { copy_file_w_vfs(v, "G:\\data\\hello.txt", "G:\\data\\gone.txt", 0, real_copy) };
    assert_eq!(ok, 1);
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"original".to_vec()));
    assert_eq!(std::fs::read(f.game().join("data").join("gone.txt")).unwrap(), b"bye");

    // Deleting gone.txt makes bFailIfExists=TRUE succeed and clear the whiteout.
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));
    assert!(v.is_whiteout("data\\gone.txt"));
    let ok = unsafe { copy_file_w_vfs(v, "G:\\data\\hello.txt", "G:\\data\\gone.txt", 1, real_copy) };
    assert_eq!(ok, 1);
    assert!(!v.is_whiteout("data\\gone.txt"));
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), Some(b"original".to_vec()));
}

#[test]
fn failed_copy_and_move_do_not_resurrect_whiteouts() {
    let f = HookFixture::new("no_resurrect");
    let v = &f.vfs;
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));
    assert!(v.is_whiteout("data\\gone.txt"));

    // Failed CopyFileW (game missing src and external missing src) must keep whiteout.
    assert_eq!(unsafe { copy_file_w_vfs(v, "G:\\data\\missing.txt", "G:\\data\\gone.txt", 0, real_copy) }, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_FILE_NOT_FOUND);
    assert!(v.is_whiteout("data\\gone.txt"));
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), None);

    assert_eq!(unsafe { copy_file_w_vfs(v, "T:\\missing.txt", "G:\\data\\gone.txt", 0, real_copy) }, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_FILE_NOT_FOUND);
    assert!(v.is_whiteout("data\\gone.txt"));
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), None);

    // Failed CopyFileExW and CopyFile2 must keep whiteout.
    assert_eq!(
        unsafe {
            copy_file_ex_w_vfs(
                v,
                "T:\\missing.txt",
                "G:\\data\\gone.txt",
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                real_copy_ex,
            )
        },
        0
    );
    assert!(v.is_whiteout("data\\gone.txt"));

    let hr = unsafe { copy_file_2_vfs(v, "T:\\missing.txt", "G:\\data\\gone.txt", std::ptr::null(), real_copy_2) };
    assert!(hr < 0);
    assert!(v.is_whiteout("data\\gone.txt"));

    // Failed MoveFileExW (both external and game missing src) must keep whiteout.
    assert_eq!(unsafe { move_file_vfs(v, "T:\\missing.txt", "G:\\data\\gone.txt", MOVEFILE_REPLACE_EXISTING, real_move) }, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_FILE_NOT_FOUND);
    assert!(v.is_whiteout("data\\gone.txt"));

    assert_eq!(unsafe { move_file_vfs(v, "G:\\data\\missing.txt", "G:\\data\\gone.txt", MOVEFILE_REPLACE_EXISTING, real_move) }, 0);
    assert_eq!(unsafe { GetLastError() }, vfs::ERROR_FILE_NOT_FOUND);
    assert!(v.is_whiteout("data\\gone.txt"));
    assert_eq!(f.read_vfs("G:\\data\\gone.txt"), None);
}

#[test]
fn replace_file_rejects_missing_or_whited_out_targets() {
    let f = HookFixture::new("replace_check");
    let v = &f.vfs;
    std::fs::write(f.temp().join("ext.txt"), b"replacement").unwrap();

    assert_eq!(validate_replace_targets(v, "G:\\data\\missing.txt", "G:\\data\\hello.txt"), Err(vfs::ERROR_FILE_NOT_FOUND));
    assert_eq!(validate_replace_targets(v, "G:\\data\\hello.txt", "G:\\data\\missing.txt"), Err(vfs::ERROR_FILE_NOT_FOUND));

    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));
    assert_eq!(validate_replace_targets(v, "G:\\data\\gone.txt", "T:\\ext.txt"), Err(vfs::ERROR_FILE_NOT_FOUND));
    assert_eq!(validate_replace_targets(v, "G:\\data\\hello.txt", "T:\\ext.txt"), Ok(()));
}

fn real_collect(pattern: &str) -> Vec<WIN32_FIND_DATAW> {
    use windows_sys::Win32::Storage::FileSystem::{FindClose, FindFirstFileExW, FindNextFileW};
    let mut out = Vec::new();
    // SAFETY: zeroed WIN32_FIND_DATAW and NUL-terminated UTF-16 pattern passed to Win32 FindFirstFileExW/FindNextFileW/FindClose.
    unsafe {
        let mut d: WIN32_FIND_DATAW = std::mem::zeroed();
        let h = FindFirstFileExW(wide(pattern).as_ptr(), 0, &mut d as *mut _ as *mut c_void, 0, std::ptr::null(), 0);
        if h == INVALID_HANDLE_VALUE {
            return out;
        }
        loop {
            out.push(d);
            if FindNextFileW(h, &mut d) == 0 {
                break;
            }
        }
        FindClose(h);
    }
    out
}

#[test]
fn find_first_on_whited_out_and_recreated_directory() {
    let f = HookFixture::new("find_dir");
    let v = &f.vfs;

    let mut before: Vec<String> = collect_game_entries(v, "data\\*", real_collect)
        .unwrap()
        .iter()
        .map(name_of)
        .collect();
    before.sort();
    assert_eq!(before, vec![".", "..", "gone.txt", "hello.txt"]);

    assert_eq!(v.remove_dir("data"), Err(vfs::ERROR_DIR_NOT_EMPTY));
    assert_eq!(v.delete_file("data\\hello.txt"), Ok(()));
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));

    // Removing `data` must make wildcard listing fail with ERROR_PATH_NOT_FOUND (no "." / "..").
    assert_eq!(v.remove_dir("data"), Ok(()));
    assert_eq!(collect_game_entries(v, "data\\*", real_collect).err(), Some(vfs::ERROR_PATH_NOT_FOUND));
    assert_eq!(collect_game_entries(v, "data\\hello.txt", real_collect).err(), Some(vfs::ERROR_PATH_NOT_FOUND));
    assert_eq!(collect_game_entries(v, "data", real_collect).err(), Some(vfs::ERROR_FILE_NOT_FOUND));

    // Recreating `data` makes it listable again as an empty directory (only "." and "..").
    assert_eq!(v.create_dir("data"), Ok(()));
    let mut after: Vec<String> = collect_game_entries(v, "data\\*", real_collect)
        .unwrap()
        .iter()
        .map(name_of)
        .collect();
    after.sort();
    assert_eq!(after, vec![".", ".."]);
}

#[test]
fn find_first_on_mount_root_matches_native_drive_root() {
    use windows_sys::Win32::Storage::FileSystem::{FindClose, FindFirstFileExW};

    let f = HookFixture::new("find_root");
    let v = &f.vfs;

    let host_root = format!("{}\\", &f.dir.to_string_lossy()[..2]);
    // SAFETY: zeroed WIN32_FIND_DATAW and NUL-terminated UTF-16 path passed to Win32 FindFirstFileExW.
    let native = unsafe {
        let mut d: WIN32_FIND_DATAW = std::mem::zeroed();
        let h = FindFirstFileExW(wide(&host_root).as_ptr(), 0, &mut d as *mut _ as *mut c_void, 0, std::ptr::null(), 0);
        let error = GetLastError();
        if h != INVALID_HANDLE_VALUE {
            FindClose(h);
        }
        (h == INVALID_HANDLE_VALUE).then_some(error)
    };
    assert_eq!(native, Some(vfs::ERROR_FILE_NOT_FOUND), "native FindFirstFileExW({host_root})");

    let Target::Game { rel } = v.classify("G:\\") else { panic!("G:\\ must classify as a game path") };
    assert_eq!(collect_game_entries(v, &rel, real_collect).err(), native);

    let root: Vec<String> = collect_game_entries(v, "*", real_collect).unwrap().iter().map(name_of).collect();
    assert!(root.iter().any(|n| n == "data"), "{root:?}");
}

#[test]
fn without_vfs_bypasses_nested_and_restores_guard() {
    assert!(!IN_HOOK.with(Cell::get));
    let out = without_vfs(|| {
        assert!(IN_HOOK.with(Cell::get), "outer without_vfs must activate IN_HOOK");
        assert!(Guard::enter().is_none(), "VFS hooks must observe re-entrancy bypass inside without_vfs");
        without_vfs(|| {
            assert!(IN_HOOK.with(Cell::get), "nested without_vfs must keep IN_HOOK active");
            42
        })
    });
    assert_eq!(out, 42);
    assert!(!IN_HOOK.with(Cell::get), "IN_HOOK must clear once outermost without_vfs returns");
    assert!(Guard::enter().is_some(), "VFS hooks must resume after without_vfs");
}

#[test]
fn kernelx_close_handle_closes_tracked_find_handles_and_forwards_normal_handles() {
    use windows_sys::Win32::Foundation::GENERIC_READ;
    use windows_sys::Win32::Storage::FileSystem::{FindFirstFileW, OPEN_EXISTING};

    let f = HookFixture::new("close_find_handle");
    let pattern = wide(&format!("{}\\*", f.temp().to_string_lossy()));
    let file_path = wide(&f.game().join("data").join("hello.txt").to_string_lossy());

    unsafe {
        // Real OS find handle tracked by the VFS hooks.
        let mut d: WIN32_FIND_DATAW = std::mem::zeroed();
        let find_h = FindFirstFileW(pattern.as_ptr(), &mut d);
        assert_ne!(find_h, INVALID_HANDLE_VALUE);
        track_os_find(find_h);
        assert_ne!(crate::hle::kernelx::CloseHandle(find_h), 0);
        assert!(close_if_find_handle(find_h).is_none(), "find handle must be untracked after CloseHandle");

        // Merged VFS find handle tracked in MERGED (must be freed, not passed to OS CloseHandle).
        let merged_h = Box::into_raw(Box::new(MergedFind { items: Vec::new(), pos: 0 })) as HANDLE;
        track_merged_find(merged_h);
        assert!(is_merged(merged_h));
        assert_ne!(crate::hle::kernelx::CloseHandle(merged_h), 0);
        assert!(!is_merged(merged_h));
        assert!(close_if_find_handle(merged_h).is_none());

        // Normal file handle must bypass find tracking and close cleanly via OS CloseHandle.
        let file_h = CreateFileW(file_path.as_ptr(), GENERIC_READ, 0, std::ptr::null(), OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, std::ptr::null_mut());
        assert_ne!(file_h, INVALID_HANDLE_VALUE);
        assert!(close_if_find_handle(file_h).is_none());
        assert_ne!(crate::hle::kernelx::CloseHandle(file_h), 0);
    }
}
