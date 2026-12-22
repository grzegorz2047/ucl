#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn era_root_relative_opens_use_the_package_drive() {
    let cwd = std::env::current_dir().unwrap();
    let mounts = vec![("G:".into(), cwd.to_string_lossy().into_owned())];
    let vfs = Vfs::new(&cwd, &std::env::temp_dir(), mounts);
    for path in [r"\data\sound.bank", "/data/sound.bank", r"\..\data\sound.bank"] {
        assert_eq!(vfs.classify_current_drive(path, true), Target::Game { rel: r"data\sound.bank".into() });
        assert_eq!(vfs.classify_current_drive(path, false), vfs.classify_with(path, full_path));
    }
    for path in [r"\\server\share", r"\\?\Volume{xyz}\data", r"\??\USB#device", r"\\.\pipe\test"] {
        assert_eq!(vfs.classify_current_drive(path, true), Target::Pass);
    }
}

struct Fixture {
    dir: PathBuf,
    vfs: Vfs,
}

impl Fixture {
    fn new(tag: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("ucl_vfs_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let game = dir.join("game");
        std::fs::create_dir_all(game.join("data")).unwrap();
        std::fs::write(game.join("data").join("hello.txt"), b"original").unwrap();
        std::fs::write(game.join("data").join("gone.txt"), b"bye").unwrap();
        let data = dir.join("ucldata");
        let mounts = vec![
            ("G:".to_string(), game.to_string_lossy().to_string()),
            ("GAME:".to_string(), game.to_string_lossy().to_string()),
            ("T:".to_string(), data.join("temp").to_string_lossy().to_string()),
        ];
        let vfs = Vfs::new(&game, &data, mounts);
        Fixture { dir, vfs }
    }
    fn game(&self) -> PathBuf {
        self.dir.join("game")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn era_persistent_directory_and_drive_share_one_partition() {
    let f = Fixture::new("era_pls");
    let data = f.dir.join("ucldata");
    let pls = data.join("pls");
    let temp = data.join("temp");
    let v = Vfs::new(&f.game(), &data, vec![
        ("T:".into(), temp.to_string_lossy().into_owned()),
        ("S:".into(), pls.to_string_lossy().into_owned()),
    ]);
    let translated = |path, era| match v.classify_current_drive(path, era) {
        Target::Translated(p) => PathBuf::from(p),
        other => panic!("unexpected target {other:?}"),
    };
    let partition = r"T:\PersistentLocalStorage\Partition0";
    assert_eq!(translated(partition, false), temp.join(r"PersistentLocalStorage\Partition0"));
    assert!(!pls.exists());
    // A single CreateDirectory must work, without creating its parent first.
    let dir = translated(partition, true);
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("RawPartition"), b"keep").unwrap();
    let file = translated(r"S:\Partition0\RawPartition", true);
    assert_eq!(std::fs::read(&file).unwrap(), b"keep");
    assert_eq!(v.pls_root_for(&file.to_string_lossy()), Some(pls.as_path()));
    assert_eq!(translated("t:/PERSISTENTlocalStorage/", true), pls);
    assert_eq!(translated(r"T:\PersistentLocalStorage\..\..\Partition0", true), dir);
    assert_eq!(translated(r"T:\PersistentLocalStorage2\save", true), temp.join(r"PersistentLocalStorage2\save"));
    assert_eq!(translated(r"T:\other", true), temp.join("other"));
    assert_eq!(translated(partition, false), temp.join(r"PersistentLocalStorage\Partition0"));
}

#[test]
fn explicit_persistent_directory_mount_wins_and_respects_the_package() {
    let f = Fixture::new("era_pls_override");
    let data = f.dir.join("ucldata");
    let custom = f.dir.join("custom");
    let mounted = |dir: &Path| Vfs::new(&f.game(), &data, vec![
        ("T:".into(), data.join("temp").to_string_lossy().into_owned()),
        (r"t:\PERSISTENTLocalStorage\".into(), dir.to_string_lossy().into_owned()),
    ]);
    let path = r"T:\PersistentLocalStorage\..\file";
    assert_eq!(mounted(&custom).classify_current_drive(path, true),
        Target::Translated(custom.join("file").to_string_lossy().into_owned()));
    assert!(custom.is_dir());
    let protected = f.game().join("readonly");
    assert_eq!(mounted(&protected).classify_current_drive(path, true), Target::Game { rel: r"readonly\file".into() });
    assert!(!protected.exists());
}

#[test]
fn mounts_and_classification() {
    let f = Fixture::new("cls");
    let v = &f.vfs;
    assert_eq!(v.classify("G:\\data\\hello.txt"), Target::Game { rel: "data\\hello.txt".into() });
    assert_eq!(v.classify("g:/data/hello.txt"), Target::Game { rel: "data\\hello.txt".into() });
    assert_eq!(v.classify("GAME:\\data\\hello.txt"), Target::Game { rel: "data\\hello.txt".into() });
    assert_eq!(v.classify("G:\\"), Target::Game { rel: String::new() });
    // device interfaces (XInput opens the controller by one) are never the title's files
    assert_eq!(v.classify("\\\\?\\hid#vid_045e&pid_0b12&ig_00#8&1a2b3c&0&0000#{ec87f1e3-c13b-4100-b5f7-8b84d54260cb}"), Target::Pass);
    assert_eq!(v.classify("\\??\\USB#VID_045E&PID_0B12#3033#{a5dcbf10-6530-11d2-901f-00c04fb951ed}"), Target::Pass);
    // "GAME:\x" absolutised by a runtime as if it were relative
    let mangled = format!("\\\\?\\{}\\GAME:\\data\\hello.txt", f.game().display());
    assert_eq!(v.classify(&mangled), Target::Game { rel: "data\\hello.txt".into() });
    assert_eq!(v.classify("C:\\somewhere\\G:\\data\\hello.txt"), Target::Game { rel: "data\\hello.txt".into() });
    let real = f.game().join("data").join("hello.txt");
    assert_eq!(v.classify(&real.to_string_lossy()), Target::Game { rel: "data\\hello.txt".into() });
    assert!(matches!(v.classify("T:\\scratch.bin"), Target::Translated(p) if p.ends_with("ucldata\\temp\\scratch.bin")));
    // a `..` stops at a mount's root, as at a drive's: no console path leaves its folder
    assert_eq!(v.classify("G:\\..\\data\\hello.txt"), Target::Game { rel: "data\\hello.txt".into() });
    assert_eq!(v.classify("G:\\data\\..\\..\\..\\save.dat"), Target::Game { rel: "save.dat".into() });
    assert_eq!(v.classify("GAME:\\.\\..\\data\\.\\hello.txt"), Target::Game { rel: "data\\hello.txt".into() });
    assert_eq!(v.classify("G:\\.."), Target::Game { rel: String::new() });
    assert!(matches!(v.classify("T:\\..\\..\\escape.bin"), Target::Translated(p) if p.ends_with("ucldata\\temp\\escape.bin")));
    assert_eq!(v.classify(&format!("{}\\GAME:\\..\\save.dat", f.game().display())), Target::Game { rel: "save.dat".into() });
    assert_eq!(v.classify("CONOUT$"), Target::Pass);
    assert_eq!(v.classify("\\\\.\\pipe\\x"), Target::Pass);
    assert_eq!(v.classify("C:\\Windows\\notepad.exe"), Target::Pass);
}

/// The console's "D:" mount on a PC whose game and UCL data are on its D: drive: paths
/// already inside those folders are the PC's, everything else on the drive is the console's.
#[test]
fn a_console_drive_mount_leaves_the_pcs_own_folders_on_that_drive() {
    let dir = std::env::temp_dir().join(format!("ucl_vfs_drive_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let game = dir.join("game");
    let data = dir.join("ucldata");
    std::fs::create_dir_all(game.join("data")).unwrap();
    let game_s = full_path(&game.to_string_lossy()).unwrap();
    let drive = game_s[..2].to_string(); // the drive the PC keeps the game on
    let v = Vfs::new(Path::new(&game_s), &data, vec![(drive.clone(), game_s.clone())]);

    let exe = format!("{game_s}\\ucl_testtitle.exe");
    assert_eq!(v.classify(&exe), Target::Game { rel: "ucl_testtitle.exe".into() });
    assert_eq!(v.classify(&game_s), Target::Game { rel: String::new() });
    let log = full_path(&data.join("logs").join("ucl.log").to_string_lossy()).unwrap();
    assert_eq!(v.classify(&log), Target::Pass);
    // a console path on that drive still goes to the game folder
    assert_eq!(v.classify(&format!("{drive}\\data\\hello.txt")), Target::Game { rel: "data\\hello.txt".into() });
    // "GAME:\x" made relative to a current directory on that drive
    let v = Vfs::new(Path::new(&game_s), &data, vec![(drive.clone(), game_s.clone()), ("GAME:".into(), game_s.clone())]);
    let mangled = format!("{drive}\\cwd\\GAME:\\data\\hello.txt");
    assert_eq!(v.classify(&mangled), Target::Game { rel: "data\\hello.txt".into() });
    let _ = std::fs::remove_dir_all(&dir);
}

/// The shader cache on the drive the console's "D:" mount names: without `own_folder` the
/// title's process writes it into the overlay (and reads the game folder) – a cache filled
/// outside the title, where no mount applies, is not the one it then uses.
#[test]
fn a_console_drive_mount_leaves_ucls_shader_cache_on_that_drive() {
    let dir = std::env::temp_dir().join(format!("ucl_vfs_cache_{}", std::process::id()));
    let game_s = full_path(&dir.join("game").to_string_lossy()).unwrap();
    let drive = game_s[..2].to_string();
    let cache = full_path(&dir.join("shader cache").join("dxil").to_string_lossy()).unwrap();
    let file = format!("{cache}\\0123456789abcdef.dxil");
    let mounts = || vec![(drive.clone(), game_s.clone())];

    let before = Vfs::new(Path::new(&game_s), &dir.join("ucldata"), mounts());
    // (the mount's target is the game folder: the cache file is taken for a game file)
    assert_eq!(before.classify(&file), Target::Game { rel: file[3..].to_string() });

    let v = Vfs::new(Path::new(&game_s), &dir.join("ucldata"), mounts()).own_folder(Path::new(&cache));
    assert_eq!(v.classify(&file), Target::Pass);
    assert_eq!(v.classify(&cache), Target::Pass);
    assert_eq!(v.classify(&format!("{cache}\\translated\\0_Compute_0_4_1.bin")), Target::Pass);
    // the folder's name is not a prefix of other names, and the rest of the drive is the console's
    assert_eq!(v.classify(&format!("{cache}2\\x.dxil")), Target::Game { rel: format!("{}2\\x.dxil", &cache[3..]) });
    assert_eq!(v.classify(&format!("{drive}\\data\\hello.txt")), Target::Game { rel: "data\\hello.txt".into() });
    // a verbatim path (`std::fs::canonicalize`, which the DXIL cache uses for its folder)
    assert_eq!(v.classify(&format!("\\\\?\\{file}")), Target::Pass);
}

#[test]
fn reads_never_touch_and_writes_copy_on_write() {
    let f = Fixture::new("cow");
    let v = &f.vfs;
    let orig = f.game().join("data").join("hello.txt");
    // read → original
    assert_eq!(
        v.open_decision("G:\\data\\hello.txt", 0x8000_0000, OPEN_EXISTING, 0),
        Decision::Use(orig.to_string_lossy().to_string())
    );
    // write → overlay copy with original content
    let d = v.open_decision("G:\\data\\hello.txt", 0x4000_0000, OPEN_EXISTING, 0);
    let Decision::Use(ov) = d else { panic!("{d:?}") };
    assert!(ov.contains("overlay"));
    assert_eq!(std::fs::read(&ov).unwrap(), b"original");
    std::fs::write(&ov, b"modified").unwrap();
    // later reads see the overlay
    assert_eq!(v.open_decision("G:\\data\\hello.txt", 0x8000_0000, OPEN_EXISTING, 0), Decision::Use(ov.clone()));
    // original untouched
    assert_eq!(std::fs::read(&orig).unwrap(), b"original");
    // CREATE_ALWAYS on a new file → overlay, nothing created in the game folder
    let Decision::Use(newp) = v.open_decision("G:\\data\\new.bin", 0x4000_0000, CREATE_ALWAYS, 0) else { panic!() };
    assert!(newp.contains("overlay"));
    assert!(!f.game().join("data").join("new.bin").exists());
    // CREATE_NEW on an existing file fails
    assert_eq!(v.open_decision("G:\\data\\hello.txt", 0x4000_0000, CREATE_NEW, 0), Decision::Fail(ERROR_FILE_EXISTS));
    assert_eq!(v.redirected_writes(), vec!["data\\hello.txt".to_string(), "data\\new.bin".to_string()]);
}

#[test]
fn maximum_allowed_open_uses_an_overlay_copy() {
    let f = Fixture::new("maximum_allowed");
    let orig = f.game().join("data").join("hello.txt");
    let overlay = f.dir.join("ucldata").join("overlay").join("data").join("hello.txt");

    assert_eq!(
        f.vfs.open_decision("G:\\data\\hello.txt", MAXIMUM_ALLOWED, OPEN_EXISTING, 0),
        Decision::Use(overlay.to_string_lossy().to_string()),
    );
    assert_eq!(std::fs::read(&overlay).unwrap(), b"original");
    assert_eq!(std::fs::read(&orig).unwrap(), b"original");
}

#[test]
fn delete_is_a_persistent_whiteout() {
    let f = Fixture::new("wo");
    let v = &f.vfs;
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));
    assert!(f.game().join("data").join("gone.txt").exists(), "original must stay");
    assert_eq!(v.open_decision("G:\\data\\gone.txt", 0x8000_0000, OPEN_EXISTING, 0), Decision::Fail(ERROR_FILE_NOT_FOUND));
    assert_eq!(v.delete_file("data\\gone.txt"), Err(ERROR_FILE_NOT_FOUND));
    assert!(v.needs_merge("data"));
    // persisted
    let v2 = Vfs::new(&f.game(), &f.dir.join("ucldata"), vec![]);
    assert!(v2.is_whiteout("data\\gone.txt"));
    // re-creating the file un-hides it (in the overlay)
    let Decision::Use(p) = v.open_decision("G:\\data\\gone.txt", 0x4000_0000, CREATE_ALWAYS, 0) else { panic!() };
    assert!(p.contains("overlay"));
    assert!(!v.is_whiteout("data\\gone.txt"));
}

#[test]
fn directories() {
    let f = Fixture::new("dir");
    let v = &f.vfs;
    assert_eq!(v.create_dir("data"), Err(ERROR_ALREADY_EXISTS));
    assert_eq!(v.create_dir("saves\\slot1"), Ok(()));
    assert!(!f.game().join("saves").exists());
    assert!(v.visible_in_overlay("saves\\slot1"));
    assert_eq!(v.remove_dir("data"), Err(ERROR_DIR_NOT_EMPTY));
    assert!(!v.is_whiteout("data"));
    assert!(v.visible_in_original("data\\hello.txt"));
    assert_eq!(v.delete_file("data\\hello.txt"), Ok(()));
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));
    assert_eq!(v.remove_dir("data"), Ok(()));
    assert!(f.game().join("data").join("hello.txt").exists());
    let reloaded = Vfs::new(&f.game(), &f.dir.join("ucldata"), vec![]);
    assert!(!reloaded.exists("data"));
    assert_eq!(v.remove_dir("saves\\slot1"), Ok(()));
    assert!(!v.exists("saves\\slot1"));
}

#[test]
fn remove_dir_checks_both_layers_before_removing_overlay() {
    let f = Fixture::new("remove_merged_dir");
    let v = &f.vfs;
    std::fs::create_dir_all(v.overlay_path("data")).unwrap();
    assert_eq!(v.remove_dir("data"), Err(ERROR_DIR_NOT_EMPTY));
    assert!(v.visible_in_overlay("data"));
    assert!(!v.is_whiteout("data"));
    assert_eq!(v.delete_file("data\\hello.txt"), Ok(()));
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));

    // Overlay entries remain visible even when their original names are whited out.
    std::fs::write(v.overlay_path("data\\hello.txt"), b"overlay").unwrap();
    assert_eq!(v.remove_dir("data"), Err(ERROR_DIR_NOT_EMPTY));
    assert!(v.visible_in_overlay("data\\hello.txt"));
    assert!(!v.is_whiteout("data"));
    std::fs::remove_file(v.overlay_path("data\\hello.txt")).unwrap();
    assert_eq!(v.remove_dir("data"), Ok(()));
    assert!(!v.exists("data"));
    assert_eq!(std::fs::read(f.game().join("data").join("hello.txt")).unwrap(), b"original");
}

#[test]
fn remove_dir_rejects_visible_subdirectories() {
    let f = Fixture::new("remove_dir_child");
    let v = &f.vfs;
    std::fs::create_dir(f.game().join("data").join("sub")).unwrap();
    assert_eq!(v.delete_file("data\\hello.txt"), Ok(()));
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));
    assert_eq!(v.remove_dir("data"), Err(ERROR_DIR_NOT_EMPTY));
    assert_eq!(v.remove_dir("data\\sub"), Ok(()));
    assert_eq!(v.remove_dir("data"), Ok(()));
    assert!(f.game().join("data").join("sub").is_dir());
}

#[test]
fn truncate_existing_rewrites_unoverlaid_disposition_and_opens_with_win32() {
    let f = Fixture::new("trunc");
    let v = &f.vfs;
    let orig = f.game().join("data").join("hello.txt");

    // Un-overlaid game file: TRUNCATE_EXISTING rewrites disposition to CREATE_ALWAYS in the
    // overlay WITHOUT publishing a placeholder file before the native CreateFile call runs.
    let Decision::UseWithDisposition(ov, disp) =
        v.open_decision("G:\\data\\hello.txt", GENERIC_WRITE, TRUNCATE_EXISTING, 0)
    else {
        panic!("expected Decision::UseWithDisposition for TRUNCATE_EXISTING on un-overlaid game file");
    };
    assert!(ov.contains("overlay"));
    assert_eq!(disp, CREATE_ALWAYS);
    assert!(!Path::new(&ov).exists(), "no placeholder file before native open");
    assert_eq!(std::fs::read(&orig).unwrap(), b"original");

    // Opening the returned overlay path with the rewritten disposition creates a 0-byte overlay file.
    let w = crate::util::wide(&ov);
    let h = unsafe {
        windows_sys::Win32::Storage::FileSystem::CreateFileW(
            w.as_ptr(),
            GENERIC_WRITE,
            0,
            std::ptr::null(),
            disp,
            0,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(h, windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE);
    unsafe { windows_sys::Win32::Foundation::CloseHandle(h) };
    assert_eq!(std::fs::read(&ov).unwrap(), b"");
    assert_eq!(std::fs::read(&orig).unwrap(), b"original");

    // Already-overlaid file keeps TRUNCATE_EXISTING and is truncated by Win32 on open.
    std::fs::write(&ov, b"overlay-content").unwrap();
    assert_eq!(
        v.open_decision("G:\\data\\hello.txt", GENERIC_WRITE, TRUNCATE_EXISTING, 0),
        Decision::Use(ov.clone())
    );
    assert_eq!(std::fs::read(&ov).unwrap(), b"overlay-content");
    let h2 = unsafe {
        windows_sys::Win32::Storage::FileSystem::CreateFileW(
            w.as_ptr(),
            GENERIC_WRITE,
            0,
            std::ptr::null(),
            TRUNCATE_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(h2, windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE);
    unsafe { windows_sys::Win32::Foundation::CloseHandle(h2) };
    assert_eq!(std::fs::read(&ov).unwrap(), b"");
    assert_eq!(std::fs::read(&orig).unwrap(), b"original");
}

#[test]
fn truncate_existing_validation_errors() {
    let f = Fixture::new("trunc_err");
    let v = &f.vfs;

    // Missing GENERIC_WRITE fails with ERROR_INVALID_PARAMETER (even if missing) without touching overlay.
    assert_eq!(
        v.open_decision("G:\\data\\hello.txt", 0x8000_0000, TRUNCATE_EXISTING, 0),
        Decision::Fail(ERROR_INVALID_PARAMETER)
    );
    assert_eq!(
        v.open_decision("G:\\data\\hello.txt", 0x0000_0002, TRUNCATE_EXISTING, 0),
        Decision::Fail(ERROR_INVALID_PARAMETER)
    );
    assert_eq!(
        v.open_decision("G:\\data\\hello.txt", 0x1000_0000, TRUNCATE_EXISTING, 0),
        Decision::Fail(ERROR_INVALID_PARAMETER)
    );
    assert_eq!(
        v.open_decision("G:\\data\\missing.txt", 0x8000_0000, TRUNCATE_EXISTING, 0),
        Decision::Fail(ERROR_INVALID_PARAMETER)
    );
    assert!(!v.visible_in_overlay("data\\hello.txt"));

    // Missing or whited-out file with GENERIC_WRITE fails with ERROR_FILE_NOT_FOUND.
    assert_eq!(
        v.open_decision("G:\\data\\missing.txt", GENERIC_WRITE, TRUNCATE_EXISTING, 0),
        Decision::Fail(ERROR_FILE_NOT_FOUND)
    );
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));
    assert_eq!(
        v.open_decision("G:\\data\\gone.txt", GENERIC_WRITE, TRUNCATE_EXISTING, 0),
        Decision::Fail(ERROR_FILE_NOT_FOUND)
    );

    // Directory fails without creating an overlay entry, matching native Win32 CreateFileW error codes.
    let dir_w = crate::util::wide(&f.game().join("data").to_string_lossy());
    for (flags, expected) in [(0, ERROR_ACCESS_DENIED), (FILE_FLAG_BACKUP_SEMANTICS, ERROR_INVALID_PARAMETER)] {
        let h = unsafe {
            windows_sys::Win32::Storage::FileSystem::CreateFileW(
                dir_w.as_ptr(),
                GENERIC_WRITE,
                7,
                std::ptr::null(),
                TRUNCATE_EXISTING,
                flags,
                std::ptr::null_mut(),
            )
        };
        // (read at once: the first under_wine() looks up an export ntdll does not have on
        // Windows, which sets the thread's last error to ERROR_PROC_NOT_FOUND)
        let err = unsafe { windows_sys::Win32::Foundation::GetLastError() };
        assert_eq!(h, windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE);
        // Windows' own codes are the reference; Wine answers a directory opened with
        // FILE_FLAG_BACKUP_SEMANTICS and TRUNCATE_EXISTING with ERROR_FILE_EXISTS
        if !crate::util::under_wine() {
            assert_eq!(err, expected);
        }
        assert_eq!(v.open_decision("G:\\data", GENERIC_WRITE, TRUNCATE_EXISTING, flags), Decision::Fail(expected));
    }
    assert!(!v.visible_in_overlay("data"));
}

#[test]
fn delete_file_rejects_directories_and_remove_dir_rejects_files() {
    let f = Fixture::new("type_checks");
    let v = &f.vfs;

    // Match native Win32 error codes for mismatched DeleteFileW / RemoveDirectoryW.
    let dir_w = crate::util::wide(&f.game().join("data").to_string_lossy());
    let file_w = crate::util::wide(&f.game().join("data").join("hello.txt").to_string_lossy());
    // SAFETY: dir_w and file_w are NUL-terminated UTF-16 paths; native Win32 rejects them without modifying disk.
    unsafe {
        assert_eq!(windows_sys::Win32::Storage::FileSystem::DeleteFileW(dir_w.as_ptr()), 0);
        assert_eq!(windows_sys::Win32::Foundation::GetLastError(), ERROR_ACCESS_DENIED);
        assert_eq!(windows_sys::Win32::Storage::FileSystem::RemoveDirectoryW(file_w.as_ptr()), 0);
        assert_eq!(windows_sys::Win32::Foundation::GetLastError(), ERROR_DIRECTORY);
    }

    // delete_file must reject both original and overlay directories without adding whiteouts.
    assert_eq!(v.delete_file("data"), Err(ERROR_ACCESS_DENIED));
    assert!(!v.is_whiteout("data"));
    assert!(v.exists("data"));

    assert_eq!(v.create_dir("saves"), Ok(()));
    assert_eq!(v.delete_file("saves"), Err(ERROR_ACCESS_DENIED));
    assert!(v.visible_in_overlay("saves"));

    // remove_dir must reject both original and overlay files without adding whiteouts.
    assert_eq!(v.remove_dir("data\\hello.txt"), Err(ERROR_DIRECTORY));
    assert!(!v.is_whiteout("data\\hello.txt"));
    assert!(v.exists("data\\hello.txt"));

    let ov_file = v.prepare_write("data\\ov_only.txt", false).unwrap();
    std::fs::write(&ov_file, b"hi").unwrap();
    assert_eq!(v.remove_dir("data\\ov_only.txt"), Err(ERROR_DIRECTORY));
    assert!(v.visible_in_overlay("data\\ov_only.txt"));
}

#[test]
fn recreating_removed_directory_does_not_resurrect_original_children() {
    let f = Fixture::new("recreate_dir");
    let v = &f.vfs;
    std::fs::create_dir_all(f.game().join("data").join("sub")).unwrap();
    std::fs::write(f.game().join("data").join("sub").join("deep.txt"), b"deep").unwrap();

    assert_eq!(v.delete_file("data\\hello.txt"), Ok(()));
    assert_eq!(v.delete_file("data\\gone.txt"), Ok(()));
    assert_eq!(v.delete_file("data\\sub\\deep.txt"), Ok(()));
    assert_eq!(v.remove_dir("data\\sub"), Ok(()));
    assert_eq!(v.remove_dir("data"), Ok(()));
    assert!(v.is_whiteout("data"));
    assert!(v.is_whiteout("data\\hello.txt"));
    assert!(v.is_whiteout("data\\sub\\deep.txt"));

    // Recreating `data` must push whiteouts down to original children so none resurrect.
    assert_eq!(v.create_dir("data"), Ok(()));
    assert!(!v.is_whiteout("data"));
    assert!(v.is_dir("data"));
    assert!(v.is_whiteout("data\\hello.txt"));
    assert!(v.is_whiteout("data\\gone.txt"));
    assert!(v.is_whiteout("data\\sub"));
    assert!(v.is_whiteout("data\\sub\\deep.txt"));
    assert_eq!(v.read_path_rel("data\\hello.txt"), None);
    assert_eq!(v.read_path_rel("data\\sub\\deep.txt"), None);

    // Recreating a nested subdirectory also must not resurrect its original children.
    assert_eq!(v.create_dir("data\\sub"), Ok(()));
    assert!(!v.is_whiteout("data\\sub"));
    assert!(v.is_whiteout("data\\sub\\deep.txt"));
    assert_eq!(v.read_path_rel("data\\sub\\deep.txt"), None);

    // Whiteouts persist across reload.
    let v2 = Vfs::new(&f.game(), &f.dir.join("ucldata"), vec![]);
    assert!(!v2.is_whiteout("data"));
    assert!(v2.is_whiteout("data\\hello.txt"));
    assert!(v2.is_whiteout("data\\gone.txt"));
    assert!(v2.is_whiteout("data\\sub\\deep.txt"));

    // Recreating one file un-hides only that file.
    let Decision::Use(p) = v.open_decision("G:\\data\\hello.txt", GENERIC_WRITE, CREATE_ALWAYS, 0) else {
        panic!("expected overlay path");
    };
    std::fs::write(&p, b"fresh").unwrap();
    assert!(!v.is_whiteout("data\\hello.txt"));
    assert!(v.is_whiteout("data\\gone.txt"));
    assert!(v.is_whiteout("data\\sub\\deep.txt"));
}
