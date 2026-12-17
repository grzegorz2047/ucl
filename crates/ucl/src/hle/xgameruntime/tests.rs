#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn feature_availability_covers_the_public_feature_enum() {
    let features = [
        (0, "XAccessibility"),
        (1, "XAppCapture"),
        (2, "XAsync"),
        (3, "XAsyncProvider"),
        (4, "XDisplay"),
        (5, "XGame"),
        (6, "XGameInvite"),
        (7, "XGameSave"),
        (8, "XGameUI"),
        (9, "XLauncher"),
        (10, "XNetworking"),
        (11, "XPackage"),
        (12, "XPersistentLocalStorage"),
        (13, "XSpeechSynthesizer"),
        (14, "XStore"),
        (15, "XSystem"),
        (16, "XTaskQueue"),
        (17, "XThread"),
        (18, "XUser"),
        (19, "XError"),
        (20, "XGameEvent"),
        (21, "XGameStreaming"),
    ];
    for (feature, name) in features {
        assert_eq!(
            unsafe { XGameRuntimeIsFeatureAvailable(feature) },
            feature != 1 && feature != 14,
            "unexpected availability for {name} ({feature})"
        );
    }
    assert!(!unsafe { XGameRuntimeIsFeatureAvailable(22) });
    assert!(!unsafe { XGameRuntimeIsFeatureAvailable(u32::MAX) });
}

/// The title may free its context as soon as `XUserUnregisterForDeviceAssociationChanged`
/// returns: a callback still queued must not run after that (`wait = true` waits for a
/// running one; a queued one is canceled).
#[test]
fn an_unregistered_association_callback_does_not_run() {
    use crate::hle::xgameruntime::taskqueue::{XTaskQueueCloseHandle, XTaskQueueCreate, XTaskQueueDispatch, MODE_MANUAL, PORT_COMPLETION};
    use std::sync::atomic::AtomicU32;

    unsafe extern "system" fn count(ctx: *mut c_void, _change: *const DeviceAssociationChange) {
        let n = ctx as *const AtomicU32;
        (*n).fetch_add(1, Ordering::SeqCst);
    }

    unsafe {
        // a manual queue: the callback waits in it until this test dispatches
        let mut q: *mut c_void = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_MANUAL, &mut q), S_OK);
        let calls = AtomicU32::new(0);
        let mut token = 0u64;
        assert_eq!(XUserRegisterForDeviceAssociationChanged(q, &calls as *const AtomicU32 as *mut c_void, count as usize, &mut token), S_OK);
        user_signed_in(); // queues the association callback
        assert_eq!(calls.load(Ordering::SeqCst), 0, "not before the queue runs it");
        assert!(XUserUnregisterForDeviceAssociationChanged(token, true));
        while XTaskQueueDispatch(q, PORT_COMPLETION, 0) {}
        assert_eq!(calls.load(Ordering::SeqCst), 0, "the callback was unregistered: its context may be gone");
        // a registration made now hears of the association as usual (the cancel is per
        // callback), and one that is not unregistered does run
        let mut token2 = 0u64;
        assert_eq!(XUserRegisterForDeviceAssociationChanged(q, &calls as *const AtomicU32 as *mut c_void, count as usize, &mut token2), S_OK);
        assert_eq!(token2, token + 1);
        while XTaskQueueDispatch(q, PORT_COMPLETION, 0) {}
        assert_eq!(calls.load(Ordering::SeqCst), 1, "a registered callback still runs");
        assert!(XUserUnregisterForDeviceAssociationChanged(token2, false));
        XTaskQueueCloseHandle(q);
    }
}

#[test]
fn gamertag_components_are_consistent_and_fit_their_buffers() {
    // no modern suffix: UniqueModern is the gamertag itself, not "Player1#0001"
    let parts: Vec<String> = (0..4).map(|c| gamertag_component("Player1", c)).collect();
    assert_eq!(parts, ["Player1", "Player1", "", "Player1"]);
    // a long configured gamertag still fits each documented buffer
    let long = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    assert_eq!(gamertag_component(long, 0), "ABCDEFGHIJKLMNO");
    assert_eq!(gamertag_component(long, 1), long);
    assert_eq!(gamertag_component(long, 3), "ABCDEFGHIJKLMNOP");
    // cut at a character boundary
    assert_eq!(gamertag_component("ÁÉÍÓÚÁÉÍÓÚÁÉÍÓÚÁÉ", 0), "ÁÉÍÓÚÁÉÍÓÚÁÉÍÓÚ".chars().take(7).collect::<String>());
    for c in 0..4 {
        assert!(gamertag_component(&long.repeat(10), c).len() < GAMERTAG_SIZES[c as usize]);
    }
}

#[test]
fn user_add_and_queries() {
let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XUserAddAsync(1, &mut b), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        let mut u = std::ptr::null_mut();
        assert_eq!(XUserAddResult(&mut b, &mut u), S_OK);
        assert!(!u.is_null());
        let mut tag = [0u8; 16];
        let mut used = 0usize;
        assert_eq!(XUserGetGamertag(u, 0, 16, tag.as_mut_ptr(), &mut used), S_OK);
        assert_eq!(&tag[..used - 1], b"Player1");
        assert_eq!(XUserGetGamertag(u, 0, 3, tag.as_mut_ptr(), &mut used), E_NOT_SUFFICIENT_BUFFER);
        // no modern suffix: UniqueModern matches it
        let mut unique = [0u8; 101];
        assert_eq!(XUserGetGamertag(u, 3, 101, unique.as_mut_ptr(), &mut used), S_OK);
        assert_eq!(&unique[..used - 1], b"Player1");
        let mut id = 0u64;
        assert_eq!(XUserGetId(u, &mut id), S_OK);
        assert_ne!(id, 0);
        XUserCloseHandle(u);
        assert_eq!(XUserGetId(std::ptr::null_mut(), &mut id), E_INVALIDARG);
    }
}

#[test]
fn system_info() {
    unsafe {
        // a buffer of XSystemConsoleIdBytes (39) takes the console id
        let mut id = [0u8; 39];
        let mut used = 0usize;
        assert_eq!(XSystemGetConsoleId(39, id.as_mut_ptr(), &mut used), S_OK);
        assert_eq!(&id[..used - 1], b"00000000.00000000.00000000.00000000.00");
        assert_eq!(XSystemGetDeviceType(), DEVICE_XBOX_SCARLETT_ANACONDA);
        let info = XSystemGetAnalyticsInfo();
        assert!(info.os_version.major >= 10);
        assert_eq!(&info.form[..13], b"Xbox Series X");
        assert_eq!(std::mem::size_of::<XSystemAnalyticsInfo>(), 144);
    }
}

#[test]
fn save_folder_async() {
let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XGameSaveFilesGetFolderWithUiAsync(std::ptr::null_mut(), b"scid-1\0".as_ptr(), &mut b), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        let mut buf = [0u8; 512];
        assert_eq!(XGameSaveFilesGetFolderWithUiResult(&mut b, 512, buf.as_mut_ptr()), S_OK);
        let s = std::ffi::CStr::from_ptr(buf.as_ptr() as *const _).to_string_lossy().into_owned();
        assert!(s.ends_with("saves\\scid-1"), "{s}");
        assert!(std::path::Path::new(&s).is_dir());
    }
}

fn pls_test_dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ucl_pls_test_{}_{}", std::process::id(), name))
}

#[test]
fn pls_used_counts_nested_files() {
    let root = pls_test_dir("nested");
    let _ = std::fs::remove_dir_all(&root);
    let deep = root.join("a").join("b");
    std::fs::create_dir_all(&deep).unwrap();
    std::fs::write(root.join("top.bin"), [0u8; 100]).unwrap();
    std::fs::write(root.join("a").join("mid.bin"), [0u8; 50]).unwrap();
    std::fs::write(deep.join("deep.bin"), [0u8; 250]).unwrap();
    assert_eq!(pls_used_bytes(&root), 400);
    assert_eq!(pls_used_bytes(&root.join("missing")), 0); // unreadable → 0, not an error
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn pls_space_math_quota_and_saturation() {
    const MIB: u64 = 1024 * 1024;
    // the quota is reduced by measured use when the host disk is not the limit
    let s = pls_space_info(4 * MIB, 300_000, u64::MAX, u64::MAX);
    assert_eq!((s.used_bytes, s.total_bytes), (300_000, 4 * MIB));
    assert_eq!(s.available_free_bytes, 4 * MIB - 300_000);
    assert_eq!(s.total_free_bytes, 4 * MIB - 300_000);
    // the host disk is the tighter limit
    let s = pls_space_info(4 * MIB, 0, 1234, 5678);
    assert_eq!((s.available_free_bytes, s.total_free_bytes), (1234, 5678));
    // over quota: free saturates at 0 while used stays truthful
    let s = pls_space_info(4 * MIB, 4 * MIB + 7, u64::MAX, u64::MAX);
    assert_eq!((s.available_free_bytes, s.total_free_bytes), (0, 0));
    assert_eq!(s.used_bytes, 4 * MIB + 7);
    // a huge configured quota never overflows or underflows
    let s = pls_space_info(u64::MAX, u64::MAX - 1, u64::MAX, u64::MAX);
    assert_eq!((s.available_free_bytes, s.total_free_bytes), (1, 1));
    let s = pls_space_info(10, 20, 0, u64::MAX);
    assert_eq!((s.available_free_bytes, s.total_free_bytes), (0, 0));
}

#[cfg(windows)]
#[test]
fn pls_used_does_not_follow_dir_links() {
    let base = pls_test_dir("links");
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("pls");
    let outside = base.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("escape.bin"), [0u8; 777]).unwrap();
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("real.bin"), [0u8; 111]).unwrap();
    // a junction needs no elevation (unlike a symlink); skip when it can't be made
    let made = std::process::Command::new("cmd")
        .args(["/c", "mklink", "/J"])
        .arg(root.join("linked"))
        .arg(&outside)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !made {
        let _ = std::fs::remove_dir_all(&base);
        eprintln!("mklink /J unavailable – link case skipped");
        return;
    }
    assert_eq!(pls_used_bytes(&root), 111); // the junction and its target are not counted
    // nor is a file symlink's target, when it can be created (needs the privilege)
    if std::os::windows::fs::symlink_file(&outside.join("escape.bin"), &root.join("flink.bin")).is_ok() {
        assert_eq!(pls_used_bytes(&root), 111);
    }
    let _ = std::fs::remove_dir_all(&base); // remove_dir_all removes the link, not the target
}

#[test]
fn pls_space_info_export() {
    unsafe {
        assert_eq!(XPersistentLocalStorageGetSpaceInfo(std::ptr::null_mut()), E_INVALIDARG);
        let mut info: XPersistentLocalStorageSpaceInfo = std::mem::zeroed();
        assert_eq!(XPersistentLocalStorageGetSpaceInfo(&mut info), S_OK);
        let before = info.used_bytes;
        let probe = data_subdir("pls").join(format!("probe_{}.bin", std::process::id()));
        std::fs::write(&probe, [0u8; 321]).unwrap();
        assert_eq!(XPersistentLocalStorageGetSpaceInfo(&mut info), S_OK);
        assert_eq!(info.used_bytes, before + 321);
        assert_eq!(info.used_bytes, pls_used_bytes(&data_subdir("pls")));
        assert_eq!(info.total_bytes, 4096u64 << 20); // default quota: 4 GiB
        assert!(info.available_free_bytes <= info.total_free_bytes);
        assert!(info.total_free_bytes + info.used_bytes <= info.total_bytes);
        let _ = std::fs::remove_file(&probe);
    }
}

#[test]
fn wait_for_device_association_wakes_on_delivery() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    USER_SIGNED_IN.store(true, Ordering::Release);
    {
        let (lock, _) = association_signal();
        *lock.lock().unwrap() = false;
    }
    let t = std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_millis(20));
        mark_association_delivered();
    });
    let start = std::time::Instant::now();
    assert!(wait_for_device_association(std::time::Duration::from_secs(2)));
    assert!(start.elapsed() < std::time::Duration::from_secs(1));
    t.join().unwrap();
}
