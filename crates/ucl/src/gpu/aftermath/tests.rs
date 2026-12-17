#![cfg(feature = "t-core-host")]
use super::*;

/// The SDK's library on this PC: `UCL_SAMPLE_AFTERMATH_DLL`, else the SDK unpacked beside the
/// worktrees (`.work/vendor`); `None` when neither is there.
fn sdk_dll() -> Option<PathBuf> {
    let given = std::env::var_os("UCL_SAMPLE_AFTERMATH_DLL").map(PathBuf::from);
    let beside = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../vendor/aftermath-2026.3.0/sdk/lib/x64").join(DLL);
    given.into_iter().chain([beside]).find(|p| p.is_file())
}

#[test]
fn switch_values() {
    assert_eq!(flags_for(None, None), None);
    assert_eq!(flags_for(Some(""), None), None);
    assert_eq!(flags_for(Some("0"), Some("ff")), None);
    assert_eq!(flags_for(Some("1"), None), Some(DEFAULT_FLAGS));
    assert_eq!(flags_for(Some(" on "), None), Some(DEFAULT_FLAGS));
    assert_eq!(flags_for(Some("full"), None), Some(DEFAULT_FLAGS | ffi::SHADER_DEBUG_INFO | ffi::CALL_STACKS));
    assert_eq!(flags_for(Some("1"), Some("0x3")), Some(0x3));
    assert_eq!(flags_for(Some("1"), Some("nonsense")), Some(DEFAULT_FLAGS));
    // the default leaves out the call stacks (very high recording cost) and shader debug info
    // (cached in process memory)
    assert_eq!(DEFAULT_FLAGS, 0x13);
    assert_eq!(flag_names(DEFAULT_FLAGS), "markers, resource tracking, shader error reporting");
    assert_eq!(flag_names(0), "minimum");
}

/// Debug information is deferred (handed over only for a crash) when it is made; otherwise the
/// dumps ask for nothing more.
#[test]
fn dump_features_follow_the_flags() {
    assert_eq!(dump_features(DEFAULT_FLAGS), 0);
    assert_eq!(dump_features(DEFAULT_FLAGS | ffi::SHADER_DEBUG_INFO), ffi::DEFER_DEBUG_INFO);
    assert_eq!(dump_features(flags_for(Some("full"), None).unwrap()), ffi::DEFER_DEBUG_INFO);
}

/// The status wait: done at finished or failed; `grace` while no dump has started, `wait` once one
/// has (collecting, or a dump written).
#[test]
fn status_wait_bounds() {
    let ms = Duration::from_millis;
    let long = Duration::from_secs(30);
    // finished at the third look
    let mut n = 0;
    let s = wait_status(|| { n += 1; if n < 3 { ffi::STATUS_COLLECTING } else { ffi::STATUS_FINISHED } }, || 0, long, long, ms(1));
    assert_eq!((s, n), (ffi::STATUS_FINISHED, 3));
    assert_eq!(wait_status(|| ffi::STATUS_FAILED, || 0, long, long, ms(1)), ffi::STATUS_FAILED);
    // none started: only the grace
    let t = Instant::now();
    assert_eq!(wait_status(|| ffi::STATUS_NOT_STARTED, || 0, ms(30), long, ms(5)), ffi::STATUS_NOT_STARTED);
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    assert_eq!(wait_status(|| ffi::STATUS_UNKNOWN, || 0, Duration::ZERO, long, ms(5)), ffi::STATUS_UNKNOWN);
    // started: the grace does not end it, the wait does
    let t = Instant::now();
    assert_eq!(wait_status(|| ffi::STATUS_COLLECTING, || 0, Duration::ZERO, ms(60), ms(5)), ffi::STATUS_COLLECTING);
    assert!(t.elapsed() >= ms(60));
    let t = Instant::now();
    assert_eq!(wait_status(|| ffi::STATUS_NOT_STARTED, || 1, Duration::ZERO, ms(60), ms(5)), ffi::STATUS_NOT_STARTED);
    assert!(t.elapsed() >= ms(60));
}

/// The decoding wait ends when nothing is left, else at its limit, and takes no lock.
#[test]
fn decoded_wait_bounds() {
    let ms = Duration::from_millis;
    assert!(wait_decoded(|| 0, Duration::ZERO, ms(1)));
    let left = AtomicU32::new(3);
    assert!(wait_decoded(|| left.fetch_sub(1, Ordering::Relaxed) - 1, Duration::from_secs(30), ms(1)));
    let t = Instant::now();
    assert!(!wait_decoded(|| 1, ms(40), ms(5)));
    assert!(t.elapsed() >= ms(40) && t.elapsed() < Duration::from_secs(5));
}

#[test]
fn off_loads_nothing() {
    let before = LOADS.with(|n| n.get());
    assert!(loader(None, Some(OsString::from(r"C:\nowhere\x.dll"))).is_none());
    assert!(loader(None, None).is_none());
    assert_eq!(LOADS.with(|n| n.get()), before, "a library was loaded with the switch off");
    if on() {
        eprintln!("UCL_AFTERMATH is set for this test run: the entry points were not checked off");
        return;
    }
    // the switch is unset: every entry point returns at once
    enable_once();
    wait_for_dump("a test", true);
    forget_list(8 as *mut c_void);
    unsafe { ei_marker(8 as *mut c_void, || unreachable!("no marker text with the switch off")) };
    assert!(!ENABLED.load(Ordering::Acquire));
    assert_eq!(LOADS.with(|n| n.get()), before);
}

#[test]
fn bogus_library_fails_with_a_reason() {
    let before = LOADS.with(|n| n.get());
    let got = loader(Some(DEFAULT_FLAGS), Some(OsString::from(r"C:\nowhere\GFSDK_Aftermath_Lib.x64.dll")));
    assert_eq!(LOADS.with(|n| n.get()), before + 1);
    let e = got.expect("the switch is on").err().expect("no library there");
    assert!(e.starts_with(r"cannot load C:\nowhere\GFSDK_Aftermath_Lib.x64.dll (error "), "{e}");
    // a library without the entry points
    let e = load(std::ffi::OsStr::new("kernel32.dll")).err().expect("kernel32 is not Aftermath");
    assert_eq!(e, "kernel32.dll has no GFSDK_Aftermath_EnableGpuCrashDumps");
}

#[test]
fn declarations() {
    assert_eq!(std::mem::size_of::<ffi::DebugInfoId>(), 16);
    assert_eq!(std::mem::align_of::<ffi::DebugInfoId>(), 8);
    assert_eq!(std::mem::size_of::<ffi::ContextHandle>(), 8);
    assert_eq!(std::mem::size_of::<ffi::DecoderHandle>(), 8);
    assert_eq!(std::mem::size_of::<Option<ffi::DumpCallback>>(), 8);
    assert!(ffi::succeeded(ffi::SUCCESS) && ffi::succeeded(ffi::NOT_AVAILABLE));
    assert!(!ffi::succeeded(ffi::FAIL | 12));
    assert_eq!(ffi::result_text(ffi::FAIL | 12), "0xbad0000c (driver version not supported)");
    assert_eq!(ffi::result_text(ffi::FAIL | 99), "0xbad00063");
    assert_eq!(ffi::status_text(ffi::STATUS_FINISHED), "finished");
    assert_eq!(ffi::status_text(77), "unknown");
}

/// The real library: crash dumps on and off again; a dump that is none is not decoded; a device
/// of another vendor (WARP, which is on every PC) fails `DX12_Initialize` and UCL goes on
/// without markers. The tests' shared device is made before the dumps are enabled and is never
/// initialised: Aftermath would keep it for the process, under every other test.
#[test]
fn real_library_enable_initialize_decode() {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, IDXGIAdapter, IDXGIFactory6, DXGI_CREATE_FACTORY_FLAGS};
    let Some(dll) = sdk_dll() else {
        eprintln!("SKIPPED real_library_enable_initialize_decode: no Aftermath SDK library");
        return;
    };
    // (the shared device first: one made before it leaves the Agility SDK unappliable)
    let shared = crate::gpu::recomp::runner::device();
    let api = load(dll.as_os_str()).unwrap_or_else(|e| panic!("{e}"));
    match enable_with(&api, dump_features(DEFAULT_FLAGS)) {
        Ok(()) => {}
        Err(r) => panic!("EnableGpuCrashDumps: {}", ffi::result_text(r)),
    }
    let mut s = 99;
    assert!(ffi::succeeded(unsafe { (api.status)(&mut s) }));
    assert!(matches!(s, ffi::STATUS_NOT_STARTED | ffi::STATUS_UNKNOWN), "status {s}");
    let e = decode(&api, b"not a GPU crash dump").err().expect("garbage decoded");
    assert!(e.starts_with("CreateDecoder: 0xbad"), "{e}");
    let warp = shared.and_then(|_| unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| e.to_string())?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(|e| e.to_string())?;
        crate::gpu::agility::create_device(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0).map_err(|e| e.to_string())
    });
    match warp {
        Ok(dev) => {
            let ok = initialize_on(&api, DEFAULT_FLAGS, windows::core::Interface::as_raw(&dev));
            assert!(!ok, "DX12_Initialize succeeded on a WARP device");
            assert!(!INITIALISED.load(Ordering::Acquire));
        }
        Err(e) => {
            eprintln!("no WARP device ({e}): the library part ran");
            crate::gpu::recomp::runner::skip_test("no GPU");
        }
    }
    assert!(ffi::succeeded(unsafe { (api.disable)() }));
}
