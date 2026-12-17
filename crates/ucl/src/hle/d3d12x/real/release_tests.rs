#![cfg(feature = "t-d3d12x-real")]
use super::*;

/// Removes a synthetic test vtable's entry from `CLASSES` and `EXTS` on drop so stack/mock
/// vtable addresses never linger in process-wide class caches across tests.
struct MockClassCleanup(usize);

impl Drop for MockClassCleanup {
    fn drop(&mut self) {
        let mut exts = Vec::new();
        CLASSES.write().unwrap_or_else(|e| e.into_inner()).retain(|c| {
            if c.orig == self.0 {
                exts.push(c.ext);
                false
            } else {
                true
            }
        });
        for e in exts {
            EXTS.remove(e);
        }
    }
}

/// The last Release of a resource drops what UCL keeps by its address while the object is
/// still alive: once it is gone, another thread can make a resource at that address, whose
/// entries the removals would strip. (Run in a process of its own with `UCL_LATE_RELEASE=0`,
/// where the Release in `res_release` is the one that ends the object; with late releases on,
/// `late_release` ends it later.)
#[test]
fn the_last_release_drops_entries_before_the_object_goes() {
    const CHILD: &str = "UCL_TEST_LAST_RELEASE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::real::release_tests::the_last_release_drops_entries_before_the_object_goes", "--nocapture"])
            .env(CHILD, "1")
            .env("UCL_LATE_RELEASE", "0")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    assert!(!super::super::late_release::enabled());
    #[repr(C)]
    struct Fake {
        vt: *const usize,
        refs: AtomicUsize,
    }
    // whether the entry was still there when the count reached 0
    static ENTRY_AT_END: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const Fake)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let n = (*(this as *const Fake)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1;
        if n == 0 {
            ENTRY_AT_END.store(buffer_delta(this as usize) as i32, Ordering::SeqCst);
        }
        n
    }
    let mut orig = [0usize; 12];
    orig[1] = add_ref as usize;
    orig[2] = release as usize;
    let mut ext = vec![0usize; 13];
    ext[0] = orig.as_ptr() as usize;
    ext[1..].copy_from_slice(&orig);
    let fake = Box::new(Fake { vt: unsafe { ext.as_ptr().add(1) }, refs: AtomicUsize::new(2) });
    let this = &*fake as *const Fake as *mut c_void;
    BUFFER_DELTA.lock().unwrap().get_or_insert_with(HashMap::new).insert(this as usize, 0x40);
    unsafe {
        assert_eq!(res_release(this), 1, "not the last");
        assert_eq!(buffer_delta(this as usize), 0x40, "kept while another reference is held");
        assert_eq!(res_release(this), 0);
    }
    assert_eq!(fake.refs.load(Ordering::SeqCst), 0);
    assert_eq!(ENTRY_AT_END.load(Ordering::SeqCst), 0, "the entry went before the object");
}

/// The last Release of a command allocator drops what UCL keeps by its address while the object is
/// still alive. Here another allocator gets the address the moment the count reaches 0, with a list
/// recording on it, as on another thread: both stay known to the pool.
#[test]
fn the_last_release_of_an_allocator_leaves_the_next_one_at_its_address_alone() {
    use super::super::alloc_pool;
    const OLD_LIST: usize = 0x7600_6101;
    const NEW_LIST: usize = 0x7600_6102;
    #[repr(C)]
    struct Fake {
        vt: *const usize,
        refs: AtomicUsize,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const Fake)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let n = (*(this as *const Fake)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1;
        if n == 0 {
            alloc_pool::created_on(NEW_LIST, this as usize, 2);
        }
        n
    }
    if !alloc_pool::enabled() {
        return crate::gpu::recomp::runner::skip_test("allocators are not pooled (UCL_ALLOC_SWAP=0)");
    }
    let mut orig = [0usize; 12];
    orig[1] = add_ref as usize;
    orig[2] = release as usize;
    let mut ext = vec![0usize; 13];
    ext[0] = orig.as_ptr() as usize;
    ext[1..].copy_from_slice(&orig);
    let fake = Box::new(Fake { vt: unsafe { ext.as_ptr().add(1) }, refs: AtomicUsize::new(2) });
    let this = &*fake as *const Fake as *mut c_void;
    alloc_pool::created_on(OLD_LIST, this as usize, 0);
    alloc_pool::forget_list(OLD_LIST);
    unsafe {
        assert_eq!(alloc_release(this), 1, "not the last");
        assert_eq!(alloc_pool::type_for_test(this as usize), Some(0), "kept while another reference is held");
        assert_eq!(alloc_release(this), 0);
    }
    let after = (alloc_pool::type_for_test(this as usize), alloc_pool::recording_backing_for_test(NEW_LIST));
    alloc_pool::remove_for_test(this as usize);
    alloc_pool::forget_list(NEW_LIST);
    assert_eq!(after, (Some(2), Some(this as usize)), "the type and the recording of the next allocator at the address");
}

/// Adopting a pipeline returned from `ID3D12PipelineLibrary` installs `pso_release`, so its final
/// COM `Release` runs `forget_pso` (clearing side tables and live-PSO accounting) just like
/// `finish_pso`.
#[test]
fn adopted_library_pso_runs_forget_pso_on_final_release() {
    #[repr(C)]
    struct FakePso {
        vt: *const usize,
        refs: AtomicUsize,
    }
    unsafe extern "system" fn qi(_this: *mut c_void, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
        if !ppv.is_null() {
            *ppv = std::ptr::null_mut();
        }
        E_NOINTERFACE
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakePso)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *const FakePso)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
    }
    let orig = Box::leak(Box::new([0usize; 12]));
    orig[0] = qi as usize;
    orig[1] = add_ref as usize;
    orig[2] = release as usize;
    let _class_cleanup = MockClassCleanup(orig.as_ptr() as usize);
    let fake = Box::new(FakePso { vt: orig.as_ptr(), refs: AtomicUsize::new(2) });
    let raw_ptr = &*fake as *const FakePso as *mut c_void;
    let pso = unsafe { ID3D12PipelineState::from_raw(raw_ptr) };
    let adopted = unsafe { adopt_library_pso(pso) };
    let addr = adopted as usize;
    assert_eq!(addr, raw_ptr as usize);
    assert!(unsafe { is_adopted(adopted) }, "library-loaded PSO must be adopted");

    note_live_pso(addr, NativePsoKind::Compute, 8192);
    note_pso_rs(adopted, 0x7E57_9001 as *mut c_void);
    TRANSLATED_COMPUTE.insert(addr, ());
    assert!(LIVE_NATIVE_PSOS.contains(addr));

    // First Release drops refcount 2 -> 1: entries must stay intact.
    let second_ref = unsafe { ID3D12PipelineState::from_raw(adopted) };
    drop(second_ref);
    assert_eq!(fake.refs.load(Ordering::SeqCst), 1);
    assert!(is_translated_compute(addr));
    assert_eq!(pso_root_signature_exact(addr), Some(0x7E57_9001));
    assert!(LIVE_NATIVE_PSOS.contains(addr));

    // Final Release drops refcount 1 -> 0: pso_release must run forget_pso.
    let final_ref = unsafe { ID3D12PipelineState::from_raw(adopted) };
    drop(final_ref);
    assert_eq!(fake.refs.load(Ordering::SeqCst), 0);
    assert!(!is_translated_compute(addr), "final Release must clear TRANSLATED_COMPUTE");
    assert_eq!(pso_root_signature_exact(addr), None, "final Release must clear PSO_RS");
    assert!(!LIVE_NATIVE_PSOS.contains(addr), "final Release must clear LIVE_NATIVE_PSOS");
}

/// The final native `Release` of an adopted PSO clears `LIVE_NATIVE_PSOS` (and `forget_pso`
/// side tables) while our temporary `AddRef` still keeps the object alive, so a new PSO created
/// at the immediately reused address keeps its live entry intact.
#[test]
fn final_pso_release_clears_live_pso_before_address_reuse() {
    #[repr(C)]
    struct FakePso {
        vt: *const usize,
        refs: AtomicUsize,
        saw_cleared_before_zero: AtomicBool,
    }
    unsafe extern "system" fn qi(_this: *mut c_void, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
        if !ppv.is_null() {
            *ppv = std::ptr::null_mut();
        }
        E_NOINTERFACE
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakePso)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*(this as *const FakePso);
        let n = f.refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1;
        if n == 0 {
            let addr = this as usize;
            f.saw_cleared_before_zero.store(!LIVE_NATIVE_PSOS.contains(addr), Ordering::SeqCst);
            // Simulate another thread immediately receiving the freed address for a new PSO.
            note_live_pso(addr, NativePsoKind::Graphics, 8192);
        }
        n
    }
    let mut orig = [0usize; 12];
    orig[0] = qi as usize;
    orig[1] = add_ref as usize;
    orig[2] = release as usize;
    let _class_cleanup = MockClassCleanup(orig.as_ptr() as usize);
    let fake = Box::new(FakePso {
        vt: orig.as_ptr(),
        refs: AtomicUsize::new(1),
        saw_cleared_before_zero: AtomicBool::new(false),
    });
    let raw = &*fake as *const FakePso as *mut c_void;
    let addr = raw as usize;

    let adopted = unsafe { adopt_library_pso(ID3D12PipelineState::from_raw(raw)) };
    note_live_pso(addr, NativePsoKind::Compute, 4096);
    assert_eq!(LIVE_NATIVE_PSOS.get(addr), Some((NativePsoKind::Compute, 4096)));

    drop(unsafe { ID3D12PipelineState::from_raw(adopted) });
    assert_eq!(fake.refs.load(Ordering::SeqCst), 0);
    assert!(
        fake.saw_cleared_before_zero.load(Ordering::SeqCst),
        "old LIVE_NATIVE_PSOS entry must be removed before final Release drops the object to 0"
    );
    assert_eq!(
        LIVE_NATIVE_PSOS.get(addr),
        Some((NativePsoKind::Graphics, 8192)),
        "new PSO created at the reused address must keep its LIVE_NATIVE_PSOS entry"
    );
    forget_live_pso(addr);
}

/// Two threads releasing the last two references to an adopted PSO simultaneously must serialize
/// the probe so neither cleans up after the native object hits 0 and its address is reused.
/// Thread A deterministically pauses inside its first native `Release` (after probing `3 -> 2`,
/// before its second `Release` `2 -> 1`) while Thread B enters `pso_release`: without
/// `PSO_RELEASE_LOCKS`, Thread B immediately interleaves `AddRef`/`Release`, both see `last == false`,
/// and `LIVE_NATIVE_PSOS` cleanup runs after the native object dies.
#[test]
fn concurrent_last_two_pso_releases_clear_live_pso_before_address_reuse() {
    use std::sync::Condvar;
    use std::time::{Duration, Instant};

    struct Hook {
        a_in_probe: bool,
        b_entering: bool,
        b_interleaved_during_probe: bool,
    }
    #[repr(C)]
    struct FakePso {
        vt: *const usize,
        refs: AtomicUsize,
        a_thread: std::thread::ThreadId,
        a_probe_done: AtomicBool,
        saw_cleared_before_zero: AtomicBool,
        hook: (Mutex<Hook>, Condvar),
    }
    unsafe extern "system" fn qi(_this: *mut c_void, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
        if !ppv.is_null() {
            *ppv = std::ptr::null_mut();
        }
        E_NOINTERFACE
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let f = &*(this as *const FakePso);
        if std::thread::current().id() != f.a_thread {
            let mut g = f.hook.0.lock().unwrap();
            if g.a_in_probe {
                g.b_interleaved_during_probe = true;
                f.hook.1.notify_all();
            }
        }
        f.refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*(this as *const FakePso);
        let n = f.refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1;
        if std::thread::current().id() == f.a_thread && !f.a_probe_done.swap(true, Ordering::SeqCst) {
            let mut g = f.hook.0.lock().unwrap();
            g.a_in_probe = true;
            f.hook.1.notify_all();
            let enter_deadline = Instant::now() + Duration::from_secs(2);
            while !g.b_entering {
                let Some(rem) = enter_deadline.checked_duration_since(Instant::now()) else { break };
                g = f.hook.1.wait_timeout(g, rem).unwrap().0;
            }
            // (long enough that a B preempted on a loaded test run still reaches its AddRef: without
            // PSO_RELEASE_LOCKS it interleaves here; with them it blocks and this wait runs out)
            let race_deadline = Instant::now() + Duration::from_millis(250);
            while !g.b_interleaved_during_probe {
                let Some(rem) = race_deadline.checked_duration_since(Instant::now()) else { break };
                g = f.hook.1.wait_timeout(g, rem).unwrap().0;
            }
            g.a_in_probe = false;
        }
        if n == 0 {
            let addr = this as usize;
            f.saw_cleared_before_zero.store(!LIVE_NATIVE_PSOS.contains(addr), Ordering::SeqCst);
            note_live_pso(addr, NativePsoKind::Graphics, 9001);
        }
        n
    }
    let mut orig = [0usize; 12];
    orig[0] = qi as usize;
    orig[1] = add_ref as usize;
    orig[2] = release as usize;
    let _class_cleanup = MockClassCleanup(orig.as_ptr() as usize);

    let fake = Box::new(FakePso {
        vt: orig.as_ptr(),
        refs: AtomicUsize::new(2),
        a_thread: std::thread::current().id(),
        a_probe_done: AtomicBool::new(false),
        saw_cleared_before_zero: AtomicBool::new(false),
        hook: (Mutex::new(Hook { a_in_probe: false, b_entering: false, b_interleaved_during_probe: false }), Condvar::new()),
    });
    let raw = &*fake as *const FakePso as *mut c_void;
    let addr = raw as usize;
    let adopted = unsafe { adopt_library_pso(ID3D12PipelineState::from_raw(raw)) } as usize;
    note_live_pso(addr, NativePsoKind::Compute, 4096);

    let hook_ref = &fake.hook;
    let a_done = &fake.a_probe_done;
    std::thread::scope(|s| {
        s.spawn(move || {
            {
                // (A may have given up on B already: then B goes on instead of waiting for good)
                let mut g = hook_ref.0.lock().unwrap();
                let deadline = Instant::now() + Duration::from_secs(10);
                while !g.a_in_probe && !a_done.load(Ordering::SeqCst) {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else { break };
                    g = hook_ref.1.wait_timeout(g, rem).unwrap().0;
                }
                g.b_entering = true;
                hook_ref.1.notify_all();
            }
            drop(unsafe { ID3D12PipelineState::from_raw(adopted as *mut c_void) });
        });
        // Main thread is Thread A: enters pso_release first and pauses after its 3 -> 2 probe.
        drop(unsafe { ID3D12PipelineState::from_raw(adopted as *mut c_void) });
    });

    assert_eq!(fake.refs.load(Ordering::SeqCst), 0);
    assert!(
        !fake.hook.0.lock().unwrap().b_interleaved_during_probe,
        "Thread B must block on PSO_RELEASE_LOCKS instead of interleaving its probe with Thread A"
    );
    assert!(
        fake.saw_cleared_before_zero.load(Ordering::SeqCst),
        "LIVE_NATIVE_PSOS must be cleared before final Release reaches 0 under concurrent last-two Releases"
    );
    assert_eq!(
        LIVE_NATIVE_PSOS.get(addr),
        Some((NativePsoKind::Graphics, 9001)),
        "new PSO at reused address must keep its LIVE_NATIVE_PSOS entry"
    );
    forget_live_pso(addr);
}

/// Real `ID3D12PipelineLibrary::LoadComputePipeline` round-trip through `adopt_library_pso`:
/// verifies adoption works on an actual driver COM pipeline object and cleans up on `Release`.
#[test]
fn pipeline_library_loaded_compute_pso_is_adopted_and_cleaned_up_on_release() {
    use crate::gpu::recomp;
    use crate::shaders::pipeline_library::NativeLibrary;
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Dxgi::*;

    if let Err(reason) = recomp::dxc::location() {
        return recomp::runner::skip_test(&format!("no DXC: {reason}"));
    }
    let dev = match unsafe {
        CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0))
            .map_err(|e| e.to_string())
            .and_then(|factory| {
                let sel = crate::gpu::adapter::Selector::from_env_or("auto");
                if sel == crate::gpu::adapter::Selector::Warp {
                    let warp: IDXGIAdapter = factory.EnumWarpAdapter().map_err(|e| e.to_string())?;
                    crate::gpu::adapter::LEVELS
                        .iter()
                        .find_map(|&lvl| crate::gpu::agility::create_device(&warp, lvl).ok())
                        .ok_or_else(|| "D3D12 device (WARP)".to_string())
                } else {
                    let candidates = crate::gpu::adapter::candidates(&factory, &sel);
                    if candidates.is_empty() {
                        return Err(crate::gpu::adapter::no_match(&factory, &sel));
                    }
                    crate::gpu::adapter::create_device(&factory, &candidates).map(|c| c.device)
                }
            })
    } {
        Ok(dev) => dev,
        Err(reason) => return recomp::runner::skip_test(&format!("no D3D12 device: {reason}")),
    };
    if !NativeLibrary::supported(&dev) {
        return recomp::runner::skip_test("adapter does not support D3D12 pipeline libraries");
    }
    let source = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { output.Store(0, 7); }
"#;
    let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).expect("DXC compile");
    let root: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, &dxil) }.expect("root signature");
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
        ..Default::default()
    };
    let created: ID3D12PipelineState = unsafe { dev.CreateComputePipelineState(&desc) }.expect("compute PSO");
    let library = NativeLibrary::empty(&dev).expect("empty library");
    library.store("adopt-test-cs", &created).expect("store PSO");
    let bytes = library.serialize().expect("serialize library");
    let reopened = NativeLibrary::open(&dev, bytes).expect("reopen library");
    let loaded = reopened.load_compute("adopt-test-cs", &desc).expect("load compute PSO");

    let raw = unsafe { adopt_library_pso(loaded) };
    let addr = raw as usize;
    assert!(unsafe { is_adopted(raw) }, "reopened library PSO must be adopted");
    note_live_pso(addr, NativePsoKind::Compute, dxil.len());
    note_pso_rs(raw, root.as_raw());
    TRANSLATED_COMPUTE.insert(addr, ());
    assert!(LIVE_NATIVE_PSOS.contains(addr));

    // Final COM Release through the adopted vtable runs pso_release -> forget_pso.
    drop(unsafe { ID3D12PipelineState::from_raw(raw) });
    assert!(!is_translated_compute(addr), "library PSO Release must clear TRANSLATED_COMPUTE");
    assert_eq!(pso_root_signature_exact(addr), None, "library PSO Release must clear PSO_RS");
    assert!(!LIVE_NATIVE_PSOS.contains(addr), "library PSO Release must clear LIVE_NATIVE_PSOS");
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
}

#[test]
fn live_native_pso_stats_tracks_kinds_and_formats_line() {
    // Pure formatting check independent of parallel tests.
    let mut snap = LivePsoStats::default();
    snap.by_kind[NativePsoKind::Compute as usize] = LivePsoKindStats { count: 10, dxil_bytes: 2 << 20 };
    snap.by_kind[NativePsoKind::SplitPiece as usize] = LivePsoKindStats { count: 4, dxil_bytes: 512 << 10 };
    snap.by_kind[NativePsoKind::Graphics as usize] = LivePsoKindStats { count: 20, dxil_bytes: 1 << 20 };
    snap.by_kind[NativePsoKind::TwoPassMesh as usize] = LivePsoKindStats { count: 5, dxil_bytes: 256 << 10 };
    snap.by_kind[NativePsoKind::TwoPassCompute as usize] = LivePsoKindStats { count: 5, dxil_bytes: 768 << 10 };
    snap.by_kind[NativePsoKind::DirectMesh as usize] = LivePsoKindStats { count: 3, dxil_bytes: 512 << 10 };
    snap.by_kind[NativePsoKind::StandIn as usize] = LivePsoKindStats { count: 2, dxil_bytes: 0 };
    assert_eq!(snap.total_count(), 49);
    assert_eq!(snap.total_dxil_bytes(), 5 << 20);
    let line = snap.line();
    assert!(line.contains("native PSOs alive: 49 (5.0 MiB DXIL)"), "{line}");
    assert!(line.contains("compute 10 (2.0 MiB)"), "{line}");
    assert!(line.contains("split 4 (0.5 MiB)"), "{line}");
    assert!(line.contains("graphics 20 (1.0 MiB)"), "{line}");
    assert!(line.contains("two-pass mesh 5 (0.2 MiB)"), "{line}");
    assert!(line.contains("two-pass compute 5 (0.8 MiB)"), "{line}");
    assert!(line.contains("direct mesh 3 (0.5 MiB)"), "{line}");
    assert!(line.contains("stand-in 2 (0.0 MiB)"), "{line}");

    // Live table insert / overwrite / forget_pso / forget_live_pso round-trip on unique addresses.
    let a = 0x7E57_A101usize;
    let b = 0x7E57_A102usize;
    note_live_pso(a, NativePsoKind::Graphics, 4096);
    note_live_pso(a, NativePsoKind::TwoPassMesh, 8192);
    note_live_pso(b, NativePsoKind::TwoPassCompute, 16384);
    assert_eq!(LIVE_NATIVE_PSOS.get(a), Some((NativePsoKind::TwoPassMesh, 8192)));
    assert_eq!(LIVE_NATIVE_PSOS.get(b), Some((NativePsoKind::TwoPassCompute, 16384)));
    forget_pso(a);
    forget_live_pso(b);
    assert!(!LIVE_NATIVE_PSOS.contains(a));
    assert!(!LIVE_NATIVE_PSOS.contains(b));
}
