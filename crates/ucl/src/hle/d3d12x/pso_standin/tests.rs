use super::*;

thread_local! {
    /// Some: the driver pipelines `let_go` would hold, kept here instead
    pub(super) static LET_GO: std::cell::RefCell<Option<Vec<usize>>> = const { std::cell::RefCell::new(None) };
}

/// What `let_go` was given on this thread since the last call (and keeps it from now on).
fn let_go_taken() -> Vec<usize> {
    LET_GO.with(|l| l.borrow_mut().replace(Vec::new()).unwrap_or_default())
}

/// A COM object that counts its references and has one interface.
#[repr(C)]
struct Counted {
    vtable: *const usize,
    refs: AtomicU32,
}

const KNOWN: GUID = GUID::from_u128(0x765a30f3_f624_4c6f_a828_ace948622445);

unsafe extern "system" fn qi(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if *riid != KNOWN {
        *ppv = std::ptr::null_mut();
        return 0x8000_4002u32 as HRESULT;
    }
    up(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn up(this: *mut c_void) -> u32 {
    (*(this as *const Counted)).refs.fetch_add(1, Ordering::AcqRel) + 1
}
unsafe extern "system" fn down(this: *mut c_void) -> u32 {
    (*(this as *const Counted)).refs.fetch_sub(1, Ordering::AcqRel) - 1
}

fn counted() -> &'static Counted {
    let v: &'static [usize; 3] = Box::leak(Box::new([qi as usize, up as usize, down as usize]));
    Box::leak(Box::new(Counted { vtable: v.as_ptr(), refs: AtomicU32::new(1) }))
}

fn at(c: &Counted) -> usize {
    c as *const _ as usize
}

fn refs(c: &Counted) -> u32 {
    c.refs.load(Ordering::Acquire)
}

fn key(rs: &Counted, state: u8) -> Key {
    Key { device: 1, root_signature: at(rs), kind: 0, state: vec![state] }
}

#[test]
fn pipelines_of_one_key_share_a_driver_pipeline_while_one_of_them_lives() {
    let (rs, a, b) = (counted(), counted(), counted());
    let_go_taken();
    unsafe {
        let (s1, d1) = shell(key(rs, 1), || Ok(at(a))).unwrap();
        let (s2, d2) = shell(key(rs, 1), || panic!("made again")).unwrap();
        assert_ne!(s1, s2, "the title's objects are its own");
        assert_eq!((d1, d2), (at(a), at(a)));
        let (s3, d3) = shell(key(rs, 2), || Ok(at(b))).unwrap();
        assert_eq!(d3, at(b), "another state, another pipeline");
        assert_eq!(refs(rs), 3, "the root signature is held by each driver pipeline");
        assert_eq!(release(s1), 0);
        assert_eq!(refs(a), 1, "still stands in for the second");
        assert_eq!(let_go_taken(), Vec::<usize>::new(), "still stands in for the second");
        assert_eq!(release(s2), 0);
        // lists in flight may bind it: let go (held until the queues are past them), not
        // released here
        assert_eq!((refs(a), refs(rs)), (1, 2), "the root signature goes with the last");
        assert_eq!(let_go_taken(), vec![at(a)], "the pipeline is let go with the last");
        unref(at(a));
        assert_eq!(refs(a), 0, "gone with the last");
        let c = counted();
        let (s4, d4) = shell(key(rs, 1), || Ok(at(c))).unwrap();
        assert_eq!(d4, at(c), "made again when none of its key is alive");
        release(s3);
        release(s4);
        assert_eq!(refs(rs), 1);
        assert_eq!(let_go_taken(), vec![at(b), at(c)]);
        assert_eq!(shell(key(rs, 9), || Err(E_INVALIDARG)).err(), Some(E_INVALIDARG));
        assert_eq!(refs(rs), 1);
        assert_eq!(let_go_taken(), Vec::<usize>::new(), "nothing made, nothing let go");
    }
    LET_GO.with(|l| l.borrow_mut().take());
}

/// The driver pipeline of a key's last shell goes through `late_release`: released once the
/// queues are past the lists that may bind it (at once with `UCL_LATE_RELEASE=0`).
#[test]
fn a_driver_pipeline_let_go_is_released_once_the_queues_are_past_it() {
    let (rs, a) = (counted(), counted());
    unsafe {
        let (s, _) = shell(key(rs, 5), || Ok(at(a))).unwrap();
        assert_eq!(release(s), 0);
    }
    assert_eq!(refs(rs), 1);
    // (a queue UCL knows of may still be busy: the batch waits for its fence)
    let start = std::time::Instant::now();
    while refs(a) != 0 && start.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(refs(a), 0, "released once the queues are past");
}

#[test]
fn a_shell_has_the_drivers_interfaces_and_its_own_references_and_private_data() {
    let (rs, a, held) = (counted(), counted(), counted());
    unsafe {
        let (s, _) = shell(key(rs, 3), || Ok(at(a))).unwrap();
        let (other, _) = shell(key(rs, 3), || panic!("made again")).unwrap();
        let mut out = std::ptr::null_mut();
        assert_eq!(query_interface(s, &KNOWN, &mut out), S_OK);
        assert_eq!(out, s, "the title keeps its object");
        assert_eq!(refs(a), 1, "the driver's is not handed out");
        assert_eq!(release(s), 1);
        assert!(query_interface(s, &GUID::from_u128(7), &mut out) < 0 && out.is_null());

        let id = GUID::from_u128(0x1234);
        let mut n = 99u32;
        assert_eq!(get_private_data(s, &id, &mut n, std::ptr::null_mut()), DXGI_ERROR_NOT_FOUND);
        assert_eq!(n, 0);
        assert_eq!(set_private_data(s, &id, 3, [1u8, 2, 3].as_ptr()), S_OK);
        let mut buf = [0u8; 8];
        n = 2;
        assert_eq!(get_private_data(s, &id, &mut n, buf.as_mut_ptr()), DXGI_ERROR_MORE_DATA);
        assert_eq!(n, 3);
        assert_eq!(get_private_data(s, &id, &mut n, buf.as_mut_ptr()), S_OK);
        assert_eq!(&buf[..3], &[1, 2, 3]);
        assert_eq!(get_private_data(other, &id, &mut n, buf.as_mut_ptr()), DXGI_ERROR_NOT_FOUND, "another object's data is its own");
        assert_eq!(set_private_data_interface(s, &id, at(held)), S_OK);
        n = 8;
        assert_eq!(get_private_data(s, &id, &mut n, buf.as_mut_ptr()), S_OK);
        assert_eq!((usize::from_le_bytes(buf), refs(held)), (at(held), 3), "handed out with a reference");
        assert_eq!(set_private_data(s, &id, 0, std::ptr::null()), S_OK);
        assert_eq!(refs(held), 2, "removed");
        assert_eq!(set_private_data_interface(s, &id, at(held)), S_OK);
        release(s);
        assert_eq!(refs(held), 2, "let go with the object");
        let_go_taken();
        release(other);
        assert_eq!(let_go_taken(), vec![at(a)]);
        unref(at(a));
        assert_eq!(refs(a), 0);
    }
    LET_GO.with(|l| l.borrow_mut().take());
}

#[test]
fn concurrent_shell_miss_reuses_winner_and_releases_loser_pipeline() {
    let (rs, p1, p2, barrier) = (counted(), counted(), counted(), Arc::new(std::sync::Barrier::new(2)));
    let k = key(rs, 41);
    // (the winner's pipeline is let go with the last shell: kept here, not held)
    let_go_taken();
    let run = |p: usize| {
        let (b, k) = (barrier.clone(), k.clone());
        std::thread::spawn(move || unsafe { let (s, d) = shell(k, || { b.wait(); Ok(p) }).unwrap(); (s as usize, d) })
    };
    let (t1, t2) = (run(at(p1)), run(at(p2)));
    let ((s1, d1), (s2, d2)) = (t1.join().unwrap(), t2.join().unwrap());
    assert!(s1 != s2 && d1 == d2);
    let (winner, loser) = if d1 == at(p1) { (p1, p2) } else { (p2, p1) };
    assert_eq!((refs(winner), refs(loser), refs(rs)), (1, 0, 2));
    unsafe { release(s1 as *mut c_void); release(s2 as *mut c_void); }
    assert_eq!(let_go_taken(), vec![at(winner)]);
    unsafe { unref(at(winner)) };
    assert_eq!((refs(p1), refs(p2), refs(rs)), (0, 0, 1));
    LET_GO.with(|l| l.borrow_mut().take());
}

#[test]
fn query_interface_rejects_secondary_interfaces_and_zeroes_out_on_null_riid() {
    const SECONDARY: GUID = GUID::from_u128(0xdead_beef_1234_5678_9abc_def0_1122_3344);
    #[repr(C)]
    struct Multi { vtable: *const usize, refs: AtomicU32, tearoff: *const Counted }
    unsafe extern "system" fn multi_qi(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
        let m = &*(this as *const Multi);
        if *riid == IUnknown::IID && !m.tearoff.is_null() { up(m.tearoff as *mut c_void); *ppv = m.tearoff as *mut c_void; return S_OK; }
        if is_pipeline_iid(&*riid) || *riid == SECONDARY { up(this); *ppv = this; return S_OK; }
        *ppv = std::ptr::null_mut();
        E_NOINTERFACE
    }
    let mk = |t: *const Counted| -> &'static Multi {
        let v: &'static [usize; 3] = Box::leak(Box::new([multi_qi as usize, up as usize, down as usize]));
        Box::leak(Box::new(Multi { vtable: v.as_ptr(), refs: AtomicU32::new(1), tearoff: t }))
    };
    let (rs, primary, tearoff) = (counted(), mk(std::ptr::null()), counted());
    let tear_host = mk(tearoff as *const Counted);
    unsafe {
        let (s, _) = shell(key(rs, 42), || Ok(primary as *const Multi as usize)).unwrap();
        let mut out = s;
        assert_eq!((query_interface(s, std::ptr::null(), &mut out), out.is_null()), (E_INVALIDARG, true));
        for iid in [IUnknown::IID, ID3D12Object::IID, ID3D12DeviceChild::IID, ID3D12Pageable::IID, ID3D12PipelineState::IID] {
            out = std::ptr::null_mut();
            assert_eq!((query_interface(s, &iid, &mut out), out, primary.refs.load(Ordering::Acquire)), (S_OK, s, 1));
            assert_eq!(release(s), 1);
        }
        out = s;
        assert_eq!((query_interface(s, &SECONDARY, &mut out), out.is_null(), primary.refs.load(Ordering::Acquire)), (E_NOINTERFACE, true, 1));
        release(s);
        let (s2, _) = shell(key(rs, 43), || Ok(tear_host as *const Multi as usize)).unwrap();
        out = std::ptr::null_mut();
        assert_eq!((query_interface(s2, &IUnknown::IID, &mut out), out, refs(tearoff)), (S_OK, s2, 1));
        assert_eq!(release(s2), 1);
        out = s2;
        assert_eq!((query_interface(s2, &SECONDARY, &mut out), out.is_null(), refs(tearoff)), (E_NOINTERFACE, true, 1));
        release(s2);
    }
}

#[test]
fn query_interface_on_real_d3d12_pipeline_accepts_hierarchy_and_rejects_other() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::*;
    let Ok(dxil) = crate::gpu::recomp::dxc::compile("[RootSignature(\"\")][numthreads(1,1,1)] void main() {}", "main", "cs_6_0", &[]) else {
        return crate::gpu::recomp::runner::skip_test("no DXC");
    };
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let Ok(f) = CreateDXGIFactory1::<IDXGIFactory4>() else { return crate::gpu::recomp::runner::skip_test("no GPU or WARP"); };
            let Ok(w) = f.EnumWarpAdapter::<IDXGIAdapter>() else { return crate::gpu::recomp::runner::skip_test("no GPU or WARP"); };
            if D3D12CreateDevice(&w, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() { return crate::gpu::recomp::runner::skip_test("no GPU or WARP"); }
        }
        let dev = dev.unwrap();
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).unwrap();
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&desc).unwrap();
        let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
        let pso_raw = pso.into_raw() as usize;
        let k = Key { device: dev.as_raw() as usize, root_signature: rs.as_raw() as usize, kind: 1, state: vec![0x51] };
        let (s, _) = shell(k, || Ok(pso_raw)).unwrap();
        for iid in [IUnknown::IID, ID3D12Object::IID, ID3D12DeviceChild::IID, ID3D12Pageable::IID, ID3D12PipelineState::IID] {
            let mut out = std::ptr::null_mut();
            assert_eq!(query_interface(s, &iid, &mut out), S_OK, "real pipeline QI failed for {iid:?}");
            assert_eq!(out, s);
            assert_eq!(release(s), 1);
        }
        let mut out = s;
        assert_eq!(query_interface(s, &ID3D12DebugCommandList::IID, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(release(s), 0);
    }
}

#[test]
fn set_private_data_validation_and_per_shell_set_name() {
    let (rs, a, id) = (counted(), counted(), GUID::from_u128(0x5678));
    unsafe {
        let (s1, _) = shell(key(rs, 44), || Ok(at(a))).unwrap();
        let (s2, _) = shell(key(rs, 44), || panic!("shared")).unwrap();
        assert_eq!((set_private_data(s1, &id, 3, [4u8, 5, 6].as_ptr()), set_private_data(s1, &id, 4, std::ptr::null())), (S_OK, E_INVALIDARG));
        let (mut buf, mut n) = ([0u8; 16], 16u32);
        assert_eq!((get_private_data(s1, &id, &mut n, buf.as_mut_ptr()), n, &buf[..3]), (S_OK, 3, &[4, 5, 6][..]));
        assert_eq!(set_private_data(s1, &id, 0, [9u8].as_ptr()), S_OK);
        n = 16; assert_eq!(get_private_data(s1, &id, &mut n, buf.as_mut_ptr()), DXGI_ERROR_NOT_FOUND);
        let name: Vec<u16> = "sky\0".encode_utf16().collect();
        assert_eq!((set_name(s1, std::ptr::null()), set_name(s1, name.as_ptr()), set_name(s1, std::ptr::null())), (E_INVALIDARG, S_OK, E_INVALIDARG));
        n = 16; assert_eq!((get_private_data(s1, &WKPDID_D3DDebugObjectNameW, &mut n, buf.as_mut_ptr()), n, &buf[..8]), (S_OK, 8, &[b's', 0, b'k', 0, b'y', 0, 0, 0][..]));
        n = 16; assert_eq!(get_private_data(s2, &WKPDID_D3DDebugObjectNameW, &mut n, buf.as_mut_ptr()), DXGI_ERROR_NOT_FOUND);
        release(s1); release(s2);
    }
}

fn wait_for_standin_waiters(k: &Key, waiters: usize) {
    // Owner ticket and table each hold one reference.
    let stop = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while join::users(k) < 2 + waiters {
        assert!(std::time::Instant::now() < stop, "no waiting caller");
        std::thread::yield_now();
    }
}

#[test]
fn shared_misses_publish_the_same_pipeline_and_keep_it_alive_only_for_waiters() {
    let (rs, pipe) = (counted(), counted());
    let k = key(rs, 110);
    let_go_taken();
    let join::Claim::Owner(ticket) = join::claim(&k, join::LIMIT) else { panic!() };
    let threads: Vec<_> = (0..5).map(|_| {
        let k = k.clone();
        std::thread::spawn(move || {
            let (result, ticket) = join::probe(&k, std::time::Duration::from_secs(10));
            assert!(ticket.is_none());
            result.unwrap()
        })
    }).collect();
    wait_for_standin_waiters(&k, threads.len());
    let item = Arc::new(Shared { pipeline: at(pipe), root_signature: 0 });
    let weak = Arc::downgrade(&item);
    ticket.publish(&item);
    drop(item);
    assert_eq!(join::users(&k), 0);
    let shares: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert!(shares.iter().all(|s| Weak::ptr_eq(&weak, &Arc::downgrade(s))));
    assert_eq!(weak.strong_count(), shares.len());
    drop(shares);
    assert!(weak.upgrade().is_none());
    assert_eq!(let_go_taken(), vec![at(pipe)]);
    unsafe { unref(at(pipe)) };
    LET_GO.with(|l| l.borrow_mut().take());
}

#[test]
fn shared_misses_do_not_wait_for_callbacks_or_mix_keys() {
    let k = key(counted(), 111);
    let join::Claim::Owner(first) = join::claim(&k, join::LIMIT) else { panic!() };
    assert!(matches!(join::claim(&k, join::LIMIT), join::Claim::Independent));
    let thread_key = k.clone();
    std::thread::spawn(move || {
        let k = thread_key;
        for other in [
            Key { kind: 1, ..k.clone() },
            Key { device: 2, ..k.clone() },
            Key { root_signature: 0, ..k.clone() },
            Key { state: vec![111, 0], ..k.clone() },
        ] {
            assert!(matches!(join::claim(&other, join::LIMIT), join::Claim::Owner(_)));
        }
        assert!(matches!(join::claim(&k, std::time::Duration::ZERO), join::Claim::Independent));
    }).join().unwrap();
    assert_eq!(join::users(&k), 2);
    drop(first);
    assert_eq!(join::users(&k), 0);
}

#[test]
fn failed_shared_maker_releases_all_waiters_and_allows_retry() {
    let k = key(counted(), 112);
    let join::Claim::Owner(first) = join::claim(&k, join::LIMIT) else { panic!() };
    let other = k.clone();
    let t = std::thread::spawn(move || {
        matches!(join::claim(&other, std::time::Duration::from_secs(10)), join::Claim::Independent)
    });
    wait_for_standin_waiters(&k, 1);
    drop(first);
    assert!(t.join().unwrap());
    assert!(matches!(join::claim(&k, join::LIMIT), join::Claim::Owner(_)));
    assert_eq!(join::users(&k), 0);
}

#[test]
fn shared_miss_rechecks_normal_cache_after_claim() {
    let (rs, pipe) = (counted(), counted());
    let k = key(rs, 113);
    let_go_taken();
    unsafe {
        let (s, d) = shell(k.clone(), || Ok(at(pipe))).unwrap();
        let (r, claim) = join::probe(&k, join::LIMIT);
        let object = r.unwrap();
        assert_eq!(object.pipeline, d);
        claim.unwrap().publish(&object);
        assert_eq!(release(s), 0);
        assert_eq!(refs(rs), 2);
        drop(object);
        assert_eq!(refs(rs), 1);
        assert_eq!(let_go_taken(), vec![d]);
        unref(d);
    }
    LET_GO.with(|l| l.borrow_mut().take());
}

#[test]
fn shared_maker_may_reenter_the_same_shell_and_lose_the_race() {
    let (rs, first, second) = (counted(), counted(), counted());
    let k = key(rs, 114);
    let_go_taken();
    unsafe {
        let mut inner = None;
        let (outer, d) = shell(k.clone(), || {
            inner = Some(shell(k.clone(), || Ok(at(second)))?);
            Ok(at(first))
        }).unwrap();
        let (other, second_d) = inner.unwrap();
        assert_ne!(other, outer);
        assert_eq!((second_d, d), (at(second), at(second)));
        assert_eq!(join::users(&k), 0);
        assert_eq!((refs(first), refs(second), refs(rs)), (0, 1, 2));
        release(outer);
        release(other);
        assert_eq!(let_go_taken(), vec![d]);
        unref(d);
        assert_eq!(refs(rs), 1);
    }
    LET_GO.with(|l| l.borrow_mut().take());
}
