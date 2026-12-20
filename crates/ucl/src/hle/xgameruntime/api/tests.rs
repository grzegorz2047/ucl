#![cfg(feature = "t-core-host")]
use super::*;
use std::sync::atomic::AtomicU32;

unsafe fn query(c: Guid, i: Guid) -> (HRESULT, *mut c_void) {
    let mut o = std::ptr::null_mut();
    (QueryApiImpl(&c, &i, &mut o), o)
}

unsafe fn slot<T>(o: *mut c_void, k: usize) -> T {
    std::mem::transmute_copy(&*(*(o as *const *const usize)).add(k))
}

static DONE: AtomicU32 = AtomicU32::new(0);
unsafe extern "system" fn done(_b: *mut XAsyncBlock) {
    DONE.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn guids_format_like_the_registry() {
    assert_eq!(XUSER.to_string(), "01acd177-91f9-4763-a38e-ccbb55ce32e0");
    let b: [u8; 16] = unsafe { std::mem::transmute(XUSER) };
    assert_eq!(&b[..4], &[0x77, 0xd1, 0xac, 0x01]);
}

fn slot_in_table(name: &str) -> (Guid, Guid, usize) {
    table().find(|r| r.0 == name).map(|r| (r.1, r.2, r.3)).unwrap_or_else(|| panic!("{name} not in the GDK table"))
}

/// UCL's objects follow the GDK table: every implemented function is in its class; one
/// vtable for the interface versions that share slots, its own for the gamertag one; an
/// interface id the table does not know gets the main vtable. The table agrees with the
/// slots the thunks in the game's DLLs use (argument / result widths, see HANDOFF).
#[test]
fn vtables_follow_the_gdk_table() {
    for c in classes() {
        for (f, _) in c.impls.iter().map(|x| (x.0, x.1)).chain(c.forward.iter().map(|f| (*f, 0))) {
            assert_eq!(slot_in_table(f).0, c.clsid, "{f} is not a {} function", c.name);
        }
    }
    // slots the game's own thunks call (libHttpClient.GDK / XCurl), matched by signature
    for (f, slot) in [
        ("XUserAddAsync", 7),
        ("XUserGetState", 14),
        ("XUserCheckPrivilege", 20),
        ("XUserUnregisterForChangeEvent", 34),
        ("XUserIsStoreUser", 42),
        ("XGameSaveCreateContainer", 16),
        ("XGameSaveCloseContainer", 17),
        ("XGameSaveReadBlobData", 20),
        ("XPackageInstallChunksAsync", 16),
        ("XPackageEnumeratePackages", 39),
        ("XPersistentLocalStorageGetPath", 4),
        ("XSystemGetAppSpecificDeviceId", 5),
        ("XGameGetXboxTitleId", 3),
        ("XAsyncBegin", 7),
        ("XTaskQueueCreate", 12),
    ] {
        assert_eq!(slot_in_table(f).2, slot, "{f}");
    }
    let main = own(&XUSER, &XUSER).unwrap();
    assert!(std::ptr::eq(own(&XUSER, &g(0x26f3c674_a2fe_44fa_b6c4_a323bc94ff53)).unwrap(), main), "a later XUser interface: the same vtable");
    assert!(std::ptr::eq(own(&XUSER, &g(0x5131d685_4394_4ee6_8c18_bfb5d4aef1ff)).unwrap(), main));
    let gt = own(&XUSER, &XUSER_GAMERTAG_IID).unwrap();
    assert!(!std::ptr::eq(gt, main), "XUserGetGamertag has its own vtable");
    assert_eq!(gt.targets[3], XUserGetGamertag as usize);
    assert_eq!(main.targets[7], XUserAddAsync as usize);
    let pkg = own(&XPACKAGE, &XPACKAGE_OLD_IID).expect("an XPackage interface id the table does not know");
    assert!(pkg.iface.main);
    assert_eq!(pkg.targets[slot_in_table("XPackageEnumeratePackages").2], enumerate_packages as usize);
    let pls = own(&XPLS, &g(0x41a4e10c_5a7e_41d9_8c37_37bde62a07d6)).expect("persistent local storage is UCL's");
    assert_eq!(pls.targets[4], XPersistentLocalStorageGetPath as usize);
    assert!(own(&XSTORE, &XSTORE).is_none());
    assert!(returns_bool("XUserIsStoreUser") && returns_bool("XPackageUnregisterPackageInstalled") && !returns_bool("XUserGetState"));
}

/// The offline gamer picture is a valid PNG: chunk CRCs, size, pixels.
#[test]
fn gamer_picture_is_a_png() {
    let p = png_square(5, [1, 2, 3]);
    assert_eq!(&p[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let (mut at, mut chunks) = (8, Vec::new());
    while at < p.len() {
        let n = u32::from_be_bytes(p[at..at + 4].try_into().unwrap()) as usize;
        let body = &p[at + 4..at + 8 + n];
        let crc = u32::from_be_bytes(p[at + 8 + n..at + 12 + n].try_into().unwrap());
        // CRC-32 (zlib's): the same check the chunk carries
        let mut c = !0u32;
        for &b in body {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        assert_eq!(!c, crc);
        chunks.push((body[..4].to_vec(), body[4..].to_vec()));
        at += 12 + n;
    }
    let names: Vec<&[u8]> = chunks.iter().map(|c| c.0.as_slice()).collect();
    assert_eq!(names, [&b"IHDR"[..], b"IDAT", b"IEND"]);
    assert_eq!(&chunks[0].1, &[0, 0, 0, 5, 0, 0, 0, 5, 8, 2, 0, 0, 0]);
    let rows = miniz_oxide::inflate::decompress_to_vec_zlib(&chunks[1].1).unwrap();
    assert_eq!(rows.len(), 5 * 16);
    assert!(rows.chunks(16).all(|r| r[0] == 0 && r[1..].chunks(3).all(|px| px == [1, 2, 3])));
    // the CRC of IEND is the well-known one
    assert_eq!(&p[p.len() - 4..], &[0xAE, 0x42, 0x60, 0x82]);
}

/// The default communications endpoint: Windows' (or not found without an audio device);
/// a short buffer gets the size it needs.
#[test]
fn default_audio_endpoint_is_windows_default() {
    unsafe {
        let mut used = 0usize;
        let hr = default_audio_endpoint(0, 0, 0, std::ptr::null_mut(), &mut used);
        if hr == crate::util::E_NOT_FOUND {
            println!("no audio endpoint – skipping");
            return;
        }
        assert_eq!(hr, crate::util::E_NOT_SUFFICIENT_BUFFER);
        let mut w = vec![0u16; used];
        assert_eq!(default_audio_endpoint(0, 0, w.len(), w.as_mut_ptr(), &mut used), S_OK);
        let id = String::from_utf16_lossy(&w[..used - 1]);
        assert!(
            id.starts_with('{') && id.contains("}.{"),
            "a render endpoint id: {id}"
        );
        assert_eq!(default_audio_endpoint(0, 2, 0, std::ptr::null_mut(), &mut used), E_INVALIDARG);
    }
}

/// A system runtime that refuses to initialise (0x80073cfc on a PC whose Gaming Services do
/// not run) is not used: XAsync and XAccessibility are UCL's, as on a PC without the DLL. The
/// refusal is forced (`FORCED_INIT`): the runtime on the test machine initialises.
#[test]
fn a_system_runtime_that_refuses_to_initialise_is_not_used() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if pc().is_none() {
        println!("no system xgameruntime.dll – skipping");
        return;
    }
    // the other tests in this process see an initialised runtime again
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED_INIT.store(0, Ordering::Release);
            PC_INIT_FAILED.store(false, Ordering::Release);
        }
    }
    let _r = Restore;
    unsafe {
        FORCED_INIT.store(0x80073cfcu32 as i32, Ordering::Release);
        assert_eq!(InitializeApiImplEx2(0x6336_0000_2712, 0x65f4_0000_1edd, 2, std::ptr::null_mut()), S_OK);
        let (hr, xa) = query(XASYNC, XASYNC);
        assert_eq!((hr, xa as usize), (S_OK, ucl_xasync_object() as *const Obj as usize), "XAsync is UCL's");
        let (hr, acc) = query(XACCESSIBILITY, XACCESSIBILITY);
        assert_eq!((hr, acc as usize), (S_OK, ucl_xaccessibility_object() as *const Obj as usize), "XAccessibility is UCL's");
        assert_eq!(fallback_reason(), "the system xgameruntime.dll refused to initialise");
    }
}

/// The thunk protocol end to end on the PC runtime: XUser and XGameSave are UCL's objects,
/// their async calls complete on the PC runtime's task queues; XStore is refused; XAsync
/// comes from the PC runtime.
#[test]
fn thunk_protocol_with_ucl_objects_on_pc_queues() {
let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::TOKENS_HERE.with(|t| t.set(Some(true)));
    if pc().is_none() {
        println!("no system xgameruntime.dll – skipping");
        return;
    }
    unsafe {
        assert_eq!(InitializeApiImplEx2(0x6336_0000_2712, 0x65f4_0000_1edd, 2, std::ptr::null_mut()), S_OK);
        assert_eq!(query(XSTORE, XSTORE).0, REGDB_E_CLASSNOTREG);
        let (hr, xa) = query(XASYNC, XASYNC);
        assert!(hr >= 0 && !xa.is_null(), "XAsync from PC: {hr:#x}");
        let get_status: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, bool) -> HRESULT = slot(xa, 3);

        // XUserAddAsync / Result through the vtable, completed on the PC process queue
        let (hr, u) = query(XUSER, g(0x26f3c674_a2fe_44fa_b6c4_a323bc94ff53));
        assert_eq!(hr, S_OK);
        let add: unsafe extern "system" fn(*mut c_void, u32, *mut XAsyncBlock) -> HRESULT = slot(u, 7);
        let result: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut *mut c_void) -> HRESULT = slot(u, 8);
        let mut b: XAsyncBlock = std::mem::zeroed();
        b.callback = done as usize;
        assert_eq!(add(u, 1, &mut b), S_OK);
        assert_eq!(get_status(xa, &mut b, true), S_OK);
        let mut user = std::ptr::null_mut();
        assert_eq!(result(u, &mut b, &mut user), S_OK);
        assert!(!user.is_null());
        let (_, gt) = query(XUSER, XUSER_GAMERTAG_IID);
        let gamertag: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, usize, *mut u8, *mut usize) -> HRESULT = slot(gt, 3);
        let mut buf = [0u8; 64];
        let mut used = 0usize;
        assert_eq!(gamertag(gt, user, 0, 64, buf.as_mut_ptr(), &mut used), S_OK);
        assert!(used > 1);
        // gamer picture (slots 16-18): an async PNG of the requested size
        let (_, pu) = query(XUSER, XUSER);
        let pic: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut XAsyncBlock) -> HRESULT = slot(pu, 16);
        let pic_size: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> HRESULT = slot(pu, 17);
        let pic_result: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, usize, *mut u8, *mut usize) -> HRESULT = slot(pu, 18);
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(pic(pu, user, 1, &mut b), S_OK);
        assert_eq!(get_status(xa, &mut b, true), S_OK);
        let mut n = 0usize;
        assert_eq!(pic_size(pu, &mut b, &mut n), S_OK);
        let mut png = vec![0u8; n];
        assert_eq!(pic_result(pu, &mut b, n, png.as_mut_ptr(), &mut used), S_OK);
        assert_eq!((used, &png[..8], u32::from_be_bytes(png[16..20].try_into().unwrap())), (n, &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A][..], 208));
        // the in-game text entry goes to the PC runtime (its handles stay there)
        let (_, ui) = query(XGAMEUI, g(0xeaf669df_5542_4590_99a3_8dc061f837cc));
        let open = slot_in_table("XGameUiTextEntryOpen").2;
        assert_eq!(*(*(ui as *const *const usize)).add(open), FORWARDS[open] as usize, "TextEntryOpen is forwarded");
        // XUserGetTokenAndSignatureAsync/ResultSize/Result (slots 23-25) complete on PC queues
        let tok_async: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *const u8,
            *const u8,
            usize,
            *const c_void,
            usize,
            *const c_void,
            *mut XAsyncBlock,
        ) -> HRESULT = slot(u, 23);
        let tok_size: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> HRESULT = slot(u, 24);
        let tok_result: unsafe extern "system" fn(
            *mut c_void,
            *mut XAsyncBlock,
            usize,
            *mut c_void,
            *mut *mut XUserGetTokenAndSignatureData,
            *mut usize,
        ) -> HRESULT = slot(u, 25);
        let mut tb: XAsyncBlock = std::mem::zeroed();
        assert_eq!(
            tok_async(u, user, 0, b"GET\0".as_ptr(), b"https://example.invalid/hotfix\0".as_ptr(), 0, std::ptr::null(), 0, std::ptr::null(), &mut tb),
            S_OK
        );
        assert_eq!(get_status(xa, &mut tb, true), S_OK);
        let mut tsz = 0usize;
        assert_eq!(tok_size(u, &mut tb, &mut tsz), S_OK);
        let mut tbuf = vec![0u8; tsz];
        let mut tptr: *mut XUserGetTokenAndSignatureData = std::ptr::null_mut();
        let mut tused = 0usize;
        assert_eq!(tok_result(u, &mut tb, tbuf.len(), tbuf.as_mut_ptr() as *mut c_void, &mut tptr, &mut tused), S_OK);
        assert_eq!(tused, tsz);
        assert_eq!(tptr as *const u8, tbuf.as_ptr());
        assert!(crate::util::from_cstr_ptr((*tptr).token).unwrap().starts_with("XBL3.0 "));
        assert!(!crate::util::from_cstr_ptr((*tptr).signature).unwrap().is_empty());

        // an unimplemented slot answers E_NOTIMPL and is reported
        let ach: unsafe extern "system" fn(*mut c_void) -> HRESULT = slot(ui, slot_in_table("XGameUiShowAchievementsAsync").2);
        assert_eq!(ach(ui), E_NOTIMPL);
        assert!(stats().unimplemented.contains_key("XGameUiShowAchievementsAsync"), "{:?}", stats().unimplemented);

        // XGameSave: provider (async), container, write a blob, read it back (async)
        let (_, s) = query(XGAMESAVE, g(0x1bfff3af_f14a_40a3_8e35_9ada906593f9));
        let init: unsafe extern "system" fn(*mut c_void, *mut c_void, *const u8, bool, *mut XAsyncBlock) -> HRESULT = slot(s, 4);
        let init_r: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut *mut Provider) -> HRESULT = slot(s, 5);
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(init(s, user, c"ucl-thunk-test".as_ptr() as *const u8, false, &mut b), S_OK);
        assert_eq!(get_status(xa, &mut b, true), S_OK);
        let mut p = std::ptr::null_mut();
        assert_eq!(init_r(s, &mut b, &mut p), S_OK);
        let create: unsafe extern "system" fn(*mut c_void, *mut Provider, *const u8, *mut *mut Container) -> HRESULT = slot(s, 16);
        let mut c = std::ptr::null_mut();
        assert_eq!(create(s, p, c"slot".as_ptr() as *const u8, &mut c), S_OK);
        let mut upd = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(c, c"t".as_ptr() as *const u8, &mut upd), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(upd, c"b".as_ptr() as *const u8, b"thunk".as_ptr(), 5), S_OK);
        assert_eq!(XGameSaveSubmitUpdate(upd), S_OK);
        XGameSaveCloseUpdate(upd);
        let read: unsafe extern "system" fn(*mut c_void, *mut Container, *const *const u8, u32, *mut XAsyncBlock) -> HRESULT = slot(s, 21);
        let read_r: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, usize, *mut Blob, *mut u32) -> HRESULT = slot(s, 22);
        let names = [c"b".as_ptr() as *const u8];
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(read(s, c, names.as_ptr(), 1, &mut b), S_OK);
        assert_eq!(get_status(xa, &mut b, true), S_OK);
        let mut size = 0usize;
        assert_eq!(XAsyncGetResultSize(&mut b, &mut size), S_OK);
        let mut out = vec![0u64; size / 8 + 1];
        let mut n = 0u32;
        assert_eq!(read_r(s, &mut b, size, out.as_mut_ptr() as *mut Blob, &mut n), S_OK);
        assert_eq!(n, 1);
        XGameSaveCloseContainer(c);
        XGameSaveCloseProvider(p);

        // persistent local storage is UCL's (the PC runtime fails it for an unpackaged process)
        let (hr, pls) = query(XPLS, g(0x41a4e10c_5a7e_41d9_8c37_37bde62a07d6));
        assert_eq!(hr, S_OK);
        let size: unsafe extern "system" fn(*mut c_void, *mut usize) -> HRESULT = slot(pls, 3);
        let mut n = 0usize;
        assert_eq!(size(pls, &mut n), S_OK);
        assert!(n > 1);
        // completion callbacks run on the PC queue's threads, after the status
        for _ in 0..200 {
            if DONE.load(Ordering::SeqCst) >= 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        super::super::xasync::use_pc(0);
        assert!(DONE.load(Ordering::SeqCst) >= 1, "XAsync completion callback");
    }
}

#[test]
fn legacy_console_iids_map_to_their_own_slots() {
    // SLOTS must cover the full GDK table (highest slot is 83).
    let max_slot = table().map(|r| r.3).max().unwrap_or(0);
    assert!(max_slot < SLOTS, "SLOTS={SLOTS} truncates slot {max_slot}");

    // A slot is compared with the function the main vtable binds to the same name, not with
    // `f as usize`: a function has no single address (`std::ptr::fn_addr_eq`), and the
    // windows-gnu build has two copies of `register_token4`, one in each codegen unit.
    let bound = |o: &Obj, slot: usize, name: &str| {
        assert_eq!(o.iface.names[slot], Some(name), "{} slot {slot}", o.iface.name);
        assert_ne!(o.targets[slot], 0, "{} slot {slot} ({name}) has no function", o.iface.name);
        o.targets[slot]
    };
    let pm = own(&XPACKAGE, &XPACKAGE).expect("XPackage main");
    let main_fn = |name: &str| bound(pm, slot_in_table(name).2, name);

    // XPackage v1 (be3f3e9f): XPackageEnumeratePackages is at slot 28.
    let p1 = own(&XPACKAGE, &XPACKAGE_V1_IID).expect("XPackage v1");
    assert!(!p1.iface.main);
    assert_eq!(bound(p1, 28, "XPackageEnumeratePackages"), main_fn("XPackageEnumeratePackages"));

    // XPackage v2 (f92d8712): EnumeratePackages @ 35, RegisterPackageInstalled @ 36.
    let p2 = own(&XPACKAGE, &XPACKAGE_V2_IID).expect("XPackage v2");
    assert!(!p2.iface.main);
    assert_eq!(bound(p2, 35, "XPackageEnumeratePackages"), main_fn("XPackageEnumeratePackages"));
    assert_eq!(bound(p2, 36, "XPackageRegisterPackageInstalled"), main_fn("XPackageRegisterPackageInstalled"));

    // ... and through the vtable, as a title calls it: v2's slot 36 hands out a new token
    // each time (register_token4); v1 has nothing at slot 36.
    let register = |o: &Obj, token: *mut u64| unsafe {
        slot::<Fwd>(o as *const Obj as *mut c_void, 36)(o, 0, 0, 0, token as usize, 0, 0, 0, 0, 0) as u32 as HRESULT
    };
    let (mut t1, mut t2) = (0u64, 0u64);
    assert_eq!(register(p2, &mut t1), S_OK);
    assert_eq!(register(p2, &mut t2), S_OK);
    assert!(t1 != 0 && t2 > t1, "tokens {t1}, {t2}");
    assert_eq!(register(p2, std::ptr::null_mut()), E_INVALIDARG);
    assert_eq!(register(p1, &mut t1), E_NOTIMPL);

    // XPackage main: XPackageGetIdentifier at slot 27.
    bound(pm, 27, "XPackageGetIdentifier");

    // The console XSystem interfaces inherit the same ID getters.
    let sm = own(&XSYSTEM, &XSYSTEM).expect("XSystem main");
    for iid in [XSYSTEM_67CE4BFC_IID, XSYSTEM_DADC2895_IID, XSYSTEM_6FD71F09_IID] {
        let sys = own(&XSYSTEM, &iid).expect("XSystem");
        assert!(sys.iface.main && sys.iface.iids.contains(&iid));
        for (k, name) in [(3, "XSystemGetConsoleId"), (4, "XSystemGetXboxLiveSandboxId"), (5, "XSystemGetAppSpecificDeviceId")] {
            assert_eq!(bound(sys, k, name), bound(sm, k, name));
        }
    }

    // Compatible alias IIDs resolve cleanly to their main vtables.
    assert!(own(&XUSER, &XUSER_V2_IID).unwrap().iface.iids.contains(&XUSER_V2_IID));
    assert!(own(&XGAME, &XGAME_V1_IID).unwrap().iface.iids.contains(&XGAME_V1_IID));
    assert!(own(&XPLS, &XPLS_V1_IID).unwrap().iface.iids.contains(&XPLS_V1_IID));
}

#[test]
fn xsystem_6fd71f09_returns_the_sandbox_in_slot_four() {
    unsafe {
        let (hr, sys) = query(XSYSTEM, XSYSTEM_6FD71F09_IID);
        assert_eq!(hr, S_OK);
        assert!(!sys.is_null());
        // A 16-byte buffer fits the sandbox ID. UCL's app-specific device ID needs
        // another byte for the terminator, so a swapped slot would fail here.
        let get_id = |k: usize, buf: &mut [u8], used: *mut usize| {
            let f = slot::<Fwd>(sys, k);
            f(sys.cast(), buf.len(), buf.as_mut_ptr() as usize, used as usize, 0, 0, 0, 0, 0, 0) as u32 as HRESULT
        };
        let mut buf = [0xffu8; 16];
        let mut used = 0usize;
        assert_eq!(get_id(4, &mut buf, &mut used), S_OK);
        let expected = crate::state::config().sandbox_id.as_bytes();
        assert_eq!(used, expected.len() + 1);
        assert_eq!(&buf[..used - 1], expected);
        assert_eq!(buf[used - 1], 0);

        assert_eq!(get_id(5, &mut buf, &mut used), crate::util::E_NOT_SUFFICIENT_BUFFER);
        assert_eq!(used, 17);
    }
}

/// A device association callback hears once that the gamepad belongs to the signed-in
/// user (none → the local user), on its queue's completion port – whether it was
/// registered before or after the user reached the title (game A marks its controller
/// connected only from this callback).
#[test]
fn device_association_reaches_the_title() {
    use crate::hle::xgameruntime as rt;
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    static GOT: Mutex<Vec<rt::DeviceAssociationChange>> = Mutex::new(Vec::new());
    unsafe extern "system" fn heard(ctx: *mut c_void, change: *const rt::DeviceAssociationChange) {
        assert_eq!(ctx as usize, 7);
        GOT.lock().unwrap().push(*change);
    }
    unsafe {
        let mut q = std::ptr::null_mut();
        assert_eq!(rt::taskqueue::XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut token = 0u64;
        assert_eq!(rt::XUserRegisterForDeviceAssociationChanged(q, 7 as *mut c_void, heard as usize, &mut token), S_OK);
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XUserAddAsync(1, &mut b), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        let mut user = std::ptr::null_mut();
        assert_eq!(XUserAddResult(&mut b, &mut user), S_OK);
        XUserCloseHandle(user);
        while rt::taskqueue::XTaskQueueDispatch(q, rt::taskqueue::PORT_COMPLETION, 0) {}
        let want = rt::DeviceAssociationChange { device_id: crate::hle::gameinput::gamepad_device_id(), old_user: 0, new_user: 1 };
        assert_eq!(*GOT.lock().unwrap(), vec![want]);
        assert!(rt::XUserUnregisterForDeviceAssociationChanged(token, true));
        rt::taskqueue::XTaskQueueCloseHandle(q);
    }
}

#[test]
/// Without `xbox_live_tokens` (the default) a token request fails as on a console that
/// cannot reach Xbox Live: the async completes with 0x80072EFD and has no result.
fn token_requests_fail_offline_by_default() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::TOKENS_HERE.with(|t| t.set(None));
    unsafe {
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XUserAddAsync(1, &mut b), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        let mut user = std::ptr::null_mut();
        assert_eq!(XUserAddResult(&mut b, &mut user), S_OK);
        let mut bt: XAsyncBlock = std::mem::zeroed();
        let (method, url) = (b"GET\0", b"https://example.playfabapi.com/\0");
        assert_eq!(super::XUserGetTokenAndSignatureAsync(user, 0, method.as_ptr(), url.as_ptr(), 0, std::ptr::null(), 0, std::ptr::null(), &mut bt), S_OK);
        assert_eq!(XAsyncGetStatus(&mut bt, true), 0x8007_2EFD_u32 as i32);
        let mut n = 0usize;
        assert_ne!(super::XUserGetTokenAndSignatureResultSize(&mut bt, &mut n), S_OK);
        XUserCloseHandle(user);
    }
}

#[test]
fn token_and_signature_utf8_and_utf16_through_vtable() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::TOKENS_HERE.with(|t| t.set(Some(true)));
    unsafe {
        let (hr, u) = query(XUSER, XUSER);
        assert_eq!(hr, S_OK);
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XUserAddAsync(1, &mut b), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        let mut user = std::ptr::null_mut();
        assert_eq!(XUserAddResult(&mut b, &mut user), S_OK);

        // UTF-8 slots 23..=25
        let tok_async: unsafe extern "system" fn(
            *mut c_void, *mut c_void, u32, *const u8, *const u8, usize, *const c_void, usize, *const c_void, *mut XAsyncBlock,
        ) -> HRESULT = slot(u, 23);
        let tok_size: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> HRESULT = slot(u, 24);
        let tok_res: unsafe extern "system" fn(
            *mut c_void, *mut XAsyncBlock, usize, *mut c_void, *mut *mut XUserGetTokenAndSignatureData, *mut usize,
        ) -> HRESULT = slot(u, 25);
        let mut b8: XAsyncBlock = std::mem::zeroed();
        let body = b"{\"hello\":\"world\"}";
        assert_eq!(
            tok_async(u, user, 0, b"POST\0".as_ptr(), b"https://userstats.xboxlive.com/batch\0".as_ptr(), 0, std::ptr::null(), body.len(), body.as_ptr() as *const c_void, &mut b8),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut b8, true), S_OK);
        let mut n8 = 0usize;
        assert_eq!(tok_size(u, &mut b8, &mut n8), S_OK);
        assert!(n8 > 32);
        let mut buf8 = vec![0u8; n8];
        let mut data8: *mut XUserGetTokenAndSignatureData = std::ptr::null_mut();
        let mut used8 = 0usize;
        assert_eq!(tok_res(u, &mut b8, buf8.len(), buf8.as_mut_ptr() as *mut c_void, &mut data8, &mut used8), S_OK);
        assert_eq!(used8, n8);
        let tok_s = crate::util::from_cstr_ptr((*data8).token).unwrap();
        let sig_s = crate::util::from_cstr_ptr((*data8).signature).unwrap();
        assert!(tok_s.starts_with("XBL3.0 x=ucl;"));
        assert_eq!((*data8).token_size, tok_s.len() + 1);
        assert_eq!((*data8).signature_size, sig_s.len() + 1);
        assert!(sig_s.len() >= 100, "base64 of 76-byte XSTS header: {sig_s}");

        // UTF-16 slots 26..=28
        let tok16_async: unsafe extern "system" fn(
            *mut c_void, *mut c_void, u32, *const u16, *const u16, usize, *const c_void, usize, *const c_void, *mut XAsyncBlock,
        ) -> HRESULT = slot(u, 26);
        let tok16_size: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> HRESULT = slot(u, 27);
        let tok16_res: unsafe extern "system" fn(
            *mut c_void, *mut XAsyncBlock, usize, *mut c_void, *mut *mut XUserGetTokenAndSignatureUtf16Data, *mut usize,
        ) -> HRESULT = slot(u, 28);
        let method16 = crate::util::wide("GET");
        let url16 = crate::util::wide("https://social.xboxlive.com/users/me/people");
        let mut b16: XAsyncBlock = std::mem::zeroed();
        assert_eq!(
            tok16_async(u, user, 0, method16.as_ptr(), url16.as_ptr(), 0, std::ptr::null(), 0, std::ptr::null(), &mut b16),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut b16, true), S_OK);
        let mut n16 = 0usize;
        assert_eq!(tok16_size(u, &mut b16, &mut n16), S_OK);
        let mut buf16 = vec![0u8; n16];
        let mut data16: *mut XUserGetTokenAndSignatureUtf16Data = std::ptr::null_mut();
        let mut used16 = 0usize;
        assert_eq!(tok16_res(u, &mut b16, buf16.len(), buf16.as_mut_ptr() as *mut c_void, &mut data16, &mut used16), S_OK);
        assert_eq!(used16, n16);
        let tok16 = crate::util::from_wide_ptr((*data16).token).unwrap();
        let sig16 = crate::util::from_wide_ptr((*data16).signature).unwrap();
        assert!(tok16.starts_with("XBL3.0 x=ucl;"));
        assert_eq!((*data16).token_count, tok16.encode_utf16().count() + 1);
        assert_eq!((*data16).signature_count, sig16.encode_utf16().count() + 1);

        XUserCloseHandle(user);
    }
}

#[test]
fn user_device_association_and_controller_lookup() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let (hr, dev) = query(XUSER_DEVICE, XUSER_DEVICE);
        assert_eq!(hr, S_OK);
        let find_dev: unsafe extern "system" fn(*mut c_void, *const u8, *mut *mut c_void) -> HRESULT = slot(dev, 3);
        let device_id = [0x42u8; 32];
        let mut user = std::ptr::null_mut();
        assert_eq!(find_dev(dev, device_id.as_ptr(), &mut user), S_OK);
        assert!(!user.is_null());

        let find_ctrl: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut XAsyncBlock) -> HRESULT = slot(dev, 9);
        let find_ctrl_res: unsafe extern "system" fn(*mut c_void, *mut XAsyncBlock, *mut [u8; 32]) -> HRESULT = slot(dev, 10);
        let mut b: XAsyncBlock = std::mem::zeroed();
        assert_eq!(find_ctrl(dev, user, &mut b), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        let mut out_dev = [0xFFu8; 32];
        assert_eq!(find_ctrl_res(dev, &mut b, &mut out_dev), S_OK);
        assert_eq!(out_dev, crate::hle::gameinput::gamepad_device_id());
        assert_ne!(out_dev, [0u8; 32]);

        XUserCloseHandle(user);
    }
}

#[test]
fn xpackage_get_identifier_slot_27_uses_three_args() {
    unsafe {
        let (hr, pkg) = query(XPACKAGE, XPACKAGE);
        assert_eq!(hr, S_OK);
        let get_id: unsafe extern "system" fn(*mut c_void, *const u8, usize, *mut u8) -> HRESULT = slot(pkg, 27);
        let want = package_identifier();
        let mut buf = [0u8; 128];
        assert_eq!(get_id(pkg, b"G:\\\0".as_ptr(), buf.len(), buf.as_mut_ptr()), S_OK);
        assert_eq!(crate::util::from_cstr_ptr(buf.as_ptr()).as_deref(), Some(want.as_str()));

        // Null path_or_name also returns the current package identifier.
        buf.fill(0);
        assert_eq!(get_id(pkg, std::ptr::null(), buf.len(), buf.as_mut_ptr()), S_OK);
        assert_eq!(crate::util::from_cstr_ptr(buf.as_ptr()).as_deref(), Some(want.as_str()));

        // Short or null buffer returns E_NOT_SUFFICIENT_BUFFER without dereferencing `size` as a pointer.
        assert_eq!(get_id(pkg, b"G:\\\0".as_ptr(), 4, buf.as_mut_ptr()), crate::util::E_NOT_SUFFICIENT_BUFFER);
        assert_eq!(get_id(pkg, b"G:\\\0".as_ptr(), 64, std::ptr::null_mut()), crate::util::E_NOT_SUFFICIENT_BUFFER);
    }
}

#[test]
fn user_locale_selection_matches_manifest_resources() {
    let declared: Vec<String> = ["en-US", "fr-FR", "zh-Hans"].into_iter().map(String::from).collect();
    // 1) Case-insensitive exact match (preserving manifest spelling)
    assert_eq!(select_user_locale("fr-FR", &declared), "fr-FR");
    assert_eq!(select_user_locale("fr-fr", &declared), "fr-FR");
    assert_eq!(select_user_locale("fr_FR", &declared), "fr-FR");
    // 2) Case-insensitive primary-language subtag match
    assert_eq!(select_user_locale("fr-CA", &declared), "fr-FR");
    assert_eq!(select_user_locale("FR_be", &declared), "fr-FR");
    assert_eq!(select_user_locale("zh-CN", &declared), "zh-Hans");
    // 3) First declared language fallback
    assert_eq!(select_user_locale("hr-HR", &declared), "en-US");
    assert_eq!(select_user_locale("", &declared), "en-US");
    // 4) Raw OS locale when manifest declares no languages
    assert_eq!(select_user_locale("hr-HR", &[]), "hr-HR");
}

#[test]
fn xnetworking_and_xerror_through_vtable() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    static ERR_SEEN: AtomicU32 = AtomicU32::new(0);
    unsafe extern "system" fn on_error(hr: HRESULT, _msg: *const u8, _ctx: *mut c_void) -> bool {
        ERR_SEEN.store(hr as u32, Ordering::SeqCst);
        true
    }
    unsafe {
        // Both XNetworking CLSID and v2 IID resolve to UCL's XNetworking object.
        let (hr, net) = query(XNETWORKING, XNETWORKING);
        assert_eq!(hr, S_OK);
        let (hr2, net2) = query(XNETWORKING, g(0xbf2346b2_39af_4658_b5ea_44713c7e83b3));
        assert_eq!(hr2, S_OK);
        assert_eq!(net, net2);
        let get_port: unsafe extern "system" fn(*mut c_void, *mut u16) -> HRESULT = slot(net, 3);
        let mut port = 0u16;
        assert_eq!(get_port(net, &mut port), S_OK);
        assert_eq!(port, networking::DEFAULT_UDP_PORT);
        let get_hint: unsafe extern "system" fn(*mut c_void, *mut networking::XNetworkingConnectivityHint) -> HRESULT = slot(net, 15);
        let mut hint: networking::XNetworkingConnectivityHint = std::mem::zeroed();
        assert_eq!(get_hint(net, &mut hint), S_OK);
        assert!(hint.network_initialized);

        // XError vtable (slots 3..=5): callback runs and DebugBreak is not triggered.
        let (hr, err) = query(XERROR, XERROR);
        assert_eq!(hr, S_OK);
        let report: unsafe extern "system" fn(*mut c_void, HRESULT, *const u8) = slot(err, 3);
        let set_cb: unsafe extern "system" fn(*mut c_void, usize, *mut c_void) = slot(err, 4);
        let set_opt: unsafe extern "system" fn(*mut c_void, u32, usize) = slot(err, 5);
        set_opt(err, 3, 0);
        set_cb(err, on_error as usize, std::ptr::null_mut());
        report(err, crate::util::E_FAIL, b"unit test error\0".as_ptr());
        assert_eq!(ERR_SEEN.load(Ordering::SeqCst), crate::util::E_FAIL as u32);
        set_cb(err, 0, std::ptr::null_mut());
    }
}

#[test]
fn xerror_report_allows_reentrant_set_callback_and_report() {
    use std::sync::mpsc;
    use std::time::Duration;
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    static TRACE: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    unsafe extern "system" fn second_cb(hr: HRESULT, _msg: *const u8, _ctx: *mut c_void) -> bool {
        TRACE.lock().unwrap().push(hr as u32);
        error_set_callback(0, std::ptr::null_mut());
        true
    }
    unsafe extern "system" fn first_cb(hr: HRESULT, _msg: *const u8, _ctx: *mut c_void) -> bool {
        TRACE.lock().unwrap().push(hr as u32);
        // Re-entrantly swap callback and report a second error while inside XErrorReport.
        error_set_callback(second_cb as usize, std::ptr::null_mut());
        XErrorReport(crate::util::E_INVALIDARG, b"nested error\0".as_ptr());
        true
    }

    TRACE.lock().unwrap().clear();
    let (tx, rx) = mpsc::channel();
    let t = std::thread::spawn(move || unsafe {
        error_set_callback(first_cb as usize, std::ptr::null_mut());
        XErrorReport(crate::util::E_FAIL, b"outer error\0".as_ptr());
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(2))
        .expect("XErrorReport deadlocked on re-entrant XErrorSetCallback / XErrorReport");
    t.join().unwrap();
    assert_eq!(*TRACE.lock().unwrap(), vec![crate::util::E_FAIL as u32, crate::util::E_INVALIDARG as u32]);
    unsafe { error_set_callback(0, std::ptr::null_mut()) };
}

#[test]
fn ucl_xasync_fallback_vtable_covers_composite_queues_and_threads() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let xa = ucl_xasync_object() as *const Obj as *mut c_void;
        let q_create: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HRESULT = slot(xa, 12);
        let q_comp: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT = slot(xa, 13);
        let q_port: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut *mut c_void) -> HRESULT = slot(xa, 14);
        let q_close: unsafe extern "system" fn(*mut c_void, *mut c_void) = slot(xa, 17);
        let set_ts: unsafe extern "system" fn(*mut c_void, bool) -> HRESULT = slot(xa, 27);
        let verify_ts: unsafe extern "system" fn(*mut c_void) -> HRESULT = slot(xa, 28);
        let assert_ts: unsafe extern "system" fn(*mut c_void) = slot(xa, 29);
        let is_ts: unsafe extern "system" fn(*mut c_void) -> bool = slot(xa, 30);

        let mut base = std::ptr::null_mut();
        assert_eq!(q_create(xa, 0, 0, &mut base), S_OK);
        let (mut wp, mut cp) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(q_port(xa, base, 0, &mut wp), S_OK);
        assert_eq!(q_port(xa, base, 1, &mut cp), S_OK);
        let mut comp = std::ptr::null_mut();
        assert_eq!(q_comp(xa, wp, cp, &mut comp), S_OK);
        assert!(!comp.is_null());
        q_close(xa, comp);
        q_close(xa, base);

        assert_eq!(set_ts(xa, true), S_OK);
        assert!(is_ts(xa));
        assert_eq!(verify_ts(xa), S_OK);
        assert_ts(xa);
        assert_eq!(set_ts(xa, false), S_OK);
        assert!(!is_ts(xa));
    }
}

#[test]
fn ucl_xaccessibility_fallback_vtable_covers_captions_and_high_contrast() {
    let _g = accessibility::ACCESSIBILITY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let iid = g(0xd722b373_8c4d_4692_9e51_d6ad9b37aa7d);
    unsafe {
        // Built-in fallback object serves slots 3..=5 and stubs speech slots as E_NOTIMPL.
        let acc = ucl_xaccessibility_object() as *const Obj as *mut c_void;
        let get_props: unsafe extern "system" fn(*mut c_void, *mut accessibility::XClosedCaptionProperties) -> HRESULT = slot(acc, 3);
        let set_enabled: unsafe extern "system" fn(*mut c_void, u8) -> HRESULT = slot(acc, 4);
        let get_hc: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT = slot(acc, 5);
        let speech_pos: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = slot(acc, 6);

        assert_eq!(set_enabled(acc, 1), S_OK);
        let mut props: accessibility::XClosedCaptionProperties = std::mem::zeroed();
        assert_eq!(get_props(acc, &mut props), S_OK);
        assert_eq!(props.enabled, 1);
        assert_eq!(props.font_scale, 1.0);
        assert_eq!(set_enabled(acc, 0), S_OK);
        assert_eq!(get_props(acc, &mut props), S_OK);
        assert_eq!(props.enabled, 0);

        let mut hc = u32::MAX;
        assert_eq!(get_hc(acc, &mut hc), S_OK);
        assert!(hc <= accessibility::XHIGH_CONTRAST_MODE_OTHER);

        assert_eq!(speech_pos(acc, 0), E_NOTIMPL);

        // QueryApiImpl succeeds whether backed by host System32\xgameruntime.dll or UCL fallback.
        let (hr, queried) = query(XACCESSIBILITY, iid);
        assert_eq!(hr, S_OK);
        assert!(!queried.is_null());
    }
}

#[test]
fn parse_mute_tts_values() {
    assert!(!parse_mute_tts(None));
    assert!(!parse_mute_tts(Some("")));
    assert!(!parse_mute_tts(Some("0")));
    assert!(!parse_mute_tts(Some("off")));
    assert!(!parse_mute_tts(Some("false")));
    assert!(parse_mute_tts(Some("1")));
    assert!(parse_mute_tts(Some("true")));
    assert!(parse_mute_tts(Some("yes")));
}
