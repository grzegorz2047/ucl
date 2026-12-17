#![cfg(feature = "t-d3d12x-real")]
use super::*;
use super::super::driver_cache::DriverCacheScope;
use crate::util::{E_NOINTERFACE, HRESULT, S_OK};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::core::GUID;

fn expected_windows_d3d12_digest(adapter_driver: u64, agility_sdk: Option<u32>) -> u64 {
    let mut b = [0u8; 24];
    b[0..4].copy_from_slice(&1u32.to_le_bytes());
    b[4..8].copy_from_slice(&1u32.to_le_bytes());
    b[8..16].copy_from_slice(&adapter_driver.to_le_bytes());
    let (has_agility, ver) = match agility_sdk {
        Some(v) => (1u32, v),
        None => (0u32, 0u32),
    };
    b[16..20].copy_from_slice(&has_agility.to_le_bytes());
    b[20..24].copy_from_slice(&ver.to_le_bytes());
    crate::gpu::shader::fnv64(&b)
}

fn synthetic_pe(magic: u16, timestamp: u32, size_of_image: u32, checksum: u32, tail: &[u8]) -> Vec<u8> {
    let nt = 0x80usize;
    let coff = nt + 4;
    let opt = coff + 20;
    let opt_size = 112usize;
    let header_len = opt + opt_size;
    let mut bytes = vec![0u8; header_len + tail.len()];
    bytes[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
    bytes[0x3C..0x40].copy_from_slice(&(nt as u32).to_le_bytes());
    bytes[nt..nt + 4].copy_from_slice(&0x0000_4550u32.to_le_bytes());
    bytes[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes());
    bytes[coff + 4..coff + 8].copy_from_slice(&timestamp.to_le_bytes());
    bytes[coff + 16..coff + 18].copy_from_slice(&(opt_size as u16).to_le_bytes());
    bytes[opt..opt + 2].copy_from_slice(&magic.to_le_bytes());
    bytes[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
    bytes[opt + 64..opt + 68].copy_from_slice(&checksum.to_le_bytes());
    bytes[header_len..].copy_from_slice(tail);
    bytes
}

#[test]
fn native_windows_scope_digest_is_bit_for_bit_identical_to_pre_vkd3d_hash() {
    let adapter = 0x10de_2b85_0001_0002;
    let sample_modules = Vkd3dModules {
        d3d12: Some(Vkd3dModuleIdentity {
            file_size: 120_000,
            time_date_stamp: 0x6700_0001,
            size_of_image: 0x0003_0000,
            checksum: 0x1111_2222,
            content_hash: 0xaaaa_bbbb_cccc_dddd,
        }),
        d3d12core: Some(Vkd3dModuleIdentity {
            file_size: 3_500_000,
            time_date_stamp: 0x6700_0002,
            size_of_image: 0x0040_0000,
            checksum: 0x3333_4444,
            content_hash: 0x1234_5678_9abc_def0,
        }),
    };

    for agility in [None, Some(614), Some(615)] {
        let scope_without_vkd3d = scope_from_inputs(
            Some(adapter),
            agility,
            false,
            false,
            None,
            &[None; 5],
            Vkd3dModules::default(),
        );
        let scope_with_ignored_modules = scope_from_inputs(
            Some(adapter),
            agility,
            false,
            false,
            Some("9.0"),
            &[Some("12_1"), None, None, None, None],
            sample_modules,
        );
        let expected_scope = DriverCacheScope::WindowsD3d12 {
            adapter_driver: adapter,
            agility_sdk: agility,
        };
        assert_eq!(scope_without_vkd3d, expected_scope);
        assert_eq!(scope_with_ignored_modules, expected_scope);
        assert_eq!(
            scope_without_vkd3d.digest(),
            Some(expected_windows_d3d12_digest(adapter, agility)),
            "native Windows D3D12 digest must remain bit-for-bit identical"
        );
    }

    assert_eq!(
        scope_from_inputs(None, Some(614), false, false, None, &[None; 5], Vkd3dModules::default()),
        DriverCacheScope::Unknown
    );
    assert_eq!(
        scope_from_inputs(None, None, true, true, Some("9.0"), &[None; 5], sample_modules),
        DriverCacheScope::Unknown
    );
}

#[test]
fn vkd3d_module_identity_changes_scope_with_identical_adapter_wine_env_and_agility() {
    let adapter = 0x1002_73df_0000_0001;
    let wine_ver = Some("9.0");
    let env_vars = [Some("12_0"), Some("dxr"), None, None, None];
    let agility = None;

    let d3d12_v1 = Vkd3dModuleIdentity {
        file_size: 131_072,
        time_date_stamp: 0x6600_0001,
        size_of_image: 0x0003_0000,
        checksum: 0x0001_0001,
        content_hash: 0x0102_0304_0506_0708,
    };
    let core_v1 = Vkd3dModuleIdentity {
        file_size: 4_194_304,
        time_date_stamp: 0x6600_0002,
        size_of_image: 0x0045_0000,
        checksum: 0x0002_0002,
        content_hash: 0x1112_1314_1516_1718,
    };
    let modules_a = Vkd3dModules { d3d12: Some(d3d12_v1), d3d12core: Some(core_v1) };

    let scope_a = scope_from_inputs(Some(adapter), agility, true, false, wine_ver, &env_vars, modules_a);
    let digest_a = scope_a.digest().expect("wine vkd3d scope has digest");

    // Changing any single field of `d3d12.dll` or `d3d12core.dll` (or presence) must alter the scope.
    let variants = [
        Vkd3dModules { d3d12: Some(Vkd3dModuleIdentity { file_size: d3d12_v1.file_size + 512, ..d3d12_v1 }), d3d12core: Some(core_v1) },
        Vkd3dModules { d3d12: Some(Vkd3dModuleIdentity { time_date_stamp: d3d12_v1.time_date_stamp + 1, ..d3d12_v1 }), d3d12core: Some(core_v1) },
        Vkd3dModules { d3d12: Some(Vkd3dModuleIdentity { size_of_image: d3d12_v1.size_of_image + 0x1000, ..d3d12_v1 }), d3d12core: Some(core_v1) },
        Vkd3dModules { d3d12: Some(Vkd3dModuleIdentity { checksum: d3d12_v1.checksum ^ 1, ..d3d12_v1 }), d3d12core: Some(core_v1) },
        Vkd3dModules { d3d12: Some(Vkd3dModuleIdentity { content_hash: d3d12_v1.content_hash ^ 1, ..d3d12_v1 }), d3d12core: Some(core_v1) },
        Vkd3dModules { d3d12: None, d3d12core: Some(core_v1) },
        Vkd3dModules { d3d12: Some(d3d12_v1), d3d12core: Some(Vkd3dModuleIdentity { file_size: core_v1.file_size + 4096, ..core_v1 }) },
        Vkd3dModules { d3d12: Some(d3d12_v1), d3d12core: Some(Vkd3dModuleIdentity { time_date_stamp: core_v1.time_date_stamp + 1, ..core_v1 }) },
        Vkd3dModules { d3d12: Some(d3d12_v1), d3d12core: Some(Vkd3dModuleIdentity { size_of_image: core_v1.size_of_image + 0x1000, ..core_v1 }) },
        Vkd3dModules { d3d12: Some(d3d12_v1), d3d12core: Some(Vkd3dModuleIdentity { checksum: core_v1.checksum ^ 1, ..core_v1 }) },
        Vkd3dModules { d3d12: Some(d3d12_v1), d3d12core: Some(Vkd3dModuleIdentity { content_hash: core_v1.content_hash ^ 1, ..core_v1 }) },
        Vkd3dModules { d3d12: Some(d3d12_v1), d3d12core: None },
        Vkd3dModules::default(),
    ];

    let mut seen_digests = std::collections::HashSet::new();
    seen_digests.insert(digest_a);
    for (idx, modules_b) in variants.into_iter().enumerate() {
        let scope_b = scope_from_inputs(Some(adapter), agility, true, false, wine_ver, &env_vars, modules_b);
        assert_ne!(scope_a, scope_b, "variant {idx}: scope must change when vkd3d module identity changes");
        let digest_b = scope_b.digest().expect("variant scope has digest");
        assert!(seen_digests.insert(digest_b), "variant {idx}: digest collided with another vkd3d module identity");
    }

    // Native Windows host with drop-in vkd3d-proton (`under_wine = false, is_vkd3d_runtime = true`)
    // uses `WineVkd3d`, stays isolated from `WindowsD3d12`, and tracks vkd3d module swaps.
    let win_native = scope_from_inputs(Some(adapter), agility, false, false, None, &[None; 5], Vkd3dModules::default());
    let win_vkd3d_a = scope_from_inputs(Some(adapter), agility, false, true, None, &[None; 5], modules_a);
    let win_vkd3d_b = scope_from_inputs(
        Some(adapter),
        agility,
        false,
        true,
        None,
        &[None; 5],
        Vkd3dModules {
            d3d12: Some(d3d12_v1),
            d3d12core: Some(Vkd3dModuleIdentity { content_hash: core_v1.content_hash ^ 0x55, ..core_v1 }),
        },
    );
    assert!(matches!(win_native, DriverCacheScope::WindowsD3d12 { .. }));
    assert!(matches!(win_vkd3d_a, DriverCacheScope::WineVkd3d { .. }));
    assert_ne!(win_native.digest(), win_vkd3d_a.digest());
    assert_ne!(win_vkd3d_a, win_vkd3d_b);
    assert_ne!(win_vkd3d_a.digest(), win_vkd3d_b.digest());
}

#[test]
fn non_system32_runtime_detection_preserves_native_agility_and_catches_vkd3d() {
    assert!(is_windows_system32_path(Path::new(r"C:\Windows\System32\d3d12.dll"), Some(r"C:\Windows")));
    assert!(is_windows_system32_path(Path::new(r"\\?\C:\WINDOWS\system32\D3D12.DLL"), Some(r"C:\Windows")));
    assert!(is_windows_system32_path(Path::new(r"C:/Windows/System32/d3d12.dll"), None));
    assert!(is_windows_system32_path(Path::new(r"D:\WINNT\System32\d3d12.dll"), Some(r"D:\WINNT")));

    assert!(!is_windows_system32_path(Path::new(r"D:\ucl\d3d12.dll"), Some(r"C:\Windows")));
    assert!(!is_windows_system32_path(Path::new(r"C:\Windows\System32\vkd3d\d3d12.dll"), Some(r"C:\Windows")));
    assert!(!is_windows_system32_path(Path::new(r"C:\d3d12.dll"), Some(r"C:\Windows")));
    assert!(!is_windows_system32_path(Path::new("d3d12.dll"), Some(r"C:\Windows")));

    let sys_d3d12 = Path::new(r"C:\Windows\System32\d3d12.dll");
    let sys_core = Path::new(r"C:\Windows\System32\D3D12Core.dll");
    let app_d3d12 = Path::new(r"D:\ucl\d3d12.dll");
    let app_core = Path::new(r"D:\ucl\D3D12\D3D12Core.dll");

    // Native Windows inbox D3D12.
    assert!(!is_non_system32_d3d12_runtime(Some(sys_d3d12), Some(sys_core), None, Some(r"C:\Windows")));
    assert!(!is_non_system32_d3d12_runtime(Some(sys_d3d12), None, None, Some(r"C:\Windows")));

    // Native Windows Agility SDK (`d3d12.dll` in System32, `D3D12Core.dll` in Agility folder).
    assert!(!is_non_system32_d3d12_runtime(Some(sys_d3d12), Some(app_core), Some(614), Some(r"C:\Windows")));

    // Drop-in vkd3d-proton (`d3d12.dll` outside System32).
    assert!(is_non_system32_d3d12_runtime(Some(app_d3d12), Some(app_core), None, Some(r"C:\Windows")));
    assert!(is_non_system32_d3d12_runtime(Some(app_d3d12), None, Some(614), Some(r"C:\Windows")));

    // Non-Agility non-System32 `d3d12core.dll` override.
    assert!(is_non_system32_d3d12_runtime(Some(sys_d3d12), Some(app_core), None, Some(r"C:\Windows")));
}

#[test]
fn pe_module_identity_parses_coff_optional_headers_and_hashes_content() {
    let pe64 = synthetic_pe(0x20B, 0x6789_ABCD, 0x0024_0000, 0x1357_2468, b"vkd3d-shader-compiler-v1");
    assert_eq!(parse_pe_identity_fields(&pe64), (0x6789_ABCD, 0x0024_0000, 0x1357_2468));

    let pe32 = synthetic_pe(0x10B, 0x1122_3344, 0x0010_0000, 0x5566_7788, b"pe32-payload");
    assert_eq!(parse_pe_identity_fields(&pe32), (0x1122_3344, 0x0010_0000, 0x5566_7788));

    let id_v1 = probe_pe_module_reader(pe64.len() as u64, &mut std::io::Cursor::new(&pe64)).unwrap();
    assert_eq!(id_v1.file_size, pe64.len() as u64);
    assert_eq!(id_v1.time_date_stamp, 0x6789_ABCD);
    assert_eq!(id_v1.size_of_image, 0x0024_0000);
    assert_eq!(id_v1.checksum, 0x1357_2468);

    // Reproducible builds with identical size, timestamp, SizeOfImage, and CheckSum=0 still
    // produce distinct identities when code bytes change.
    let repro_a = synthetic_pe(0x20B, 0, 0x0024_0000, 0, b"compiler-code-AAAA");
    let repro_b = synthetic_pe(0x20B, 0, 0x0024_0000, 0, b"compiler-code-AAAB");
    assert_eq!(repro_a.len(), repro_b.len());
    let id_repro_a = probe_pe_module_reader(repro_a.len() as u64, &mut std::io::Cursor::new(&repro_a)).unwrap();
    let id_repro_b = probe_pe_module_reader(repro_b.len() as u64, &mut std::io::Cursor::new(&repro_b)).unwrap();
    assert_ne!(id_repro_a.content_hash, id_repro_b.content_hash);
    assert_ne!(id_repro_a, id_repro_b);

    // Non-PE or truncated data never panics; empty files return `None`.
    assert_eq!(parse_pe_identity_fields(b"not-a-pe"), (0, 0, 0));
    let non_pe = probe_pe_module_reader(8, &mut std::io::Cursor::new(b"not-a-pe")).unwrap();
    assert_eq!((non_pe.file_size, non_pe.time_date_stamp, non_pe.size_of_image, non_pe.checksum), (8, 0, 0, 0));
    assert_eq!(probe_pe_module_reader(0, &mut std::io::Cursor::new(b"")), None);
}

#[test]
fn device_is_vkd3d_proton_handles_null_and_fake_vtables_without_qi_override() {
    #[repr(C)]
    struct FakeUnk {
        _vtbl: *const usize,
        releases: AtomicUsize,
    }
    #[repr(C)]
    struct FakeDev {
        _vtbl: *const usize,
        unk: *mut FakeUnk,
        qi_calls: AtomicUsize,
    }
    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        let obj = &*(this as *const FakeUnk);
        obj.releases.fetch_add(1, Ordering::Relaxed);
        0
    }
    unsafe extern "system" fn fake_qi_vkd3d(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
        let dev = &*(this as *const FakeDev);
        dev.qi_calls.fetch_add(1, Ordering::Relaxed);
        let expected: GUID = std::mem::transmute(crate::hle::mfplat::IID_D3D12_DXVK_INTEROP_DEVICE);
        let got = &*riid;
        if (got.data1, got.data2, got.data3, got.data4)
            == (expected.data1, expected.data2, expected.data3, expected.data4)
        {
            *ppv = dev.unk as *mut c_void;
            S_OK
        } else {
            *ppv = std::ptr::null_mut();
            E_NOINTERFACE
        }
    }
    unsafe extern "system" fn fake_qi_nointerface(this: *mut c_void, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
        let dev = &*(this as *const FakeDev);
        dev.qi_calls.fetch_add(1, Ordering::Relaxed);
        *ppv = std::ptr::null_mut();
        E_NOINTERFACE
    }
    unsafe extern "system" fn unexpected_ext_qi(_: *mut c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT {
        panic!("device_is_vkd3d_proton must call underlying orig vtable, not adopted qi_override");
    }

    struct ExtGuard(usize);
    impl Drop for ExtGuard {
        fn drop(&mut self) {
            super::super::unregister_test_ext_vtable(self.0);
        }
    }

    unsafe {
        // Null device pointer and null vtable/QI slot fail closed without dereferencing zero.
        assert!(!device_is_vkd3d_proton(std::ptr::null_mut()));
        let mut null_vtbl: [*const usize; 1] = [std::ptr::null()];
        assert!(!device_is_vkd3d_proton(null_vtbl.as_mut_ptr().cast()));
        let zero_qi_vtbl = [0usize; 3];
        let mut fake_zero_qi = [zero_qi_vtbl.as_ptr()];
        assert!(!device_is_vkd3d_proton(fake_zero_qi.as_mut_ptr().cast()));

        // Unadopted vkd3d-proton device answers IID_D3D12_DXVK_INTEROP_DEVICE and releases result.
        let unk_vtbl = [0usize, 0usize, fake_release as usize];
        let mut unk = FakeUnk { _vtbl: unk_vtbl.as_ptr(), releases: AtomicUsize::new(0) };
        let vkd3d_vtbl = [fake_qi_vkd3d as usize, 0, 0];
        let mut dev = FakeDev {
            _vtbl: vkd3d_vtbl.as_ptr(),
            unk: &mut unk,
            qi_calls: AtomicUsize::new(0),
        };
        assert!(device_is_vkd3d_proton((&mut dev as *mut FakeDev).cast()));
        assert_eq!(dev.qi_calls.load(Ordering::Relaxed), 1);
        assert_eq!(unk.releases.load(Ordering::Relaxed), 1);

        // Adopted native device: must bypass `ext[0]` (`qi_override`) and call `orig[0]`.
        let orig_native_vtbl = [fake_qi_nointerface as usize, 0, 0];
        let ext_buf = [orig_native_vtbl.as_ptr() as usize, unexpected_ext_qi as usize, 0, 0];
        let ext_ptr = ext_buf.as_ptr().add(1);
        super::super::register_test_ext_vtable(ext_ptr as usize);
        let _guard = ExtGuard(ext_ptr as usize);
        let mut adopted_native = FakeDev {
            _vtbl: ext_ptr,
            unk: &mut unk,
            qi_calls: AtomicUsize::new(0),
        };
        assert!(!device_is_vkd3d_proton((&mut adopted_native as *mut FakeDev).cast()));
        assert_eq!(adopted_native.qi_calls.load(Ordering::Relaxed), 1);
        assert_eq!(unk.releases.load(Ordering::Relaxed), 1);
    }
}
