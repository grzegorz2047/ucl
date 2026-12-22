#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn era32_reserves_before_static_or_dynamic_guest_lookups_only() {
    let import = |dll: &str, name: &str| pe::ImportDll {
        dll: dll.into(), delay: false, module_handle_rva: 0,
        entries: vec![pe::ImportEntry {
            iat_rva: 0, what: pe::ImportName::Name { hint: 0, name: name.into() },
        }],
    };
    let dynamic = [import("kernelx.dll", "GetProcAddress")];
    let literal = b"\0NtEnable32BitProcess\0";
    assert!(needs_era32(true, true, &dynamic, literal));
    assert!(!needs_era32(false, true, &dynamic, literal));
    assert!(!needs_era32(true, false, &dynamic, literal));
    assert!(!needs_era32(true, true, &[], literal));
    assert!(!needs_era32(true, true, &dynamic, b"NtEnable32BitProcessEx\0"));
    for symbol in ["NtEnable32BitProcess", "NtMapUserPhysicalPages"] {
        let direct = [import("NTDLL.dll", symbol)];
        assert!(needs_era32(true, true, &direct, &[]));
        assert!(!needs_era32(false, true, &direct, &[]));
    }
}

#[test]
fn hlsl_fallback_augments_query_string_launch_arguments_only() {
    assert_eq!(
        augment_launch_args_for_hlsl_fallback("?mediaId=abc&titleId=12345678\r\n").as_deref(),
        Some("?mediaId=abc&titleId=12345678&shaderCompilerNoJIT")
    );
    assert_eq!(
        augment_launch_args_for_hlsl_fallback("?titleId=12345678&shaderCompilerNoJIT"),
        None
    );
    assert_eq!(
        augment_launch_args_for_hlsl_fallback("?titleId=12345678&shaderCompilerUseJIT"),
        None
    );
    assert_eq!(augment_launch_args_for_hlsl_fallback("plain text"), None);
}

/// The test title's layout (release build): headers, .text, .rdata, .data, .pdata, .reloc
/// as `map_image` passes them (lengths rounded up to 4 KiB).
const TITLE: [(usize, usize, u8); 6] = [
    (0, 0x400, PROT_R),
    (0x1000, 0x5B000, PROT_R | PROT_X),
    (0x5C000, 0x22000, PROT_R),
    (0x7E000, 0x1000, PROT_R | PROT_W),
    (0x7F000, 0x5000, PROT_R),
    (0x84000, 0x1000, PROT_R),
];

fn flags_at(runs: &[(usize, usize, u8)], at: usize) -> Option<u8> {
    runs.iter().find(|&&(o, l, _)| (o..o + l).contains(&at)).map(|r| r.2)
}

#[test]
fn with_4k_host_pages_every_section_keeps_its_own_protection() {
    let runs = protection_runs(&TITLE, 0x1000);
    assert_eq!(
        runs,
        vec![
            (0, 0x1000, PROT_R),
            (0x1000, 0x5B000, PROT_R | PROT_X),
            (0x5C000, 0x22000, PROT_R),
            (0x7E000, 0x1000, PROT_R | PROT_W),
            (0x7F000, 0x6000, PROT_R),
        ]
    );
}

/// On the PS5 (16 KiB pages) .rdata's last 8 KiB and .data share a host page: protected one
/// section after the other, .data ended up read-only and the title's first write to its
/// stdout state there (+0x7E068) faulted.
#[test]
fn with_16k_host_pages_a_shared_page_gets_the_union() {
    let runs = protection_runs(&TITLE, 0x4000);
    assert_eq!(flags_at(&runs, 0x7E068), Some(PROT_R | PROT_W), "{runs:x?}");
    assert_eq!(flags_at(&runs, 0x7C000), Some(PROT_R | PROT_W), "{runs:x?}");
    // the headers share their host page with the start of .text, which must stay executable
    assert_eq!(flags_at(&runs, 0x1000), Some(PROT_R | PROT_X), "{runs:x?}");
    assert_eq!(flags_at(&runs, 0x0), Some(PROT_R | PROT_X), "{runs:x?}");
    // a host page of one section only keeps that section's protection
    assert_eq!(flags_at(&runs, 0x60000), Some(PROT_R), "{runs:x?}");
    assert_eq!(flags_at(&runs, 0x20000), Some(PROT_R | PROT_X), "{runs:x?}");
    // runs are in order and do not overlap
    assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "{runs:x?}");
}

/// A page of no section is not touched, also inside a shared host page.
#[test]
fn pages_of_no_section_are_left_out() {
    let regions = [(0, 0x1000, PROT_R), (0x2000, 0x1000, PROT_R | PROT_W)];
    assert_eq!(protection_runs(&regions, 0x1000), vec![(0, 0x1000, PROT_R), (0x2000, 0x1000, PROT_R | PROT_W)]);
    assert_eq!(protection_runs(&regions, 0x4000), vec![(0, 0x1000, PROT_R | PROT_W), (0x2000, 0x1000, PROT_R | PROT_W)]);
}

/// A PE32+ DLL of one section (.text at RVA 0x1000) holding `code`, its entry point at the
/// start of it, preferred at `image_base` and relocatable (one empty block at RVA 0x1100);
/// `import_dir`: (RVA, size) of the import directory, if any.
fn tiny_dll(image_base: u64, code: &[u8], import_dir: Option<(u32, u32)>) -> Vec<u8> {
    let mut f = vec![0u8; 0x400];
    let put16 = |f: &mut Vec<u8>, at: usize, v: u16| f[at..at + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |f: &mut Vec<u8>, at: usize, v: u32| f[at..at + 4].copy_from_slice(&v.to_le_bytes());
    f[0..2].copy_from_slice(b"MZ");
    put32(&mut f, 0x3C, 0x40);
    f[0x40..0x44].copy_from_slice(b"PE\0\0");
    // COFF: x64, 1 section, optional header 0xF0, executable | large address aware | DLL
    put16(&mut f, 0x44, 0x8664);
    put16(&mut f, 0x46, 1);
    put16(&mut f, 0x54, 0xF0);
    put16(&mut f, 0x56, 0x2022);
    let o = 0x58;
    put16(&mut f, o, 0x20B);
    put32(&mut f, o + 0x10, 0x1000); // entry point
    put32(&mut f, o + 0x14, 0x1000); // base of code
    f[o + 0x18..o + 0x20].copy_from_slice(&image_base.to_le_bytes());
    put32(&mut f, o + 0x20, 0x1000); // section alignment
    put32(&mut f, o + 0x24, 0x200); // file alignment
    put16(&mut f, o + 0x28, 6);
    put16(&mut f, o + 0x30, 6);
    put32(&mut f, o + 0x38, 0x2000); // size of image
    put32(&mut f, o + 0x3C, 0x200); // size of headers
    put16(&mut f, o + 0x44, 3); // console subsystem
    f[o + 0x48..o + 0x50].copy_from_slice(&0x10_0000u64.to_le_bytes());
    f[o + 0x50..o + 0x58].copy_from_slice(&0x1000u64.to_le_bytes());
    f[o + 0x58..o + 0x60].copy_from_slice(&0x10_0000u64.to_le_bytes());
    f[o + 0x60..o + 0x68].copy_from_slice(&0x1000u64.to_le_bytes());
    put32(&mut f, o + 0x6C, 16); // data directories
    if let Some((rva, size)) = import_dir {
        put32(&mut f, o + 0x70 + 8, rva);
        put32(&mut f, o + 0x70 + 12, size);
    }
    // base relocations: one block (page 0x1000, 8 bytes: no entries) at RVA 0x1100
    put32(&mut f, o + 0x70 + 5 * 8, 0x1100);
    put32(&mut f, o + 0x70 + 5 * 8 + 4, 8);
    put32(&mut f, 0x300, 0x1000);
    put32(&mut f, 0x304, 8);
    // section .text: RVA 0x1000, 0x200 bytes at file offset 0x200, code | execute | read
    let s = o + 0xF0;
    f[s..s + 5].copy_from_slice(b".text");
    put32(&mut f, s + 8, 0x200);
    put32(&mut f, s + 12, 0x1000);
    put32(&mut f, s + 16, 0x200);
    put32(&mut f, s + 20, 0x200);
    put32(&mut f, s + 36, 0x6000_0020);
    f[0x200..0x200 + code.len()].copy_from_slice(code);
    f
}

fn write(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ucl-loader-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// A DLL still being mapped – registered, its TLS callbacks read, not yet through
/// PROCESS_ATTACH (its code may not be executable yet) – gets no thread callbacks; once it is
/// initialised it does, as the executable always does.
#[test]
fn thread_callbacks_wait_for_a_dll_to_be_initialised() {
    use std::sync::atomic::AtomicU32;
    static CALLS: AtomicU32 = AtomicU32::new(0);
    unsafe extern "system" fn callback(_base: *mut c_void, reason: u32, _r: *mut c_void) {
        CALLS.fetch_add(reason, Ordering::Relaxed);
    }
    let module = |is_dll: bool| {
        Arc::new(MappedModule {
            name: "ucl_tls_wait.dll".into(),
            path: PathBuf::new(),
            base: 0,
            size: 0,
            entry_rva: 0,
            is_dll,
            exports: Default::default(),
            tls_callbacks: Mutex::new(vec![callback as usize]),
            no_thread_calls: AtomicBool::new(false),
            initialized: AtomicBool::new(false),
            stack_reserve: 0,
        })
    };
    let dll = module(true);
    unsafe { thread_event(&[dll.clone()], 2) };
    unsafe { thread_event(&[dll.clone()], 3) };
    assert_eq!(CALLS.load(Ordering::Relaxed), 0, "callbacks of a DLL not initialised yet");
    dll.initialized.store(true, Ordering::Release);
    unsafe { thread_event(&[dll.clone()], 2) };
    unsafe { thread_event(&[dll], 3) };
    assert_eq!(CALLS.load(Ordering::Relaxed), 2 + 3);
    // the executable (never marked initialised) gets them
    unsafe { thread_event(&[module(false)], 2) };
    assert_eq!(CALLS.load(Ordering::Relaxed), 2 + 3 + 2);
}

/// DllMain returning FALSE: the load fails, the DLL is not left registered as loaded, and a
/// second load runs DllMain again (before: the second load returned the uninitialised module).
#[test]
fn a_dll_whose_dllmain_fails_is_not_loaded() {
    // xor eax, eax; ret
    let p = write("ucl_dllmain_false.dll", &tiny_dll(0x7E51_0000_0000, &[0x31, 0xC0, 0xC3], None));
    let key = crate::util::dll_key("ucl_dllmain_false.dll");
    for attempt in 0..2 {
        let r = load_game_dll(&p);
        assert!(r.as_ref().is_err_and(|e| e.contains("returned FALSE")), "attempt {attempt}: {:?}", r.map(|m| m.base));
        assert!(modules::find_mapped_by_name(&key).is_none(), "attempt {attempt}: still registered");
    }
    // the same code returning TRUE loads, once
    let p = write("ucl_dllmain_true.dll", &tiny_dll(0x7E52_0000_0000, &[0xB8, 1, 0, 0, 0, 0xC3], None));
    let m = load_game_dll(&p).unwrap();
    assert!(m.initialized.load(Ordering::Acquire));
    assert_eq!(load_game_dll(&p).unwrap().base, m.base);
}

/// An executable loaded as a library is mapped, its entry point is not called as a DllMain
/// (before: its mainCRTStartup ran with DllMain's arguments; here it returns 0, the load failed)
#[test]
fn an_exe_loaded_as_a_library_does_not_run_its_entry_point() {
    // xor eax, eax; ret
    let mut img = tiny_dll(0x7E54_0000_0000, &[0x31, 0xC0, 0xC3], None);
    img[0x56..0x58].copy_from_slice(&0x0022u16.to_le_bytes()); // executable | large address aware, not a DLL
    let p = write("ucl_exe_as_library.exe", &img);
    let m = load_game_dll(&p).expect("an EXE loads as a library");
    assert!(!m.is_dll);
    assert_eq!(load_game_dll(&p).unwrap().base, m.base);
}

/// An import table that does not parse: the load fails and the module – whose memory is
/// freed – is not found afterwards (before: still registered over freed memory, and a second
/// load returned it).
#[test]
fn a_dll_with_a_broken_import_table_is_not_left_registered() {
    // a descriptor at RVA 0x1010 whose name RVA lies outside the image
    let mut code = vec![0xB8, 1, 0, 0, 0, 0xC3];
    code.resize(0x10, 0xCC);
    for v in [0x1000u32, 0, 0, 0x7FFF_0000, 0x1000] {
        code.extend_from_slice(&v.to_le_bytes());
    }
    let p = write("ucl_bad_imports.dll", &tiny_dll(0x7E53_0000_0000, &code, Some((0x1010, 40))));
    let key = crate::util::dll_key("ucl_bad_imports.dll");
    for attempt in 0..2 {
        let r = load_game_dll(&p);
        assert!(r.as_ref().is_err_and(|e| e.contains("import table")), "attempt {attempt}: {:?}", r.map(|m| m.base));
        assert!(modules::find_mapped_by_name(&key).is_none(), "attempt {attempt}: still registered");
    }
}

#[test]
fn apply_patches_verifies_expect_restores_protection_and_skips_invalid() {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    unsafe {
        let size = 0x1000usize;
        let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as *mut u8;
        assert!(!base.is_null());
        std::ptr::copy_nonoverlapping([0x11u8, 0x22, 0x33, 0x44].as_ptr(), base.add(0x100), 4);
        std::ptr::copy_nonoverlapping([0xAAu8, 0xBB, 0xCC, 0xDD].as_ptr(), base.add(0x200), 4);
        let mut old = 0u32;
        assert_ne!(VirtualProtect(base as *const c_void, size, PAGE_READONLY, &mut old), 0);

        let patches = vec![
            crate::config::BytePatch {
                name: "valid".into(),
                enabled: true,
                module: String::new(),
                rva: "0x100".into(),
                expect: "11 22 33 44".into(),
                replace: "55 66 77 88".into(),
            },
            crate::config::BytePatch {
                name: "mismatch".into(),
                enabled: true,
                module: String::new(),
                rva: "0x200".into(),
                expect: "00 00 00 00".into(),
                replace: "FF FF FF FF".into(),
            },
            crate::config::BytePatch {
                name: "disabled".into(),
                enabled: false,
                module: String::new(),
                rva: "0x200".into(),
                expect: "AA BB CC DD".into(),
                replace: "01 02 03 04".into(),
            },
            crate::config::BytePatch {
                name: "wrong_module".into(),
                enabled: true,
                module: "other.dll".into(),
                rva: "0x200".into(),
                expect: "AA BB CC DD".into(),
                replace: "01 02 03 04".into(),
            },
            crate::config::BytePatch {
                name: "length_mismatch".into(),
                enabled: true,
                module: String::new(),
                rva: "0x200".into(),
                expect: "AA BB".into(),
                replace: "01 02 03".into(),
            },
            crate::config::BytePatch {
                name: "oob".into(),
                enabled: true,
                module: String::new(),
                rva: "0xFFE".into(),
                expect: "00 00 00 00".into(),
                replace: "11 11 11 11".into(),
            },
        ];

        let (applied, skipped) = apply_patches_to_image(base as usize, size, "main.exe", false, &patches);
        assert_eq!((applied, skipped), (1, 3));
        assert_eq!(std::slice::from_raw_parts(base.add(0x100), 4), &[0x55, 0x66, 0x77, 0x88]);
        assert_eq!(std::slice::from_raw_parts(base.add(0x200), 4), &[0xAA, 0xBB, 0xCC, 0xDD]);

        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        assert_ne!(VirtualQuery(base as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()), 0);
        assert_eq!(mbi.Protect, PAGE_READONLY);

        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}
