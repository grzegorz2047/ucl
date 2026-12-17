#![cfg(feature = "t-core-host")]
use super::*;

/// advapi32 imports go to kernelx: the registry functions the GDK thunks use for the device
/// type are UCL's, everything else is the real advapi32.
#[test]
fn console_user32_and_legacy_dlls_reach_the_pc_functions() {
    let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };
    let (a, s) = resolve_inner("minuserx.dll", &name("PeekMessageW"), 0);
    assert!(a != 0 && matches!(s, Source::System(ref d) if d == "user32.dll"), "{s:?}");
    // the title's window is the console's screen whichever way it is made (`hle::user`) …
    let (a, s) = resolve_inner("minuserx.dll", &name("CreateWindowExW"), 0);
    assert!(a != 0 && matches!(s, Source::Hle(ref m) if m == crate::hle::MINUSERX), "{s:?}");
    let (a, s) = resolve_inner("ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", &name("CreateWindowExW"), 0);
    assert!(a != 0 && matches!(s, Source::Hle(ref m) if m == crate::hle::MINUSERX), "{s:?}");
    // … and the rest of that API set is user32
    let (a, s) = resolve_inner("ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", &name("ShowWindow"), 0);
    assert!(a != 0 && matches!(s, Source::System(ref d) if d == "user32.dll"), "{s:?}");
    let (a, s) = resolve_inner("kernel32legacy.dll", &name("GetProcessAffinityMask"), 0);
    assert!(a != 0 && matches!(s, Source::System(_)), "{s:?}");
    let (a, s) = resolve_inner("kernel32legacy.dll", &name("SetThreadAffinityMask"), 0);
    assert!(a != 0 && matches!(s, Source::Hle(ref m) if m == crate::hle::KERNELX), "{s:?}");
    let (a, s) = resolve_inner("minappmodelx.dll", &name("RegisterAppStateChangeNotification"), 0);
    assert!(a != 0 && matches!(s, Source::Hle(ref m) if m == crate::hle::KERNELX), "{s:?}");
    let (a, s) = resolve_inner("advapi32legacy.dll", &name("RegOpenKeyW"), 0);
    assert!(a != 0 && matches!(s, Source::Hle(ref m) if m == crate::hle::KERNELX), "{s:?}");
    // Non-hooked advapi32legacy imports (including LSA policy & privilege APIs) fall through
    // to Windows' advapi32.dll / sechost.dll rather than becoming stubs.
    for sym in ["LsaOpenPolicy", "LsaQueryInformationPolicy", "LsaClose", "LookupPrivilegeValueW"] {
        let (a, s) = resolve_inner("advapi32legacy.dll", &name(sym), 0);
        assert!(a != 0 && matches!(s, Source::System(ref d) if d == "advapi32.dll" || d == "sechost.dll"), "{sym}: {s:?}");
    }
    let h = load_library("advapi32legacy.dll").expect("LoadLibrary(advapi32legacy.dll)");
    assert!(get_proc_address(h, &name("LsaOpenPolicy")).is_some(), "GetProcAddress(advapi32legacy, LsaOpenPolicy)");
}

#[test]
fn advapi32_imports_route_through_kernelx() {
    let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };
    let (a, s) = resolve_inner("advapi32.dll", &name("RegOpenKeyW"), 0);
    assert!(a != 0 && matches!(s, Source::Hle(ref m) if m == crate::hle::KERNELX), "{s:?}");
    let (a, s) = resolve_inner("advapi32.dll", &name("RegSetValueExW"), 0);
    assert!(a != 0 && matches!(s, Source::System(ref d) if d == "advapi32.dll"), "{s:?}");
}

#[test]
fn xmem_imports_route_through_kernelx() {
    let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };
    let (a, s) = resolve_inner("xmem.dll", &name("XMemIsToolsMemAvailable"), 0);
    assert!(a != 0 && matches!(s, Source::Hle(ref m) if m == crate::hle::KERNELX), "{s:?}");
}

#[test]
fn hle_alias_stubs_inherit_canonical_module_default() {
    let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };
    let e_notimpl = crate::util::E_NOTIMPL as u32 as u64;

    for (dll, sym) in [
        ("xgameplatform.dll", "XUnimplementedAliasProbe"),
        ("xgameruntime.thunks.dll", "XUnimplementedThunkProbe"),
        ("d3d12x.dll", "D3D12UnimplementedAliasProbe"),
    ] {
        let (addr, src) = resolve_inner(dll, &name(sym), 0);
        assert_eq!(src, Source::Stub, "{dll}!{sym}");
        let info = stubs::info_of_stub(addr).expect("stub info registered");
        assert_eq!(info.ret, e_notimpl, "{dll}!{sym} should inherit E_NOTIMPL");
        assert!(info.dll.eq_ignore_ascii_case(dll));
        let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(addr) };
        assert_eq!(f(), e_notimpl, "{dll}!{sym} thunk return");
    }

    // Kernel-family aliases keep default 0 (BOOL/handle APIs).
    let (addr, src) = resolve_inner("advapi32legacy.dll", &name("UnimplementedKernelAliasProbe"), 0);
    assert_eq!(src, Source::Stub);
    assert_eq!(stubs::info_of_stub(addr).unwrap().ret, 0);
}

#[test]
fn ordinal_imports_fall_through_only_to_matching_system_dll() {
    let ord1 = ImportName::Ordinal(1);
    let expected = system_proc("kernel32.dll", &ord1).expect("kernel32 ordinal #1 exists");
    let (addr, src) = resolve_inner("kernel32.dll", &ord1, 0);
    assert_eq!(src, Source::System("kernel32.dll".into()));
    assert_eq!(addr, expected);

    // Console-only kernelx aliases must NOT borrow unrelated ordinals from kernelbase/kernel32.
    let reg = registry();
    let kx = reg.module_by_name(crate::hle::KERNELX).unwrap();
    assert!(resolve_hle(kx, "kernelx.dll", &ord1).is_none());
    assert!(resolve_hle(kx, "advapi32legacy.dll", &ord1).is_none());
}

#[test]
fn mapped_forwarders_preserve_get_proc_address_contract_and_dotted_dll_names() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_NOACCESS};

    // Reserve two disjoint 64 KiB ranges (0 committed RAM) so test bases never collide with
    // real Windows DLLs in `modules::image_base_for_addr`.
    let target_base = unsafe { VirtualAlloc(std::ptr::null(), 0x10000, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    let proxy_base = unsafe { VirtualAlloc(std::ptr::null(), 0x10000, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(target_base, 0);
    assert_ne!(proxy_base, 0);

    let mut target_exports = crate::pe::OwnedExports::default();
    target_exports.by_name.insert("RealExport".into(), ExportTarget::Rva(0x1234));
    let target_mod = Arc::new(modules::MappedModule {
        name: "dotted.fwdtarget.dll".into(),
        path: PathBuf::from("dotted.fwdtarget.dll"),
        base: target_base,
        size: 0x10000,
        entry_rva: 0,
        is_dll: true,
        exports: target_exports,
        tls_callbacks: Mutex::new(Vec::new()),
        no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true),
        stack_reserve: 0,
    });
    modules::register_mapped(target_mod);

    let mut proxy_exports = crate::pe::OwnedExports::default();
    proxy_exports
        .by_name
        .insert("MissingFwd".into(), ExportTarget::Forwarder("nonexistent_fwd_target.MissingApi".into()));
    proxy_exports.by_name.insert(
        "MissingHleFwd".into(),
        ExportTarget::Forwarder("xgameruntime.thunks.XMissingForwardedApi".into()),
    );
    proxy_exports
        .by_name
        .insert("DottedFwd".into(), ExportTarget::Forwarder("dotted.fwdtarget.RealExport".into()));
    proxy_exports
        .by_name
        .insert("KernelFwd".into(), ExportTarget::Forwarder("KERNEL32.GetCurrentProcessId".into()));
    let proxy_mod = Arc::new(modules::MappedModule {
        name: "fwd_proxy_unit.dll".into(),
        path: PathBuf::from("fwd_proxy_unit.dll"),
        base: proxy_base,
        size: 0x10000,
        entry_rva: 0,
        is_dll: true,
        exports: proxy_exports,
        tls_callbacks: Mutex::new(Vec::new()),
        no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true),
        stack_reserve: 0,
    });
    modules::register_mapped(Arc::clone(&proxy_mod));

    let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };

    // GetProcAddress must return None (NOT synthesize a stub) on unresolvable forwarders.
    assert_eq!(get_proc_address(proxy_base, &name("MissingFwd")), None);
    assert_eq!(get_proc_address(proxy_base, &name("MissingHleFwd")), None);

    // Dotted DLL forwarders split on the LAST dot and resolve cleanly.
    assert_eq!(get_proc_address(proxy_base, &name("DottedFwd")), Some(target_base + 0x1234));
    assert_eq!(
        get_proc_address(proxy_base, &name("KernelFwd")),
        system_proc("kernel32.dll", &name("GetCurrentProcessId"))
    );

    // Static import resolution through a mapped forwarder still synthesizes a stub when missing,
    // including inheriting canonical E_NOTIMPL for dotted HLE alias forwarders.
    let (stub_addr, _) = resolve_inner("fwd_proxy_unit.dll", &name("MissingHleFwd"), 0);
    assert_eq!(
        stubs::info_of_stub(stub_addr).map(|i| i.ret),
        Some(crate::util::E_NOTIMPL as u32 as u64)
    );
}

fn module_path(h: usize) -> String {
    let mut buf = [0u16; 520];
    let n = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW(h as _, buf.as_mut_ptr(), 520) };
    String::from_utf16_lossy(&buf[..n as usize])
}

/// A failed LoadLibrary of a path does not make a later load of the bare name fail.
#[test]
fn failed_system_load_by_path_is_not_cached() {
    let missing = std::env::temp_dir().join(format!("ucl_resolver_missing_{}", std::process::id())).join("msimg32.dll");
    assert_eq!(load_library(missing.to_str().unwrap()), None);
    let h = load_library("msimg32.dll").expect("LoadLibrary(msimg32.dll) after a failed load by path");
    assert!(module_path(h).to_ascii_lowercase().ends_with("\\system32\\msimg32.dll"), "{}", module_path(h));
}

/// LoadLibrary of a path loads that file, not the System32 module cached under its name.
#[test]
fn system_load_by_path_loads_that_path() {
    let sys = load_library("version.dll").expect("LoadLibrary(version.dll)");
    let dir = std::env::temp_dir().join(format!("ucl_resolver_bypath_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let copy = dir.join("version.dll");
    std::fs::copy(module_path(sys), &copy).unwrap();
    let h = load_library(copy.to_str().unwrap()).expect("LoadLibrary(<temp>\\version.dll)");
    // Wine maps a builtin DLL (its version.dll is one) to the module already loaded under
    // that name, whatever path is given: there the copy cannot be told apart
    if !crate::util::under_wine() {
        assert_ne!(h, sys);
        assert!(module_path(h).eq_ignore_ascii_case(copy.to_str().unwrap()), "{}", module_path(h));
    }
    // the bare name still gives the System32 module
    assert_eq!(load_library("version.dll"), Some(sys));
}

#[test]
fn memory_status_import_matcher_handles_expected_symbols() {
    assert!(is_memory_status_import("GlobalMemoryStatusEx"));
    assert!(is_memory_status_import("globalmemorystatusex"));
    assert!(is_memory_status_import("GlobalMemoryStatus"));
    assert!(is_memory_status_import("K32GetProcessMemoryInfo"));
    assert!(is_memory_status_import("GetProcessMemoryInfo"));
    assert!(!is_memory_status_import("VirtualAlloc"));
    assert!(!is_memory_status_import("TitleMemoryStatus"));

    // Dynamic lookup via GetProcAddress must wrap GlobalMemoryStatusEx cleanly while preserving host output.
    let before = crate::hle::kernelx::memory_query_snapshot().global_memory_status_ex.calls;
    let k32 = load_library("kernel32.dll").expect("LoadLibrary(kernel32.dll)");
    let sym = ImportName::Name { hint: 0, name: "GlobalMemoryStatusEx".into() };
    let addr = get_proc_address(k32, &sym).expect("GetProcAddress(kernel32, GlobalMemoryStatusEx)");
    let f: unsafe extern "system" fn(*mut windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX) -> i32 =
        unsafe { std::mem::transmute(addr) };
    let mut ms: windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    ms.dwLength = std::mem::size_of_val(&ms) as u32;
    assert_ne!(unsafe { f(&mut ms) }, 0);
    assert!(ms.ullTotalPhys > 0);
    let after = crate::hle::kernelx::memory_query_snapshot().global_memory_status_ex.calls;
    assert!(after > before, "wrapped GetProcAddress(GlobalMemoryStatusEx) must increment query counter");
}

#[test]
fn set_thread_priority_routes_through_kernelx() {
    let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };
    let sym = name("SetThreadPriority");
    for dll in [
        "kernelx.dll",
        "kernel32.dll",
        "kernelbase.dll",
        "kernel32legacy.dll",
        "api-ms-win-core-processthreads-l1-1-0.dll",
    ] {
        let (addr, src) = resolve_inner(dll, &sym, 0);
        assert_eq!(
            addr,
            crate::hle::kernelx::SetThreadPriority as usize,
            "{dll}!SetThreadPriority must resolve to kernelx HLE"
        );
        assert!(
            matches!(src, Source::Hle(ref m) if m == crate::hle::KERNELX),
            "{dll}!SetThreadPriority: {src:?}"
        );
    }
    let k32 = load_library("kernel32.dll").expect("LoadLibrary(kernel32.dll)");
    assert_eq!(
        get_proc_address(k32, &sym),
        Some(crate::hle::kernelx::SetThreadPriority as usize),
        "GetProcAddress(kernel32.dll, SetThreadPriority) must prefer kernelx override"
    );
}
