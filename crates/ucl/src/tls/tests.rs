#![cfg(feature = "t-core-host")]
use super::*;
use crate::pe::{Layout, Pe, IMAGE_REL_BASED_DIR64};

#[test]
fn carrier_is_a_valid_pe_with_tls_imports_and_relocs() {
    let bytes = build_carrier_dll(0x3000);
    let pe = Pe::parse(&bytes, Layout::File).unwrap();
    assert!(pe.is_dll());
    assert!(pe.has_relocs());
    let tls = pe.tls().unwrap().unwrap();
    assert_eq!(tls.template_len(), 0x3000);
    assert_eq!(tls.size_of_zero_fill, 0);
    assert_eq!(pe.va_to_rva(tls.address_of_index), Some(DATA_RVA + OFF_INDEX));
    let relocs = pe.relocations().unwrap();
    assert_eq!(relocs.len(), 4);
    assert!(relocs.iter().all(|r| r.kind == IMAGE_REL_BASED_DIR64));
    let imps = pe.imports().unwrap();
    assert_eq!(imps.len(), 1);
    assert_eq!(imps[0].dll, "KERNEL32.dll");
    assert!(pe.size_of_image >= DATA_RVA + OFF_TEMPLATE + 0x3000);
}

#[test]
fn template_size_rounding() {
    assert_eq!(carrier_template_size_for(0), 16);
    assert_eq!(carrier_template_size_for(17), 32);
    assert_eq!(carrier_template_size_for(0x1000), 0x1000);
}

/// Diagnostic: which carrier variants does this Windows build honour?
/// `cargo test -p ucl carrier_variants_probe -- --ignored --nocapture`
#[test]
#[ignore]
fn carrier_variants_probe() {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let dir = std::env::temp_dir().join(format!("ucl_tls_probe_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (i, (entry, imp)) in [(false, false), (true, false), (false, true), (true, true)].into_iter().enumerate() {
        let bytes = build_carrier_dll_with(0x1000, CarrierOpts { entry_point: entry, with_import: imp });
        let p = dir.join(format!("probe{i}.dll"));
        std::fs::write(&p, bytes).unwrap();
        let h = unsafe { LoadLibraryW(wide(&p.to_string_lossy()).as_ptr()) };
        let idx = (!h.is_null())
            .then(|| unsafe { *((h as usize + (DATA_RVA + OFF_INDEX) as usize) as *const u32) });
        println!("entry={entry} import={imp} -> loaded={} index={idx:?}", !h.is_null());
    }
}

#[test]
fn windows_loads_carrier_and_allocates_full_block_for_all_threads() {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapValidate};
    let dir = std::env::temp_dir().join(format!("ucl_tls_test_{}", std::process::id()));
    let mut template = [0u8; 64];
    for (i, b) in template.iter_mut().enumerate() {
        *b = i as u8 ^ 0x5A;
    }
    let template: &'static [u8; 64] = Box::leak(Box::new(template));
    let mut index_var: u32 = 0xDEAD;
    let total = 0x2000u64;
    let idx = unsafe {
        install("unit", template.as_ptr() as usize, 64, total, &mut index_var, &dir).unwrap()
    };
    assert_eq!(index_var, idx);
    unsafe {
        let b = tls_block_of(current_teb(), idx);
        assert!(!b.is_null());
        assert_eq!(std::slice::from_raw_parts(b, 64), &template[..]);
        // the whole requested size is ours: writing it must not corrupt the heap
        std::ptr::write_bytes(b.add(64), 0xCC, total as usize - 64);
        assert_ne!(HeapValidate(GetProcessHeap(), 0, std::ptr::null()), 0);
        std::ptr::write_bytes(b.add(64), 0, total as usize - 64);
    }
    let ok = std::thread::spawn(move || unsafe {
        on_thread_attach();
        let b = tls_block_of(current_teb(), idx);
        !b.is_null() && std::slice::from_raw_parts(b, 64) == &template[..]
    })
    .join()
    .unwrap();
    assert!(ok);
}

#[test]
fn install_without_an_index_variable() {
    let dir = std::env::temp_dir().join(format!("ucl_tls_test_noidx_{}", std::process::id()));
    let template: &'static [u8; 16] = Box::leak(Box::new([0xA5u8; 16]));
    let idx = unsafe {
        install("unit-noidx", template.as_ptr() as usize, 16, 0x1000, std::ptr::null_mut(), &dir).unwrap()
    };
    assert_ne!(idx, NO_INDEX);
    unsafe {
        let b = tls_block_of(current_teb(), idx);
        assert!(!b.is_null());
        assert_eq!(std::slice::from_raw_parts(b, 16), &template[..]);
    }
}
