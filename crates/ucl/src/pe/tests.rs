#![cfg(feature = "t-core-host")]
use super::*;

fn system_file(name: &str) -> Vec<u8> {
    let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
    std::fs::read(format!("{root}\\System32\\{name}")).expect("read system dll")
}

#[test]
fn rejects_non_pe() {
    assert_eq!(Pe::parse(b"h", Layout::File).err(), Some(PeError::Truncated("DOS")));
    assert_eq!(Pe::parse(b"hello", Layout::File).err(), Some(PeError::BadMagic("MZ")));
    let mut buf = vec![0u8; 256];
    buf[0] = b'M';
    buf[1] = b'Z';
    buf[0x3C] = 0x40;
    assert_eq!(Pe::parse(&buf, Layout::File).err(), Some(PeError::BadMagic("PE")));
}

// A small file can map readable directory fields near the u32 RVA limit. Using an
// unmapped high RVA would fail the first read and miss overflow in later fields.
fn directory_at_rva(dir: usize, rva: u32, payload: &[u8]) -> Vec<u8> {
    let mut data = vec![0u8; 0x200 + payload.len()];
    data[..2].copy_from_slice(b"MZ");
    data[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    data[0x40..0x44].copy_from_slice(b"PE\0\0");
    data[0x44..0x46].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    data[0x46..0x48].copy_from_slice(&1u16.to_le_bytes());
    data[0x54..0x56].copy_from_slice(&240u16.to_le_bytes());
    let opt = 0x58;
    data[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes());
    data[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
    data[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
    let d = opt + 112 + dir * 8;
    data[d..d + 4].copy_from_slice(&rva.to_le_bytes());
    data[d + 4..d + 8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let sec = opt + 240;
    data[sec + 8..sec + 12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    data[sec + 12..sec + 16].copy_from_slice(&rva.to_le_bytes());
    data[sec + 16..sec + 20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    data[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes());
    data[0x200..].copy_from_slice(payload);
    data
}

#[test]
fn import_descriptor_field_rva_overflow_is_error() {
    for offset in [12u32, 16] {
        let rva = u32::MAX - offset + 1;
        let data = directory_at_rva(DIR_IMPORT, rva, &[0; 20]);
        let pe = Pe::parse(&data, Layout::File).unwrap();
        assert_eq!(pe.u32_at(rva), Some(0));
        assert!(matches!(pe.imports(), Err(PeError::BadRva(_))), "offset {offset}");
    }
}

#[test]
fn delay_import_descriptor_field_rva_overflow_is_error() {
    for offset in [4u32, 8, 12, 16] {
        let rva = u32::MAX - offset + 1;
        let data = directory_at_rva(DIR_DELAY_IMPORT, rva, &[0; 32]);
        let pe = Pe::parse(&data, Layout::File).unwrap();
        assert_eq!(pe.u32_at(rva), Some(0));
        assert!(matches!(pe.delay_imports(), Err(PeError::BadRva(_))), "offset {offset}");
    }
}

#[test]
fn relocation_block_field_rva_overflow_is_error() {
    let data = directory_at_rva(DIR_BASERELOC, 0xFFFF_FFFC, &[0; 8]);
    let pe = Pe::parse(&data, Layout::File).unwrap();
    assert_eq!(pe.u32_at(0xFFFF_FFFC), Some(0));
    assert!(matches!(pe.relocations(), Err(PeError::BadRva(_))));
}

#[test]
fn relocation_entry_rva_overflow_is_error() {
    for (rva, size) in [(0xFFFF_FFF8, 10u32), (0xFFFF_FFF0, 18)] {
        let mut payload = vec![0u8; size as usize];
        payload[4..8].copy_from_slice(&size.to_le_bytes());
        let data = directory_at_rva(DIR_BASERELOC, rva, &payload);
        let pe = Pe::parse(&data, Layout::File).unwrap();
        assert_eq!(pe.u32_at(rva + 4), Some(size));
        assert!(matches!(pe.relocations(), Err(PeError::BadRva(_))), "RVA {rva:#x}");
    }
}

#[test]
fn tls_field_rva_overflow_is_error() {
    for offset in [8u32, 16, 24, 32, 36] {
        let rva = u32::MAX - offset + 1;
        let data = directory_at_rva(DIR_TLS, rva, &[0; 40]);
        let pe = Pe::parse(&data, Layout::File).unwrap();
        assert_eq!(pe.u64_at(rva), Some(0));
        assert!(matches!(pe.tls(), Err(PeError::BadRva(_))), "offset {offset}");
    }
}

#[test]
fn high_rva_directories_without_overflow_are_readable() {
    for rva in [0x1000, 0xFFFF_FF00] {
        let data = directory_at_rva(DIR_IMPORT, rva, &[0; 20]);
        assert!(Pe::parse(&data, Layout::File).unwrap().imports().unwrap().is_empty());
        let data = directory_at_rva(DIR_DELAY_IMPORT, rva, &[0; 32]);
        assert!(Pe::parse(&data, Layout::File).unwrap().delay_imports().unwrap().is_empty());
        let mut reloc = [0u8; 10];
        reloc[4..8].copy_from_slice(&10u32.to_le_bytes());
        reloc[8..10].copy_from_slice(&((IMAGE_REL_BASED_DIR64 << 12) | 0x20).to_le_bytes());
        let data = directory_at_rva(DIR_BASERELOC, rva, &reloc);
        assert_eq!(Pe::parse(&data, Layout::File).unwrap().relocations().unwrap(),
            vec![Reloc { rva: 0x20, kind: IMAGE_REL_BASED_DIR64 }]);
        let data = directory_at_rva(DIR_TLS, rva, &[0; 40]);
        assert_eq!(Pe::parse(&data, Layout::File).unwrap().tls().unwrap(), Some(TlsDir::default()));
    }
}

#[test]
fn parses_kernel32_exports_and_imports() {
    let data = system_file("kernel32.dll");
    let pe = Pe::parse(&data, Layout::File).unwrap();
    assert!(pe.is_dll());
    assert!(pe.has_relocs());
    let ex = OwnedExports::from_pe(&pe).unwrap();
    assert!(ex.by_name.contains_key("CreateFileW"));
    assert!(ex.by_name.contains_key("GetProcAddress"));
    // kernel32 forwards plenty of functions to NTDLL / api sets
    assert!(ex.by_name.values().any(|t| matches!(t, ExportTarget::Forwarder(_))));
    let imps = pe.imports().unwrap();
    assert!(imps.iter().any(|d| d.dll.to_ascii_lowercase().starts_with("api-ms-win-")
        || d.dll.eq_ignore_ascii_case("ntdll.dll")));
    assert!(pe.relocations().unwrap().iter().all(|r| r.kind == IMAGE_REL_BASED_DIR64));
}

/// Malformed directories are errors, not panics or runaway loops (#106): a relocation block
/// claiming more than the directory holds, import descriptors at the end of the address space.
#[test]
fn malformed_relocations_and_imports_are_errors() {
    let mut data = system_file("kernel32.dll");
    let (reloc, import) = {
        let pe = Pe::parse(&data, Layout::File).unwrap();
        (pe.dir(DIR_BASERELOC), pe.dir(DIR_IMPORT))
    };
    let pe = Pe::parse(&data, Layout::File).unwrap();
    let first_block = pe.rva_to_offset(reloc.rva).unwrap();
    drop(pe);
    // the first block's size: larger than the whole directory
    data[first_block + 4..first_block + 8].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    let pe = Pe::parse(&data, Layout::File).unwrap();
    assert!(matches!(pe.relocations(), Err(PeError::BadRva(_))));
    drop(pe);
    data[first_block + 4..first_block + 8].copy_from_slice(&(reloc.size + 8).to_le_bytes());
    let pe = Pe::parse(&data, Layout::File).unwrap();
    assert!(matches!(pe.relocations(), Err(PeError::BadRva(_))));
    drop(pe);
    // the import directory at the top of the address space: its descriptors' offsets overflow
    let dirs_off = {
        let pe = Pe::parse(&data, Layout::File).unwrap();
        // the data directories follow the optional header: find the import entry by value
        let needle = [import.rva.to_le_bytes(), import.size.to_le_bytes()].concat();
        data[..pe.size_of_headers as usize].windows(8).position(|w| w == needle.as_slice()).unwrap()
    };
    data[dirs_off..dirs_off + 4].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    let pe = Pe::parse(&data, Layout::File).unwrap();
    assert!(pe.imports().is_err());
}

#[test]
fn parses_own_test_binary_tls() {
    // The test harness itself is an x64 Rust binary with static TLS.
    let me = std::env::current_exe().unwrap();
    let data = std::fs::read(me).unwrap();
    let pe = Pe::parse(&data, Layout::File).unwrap();
    assert!(!pe.is_dll());
    let tls = pe.tls().unwrap().expect("rust binaries have a TLS directory");
    assert!(tls.end_raw >= tls.start_raw);
    assert!(pe.va_to_rva(tls.address_of_index).is_some());
}
