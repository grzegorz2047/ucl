#![cfg(feature = "t-core-host")]
use super::*;
use windows_sys::Win32::Foundation::GetLastError;

unsafe fn region_state(addr: *const c_void) -> u32 {
    let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    assert_ne!(mem::VirtualQuery(addr, &mut mbi, std::mem::size_of_val(&mbi)), 0);
    mbi.State
}

#[test]
fn unreplaced_placeholder_rejects_commit_and_keeps_pages_reserved() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return;
        }
        SetLastError(0);
        assert!(super::super::VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER | REPLACE_PLACEHOLDER, mem::PAGE_NOACCESS).is_null());
        assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);

        let base = super::super::VirtualAlloc(std::ptr::null(), 2 * GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS);
        assert!(!base.is_null());

        SetLastError(0);
        assert!(super::super::VirtualAlloc(base, GRAIN, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);
        assert_eq!(region_state(base), mem::MEM_RESERVE);

        SetLastError(0);
        assert!(super::super::VirtualAlloc(base, GRAIN, mem::MEM_COMMIT | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE).is_null());
        assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);
        assert_eq!(region_state(base), mem::MEM_RESERVE);

        assert_eq!(super::super::VirtualFree(base, 0, mem::MEM_RELEASE), 1);
    }
}

#[test]
fn replaced_placeholder_bounds_commits_to_its_own_region() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let base = super::super::VirtualAlloc(std::ptr::null(), 3 * GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS);
        assert!(!base.is_null());
        let second = base.byte_add(GRAIN);
        let third = base.byte_add(2 * GRAIN);
        assert_eq!(super::super::VirtualFree(base, GRAIN, PRESERVE), 1);
        assert_eq!(super::super::VirtualFree(second, GRAIN, PRESERVE), 1);
        assert_eq!(super::super::VirtualAlloc(base, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE), base);
        assert_eq!(super::super::VirtualAlloc(second, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE), second);

        SetLastError(0);
        assert!(super::super::VirtualAlloc(base, 2 * GRAIN, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);

        SetLastError(0);
        assert!(super::super::VirtualAlloc(second.byte_add(GRAIN - 0x800), 0x801, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);
        assert_eq!(region_state(third), mem::MEM_RESERVE);

        SetLastError(0);
        assert!(super::super::VirtualAlloc(base, GRAIN, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);

        SetLastError(0);
        assert!(super::super::VirtualAlloc(base, 0, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);

        let sub = super::super::VirtualAlloc(base.byte_add(0x1234), 0x100, mem::MEM_COMMIT, mem::PAGE_READWRITE);
        assert_eq!(sub, base.byte_add(0x1000));
        *(base.byte_add(0x1234) as *mut u32) = 0xCAFE_BABE;
        assert_eq!(*(base.byte_add(0x1234) as *const u32), 0xCAFE_BABE);

        assert_eq!(super::super::VirtualFree(base, GRAIN, PRESERVE), 1);
        assert_eq!(super::super::VirtualFree(second, GRAIN, PRESERVE), 1);
        assert_eq!(super::super::VirtualFree(base, 3 * GRAIN, COALESCE), 1);
        assert_eq!(super::super::VirtualFree(base, 0, mem::MEM_RELEASE), 1);
    }
}

#[test]
fn split_and_coalesce_reject_degenerate_single_placeholder_operations() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let base = super::super::VirtualAlloc(std::ptr::null(), 2 * GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS);
        assert!(!base.is_null());

        SetLastError(0);
        assert_eq!(super::super::VirtualFree(base, 2 * GRAIN, PRESERVE), 0);
        assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);

        SetLastError(0);
        assert_eq!(super::super::VirtualFree(base, 2 * GRAIN, COALESCE), 0);
        assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);

        SetLastError(0);
        assert_eq!(super::super::VirtualFree(base, 0, COALESCE), 0);
        assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);

        assert_eq!(super::super::VirtualFree(base, GRAIN, PRESERVE), 1);
        assert_eq!(super::super::VirtualFree(base, 2 * GRAIN, COALESCE), 1);
        assert_eq!(super::super::VirtualFree(base, 0, mem::MEM_RELEASE), 1);
    }
}
