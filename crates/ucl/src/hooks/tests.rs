#![cfg(feature = "t-core-host")]
use super::*;
use windows_sys::Win32::System::Memory::*;

/// A hook's code goes into the hole below the module, not above it: the first hole there with
/// two free blocks, past one that is too small.
#[test]
fn hook_code_goes_into_the_first_hole_below_the_module() {
    const BLOCK: usize = 0x1_0000;
    const SPAN: usize = 8 << 30;
    unsafe {
        // a place of its own, more than 2 GiB from everything that has a detour
        let span = VirtualAlloc(std::ptr::null(), SPAN, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert_ne!(span, 0);
        assert_ne!(VirtualFree(span as *mut _, 0, MEM_RELEASE), 0);
        let module = span + SPAN / 2;
        let alloc = |at: usize| VirtualAlloc(at as *const _, BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize;
        assert_eq!(alloc(module), module);
        assert_eq!(alloc(module - 2 * BLOCK), module - 2 * BLOCK); // leaves a hole of one block
        let code = [0x48u8, 0x31, 0xC0, 0x48, 0x31, 0xC0, 0xC3];
        std::ptr::copy_nonoverlapping(code.as_ptr(), (module + 0x100) as *mut u8, code.len());

        let hole = module - 3 * BLOCK..module - 2 * BLOCK;
        let first = pool_below(module + 0x100).expect("a hole below");
        assert!(hole.contains(&first), "{first:#x} not in {hole:#x?}");
        let d = RawDetour::new((module + 0x100) as *const (), pool_below as *const ()).unwrap();
        let t = d.trampoline() as *const () as usize;
        assert!(hole.contains(&t), "{t:#x} not in {hole:#x?}");
    }
}
