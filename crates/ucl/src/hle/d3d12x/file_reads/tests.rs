#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// A read is known when it returns, or – an overlapped one – at the first look that finds it
/// done; reads elsewhere are nothing to UCL.
#[test]
fn a_finished_read_is_a_known_write() {
    let Some(u) = crate::gpu::uma::get() else { return };
    unsafe {
        let Some(p) = u.alloc(0x1_0000, 0x1000) else { return };
        let at = p as usize;
        let _refresh = super::super::title_textures::hold_refresh_for_test();
        let known = || super::super::title_textures::known_in(at, 0x1_0000);
        let mut heap = [0u8; 64];
        returned(true, 0, heap.as_mut_ptr() as *mut c_void, 64, std::ptr::null(), std::ptr::null());
        assert!(known().is_empty());
        let got = 0x300u32;
        returned(true, 0, p as *mut c_void, 0x1000, &got, std::ptr::null());
        assert_eq!(known(), vec![(at, 0x300)]);
        // an overlapped one, first unfinished
        let mut ov = [STATUS_PENDING, 0, 0, 0];
        returned(false, ERROR_IO_PENDING, (at + 0x4000) as *mut c_void, 0x2000, std::ptr::null(), ov.as_ptr() as *const c_void);
        returned(false, 5, (at + 0x8000) as *mut c_void, 0x2000, std::ptr::null(), ov.as_ptr() as *const c_void);
        take_finished();
        assert_eq!(known(), vec![(at, 0x300)], "still on its way");
        std::ptr::write_volatile(&mut ov[0], 0);
        take_finished();
        assert_eq!(known(), vec![(at, 0x300), (at + 0x4000, 0x2000)], "done (the refused one is not)");
        take_finished();
        assert_eq!(known().len(), 2, "once");
        super::super::title_textures::forget_known_in(at, 0x1_0000);
        u.free(at);
    }
}
