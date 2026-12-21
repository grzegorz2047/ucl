//! First-use diagnostics for the ERA v2 context table. Only installed with UCL_D3D11_DIAG.
use super::*;
use std::sync::Once;

pub(super) fn install(slots: &mut [usize; CTX_VTBL_LEN]) {
    slots[210] = sample_mask as usize;
    slots[225] = restart_index as usize;
    macro_rules! trace {
        ($($slot:literal),*) => { $(slots[$slot] = unassigned::<$slot> as usize;)* };
    }
    trace!(227, 229, 231, 240, 241, 242, 259, 260, 261, 264, 269, 270);
}

// Only sample register arguments. The signatures of these no-ops are unknown,
// so don't dereference candidate pointers or read extra arguments on the stack.
unsafe extern "system" fn unassigned<const SLOT: usize>(
    this: *mut c_void, a1: usize, a2: usize, a3: usize,
) -> HRESULT {
    static FIRST: [Once; CTX_VTBL_LEN] = [const { Once::new() }; CTX_VTBL_LEN];
    FIRST[SLOT].call_once(|| crate::xlog_info!(
        "d3d11x: DIAG v2 m_Function[{SLOT}] unassigned ctx={this:p} rdx={a1:#x} r8={a2:#x} r9={a3:#x}"
    ));
    ctx_noop(this, a1, a2, a3, 0)
}

unsafe extern "system" fn sample_mask(this: *mut c_void, mask: u64) {
    static FIRST: Once = Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: DIAG v2 m_Function[210] sample mask={mask:#018x}"));
    if uniform_sample_mask(mask).is_none() {
        static DIFFERENT: Once = Once::new();
        DIFFERENT.call_once(|| crate::xlog_warn!(
            "d3d11x: DIAG v2 m_Function[210] nonuniform sample mask={mask:#018x} unsupported"
        ));
    }
    ctx_set_sample_mask_v2(this, mask);
}

unsafe extern "system" fn restart_index(_: *mut c_void, index: u32) -> HRESULT {
    static FIRST: Once = Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: DIAG v2 m_Function[225] restart index={index:#x} (fixed PC strip cut)"));
    if !matches!(index, 0xffff | 0xffff_ffff) {
        static CUSTOM: Once = Once::new();
        CUSTOM.call_once(|| crate::xlog_warn!(
            "d3d11x: DIAG v2 m_Function[225] custom restart index={index:#x} unsupported"
        ));
    }
    S_OK
}

pub(super) fn esram(flags: u32, va: *mut c_void, pages: u32, list: *const u32) {
    static FIRST: Once = Once::new();
    FIRST.call_once(|| crate::xlog_info!(
        "d3d11x: DIAG D3DMapEsramMemory flags={flags:#x} va={va:p} pages={pages} list={list:p} (no page aliasing)"
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_table_changes_only_selected_v2_slots() {
        let mut slots = [ctx_noop as usize; CTX_VTBL_LEN];
        slots[210] = ctx_set_sample_mask_v2 as usize;
        slots[229] = ctx_v2_query_compression as usize;
        let before = slots;
        install(&mut slots);
        let changed: Vec<_> = (0..slots.len()).filter(|&i| slots[i] != before[i]).collect();
        assert_eq!(changed, [210, 225, 227, 229, 231, 240, 241, 242, 259, 260, 261, 264, 269, 270]);
        assert_eq!(context_x_vtbl()[210], ctx_set_fast_resources_debug as usize);
        // Verify slot 264 behaviorally so release codegen/ICF cannot cause false mismatches.
        let mut eop_val = 0u64;
        unsafe {
            let eop64: unsafe extern "system" fn(*mut c_void, *mut u64, u64, u32) =
                std::mem::transmute(context_x_vtbl()[264]);
            eop64(ptr::null_mut(), &mut eop_val, 0x0123_4567_89ab_cdef, 0);
        }
        assert_eq!(eop_val, 0x0123_4567_89ab_cdef);
        let noop = context_x_vtbl_v2()[268];
        for i in changed {
            let actual = context_x_vtbl_v2()[i];
            if d3d11_diag_enabled() {
                assert_eq!(actual, slots[i]);
            } else if i == 210 {
                assert_ne!(actual, noop);
            } else if i == 229 {
                let query: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u32) -> u32 =
                    unsafe { std::mem::transmute(actual) };
                assert_eq!(unsafe { query(ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0) }, 0);
            } else {
                // Compare against an untouched noop entry from the same vtable to avoid release CGU mismatches.
                assert_eq!(actual, noop);
            }
        }
    }

    #[test]
    fn placement_diagnostics_preserve_host_creation_errors() {
        unsafe extern "system" fn fail(
            _: *mut c_void, _: *const D3D11_TEXTURE2D_DESC, _: *const c_void, _: *mut *mut c_void,
        ) -> HRESULT {
            E_INVALIDARG
        }
        assert!(exports().contains(&("D3DMapEsramMemory", D3DMapEsramMemory as usize)));
        assert_eq!(device_x_vtbl()[71], dev_create_placement_rt_tex2d as usize);
        unsafe {
            let mut slots = [0; 6];
            slots[5] = fail as usize;
            let mut pc = slots.as_ptr();
            let mut dev: D3D11DeviceXObj = std::mem::zeroed();
            dev.inner = ptr::addr_of_mut!(pc).cast();
            let desc = D3D11_TEXTURE2D_DESC { Width: 16, Height: 16, ..Default::default() };
            let mut out = dev.inner;
            let hr = dev_create_placement_rt_tex2d(
                ptr::addr_of_mut!(dev).cast(), &desc, 0, 0, ptr::null(), &mut out,
            );
            assert_eq!(hr, E_INVALIDARG);
            assert!(out.is_null());
        }
    }

    #[test]
    fn sample_masks_preserve_blend_state_and_deferred_order() {
        type Ptr = *mut c_void;
        #[repr(C)]
        struct Mock { vtbl: *const usize, refs: u32, state: Ptr, factor: [f32; 4], mask: u32 }
        unsafe extern "system" fn get(this: Ptr, state: *mut Ptr, factor: *mut f32, mask: *mut u32) {
            let pc = &mut *this.cast::<Mock>();
            pc.refs += 1;
            *state = this;
            factor.cast::<[f32; 4]>().write(pc.factor);
            *mask = pc.mask;
        }
        unsafe extern "system" fn set(this: Ptr, state: Ptr, factor: *const f32, mask: u32) {
            let pc = &mut *this.cast::<Mock>();
            pc.state = state;
            pc.factor = factor.cast::<[f32; 4]>().read();
            pc.mask = mask;
        }
        unsafe extern "system" fn release(this: Ptr) -> u32 {
            let pc = &mut *this.cast::<Mock>();
            pc.refs -= 1;
            pc.refs
        }

        unsafe {
            let mut slots = [0; 92];
            slots[2] = release as usize;
            slots[35] = set as usize;
            slots[91] = get as usize;
            let factor = [0.0, 0.25, 0.5, 1.0];
            let mut pc = Mock { vtbl: slots.as_ptr(), refs: 1, state: ptr::null_mut(), factor, mask: 0 };
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.inner = ptr::addr_of_mut!(pc).cast();
            let this = ptr::addr_of_mut!(ctx).cast();
            let apply: unsafe extern "system" fn(Ptr, u64) = std::mem::transmute(context_x_vtbl_v2()[210]);
            apply(this, 0x0002_0002_0002_0002);
            assert_eq!((pc.state, pc.factor, pc.mask, pc.refs), (ctx.inner, factor, 0x0002_0002, 1));
            apply(this, 0x0001_0001_0001_0002);
            assert_eq!(pc.mask, 0x0002_0002);

            let mut rec = DeferredRecorder::new();
            ctx.recorder = &mut rec;
            apply(this, u64::MAX);
            ctx_om_set_blend_state(this, ptr::null_mut(), factor.as_ptr(), u32::MAX);
            apply(this, 0);
            ctx.recorder = ptr::null_mut();
            assert_eq!(pc.mask, 0x0002_0002);
            assert_eq!(rec.cmds.len(), 2);
            replay_recorded_cmds(this, &rec.cmds[..1], 0, false);
            assert_eq!((pc.state, pc.mask, pc.refs), (ctx.inner, u32::MAX, 1));
            replay_recorded_cmds(this, &rec.cmds[1..], 0, false);
            assert_eq!((pc.state, pc.factor, pc.mask), (ptr::null_mut(), factor, 0));
        }
    }
}
