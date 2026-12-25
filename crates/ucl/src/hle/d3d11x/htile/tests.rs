use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0, D3D_SRV_DIMENSION_BUFFEREX, D3D_SRV_DIMENSION_TEXTURE2DMS,
};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[test]
fn warp_htile_resolve_only_substitutes_matching_dispatch_inputs() {
    unsafe {
        let (mut device, mut context) = (None, None);
        if D3D11CreateDevice(
            None, D3D_DRIVER_TYPE_WARP, Default::default(), Default::default(),
            Some(&[D3D_FEATURE_LEVEL_11_0]), D3D11_SDK_VERSION, Some(&mut device), None, Some(&mut context),
        ).is_err() {
            return crate::gpu::recomp::runner::skip_test("D3D11 WARP unavailable");
        }
        let (device, ctx) = (device.unwrap(), context.unwrap());
        if device.CheckMultisampleQualityLevels(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 2).unwrap_or(0) == 0 {
            return crate::gpu::recomp::runner::skip_test("WARP lacks 2x MSAA depth/stencil");
        }
        let texture = |format, samples, bind: D3D11_BIND_FLAG| {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 64, Height: 64, MipLevels: 1, ArraySize: 1, Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
                BindFlags: bind.0 as u32, ..Default::default()
            };
            let mut tex = None;
            device.CreateTexture2D(&desc, None, Some(&mut tex)).unwrap();
            tex.unwrap()
        };
        let depth = || texture(DXGI_FORMAT_R32G8X24_TYPELESS, 2, D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE);
        let (scene, copy) = (depth(), depth());
        let desc = D3D11_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D11_DSV_DIMENSION_TEXTURE2DMS, ..Default::default()
        };
        let mut dsv = None;
        device.CreateDepthStencilView(&scene, Some(&desc), Some(&mut dsv)).unwrap();
        let dsv = dsv.unwrap();
        let mut state = super::State::default();
        let capture = |state: &mut super::State| {
            ctx.OMSetRenderTargets(None, &dsv);
            state.unbind(&ctx);
            ctx.OMSetRenderTargets(None, None);
        };

        let raw = || {
            // Both the lookup table and the padded 8x8 tile grid occupy one 4 KiB page.
            let mut buffer = None;
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: 4096, BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                MiscFlags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32, ..Default::default()
            };
            device.CreateBuffer(&desc, None, Some(&mut buffer)).unwrap();
            let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D_SRV_DIMENSION_BUFFEREX,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    BufferEx: D3D11_BUFFEREX_SRV { FirstElement: 0, NumElements: 1024, Flags: D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32 },
                },
            };
            let mut srv = None;
            device.CreateShaderResourceView(&buffer.unwrap(), Some(&desc), Some(&mut srv)).unwrap();
            srv.unwrap()
        };
        let plane = |format| {
            let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: format, ViewDimension: D3D_SRV_DIMENSION_TEXTURE2DMS, ..Default::default()
            };
            let mut srv = None;
            device.CreateShaderResourceView(&copy, Some(&desc), Some(&mut srv)).unwrap();
            srv.unwrap()
        };
        let output = |format| {
            let mut uav = None;
            device.CreateUnorderedAccessView(&texture(format, 1, D3D11_BIND_UNORDERED_ACCESS), None, Some(&mut uav)).unwrap();
            uav.unwrap()
        };
        let formats = [DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT];
        let inputs = [Some(raw()), Some(raw()), Some(plane(formats[0])), Some(plane(formats[1]))];
        let outputs = [Some(output(DXGI_FORMAT_R32_FLOAT)), Some(output(DXGI_FORMAT_R8_UINT))];
        ctx.CSSetShaderResources(0, Some(&inputs));
        ctx.CSSetUnorderedAccessViews(0, 2, Some(outputs.as_ptr()), None);
        let bound = || {
            let mut slots = [None, None, None, None];
            ctx.CSGetShaderResources(0, Some(&mut slots));
            slots
        };
        capture(&mut state);
        assert!(state.prepare(&ctx, [7, 8, 1]).is_none());
        assert!(state.prepare(&ctx, [8, 8, 1]).is_none(), "a non-match consumes the snapshot");
        assert_eq!(bound(), inputs);
        capture(&mut state);
        let previous = state.prepare(&ctx, [8, 8, 1]).expect("matching depth resolve");
        assert_eq!(previous.as_slice(), &inputs[1..]);
        let active = bound();
        assert_eq!(active[0], inputs[0]);
        let mut view = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
        let expanded = active[1].as_ref().unwrap();
        assert_ne!(expanded.GetResource().unwrap(), inputs[1].as_ref().unwrap().GetResource().unwrap());
        expanded.GetDesc(&mut view);
        assert_eq!(view.Format, DXGI_FORMAT_R32_TYPELESS);
        assert_eq!(view.ViewDimension, D3D_SRV_DIMENSION_BUFFEREX);
        assert_eq!(view.Anonymous.BufferEx.Flags, D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32);
        assert_eq!(view.Anonymous.BufferEx.NumElements, 1024);
        for (slot, format) in active[2..].iter().zip(formats) {
            let srv = slot.as_ref().unwrap();
            assert_eq!(srv.GetResource().unwrap(), dsv.GetResource().unwrap());
            srv.GetDesc(&mut view);
            assert_eq!(view.Format, format);
            assert_eq!(view.ViewDimension, D3D_SRV_DIMENSION_TEXTURE2DMS);
        }
        ctx.CSSetShaderResources(1, Some(&previous));
        assert_eq!(bound(), inputs);

        let mut staging = None;
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: 4096, Usage: D3D11_USAGE_STAGING, CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32, ..Default::default()
        };
        device.CreateBuffer(&desc, None, Some(&mut staging)).unwrap();
        let staging = staging.unwrap();
        ctx.CopyResource(&staging, &expanded.GetResource().unwrap());
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        ctx.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
        let words = std::slice::from_raw_parts(mapped.pData.cast::<u32>(), 1024);
        let all_expanded = words.iter().all(|&word| word == 0x20f);
        ctx.Unmap(&staging, 0);
        assert!(all_expanded, "the entire HTILE page must select uncompressed samples");
    }
}

#[test]
fn keep_targets_preserves_depth_until_indirect_dispatch_on_both_paths() {
    use super::super::{
        ctx_dispatch_indirect, ctx_om_set_rt_uav, replay_recorded_cmds, D3D11ContextXV2Obj, DeferredRecorder,
    };
    use std::{ffi::c_void, ptr};

    #[repr(C)]
    struct MockContext {
        vtbl: *const usize,
        depth: *mut c_void,
        captures: usize,
        binds: Vec<(u32, u32, u32, *mut c_void, Option<u32>)>,
        dispatches: Vec<(*mut c_void, u32)>,
    }
    unsafe extern "system" fn add_ref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn release(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn get_targets(
        this: *mut c_void, _: u32, _: *mut *mut c_void, out: *mut *mut c_void,
    ) {
        let pc = &mut *this.cast::<MockContext>();
        pc.captures += 1;
        *out = pc.depth;
        add_ref(pc.depth);
    }
    unsafe extern "system" fn set_targets(
        this: *mut c_void, nr: u32, _: *const *mut c_void, _: *mut c_void,
        start: u32, nu: u32, uavs: *const *mut c_void, counts: *const u32,
    ) {
        let view = if uavs.is_null() { ptr::null_mut() } else { *uavs };
        (*this.cast::<MockContext>()).binds.push((nr, start, nu, view, counts.as_ref().copied()));
    }
    unsafe extern "system" fn set_rt_noop(
        _: *mut c_void, _: u32, _: *const *mut c_void, _: *mut c_void,
    ) {}
    unsafe extern "system" fn cs_srvs_noop(
        _: *mut c_void, _: u32, _: u32, _: *const *mut c_void,
    ) {}
    unsafe extern "system" fn get_cs_uavs_noop(
        _: *mut c_void, _: u32, _: u32, _: *mut *mut c_void,
    ) {}
    unsafe extern "system" fn get_shader_noop(
        _: *mut c_void, _: *mut *mut c_void, _: *mut *mut c_void, _: *mut u32,
    ) {}
    unsafe extern "system" fn dispatch(this: *mut c_void, args: *mut c_void, offset: u32) {
        (*this.cast::<MockContext>()).dispatches.push((args, offset));
    }

    unsafe {
        let mut slots = [0usize; 108];
        slots[33] = set_rt_noop as usize;
        slots[34] = set_targets as usize;
        slots[42] = dispatch as usize;
        slots[67] = cs_srvs_noop as usize;
        slots[89] = get_targets as usize;
        slots[106] = get_cs_uavs_noop as usize;
        slots[107] = get_shader_noop as usize;
        let vtbl = [0, add_ref as usize, release as usize];
        let mut depth = vtbl.as_ptr();
        let mut view = vtbl.as_ptr();
        let mut args = vtbl.as_ptr();
        let uav = ptr::addr_of_mut!(view).cast();
        let buffer = ptr::addr_of_mut!(args).cast();
        for deferred in [false, true] {
            let mut pc = MockContext {
                vtbl: slots.as_ptr(), depth: ptr::addr_of_mut!(depth).cast(), captures: 0,
                binds: Vec::new(), dispatches: Vec::new(),
            };
            let mut imm = D3D11ContextXV2Obj::test_context();
            imm.abi_v2 = 1;
            imm.inner = ptr::addr_of_mut!(pc).cast();
            let immediate = ptr::addr_of_mut!(imm).cast();
            let mut rec = DeferredRecorder::new();
            let mut def = D3D11ContextXV2Obj::test_context();
            def.abi_v2 = 1;
            def.recorder = ptr::addr_of_mut!(rec);
            let caller = if deferred { ptr::addr_of_mut!(def).cast() } else { immediate };

            // Explicitly unbind the DSV while keeping UAVs, then change only a UAV.
            ctx_om_set_rt_uav(caller, 0, ptr::null(), ptr::null_mut(), 0,
                D3D11_KEEP_UNORDERED_ACCESS_VIEWS, ptr::null(), ptr::null());
            ctx_om_set_rt_uav(caller, D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL,
                ptr::null(), ptr::null_mut(), 2, 1, &uav, &7);
            if deferred {
                assert!(pc.binds.is_empty());
                replay_recorded_cmds(immediate, &rec.cmds, 0, false);
                rec.cmds.clear();
            }
            assert_eq!(pc.binds, [
                (0, 0, u32::MAX, ptr::null_mut(), None),
                (u32::MAX, 2, 1, uav, Some(7)),
            ]);
            assert_eq!(pc.captures, 1);
            assert!(imm.htile.pending.is_some());

            ctx_dispatch_indirect(caller, buffer, 12);
            if deferred {
                assert!(pc.dispatches.is_empty());
                assert!(imm.htile.pending.is_some());
                replay_recorded_cmds(immediate, &rec.cmds, 0, false);
            }
            assert_eq!(pc.dispatches, [(buffer, 12)]);
            assert!(imm.htile.pending.is_none());
        }
    }
}
