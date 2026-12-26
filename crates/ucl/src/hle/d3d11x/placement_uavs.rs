//! Memory that compute shaders write through the title's own buffers.
//!
//! A placement buffer has a host copy, so what a shader writes to it never reaches the guest
//! address. The title then reads the same memory through a texture descriptor. The buffer joins
//! the resident views (`GpuResidentUavStore`) here, where such a descriptor finds its data.

use std::ffi::c_void;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use windows::core::{Interface, GUID};
use windows::Win32::Graphics::Direct3D11::*;

use super::{
    ce_uav_shadow_remove, dispatch_prefixes, gpu_resident_uav_store, next_resident_uav_gen, D3D11ContextXObj,
    D3D11ContextXV2Obj, GpuResidentUavEntry, CE_INLINE_UAV_MAX_BYTES, HAS_GPU_RESIDENT_UAVS,
};

/// On the host buffer: its device, its guest address and the title's bind flags.
const PLACE: GUID = GUID::from_u128(0x91c4b7e6_0f3a_4d25_b1d8_6e27c5a0834f);
type Place = [usize; 3];

/// Smaller buffers hold counters and the like, no textures.
const MIN_BYTES: usize = 64 * 1024;
const CAP: usize = 8;
static ANY: AtomicBool = AtomicBool::new(false);
/// Addresses of the host buffers that got a `PLACE`. Another object may have the address by now.
static KNOWN: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Remembers where a new placement buffer that shaders can write lies.
pub(super) unsafe fn created(pc_dev: *mut c_void, pc_buf: *mut c_void, va: usize, bind: u32) {
    if let Some(buf) = ID3D11Buffer::from_raw_borrowed(&pc_buf) {
        let place: Place = [pc_dev as usize, va, bind as usize];
        if buf.SetPrivateData(&PLACE, size_of::<Place>() as u32, Some(place.as_ptr().cast())).is_ok() {
            KNOWN.lock().unwrap().get_or_insert_default().insert(pc_buf as usize);
        }
    }
}

unsafe fn place_of(pc_buf: *mut c_void) -> Option<Place> {
    if !KNOWN.lock().unwrap().as_ref()?.contains(&(pc_buf as usize)) { return None; }
    let buf = ID3D11DeviceChild::from_raw_borrowed(&pc_buf)?;
    let mut place = Place::default();
    let mut size = size_of::<Place>() as u32;
    buf.GetPrivateData(&PLACE, &mut size, Some(place.as_mut_ptr().cast())).ok()?;
    Some(place)
}

/// True if only UCL wants to read this host buffer as a resource. Its guest memory says nothing
/// about what shaders have written then.
pub(super) unsafe fn added_srv_access(pc_buf: *mut c_void) -> bool {
    place_of(pc_buf).is_some_and(|place| place[2] & D3D11_BIND_SHADER_RESOURCE.0 as usize == 0)
}

/// Call it after a dispatch, with the views still bound.
pub(super) unsafe fn dispatched(this: *mut c_void, inner: *mut c_void) {
    let Some(ctx) = ID3D11DeviceContext::from_raw_borrowed(&inner) else { return };
    // The views that the shader declares, or 0 if they aren't known.
    let declared = if (*this.cast::<D3D11ContextXObj>()).abi_v2 == 1 {
        (*this.cast::<D3D11ContextXV2Obj>()).cs_uav_mask
    } else {
        0
    };
    let mut views: [Option<ID3D11UnorderedAccessView>; 8] = Default::default();
    ctx.CSGetUnorderedAccessViews(0, Some(&mut views));
    for (slot, view) in views.iter().enumerate() {
        let Some(view) = view else { continue };
        if declared != 0 && declared >> slot & 1 == 0 { continue; }
        let Ok(res) = view.GetResource() else { continue };
        if ANY.load(Ordering::Acquire) && raise(res.as_raw() as usize) { continue; }
        let Some([pc_dev, va, _]) = place_of(res.as_raw()) else { continue };
        if let Ok(buf) = res.cast::<ID3D11Buffer>() { add(&buf, pc_dev, va); }
    }
}

/// Notes another write to a buffer that is in the store.
pub(super) fn overwritten(pc_buf: *mut c_void) {
    if ANY.load(Ordering::Acquire) { raise(pc_buf as usize); }
}

pub(super) unsafe fn overwritten_view(pc_view: *mut c_void) {
    if !ANY.load(Ordering::Acquire) { return; }
    let Some(view) = ID3D11UnorderedAccessView::from_raw_borrowed(&pc_view) else { return };
    if let Ok(res) = view.GetResource() { overwritten(res.as_raw()); }
}

fn raise(pc_buf: usize) -> bool {
    let mut store = gpu_resident_uav_store().lock().unwrap();
    let Some(at) = store.entries.iter().position(|e| e.title && e.pc_buf == pc_buf) else { return false };
    let Some(mut e) = store.entries.remove(at) else { return false };
    e.write_gen = next_resident_uav_gen();
    store.entries.push_back(e);
    true
}

unsafe fn add(buf: &ID3D11Buffer, pc_dev: usize, va: usize) {
    let mut desc = D3D11_BUFFER_DESC::default();
    buf.GetDesc(&mut desc);
    let len = desc.ByteWidth as usize;
    let structured = desc.MiscFlags & D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32 != 0;
    // What the CPU can write may change without a notice, and a stale copy would hide it.
    if !structured || desc.StructureByteStride != 4 || !(MIN_BYTES..=CE_INLINE_UAV_MAX_BYTES).contains(&len)
        || dispatch_prefixes(va, len).0 >= len
    {
        return;
    }
    let raw_dev = pc_dev as *mut c_void;
    let Some(dev) = ID3D11Device::from_raw_borrowed(&raw_dev) else { return };
    let (mut srv, mut uav) = (None, None);
    if dev.CreateShaderResourceView(buf, None, Some(&mut srv)).is_err()
        || dev.CreateUnorderedAccessView(buf, None, Some(&mut uav)).is_err()
    {
        return;
    }
    let (Some(srv), Some(uav)) = (srv, uav) else { return };
    let mut store = gpu_resident_uav_store().lock().unwrap();
    let old = store.evict(true, CAP);
    store.entries.push_back(GpuResidentUavEntry {
        pc_dev,
        pc_buf: buf.clone().into_raw() as usize,
        pc_uav: uav.into_raw() as usize,
        pc_srv: srv.into_raw() as usize,
        staging_buf: 0,
        va,
        stride: 4,
        num_records: desc.ByteWidth / 4,
        byte_len: len,
        write_gen: next_resident_uav_gen(),
        readback_gen: 0,
        title: true,
    });
    drop(store);
    HAS_GPU_RESIDENT_UAVS.store(true, Ordering::Release);
    ANY.store(true, Ordering::Release);
    old.into_iter().for_each(|e| release(e));
}

unsafe fn release(e: GpuResidentUavEntry) {
    // The copy for the CPU would hide what is in the guest memory from now on.
    if e.readback_gen != 0 {
        let taken = gpu_resident_uav_store().lock().unwrap().entries.iter().any(|x| x.va == e.va);
        if !taken { ce_uav_shadow_remove(e.va); }
    }
    for p in [e.staging_buf, e.pc_srv, e.pc_uav, e.pc_buf] {
        if p != 0 { drop(windows::core::IUnknown::from_raw(p as *mut c_void)); }
    }
}

/// Forgets the title's buffers at an address that the CPU can write by now.
pub(super) unsafe fn drop_stale(pc_dev: usize, va: usize) {
    if !ANY.load(Ordering::Acquire) { return; }
    let here = |e: &GpuResidentUavEntry| e.title && e.pc_dev == pc_dev && e.va == va;
    let len = {
        let store = gpu_resident_uav_store().lock().unwrap();
        store.entries.iter().filter(|e| here(e)).map(|e| e.byte_len).max()
    };
    let Some(len) = len else { return };
    if dispatch_prefixes(va, len).0 >= len { forget(here); }
}

/// The title filled this memory, so what shaders wrote before is gone.
pub(super) unsafe fn filled(at: usize, len: usize) {
    if !ANY.load(Ordering::Acquire) { return; }
    forget(|e| e.title && e.va < at.saturating_add(len) && at < e.va + e.byte_len);
}

unsafe fn forget(which: impl Fn(&GpuResidentUavEntry) -> bool) {
    let mut store = gpu_resident_uav_store().lock().unwrap();
    let mut old = Vec::new();
    while let Some(at) = store.entries.iter().position(&which) { old.extend(store.entries.remove(at)); }
    drop(store);
    old.into_iter().for_each(|e| release(e));
}

#[cfg(test)]
mod tests {
    use super::super::{
        ce_uav_shadow_store_write, detile_legacy_2d_mip0, dev_create_placement_buffer, dev_create_srv, gpu_uav_blit,
        lookup_gpu_resident_uav, raw_uav_gpu_copy_mode, replay_recorded_cmds, with_ce_uav_shadow, D3D11DeviceXObj,
        RecCmd, RetainedPc, DEVICE_WRAPPER_MAGIC,
    };
    use super::*;
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0};
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE,
    };

    #[test]
    fn a_texture_finds_what_a_shader_wrote_to_a_placement_buffer() {
        const PITCH: usize = 256;
        const LEN: usize = PITCH * 128 * 2;
        unsafe {
            let (mut device, mut context) = (None, None);
            if D3D11CreateDevice(
                None, D3D_DRIVER_TYPE_WARP, Default::default(), Default::default(),
                Some(&[D3D_FEATURE_LEVEL_11_0]), D3D11_SDK_VERSION, Some(&mut device), None, Some(&mut context),
            ).is_err() {
                return crate::gpu::recomp::runner::skip_test("D3D11 WARP unavailable");
            }
            let (device, ctx) = (device.unwrap(), context.unwrap());
            let dev = device.as_raw() as usize;
            let texels: Vec<u16> = (0..LEN / 2).map(|i| (i as u16).wrapping_mul(40503)).collect();
            let bytes: Vec<u8> = texels.iter().flat_map(|t| t.to_le_bytes()).collect();
            let buffer = |va: usize| {
                let desc = D3D11_BUFFER_DESC {
                    ByteWidth: LEN as u32, StructureByteStride: 4,
                    BindFlags: (D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE).0 as u32,
                    MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32, ..Default::default()
                };
                let init = D3D11_SUBRESOURCE_DATA { pSysMem: bytes.as_ptr().cast(), ..Default::default() };
                let (mut buf, mut view) = (None, None);
                device.CreateBuffer(&desc, Some(&init), Some(&mut buf)).unwrap();
                let buf = buf.unwrap();
                created(device.as_raw(), buf.as_raw(), va, D3D11_BIND_UNORDERED_ACCESS.0 as u32);
                assert!(added_srv_access(buf.as_raw()));
                device.CreateUnorderedAccessView(&buf, None, Some(&mut view)).unwrap();
                (buf, view)
            };
            let mut title = D3D11ContextXV2Obj::test_context();
            title.abi_v2 = 1;
            title.inner = ctx.as_raw();
            let title = std::ptr::addr_of_mut!(title);
            let run = move |ctx: &ID3D11DeviceContext, view: &Option<ID3D11UnorderedAccessView>| {
                ctx.CSSetUnorderedAccessViews(3, 1, Some(view), None);
                dispatched(title.cast(), ctx.as_raw());
            };
            let found = |va| lookup_gpu_resident_uav(dev, va, LEN).map(|r| {
                let got = (r.write_gen, r.pc_srv);
                r.release();
                got
            });

            // The CPU may change this memory at any time.
            let open = VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            run(&ctx, &buffer(open as usize).1);
            assert!(found(open as usize).is_none());

            let page = VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READONLY);
            let va = page as usize;
            let (first, first_view) = buffer(va);
            assert!(found(va).is_none(), "nothing is written yet");
            run(&ctx, &first_view);
            let (wrote, _) = found(va).unwrap();
            run(&ctx, &first_view);
            let (again, srv) = found(va).unwrap();
            assert!(again > wrote);
            // A shader that doesn't declare the view, then one that does.
            (*title).cs_uav_mask = 0x100 | 1;
            run(&ctx, &first_view);
            assert_eq!(found(va).unwrap().0, again);
            (*title).cs_uav_mask = 0x100 | 1 << 3;
            run(&ctx, &first_view);
            let (declared, _) = found(va).unwrap();
            assert!(declared > again);
            // A shader from a command list brings its own outputs.
            let none = RetainedPc(std::ptr::null_mut());
            let set = RecCmd::SetShader { pc_slot: 69, obj: none, views: 0x100 | 1 << 2 };
            replay_recorded_cmds(title.cast(), &[set], 0, false);
            run(&ctx, &first_view);
            assert_eq!(found(va).unwrap().0, declared);
            (*title).cs_uav_mask = 0;
            overwritten_view(first_view.as_ref().unwrap().as_raw());
            let (cleared, _) = found(va).unwrap();
            assert!(cleared > declared);
            overwritten(first.as_raw());
            assert!(found(va).unwrap().0 > cleared);
            // The buffer with the newest content counts.
            let (_second, second_view) = buffer(va);
            run(&ctx, &second_view);
            assert_ne!(found(va).unwrap().1, srv);
            run(&ctx, &first_view);
            assert_eq!(found(va).unwrap().1, srv);

            // The same texels as from the CPU, in both layouts and both formats.
            let (w, h) = (50u32, 40u32);
            for (format, tiled) in [(85, true), (85, false), (56, true), (56, false)] {
                let width = if tiled { w } else { PITCH as u32 };
                let (mode, pitch) =
                    raw_uav_gpu_copy_mode(8, tiled, 0, format, width, h, PITCH as u32, 4, LEN).unwrap();
                let (host, size) = if format == 56 { (DXGI_FORMAT_R16_UNORM, 2) } else { (DXGI_FORMAT_R8G8B8A8_UNORM, 4) };
                let texture = |usage, bind, access| {
                    let desc = D3D11_TEXTURE2D_DESC {
                        Width: width, Height: h, MipLevels: 1, ArraySize: 1, Format: host,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Usage: usage, BindFlags: bind, CPUAccessFlags: access, ..Default::default()
                    };
                    let mut tex = None;
                    device.CreateTexture2D(&desc, None, Some(&mut tex)).unwrap();
                    tex.unwrap()
                };
                let target = texture(D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS.0 as u32, 0);
                let staging = texture(D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ.0 as u32);
                let mut view = None;
                device.CreateUnorderedAccessView(&target, None, Some(&mut view)).unwrap();
                ctx.CSSetUnorderedAccessViews(3, 1, Some(&None), None);
                assert!(gpu_uav_blit::copy_buf_to_tex(
                    device.as_raw(), ctx.as_raw(), srv as *mut c_void, view.unwrap().as_raw(), width, h, mode, pitch,
                ));
                ctx.CopyResource(&staging, &target);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                ctx.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
                let expected = if tiled {
                    detile_legacy_2d_mip0(&bytes, width as usize, h as usize, PITCH, 1)
                } else {
                    bytes[..PITCH * h as usize * 2].to_vec()
                };
                for (i, t) in expected.chunks_exact(2).enumerate() {
                    let t = u16::from_le_bytes([t[0], t[1]]);
                    let (x, y) = (i % width as usize, i / width as usize);
                    let at = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize + x * size);
                    if size == 2 {
                        assert_eq!(at.cast::<u16>().read(), t, "{x} {y} tiled={tiled}");
                    } else {
                        let c = |v: u16, max: u16| (f32::from(v) * 255.0 / f32::from(max)).round() as u8;
                        let want = [c(t >> 11, 31), c(t >> 5 & 63, 63), c(t & 31, 31), 255];
                        let got = at.cast::<[u8; 4]>().read();
                        assert!(got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= 1), "{x} {y} {got:?} {want:?}");
                    }
                }
                ctx.Unmap(&staging, 0);
            }
            // A fill by the title takes them away, with the copy for the CPU. One beside them doesn't.
            let copied = || {
                ce_uav_shadow_store_write(va, &bytes);
                gpu_resident_uav_store().lock().unwrap().entries.iter_mut().filter(|e| e.va == va)
                    .for_each(|e| e.readback_gen = e.write_gen);
            };
            copied();
            filled(va + LEN, 4);
            assert!(found(va).is_some() && with_ce_uav_shadow(va, 4, |_| ()).is_some());
            filled(va + LEN - 4, 4);
            assert!(found(va).is_none() && with_ce_uav_shadow(va, 4, |_| ()).is_none());
            // Once the CPU can write there, the buffers don't count.
            run(&ctx, &first_view);
            copied();
            let mut old = 0;
            assert_ne!(VirtualProtect(page, LEN, PAGE_READWRITE, &mut old), 0);
            // The answer about the memory is kept for each thread, and this change isn't noted.
            let gone = std::thread::spawn(move || lookup_gpu_resident_uav(dev, va, LEN).is_none());
            assert!(gone.join().unwrap() && with_ce_uav_shadow(va, 4, |_| ()).is_none());

            // The title gets no read view that it didn't ask for.
            let mut wrap = D3D11DeviceXObj {
                vtbl: std::ptr::null(), refs: Default::default(), abi_v2: 1, magic: DEVICE_WRAPPER_MAGIC,
                inner: device.as_raw(), ctx_wrapper: std::ptr::null_mut(),
            };
            let wrap = std::ptr::addr_of_mut!(wrap).cast::<c_void>();
            for (bind, readable) in [(0x80, false), (0x88, true)] {
                let desc = D3D11_BUFFER_DESC {
                    ByteWidth: LEN as u32, StructureByteStride: 4, BindFlags: bind,
                    MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32, ..Default::default()
                };
                let (mut buf, mut view) = (std::ptr::null_mut(), std::ptr::null_mut());
                assert!(dev_create_placement_buffer(wrap, &desc, page, &mut buf) >= 0);
                assert_eq!(dev_create_srv(wrap, buf, std::ptr::null(), &mut view) >= 0, readable);
                assert_eq!(view.is_null(), !readable);
            }
            for p in [open, page] { assert_ne!(VirtualFree(p, 0, MEM_RELEASE), 0); }
        }
    }
}
