#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// The stream subobject table pinned to the PC headers: type numbers from the `windows`
/// crate, payload sizes from the header structs themselves.
#[test]
fn the_stream_subobject_table_matches_the_pc_headers() {
    use windows::Win32::Graphics::Direct3D12 as d;
    let sb = std::mem::size_of::<d::D3D12_SHADER_BYTECODE>();
    let cases: &[(u32, (usize, usize))] = &[
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE.0 as u32, (std::mem::size_of::<*mut c_void>(), 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS.0 as u32, (sb, 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32, (sb, 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS.0 as u32, (sb, 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS.0 as u32, (sb, 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS.0 as u32, (sb, 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0 as u32, (sb, 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT.0 as u32, (std::mem::size_of::<d::D3D12_STREAM_OUTPUT_DESC>(), 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0 as u32, (std::mem::size_of::<d::D3D12_BLEND_DESC>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK.0 as u32, (4, 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER.0 as u32, (std::mem::size_of::<d::D3D12_RASTERIZER_DESC>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32, (std::mem::size_of::<d::D3D12_DEPTH_STENCIL_DESC>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32, (std::mem::size_of::<d::D3D12_INPUT_LAYOUT_DESC>(), 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE.0 as u32, (4, 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0 as u32, (4, 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC.0 as u32, (8, 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS.0 as u32, (std::mem::size_of::<d::D3D12_RT_FORMAT_ARRAY>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0 as u32, (std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK.0 as u32, (4, 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO.0 as u32, (std::mem::size_of::<d::D3D12_CACHED_PIPELINE_STATE>(), 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS.0 as u32, (std::mem::size_of::<d::D3D12_PIPELINE_STATE_FLAGS>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32, (std::mem::size_of::<d::D3D12_DEPTH_STENCIL_DESC1>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING.0 as u32, (std::mem::size_of::<d::D3D12_VIEW_INSTANCING_DESC>(), 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 as u32, (sb, 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32, (sb, 8)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2.0 as u32, (std::mem::size_of::<d::D3D12_DEPTH_STENCIL_DESC2>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1.0 as u32, (std::mem::size_of::<d::D3D12_RASTERIZER_DESC1>(), 4)),
        (d::D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2.0 as u32, (std::mem::size_of::<d::D3D12_RASTERIZER_DESC2>(), 4)),
    ];
    for (ty, want) in cases {
        assert_eq!(subobject_payload(*ty), Some(*want), "subobject {ty}");
    }
}

/// The PC has no subobject 23; the console's mesh numbering puts AS there and mesh at 24
/// (the PC's AS), which `real.rs` takes as the mesh program of a mesh-only pipeline.
#[test]
fn subobject_23_is_unknown() {
    assert_eq!(subobject_payload(23), None);
}

type Fn4 = unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut *mut c_void) -> HRESULT;

unsafe fn slot(obj: *mut c_void, i: usize) -> usize {
    *(*(obj as *const *const usize)).add(i)
}

/// A stream whose SizeInBytes ends inside a shader subobject's payload, right at the end of
/// readable memory: the bytecode's length past the end is not read (an access violation in
/// the device hook before).
#[test]
fn a_stream_ending_inside_a_shader_payload_is_not_read_past_its_end() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    unsafe {
        let page = VirtualAlloc(std::ptr::null(), 0x2000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
        assert!(!page.is_null());
        let mut old = 0u32;
        assert_ne!(VirtualProtect(page.add(0x1000) as *const _, 0x1000, PAGE_NOACCESS, &mut old), 0);
        // VS subobject (type 1) and the pointer half of its D3D12_SHADER_BYTECODE, ending at
        // the unreadable page
        let base = page.add(0x1000 - 16);
        *(base as *mut u64) = 1;
        *(base.add(8) as *mut u64) = 0x1234;
        let desc: [usize; 2] = [16, base as usize];
        capture_stream_desc(desc.as_ptr() as *const u8);
        VirtualFree(page as *mut _, 0, MEM_RELEASE);
    }
}

#[test]
fn device_queue_fence_resource_roundtrip() {
    unsafe {
        let mut dev = std::ptr::null_mut();
        assert_eq!(D3D12CreateDevice(std::ptr::null_mut(), 0xC100, std::ptr::null(), &mut dev), S_OK);
        let create_queue: Fn4 = std::mem::transmute(slot(dev, 8));
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(dev, std::ptr::null(), std::ptr::null(), &mut q), S_OK);
        // fence: CreateFence(initial=5)
        let create_fence: unsafe extern "system" fn(*mut c_void, u64, u32, *const c_void, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(slot(dev, 36));
        let mut f = std::ptr::null_mut();
        assert_eq!(create_fence(dev, 5, 0, std::ptr::null(), &mut f), S_OK);
        let signal: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HRESULT = std::mem::transmute(slot(q, 14));
        assert_eq!(signal(q, f, 9), S_OK);
        let completed: unsafe extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(slot(f, 8));
        assert_eq!(completed(f), 9);
        // buffer resource: Map gives writable memory
        let mut desc = [0u8; 56];
        desc[0] = 1; // BUFFER
        desc[16..24].copy_from_slice(&4096u64.to_le_bytes());
        let create_res: unsafe extern "system" fn(*mut c_void, *const c_void, u32, *const u8, u32, *const c_void, *const c_void, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(slot(dev, 27));
        let mut r = std::ptr::null_mut();
        assert_eq!(create_res(dev, std::ptr::null(), 0, desc.as_ptr(), 0, std::ptr::null(), std::ptr::null(), &mut r), S_OK);
        let map: unsafe extern "system" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> HRESULT = std::mem::transmute(slot(r, 8));
        let mut p = std::ptr::null_mut();
        assert_eq!(map(r, 0, std::ptr::null(), &mut p), S_OK);
        std::ptr::write_bytes(p as *mut u8, 0xAB, 4096);
        let gpu: unsafe extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(slot(r, 11));
        assert_ne!(gpu(r), 0);
        // unknown slot → logging stub returning 0
        let unknown: unsafe extern "system" fn(*mut c_void) -> usize = std::mem::transmute(slot(dev, 200));
        assert_eq!(unknown(dev), 0);
        assert!(crate::stubs::all_stubs().iter().any(|s| s.name == "ID3D12Device::#200" && s.calls.load(Ordering::Relaxed) > 0));
    }
}

/// A retail game calls the device's struct-returning methods the C way (return buffer,
/// object): the result goes to the buffer and the object keeps its vtable pointer (#26's 20
/// bytes were written over the device, and its next call jumped through them).
#[test]
fn struct_returning_methods_take_the_buffer_first_or_second() {
    unsafe {
        let mut dev = std::ptr::null_mut();
        assert_eq!(D3D12CreateDevice(std::ptr::null_mut(), 0xC100, std::ptr::null(), &mut dev), S_OK);
        let vtbl = *(dev as *const usize);
        let heap_properties: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) -> *mut c_void = std::mem::transmute(slot(dev, 26));
        // the C way's buffer 4 past a multiple of 8, where a 20-byte struct's can be
        let mut store = [!0u64; 4];
        let c = (store.as_mut_ptr() as *mut u32).add(1) as *mut [u32; 5];
        let mut cpp = [!0u32; 5];
        assert_eq!(heap_properties(c as *mut c_void, dev, 1, 2), c as *mut c_void);
        assert_eq!(*(dev as *const usize), vtbl, "the device's vtable pointer");
        heap_properties(dev, cpp.as_mut_ptr() as *mut c_void, 1, 2);
        assert_eq!((*c, (*c)[0]), (cpp, 4));
        // one that reads its object: resource #10 GetDesc
        let mut desc = [0u8; 56];
        desc[0] = 1; // BUFFER
        desc[16..24].copy_from_slice(&4096u64.to_le_bytes());
        let create_res: unsafe extern "system" fn(*mut c_void, *const c_void, u32, *const u8, u32, *const c_void, *const c_void, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(slot(dev, 27));
        let mut r = std::ptr::null_mut();
        assert_eq!(create_res(dev, std::ptr::null(), 0, desc.as_ptr(), 0, std::ptr::null(), std::ptr::null(), &mut r), S_OK);
        let get_desc: unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void = std::mem::transmute(slot(r, 10));
        let mut got = [!0u8; 56];
        get_desc(got.as_mut_ptr() as *mut c_void, r);
        assert_eq!(got, desc);
    }
}

#[test]
fn null_alloc_info_and_footprints_guard_null_and_overflow() {
    unsafe {
        let mut dev = std::ptr::null_mut();
        assert_eq!(D3D12CreateDevice(std::ptr::null_mut(), 0xC100, std::ptr::null(), &mut dev), S_OK);
        let alloc_info: unsafe extern "system" fn(*mut c_void, *mut [u64; 2], u32, u32, *const u8) -> *mut [u64; 2] =
            std::mem::transmute(slot(dev, 25));
        // Null descs with n >= 2 must not compute null.add(56) and dereference 0x38.
        let mut out = [99u64; 2];
        alloc_info(dev, &mut out, 0, 2, std::ptr::null());
        assert_eq!(out, [0, 0x10000]);

        // Huge 2D dimensions in approx_size must saturate instead of panicking.
        let mut huge_tex = [0u8; 56];
        huge_tex[0..4].copy_from_slice(&3u32.to_le_bytes()); // TEXTURE2D
        huge_tex[16..24].copy_from_slice(&(1u64 << 40).to_le_bytes());
        huge_tex[24..28].copy_from_slice(&(1u32 << 24).to_le_bytes());
        huge_tex[28..30].copy_from_slice(&16u16.to_le_bytes());
        assert_eq!(approx_size(huge_tex.as_ptr()), 256 << 20);

        // GetCopyableFootprints on a 1 GiB buffer must not truncate RowPitch to 0.
        let footprints: unsafe extern "system" fn(*mut c_void, *const u8, u32, u32, u64, *mut u8, *mut u32, *mut u64, *mut u64) =
            std::mem::transmute(slot(dev, 38));
        let mut buf_desc = [0u8; 56];
        buf_desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // BUFFER
        buf_desc[16..24].copy_from_slice(&(1u64 << 30).to_le_bytes());
        buf_desc[24..28].copy_from_slice(&1u32.to_le_bytes());
        let mut layout = [0u8; 32];
        let mut row_size = 0u64;
        let mut total = 0u64;
        footprints(dev, buf_desc.as_ptr(), 0, 1, 0, layout.as_mut_ptr(), std::ptr::null_mut(), &mut row_size, &mut total);
        let row_pitch = u32::from_le_bytes(layout[24..28].try_into().unwrap());
        assert_eq!(row_pitch, 1u32 << 30, "1 GiB buffer RowPitch must not truncate to 0");
        assert_eq!(row_size, 1u64 << 30);

        // Extreme width in GetCopyableFootprints must saturate without overflow panic.
        buf_desc[16..24].copy_from_slice(&(u64::MAX / 2).to_le_bytes());
        footprints(dev, buf_desc.as_ptr(), 0, 1, 0, layout.as_mut_ptr(), std::ptr::null_mut(), &mut row_size, &mut total);
        let huge_pitch = u32::from_le_bytes(layout[24..28].try_into().unwrap());
        assert_eq!(huge_pitch, u32::MAX & !255);
    }
}

/// Console code calls descriptor heap #9 / #10 with only `this` and takes the start in rax;
/// rdx is left over from the caller and must not be written (the test title's rdx pointed
/// into its read-only .rdata: an access violation under Wine on the null device).
#[test]
fn heap_start_handles_come_back_in_rax() {
    unsafe {
        let mut dev = std::ptr::null_mut();
        assert_eq!(D3D12CreateDevice(std::ptr::null_mut(), 0xC100, std::ptr::null(), &mut dev), S_OK);
        let desc = [0u32, 16, 1, 0]; // CBV_SRV_UAV, 16 slots, shader visible
        let create_heap: Fn4 = std::mem::transmute(slot(dev, 14));
        let mut heaps = [std::ptr::null_mut(); 2];
        for h in &mut heaps {
            assert_eq!(create_heap(dev, desc.as_ptr() as *const c_void, std::ptr::null(), h), S_OK);
        }
        // the start is the heap's own handle range (CreateDescriptorHeap): not 0, one per heap
        let base = heaps.map(|h| (*(h as *mut NullObj)).value.load(Ordering::Relaxed));
        assert_ne!(base[0], 0);
        assert_ne!(base[0], base[1]);
        for (h, base) in heaps.into_iter().zip(base) {
            for i in [9, 10] {
                #[cfg(all(target_arch = "x86_64", windows))]
                {
                    let mut sentinel = 0x5A5A_5A5A_5A5A_5A5Au64;
                    let p = call_with_rdx(slot(h, i), h, &mut sentinel);
                    assert_eq!(sentinel, 0x5A5A_5A5A_5A5A_5A5A, "slot {i} wrote through rdx");
                    assert_eq!(p, base, "slot {i} with rdx set");
                }
                let start: unsafe extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(slot(h, i));
                assert_eq!(start(h), base, "slot {i}");
            }
        }
    }
}

/// Calls `f(this)` (Win64) the way console code does, with a writable pointer left in rdx.
#[cfg(all(target_arch = "x86_64", windows))]
unsafe fn call_with_rdx(f: usize, this: *mut c_void, rdx: *mut u64) -> u64 {
    let ret: u64;
    // rsp is 16-aligned on entry to the asm block: 32 B of shadow space keep it so at the call
    core::arch::asm!(
        "sub rsp, 32",
        "call {f}",
        "add rsp, 32",
        f = in(reg) f,
        in("rcx") this,
        in("rdx") rdx,
        lateout("rax") ret,
        clobber_abi("system"),
    );
    ret
}
