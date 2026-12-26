#![cfg(feature = "t-core-host")]
use super::*;

fn desc(width: u64, height: u32, array: u16, mips: u16, format: u32, layout: u32) -> [u8; 0x38] {
    let mut d = [0u8; 0x38];
    d[0..4].copy_from_slice(&3u32.to_le_bytes());
    d[0x10..0x18].copy_from_slice(&width.to_le_bytes());
    d[0x18..0x1C].copy_from_slice(&height.to_le_bytes());
    d[0x1C..0x1E].copy_from_slice(&array.to_le_bytes());
    d[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
    d[0x20..0x24].copy_from_slice(&format.to_le_bytes());
    d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    d[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
    d
}

/// CopyInto / CopyFromSubresource in both forms: the 6-argument one, and the newer one with a
/// 32-bit argument before the pointer whose stack slot's upper half holds garbage – the same
/// bytes tiled and read back, the pitch not taken from the pointer.
#[test]
fn subresource_copies_take_both_argument_forms() {
    type Six = unsafe extern "system" fn(*mut c_void, *mut u8, u32, u32, *const u8, u32, u32) -> HRESULT;
    type Seven = unsafe extern "system" fn(*mut c_void, *mut u8, u32, u32, usize, *const u8, u32, u32) -> HRESULT;
    let d = desc(64, 32, 1, 1, 28, 0x109);
    let mut c: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert!(XGCreateTextureComputer(d.as_ptr(), &mut c) >= 0);
        let t = Texture::new(&d).unwrap();
        let size = t.size() as usize;
        let pitch = 64 * 4 + 32;
        let lin: Vec<u8> = (0..pitch * 32).map(|i| (i * 7 + i / 251) as u8).collect();
        let slot = |k: usize| *(*(c as *const *const usize)).add(k);
        let (into6, from6): (Six, Six) = (std::mem::transmute(slot(8)), std::mem::transmute(slot(9)));
        let (into7, from7): (Seven, Seven) = (std::mem::transmute(slot(8)), std::mem::transmute(slot(9)));
        let (mut a, mut b) = (vec![0u8; size], vec![0u8; size]);
        assert_eq!(into6(c, a.as_mut_ptr(), 0, 0, lin.as_ptr(), pitch as u32, 0), S_OK);
        let garbage = 0x0000_0016_0000_0000usize; // a dword 0 under an old stack value
        assert_eq!(into7(c, b.as_mut_ptr(), 0, 0, garbage, lin.as_ptr(), pitch as u32, 0), S_OK);
        assert_eq!(a, b, "both forms tile the same bytes");
        let (mut back6, mut back7) = (vec![0u8; pitch * 32], vec![0u8; pitch * 32]);
        assert_eq!(from6(c, back6.as_mut_ptr(), 0, 0, a.as_ptr(), pitch as u32, 0), S_OK);
        assert_eq!(from7(c, back7.as_mut_ptr(), 0, 0, garbage, a.as_ptr(), pitch as u32, 0), S_OK);
        for y in 0..32 {
            let row = y * pitch..y * pitch + 64 * 4;
            assert_eq!(back6[row.clone()], lin[row.clone()], "6-argument form, row {y}");
            assert_eq!(back7[row.clone()], lin[row], "7-argument form, row {y}");
        }
        release(c);
    }
}

/// As the console's library answers (seen on it): RGBA8 256×256, full chain, 64KB_S.
#[test]
fn rgba8_64kb_s_layout() {
    let t = Texture::new(&desc(256, 256, 1, 0, 28, 0x109)).unwrap();
    let mut b = [0u8; LAYOUT_BYTES];
    t.write(&mut b);
    let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let w = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    assert_eq!((q(0), q(8), w(0x10), w(PLANE + 0x2C), w(PLANE + 0x30)), (0x60000, 0x10000, 9, 2, 7));
    let mip = |i: usize, k: usize| w(PLANE + MIP + i * MIP_BYTES + 4 * k);
    let offsets: Vec<u32> = (0..9).map(|i| mip(i, 2)).collect();
    assert_eq!(offsets, [0x20000, 0x10000, 0x8000, 0x4000, 0x2000, 0x1000, 0x800, 0x600, 0x500]);
    assert_eq!((mip(2, 0), mip(2, 9), mip(2, 10), mip(2, 18), mip(6, 9), mip(6, 10)), (0x8000, 0x40, 0x80, 1, 8, 8));
    assert_eq!(optimal_mode(0, 0, 32, 256, 256), 5);
}

fn usages_and_bytes(t: &Texture) -> Vec<(u32, u32)> {
    t.planes.iter().map(|p| (p.usage, if let PlaneKind::Surface(s) = &p.kind { s.bpe } else { 0 })).collect()
}

/// The console's D16_UNORM_S8_UINT (118): a 2-byte depth plane and a 1-byte stencil plane,
/// after the HTILE in a depth buffer – a real size, which the PC's allocation info had not
/// (u64::MAX, and the title stopped on its assertion).
#[test]
fn d16s8_is_planar_depth_and_stencil() {
    let mut x = desc(1920, 1080, 1, 1, 118, 0);
    x[0x30..0x34].copy_from_slice(&2u32.to_le_bytes()); // ALLOW_DEPTH_STENCIL
    let t = Texture::new(&x).unwrap();
    assert_eq!(usages_and_bytes(&t), [(4, 0), (7, 2), (8, 1)]);
    let end = t.planes.iter().map(|p| p.offset + p.bytes()).max().unwrap();
    assert!(t.planes.windows(2).all(|w| w[0].offset + w[0].bytes() <= w[1].offset));
    assert_eq!(t.size(), end);
    assert!(t.size() >= 1920 * 1080 * 3 && t.size() < 1920 * 1080 * 8, "{:#x}", t.size());
    assert_eq!(t.alignment(), 0x1_0000);
    // the same format, not a depth buffer: depth and stencil planes only
    let t = Texture::new(&desc(512, 512, 1, 1, 118, 0)).unwrap();
    assert_eq!(usages_and_bytes(&t), [(5, 2), (6, 1)]);
    assert!(t.size() >= 512 * 512 * 3 && t.size() != u64::MAX);
}

/// The console's R10G10B10_7E3_A2_FLOAT / _6E4_A2_FLOAT (116 / 117): 32 bits a pixel, laid
/// out as R10G10B10A2 (24).
#[test]
fn console_floats_are_32_bits() {
    let rgb10a2 = Texture::new(&desc(1920, 1080, 1, 1, 24, 0)).unwrap();
    for f in [116, 117] {
        let t = Texture::new(&desc(1920, 1080, 1, 1, f, 0)).unwrap();
        assert_eq!(usages_and_bytes(&t), [(1, 4)]);
        assert_eq!((t.size(), t.alignment()), (rgb10a2.size(), rgb10a2.alignment()));
    }
}

#[test]
fn xbox_one_xg_exports_compute_optimal_modes_and_texture2d_computer() {
    unsafe {
        // 1D/linear -> 8, depth bind flag (0x40) -> 0, standard 2D color -> 13
        assert_eq!(XGComputeOptimalTileMode(2, 28, 256, 1, 1, 1, 0, 0), 8);
        assert_eq!(XGComputeOptimalTileMode(3, 45, 1920, 1080, 1, 1, 0x40, 0), 0);
        assert_eq!(XGComputeOptimalTileMode(3, 28, 1920, 1080, 1, 1, 0x28, 0), 13);

        type Depth8 = unsafe extern "system" fn(u32, u32, u32, u32, u32, u32, *mut u32, *mut u32) -> HRESULT;
        let depth8: Depth8 = std::mem::transmute(XGComputeOptimalDepthStencilTileModes as usize);
        let mut d_mode = 99u32;
        let mut s_mode = 99u32;
        assert_eq!(depth8(45, 1920, 1080, 1, 1, 0, &mut d_mode, &mut s_mode), crate::util::S_OK);
        assert_eq!((d_mode, s_mode), (0, 0));

        // 10-arg ABI form with two extra u32 flags (and stale upper dword garbage) before outputs.
        let prev_xb1_layout = XG_XB1_LAYOUT.load(Ordering::Acquire);
        let mut d_mode10 = 99u32;
        let mut s_mode10 = 99u32;
        assert_eq!(
            XGComputeOptimalDepthStencilTileModes(
                45,
                3840,
                2880,
                1,
                1,
                1,
                0x3f00_f694_0000_0000,
                0,
                &mut d_mode10 as *mut u32 as usize,
                &mut s_mode10 as *mut u32 as usize,
            ),
            crate::util::S_OK
        );
        assert_eq!((d_mode10, s_mode10), (0, 0));
        assert!(XG_XB1_LAYOUT.load(Ordering::Acquire));
        XG_XB1_LAYOUT.store(prev_xb1_layout, Ordering::Release);

        // Null pointer validation
        let mut out: *mut std::ffi::c_void = std::ptr::null_mut();
        assert_eq!(XGCreateTexture2DComputer(std::ptr::null(), &mut out), crate::util::E_POINTER);
        assert_eq!(XGCreateTexture2DComputer([0u8; 0x3C].as_ptr(), std::ptr::null_mut()), crate::util::E_POINTER);

        // Valid XG_TEXTURE2D_DESC: 256x256, 1 mip, 1 array, DXGI_FORMAT_R8G8B8A8_UNORM (28), 1 sample
        let mut raw = [0u8; 0x3C];
        raw[0x00..0x04].copy_from_slice(&256u32.to_le_bytes());
        raw[0x04..0x08].copy_from_slice(&256u32.to_le_bytes());
        raw[0x08..0x0C].copy_from_slice(&1u32.to_le_bytes());
        raw[0x0C..0x10].copy_from_slice(&1u32.to_le_bytes());
        raw[0x10..0x14].copy_from_slice(&28u32.to_le_bytes());
        raw[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(XGCreateTexture2DComputer(raw.as_ptr(), &mut out), crate::util::S_OK);
        assert!(!out.is_null());

        let vtbl = *(out as *const *const usize);
        let get_layout: unsafe extern "system" fn(*mut std::ffi::c_void, *mut u8) -> crate::util::HRESULT =
            std::mem::transmute(*vtbl.add(2));
        let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
            std::mem::transmute(*vtbl.add(1));
        let mut layout = [0u8; 0xD40];
        assert_eq!(get_layout(out, layout.as_mut_ptr()), crate::util::S_OK);
        let size = u64::from_le_bytes(layout[0..8].try_into().unwrap());
        assert!(size >= 256 * 256 * 4, "unexpected layout size {size}");
        assert_eq!(release(out), 0);

        // Direct XGComputeTexture2DLayout must match GetResourceLayout without overflowing 0xD40 bytes.
        assert_eq!(XGComputeTexture2DLayout(std::ptr::null(), layout.as_mut_ptr()), crate::util::E_POINTER);
        assert_eq!(XGComputeTexture2DLayout(raw.as_ptr(), std::ptr::null_mut()), crate::util::E_POINTER);
        let mut guarded = [0xA5u8; 0xD40 + 16];
        assert_eq!(XGComputeTexture2DLayout(raw.as_ptr(), guarded.as_mut_ptr()), crate::util::S_OK);
        assert_eq!(&guarded[..0xD40], &layout[..]);
        assert_eq!(&guarded[0xD40..], &[0xA5u8; 16], "must not write past ERA_LAYOUT_BYTES (0xD40)");
        let align = u64::from_le_bytes(guarded[8..16].try_into().unwrap());
        assert!(align >= 0x1000 && align.is_power_of_two(), "unexpected alignment {align:#x}");

        // Valid XG_TEXTURE1D_DESC: width=256, 1 mip, 1 array, R8G8B8A8_UNORM (28), LINEAR (8)
        let mut raw1d = [0u8; 0x30];
        raw1d[0x00..0x04].copy_from_slice(&256u32.to_le_bytes());
        raw1d[0x04..0x08].copy_from_slice(&1u32.to_le_bytes());
        raw1d[0x08..0x0C].copy_from_slice(&1u32.to_le_bytes());
        raw1d[0x0C..0x10].copy_from_slice(&28u32.to_le_bytes());
        raw1d[0x28..0x2C].copy_from_slice(&8u32.to_le_bytes());
        let mut l1d = [0u8; 0xD40];
        assert_eq!(XGComputeTexture1DLayout(raw1d.as_ptr(), l1d.as_mut_ptr()), crate::util::S_OK);
        let sz1d = u64::from_le_bytes(l1d[0..8].try_into().unwrap());
        assert!(sz1d >= 256 * 4, "unexpected 1D layout size {sz1d}");
        let mut c1d: *mut std::ffi::c_void = std::ptr::null_mut();
        assert_eq!(XGCreateTexture1DComputer(raw1d.as_ptr(), &mut c1d), crate::util::S_OK);
        assert!(!c1d.is_null());
        let rel1: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
            std::mem::transmute(*(*(c1d as *const *const usize)).add(1));
        assert_eq!(rel1(c1d), 0);

        // Valid XG_TEXTURE3D_DESC: 8x8x16, 1 mip, R16_UNORM (56), LINEAR (8)
        let mut raw3d = [0u8; 0x34];
        raw3d[0x00..0x04].copy_from_slice(&8u32.to_le_bytes());
        raw3d[0x04..0x08].copy_from_slice(&8u32.to_le_bytes());
        raw3d[0x08..0x0C].copy_from_slice(&16u32.to_le_bytes());
        raw3d[0x0C..0x10].copy_from_slice(&1u32.to_le_bytes());
        raw3d[0x10..0x14].copy_from_slice(&56u32.to_le_bytes());
        raw3d[0x2C..0x30].copy_from_slice(&8u32.to_le_bytes());
        let mut guarded3d = [0x5Au8; 0xD40 + 16];
        assert_eq!(XGComputeTexture3DLayout(raw3d.as_ptr(), guarded3d.as_mut_ptr()), crate::util::S_OK);
        let sz3d = u64::from_le_bytes(guarded3d[0..8].try_into().unwrap());
        let align3d = u64::from_le_bytes(guarded3d[8..16].try_into().unwrap());
        assert!(sz3d >= 8 * 8 * 16 * 2, "unexpected 3D layout size {sz3d}");
        assert!(align3d >= 0x100 && align3d.is_power_of_two(), "unexpected 3D alignment {align3d:#x}");
        assert_eq!(&guarded3d[0xD40..], &[0x5Au8; 16], "must not write past ERA_LAYOUT_BYTES (0xD40)");
        let mut c3d: *mut std::ffi::c_void = std::ptr::null_mut();
        assert_eq!(XGCreateTexture3DComputer(raw3d.as_ptr(), &mut c3d), crate::util::S_OK);
        assert!(!c3d.is_null());
        let rel3: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
            std::mem::transmute(*(*(c3d as *const *const usize)).add(1));
        assert_eq!(rel3(c3d), 0);

        // Depth-stencil texture (D24_UNORM_S8_UINT = 45, D3D11_BIND_DEPTH_STENCIL = 0x40):
        // ERA XG_RESOURCE_LAYOUT places up to 3 planes at 0x460-byte stride (0x18, 0x478, 0x8D8).
        let mut raw_ds = [0u8; 0x3C];
        raw_ds[0x00..0x04].copy_from_slice(&1280u32.to_le_bytes());
        raw_ds[0x04..0x08].copy_from_slice(&720u32.to_le_bytes());
        raw_ds[0x08..0x0C].copy_from_slice(&1u32.to_le_bytes());
        raw_ds[0x0C..0x10].copy_from_slice(&1u32.to_le_bytes());
        raw_ds[0x10..0x14].copy_from_slice(&45u32.to_le_bytes());
        raw_ds[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        raw_ds[0x20..0x24].copy_from_slice(&0x40u32.to_le_bytes());
        let mut ds_layout = [0xCCu8; 0xD40 + 16];
        assert_eq!(XGComputeTexture2DLayout(raw_ds.as_ptr(), ds_layout.as_mut_ptr()), crate::util::S_OK);
        assert_eq!(&ds_layout[0xD40..], &[0xCCu8; 16], "must not write past ERA_LAYOUT_BYTES (0xD40)");
        let planes = u32::from_le_bytes(ds_layout[0x14..0x18].try_into().unwrap());
        assert_eq!(planes, 3);
        let plane_usage = |idx: usize| -> u32 {
            let off = 0x18 + idx * 0x460;
            u32::from_le_bytes(ds_layout[off..off + 4].try_into().unwrap())
        };
        let plane_offset = |idx: usize| -> u64 {
            let off = 0x18 + idx * 0x460 + 0x10;
            u64::from_le_bytes(ds_layout[off..off + 8].try_into().unwrap())
        };
        let usages = [plane_usage(0), plane_usage(1), plane_usage(2)];
        assert!(usages.contains(&4), "missing HTILE plane (4): {usages:?}");
        assert!(usages.contains(&7), "missing DEPTH plane (7): {usages:?}");
        assert!(usages.contains(&8), "missing STENCIL plane (8): {usages:?}");
        assert!(plane_offset(1) > plane_offset(0));
        assert!(plane_offset(2) > plane_offset(1));

        // MSAA color render target (R8G8B8A8_UNORM = 28, samples = 4, D3D11_BIND_RENDER_TARGET = 0x20):
        // ERA XG_RESOURCE_LAYOUT exposes DEFAULT (1), CMASK (2), and FMASK (3) planes.
        let mut raw_msaa = [0u8; 0x3C];
        raw_msaa[0x00..0x04].copy_from_slice(&640u32.to_le_bytes());
        raw_msaa[0x04..0x08].copy_from_slice(&720u32.to_le_bytes());
        raw_msaa[0x08..0x0C].copy_from_slice(&1u32.to_le_bytes());
        raw_msaa[0x0C..0x10].copy_from_slice(&1u32.to_le_bytes());
        raw_msaa[0x10..0x14].copy_from_slice(&28u32.to_le_bytes());
        raw_msaa[0x14..0x18].copy_from_slice(&4u32.to_le_bytes());
        raw_msaa[0x20..0x24].copy_from_slice(&0x20u32.to_le_bytes());
        let mut msaa_layout = [0xDDu8; 0xD40 + 16];
        assert_eq!(XGComputeTexture2DLayout(raw_msaa.as_ptr(), msaa_layout.as_mut_ptr()), crate::util::S_OK);
        assert_eq!(&msaa_layout[0xD40..], &[0xDDu8; 16], "must not write past ERA_LAYOUT_BYTES (0xD40)");
        let msaa_planes = u32::from_le_bytes(msaa_layout[0x14..0x18].try_into().unwrap());
        assert_eq!(msaa_planes, 3);
        let msaa_usage = |idx: usize| -> u32 {
            let off = 0x18 + idx * 0x460;
            u32::from_le_bytes(msaa_layout[off..off + 4].try_into().unwrap())
        };
        let msaa_offset = |idx: usize| -> u64 {
            let off = 0x18 + idx * 0x460 + 0x10;
            u64::from_le_bytes(msaa_layout[off..off + 8].try_into().unwrap())
        };
        let msaa_usages = [msaa_usage(0), msaa_usage(1), msaa_usage(2)];
        assert_eq!(msaa_usages, [1, 2, 3]);
        assert!(msaa_offset(1) > msaa_offset(0));
        assert!(msaa_offset(2) > msaa_offset(1));
    }
}

#[test]
fn xb1_4k_depth_stencil_layout_uses_htile_7_depth_4_stencil_8() {
    let mut d12 = desc(3840, 2880, 1, 1, 45, 0);
    d12[0x30..0x34].copy_from_slice(&2u32.to_le_bytes()); // ALLOW_DEPTH_STENCIL
    let tex = Texture::with_pipes_and_mode(&d12, crate::gpu::texture::console_pipes(), true).unwrap();
    let mut out = [0xEEu8; XB1_LAYOUT_BYTES + 16];
    unsafe { write_xb1_layout(&tex, out.as_mut_ptr()) };
    assert_eq!(&out[XB1_LAYOUT_BYTES..], &[0xEEu8; 16], "must not write past XB1_LAYOUT_BYTES");
    let u32_at = |o: usize| u32::from_le_bytes(out[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(out[o..o + 8].try_into().unwrap());
    assert!(u64_at(0x00) > 0, "total SizeBytes must be non-zero");
    assert_eq!(u32_at(0x14), 3);
    let po = |i: usize| XB1_PLANE_OFFSET + i * XB1_PLANE_BYTES;
    assert_eq!([u32_at(po(0)), u32_at(po(1)), u32_at(po(2))], [7, 4, 8]);
    assert!(u64_at(po(0) + 0x08) > 0);
    assert!(u64_at(po(1) + 0x08) > 0);
    assert!(u64_at(po(2) + 0x08) > 0);
    assert!(u64_at(po(1) + 0x10) > u64_at(po(0) + 0x10));
    assert!(u64_at(po(2) + 0x10) > u64_at(po(1) + 0x10));
    assert!(u32_at(po(0) + 0x4C) >= 3840);
    assert!(u32_at(po(0) + 0x50) >= 2880);
}

#[test]
fn the_plane_distance_in_the_callers_code_decides_its_layout() {
    use super::layout_detect::{distances, layout_for_caller, layout_in_image, XgLayout};
    const NEW: [u8; 8] = [0x90, 0x48, 0x69, 0xC2, 0xC8, 0x05, 0, 0]; // imul rax, rdx, 0x5C8
    const OLD: [u8; 8] = [0x90, 0x48, 0x69, 0xC8, 0x60, 0x04, 0, 0]; // imul rcx, rax, 0x460
    assert_eq!(distances(&NEW), (false, true));
    assert_eq!(distances(&OLD), (true, false));
    for other in [
        [0x48, 0x81, 0xC1, 0xC8, 0x05, 0, 0, 0xE9], // add rcx, 0x5C8; jmp
        [0x48, 0x8B, 0x85, 0xC8, 0x05, 0, 0, 0x90], // mov rax, [rbp+0x5C8]
        [0x90, 0x0F, 0x69, 0xC0, 0xC8, 0x05, 0, 0], // punpckhwd mm0, mm0
        [0x90, 0x48, 0x69, 0x42, 0xC8, 0x05, 0, 0], // imul rax, [rdx-0x38], imm32
        [0x90, 0x81, 0x69, 0xC0, 0xC8, 0x05, 0, 0], // sub dword ptr [rcx-0x40], 0x5C8
    ] {
        assert_eq!(distances(&other), (false, false), "{other:02X?}");
    }

    // An image with the old distance in its code and the new one in its data.
    let mut img = vec![0u8; 0x3000];
    let put = |img: &mut Vec<u8>, at: usize, v: &[u8]| img[at..at + v.len()].copy_from_slice(v);
    put(&mut img, 0, b"MZ");
    put(&mut img, 0x3C, &0x80u32.to_le_bytes());
    put(&mut img, 0x80, b"PE\0\0\x64\x86\x02\0");
    put(&mut img, 0x94, &[0xF0, 0, 0x22, 0x20, 0x0B, 0x02]);
    put(&mut img, 0xD0, &0x3000u32.to_le_bytes());
    put(&mut img, 0xD4, &0x1000u32.to_le_bytes());
    put(&mut img, 0x104, &16u32.to_le_bytes());
    for (at, va, flags) in [(0x188, 0x1000u32, 0x6000_0020u32), (0x1B0, 0x2000, 0x4000_0040)] {
        for (field, v) in [(8, 0x1000), (12, va), (16, 0x1000), (20, va), (36, flags)] {
            put(&mut img, at + field, &v.to_le_bytes());
        }
    }
    put(&mut img, 0x1100, &OLD);
    put(&mut img, 0x2100, &NEW);
    let shown = |img: &Vec<u8>| layout_in_image(img.as_ptr() as usize, img.len());
    assert_eq!(shown(&img), Some(XgLayout::Era));
    put(&mut img, 0x1200, &NEW);
    assert_eq!(shown(&img), None, "both distances prove nothing");
    put(&mut img, 0x1100, &[0; 8]);
    assert_eq!(shown(&img), Some(XgLayout::Xb1));

    assert_eq!(layout_for_caller(false), XgLayout::Era, "no title module on the stack");
    assert_eq!(layout_for_caller(true), XgLayout::Xb1);
}

#[test]
fn mip_byte_ranges_covers_all_layers_of_6_layer_10_mip_bc6h_cubemap() {
    let mut d = [0u8; 0x38];
    d[0..4].copy_from_slice(&3u32.to_le_bytes()); // TEXTURE2D
    d[0x10..0x18].copy_from_slice(&512u64.to_le_bytes());
    d[0x18..0x1C].copy_from_slice(&512u32.to_le_bytes());
    d[0x1C..0x1E].copy_from_slice(&6u16.to_le_bytes()); // 6 layers
    d[0x1E..0x20].copy_from_slice(&10u16.to_le_bytes()); // 10 mips
    d[0x20..0x24].copy_from_slice(&95u32.to_le_bytes()); // DXGI_FORMAT_BC6H_UF16
    d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
    let tex = Texture::new(&d).expect("6L 10M BC6H texture");
    let total = tex.size();
    let r0 = tex.mip_byte_ranges(0);
    assert_eq!(r0.len(), 6, "one range per cubemap layer");
    let slice_bytes = tex.texels().unwrap().chain.slice_bytes as u64;
    for (layer, &(off, len)) in r0.iter().enumerate() {
        assert_eq!(off, layer as u64 * slice_bytes + tex.mip_offset(0));
        assert!(len > 0 && off + len <= total);
    }
    let m0_sum: u64 = r0.iter().map(|&(_, l)| l).sum();
    let m9_sum: u64 = tex.mip_byte_ranges(9).iter().map(|&(_, l)| l).sum();
    assert!(m0_sum > m9_sum && m9_sum > 0);
    assert!(tex.mip_byte_ranges(10).is_empty());

    // 3D volumes are not modelled for per-mip ranges and return empty.
    let mut d3 = [0u8; 0x38];
    d3[0..4].copy_from_slice(&4u32.to_le_bytes()); // TEXTURE3D
    d3[0x10..0x18].copy_from_slice(&32u64.to_le_bytes());
    d3[0x18..0x1C].copy_from_slice(&32u32.to_le_bytes());
    d3[0x1C..0x1E].copy_from_slice(&8u16.to_le_bytes()); // depth = 8
    d3[0x1E..0x20].copy_from_slice(&3u16.to_le_bytes()); // 3 mips
    d3[0x20..0x24].copy_from_slice(&28u32.to_le_bytes()); // R8G8B8A8_UNORM
    d3[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    d3[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
    let tex3d = Texture::new(&d3).expect("3D texture");
    assert!(tex3d.mip_byte_ranges(0).is_empty());
    assert!(tex3d.mip_byte_ranges(1).is_empty());
}
