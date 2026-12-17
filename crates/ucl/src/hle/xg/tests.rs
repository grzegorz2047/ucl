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
