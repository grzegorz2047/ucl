use super::*;

#[test]
fn routes_only_public_desc_methods_and_preserves_pc_branches() {
    let chain = layout::chain("ID3D12Resource");
    assert!(chain.iter().any(|i| layout::slot(i, "GetDesc1").is_none()));
    assert!(chain.iter().any(|i| layout::slot(i, "GetDesc1").is_some()));
    for iface in chain {
        let n = iface.methods.len();
        let original: Vec<usize> = (0..n + 5).map(|k| k + 0x1000).collect();
        let mut v = original.clone();
        install_with(iface, &mut v, Options::default(), |_, _| panic!("disabled"));
        assert_eq!(v, original);
        for apply in [false, true] {
            v.copy_from_slice(&original);
            let mut seen = Vec::new();
            install_with(iface, &mut v, Options { apply, trace: true }, |guest, pc| {
                seen.push((guest, pc));
                guest
            });
            let mut expected = original.clone();
            let slot = 1 + layout::slot(iface, "GetDesc").unwrap();
            expected[slot] = if apply {
                title_desc::<true> as usize
            } else {
                title_desc::<false> as usize
            };
            let mut want = vec![(expected[slot], original[slot])];
            if let Some(i) = layout::slot(iface, "GetDesc1") {
                expected[i + 1] = if apply {
                    title_desc1::<true> as usize
                } else {
                    title_desc1::<false> as usize
                };
                want.push((expected[i + 1], original[i + 1]));
            }
            assert_eq!(v, expected);
            assert_eq!(seen, want);
        }
    }
}

#[repr(C)]
struct Obj {
    vt: *const usize,
    native: u64,
    dim: D3D12_RESOURCE_DIMENSION,
}

unsafe extern "system" fn native_get(this: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
    let r = &*this.cast::<Obj>();
    out.write_unaligned(D3D12_RESOURCE_DESC {
        Dimension: r.dim,
        Width: r.native,
        Height: 1,
        Alignment: 65536,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    });
    out
}

unsafe extern "system" fn native_get1(this: *mut c_void, out: *mut D3D12_RESOURCE_DESC1) -> *mut D3D12_RESOURCE_DESC1 {
    let r = &*this.cast::<Obj>();
    out.write_unaligned(D3D12_RESOURCE_DESC1 {
        Dimension: r.dim,
        Width: r.native,
        Height: 1,
        Alignment: 65536,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    });
    out
}

#[test]
fn checked_title_width_for_c_and_cpp_both_versions_and_no_double_delta() {
    let iface = layout::chain("ID3D12Resource")
        .into_iter()
        .find(|i| layout::slot(i, "GetDesc1").is_some())
        .unwrap();
    let mut orig = vec![0usize; iface.methods.len()];
    orig[layout::slot(iface, "GetDesc").unwrap()] = native_get as usize;
    orig[layout::slot(iface, "GetDesc1").unwrap()] = native_get1 as usize;
    let mut ext = vec![orig.as_ptr() as usize];
    ext.extend_from_slice(&orig);
    let ext_vt = ext[1..].as_ptr();
    let key = ext_vt as usize;
    struct Guard(usize, usize);
    impl Drop for Guard {
        fn drop(&mut self) {
            set_test_console_buffer(self.1, None);
            set_test_buffer_delta(self.1, None);
            CLASSES.write().unwrap_or_else(|e| e.into_inner()).retain(|c| c.ext != self.0);
            EXTS.remove(self.0);
        }
    }
    let mut obj = Box::new(Obj {
        vt: ext_vt,
        native: 0x10600,
        dim: D3D12_RESOURCE_DIMENSION_BUFFER,
    });
    let raw = (&mut *obj as *mut Obj).cast::<c_void>();
    let addr = raw as usize;
    CLASSES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .push(Class::synthetic(orig.as_ptr() as usize, Kind::Resource, key, iface));
    EXTS.insert(key);
    let _guard = Guard(key, addr);

    for (base, delta, bytes, native, dim, expected) in [
        (
            0x13_7d15_e600usize,
            0xe600u64,
            0x2000usize,
            0x10600u64,
            D3D12_RESOURCE_DIMENSION_BUFFER,
            0x2000u64,
        ),
        (0x10_0422_0100, 0x100, 0x60000, 0x60100, D3D12_RESOURCE_DIMENSION_BUFFER, 0x60000),
        (0x14_0404_f000, 0xf000, 0x3000, 0x12000, D3D12_RESOURCE_DIMENSION_BUFFER, 0x3000),
        (0x10_0422_0000, 0, 0x4000, 0x4000, D3D12_RESOURCE_DIMENSION_BUFFER, 0x4000),
        (0x10_0422_0200, 0x200, 0x4000, 0x4000, D3D12_RESOURCE_DIMENSION_BUFFER, 0x4000),
        (0x10_0422_0200, 0x200, 0x4000, 0x4300, D3D12_RESOURCE_DIMENSION_BUFFER, 0x4300),
        (0x10_0422_0200, 0x200, 0x4000, 0x4200, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0x4200),
        (0x10_0422_0200, 0x200, 0x4000, 0x4200, D3D12_RESOURCE_DIMENSION_BUFFER, 0x4000),
    ] {
        unsafe {
            (*raw.cast::<Obj>()).native = native;
            (*raw.cast::<Obj>()).dim = dim;
        }
        set_test_console_buffer(addr, Some((base, bytes)));
        set_test_buffer_delta(addr, Some(delta));
        for cpp in [false, true] {
            let pair = |ret: *mut c_void| if cpp { (raw, ret) } else { (ret, raw) };
            unsafe {
                let mut d = D3D12_RESOURCE_DESC::default();
                let mut d1 = D3D12_RESOURCE_DESC1::default();
                let (a, b) = pair((&mut d as *mut D3D12_RESOURCE_DESC).cast());
                let (a1, b1) = pair((&mut d1 as *mut D3D12_RESOURCE_DESC1).cast());
                title_desc::<false>(a, b);
                title_desc1::<false>(a1, b1);
                assert_eq!((d.Width, d1.Width), (native, native));
                let p = title_desc::<true>(a, b);
                let p1 = title_desc1::<true>(a1, b1);
                assert_eq!(p, std::ptr::addr_of_mut!(d));
                assert_eq!(p1, std::ptr::addr_of_mut!(d1));
                assert_eq!((d.Width, d1.Width), (expected, expected));
                assert_eq!((d.Alignment, d1.Alignment), (65536, 65536));
                assert_eq!((d.Dimension, d1.Dimension), (dim, dim));
                assert_eq!(d.Flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                assert_eq!(d1.Flags, d.Flags);
                // Driver and UCL calls including native UAV creation still see the full extent.
                resource_calls::res_get_desc(a, b);
                resource_calls::res_get_desc1(a1, b1);
                assert_eq!((d.Width, d1.Width), (native, native));
                if dim == D3D12_RESOURCE_DIMENSION_BUFFER && native != expected {
                    assert_eq!(res_gpu_va_x(raw), base as u64);
                    assert_eq!(delta + expected, native);
                }
            }
        }
        set_test_console_buffer(addr, None);
        assert!(title_width(raw, std::ptr::null_mut(), std::ptr::null_mut(), native, "removed").is_none());
    }
}
