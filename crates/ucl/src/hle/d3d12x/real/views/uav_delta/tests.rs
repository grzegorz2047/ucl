use super::*;
use crate::hle::d3d12x::{console_heap, real};
use windows::Win32::Graphics::Dxgi::Common::*;

fn view(fmt: DXGI_FORMAT, stride: u32, first: u64, n: u32) -> Desc {
    Desc {
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Format: fmt,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: n,
                StructureByteStride: stride,
                CounterOffsetInBytes: 0,
                Flags: if fmt == DXGI_FORMAT_R32_TYPELESS {
                    D3D12_BUFFER_UAV_FLAG_RAW
                } else {
                    D3D12_BUFFER_UAV_FLAG_NONE
                },
            },
        },
    }
}

fn place(delta: u64) -> Placement {
    Placement {
        delta,
        title: 0x13_7d15_0000 + delta,
        bytes: 0x2000,
    }
}

#[test]
fn raw_structured_and_typed_preserve_every_other_byte() {
    let d = place(0xe600);
    let width = d.delta + d.bytes;
    for (fmt, stride, elem) in [
        (DXGI_FORMAT_R32_TYPELESS, 0, 4u64),
        (DXGI_FORMAT_R8_UINT, 0, 1),
        (DXGI_FORMAT_R16_UINT, 0, 2),
        (DXGI_FORMAT_R32_UINT, 0, 4),
        (DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 8),
        (DXGI_FORMAT_R32G32B32A32_UINT, 0, 16),
        (DXGI_FORMAT_UNKNOWN, 16, 16),
    ] {
        let v = view(fmt, stride, 0x500 / elem, 3);
        let b = unsafe { rebase(&v, d, width, None).unwrap().Anonymous.Buffer };
        assert_eq!(b.FirstElement * elem, 0xeb00);
        assert_eq!(b.NumElements, 3);
        assert_eq!(b.StructureByteStride, stride);
        assert_eq!(b.Flags, unsafe { v.Anonymous.Buffer.Flags });
        let mut bytes = vec![0xa5; width as usize];
        let first = (b.FirstElement * elem) as usize;
        bytes[first..first + (u64::from(b.NumElements) * elem) as usize].fill(0);
        assert!(bytes[..0xeb00].iter().all(|&x| x == 0xa5));
        assert!(bytes[0xeb00..0xeb00 + 3 * elem as usize].iter().all(|&x| x == 0));
        assert!(bytes[0xeb00 + 3 * elem as usize..].iter().all(|&x| x == 0xa5));
        assert_eq!(unsafe { v.Anonymous.Buffer.FirstElement } * elem, 0x500);
    }
}

#[test]
fn rejects_partial_records_unsupported_layouts_and_overflows() {
    let d = place(0xe600);
    let raw = view(DXGI_FORMAT_R32_TYPELESS, 0, 0, 1);
    let bad = |v: Desc, p: Placement, w| rebase(&v, p, w, None).err().unwrap();
    assert_eq!(bad(raw, place(2), 128), "unaligned");
    assert_eq!(bad(view(DXGI_FORMAT_UNKNOWN, 12, 0, 4), d, 0x20000), "unaligned");
    assert_eq!(bad(view(DXGI_FORMAT_BC1_UNORM, 0, 0, 4), d, 0x20000), "format");
    assert_eq!(bad(view(DXGI_FORMAT_UNKNOWN, 0, 0, 4), d, 0x20000), "format");
    assert_eq!(bad(view(DXGI_FORMAT_R32_UINT, 0, u64::MAX, 1), d, u64::MAX), "overflow");
    assert_eq!(bad(view(DXGI_FORMAT_R32_UINT, 0, u64::MAX / 4, 1), d, u64::MAX), "overflow");
    assert_eq!(bad(raw, d, d.delta + 3), "bounds");
    let last = view(DXGI_FORMAT_R32_UINT, 0, d.bytes / 4 - 1, 1);
    assert!(rebase(&last, d, d.delta + d.bytes, None).is_ok());
    assert_eq!(bad(view(DXGI_FORMAT_R32_UINT, 0, d.bytes / 4, 1), d, u64::MAX), "bounds");
    assert_eq!(
        bad(
            Desc {
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..raw
            },
            d,
            0x20000
        ),
        "dimension"
    );
}

#[test]
fn counter_uses_its_own_byte_delta_and_alignment() {
    let mut v = view(DXGI_FORMAT_UNKNOWN, 16, 5, 1);
    v.Anonymous.Buffer.CounterOffsetInBytes = 4096;
    for d in [place(0), place(0xe600)] {
        let pc = rebase(&v, d, d.delta + d.bytes, Some(place(8192))).unwrap();
        let b = unsafe { pc.Anonymous.Buffer };
        assert_eq!(b.FirstElement, 5 + d.delta / 16);
        assert_eq!(b.CounterOffsetInBytes, 12288);
        assert_eq!(unsafe { v.Anonymous.Buffer.CounterOffsetInBytes }, 4096);
        assert_eq!(rebase(&v, d, d.delta + d.bytes, Some(place(256))).err(), Some("counter_alignment"));
        let small = Placement {
            bytes: 4099,
            ..place(8192)
        };
        assert_eq!(rebase(&v, d, d.delta + d.bytes, Some(small)).err(), Some("counter_bounds"));
        let huge = Placement {
            delta: u64::MAX,
            ..place(8192)
        };
        assert_eq!(rebase(&v, d, d.delta + d.bytes, Some(huge)).err(), Some("counter_overflow"));
    }
}

// Exercise the real checked entry point through orig_fn(slot 19). The fake heaps and
// environment live exclusively in the child process. No GPU device or queue is created.
#[test]
fn hooked_create_passes_pc_desc_once_and_preserves_console_vsharp() {
    const CHILD: &str = "UCL_TEST_UAV_DELTA_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for mode in ["0", "1"] {
            let name = concat!(module_path!(), "::hooked_create_passes_pc_desc_once_and_preserves_console_vsharp")
                .split_once("::")
                .unwrap()
                .1;
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env("UCL_BUFFER_UAV_DELTA", mode)
                .env("UCL_BUFFER_UAV_TRACE", "1")
                .env("UCL_UMA_MB", "64")
                .env("UCL_COHERENT_MB", "64")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "mode={mode} {stdout} {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        return;
    }
    let apply = std::env::var("UCL_BUFFER_UAV_DELTA").unwrap() == "1";

    #[repr(C)]
    struct Obj {
        vt: *const usize,
    }
    unsafe extern "system" fn noop(_: *mut c_void) -> u32 {
        1
    }
    unsafe extern "system" fn get_desc(_: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 0x10600,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        });
        out
    }
    static CALLS: Mutex<Vec<(usize, usize, Option<Desc>, u64)>> = Mutex::new(Vec::new());
    unsafe extern "system" fn create(_: *mut c_void, r: *mut c_void, c: *mut c_void, v: *const Desc, at: u64) {
        CALLS.lock().unwrap().push((r as usize, c as usize, v.as_ref().copied(), at));
    }

    unsafe {
        let mut vt = [0usize; 25];
        vt[1] = noop as usize;
        vt[2] = noop as usize;
        vt[10] = get_desc as usize;
        vt[19] = create as usize;
        let mut ext = [0usize; 26];
        ext[0] = vt.as_ptr() as usize;
        ext[1..].copy_from_slice(&vt);
        let mut dev = Obj { vt: ext.as_ptr().add(1) };
        let device = (&mut dev as *mut Obj).cast();
        let mut objects: [Obj; 6] = std::array::from_fn(|_| Obj { vt: vt.as_ptr() });
        let obj = objects.as_mut_ptr();
        let r = obj as usize;
        let c = obj.add(1) as usize;
        let mut shared = [0u32; 32];
        let mut shadow = [0u32; 32];
        let cpu = shadow.as_mut_ptr() as u64;
        console_heap::install_test_copy_heaps(
            device,
            obj.add(2).cast(),
            obj.add(3).cast(),
            obj.add(4) as usize,
            shared.as_mut_ptr() as usize,
            obj.add(5) as usize,
            cpu as usize,
        );
        let at = console_heap::slot(cpu).unwrap().pc_uav;
        let d = place(0xe600);
        real::set_test_console_buffer(r, Some((d.title as usize, d.bytes as usize)));
        real::set_test_buffer_delta(r, Some(d.delta));
        real::set_test_console_buffer(c, Some((0x13_7e00_2000, 8192)));
        real::set_test_buffer_delta(c, Some(8192));
        for (mut v, counter, elem, adjusted) in [
            (view(DXGI_FORMAT_R32_TYPELESS, 0, 0x140, 3), 0, 4u64, true),
            (view(DXGI_FORMAT_R16_UINT, 0, 0x280, 3), 0, 2, true),
            (view(DXGI_FORMAT_UNKNOWN, 16, 0x50, 3), c, 16, true),
            (view(DXGI_FORMAT_UNKNOWN, 12, 1, 3), 0, 12, false),
        ] {
            if counter != 0 {
                v.Anonymous.Buffer.CounterOffsetInBytes = 4096;
            }
            let orig = v.Anonymous.Buffer;
            for dst in [cpu, 0x8000] {
                dev_create_uav_checked_x(device, r as *mut _, counter as *mut _, &v, dst);
                let mut calls = CALLS.lock().unwrap();
                assert_eq!(calls.len(), 1);
                let (res, ctr, pc, handle) = calls.pop().unwrap();
                assert_eq!((res, ctr, handle), (r, counter, if dst == cpu { at } else { dst }));
                let pc = pc.unwrap().Anonymous.Buffer;
                let shift = if apply && adjusted { d.delta } else { 0 };
                assert_eq!(pc.FirstElement, orig.FirstElement + shift / elem);
                assert_eq!(
                    pc.CounterOffsetInBytes,
                    orig.CounterOffsetInBytes + if apply && counter != 0 { 8192 } else { 0 }
                );
                assert_eq!(v.Anonymous.Buffer.FirstElement, orig.FirstElement);
                assert_eq!(v.Anonymous.Buffer.CounterOffsetInBytes, orig.CounterOffsetInBytes);
                if dst == cpu {
                    let va = u64::from(shadow[0]) | (u64::from(shadow[1] & 0xffff) << 32);
                    assert_eq!(va, d.title + orig.FirstElement * elem);
                    assert_eq!(shadow[2], if v.Format == DXGI_FORMAT_R32_TYPELESS { 12 } else { 3 });
                }
            }
        }
        for key in [r, c] {
            real::set_test_buffer_delta(key, None);
            real::set_test_console_buffer(key, None);
        }
        console_heap::clear_test_copy_heaps();
    }
}
