use super::*;
use crate::hle::d3d12x::{console_heap, real};
use windows::Win32::Graphics::Dxgi::Common::*;

fn view(fmt: DXGI_FORMAT, stride: u32, at: u64) -> Srv {
    Srv {
        Format: fmt,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: at,
                NumElements: 3,
                StructureByteStride: stride,
                Flags: if fmt == DXGI_FORMAT_R32_TYPELESS {
                    D3D12_BUFFER_SRV_FLAG_RAW
                } else {
                    D3D12_BUFFER_SRV_FLAG_NONE
                },
            },
        },
    }
}

#[test]
fn rejects_partial_records_unsupported_layouts_and_overflows() {
    let v = view(DXGI_FORMAT_R32_UINT, 0, 9);
    assert_eq!(first(&v, 0xe600, 48, 0xe630), Ok(0xe600 / 4 + 9));
    assert_eq!(first(&v, 0xe600, 47, 0xe62f), Err("bounds"));
    assert_eq!(first(&v, 0xe600, 48, 0xe631), Err("width"));
    assert_eq!(first(&v, u64::MAX, 48, 47), Err("width"));
    assert_eq!(first(&v, 2, 48, 50), Err("unaligned"));
    let bad = |v: Srv| first(&v, 0xe600, 0x2000, 0x10600);
    assert_eq!(bad(view(DXGI_FORMAT_R32_UINT, 0, u64::MAX)), Err("overflow"));
    assert_eq!(bad(view(DXGI_FORMAT_R32_UINT, 0, u64::MAX / 4)), Err("overflow"));
    assert_eq!(bad(view(DXGI_FORMAT_UNKNOWN, 12, 1)), Err("unaligned"));
    assert_eq!(bad(view(DXGI_FORMAT_UNKNOWN, 0, 1)), Err("typed_format"));
    assert_eq!(bad(view(DXGI_FORMAT_R32_UINT, 16, 1)), Err("structured_format"));
    assert_eq!(bad(view(DXGI_FORMAT_BC1_UNORM, 0, 1)), Err("typed_format"));
    assert_eq!(
        bad(Srv {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            ..v
        }),
        Err("dimension")
    );
}

#[test]
fn slot_18_rebases_only_native_srv_and_slot_17_does_not_add_delta_to_cbv() {
    const CHILD: &str = "UCL_TEST_NATIVE_SRV_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = concat!(
            module_path!(),
            "::slot_18_rebases_only_native_srv_and_slot_17_does_not_add_delta_to_cbv"
        )
        .split_once("::")
        .unwrap()
        .1;
        for mode in ["0", "1"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env("UCL_BUFFER_SRV_DELTA", mode)
                .env("UCL_BUFFER_NATIVE_TRACE", "1")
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
    let apply = std::env::var("UCL_BUFFER_SRV_DELTA").unwrap() == "1";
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
            ..Default::default()
        });
        out
    }
    static SRVS: Mutex<Vec<(usize, Option<Srv>, u64)>> = Mutex::new(Vec::new());
    static CBVS: Mutex<Vec<(u64, u32, u64)>> = Mutex::new(Vec::new());
    unsafe extern "system" fn create(_: *mut c_void, r: *mut c_void, v: *const Srv, at: u64) {
        SRVS.lock().unwrap().push((r as usize, v.as_ref().copied(), at));
    }
    unsafe extern "system" fn cbv(_: *mut c_void, v: *const D3D12_CONSTANT_BUFFER_VIEW_DESC, at: u64) {
        if let Some(d) = v.as_ref() {
            CBVS.lock().unwrap().push((d.BufferLocation, d.SizeInBytes, at));
        }
    }
    unsafe {
        let mut vt = [0usize; 25];
        vt[1] = noop as usize;
        vt[2] = noop as usize;
        vt[10] = get_desc as usize;
        vt[17] = cbv as usize;
        vt[18] = create as usize;
        let mut ext = [0usize; 26];
        ext[0] = vt.as_ptr() as usize;
        ext[1..].copy_from_slice(&vt);
        let mut dev = Obj { vt: ext.as_ptr().add(1) };
        let device = (&mut dev as *mut Obj).cast();
        let mut objects: [Obj; 5] = std::array::from_fn(|_| Obj { vt: vt.as_ptr() });
        let obj = objects.as_mut_ptr();
        let r = obj as usize;
        let mut shared = [0u32; 32];
        let mut shadow = [0u32; 32];
        let cpu = shadow.as_mut_ptr() as u64;
        console_heap::install_test_copy_heaps(
            device,
            obj.add(1).cast(),
            obj.add(2).cast(),
            obj.add(3) as usize,
            shared.as_mut_ptr() as usize,
            obj.add(4) as usize,
            cpu as usize,
        );
        let at = console_heap::slot(cpu).unwrap().pc_srv;
        let base = 0x13_7d15_e600u64;
        real::set_test_console_buffer(r, Some((base as usize, 0x2000)));
        real::set_test_buffer_delta(r, Some(0xe600));
        for (v, elem, aligned) in [
            (view(DXGI_FORMAT_R32_TYPELESS, 0, 0x140), 4u64, true),
            (view(DXGI_FORMAT_R16_UINT, 0, 0x280), 2, true),
            (view(DXGI_FORMAT_R32G32B32A32_UINT, 0, 0x50), 16, true),
            (view(DXGI_FORMAT_UNKNOWN, 16, 0x50), 16, true),
            (view(DXGI_FORMAT_UNKNOWN, 12, 1), 12, false),
        ] {
            let before = v.Anonymous.Buffer;
            let rd = get_desc_for_test(r);
            assert!(native(Some(&v), Some(&rd), r, r + 8, 0x8000).is_none(), "changed backing");
            dev_create_srv_x(device, r as *mut _, &v, 0x8000);
            dev_create_srv_x(device, r as *mut _, &v, cpu);
            let mut calls = SRVS.lock().unwrap();
            assert_eq!(calls.len(), 2);
            let (null, slot, handle) = calls.pop().unwrap();
            assert_eq!((null, handle), (0, at));
            assert_eq!(slot.unwrap().ViewDimension, D3D12_SRV_DIMENSION_BUFFER);
            let (res, pc, handle) = calls.pop().unwrap();
            assert_eq!((res, handle), (r, 0x8000));
            let pc = pc.unwrap();
            assert_eq!(pc.Format, v.Format);
            assert_eq!(pc.Shader4ComponentMapping, v.Shader4ComponentMapping);
            assert_eq!(
                pc.Anonymous.Buffer.FirstElement,
                before.FirstElement + if apply && aligned { 0xe600 / elem } else { 0 }
            );
            assert_eq!(pc.Anonymous.Buffer.NumElements, before.NumElements);
            assert_eq!(v.Anonymous.Buffer.FirstElement, before.FirstElement);
            let va = u64::from(shadow[0]) | (u64::from(shadow[1] & 0xffff) << 32);
            assert_eq!(va, base + before.FirstElement * elem);
        }
        let d = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: base + 0x500,
            SizeInBytes: 256,
        };
        dev_create_cbv_x(device, &d, 0x8000);
        assert_eq!(&*CBVS.lock().unwrap(), &[(base + 0x500, 256, 0x8000)]);
        real::set_test_console_buffer(r, None);
        real::set_test_buffer_delta(r, None);
        console_heap::clear_test_copy_heaps();
    }
}

unsafe fn get_desc_for_test(raw: usize) -> D3D12_RESOURCE_DESC {
    ID3D12Resource::from_raw_borrowed(&(raw as *mut c_void)).unwrap().GetDesc()
}
