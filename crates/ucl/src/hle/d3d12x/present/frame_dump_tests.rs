#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use super::super::real::D3d12Stats;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

#[test]
fn reports_without_frame_dumps_remain_readable() {
    let stats = D3d12Stats { presents: 100, ..Default::default() };
    let mut json = serde_json::to_value(&stats).unwrap();
    assert!(json["last_frame_dump"].is_null(), "presents alone do not establish content");
    json.as_object_mut().unwrap().remove("last_frame_dump");
    let old: D3d12Stats = serde_json::from_value(json).unwrap();
    assert_eq!(old.presents, 100);
    assert_eq!(old.last_frame_dump, None);
}

#[test]
fn mapped_frame_dump_distinguishes_dark_bright_and_undecoded_content() {
    unsafe {
        // WARP needs no physical GPU. Fill a CPU-visible buffer with the same padded
        // footprint used by a readback, so this exercises write_frame's actual decoder.
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter = match factory.EnumWarpAdapter() {
            Ok(a) => a,
            Err(_) => {
                crate::gpu::recomp::runner::skip_test("no WARP");
                return;
            }
        };
        let mut dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
        let dev = dev.unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 512 + 256 * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buffer,
        ).unwrap();
        let buffer = buffer.unwrap();
        let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 512,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 8, Height: 8, Depth: 1, RowPitch: 256,
            },
        };
        let fill = |red: u8| {
            let mut p: *mut c_void = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut p)).unwrap();
            let bytes = std::slice::from_raw_parts_mut(p as *mut u8, desc.Width as usize);
            bytes.fill(255); // padding must not be counted as bright pixels
            for y in 0..8 {
                for x in 0..8 {
                    let start = 512 + y * 256 + x * 4;
                    bytes[start..start + 4].copy_from_slice(&[red, 0, 0, 255]);
                }
            }
            buffer.Unmap(0, None);
        };
        fill(30);
        write_frame(&buffer, &fp, fp.Footprint.Format, "frame");
        let dark = last_frame_dump().unwrap();
        assert_eq!((dark.width, dark.height, dark.format), (8, 8, 28));
        assert_eq!(dark.sampled_pixels, (8 / dark.sample_step).pow(2) as u64);
        assert_eq!(dark.non_dark_samples, Some(0));

        fill(31);
        write_frame(&buffer, &fp, fp.Footprint.Format, "rt");
        assert_eq!(last_frame_dump(), Some(dark), "intermediate targets must not replace frame content");
        write_frame(&buffer, &fp, fp.Footprint.Format, "frame");
        let bright = last_frame_dump().unwrap();
        assert_eq!(bright.non_dark_samples, Some(bright.sampled_pixels));
        // (a format no dump decodes, at the footprint's 4 bytes a texel: shared-exponent
        // RGB is no render target's)
        assert_eq!(texel_rgb(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, &[31, 0, 0, 255]), None);
        write_frame(&buffer, &fp, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, "frame");
        let json = serde_json::to_value(last_frame_dump().unwrap()).unwrap();
        assert!(json["non_dark_samples"].is_null(), "undecoded is different from dark");
    }
}

// D3D12CreateDevice(WARP) returns a process-wide singleton device that deduplicates identical
// root signatures, so tests checking `comp.root_sig` COM refcounts serialize against siblings.
static COMPOSITOR_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn compositor_blends_ui_plane_over_scene_plane() {
    let _lock = COMPOSITOR_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
        let mut dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
        let dev = dev.unwrap();
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut comp = Compositor::new(&dev).unwrap();

        let make_tex = |w: u32, h: u32, flags: D3D12_RESOURCE_FLAGS| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: w as u64,
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: flags,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .unwrap();
            r.unwrap()
        };
        let upload_tex = |tex: &ID3D12Resource, w: u32, h: u32, fill: &dyn Fn(u32, u32) -> [u8; 4]| -> ID3D12Resource {
            let pitch = (w * 4).div_ceil(256) * 256;
            let mut up: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: (pitch * h) as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .unwrap();
            let up = up.unwrap();
            let mut p: *mut c_void = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).unwrap();
            let bytes = std::slice::from_raw_parts_mut(p as *mut u8, (pitch * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    let off = (y * pitch + x * 4) as usize;
                    bytes[off..off + 4].copy_from_slice(&fill(x, y));
                }
            }
            up.Unmap(0, None);
            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&up),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: w,
                            Height: h,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            list.ResourceBarrier(&[transition(tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            list.ResourceBarrier(&[transition(tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            up
        };

        let scene = make_tex(4, 4, D3D12_RESOURCE_FLAG_NONE);
        let ui = make_tex(8, 8, D3D12_RESOURCE_FLAG_NONE);
        let out = make_tex(8, 8, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let _up0 = upload_tex(&scene, 4, 4, &|_, _| [0, 0, 255, 255]);
        let _up1 = upload_tex(&ui, 8, 8, &|x, y| {
            if y == 2 && x < 4 {
                [0, 128, 0, 128]
            } else if x < 4 {
                [0, 0, 0, 0]
            } else {
                [255, 0, 0, 255]
            }
        });

        list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        let planes = [
            (scene.clone(), scene.GetDesc(), [0.0, 0.0, 1.0, 1.0]),
            (ui.clone(), ui.GetDesc(), [0.0, 0.0, 1.0, 1.0]),
        ];
        assert!(comp.record(&dev, &list, &out, 8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, &planes, 0, None, false));
        list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let out_desc = out.GetDesc();
        let (rb, fp) = readback_copy(&list, &out, &out_desc).unwrap();
        list.Close().unwrap();

        let cl: ID3D12CommandList = list.cast().unwrap();
        queue.ExecuteCommandLists(&[Some(cl)]);
        queue.Signal(&fence, 1).unwrap();
        fence::wait(&fence, 1, &dev, None, 5000).unwrap();

        let mut p: *mut c_void = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).unwrap();
        let px = |x: usize, y: usize| -> [u8; 4] {
            let off = fp.Offset as usize + y * fp.Footprint.RowPitch as usize + x * 4;
            let s = std::slice::from_raw_parts((p as *const u8).add(off), 4);
            [s[0], s[1], s[2], s[3]]
        };
        assert_eq!(px(1, 1), [0, 0, 255, 255], "transparent UI exposes scene plane");
        assert_eq!(px(6, 1), [255, 0, 0, 255], "opaque UI overwrites scene plane");
        let blend = px(1, 2);
        assert!(blend[0] <= 2 && (126..=130).contains(&blend[1]) && (125..=129).contains(&blend[2]) && blend[3] == 255, "unexpected blend {blend:?}");
        rb.Unmap(0, None);
    }
}

unsafe fn warp_env() -> (ID3D12Device, ID3D12CommandAllocator, ID3D12GraphicsCommandList, Compositor) {
    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap().EnumWarpAdapter().unwrap();
    let mut dev: Option<ID3D12Device> = None;
    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
    let dev = dev.unwrap();
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
    (dev.clone(), alloc, list, Compositor::new(&dev).unwrap())
}

unsafe fn make_tex_2d(dev: &ID3D12Device, w: u32, h: u32, samples: u32, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w as u64, Height: h, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 }, Flags: flags, ..Default::default() };
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
    r.unwrap()
}

#[test]
fn compositor_releases_root_sig_and_rejects_invalid_planes() {
    let _lock = COMPOSITOR_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let (dev, _alloc, list, mut comp) = warp_env();
        let refcount = |p: *mut c_void| -> u32 {
            let vtbl = *(p as *const *const usize);
            std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void) -> u32>(*vtbl.add(1))(p);
            std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void) -> u32>(*vtbl.add(2))(p)
        };
        let before = refcount(comp.root_sig.as_raw());
        drop(comp.psos_for(&dev, DXGI_FORMAT_R8G8B8A8_UNORM).unwrap());
        comp.psos.clear();
        assert_eq!(refcount(comp.root_sig.as_raw()), before, "psos_for leaked root_sig COM refs on success");
        // Blending on an integer RTV format with SV_Target0 is rejected with E_INVALIDARG by
        // both Windows D3D12/WARP and vkd3d-proton (which accepts DXGI_FORMAT_BC1_UNORM).
        assert!(comp.psos_for(&dev, DXGI_FORMAT_R8G8B8A8_UINT).is_none());
        assert_eq!(refcount(comp.root_sig.as_raw()), before, "psos_for leaked root_sig COM refs on failure");

        let out = make_tex_2d(&dev, 8, 8, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let ok = make_tex_2d(&dev, 4, 4, 1, D3D12_RESOURCE_FLAG_NONE);
        let msaa = make_tex_2d(&dev, 4, 4, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let (mut deny, mut bad_fmt, mut buf) = (ok.GetDesc(), ok.GetDesc(), ok.GetDesc());
        deny.Flags |= D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        bad_fmt.Format = DXGI_FORMAT_R32_FLOAT;
        buf.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        let full = [0.0, 0.0, 1.0, 1.0];
        let cases: &[&[(ID3D12Resource, D3D12_RESOURCE_DESC, [f32; 4])]] = &[
            &[(ok.clone(), ok.GetDesc(), full), (ok.clone(), deny, full)],
            &[(ok.clone(), ok.GetDesc(), full), (msaa.clone(), msaa.GetDesc(), full)],
            &[(ok.clone(), bad_fmt, full)], &[(ok.clone(), buf, full)], &[],
        ];
        for (idx, planes) in cases.iter().enumerate() {
            assert!(!comp.record(&dev, &list, &out, 8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, planes, 0, None, false), "case {idx}");
            assert!(comp.psos.is_empty(), "case {idx} mutated compositor state");
        }
        list.Close().unwrap();
    }
}

#[test]
fn compositor_scales_single_plane_sub_rect() {
    let _lock = COMPOSITOR_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let (dev, _alloc, list, mut comp) = warp_env();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let (src, out) = (make_tex_2d(&dev, 8, 8, 1, D3D12_RESOURCE_FLAG_NONE), make_tex_2d(&dev, 8, 8, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET));
        let (full, sub) = ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.5, 0.5]);
        assert!(!needs_compositor(&[(src.clone(), src.GetDesc(), full)]));
        assert!(needs_compositor(&[(src.clone(), src.GetDesc(), sub)]));
        assert!(needs_compositor(&[(src.clone(), src.GetDesc(), full), (src.clone(), src.GetDesc(), full)]));

        let mut up: Option<ID3D12Resource> = None;
        let up_desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 256 * 8, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up).unwrap();
        let (up, mut ptr) = (up.unwrap(), std::ptr::null_mut());
        up.Map(0, None, Some(&mut ptr)).unwrap();
        let bytes = std::slice::from_raw_parts_mut(ptr as *mut u8, 256 * 8);
        for y in 0..8usize {
            for x in 0..8usize { bytes[y * 256 + x * 4..y * 256 + x * 4 + 4].copy_from_slice(if x < 4 && y < 4 { &[0, 255, 0, 255] } else { &[255, 0, 0, 255] }); }
        }
        up.Unmap(0, None);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&src), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&up), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 8, Height: 8, Depth: 1, RowPitch: 256 } } } };
        list.ResourceBarrier(&[transition(&src, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
        list.ResourceBarrier(&[transition(&src, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON), transition(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        assert!(comp.record(&dev, &list, &out, 8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, &[(src.clone(), src.GetDesc(), sub)], 0, None, false));
        list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let (rb, fp) = readback_copy(&list, &out, &out.GetDesc()).unwrap();
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        fence::wait(&fence, 1, &dev, None, 5000).unwrap();
        rb.Map(0, None, Some(&mut ptr)).unwrap();
        for (x, y) in [(1usize, 1usize), (5, 5), (6, 6)] {
            assert_eq!((ptr as *const u8).add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize + x * 4).cast::<[u8; 4]>().read_unaligned(), [0, 255, 0, 255], "pixel ({x},{y})");
        }
        rb.Unmap(0, None);
    }
}
