#![cfg(feature = "t-d3d12x-real")]
use super::*;

/// A console buffer whose first fit crosses two segments of a mixed window goes to the next
/// fit, and the crossing block is given back (it stayed charged to the window).
#[test]
fn a_block_across_two_segments_is_given_back_and_the_next_fit_used() {
    let u = crate::gpu::uma::Uma::with_windows(1, 4 << 20).expect("one UMA window");
    let (w0, _) = u.window(0);
    let first = u.alloc(960 << 10, 0x1_0000).expect("first block") as usize;
    assert_eq!(first, w0);
    let used = u.used();
    let boundary = w0 + (1 << 20);
    let heap_of = |p: usize| (p + (128 << 10) <= boundary || p >= boundary).then_some(());
    let (p, ()) = alloc_in_one_heap(&u, 128 << 10, heap_of).expect("a block in one segment");
    assert_eq!(p, w0 + (1088 << 10));
    assert_eq!(u.used(), used + (128 << 10));
    assert_eq!(u.alloc(64 << 10, 0x1_0000).map(|a| a as usize), Some(w0 + (960 << 10)));
    assert!(alloc_in_one_heap(&u, 64 << 10, |_| None::<()>).is_none());
    assert_eq!(u.used(), used + (192 << 10));
}

#[test]
fn spanning_tiles_covers_two_and_three_segments_only() {
    let segs = [
        (0usize, 64usize << 20, 0x1111usize),
        (64usize << 20, 128usize << 20, 0x2222usize),
        (192usize << 20, 64usize << 20, 0x3333usize),
    ];
    // Fits inside a single segment -> None (handled by existing CreatePlacedResource path).
    assert!(spanning_tiles(&segs, 10 << 20, 1536 << 10).is_none());
    // Out of bounds / unaligned / empty -> None.
    assert!(spanning_tiles(&segs, 0x1000, 128 << 10).is_none());
    assert!(spanning_tiles(&segs, 63 << 20, 0).is_none());
    assert!(spanning_tiles(&segs, 255 << 20, 2 << 20).is_none());
    // 1.5 MiB crossing the 64 MiB cut (512 KiB in seg 0 + 1024 KiB in seg 1).
    let two = spanning_tiles(&segs, (64 << 20) - (512 << 10), 1536 << 10).expect("2 segments");
    assert_eq!(two, vec![(0, 1024 - 8, 8, 0x1111), (8, 0, 16, 0x2222)]);
    // Crossing all three segments (64 KiB + 128 MiB + 128 KiB).
    let three = spanning_tiles(&segs, (64 << 20) - (64 << 10), (128 << 20) + (192 << 10)).expect("3 segments");
    assert_eq!(three, vec![(0, 1023, 1, 0x1111), (1, 0, 2048, 0x2222), (2049, 0, 2, 0x3333)]);
}

/// Runs `mixed_cut_uav_buffer_shares_both_segments` in a child process because `remake_mixed`
/// reserves all other free stretches while mapping segments at fixed addresses.
#[test]
fn mixed_cut_uav_buffer_shares_both_segments() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const CHILD: &str = "UCL_TEST_MIXED_CUT_UAV";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::real::placement::uma_heap_tests::mixed_cut_uav_buffer_shares_both_segments", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let (out, err) = (String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        assert!(output.status.success() && out.contains("1 passed"), "child failed ({:?}):\n{out}\n{err}", output.status);
        print!("{out}");
        use std::io::Write;
        for l in err.lines().filter(|l| l.starts_with("SKIPPED")) {
            let _ = writeln!(std::io::stderr(), "{l}");
        }
        return;
    }
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.expect("factory");
    let nvidia = (0..)
        .map_while(|i| unsafe { factory.EnumAdapters1(i) }.ok())
        .find(|a| unsafe { a.GetDesc1() }.is_ok_and(|d| d.VendorId == 0x10DE));
    let mut dev: Option<ID3D12Device> = None;
    if nvidia.is_none_or(|a| unsafe { D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err()) {
        return crate::gpu::recomp::runner::skip_test("no NVIDIA adapter");
    }
    let dev = dev.unwrap();
    if !unsafe { super::super::super::uma_driver::gpu_upload_heaps(&dev) } {
        return crate::gpu::recomp::runner::skip_test("no GPU_UPLOAD heaps on NVIDIA adapter");
    }
    unsafe {
        // Create all test harness objects BEFORE adopting `dev`, so they keep unadopted PC vtables
        // (an adopted CommandList shifts slots 28..51 like SetDescriptorHeaps / ClearUnorderedAccessViewUint).
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let gpu_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .unwrap();
        let cpu_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                ..Default::default()
            })
            .unwrap();
        let cpu_h = cpu_heap.GetCPUDescriptorHandleForHeapStart();
        let gpu_cpu_h = gpu_heap.GetCPUDescriptorHandleForHeapStart();
        let gpu_gpu_h = gpu_heap.GetGPUDescriptorHandleForHeapStart();
        let (rb, ptr) = super::super::super::uma_driver::make_readback(&dev, 64).unwrap();

        let win_size = 256usize << 20;
        let base = VirtualAlloc(std::ptr::null(), win_size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let remade = match super::super::super::uma_driver::remake_mixed(&dev, base, win_size, &[(64 << 20, 128 << 20)]) {
            Ok(r) => r,
            Err(e) if e.contains("CreateHeap") => {
                let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
                return crate::gpu::recomp::runner::skip_test("no GPU_UPLOAD heaps on NVIDIA adapter");
            }
            Err(e) => panic!("remake_mixed: {e}"),
        };
        assert_eq!(remade.heaps.len(), 3);
        let cut = 64usize << 20;
        let start_off = cut - (512 << 10);
        let delta: usize = 61_440; // exact in-tile offset of the first cut buffer
        let buf_bytes: usize = 1_530_880; // exact size of the first cut buffer
        let off = start_off + delta;
        let va = base + off;
        let before_off = off - 4;
        let after_off = off + buf_bytes;
        let left_off = cut - (256 << 10);
        let right_off = cut + (256 << 10);
        // Sentinel bytes before and after the buffer must remain untouched by the UAV clear.
        let sentinel: u32 = 0x5566_7788;
        std::ptr::write_volatile((base + before_off) as *mut u32, sentinel);
        std::ptr::write_volatile((base + after_off) as *mut u32, sentinel);

        set_test_uma_heaps(0, remade.heaps.clone());
        // Single-segment lookup must return None; spanning lookup must cover both segments.
        assert!(uma_heap_for(0, start_off, delta + buf_bytes).is_none(), "buffer crosses 64 MiB cut");
        let spans = uma_heaps_spanning(0, start_off, delta + buf_bytes).expect("two spanning segments");
        assert_eq!(spans.len(), 2);

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: buf_bytes as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        adopt(dev.as_raw(), Kind::Device);
        let mut raw: *mut c_void = std::ptr::null_mut();
        let hr = place_spanning_buffer(
            dev.as_raw(),
            va,
            0,
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
            true,
            &spans,
            &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID,
            &mut raw,
        );
        assert!(hr.is_some_and(|h| h >= 0) && !raw.is_null(), "place_spanning_buffer failed: {hr:?}");
        let res_key = raw as usize;
        assert_eq!(console_buffer(res_key), Some((va, buf_bytes)), "console_buffer must report title address and size");
        assert_eq!(buffer_delta(res_key), delta as u64, "buffer_delta must equal in-tile offset 61440");
        let v_words = super::super::views::test_buffer_view(res_key, DXGI_FORMAT_R32_UINT, 0, (buf_bytes / 4) as u32, 0, false);
        assert_ne!(v_words, [0; 4], "buffer_view must not produce an empty V#");
        let res = ID3D12Resource::from_raw(raw);

        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: (delta / 4) as u64,
                    NumElements: (buf_bytes / 4) as u32,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            },
        };
        // Call the original PC CreateUnorderedAccessView directly since `dev` is now adopted.
        type CreateUavFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, usize);
        let create_uav_slot = super::super::layout::find("ID3D12Device")
            .and_then(|i| super::super::layout::slot(i, "CreateUnorderedAccessView"))
            .expect("CreateUnorderedAccessView slot");
        let create_uav: CreateUavFn = std::mem::transmute(orig_fn(dev.as_raw(), create_uav_slot));
        create_uav(dev.as_raw(), res.as_raw(), std::ptr::null_mut(), &uav_desc, cpu_h.ptr);
        create_uav(dev.as_raw(), res.as_raw(), std::ptr::null_mut(), &uav_desc, gpu_cpu_h.ptr);

        let pattern = [0xA1B2_C3D4u32; 4];
        list.SetDescriptorHeaps(&[Some(gpu_heap.clone())]);
        list.ClearUnorderedAccessViewUint(gpu_gpu_h, cpu_h, &res, &pattern, &[]);
        let uav_bar = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
            ..Default::default()
        };
        let alias_bar = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
            ..Default::default()
        };
        list.ResourceBarrier(&[uav_bar, alias_bar]);

        let win_raw = remade.buf_raw as *mut c_void;
        let win_buf = ID3D12Resource::from_raw_borrowed(&win_raw).unwrap();
        // Read back before-sentinel, CUSTOM side, GPU_UPLOAD side, and after-sentinel via window buffer.
        list.CopyBufferRegion(&rb, 0, win_buf, before_off as u64, 4);
        list.CopyBufferRegion(&rb, 4, win_buf, left_off as u64, 4);
        list.CopyBufferRegion(&rb, 8, win_buf, right_off as u64, 4);
        list.CopyBufferRegion(&rb, 12, win_buf, after_off as u64, 4);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        crate::gpu::fence::wait(&fence, 1, &dev, None, 2000).unwrap();

        let got = std::slice::from_raw_parts(ptr as *const u32, 4);
        assert_eq!(got, &[sentinel, 0xA1B2_C3D4, 0xA1B2_C3D4, sentinel], "GPU writes must land on both sides without touching adjacent bytes");
        // Check CPU mappings on BOTH the CUSTOM side and the GPU_UPLOAD side.
        assert_eq!(std::ptr::read_volatile((base + left_off) as *const u32), 0xA1B2_C3D4);
        assert_eq!(std::ptr::read_volatile((base + right_off) as *const u32), 0xA1B2_C3D4);
        println!("NOT SKIPPED: ran mixed_cut_uav_buffer_shares_both_segments on NVIDIA adapter (delta={delta}, bytes={buf_bytes})");
    }
}
