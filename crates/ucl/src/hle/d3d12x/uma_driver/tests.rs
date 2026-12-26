#![cfg(feature = "t-d3d12x-vram")]
use super::{build_segments, decide, parse_mixed};

/// Runs the test `name` of this module again in a process of its own; true: this is that
/// process, which does the work. A remake reserves the process's other free stretches so that
/// the driver maps each segment at its place: address space another thread gives back meanwhile
/// lets a segment land there, and a window that cannot be restored then stops the process.
fn in_child(name: &str) -> bool {
    const CHILD: &str = "UCL_TEST_MIXED_REMAKE";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("hle::d3d12x::uma_driver::tests::{name}"), "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let (out, err) = (String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success() && out.contains("1 passed"), "child failed ({:?}):
{out}
{err}", output.status);
    // a skip in the child is a skip of this test: its line goes where the suite's skips go
    use std::io::Write;
    for l in err.lines().filter(|l| l.starts_with("SKIPPED")) {
        let _ = writeln!(std::io::stderr(), "{l}");
    }
    false
}

/// On by default for NVIDIA outside Wine only; the switch overrides either way.
#[test]
fn driver_windows_by_default_on_nvidia_outside_wine() {
    assert!(decide(None, || false, || Some(0x10DE)));
    assert!(!decide(None, || true, || Some(0x10DE)));
    assert!(!decide(None, || false, || Some(0x1002)));
    assert!(!decide(None, || false, || None));
    assert!(!decide(Some("0"), || false, || Some(0x10DE)));
    assert!(decide(Some("custom"), || true, || Some(0x1002)));
    assert!(decide(Some(" 1 "), || false, || None));
    assert!(decide(Some("mixed:1536:1792"), || true, || Some(0x1002)));
}

#[test]
fn mixed_ranges_parse_in_order() {
    assert_eq!(parse_mixed("mixed:1536:1792"), Some(vec![(1536 << 20, 1792 << 20)]));
    assert_eq!(parse_mixed(" mixed:2048:512,512:256 "), Some(vec![(512 << 20, 256 << 20), (2048 << 20, 512 << 20)]));
    assert_eq!(parse_mixed("mixed:0:0"), None);
    assert_eq!(parse_mixed("mixed:12"), None);
    assert_eq!(parse_mixed("custom"), None);
}

#[test]
fn mixed_segments_cover_the_window() {
    let segs = build_segments(4095 << 20, &[(1536 << 20, 1792 << 20)]).unwrap();
    assert_eq!(segs, vec![(0, 1536 << 20, false), (1536 << 20, 1792 << 20, true), (3328 << 20, 767 << 20, false)]);
    assert!(build_segments(256 << 20, &[(512 << 20, 64 << 20)]).is_err());
    assert!(build_segments(256 << 20, &[(0, 128 << 20), (64 << 20, 64 << 20)]).is_err());
}

/// A mixed window keeps the title's bytes in every segment, and the GPU reads the CPU's later
/// writes to each segment through the one reserved buffer; `read_vram_bytes` reads only the
/// `GPU_UPLOAD` segment.
#[test]
fn mixed_window_keeps_its_bytes_and_the_gpu_sees_every_segment() {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    if !in_child("mixed_window_keeps_its_bytes_and_the_gpu_sees_every_segment") {
        return;
    }
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
        return crate::gpu::recomp::runner::skip_test("no D3D12 device");
    }
    let dev = dev.unwrap();
    if !unsafe { gpu_upload_heaps(&dev) } {
        return crate::gpu::recomp::runner::skip_test("no GPU_UPLOAD heaps");
    }
    unsafe {
        let size = 256 << 20;
        let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let at = [0x1000, (64 << 20) + 0x1000, (192 << 20) + 0x1000];
        for (i, &o) in at.iter().enumerate() {
            std::ptr::write_volatile((base + o) as *mut u32, 0x1111_0000 + i as u32);
        }
        let remade = match remake_mixed(&dev, base, size, &[(64 << 20, 128 << 20)]) {
            Ok(r) => r,
            Err(e) if e.contains("CreateHeap") => return crate::gpu::recomp::runner::skip_test("no GPU_UPLOAD heaps"),
            Err(e) => panic!("remake_mixed: {e}"),
        };
        assert_eq!(remade.heaps.len(), 3);
        assert_eq!(remade.watched_regions, Some(vec![(base, 64 << 20), (base + (192 << 20), 64 << 20)]));
        for (i, &o) in at.iter().enumerate() {
            assert_eq!(std::ptr::read_volatile((base + o) as *const u32), 0x1111_0000 + i as u32);
            std::ptr::write_volatile((base + o + 0x1000) as *mut u32, 0xCAFE_0000 + i as u32);
        }
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let (rb, ptr) = make_readback(&dev, 256).unwrap();
        let raw = remade.buf_raw as *mut c_void;
        let src = ID3D12Resource::from_raw_borrowed(&raw).unwrap();
        for (i, &o) in at.iter().enumerate() {
            list.CopyBufferRegion(&rb, 4 * i as u64, src, (o + 0x1000) as u64, 4);
        }
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        crate::gpu::fence::wait(&fence, 1, &dev, None, 2000).unwrap();
        assert_eq!(std::slice::from_raw_parts(ptr as *const u32, 3), &[0xCAFE_0000, 0xCAFE_0001, 0xCAFE_0002]);
        assert!(read_vram_bytes(base + at[0] + 0x1000, 4).is_none());
        let got = read_vram_bytes(base + at[1] + 0x1000, 4).expect("read of the GPU_UPLOAD segment");
        assert_eq!(u32::from_le_bytes(got.try_into().unwrap()), 0xCAFE_0001);
    }
}

/// A `GPU_UPLOAD` segment refused after a CUSTOM one was mapped (an adapter without Resizable
/// BAR, or one out of BAR space): the window stays whole, that segment a write-watched CUSTOM
/// heap. (It stopped the process: the mapped segment's pages stay with the driver after its
/// heap is dropped, so the window could not be reserved again.)
#[test]
fn a_refused_gpu_upload_segment_becomes_custom() {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    if !in_child("a_refused_gpu_upload_segment_becomes_custom") {
        return;
    }
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
        return crate::gpu::recomp::runner::skip_test("no D3D12 device");
    }
    let dev = dev.unwrap();
    unsafe {
        let size = 256 << 20;
        let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let at = [0x1000, (64 << 20) + 0x1000, (192 << 20) + 0x1000];
        for (i, &o) in at.iter().enumerate() {
            std::ptr::write_volatile((base + o) as *mut u32, 0x2222_0000 + i as u32);
        }
        REFUSE_GPU_UPLOAD.with(|r| r.set(true));
        let remade = remake_mixed(&dev, base, size, &[(64 << 20, 128 << 20)]);
        REFUSE_GPU_UPLOAD.with(|r| r.set(false));
        let remade = remade.expect("remake_mixed with the GPU_UPLOAD segment refused");
        assert_eq!(remade.heaps.len(), 3);
        assert_eq!(remade.watched_regions, Some(vec![(base, 64 << 20), (base + (64 << 20), 128 << 20), (base + (192 << 20), 64 << 20)]));
        for (i, &o) in at.iter().enumerate() {
            assert_eq!(std::ptr::read_volatile((base + o) as *const u32), 0x2222_0000 + i as u32);
            std::ptr::write_volatile((base + o + 0x1000) as *mut u32, 0xBEEF_0000 + i as u32);
        }
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let (rb, ptr) = make_readback(&dev, 256).unwrap();
        let raw = remade.buf_raw as *mut c_void;
        let src = ID3D12Resource::from_raw_borrowed(&raw).unwrap();
        for (i, &o) in at.iter().enumerate() {
            list.CopyBufferRegion(&rb, 4 * i as u64, src, (o + 0x1000) as u64, 4);
        }
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        crate::gpu::fence::wait(&fence, 1, &dev, None, 2000).unwrap();
        assert_eq!(std::slice::from_raw_parts(ptr as *const u32, 3), &[0xBEEF_0000, 0xBEEF_0001, 0xBEEF_0002]);
    }
}

#[test]
fn failed_write_watch_does_not_release_the_original_window() {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    const SIZE: usize = 1 << 16;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        std::ptr::write_bytes(base as *mut u8, 0x5a, SIZE);
        let mut dev = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
            return crate::gpu::recomp::runner::skip_test("no D3D12 device");
        }
        // A regular VirtualAlloc block lacks MEM_WRITE_WATCH, forcing GetWriteWatch to fail.
        assert!(remake(&dev.unwrap(), base, SIZE).is_err());
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(base as *const c_void, &mut info, std::mem::size_of_val(&info)), 0);
        assert_eq!(info.AllocationBase as usize, base);
        assert_eq!(info.State, MEM_COMMIT);
        assert!(std::slice::from_raw_parts(base as *const u8, SIZE).iter().all(|&b| b == 0x5a));
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn failed_restore_stops_before_importing_an_unbacked_window() {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    const SIZE: usize = 1 << 16;
    const CODE: i32 = 0x7C1_0003;
    if std::env::var_os("UCL_TEST_RESTORE_COLLISION").is_some() {
        unsafe {
            let mut dev = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            (base as *mut u8).write(0x5a);
            let result = remake_with_after_release(&dev.unwrap(), base, SIZE, || {
                let occupied = VirtualAlloc(base as *const c_void, SIZE, MEM_RESERVE, PAGE_NOACCESS);
                assert_eq!(occupied as usize, base);
                Err("synthetic post-release failure".into())
            });
            eprintln!("continued after failed restore: {result:?}");
        }
        return;
    }
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        return crate::gpu::recomp::runner::skip_test("no D3D12 device");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "hle::d3d12x::uma_driver::tests::failed_restore_stops_before_importing_an_unbacked_window", "--nocapture"])
        .env("UCL_TEST_RESTORE_COLLISION", "1")
        .output()
        .unwrap();
    let transcript = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert_eq!(output.status.code(), Some(CODE), "{transcript}");
    assert!(transcript.contains("coherent window could not be restored"), "{transcript}");
    assert!(!transcript.contains("continued after failed restore"), "{transcript}");
}

/// Grooming for a window under 1 GiB (512 MB, as UCL makes the coherent window before a title's
/// size is known) leaves it no free stretch but its own hole: a window-sized reservation lands
/// there, not in a 768 MB stretch between two other reservations below it. Run in a process of
/// its own: while grooming, no other thread could reserve more than the margins.
#[test]
fn grooming_leaves_a_window_under_1_gib_only_its_hole() {
    use super::*;
    const MEM_TOP_DOWN: u32 = 0x0010_0000;
    const LEN: usize = 512 << 20;
    if std::env::var_os("UCL_TEST_GROOM_SMALL").is_some() {
        unsafe {
            let reserve = |at: usize, n: usize, flags: u32| VirtualAlloc(at as *const c_void, n, MEM_RESERVE | flags, PAGE_NOACCESS) as usize;
            // the window's place, high up; held while the stretch below is made
            let hole = reserve(0, LEN, MEM_TOP_DOWN);
            assert_ne!(hole, 0);
            // a free stretch of 768 MB between two reservations, below the hole
            let probe = reserve(0, 2 << 30, 0);
            assert!(probe != 0 && probe < hole);
            VirtualFree(probe as *mut c_void, 0, MEM_RELEASE);
            let (low, high) = (reserve(probe, 256 << 20, 0), reserve(probe + (1024 << 20), 256 << 20, 0));
            assert!(low == probe && high == probe + (1024 << 20));
            VirtualFree(hole as *mut c_void, 0, MEM_RELEASE);
            let got = groom(hole, LEN);
            let p = reserve(0, LEN, 0);
            ungroom(got);
            for a in [p, low, high] {
                if a != 0 {
                    VirtualFree(a as *mut c_void, 0, MEM_RELEASE);
                }
            }
            println!("window reservation at {p:#x}, hole {hole:#x}, stretch {:#x}..{:#x}", probe + (256 << 20), probe + (1024 << 20));
            std::process::exit(if p == hole { 0 } else { 1 });
        }
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "hle::d3d12x::uma_driver::tests::grooming_leaves_a_window_under_1_gib_only_its_hole", "--nocapture"])
        .env("UCL_TEST_GROOM_SMALL", "1")
        .output()
        .unwrap();
    let transcript = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert_eq!(output.status.code(), Some(0), "{transcript}");
}

/// Item 2.3: Coherent UMA window 16 × 256 MiB hot-slice histogram bucketing and formatting.
#[test]
fn coherent_hot_slice_histogram_buckets_and_formats_hottest_slices() {
    use super::*;
    // Simulate a prior run recording a smaller window size at the same coherent window index
    // (as happens when another parallel test exercises the default 512 MiB coherent window 3).
    let win_base = 0x3_0000_0000usize;
    note_coherent_dirty_pages(3, win_base, 512usize << 20, &[win_base + 0x1000]);
    let _ = coherent_hot_slices_status_line();

    let win_size = 3328usize << 20; // ~3.25 GiB coherent window
    let mut dirty = vec![
        0x1_0000_1000usize, // below coherent window -> ignored
        win_base + (512 << 20) + 0x1000, // slice 2
        win_base + (512 << 20) + 0x2000, // slice 2
        win_base + (512 << 20) + 0x3000, // slice 2
        win_base + (768 << 20) + 0x1000, // slice 3
        win_base + (768 << 20) + 0x2000, // slice 3
        win_base + (2048 << 20) + 0x4000, // slice 8
        win_base + win_size + 0x1000, // above coherent window -> ignored
    ];
    dirty.sort_unstable();
    note_coherent_dirty_pages(3, win_base, win_size, &dirty);

    let line = coherent_hot_slices_status_line().expect("non-empty coherent histogram line");
    assert!(line.contains("coherent window 3 (3328 MB)"), "{line}");
    assert!(line.contains("6 dirty pages"), "{line}");
    assert!(line.contains("s2[512..768MB]=50.0%(3)"), "{line}");
    assert!(line.contains("s3[768..1024MB]=33.3%(2)"), "{line}");
    assert!(line.contains("mixed:512:512 (83.3%)"), "{line}");
    // Subsequent call after swap-to-zero returns None when no new touches occurred.
    assert!(coherent_hot_slices_status_line().is_none());
}

/// While the zero scan measures, a window the driver has just mapped has only those pages as
/// written that were (the driver's mapping starts with all of them so), and later writes show.
#[test]
fn a_measured_window_starts_with_nothing_written() {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    if !in_child("a_measured_window_starts_with_nothing_written") {
        return;
    }
    if std::env::var_os("UCL_TEST_NO_RESET").is_none() {
        std::env::set_var("UCL_ACTIVITY", "1");
        std::env::set_var("UCL_TRACE_ZERO_SCAN", "window");
    }
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().expect("factory");
        let nvidia = (0..).map_while(|i| factory.EnumAdapters1(i).ok()).find(|a| a.GetDesc1().is_ok_and(|d| d.VendorId == 0x10DE));
        let mut dev: Option<ID3D12Device> = None;
        if nvidia.is_none_or(|a| D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut dev).is_err()) {
            return crate::gpu::recomp::runner::skip_test("no NVIDIA adapter");
        }
        let size = 256 << 20;
        let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        std::ptr::write_volatile((base + 0x5000) as *mut u32, 7);
        let _made = remake(&dev.unwrap(), base, size).expect("remake");
        let pages = || {
            let (mut buf, mut n, mut page) = (vec![std::ptr::null_mut::<c_void>(); size >> 12], size >> 12, 0u32);
            assert_eq!(GetWriteWatch(0, base as *const c_void, size, buf.as_mut_ptr(), &mut n, &mut page), 0);
            buf[..n].iter().map(|&p| p as usize - base).collect::<Vec<_>>()
        };
        println!("{} of {} pages as written after the remake", pages().len(), size >> 12);
        assert_eq!(pages(), [0x5000]);
        std::ptr::write_volatile((base + (200 << 20)) as *mut u32, 7);
        assert_eq!(pages(), [0x5000, 200 << 20]);
    }
}
