#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Dxgi::*;

/// The value lands after the queue has done what came before it.
#[test]
fn writes_land_after_the_queue() {
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.unwrap();
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let cell = Box::new([0u32; 2]);
        let va = cell.as_ptr() as usize;
        assert!(writable(va, 8));
        let completion = after_with_completion(q.as_raw(), vec![Write::Immediate(va, vec![7, 9])]).expect("scheduled CPU write");
        assert!(completion.wait());
        assert_eq!(*cell, [7, 9]);
    }
}

/// A write for the GPU into a GPU view of the title's memory is made at the CPU view behind
/// it (the CPU cannot touch the GPU view: such a write was not done); any other address, and
/// every one without view windows, is written where it is.
#[test]
fn a_write_into_a_gpu_view_is_made_at_its_cpu_view() {
    use crate::hle::kernelx::mirrors;
    const SIZE: usize = 71 << 16;
    // (addresses far above anything Windows hands out: only the pairing is used)
    let (c, g) = (0x7260_0000_0000usize, 0x7268_0000_0000usize);
    mirrors::reserved(c, SIZE, 0x2040_2000, 0x04);
    assert!(mirrors::reserved(g, SIZE, 0x2040_2000, 0x801));
    let view = |a: usize| (g..g + SIZE).contains(&a);
    assert_eq!(cpu_at_in(g + 0x4_5678, view), c + 0x4_5678);
    assert_eq!(cpu_at_in(c + 0x10, view), c + 0x10);
    assert_eq!(cpu_at_in(g + 0x10, |_| false), g + 0x10, "no view windows: as it was");
    mirrors::released(c);
}

/// Dwords for the GPU over two pages of a GPU view whose pages are kept apart land, each,
/// where its own page is; a write that is one piece is made in one.
#[test]
fn a_write_over_pages_kept_apart_is_made_page_by_page() {
    unsafe {
        const PAGE: usize = 0x1_0000;
        // (two pages of a view, kept in two buffers of their own)
        let (mut one, mut two) = (vec![0u32; 8], vec![0u32; 8]);
        let (p1, p2) = (one.as_mut_ptr() as usize, two.as_mut_ptr() as usize);
        let g = 0x7268_0000_0000usize;
        let place = |a: usize| if a < g + PAGE { p1 + 16 + (a - (g + PAGE - 16)) } else { p2 + (a - (g + PAGE)) };
        let calls = std::cell::Cell::new(0);
        let run = |a: usize, n: usize| {
            calls.set(calls.get() + 1);
            ((a ^ (a + n.max(1) - 1)) < PAGE).then(|| place(a))
        };
        write_now_in(g + PAGE - 8, &[1, 2, 3, 4, 5], &run);
        assert_eq!(one[4..], [0, 0, 1, 2]);
        assert_eq!(two[..4], [3, 4, 5, 0]);
        assert_eq!(calls.get(), 3, "split once, at the page boundary");
        write_now_in(g + PAGE + 4, &[6, 7], &run);
        assert_eq!(two[..4], [3, 6, 7, 0]);
        assert_eq!(calls.get(), 4, "inside one page: one piece");
    }
}

/// A write for the GPU into a GPU-view page the queue's page mappings named is made where its
/// page is kept – here its home, which is not write-watched – and told as UCL's own write
/// there; one into a page never named is made at the CPU view, as before, and not told.
#[test]
fn a_write_where_a_mapped_page_is_kept_is_a_known_write() {
    use crate::hle::kernelx::{self, mirrors::{self, PAGE}};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        // a pair of views of a size of the test's own, and a physical page at its home: the pool
        let size = 211 * PAGE;
        let cpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        let gpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(cpu != 0 && gpu != 0);
        mirrors::reserved(cpu, size, 0x2040_2000, 0x04);
        assert!(mirrors::reserved(gpu, size, 0x2040_2000, 0x801));
        let (mut n, mut pages) = (1usize, [0usize; 1]);
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, pages.as_mut_ptr()) as usize;
        assert_ne!(home, 0);
        // pool page 0 at view page 1
        let ranges: [[u32; 3]; 1] = [[0, 0, 1]];
        let batch = [(gpu + PAGE) as u64, 1, ranges.as_ptr() as u64];
        assert!(mirrors::apply_batches(1, batch.as_ptr() as usize, home, 1).is_some());
        let run = |a: usize, n: usize| super::super::gpu_view_demand::cpu_run(a as u64, n as u64).map(|c| c as usize);
        let _refresh = super::super::title_textures::hold_refresh_for_test();
        let known = |at: usize| super::super::title_textures::known_in(at, PAGE);
        write_now_in(gpu + PAGE + 0x40, &[1, 2], &run);
        assert_eq!(*((home + 0x40) as *const [u32; 2]), [1, 2]);
        assert_eq!(known(home), vec![(home + 0x40, 8)]);
        // a page never named: the CPU view, write-watched as the title's
        assert_eq!(VirtualAlloc(cpu as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, cpu);
        write_now_in(gpu + 0x40, &[3], &run);
        assert_eq!(*((cpu + 0x40) as *const u32), 3);
        assert!(known(cpu).is_empty());
        super::super::title_textures::forget_known_in(home, PAGE);
        kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr());
        mirrors::released(cpu);
        VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
        VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
    }
}

/// A ReadbackU64 write copies the 64-bit value from the mapped readback buffer after the queue finishes.
#[test]
fn readback_u64_lands_after_the_queue() {
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
        }
        let dev = dev.unwrap();
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
        let rb = rb.unwrap();
        let mut ptr: *mut c_void = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr)).unwrap();
        let expected = 0x1234_5678_9ABC_DEF0u64;
        (*(ptr as *const AtomicU64)).store(expected, Ordering::Release);

        let dst = Box::new(0u64);
        let va = dst.as_ref() as *const u64 as usize;
        assert!(writable(va, 8));
        after(q.as_raw(), vec![Write::ReadbackU64 { va, src: ptr as usize, _buf: rb }]);
        let t = std::time::Instant::now();
        while (*(va as *const AtomicU64)).load(Ordering::Acquire) != expected {
            assert!(t.elapsed().as_secs() < 5, "readback value never written");
            std::thread::yield_now();
        }
        assert_eq!(*dst, expected);
    }
}
