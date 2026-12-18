use super::*;

/// A buffer outside unified memory that has a mirror is bound at its mirror again without
/// asking whether the title's memory is readable: the source made unreadable after the first
/// bind still binds the same mirror (before, the bind asked `readable` first and gave the
/// title's address back, which the PC's GPU has no address for).
#[test]
fn a_mirrored_buffer_binds_its_mirror_without_asking_readable() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualProtect, MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    let Some(u) = crate::gpu::uma::get() else {
        crate::gpu::recomp::runner::skip_test("no unified memory");
        return;
    };
    let window_va = |w: usize| real::uma_window_va(w).or(Some(0x7B00_0000_0000 + w as u64 * crate::gpu::uma::WINDOW as u64));
    unsafe {
        let len = 0x1_0000usize;
        let src = VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
        assert!(!src.is_null());
        for k in 0..len {
            *src.add(k) = k as u8;
        }
        let (va, bytes) = (src as u64 + 0x100, 0x400u32);
        let first = gpu_va_in(u, va, bytes, "test vertex buffer", true, window_va, |_, _| None, |_| std::ptr::null_mut());
        assert_ne!(first.0, 0, "the mirror translates into a GPU window address");
        assert_ne!(first.0, va, "the first bind makes a mirror");
        assert_eq!(first.1, bytes);
        assert!(mirrored(va, bytes as usize).is_some());
        // While the mirrored title CPU memory is live (readable), it wins over a numerically
        // overlapping live PC buffer (matching the in-window rule) and records the collision.
        let before_collisions = PC_UMA_VA_COLLISIONS.load(Ordering::Relaxed);
        assert_eq!(
            gpu_va_in(u, va, bytes, "test vertex buffer", true, window_va, |a, _| (a == va).then_some(0x80), |_| std::ptr::null_mut()),
            first,
            "live title CPU mirror must win over a numerically overlapping PC buffer"
        );
        assert!(
            PC_UMA_VA_COLLISIONS.load(Ordering::Relaxed) > before_collisions,
            "overlapping live title mirror and live PC buffer must record a collision"
        );
        let mut old = 0u32;
        assert_ne!(VirtualProtect(src as *const _, len, PAGE_NOACCESS, &mut old), 0);
        assert!(!crate::gpu::shader::readable(va as usize, bytes as usize));
        // With no overlapping PC buffer, the mirror still binds without asking `readable`.
        assert_eq!(
            gpu_va_in(u, va, bytes, "test vertex buffer", true, window_va, |_, _| None, |_| std::ptr::null_mut()),
            first
        );
        // Once the title CPU memory is no longer readable (freed/unmapped), a stale append-only
        // mirror entry must yield to a live PC buffer overlapping that numeric VA.
        assert_eq!(
            gpu_va_in(u, va, bytes, "test vertex buffer", true, window_va, |a, _| (a == va).then_some(0x80), |_| std::ptr::null_mut()),
            (va, 0x80),
            "stale unreadable mirror must yield to an overlapping live PC buffer"
        );
        // the range stays reserved (and unreadable): the mirror table is never emptied, so its
        // address must not come back for another test's memory
    }
}

/// Unified memory with the 16-window layout of its own (the process's is chosen once, from
/// the environment): its view windows hold GPU views.
fn sixteen_windows() -> crate::gpu::uma::Uma {
    crate::gpu::uma::Uma::for_runtime_windows(16 << 20, 16 << 20, crate::gpu::uma::MAX_HEAP_WINDOWS).expect("16-window aperture")
}

/// An index or vertex buffer in a GPU view goes to the PC as its view window's address; without
/// one, or when its memory is not reserved and no live PC buffer covers it, it becomes 0 and never
/// passes the console address through (no PC address: the device hangs).
#[test]
fn a_gpu_view_buffer_reaches_the_pc_at_its_windows_address() {
    let u = sixteen_windows();
    let g = u.view_reserve(1 << 20).expect("a GPU view");
    let k = u.window_of(g).unwrap();
    assert!(u.is_view_window(k));
    let window_va = |w: usize| Some(0x7A00_0000_0000 + w as u64 * crate::gpu::uma::WINDOW as u64);
    let at = g as u64 + 0x40;
    assert_eq!(pc_va_in(&u, at, window_va, |_| None), window_va(k).unwrap() + (g - u.window(k).0) as u64 + 0x40);
    assert_eq!(pc_va_in(&u, at, |_| None, |_| None), 0, "a view window that is not open on the GPU");
    // in a view window with no GPU view of the title's: 0 unless a live PC buffer covers it
    let other = g as u64 + (2 << 20);
    assert_eq!(pc_va_in(&u, other, window_va, |_| None), 0);
    assert_eq!(pc_va_in(&u, other, window_va, |va| (va == other).then_some(0x100)), other);
    assert_eq!(pc_va_in(&u, 0x1234_0000, window_va, |_| None), 0);
    assert_eq!(pc_va_in(&u, 0x1234_0000, window_va, |va| (va == 0x1234_0000).then_some(0x100)), 0x1234_0000);
    assert_eq!(u.view_release(g), Some(1 << 20));
    assert_eq!(pc_va_in(&u, at, window_va, |_| None), 0, "released GPU view must not pass raw VA");
}

/// A vertex or index buffer of a GPU view across a view window's end is bound only up to that
/// end: the windows are separate buffers on the PC. One inside a window stays as it is.
#[test]
fn a_view_across_a_window_end_is_bound_up_to_it() {
    use crate::gpu::uma::{GRAIN, WINDOW};
    let u = sixteen_windows();
    let g = u.view_reserve(WINDOW + GRAIN).expect("a GPU view over two windows");
    let kv = u.window_of(g).unwrap();
    let base = u.window(kv).0 as u64;
    let end = (g + WINDOW) as u64;
    let window_va = |w: usize| Some(0x7E00_0000_0000 + w as u64 * WINDOW as u64);
    assert_eq!(bytes_in_window(&u, end - 0x100, 0x200), Some(0x100), "across the end");
    assert_eq!(bytes_in_window(&u, end - 0x200, 0x200), None, "up to the end");
    assert_eq!(bytes_in_window(&u, g as u64 + 0x40, 0x1000), None, "inside");
    assert_eq!(bytes_in_window(&u, end + 0x10, 0x100), None, "in the next window");
    assert_eq!(bytes_in_window(&u, 0x1234_0000, 0x1000_0000), None, "not in a window");

    // Verify actual GPU binding path (`resolve_bound_va_in` and `gpu_va_in`) clamps across the
    // window end. (Production `u.buffer_size(k) < WINDOW` cap wiring is exercised in the isolated
    // child test with `UCL_VIEW_WINDOW_MB=256`.)
    let expected_end = window_va(kv).unwrap() + ((end - 0x100) - base);
    assert_eq!(
        resolve_bound_va_in(&u, end - 0x100, 0x200, window_va, |_, _| None),
        BoundVa::Ready(expected_end, 0x100),
        "resolve_bound_va_in must clamp size at window end"
    );
    assert_eq!(
        unsafe { gpu_va_in(&u, end - 0x100, 0x200, "test vb", true, window_va, |_, _| None, |_| std::ptr::null_mut()) },
        (expected_end, 0x100),
        "gpu_va_in must clamp size at window end"
    );
    assert_eq!(u.view_release(g), Some(WINDOW + GRAIN));
}

/// A wait on an address in a GPU view reads the value at its CPU view, where the title writes
/// it and what the lists write into the view's tiles is read back; a write and a wait naming
/// either view are kept in one sync cell. Without view windows nothing changes.
#[test]
fn a_wait_on_a_gpu_view_reads_its_cpu_view() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    // a size no other test pairs views of (the newest CPU view of a size takes its GPU view)
    const SIZE: usize = 0x2D_0000;
    let u = sixteen_windows();
    let span = super::super::super::bind::view_span_of(&u);
    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = u.view_reserve(SIZE).expect("a GPU view");
    unsafe {
        let c = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(c, 0);
        crate::hle::kernelx::mirrors::reserved(c, SIZE, 0x2040_2000, PAGE_READWRITE);
        crate::hle::kernelx::mirrors::reserved(g, SIZE, 0x2040_2000, 0x801);
        let x = 0x1_0008u64;
        let at = cpu_at_in(span, g as u64 + x);
        assert_eq!(at, c as u64 + x, "the CPU view");
        assert_eq!(cpu_at_in(span, c as u64 + x), at, "a write at the CPU view and a wait at the GPU view share their cell");
        ((c as u64 + x) as *mut u64).write(0x5843_4C00_0000_0042);
        let w = PendingWait { va: at, width: 8, comparison: D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, value: 0x5843_4C00_0000_0042, mask: u64::MAX, after_write64: false };
        assert_eq!(w.read_value(), Some(0x5843_4C00_0000_0042));
        assert!(w.is_satisfied());
        assert!(!PendingWait { value: 0x5843_4C00_0000_0043, ..w }.is_satisfied());
        // the GPU view is no memory the CPU reads: a wait kept there would read nothing (and pass)
        assert_eq!(PendingWait { va: g as u64 + x, ..w }.read_value(), None);
        // layouts without view windows: every address is its own
        assert_eq!(cpu_at_in((0, 0), g as u64 + x), g as u64 + x);
        crate::hle::kernelx::mirrors::released(g);
        crate::hle::kernelx::mirrors::released(c);
        assert_eq!(cpu_at_in(span, g as u64 + x), g as u64 + x, "unpaired");
        VirtualFree(c as *mut c_void, 0, MEM_RELEASE);
    }
    assert_eq!(u.view_release(g), Some(SIZE));
}

#[test]
fn default_bound_heaps_always_includes_sampler_heap_when_available() {
    assert_eq!(default_bound_heaps(Some(0x10), Some(0x20), &[], false), Some((vec![0x10, 0x20], true)));
    assert_eq!(default_bound_heaps(None, Some(0x20), &[], false), Some((vec![0x20], true)));
    assert_eq!(default_bound_heaps(Some(0x10), None, &[], false), Some((vec![0x10], false)));
    // Shared view heap bound alone -> append shared sampler heap
    assert_eq!(default_bound_heaps(Some(0x10), Some(0x20), &[0x10], false), Some((vec![0x10, 0x20], true)));
    // Non-global view heap bound alone, or heap_windows() == false (view == None) -> still append shared sampler heap
    assert_eq!(default_bound_heaps(Some(0x10), Some(0x20), &[0x77], false), Some((vec![0x77, 0x20], true)));
    assert_eq!(default_bound_heaps(None, Some(0x20), &[0x77], false), Some((vec![0x77, 0x20], true)));
    // Sampler heap bound alone when heap_windows() needs the shared view heap -> prepend view heap
    assert_eq!(default_bound_heaps(Some(0x10), Some(0x20), &[0x99], true), Some((vec![0x10, 0x99], true)));
    assert_eq!(default_bound_heaps(None, Some(0x20), &[0x99], true), None);
    // Both heaps already bound -> no-op
    assert_eq!(default_bound_heaps(Some(0x10), Some(0x20), &[0x10, 0x20], true), None);
    assert_eq!(default_bound_heaps(Some(0x10), Some(0x20), &[0x10, 0x99], true), None);
}

/// ClearUnorderedAccessView* handles: two console slots → their PC UAVs, two PC handles as
/// they are, anything else not usable.
#[test]
fn uav_clear_handles_translate_console_slots() {
    use super::super::super::console_heap::Slot;
    let s = |pc_uav: u64, pc_gpu_uav: u64, sampler: bool| Some(Slot { generation: 0, at: 0x1000, index: 1, pc_srv: 0, pc_uav, pc_gpu_uav, sampler, shared_srv: 0, k: 0, remaining: 1 });
    assert_eq!(uav_clear_handles(s(0x10, 0x5010, false), s(0x20, 0, false)), UavClearHandles::Console { gpu: 0x5010, cpu: 0x20 });
    assert_eq!(uav_clear_handles(None, None), UavClearHandles::Pc);
    // a console slot beside a PC handle, a GPU slot of a heap that is not shader visible,
    // sampler slots
    assert_eq!(uav_clear_handles(s(0x10, 0x5010, false), None), UavClearHandles::Unusable);
    assert_eq!(uav_clear_handles(None, s(0x20, 0, false)), UavClearHandles::Unusable);
    assert_eq!(uav_clear_handles(s(0x10, 0, false), s(0x20, 0, false)), UavClearHandles::Unusable);
    assert_eq!(uav_clear_handles(s(0x10, 0x5010, false), s(0, 0, true)), UavClearHandles::Unusable);
    assert_eq!(uav_clear_handles(s(0, 0, true), s(0x20, 0, false)), UavClearHandles::Unusable);
}

/// Console code clears a UAV with its console heap slots (heap #9 / #10 give it their
/// addresses): the clear reaches the PC with the slots' UAVs. Before, the slot addresses
/// went to the PC method as handles. On WARP (a software adapter).
#[test]
fn clear_uav_with_console_handles_clears_the_slots_view() {
    use super::super::super::console_heap;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    if crate::gpu::uma::get().is_none() {
        crate::gpu::recomp::runner::skip_test("no unified memory");
        return;
    }
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            crate::gpu::recomp::runner::skip_test("no WARP");
            return;
        };
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
            crate::gpu::recomp::runner::skip_test("no WARP");
            return;
        };
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no WARP");
            return;
        }
        let dev = dev.unwrap();
        const N: u32 = 64;
        let desc = |flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4 * N as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let committed = |ty, flags, state| {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc(flags), state, None, &mut r).unwrap();
            r.unwrap()
        };
        let buf = committed(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let rb = committed(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        // the title's heaps of one view slot each (SRV, UAV): a CPU-only one and a shader-visible one
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let heap = |flags| -> ID3D12DescriptorHeap {
            dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, Flags: flags, NodeMask: 0 }).unwrap()
        };
        let (cpu_heap, gpu_heap) = (heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE));
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { NumElements: N, ..Default::default() } },
        };
        for h in [&cpu_heap, &gpu_heap] {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h.GetCPUDescriptorHandleForHeapStart().ptr + inc as usize };
            dev.CreateUnorderedAccessView(&buf, None, Some(&uav), at);
        }
        let (co, go) = (cpu_heap.as_raw() as usize, gpu_heap.as_raw() as usize);
        assert!(console_heap::register(co, 1, cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64, 0, inc, false, false, false));
        assert!(console_heap::register(go, 1, gpu_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64, gpu_heap.GetGPUDescriptorHandleForHeapStart().ptr, inc, false, false, true));
        let (console_cpu, console_gpu) = (console_heap::start(co).unwrap(), console_heap::start(go).unwrap());

        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
        l.SetDescriptorHeaps(&[Some(gpu_heap.clone())]);
        // the title's call (#53) on the adopted list, then the PC vtable back
        let raw = l.as_raw();
        real::adopt(raw, real::Kind::CommandList);
        clear_uav_uint_x(raw, console_gpu, console_cpu, buf.as_raw() as usize, [0xDEAD_BEEFu32; 4].as_ptr(), 0, std::ptr::null());
        let ext = *(raw as *const *const usize);
        *(raw as *mut usize) = *ext.sub(1);
        let b = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(buf.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        };
        l.ResourceBarrier(&[b]);
        l.CopyResource(&rb, &buf);
        l.Close().unwrap();
        q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q.Signal(&fence, 1).unwrap();
        crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).expect("the clear completes");
        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).unwrap();
        let got = std::slice::from_raw_parts(p as *const u32, N as usize).to_vec();
        rb.Unmap(0, None);
        console_heap::unregister(co);
        console_heap::unregister(go);
        assert!(got.iter().all(|&v| v == 0xDEAD_BEEF), "the UAV was not cleared: {:x?}", &got[..4]);
    }
}

/// Freed or unreserved addresses in committed, sparse, and view windows — as well as live
/// addresses whose window has no PC GPU VA — must become `(0, 0)` instead of handing the raw
/// console address to the PC GPU, unless a live PC buffer really covers that VA.
#[test]
fn freed_and_unbacked_window_addresses_bind_as_null_unless_live_pc_buffer_covers_them() {
    let u = sixteen_windows();
    let window_va = |w: usize| Some(0x7C00_0000_0000 + w as u64 * crate::gpu::uma::WINDOW as u64);

    // 1. Committed window: live translates; after free it becomes (0, 0) unless covered by a PC buffer.
    let p = u.alloc(0x1_0000, 0x1_0000).expect("committed block") as usize;
    let kc = u.window_of(p).unwrap();
    let at_c = p as u64 + 0x80;
    let expected_c = window_va(kc).unwrap() + (p - u.window(kc).0) as u64 + 0x80;
    assert_eq!(pc_va_in(&u, at_c, window_va, |_| None), expected_c);
    assert_eq!(resolve_bound_va_in(&u, at_c, 0x200, window_va, |_, _| None), BoundVa::Ready(expected_c, 0x200));
    assert_eq!(pc_va_in(&u, at_c, |_| None, |_| None), 0, "unopen committed window must not return raw VA");
    assert_eq!(
        unsafe { gpu_va_in(&u, at_c, 0x200, "test vb", true, |_| None, |_, _| None, |_| std::ptr::null_mut()) },
        (0, 0)
    );
    u.free(p);
    assert_eq!(pc_va_in(&u, at_c, window_va, |_| None), 0, "freed committed block must not return raw VA");
    assert_eq!(resolve_bound_va_in(&u, at_c, 0x200, window_va, |_, _| None), BoundVa::UnbackedWindow);
    assert_eq!(
        unsafe { gpu_va_in(&u, at_c, 0x200, "test vb", true, window_va, |_, _| None, |_| std::ptr::null_mut()) },
        (0, 0),
        "freed committed block must bind as (0, 0)"
    );
    // Live PC buffer whose GPU VA numerically lands at the freed committed address passes through,
    // clamped to the buffer's remaining bytes.
    assert_eq!(
        unsafe {
            gpu_va_in(
                &u,
                at_c,
                0x200,
                "test vb",
                true,
                window_va,
                |va, _| (va == at_c).then_some(0x140),
                |_| std::ptr::null_mut(),
            )
        },
        (at_c, 0x140)
    );

    // 2. Sparse window: live translates; unopen window and released reservation become (0, 0).
    let s = u.sparse_reserve(0x10_0000).expect("sparse reservation");
    let ks = u.window_of(s).unwrap();
    assert!(u.is_sparse_window(ks));
    let at_s = s as u64 + 0x40;
    let expected_s = window_va(ks).unwrap() + (s - u.window(ks).0) as u64 + 0x40;
    assert_eq!(pc_va_in(&u, at_s, window_va, |_| None), expected_s);
    assert_eq!(pc_va_in(&u, at_s, |_| None, |_| None), 0, "unopen sparse window must not return raw VA");
    assert_eq!(
        unsafe { gpu_va_in(&u, at_s, 0x100, "test ib", true, |_| None, |_, _| None, |_| std::ptr::null_mut()) },
        (0, 0)
    );
    assert_eq!(u.sparse_release(s), Some(0x10_0000));
    assert_eq!(pc_va_in(&u, at_s, window_va, |_| None), 0);
    assert_eq!(
        unsafe { gpu_va_in(&u, at_s, 0x100, "test ib", true, window_va, |_, _| None, |_| std::ptr::null_mut()) },
        (0, 0)
    );
    // Never-reserved address inside the sparse window also becomes (0, 0).
    let unreserved_s = s as u64 + 0x20_0000;
    assert_eq!(
        unsafe { gpu_va_in(&u, unreserved_s, 0x100, "test ib", true, window_va, |_, _| None, |_| std::ptr::null_mut()) },
        (0, 0)
    );

    // 3. View window: released reservation becomes (0, 0) unless a live PC buffer covers it.
    let g = u.view_reserve(0x10_0000).expect("view reservation");
    let at_g = g as u64 + 0x20;
    assert_eq!(u.view_release(g), Some(0x10_0000));
    assert_eq!(
        unsafe { gpu_va_in(&u, at_g, 0x100, "test vb", true, window_va, |_, _| None, |_| std::ptr::null_mut()) },
        (0, 0)
    );
    assert_eq!(
        unsafe {
            gpu_va_in(
                &u,
                at_g,
                0x100,
                "test vb",
                true,
                window_va,
                |va, _| (va == at_g).then_some(0x100),
                |_| std::ptr::null_mut(),
            )
        },
        (at_g, 0x100)
    );

    // 5. Collision: an address matching both a live title UMA allocation and a live PC buffer
    // increments and logs `PC_UMA_VA_COLLISIONS` rather than choosing silently.
    let live_collision_ptr = u.alloc_in(kc, 0x1_0000, 0x1_0000).expect("live committed block");
    let live_collision_va = live_collision_ptr as u64 + 0x40;
    let before_collisions = PC_UMA_VA_COLLISIONS.load(Ordering::Relaxed);
    assert_eq!(
        pc_va_in(&u, live_collision_va, window_va, |va| (va == live_collision_va).then_some(0x200)),
        window_va(kc).unwrap() + (live_collision_ptr as usize - u.window(kc).0) as u64 + 0x40,
    );
    assert!(
        PC_UMA_VA_COLLISIONS.load(Ordering::Relaxed) > before_collisions,
        "pc_va_in must record and log a UMA/PC buffer VA collision"
    );
    let mid_collisions = PC_UMA_VA_COLLISIONS.load(Ordering::Relaxed);
    assert_eq!(
        resolve_bound_va_in(&u, live_collision_va, 0x80, window_va, |va, _| (va == live_collision_va).then_some(0x200)),
        BoundVa::Ready(
            window_va(kc).unwrap() + (live_collision_ptr as usize - u.window(kc).0) as u64 + 0x40,
            0x80,
        ),
    );
    assert!(
        PC_UMA_VA_COLLISIONS.load(Ordering::Relaxed) > mid_collisions,
        "resolve_bound_va_in must record and log a UMA/PC buffer VA collision"
    );
    u.free(live_collision_ptr as usize);
}

/// Addresses outside unified memory that are neither a live PC buffer nor backed by a mirror or
/// upload copy (unreadable memory, no upload room, or an unopen upload window) must bind as
/// `(0, 0)` instead of handing the raw CPU/console address to the PC GPU.
#[test]
fn unreadable_and_no_room_outside_uma_bind_as_null() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    let u = sixteen_windows();
    let window_va = |w: usize| Some(0x7D00_0000_0000 + w as u64 * crate::gpu::uma::WINDOW as u64);
    unsafe {
        // 1. Unreadable address outside UMA windows -> (0, 0).
        let unmapped = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE, PAGE_NOACCESS) as u64;
        assert_ne!(unmapped, 0);
        assert!(u.window_of(unmapped as usize).is_none());
        assert_eq!(
            gpu_va_in(&u, unmapped, 0x200, "test vb", false, window_va, |_, _| None, |_| std::ptr::null_mut()),
            (0, 0),
            "unreadable address outside UMA must bind as (0, 0)"
        );
        // Same address covered by a live PC buffer passes through clamped to its remaining size.
        assert_eq!(
            gpu_va_in(&u, unmapped, 0x200, "test vb", false, window_va, |va, _| (va == unmapped).then_some(0x80), |_| std::ptr::null_mut()),
            (unmapped, 0x80)
        );
        VirtualFree(unmapped as *mut c_void, 0, MEM_RELEASE);

        // 2. Readable address outside UMA when upload memory has no room -> (0, 0).
        let readable = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
        assert!(!readable.is_null());
        assert!(u.window_of(readable as usize).is_none());
        assert_eq!(
            gpu_va_in(&u, readable as u64, 0x200, "test ib", false, window_va, |_, _| None, |_| std::ptr::null_mut()),
            (0, 0),
            "no upload room must bind as (0, 0) instead of raw address"
        );
        // 3. Readable address copied into an unopen UMA window -> (0, 0).
        let upload_slot = u.alloc(0x1_0000, 0x1_0000).expect("upload slot");
        assert_eq!(
            gpu_va_in(&u, readable as u64, 0x200, "test ib", false, |_| None, |_, _| None, |_| upload_slot),
            (0, 0),
            "upload copy in an unopen window must bind as (0, 0)"
        );
        u.free(upload_slot as usize);
        VirtualFree(readable as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Live PC buffers adopted through `real::adopt(Kind::Resource)` pass their native GPU VA through
/// `pc_va_of` and `gpu_va` (clamped to the buffer's remaining bytes) until they are released, and
/// overlapping/aliased live PC buffer ranges across size buckets stay live until the last covering
/// buffer is released. UMA-placed console buffers are never entered even on re-adoption.
#[test]
fn adopted_pc_buffer_va_passes_through_while_live_and_zeroes_after_release() {
    // Runs in a child process because adopting the WARP singleton ID3D12Device patches its COM
    // vtable for the remainder of the process.
    const CHILD: &str = "UCL_TEST_ADOPTED_PC_BUFFER_VA_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::list_x::tests::bound_views::adopted_pc_buffer_va_passes_through_while_live_and_zeroes_after_release",
            CHILD,
            "adopted PC buffer VA test",
        );
        return;
    }
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    // Aliasing and multi-bucket check (including a 256 MiB buffer alongside small 4 KiB buffers).
    let alias_va = 0x00AC_0044_0000_0000u64;
    let small = real::TestPcBufferVaGuard::new(alias_va, 256);
    let large = real::TestPcBufferVaGuard::new(alias_va, 1024);
    let huge = real::TestPcBufferVaGuard::new(0x00AC_1000_0000_0000, 256 << 20);
    let tiny_after_huge = real::TestPcBufferVaGuard::new(0x00AC_1000_0000_0000 + (260 << 20), 4096);
    assert_eq!(real::live_pc_buffer_room(alias_va, 2048), Some(1024));
    assert_eq!(real::live_pc_buffer_room(alias_va + 64, 2048), Some(960));
    assert_eq!(real::live_pc_buffer_room(0x00AC_1000_0000_0000 + (260 << 20) + 64, 256), Some(4032));
    drop(huge);
    assert_eq!(real::live_pc_buffer_room(0x00AC_1000_0000_0000 + 64, 1), None);
    assert_eq!(real::live_pc_buffer_room(0x00AC_1000_0000_0000 + (260 << 20) + 64, 256), Some(4032));
    drop(tiny_after_huge);
    drop(large);
    assert_eq!(real::live_pc_buffer_room(alias_va, 512), Some(256), "smaller aliased buffer still covers the range");
    assert_eq!(real::live_pc_buffer_room(alias_va + 256, 1), None);
    drop(small);
    assert_eq!(real::live_pc_buffer_room(alias_va, 1), None);

    // Stale concurrent-Release ticket must not evict a replacement resource that reused both the
    // COM address and the exact same GPU VA range.
    let reused_va = 0x00AC_2000_0000_0000u64;
    assert_eq!(
        real::pc_buffer_va_test_replace_and_forget_stale(0xDEAD_BEEF_1234, reused_va, 512),
        (Some(512), None),
        "stale generation ticket must leave replacement live while matching release removes it"
    );

    // End-to-end WARP D3D12 buffer adoption and release.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            crate::gpu::recomp::runner::child_skip("no WARP");
        };
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
            crate::gpu::recomp::runner::child_skip("no WARP");
        };
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::child_skip("no WARP");
        }
        let dev = dev.unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buf,
        )
        .expect("WARP buffer");
        let buf = buf.unwrap();
        let va = buf.GetGPUVirtualAddress();
        assert_ne!(va, 0);
        real::adopt(buf.as_raw(), real::Kind::Resource);

        assert_eq!(real::live_pc_buffer_room(va, 1024), Some(1024));
        assert_eq!(pc_va_of(va + 64), va + 64);
        assert_eq!(pc_va_of(va + 1024), 0, "one byte past buffer end is out of bounds");
        assert_eq!(
            gpu_va(std::ptr::null_mut(), va + 64, 2048, "test pc vb", true),
            (va + 64, 960),
            "oversized view is clamped to the live PC buffer's end"
        );

        drop(buf);
        assert_eq!(real::live_pc_buffer_room(va, 1), None, "released PC buffer is removed immediately");
        assert_eq!(pc_va_of(va), 0);
        assert_eq!(gpu_va(std::ptr::null_mut(), va, 256, "test pc vb", true), (0, 0));

        // A buffer already recorded as a UMA console buffer must never enter the live PC buffer
        // VA table even if `adopt` runs on it without `PLACING_UMA_BUFFER` (e.g. re-adoption).
        let mut uma_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut uma_buf,
        )
        .expect("WARP UMA-marked buffer");
        let uma_buf = uma_buf.unwrap();
        let uma_va = uma_buf.GetGPUVirtualAddress();
        assert_ne!(uma_va, 0);
        real::set_test_console_buffer(uma_buf.as_raw() as usize, Some((0x1000_0000, 1024)));
        real::adopt(uma_buf.as_raw(), real::Kind::Resource);
        assert_eq!(real::live_pc_buffer_room(uma_va, 1), None, "UMA-placed console buffer must not register its native PC VA");
        real::set_test_console_buffer(uma_buf.as_raw() as usize, None);
        drop(uma_buf);

        // `PLACING_UMA_BUFFER` guard alone must skip `PC_BUFFER_VAS` registration during adopt.
        let mut placing_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut placing_buf,
        )
        .expect("WARP placing-guard buffer");
        let placing_buf = placing_buf.unwrap();
        let placing_va = placing_buf.GetGPUVirtualAddress();
        assert_ne!(placing_va, 0);
        real::placing_uma_buffer_for_test(|| real::adopt(placing_buf.as_raw(), real::Kind::Resource));
        assert_eq!(
            real::live_pc_buffer_room(placing_va, 1),
            None,
            "PLACING_UMA_BUFFER must keep adopted buffer out of PC_BUFFER_VAS"
        );
        drop(placing_buf);

        // `insert_uma_buffer` alone must evict any prior `PC_BUFFER_VAS` entry for a UMA buffer.
        let mut insert_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut insert_buf,
        )
        .expect("WARP insert_uma_buffer test buffer");
        let insert_buf = insert_buf.unwrap();
        let insert_va = insert_buf.GetGPUVirtualAddress();
        assert_ne!(insert_va, 0);
        real::adopt(insert_buf.as_raw(), real::Kind::Resource);
        assert_eq!(real::live_pc_buffer_room(insert_va, 1024), Some(1024));
        real::insert_uma_buffer(insert_buf.as_raw() as usize, 0x1000_0000, 1024, false);
        assert_eq!(
            real::live_pc_buffer_room(insert_va, 1),
            None,
            "insert_uma_buffer must remove any existing PC_BUFFER_VAS entry"
        );
        real::set_test_console_buffer(insert_buf.as_raw() as usize, None);
        drop(insert_buf);

        // Real `res_release` non-`last` fallback must use the generation ticket: keep a replacement
        // generation when injected before removal, and actually remove the entry when no
        // replacement occurred.
        let stale_release_va = 0x00AC_3000_0000_0000u64;
        assert_eq!(
            real::test_res_release_stale_ticket(stale_release_va, 512),
            (Some(512), None),
            "res_release non-last fallback must preserve replacement generation via ticket"
        );
        let non_last_remove_va = 0x00AC_4000_0000_0000u64;
        assert_eq!(
            real::test_res_release_non_last_removes(non_last_remove_va, 512),
            None,
            "res_release non-last fallback reaching zero with no replacement must remove its entry"
        );
        assert!(
            !real::test_res_release_concurrent_last_leaves_scratch_pending(0x00AC_5000_0000_0000u64, 512),
            "res_release reaching zero in the concurrent last release must clear a retired split scratch"
        );

        // Exercise production `live_pc_buffer_room_in_uma` and `live_pc_buffer_room_in_mirror`
        // fast exits and overlap counts in this isolated child process.
        if let Some(u_global) = crate::gpu::uma::get() {
            let (win0_base, _) = u_global.window(0);
            let in_uma_va = win0_base as u64 + 0x2000;
            // Register an outside-UMA buffer so PC_BUFFER_VA_COUNT > 0 and uma_span_seen is synced.
            let _outside_guard = real::TestPcBufferVaGuard::new(0x00AD_1000_0000_0000, 1024);
            assert_eq!(real::pc_buffer_va_in_uma_count_for_test(), 0, "outside-UMA buffer must leave in-UMA count at 0");
            assert_eq!(real::live_pc_buffer_room_in_uma(in_uma_va, 1), None, "in-UMA fast exit must return None when count is 0");
            {
                let _in_uma_guard = real::TestPcBufferVaGuard::new(in_uma_va, 256);
                assert_eq!(real::pc_buffer_va_in_uma_count_for_test(), 1, "in-UMA PC buffer must increment overlap count");
                assert_eq!(real::live_pc_buffer_room_in_uma(in_uma_va, 256), Some(256));
                assert_eq!(real::live_pc_buffer_room_in_uma(in_uma_va + 64, 512), Some(192));
            }
            assert_eq!(real::pc_buffer_va_in_uma_count_for_test(), 0, "dropping in-UMA buffer must restore overlap count to 0");
            assert_eq!(real::live_pc_buffer_room_in_uma(in_uma_va, 1), None);

            // Mirror overlap fast exit and count: mirror-first order.
            let mirror_va = 0x00AE_2000_0000_0000u64;
            real::note_mirror_va_range(mirror_va, mirror_va + 0x1_0000);
            assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
            assert_eq!(real::live_pc_buffer_room_in_mirror(mirror_va + 0x100, 1), None);
            {
                let _mirror_pc = real::TestPcBufferVaGuard::new(mirror_va + 0x100, 128);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 1);
                assert_eq!(real::live_pc_buffer_room_in_mirror(mirror_va + 0x100, 128), Some(128));
            }
            assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
            assert_eq!(real::live_pc_buffer_room_in_mirror(mirror_va + 0x100, 1), None);

            // Reverse order: PC buffers registered before mirror ranges are noted, partial-overlap
            // merge covering a newly overlapped buffer without double-counting the existing one,
            // post-merge endpoints, bridging two disjoint mirrors, exact half-open boundaries,
            // touching interval coalescing, and in-place replacement.
            let rev_mirror_va = 0x00AE_3000_0000_0000u64;
            {
                let _rev_pc = real::TestPcBufferVaGuard::new(rev_mirror_va + 0x200, 128);
                let _rev_ext = real::TestPcBufferVaGuard::new(rev_mirror_va + 0x1_8000, 128);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
                assert_eq!(real::live_pc_buffer_room_in_mirror(rev_mirror_va + 0x200, 1), None);
                real::note_mirror_va_range(rev_mirror_va, rev_mirror_va + 0x1_0000);
                assert_eq!(
                    real::pc_buffer_va_in_mirror_count_for_test(),
                    1,
                    "noting a mirror after a PC buffer must increment mirror overlap count"
                );
                assert_eq!(real::live_pc_buffer_room_in_mirror(rev_mirror_va + 0x200, 128), Some(128));
                // Extending with partial overlap must count the buffer lying only in the new part
                // while never double-counting the already-counted buffer.
                real::note_mirror_va_range(rev_mirror_va + 0x100, rev_mirror_va + 0x2_0000);
                assert_eq!(
                    real::pc_buffer_va_in_mirror_count_for_test(),
                    2,
                    "merged partial-overlap mirror must count newly covered buffers without double-counting old ones"
                );
                assert_eq!(real::live_pc_buffer_room_in_mirror(rev_mirror_va + 0x1_8000, 128), Some(128));
                real::note_mirror_va_range(rev_mirror_va + 0x200, rev_mirror_va + 0x300);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 2);
            }
            assert_eq!(
                real::pc_buffer_va_in_mirror_count_for_test(),
                0,
                "removing the overlapping PC buffers must return mirror overlap count to 0"
            );
            assert_eq!(real::live_pc_buffer_room_in_mirror(rev_mirror_va + 0x200, 1), None);

            // Post-merge endpoints (`merged_start` and `merged_end` both preserved).
            {
                let _at_start = real::TestPcBufferVaGuard::new(rev_mirror_va, 64);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 1, "merged_start must remain covered");
                let _at_tail = real::TestPcBufferVaGuard::new(rev_mirror_va + 0x1_8000, 64);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 2, "merged_end must remain covered");
            }
            assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);

            // Bridging two separate mirrors into one coalesced interval, plus exact half-open boundaries.
            let bridge_va = 0x00AE_4000_0000_0000u64;
            let before_bridge_ranges = real::pc_buffer_va_mirror_range_count_for_test();
            real::note_mirror_va_range(bridge_va, bridge_va + 0x1_0000);
            real::note_mirror_va_range(bridge_va + 0x3_0000, bridge_va + 0x4_0000);
            assert_eq!(real::pc_buffer_va_mirror_range_count_for_test(), before_bridge_ranges + 2);
            {
                let _gap_pc = real::TestPcBufferVaGuard::new(bridge_va + 0x1_8000, 128);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0, "buffer in gap must not overlap");
                real::note_mirror_va_range(bridge_va + 0x8000, bridge_va + 0x3_8000);
                assert_eq!(
                    real::pc_buffer_va_mirror_range_count_for_test(),
                    before_bridge_ranges + 1,
                    "bridging range must coalesce both mirrors into one interval"
                );
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 1, "bridged gap buffer must now count");
            }
            assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
            {
                let _left = real::TestPcBufferVaGuard::new(bridge_va + 0x100, 64);
                let _mid = real::TestPcBufferVaGuard::new(bridge_va + 0x2_0000, 64);
                let _right = real::TestPcBufferVaGuard::new(bridge_va + 0x3_F000, 64);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 3);
                // Half-open boundary checks: ending exactly at start or starting exactly at end must not overlap.
                let _before_start = real::TestPcBufferVaGuard::new(bridge_va - 0x100, 0x100);
                let _at_end = real::TestPcBufferVaGuard::new(bridge_va + 0x4_0000, 0x100);
                assert_eq!(
                    real::pc_buffer_va_in_mirror_count_for_test(),
                    3,
                    "half-open mirror boundaries must not match adjacent non-overlapping buffers"
                );
            }
            assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);

            // Touching intervals [a, b) + [c, d) then [b, c) must coalesce into a single interval
            // across both splice bounds, while abutting buffers registered before the notes must
            // keep overlap count at 0 through the reverse-order scan; in-place replacement from
            // inside a mirror to outside must decrement the overlap count.
            let touch_va = 0x00AE_5000_0000_0000u64;
            let before_touch_ranges = real::pc_buffer_va_mirror_range_count_for_test();
            {
                let _abut_lo = real::TestPcBufferVaGuard::new(touch_va - 0x100, 0x100);
                let _abut_hi = real::TestPcBufferVaGuard::new(touch_va + 0x3_0000, 0x100);
                real::note_mirror_va_range(touch_va, touch_va + 0x1_0000);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
                real::note_mirror_va_range(touch_va + 0x2_0000, touch_va + 0x3_0000);
                assert_eq!(real::pc_buffer_va_mirror_range_count_for_test(), before_touch_ranges + 2);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
                real::note_mirror_va_range(touch_va + 0x1_0000, touch_va + 0x2_0000);
                assert_eq!(
                    real::pc_buffer_va_mirror_range_count_for_test(),
                    before_touch_ranges + 1,
                    "touching intervals [a, b), [c, d), and [b, c) must coalesce into one across both splice bounds"
                );
                assert_eq!(
                    real::pc_buffer_va_in_mirror_count_for_test(),
                    0,
                    "buffers abutting [a, d) on either side must not match the reverse-order scan"
                );
            }
            {
                let rep = real::TestPcBufferVaGuard::new(touch_va + 0x200, 128);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 1);
                rep.replace(0x00AE_9000_0000_0000, 128);
                assert_eq!(
                    real::pc_buffer_va_in_mirror_count_for_test(),
                    0,
                    "replacing an in-mirror entry with an outside-mirror VA must decrement overlap count"
                );
                rep.replace(touch_va + 0x1_0200, 128);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 1);
                rep.replace(touch_va + 0x400, 128);
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 1);
            }
            assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);

            // Production `mirror_of` path with PC buffer registered before mirror creation.
            {
                use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
                let mirror_len = 0x1_0000usize;
                let cpu_buf = VirtualAlloc(std::ptr::null(), mirror_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
                assert!(!cpu_buf.is_null());
                let pc_va = cpu_buf as u64 + 0x100;
                {
                    let _pc_before_mirror = real::TestPcBufferVaGuard::new(pc_va, 256);
                    assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
                    let mirrored_addr = mirror_of(pc_va, 256, "test mirror_of overlap").expect("mirror_of allocates mirror");
                    assert_ne!(mirrored_addr, 0);
                    assert_eq!(
                        real::pc_buffer_va_in_mirror_count_for_test(),
                        1,
                        "mirror_of must update PC_BUFFER_VA_IN_MIRROR_COUNT for pre-existing overlapping PC buffers"
                    );
                    assert_eq!(real::live_pc_buffer_room_in_mirror(pc_va, 256), Some(256));
                }
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
                assert_eq!(real::live_pc_buffer_room_in_mirror(pc_va, 1), None);
                {
                    let _pc_after_mirror = real::TestPcBufferVaGuard::new(pc_va + 0x400, 128);
                    assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 1);
                    assert_eq!(real::live_pc_buffer_room_in_mirror(pc_va + 0x400, 128), Some(128));
                }
                assert_eq!(real::pc_buffer_va_in_mirror_count_for_test(), 0);
                VirtualFree(cpu_buf.cast(), 0, MEM_RELEASE);
            }
        }

        // Exercise production `u.buffer_size(k)` cap wiring in `pc_va_in_probes`,
        // `resolve_bound_va_in_probes`, and `gpu_va_in_probes` on a view window with cap < WINDOW.
        {
            use crate::gpu::uma::WINDOW;
            std::env::set_var("UCL_VIEW_WINDOW_MB", "256");
            let u_cap = sixteen_windows();
            std::env::remove_var("UCL_VIEW_WINDOW_MB");
            let g_cap = u_cap.view_reserve(512 << 20).expect("512 MiB view reservation");
            let kv = u_cap.window_of(g_cap).unwrap();
            let cap = u_cap.buffer_size(kv);
            assert_eq!(cap, 256 << 20, "UCL_VIEW_WINDOW_MB=256 must set view window buffer_size below WINDOW");
            assert_eq!(u_cap.window(kv).1, WINDOW);
            let w_va = |w: usize| Some(0x7F00_0000_0000 + w as u64 * WINDOW as u64);
            let at_cap = u_cap.window(kv).0 as u64 + cap as u64;
            assert_eq!(
                pc_va_in_probes(&u_cap, at_cap, w_va, |_| None, |_| None),
                0,
                "production pc_va_in_probes must zero live address at u.buffer_size(k)"
            );
            assert_eq!(
                resolve_bound_va_in_probes(&u_cap, at_cap, 0x100, w_va, |_, _| None),
                BoundVa::UnbackedWindow,
                "production resolve_bound_va_in_probes must reject live address at u.buffer_size(k)"
            );
            let expected_cap_clamped = (w_va(kv).unwrap() + (cap - 0x80) as u64, 0x80u32);
            assert_eq!(
                resolve_bound_va_in_probes(&u_cap, at_cap - 0x80, 0x200, w_va, |_, _| None),
                BoundVa::Ready(expected_cap_clamped.0, expected_cap_clamped.1),
                "production resolve_bound_va_in_probes must clamp at u.buffer_size(k)"
            );
            assert_eq!(
                gpu_va_in_probes(&u_cap, at_cap - 0x80, 0x200, "test cap vb", true, w_va, |_, _| None, |_, _| None, |_, _| None, |_| std::ptr::null_mut()),
                expected_cap_clamped,
                "production gpu_va_in_probes must clamp at u.buffer_size(k)"
            );
            assert_eq!(u_cap.view_release(g_cap), Some(512 << 20));
        }

        // Shared buffer imported through OpenSharedHandle on an adopted device must also be
        // adopted and tracked in the live PC buffer VA table until released.
        let mut shared_src: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_SHARED,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut shared_src,
        )
        .expect("WARP shared source buffer");
        let shared_src = shared_src.unwrap();
        let shared_child: ID3D12DeviceChild = shared_src.cast().expect("ID3D12DeviceChild");
        let handle = dev
            .CreateSharedHandle(&shared_child, None, 0x1000_0000 /* GENERIC_ALL */, windows::core::PCWSTR::null())
            .expect("CreateSharedHandle");
        let mut dev2: Option<ID3D12Device> = None;
        D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev2).expect("second WARP device");
        let dev2 = dev2.unwrap();
        real::adopt(dev2.as_raw(), real::Kind::Device);

        // Internal lazy memory-window reserved buffers and sparse internal committed buffers
        // created on an adopted device must stay unadopted and never enter `PC_BUFFER_VAS`.
        let u_win = sixteen_windows();
        let win_k = u_win.committed_window().expect("small committed window");
        let win_res = super::super::super::sparse::create_window_resource_for_test(&dev2, &u_win, win_k)
            .expect("lazy window reserved resource on adopted device");
        let win_va = win_res.GetGPUVirtualAddress();
        assert_ne!(win_va, 0);
        assert!(!real::is_adopted(win_res.as_raw()), "internal window buffer must not be adopted");
        assert_eq!(
            real::live_pc_buffer_room(win_va, 1),
            None,
            "lazy window buffer must not register its native VA in PC_BUFFER_VAS"
        );
        drop(win_res);
        let internal_staging = super::super::super::sparse::create_internal_committed_buffer_for_test(
            &dev2,
            D3D12_HEAP_TYPE_UPLOAD,
            4096,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .expect("internal sparse committed buffer on adopted device");
        let internal_va = internal_staging.GetGPUVirtualAddress();
        assert_ne!(internal_va, 0);
        assert!(!real::is_adopted(internal_staging.as_raw()), "internal sparse buffer must not be adopted");
        assert_eq!(
            real::live_pc_buffer_room(internal_va, 1),
            None,
            "internal sparse committed buffer must not register its native VA in PC_BUFFER_VAS"
        );
        drop(internal_staging);
        super::super::super::sparse::exercise_internal_buffers_on_adopted_device_for_test(&dev2);
        let mut opened: Option<ID3D12Resource> = None;
        let open_res = dev2.OpenSharedHandle(handle, &mut opened);
        let _ = windows::Win32::Foundation::CloseHandle(handle);
        open_res.expect("OpenSharedHandle on adopted device");
        let opened = opened.expect("opened shared buffer");
        let opened_va = opened.GetGPUVirtualAddress();
        assert_ne!(opened_va, 0);
        assert_eq!(real::live_pc_buffer_room(opened_va, 1024), Some(1024));
        assert_eq!(pc_va_of(opened_va + 32), opened_va + 32);
        assert_eq!(
            gpu_va(std::ptr::null_mut(), opened_va + 32, 2048, "test shared vb", true),
            (opened_va + 32, 992)
        );
        drop(opened);
        assert_eq!(real::live_pc_buffer_room(opened_va, 1), None, "released shared buffer is removed");
        assert_eq!(pc_va_of(opened_va), 0);
        drop(shared_src);
    }
}

/// `ia_set_vertex_buffers_x`, `ia_set_index_buffer_x`, and `draw_indexed_x` must zero both
/// `BufferLocation` and `SizeInBytes` when given a freed console address or unbacked VA, while
/// passing live PC buffer ranges through bounded to their remaining size.
#[test]
fn vertex_index_and_draw_indexed_x_bind_zero_location_and_zero_size_for_freed_console_va() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};

    #[repr(C)]
    struct FakeBindList {
        vt: *const usize,
        refs: AtomicUsize,
        vbs: Mutex<Vec<D3D12_VERTEX_BUFFER_VIEW>>,
        ibs: Mutex<Vec<Option<D3D12_INDEX_BUFFER_VIEW>>>,
    }

    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeBindList)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
    }
    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        (*(this as *const FakeBindList)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
    }
    unsafe extern "system" fn fake_set_vbs(this: *mut c_void, _start: u32, n: u32, views: *const D3D12_VERTEX_BUFFER_VIEW) {
        let mut g = (*(this as *const FakeBindList)).vbs.lock().unwrap();
        for k in 0..n as usize {
            g.push(views.add(k).read_unaligned());
        }
    }
    unsafe extern "system" fn fake_set_ib(this: *mut c_void, view: *const D3D12_INDEX_BUFFER_VIEW) {
        (*(this as *const FakeBindList)).ibs.lock().unwrap().push(view.as_ref().copied());
    }
    unsafe extern "system" fn fake_noop_draw(_this: *mut c_void, _ic: u32, _inst: u32, _si: u32, _bv: i32, _sinst: u32) {}
    unsafe extern "system" fn fake_noop_ptr(_this: *mut c_void, _p: *mut c_void) {}
    unsafe extern "system" fn fake_noop_uav(_this: *mut c_void, _slot: u32, _va: u64) {}
    unsafe extern "system" fn fake_set_heaps(_this: *mut c_void, _n: u32, _heaps: *const usize) {}

    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[13] = fake_noop_draw as usize;
    orig_vt[25] = fake_noop_ptr as usize;
    orig_vt[28] = fake_set_heaps as usize;
    orig_vt[30] = fake_noop_ptr as usize;
    orig_vt[42] = fake_noop_uav as usize;
    orig_vt[43] = fake_set_ib as usize;
    orig_vt[44] = fake_set_vbs as usize;

    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakeBindList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        refs: AtomicUsize::new(1),
        vbs: Mutex::new(Vec::new()),
        ibs: Mutex::new(Vec::new()),
    });
    let list_ptr = &*fake as *const FakeBindList as *mut c_void;

    let mut free_dead_va = false;
    let dead_va = if let Some(u) = crate::gpu::uma::get() {
        let (base, len) = u.window(0);
        let tail = base + len - 0x1000;
        if u.window_of(tail).is_some() && !u.is_title_address(tail) {
            tail as u64
        } else {
            // Avoid alloc+free on the process-global UMA (a parallel test could re-allocate the
            // same block); fall back to an unreadable private reservation instead.
            free_dead_va = true;
            let p = unsafe { VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE, PAGE_NOACCESS) } as u64;
            assert_ne!(p, 0);
            p
        }
    } else {
        free_dead_va = true;
        let p = unsafe { VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE, PAGE_NOACCESS) } as u64;
        assert_ne!(p, 0);
        p
    };
    let unbacked_non_uma = unsafe { VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE, PAGE_NOACCESS) } as u64;
    assert_ne!(unbacked_non_uma, 0);

    unsafe {
        // 1. Freed console address & unreadable non-UMA address -> BufferLocation == 0, SizeInBytes == 0.
        let vbs_in = [
            D3D12_VERTEX_BUFFER_VIEW { BufferLocation: dead_va, SizeInBytes: 512, StrideInBytes: 32 },
            D3D12_VERTEX_BUFFER_VIEW { BufferLocation: unbacked_non_uma, SizeInBytes: 256, StrideInBytes: 16 },
        ];
        ia_set_vertex_buffers_x(list_ptr, 0, vbs_in.len() as u32, vbs_in.as_ptr());
        let got_vbs = std::mem::take(&mut *fake.vbs.lock().unwrap());
        assert_eq!(got_vbs.len(), 2);
        assert_eq!((got_vbs[0].BufferLocation, got_vbs[0].SizeInBytes), (0, 0));
        assert_eq!((got_vbs[1].BufferLocation, got_vbs[1].SizeInBytes), (0, 0));

        let ib_in = D3D12_INDEX_BUFFER_VIEW { BufferLocation: dead_va, SizeInBytes: 128, Format: DXGI_FORMAT_R16_UINT };
        ia_set_index_buffer_x(list_ptr, &ib_in);
        let got_ibs = std::mem::take(&mut *fake.ibs.lock().unwrap());
        assert_eq!(got_ibs.len(), 1);
        let ib0 = got_ibs[0].expect("index buffer view");
        assert_eq!((ib0.BufferLocation, ib0.SizeInBytes, ib0.Format), (0, 0, DXGI_FORMAT_R16_UINT));

        super::super::super::bind::reset(list_ptr, 0x7500_0100, 0);
        super::super::super::bind::set_graphics_root_signature(list_ptr, 0x7500_0200 as *mut c_void);
        draw_indexed_x(list_ptr, dead_va, DXGI_FORMAT_R32_UINT, 9, 0);
        let got_draw_ibs = std::mem::take(&mut *fake.ibs.lock().unwrap());
        assert_eq!(got_draw_ibs.len(), 2);
        let draw_ib = got_draw_ibs[0].expect("DrawIndexedX temp IB");
        assert_eq!((draw_ib.BufferLocation, draw_ib.SizeInBytes, draw_ib.Format), (0, 0, DXGI_FORMAT_R32_UINT));

        // 2. When a live PC buffer covers the address, VB/IB pass through bounded to its remaining bytes,
        // and revert to (0, 0) once released.
        let pc_guard = real::TestPcBufferVaGuard::new(unbacked_non_uma, 192);
        let live_vb = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: unbacked_non_uma + 64, SizeInBytes: 512, StrideInBytes: 16 };
        ia_set_vertex_buffers_x(list_ptr, 0, 1, &live_vb);
        let got_live = std::mem::take(&mut *fake.vbs.lock().unwrap());
        assert_eq!((got_live[0].BufferLocation, got_live[0].SizeInBytes), (unbacked_non_uma + 64, 128));
        drop(pc_guard);
        ia_set_vertex_buffers_x(list_ptr, 0, 1, &live_vb);
        let got_after = std::mem::take(&mut *fake.vbs.lock().unwrap());
        assert_eq!((got_after[0].BufferLocation, got_after[0].SizeInBytes), (0, 0));

        VirtualFree(unbacked_non_uma as *mut c_void, 0, MEM_RELEASE);
        if free_dead_va {
            VirtualFree(dead_va as *mut c_void, 0, MEM_RELEASE);
        }
    }

    super::super::super::bind::forget(list_ptr);
    on_release(list_ptr as usize);
}

#[test]
fn ia_set_vertex_buffers_stack_inline_and_heap_fallback_plus_single_lock_ib() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};

    #[repr(C)]
    struct FakeVaList {
        vt: *const usize,
        vbs: Mutex<Vec<(u32, Vec<D3D12_VERTEX_BUFFER_VIEW>)>>,
        ibs: Mutex<Vec<Option<D3D12_INDEX_BUFFER_VIEW>>>,
    }
    unsafe extern "system" fn fake_set_ib(this: *mut c_void, view: *const D3D12_INDEX_BUFFER_VIEW) {
        (*(this as *const FakeVaList)).ibs.lock().unwrap().push(view.as_ref().copied());
    }
    unsafe extern "system" fn fake_set_vbs(
        this: *mut c_void,
        start: u32,
        n: u32,
        views: *const D3D12_VERTEX_BUFFER_VIEW,
    ) {
        let slice = if views.is_null() || n == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(views, n as usize).to_vec()
        };
        (*(this as *const FakeVaList)).vbs.lock().unwrap().push((start, slice));
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_IA_SET_INDEX_BUFFER] = fake_set_ib as usize;
    orig_vt[PC_IA_SET_VERTEX_BUFFERS] = fake_set_vbs as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakeVaList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        vbs: Mutex::new(Vec::new()),
        ibs: Mutex::new(Vec::new()),
    });
    let list_ptr = &*fake as *const FakeVaList as *mut c_void;
    let list_key = list_ptr as usize;

    let base = unsafe { VirtualAlloc(std::ptr::null(), 0x4_0000, MEM_RESERVE, PAGE_NOACCESS) } as u64;
    assert_ne!(base, 0);
    let _pc_guard = real::TestPcBufferVaGuard::new(base, 0x4_0000);

    unsafe {
        on_create(list_ptr, 0x7700, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

        // 1. Inline stack fast path (n = 16 == INLINE_VB_CALL).
        let stack_vbs: [D3D12_VERTEX_BUFFER_VIEW; 16] = std::array::from_fn(|i| D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: base + (i as u64) * 256,
            SizeInBytes: 128,
            StrideInBytes: 16 + i as u32,
        });
        ia_set_vertex_buffers_x(list_ptr, 0, 16, stack_vbs.as_ptr());
        {
            let calls = std::mem::take(&mut *fake.vbs.lock().unwrap());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, 0);
            assert_eq!(calls[0].1.len(), 16);
            for i in 0..16 {
                assert_eq!(calls[0].1[i].BufferLocation, base + (i as u64) * 256);
                assert_eq!(calls[0].1[i].StrideInBytes, 16 + i as u32);
            }
        }
        LISTS.with_if_present(list_key, |s| {
            for i in 0..16u32 {
                let v = s.bindings.vertex_buffers.get_view(i).expect("slot populated");
                assert_eq!(v.BufferLocation, base + (i as u64) * 256);
                assert_eq!(s.bindings.vertex_buffers.get_title(i).unwrap().0, base + (i as u64) * 256);
            }
            assert!(s.bindings.vertex_buffers.get_view(16).is_none());
        })
        .unwrap();

        // 2. Heap fallback path (n = 20 > 16, starting at slot 4 -> slots 4..24).
        let heap_vbs: Vec<D3D12_VERTEX_BUFFER_VIEW> = (0..20usize)
            .map(|i| D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: base + 0x1_0000 + (i as u64) * 512,
                SizeInBytes: 256,
                StrideInBytes: 32 + i as u32,
            })
            .collect();
        ia_set_vertex_buffers_x(list_ptr, 4, 20, heap_vbs.as_ptr());
        {
            let calls = std::mem::take(&mut *fake.vbs.lock().unwrap());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, 4);
            assert_eq!(calls[0].1.len(), 20);
            for i in 0..20 {
                assert_eq!(calls[0].1[i].BufferLocation, base + 0x1_0000 + (i as u64) * 512);
                assert_eq!(calls[0].1[i].StrideInBytes, 32 + i as u32);
            }
        }
        LISTS.with_if_present(list_key, |s| {
            // Slots 0..4 retained from call 1; slots 4..24 updated by call 2; slots 24..32 empty.
            assert_eq!(s.bindings.vertex_buffers.get_view(3).unwrap().BufferLocation, base + 3 * 256);
            assert_eq!(s.bindings.vertex_buffers.get_view(4).unwrap().BufferLocation, base + 0x1_0000);
            assert_eq!(s.bindings.vertex_buffers.get_view(23).unwrap().BufferLocation, base + 0x1_0000 + 19 * 512);
            assert!(s.bindings.vertex_buffers.get_view(24).is_none());
        })
        .unwrap();

        // 3. Single-lock IASetIndexBuffer updates both `index_buffer` and `bindings.index_title`,
        //    and NULL clears both.
        let ib = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: base + 0x2_0000,
            SizeInBytes: 512,
            Format: DXGI_FORMAT_R32_UINT,
        };
        ia_set_index_buffer_x(list_ptr, &ib);
        let (ib_set, title_set) = LISTS
            .with_if_present(list_key, |s| (s.index_buffer, s.bindings.index_title))
            .unwrap();
        assert_eq!(ib_set.unwrap().BufferLocation, base + 0x2_0000);
        assert_eq!(title_set, Some((base + 0x2_0000, 512, DXGI_FORMAT_R32_UINT.0)));
        ia_set_index_buffer_x(list_ptr, std::ptr::null());
        let (ib_cleared, title_cleared) = LISTS
            .with_if_present(list_key, |s| (s.index_buffer, s.bindings.index_title))
            .unwrap();
        assert!(ib_cleared.is_none());
        assert!(title_cleared.is_none());
        let ibs = std::mem::take(&mut *fake.ibs.lock().unwrap());
        assert_eq!(ibs.len(), 2);
        assert_eq!(ibs[0].unwrap().BufferLocation, base + 0x2_0000);
        assert!(ibs[1].is_none());

        on_release(list_key);
        drop(_pc_guard);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}
