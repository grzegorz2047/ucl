use super::*;

// Exercise the console entry point through a fake PC list, without a device or title data.
fn captured_resource_barriers(input: &[[u32; 8]]) -> Vec<[u32; 8]> {
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        sent: Mutex<Vec<[u32; 8]>>,
    }
    unsafe extern "system" fn get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    }
    unsafe extern "system" fn barrier(this: *mut c_void, n: u32, b: *const [u32; 8]) {
        assert_eq!(
            (b as usize) % std::mem::align_of::<D3D12_RESOURCE_BARRIER>(),
            0,
            "PC ResourceBarrier input pointer must be 8-byte aligned",
        );
        let list = &*(this as *const FakeList);
        list.sent.lock().unwrap().extend_from_slice(std::slice::from_raw_parts(b, n as usize));
    }
    let mut orig_vt = [0usize; 64];
    orig_vt[PC_GET_TYPE] = get_type as usize;
    orig_vt[PC_RESOURCE_BARRIER] = barrier as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    // The CPU fixtures use a stable word value as their resource identity. Give it a
    // real object-shaped backing while the hook runs, including an active capture's GetDesc.
    unsafe extern "system" fn get_desc(_: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 64, Height: 1, DepthOrArraySize: 1,
            MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        });
        out
    }
    let mut resource_vt = [0usize; 16];
    resource_vt[10] = get_desc as usize;
    let resource = resource_vt.as_ptr();
    let resource_words = [(&resource as *const _ as usize) as u32, ((&resource as *const _ as usize) as u64 >> 32) as u32];
    let replace_resource = |barriers: &mut [[u32; 8]], from: [u32; 2], to: [u32; 2]| {
        for b in barriers {
            let end = match b[0] { 0 | 2 => 4, 1 => 6, _ => 2 };
            for words in b[2..end].chunks_exact_mut(2) {
                if words == from { words.copy_from_slice(&to); }
            }
        }
    };
    let mut input = input.to_vec();
    replace_resource(&mut input, [0x1234, 0], resource_words);
    let mut list = FakeList { vt: unsafe { ext_vt.as_ptr().add(1) }, sent: Mutex::new(Vec::new()) };
    let list_ptr = &mut list as *mut FakeList as *mut c_void;
    unsafe { resource_barrier_x(list_ptr, input.len() as u32, input.as_ptr()) };
    super::super::super::bind::forget(list_ptr);
    let mut sent = list.sent.into_inner().unwrap();
    replace_resource(&mut sent, resource_words, [0x1234, 0]);
    sent
}

#[test]
fn resource_barrier_console_flags_keep_transition_and_split_bits() {
    for extra in [0, 4, 0x0001_0000, 0x8000_0000, 0x8000_0004] {
        for split in [0, 1, 2] {
            // COPY_DEST -> COPY_SOURCE does not need a resource description lookup.
            let input = [0, extra | split, 0x1234, 0, 7, 0x400, 0x800, 0];
            let mut expected = input;
            expected[1] = split;
            assert_eq!(captured_resource_barriers(&[input]), vec![expected], "extra={extra:#x}, split={split}");
        }
    }
}

#[test]
fn resource_barrier_console_flags_keep_uav_ordering_and_aliasing() {
    let transition = [0, 4, 0x1234, 0, u32::MAX, 8, 0x400, 0];
    let mut expected = transition;
    expected[1] = 0;
    let uav = [2, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(captured_resource_barriers(&[transition]), vec![expected, uav]);
    // Explicit UAV barriers still cover all aliases, and duplicate UAV barriers collapse.
    assert_eq!(captured_resource_barriers(&[[2, 4, 0x1234, 0, 0, 0, 0, 0], uav]), vec![uav]);
    assert_eq!(captured_resource_barriers(&[[1, 4, 0, 0, 0, 0, 0, 0]]), vec![[1, 0, 0, 0, 0, 0, 0, 0]]);
}

#[test]
fn resource_barrier_console_flags_leave_existing_filters_in_place() {
    assert!(captured_resource_barriers(&[]).is_empty());
    assert!(captured_resource_barriers(&[[3, 4, 0, 0, 0, 0, 0, 0]]).is_empty());
    // Removing console-only state bits can still leave a transition with no work to do.
    assert!(captured_resource_barriers(&[[0, 4, 0x1234, 0, 0, 0x8000_0400, 0x400, 0]]).is_empty());
    let input = [0, 4, 0x1234, 0, 0, 0x8000_0400, 0x800, 0];
    assert_eq!(captured_resource_barriers(&[input]), vec![[0, 0, 0x1234, 0, 0, 0x400, 0x800, 0]]);
}

#[test]
fn inline_barriers_stays_on_stack_up_to_limit_and_spills_cleanly_to_heap() {
    let make = |k: u32| [0, 0, 0x1234, 0, k, 0x400, 0x800, 0];

    // 1. Capacity <= INLINE_BARRIERS starts inline and stays inline through exactly INLINE_BARRIERS items.
    let mut buf = InlineBarriers::with_capacity(INLINE_BARRIERS);
    assert!(buf.is_inline());
    assert!(buf.is_empty());
    for k in 0..INLINE_BARRIERS as u32 {
        buf.push(make(k));
        assert!(buf.is_inline(), "count == {} must remain inline", k + 1);
    }
    assert_eq!(buf.len(), INLINE_BARRIERS);
    let expected_inline: Vec<[u32; 8]> = (0..INLINE_BARRIERS as u32).map(make).collect();
    assert_eq!(buf.as_slice(), expected_inline.as_slice());

    // Mutating in place on the inline variant works cleanly.
    buf.as_mut_slice()[0][1] = 2;
    assert_eq!(buf[0][1], 2);
    buf.as_mut_slice()[0][1] = 0;

    // 2. Pushing item INLINE_BARRIERS + 1 spills transparently to Heap preserving every element.
    buf.push(make(INLINE_BARRIERS as u32));
    assert!(!buf.is_inline(), "count > {INLINE_BARRIERS} must overflow to heap");
    assert_eq!(buf.len(), INLINE_BARRIERS + 1);
    let expected_spilled: Vec<[u32; 8]> = (0..=INLINE_BARRIERS as u32).map(make).collect();
    assert_eq!(buf.as_slice(), expected_spilled.as_slice());
    assert_eq!(buf.into_vec(), expected_spilled);

    // 3. Capacity > INLINE_BARRIERS starts directly on Heap.
    let mut pre_heap = InlineBarriers::with_capacity(INLINE_BARRIERS + 1);
    assert!(!pre_heap.is_inline());
    pre_heap.push(make(42));
    assert_eq!(pre_heap.as_slice(), &[make(42)]);

    // 4. End-to-end resource_barrier_x across exact inline (8) and overflow (9, and 8 + trailing UAV) boundaries.
    let batch_8: Vec<[u32; 8]> = (0..INLINE_BARRIERS as u32).map(make).collect();
    assert_eq!(captured_resource_barriers(&batch_8), batch_8);

    let batch_9: Vec<[u32; 8]> = (0..=INLINE_BARRIERS as u32).map(make).collect();
    assert_eq!(captured_resource_barriers(&batch_9), batch_9);

    let mut batch_8_with_uav = batch_8.clone();
    batch_8_with_uav[INLINE_BARRIERS - 1][5] = 8; // UNORDERED_ACCESS -> COPY_SOURCE appends 9th UAV(NULL)
    let mut expected_8_with_uav = batch_8_with_uav.clone();
    expected_8_with_uav.push([2, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(captured_resource_barriers(&batch_8_with_uav), expected_8_with_uav);
}

#[test]
fn inline_barriers_guarantees_8_byte_alignment_for_inline_and_heap() {
    assert!(std::mem::align_of::<AlignedBarrier>() >= 8);
    assert!(std::mem::align_of::<InlineBarriers>() >= 8);
    assert_eq!(
        std::mem::size_of::<AlignedBarrier>(),
        std::mem::size_of::<D3D12_RESOURCE_BARRIER>(),
    );

    // Embed after a 1-byte field to ensure the compiler cannot place the inline array at a
    // 4-byte-only offset even when adjacent to unaligned stack fields.
    struct PadProbe {
        _pad: u8,
        buf: InlineBarriers,
    }
    let make = |k: u32| [0, 0, 0x1234, 0, k, 0x400, 0x800, 0];

    let mut probe = PadProbe { _pad: 0xAA, buf: InlineBarriers::with_capacity(INLINE_BARRIERS) };
    let _ = probe._pad;
    assert!(probe.buf.is_inline());
    assert_eq!((probe.buf.as_slice().as_ptr() as usize) % 8, 0, "empty Inline must be 8-byte aligned");
    assert_eq!((probe.buf.as_ptr() as usize) % 8, 0);

    for k in 0..INLINE_BARRIERS as u32 {
        probe.buf.push(make(k));
        assert!(probe.buf.is_inline());
        assert_eq!(
            (probe.buf.as_slice().as_ptr() as usize) % 8,
            0,
            "populated Inline (len={}) must be 8-byte aligned",
            k + 1
        );
    }

    // Overflowing from Inline to Heap must preserve 8-byte alignment.
    probe.buf.push(make(INLINE_BARRIERS as u32));
    assert!(!probe.buf.is_inline());
    assert_eq!((probe.buf.as_slice().as_ptr() as usize) % 8, 0, "spilled Heap must be 8-byte aligned");
    assert_eq!((probe.buf.as_ptr() as usize) % 8, 0);

    // Pre-allocated Heap (both empty and populated) must also be 8-byte aligned.
    let mut pre_heap = InlineBarriers::with_capacity(INLINE_BARRIERS + 4);
    assert!(!pre_heap.is_inline());
    assert_eq!((pre_heap.as_slice().as_ptr() as usize) % 8, 0, "empty Heap must be 8-byte aligned");
    pre_heap.push(make(99));
    assert_eq!((pre_heap.as_slice().as_ptr() as usize) % 8, 0, "populated Heap must be 8-byte aligned");

    // Round-tripping through from_vec preserves 8-byte alignment for both inline and heap sizes.
    let small = InlineBarriers::from_vec(vec![make(1), make(2)]);
    assert!(small.is_inline());
    assert_eq!((small.as_slice().as_ptr() as usize) % 8, 0);
    let large = InlineBarriers::from_vec((0..=INLINE_BARRIERS as u32).map(make).collect());
    assert!(!large.is_inline());
    assert_eq!((large.as_slice().as_ptr() as usize) % 8, 0);
}

#[test]
fn gpu_resource_barrier_console_hint_preserves_texture_copy() {
    check_barrier_texture_copy(false);
}

#[test]
fn gpu_discard_zero_overwrites_entire_previous_color() {
    check_barrier_texture_copy(true);
}

fn check_barrier_texture_copy(zero: bool) {
    use crate::gpu::{fence, recomp::runner};

    let dev = match runner::device() {
        Ok(dev) => dev,
        Err(e) => {
            eprintln!("barrier test device unavailable: {e}");
            runner::skip_test("no GPU");
            return;
        }
    };
    println!("barrier texture-copy adapter: {}", runner::adapter().unwrap_or_default());
    unsafe {
        // One ordinary transition, the console hint, and the hint on a split pair.
        // No command uses the texture between the two halves of the split transition.
        for flags in [&[0u32][..], &[0x0001_0000][..], &[0x0001_0001, 0x0001_0002][..]] {
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 4, Height: 4, DepthOrArraySize: 1, MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
            };
            let mut texture: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut texture).unwrap();
            let texture = texture.unwrap();
            let rtv: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() }).unwrap();
            let handle = rtv.GetCPUDescriptorHandleForHeapStart();
            dev.CreateRenderTargetView(&texture, None, handle);
            // A native discard makes no promise about the bytes. A full overwrite
            // afterwards must be visible. The control never discards the resource.
            if zero {
                list.DiscardResource(&texture, None);
            }
            list.ClearRenderTargetView(handle, &[0.0, 1.0, 0.0, 1.0], None);
            if zero {
                assert!(barriers_and_copies::discard_color_supported(&desc));
                assert!(!barriers_and_copies::discard_color_supported(&D3D12_RESOURCE_DESC { MipLevels: 2, ..desc }));
                assert!(!barriers_and_copies::discard_color_supported(&D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..desc }));
                assert!(!barriers_and_copies::discard_color_supported(&D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_D32_FLOAT, ..desc }));
                assert!(barriers_and_copies::zero_discard_rt(&texture, |h| list.ClearRenderTargetView(h, &[0.0; 4], None)));
                if flags.len() == 2 {
                    let rect = windows::Win32::Foundation::RECT { left: 0, top: 0, right: 2, bottom: 4 };
                    list.ClearRenderTargetView(handle, &[1.0, 0.0, 0.0, 1.0], Some(&[rect]));
                }
            }

            let raw = texture.as_raw() as usize as u64;
            let input: Vec<[u32; 8]> = flags.iter().map(|&f| [0, f, raw as u32, (raw >> 32) as u32, u32::MAX, 4, 0x800, 0]).collect();
            let mut expected = input.clone();
            for b in &mut expected { b[1] &= 3; }
            let translated = captured_resource_barriers(&input);
            // Fail the original-runtime control before submitting a missing transition.
            assert_eq!(translated, expected, "console hint must retain the complete native transition: {flags:x?}");
            let native: Vec<D3D12_RESOURCE_BARRIER> = translated.iter().map(|b| std::mem::transmute_copy(b)).collect();
            list.ResourceBarrier(&native);

            let readback_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 4 * 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
            };
            let mut readback: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &readback_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback).unwrap();
            let readback = readback.unwrap();
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: desc.Format, Width: 4, Height: 4, Depth: 1, RowPitch: 256 }
                } },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: transmute_copy(&texture), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let complete = queue.Signal(&done, 1).map_err(|e| format!("Signal: {e}"))
                .and_then(|_| fence::wait(&done, 1, &dev, None, 2000).map_err(|e| e.to_string()));
            if let Err(e) = complete {
                // A timed-out copy may still own these objects. Retain this tiny batch until
                // the test process exits rather than releasing memory the GPU could use.
                std::mem::forget((queue, alloc, list, done, texture, rtv, readback));
                panic!("bounded barrier texture copy did not complete: {e}");
            }
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            let pixels: Vec<[u8; 4]> = (0..4).flat_map(|y| (0..4).map(move |x| (ptr as *const u8).add(y * 256 + x * 4).cast::<[u8; 4]>().read_unaligned())).collect();
            readback.Unmap(0, None);
            let pixel = if zero { [0; 4] } else { [0, 255, 0, 255] };
            let mut expected = vec![pixel; 16];
            if zero && flags.len() == 2 {
                for row in expected.chunks_exact_mut(4) { row[..2].fill([255, 0, 0, 255]); }
            }
            assert_eq!(pixels, expected, "texture copy after flags {flags:x?}");
        }
    }
}

/// Heap-backed fake PC command list for testing per-list dirty-UAV tracking and clean-list
/// `UAV(NULL)` elision across `#146`, `#26`, copies, clears, bundles, and resets.
struct DirtyUavFakeList {
    _orig_vt: Box<[usize; 64]>,
    _ext_vt: Box<[usize; 65]>,
    obj: Box<DirtyUavFakeObj>,
}

#[repr(C)]
struct DirtyUavFakeObj {
    #[allow(dead_code)] // read through the COM pointer
    vt: *const usize,
    sent: Mutex<Vec<[u32; 8]>>,
}

impl DirtyUavFakeList {
    fn new() -> Self {
        unsafe extern "system" fn get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        }
        unsafe extern "system" fn barrier(this: *mut c_void, n: u32, b: *const [u32; 8]) {
            let list = &*(this as *const DirtyUavFakeObj);
            list.sent.lock().unwrap().extend_from_slice(std::slice::from_raw_parts(b, n as usize));
        }
        unsafe extern "system" fn noop_copy(_: *mut c_void, _: usize, _: u64, _: usize, _: u64, _: u64) {}
        unsafe extern "system" fn noop_clear_uav(
            _: *mut c_void, _: u64, _: u64, _: usize, _: *const c_void, _: u32, _: *const windows::Win32::Foundation::RECT,
        ) {}
        unsafe extern "system" fn noop_reset_ok(_: *mut c_void, _: usize, _: usize) -> i32 {
            0
        }
        const TEST_PC_CLEAR_UAV_UINT: usize = 49;

        let mut orig_vt = Box::new([0usize; 64]);
        orig_vt[PC_GET_TYPE] = get_type as usize;
        orig_vt[PC_RESET] = noop_reset_ok as usize;
        orig_vt[PC_RESOURCE_BARRIER] = barrier as usize;
        orig_vt[PC_COPY_BUFFER_REGION] = noop_copy as usize;
        orig_vt[TEST_PC_CLEAR_UAV_UINT] = noop_clear_uav as usize;

        let mut ext_vt = Box::new([0usize; 65]);
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt[..]);

        let obj = Box::new(DirtyUavFakeObj {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            sent: Mutex::new(Vec::new()),
        });
        let ptr = &*obj as *const DirtyUavFakeObj as *mut c_void;
        super::super::super::bind::forget(ptr);
        Self { _orig_vt: orig_vt, _ext_vt: ext_vt, obj }
    }

    fn ptr(&self) -> *mut c_void {
        &*self.obj as *const DirtyUavFakeObj as *mut c_void
    }

    fn take_sent(&self) -> Vec<[u32; 8]> {
        std::mem::take(&mut *self.obj.sent.lock().unwrap())
    }
}

impl Drop for DirtyUavFakeList {
    fn drop(&mut self) {
        super::super::super::bind::forget(self.ptr());
    }
}

fn make_fake_resource(is_uav_texture: bool) -> (Box<[usize; 16]>, Box<*const usize>) {
    unsafe extern "system" fn get_buf_desc(_: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        });
        out
    }
    unsafe extern "system" fn get_uav_tex_desc(_: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        });
        out
    }
    let mut vt = Box::new([0usize; 16]);
    vt[10] = if is_uav_texture { get_uav_tex_desc as usize } else { get_buf_desc as usize };
    let obj = Box::new(vt.as_ptr());
    (vt, obj)
}

#[test]
fn clean_uav_barrier_elision_respects_initial_dirty_repeat_and_gpu_work() {
    use super::super::super::barrier_stats::{
        ScopedBarriersMode, set_elide_clean_uav_barriers_for_test, set_scoped_barriers_mode_for_test,
        uav_null_elided_clean_total,
    };
    use super::super::super::bind::{is_uav_dirty, mark_uav_dirty, reset as bind_reset};

    let _elide = set_elide_clean_uav_barriers_for_test(true);
    let _scoped = set_scoped_barriers_mode_for_test(ScopedBarriersMode::Off);
    let list = DirtyUavFakeList::new();
    let ptr = list.ptr();
    let (_buf_vt, buf_obj) = make_fake_resource(false);
    let buf_raw = &*buf_obj as *const *const usize as usize;
    let buf_lo = buf_raw as u32;
    let buf_hi = (buf_raw as u64 >> 32) as u32;
    let uav_null = [2, 0, 0, 0, 0, 0, 0, 0];

    unsafe {
        // 1. Fresh list starts dirty (fail-closed) so the first UAV(NULL) is NEVER elided
        //    (it may synchronize against a previous command list on the same queue).
        assert!(is_uav_dirty(ptr));
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null]);
        assert!(!is_uav_dirty(ptr));

        // 2. Back-to-back #146 UAV(NULL) on a clean list is elided and counted in telemetry.
        let elided_before = uav_null_elided_clean_total();
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert!(list.take_sent().is_empty(), "repeat #146 on clean list must be elided");
        assert!(uav_null_elided_clean_total() > elided_before);
        assert!(!is_uav_dirty(ptr));

        // 3. Back-to-back #26 UAV(NULL) on a clean list is also elided.
        let elided_before = uav_null_elided_clean_total();
        resource_barrier_x(ptr, 1, &uav_null);
        assert!(list.take_sent().is_empty(), "repeat #26 UAV(NULL) on clean list must be elided");
        assert!(uav_null_elided_clean_total() > elided_before);

        // 4. Pure non-UAV transition still emits and keeps the list clean.
        let copy_tr = [0, 0, buf_lo, buf_hi, u32::MAX, 0x400, 0x800, 0];
        resource_barrier_x(ptr, 1, &copy_tr);
        assert_eq!(list.take_sent(), vec![copy_tr]);
        assert!(!is_uav_dirty(ptr));
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert!(list.take_sent().is_empty(), "pure transition must not re-dirty UAV state");

        // 5. UAV-touching transition on a clean list emits ONLY the transition (no redundant UAV(NULL)).
        let uav_tr = [0, 0, buf_lo, buf_hi, u32::MAX, 8, 0x400, 0];
        resource_barrier_x(ptr, 1, &uav_tr);
        assert_eq!(list.take_sent(), vec![uav_tr]);
        assert!(!is_uav_dirty(ptr));

        // 6. Dispatch / Draw / ExecuteIndirect (`mark_uav_dirty`) re-dirties the list.
        mark_uav_dirty(ptr);
        assert!(is_uav_dirty(ptr));
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null]);
        assert!(!is_uav_dirty(ptr));

        // 7. ClearUnorderedAccessViewUint re-dirties the list.
        let zero = [0u32; 4];
        clear_uav_uint_x(ptr, 0x1000, 0x2000, buf_raw, zero.as_ptr(), 0, std::ptr::null());
        assert!(is_uav_dirty(ptr));
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null]);
        assert!(!is_uav_dirty(ptr));

        // 8. CopyBufferRegion re-dirties the list.
        copy_buffer_region_x(ptr, buf_raw, 0, buf_raw, 0, 16);
        assert!(is_uav_dirty(ptr));
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null]);
        assert!(!is_uav_dirty(ptr));

        // 9. ExecuteBundle re-dirties the list.
        on_execute_bundle(ptr as usize, 0);
        assert!(is_uav_dirty(ptr));
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null]);
        assert!(!is_uav_dirty(ptr));

        // 10. Reset (`on_pc_reset` and `bind::reset`) restores dirty=true so next list's first UAV(NULL) emits.
        on_pc_reset(ptr, 0);
        assert!(is_uav_dirty(ptr));
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null]);
        assert!(!is_uav_dirty(ptr));

        bind_reset(ptr, 0, 0);
        assert!(is_uav_dirty(ptr));
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null]);
    }
}

#[test]
fn scoped_uav_barrier_keeps_list_dirty_for_subsequent_global_uav() {
    use super::super::super::barrier_stats::{
        ScopedBarriersMode, set_elide_clean_uav_barriers_for_test, set_scoped_barriers_mode_for_test,
    };
    use super::super::super::bind::is_uav_dirty;

    let _elide = set_elide_clean_uav_barriers_for_test(true);
    let _scoped = set_scoped_barriers_mode_for_test(ScopedBarriersMode::Full);
    let list = DirtyUavFakeList::new();
    let ptr = list.ptr();
    let (_tex_vt, tex_obj) = make_fake_resource(true);
    let tex_raw = &*tex_obj as *const *const usize as usize;
    let scoped_uav = [2, 0, tex_raw as u32, (tex_raw as u64 >> 32) as u32, 0, 0, 0, 0];
    let global_uav = [2, 0, 0, 0, 0, 0, 0, 0];

    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        // Without positive `PAGES` ownership, an unknown texture pointer MUST fail closed to global UAV(NULL).
        assert!(is_uav_dirty(ptr));
        resource_barrier_x(ptr, 1, &scoped_uav);
        assert_eq!(
            list.take_sent(),
            vec![global_uav],
            "untracked texture outside PAGES must fail closed to global UAV(NULL) under Full mode"
        );
        assert!(!is_uav_dirty(ptr));

        // Re-dirty list and register `tex_raw` as a positively proven exclusive `PAGES` texture.
        super::super::super::bind::mark_uav_dirty(ptr);
        let _page_guard = super::super::super::vram::register_test_page_target_for_unaliased(
            tex_raw,
            0x7E57_4000_0000,
            1,
        );
        assert!(is_uav_dirty(ptr));
        resource_barrier_x(ptr, 1, &scoped_uav);
        assert_eq!(
            list.take_sent(),
            vec![scoped_uav],
            "unaliased ALLOW_UNORDERED_ACCESS texture in PAGES must emit scoped UAV(Some(r)) under Full mode"
        );
        assert!(
            is_uav_dirty(ptr),
            "scoped UAV(Some(r)) must NOT clear uav_dirty for other resources"
        );

        // Subsequent global UAV(NULL) must NOT be erroneously skipped.
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![global_uav]);
        assert!(!is_uav_dirty(ptr));
    }
}

#[test]
fn elide_clean_uav_barriers_zero_disables_repeat_elision() {
    use super::super::super::barrier_stats::{
        ScopedBarriersMode, set_elide_clean_uav_barriers_for_test, set_scoped_barriers_mode_for_test,
    };

    let _elide = set_elide_clean_uav_barriers_for_test(false);
    let _scoped = set_scoped_barriers_mode_for_test(ScopedBarriersMode::Off);
    let list = DirtyUavFakeList::new();
    let ptr = list.ptr();
    let uav_null = [2, 0, 0, 0, 0, 0, 0, 0];

    unsafe {
        uav_barrier_x(ptr, 0, std::ptr::null());
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null, uav_null]);
    }
}

#[test]
fn reset_reserved_segment_restores_uav_dirty() {
    use super::super::super::barrier_stats::{
        ScopedBarriersMode, set_elide_clean_uav_barriers_for_test, set_scoped_barriers_mode_for_test,
    };
    use super::super::super::bind::is_uav_dirty;

    let _elide = set_elide_clean_uav_barriers_for_test(true);
    let _scoped = set_scoped_barriers_mode_for_test(ScopedBarriersMode::Off);
    let list = DirtyUavFakeList::new();
    let ptr = list.ptr();
    let uav_null = [2, 0, 0, 0, 0, 0, 0, 0];

    unsafe {
        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null]);
        assert!(!is_uav_dirty(ptr));

        assert!(reset_reserved_segment(ptr, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, 0));
        assert!(is_uav_dirty(ptr), "reserved-segment PC Reset must restore uav_dirty=true");

        uav_barrier_x(ptr, 0, std::ptr::null());
        assert_eq!(list.take_sent(), vec![uav_null], "first UAV(NULL) after segment reset must emit");
    }
}

#[test]
fn full_and_elide_only_clean_list_global_plus_uav_transition_counts_elided_once() {
    use super::super::super::barrier_stats::{
        ScopedBarriersMode, set_elide_clean_uav_barriers_for_test, set_scoped_barriers_mode_for_test,
        uav_null_elided_clean_thread_total,
    };
    use super::super::super::bind::is_uav_dirty;

    let _elide = set_elide_clean_uav_barriers_for_test(true);
    let (_tex_vt, tex_obj) = make_fake_resource(true);
    let tex_raw = &*tex_obj as *const *const usize as usize;
    let tex_lo = tex_raw as u32;
    let tex_hi = (tex_raw as u64 >> 32) as u32;
    let uav_null = [2, 0, 0, 0, 0, 0, 0, 0];
    let expected_tex_tr = [0, 0, tex_lo, tex_hi, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 8, 0xC0, 0];

    let global_barrier = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(0x100),
        SyncAfter: D3D12_BARRIER_SYNC(0x100),
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    };
    let tex_barrier = unsafe {
        D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS(0x80),
            LayoutBefore: D3D12_BARRIER_LAYOUT(3), // UNORDERED_ACCESS
            LayoutAfter: D3D12_BARRIER_LAYOUT(6),  // SHADER_RESOURCE
            pResource: ManuallyDrop::new(Some(ID3D12Resource::from_raw(tex_raw as *mut c_void))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        }
    };
    let groups_both = [
        D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global_barrier },
        },
        D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tex_barrier },
        },
    ];
    let group_global_only = [groups_both[0]];

    for mode in [ScopedBarriersMode::ElideOnly, ScopedBarriersMode::Full] {
        let _scoped = set_scoped_barriers_mode_for_test(mode);
        let list = DirtyUavFakeList::new();
        let ptr = list.ptr();
        super::super::super::barrier_groups::forget(tex_raw);

        unsafe {
            // Prime list to clean state with an initial global UAV(NULL).
            uav_barrier_x(ptr, 0, std::ptr::null());
            assert_eq!(list.take_sent(), vec![uav_null]);
            assert!(!is_uav_dirty(ptr));

            // Global + UAV->SRV texture transition on a clean list must emit ONLY the texture
            // transition and count `elided_clean` exactly once (never double-counted).
            let before = uav_null_elided_clean_thread_total();
            uav_barrier_x(ptr, groups_both.len() as u32, groups_both.as_ptr() as *const c_void);
            assert_eq!(
                list.take_sent(),
                vec![expected_tex_tr],
                "mode={mode:?}: clean list must elide global UAV(NULL) and keep texture transition"
            );
            assert_eq!(
                uav_null_elided_clean_thread_total() - before,
                1,
                "mode={mode:?}: elided_clean must be incremented exactly once"
            );
            assert!(!is_uav_dirty(ptr));

            // Global-only #146 on a clean list emits nothing and counts `elided_clean` once.
            let before_only = uav_null_elided_clean_thread_total();
            uav_barrier_x(ptr, group_global_only.len() as u32, group_global_only.as_ptr() as *const c_void);
            assert!(list.take_sent().is_empty(), "mode={mode:?}: global-only #146 on clean list must emit nothing");
            assert_eq!(
                uav_null_elided_clean_thread_total() - before_only,
                1,
                "mode={mode:?}: global-only elision must increment elided_clean once"
            );
        }
    }

    super::super::super::barrier_groups::forget(tex_raw);
}

#[test]
fn scoped_full_slot146_undefined_with_missing_or_matching_last_never_emits_zero_barriers() {
    use super::super::super::barrier_stats::{
        ScopedBarriersMode, set_elide_clean_uav_barriers_for_test, set_scoped_barriers_mode_for_test,
    };
    use super::super::super::bind::mark_uav_dirty;

    let _elide = set_elide_clean_uav_barriers_for_test(true);
    let _scoped = set_scoped_barriers_mode_for_test(ScopedBarriersMode::Full);
    let list = DirtyUavFakeList::new();
    let ptr = list.ptr();
    let (_tex_vt, tex_obj) = make_fake_resource(true);
    let tex_raw = &*tex_obj as *const *const usize as usize;
    let uav_null = [2, 0, 0, 0, 0, 0, 0, 0];

    let make_grp = |layout_after: u32, access_after: u32| unsafe {
        D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS(0x8000_0000u32 as i32), // NO_ACCESS
            AccessAfter: D3D12_BARRIER_ACCESS(access_after as i32),
            LayoutBefore: D3D12_BARRIER_LAYOUT(0xFFFF_FFFFu32 as i32), // UNDEFINED
            LayoutAfter: D3D12_BARRIER_LAYOUT(layout_after as i32),
            pResource: ManuallyDrop::new(Some(ID3D12Resource::from_raw(tex_raw as *mut c_void))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        }
    };

    unsafe {
        // 1. UNDEFINED -> SHADER_RESOURCE with missing LAST (`None`): MUST emit global UAV(NULL), never 0 barriers.
        super::super::super::barrier_groups::forget(tex_raw);
        let tb_srv = make_grp(6, 0x80);
        let grp_srv = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_srv },
        };
        mark_uav_dirty(ptr);
        uav_barrier_x(ptr, 1, &grp_srv as *const _ as *const c_void);
        assert_eq!(
            list.take_sent(),
            vec![uav_null],
            "#146 UNDEFINED -> SRV with missing LAST must fail closed to UAV(NULL), never emit 0 barriers"
        );

        // 2. Repeat UNDEFINED -> SHADER_RESOURCE now that LAST == Some(SHADER_RESOURCE): MUST still emit UAV(NULL).
        mark_uav_dirty(ptr);
        uav_barrier_x(ptr, 1, &grp_srv as *const _ as *const c_void);
        assert_eq!(
            list.take_sent(),
            vec![uav_null],
            "#146 UNDEFINED -> SRV with matching LAST must fail closed to UAV(NULL), never emit 0 barriers"
        );

        // 3. UNDEFINED -> UNORDERED_ACCESS with missing LAST, then matching LAST: MUST emit UAV(NULL) in both.
        super::super::super::barrier_groups::forget(tex_raw);
        let tb_uav = make_grp(3, 0x8);
        let grp_uav = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_uav },
        };
        mark_uav_dirty(ptr);
        uav_barrier_x(ptr, 1, &grp_uav as *const _ as *const c_void);
        assert_eq!(list.take_sent(), vec![uav_null]);

        mark_uav_dirty(ptr);
        uav_barrier_x(ptr, 1, &grp_uav as *const _ as *const c_void);
        assert_eq!(list.take_sent(), vec![uav_null]);
    }

    super::super::super::barrier_groups::forget(tex_raw);
}

#[test]
fn castable_batch_conflict_tracker_is_subresource_aware() {
    const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    const UAV: u32 = 0x8;
    const NPSR: u32 = 0x40;
    const PSR: u32 = 0x80;

    // 1. Disjoint concrete subresources (mip 0 -> UAV, mip 1 -> SRV) do NOT conflict.
    let mut t = CastableBatchConflictTracker::default();
    assert!(!t.record(0x1000, 0, UAV));
    assert!(!t.record(0x1000, 1, NPSR));
    assert!(!t.record(0x1000, 2, PSR));
    assert!(!t.record(0x1000, 3, UAV));

    // 2. Overlapping same concrete subresource (mip 0 -> SRV after mip 0 -> UAV) DOES conflict.
    assert!(t.record(0x1000, 0, NPSR));
    // And mip 1 -> UAV after mip 1 -> SRV DOES conflict.
    assert!(t.record(0x1000, 1, UAV));

    // 3. Concrete subresource then ALL_SUBRESOURCES with opposite UAV/SRV state DOES conflict.
    let mut t2 = CastableBatchConflictTracker::default();
    assert!(!t2.record(0x2000, 2, UAV));
    assert!(!t2.record(0x2000, ALL, UAV), "same UAV state across sub and ALL does not conflict");
    assert!(t2.record(0x2000, ALL, PSR), "ALL -> SRV conflicts with prior sub 2 -> UAV");

    // 4. ALL_SUBRESOURCES then concrete subresource with opposite UAV/SRV state DOES conflict.
    let mut t3 = CastableBatchConflictTracker::default();
    assert!(!t3.record(0x3000, ALL, NPSR));
    assert!(!t3.record(0x3000, 3, PSR), "same SRV state across ALL and sub does not conflict");
    assert!(t3.record(0x3000, 3, UAV), "sub 3 -> UAV conflicts with prior ALL -> SRV");

    // 5. ALL_SUBRESOURCES UAV + ALL_SUBRESOURCES SRV on same primary conflicts; distinct primaries never conflict.
    let mut t4 = CastableBatchConflictTracker::default();
    assert!(!t4.record(0x4000, ALL, UAV));
    assert!(!t4.record(0x5000, ALL, NPSR));
    assert!(t4.record(0x4000, ALL, NPSR));
}

#[test]
fn scoped_full_slot146_multisub_castable_skip_and_non_uav_layout_uav_access_never_drop_uav_null() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use super::super::super::barrier_stats::{
        ScopedBarriersMode, set_elide_clean_uav_barriers_for_test, set_scoped_barriers_mode_for_test,
    };
    use super::super::super::bind::mark_uav_dirty;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
    };

    #[repr(C)]
    struct FakeTexRes {
        vt: *const usize,
        refs: AtomicUsize,
        desc: D3D12_RESOURCE_DESC,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeTexRes)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *const FakeTexRes)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
    }
    unsafe extern "system" fn get_desc(
        this: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write((*(this as *const FakeTexRes)).desc);
        out
    }

    let mut vt = Box::new([0usize; 16]);
    vt[1] = add_ref as usize;
    vt[2] = release as usize;
    vt[10] = get_desc as usize;

    let _elide = set_elide_clean_uav_barriers_for_test(true);
    let _scoped = set_scoped_barriers_mode_for_test(ScopedBarriersMode::Full);
    let list = DirtyUavFakeList::new();
    let ptr = list.ptr();
    let uav_null = [2, 0, 0, 0, 0, 0, 0, 0];

    // Hole 1: multi-subresource castable primary where `force_keep_noop` keeps `w[5] == w[6]`
    // into `plan.transitions`, and downstream castable reconciliation hits `Skip { need_uav_flush: false }`.
    let multi_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 2048,
        Height: 120,
        DepthOrArraySize: 1,
        MipLevels: 4,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let multi_obj = Box::new(FakeTexRes {
        vt: vt.as_ptr(),
        refs: AtomicUsize::new(1),
        desc: multi_desc,
    });
    let multi_raw = &*multi_obj as *const FakeTexRes as usize;
    let multi_ptr = multi_raw as *mut c_void;
    let multi_lo = multi_raw as u32;
    let multi_hi = (multi_raw as u64 >> 32) as u32;
    const CASTABLE_PAIR: &[DXGI_FORMAT] = &[DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];

    // Non-castable RT+UAV texture for Hole 2 (`RENDER_TARGET -> SHADER_RESOURCE` with `AccessBefore = UAV`).
    let rt_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let rt_obj = Box::new(FakeTexRes {
        vt: vt.as_ptr(),
        refs: AtomicUsize::new(1),
        desc: rt_desc,
    });
    let rt_raw = &*rt_obj as *const FakeTexRes as usize;
    let rt_lo = rt_raw as u32;
    let rt_hi = (rt_raw as u64 >> 32) as u32;

    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let multi_res = ID3D12Resource::from_raw_borrowed(&multi_ptr).unwrap();
        super::super::super::vram::register_castable_primary_with_override(
            0x7E57_C300,
            0x7930_0000,
            &multi_desc,
            0,
            false,
            multi_res,
            CASTABLE_PAIR,
        );
        super::super::super::barrier_groups::forget(multi_raw);
        super::super::super::barrier_groups::forget(rt_raw);

        // Seed mip 0 into SHADER_RESOURCE (0xC0) via `#146 COMMON -> SHADER_RESOURCE`.
        let tb_mip0_init = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS(0x8000_0000u32 as i32), // NO_ACCESS
            AccessAfter: D3D12_BARRIER_ACCESS(0x80),                   // SHADER_RESOURCE
            LayoutBefore: D3D12_BARRIER_LAYOUT(0),                     // COMMON
            LayoutAfter: D3D12_BARRIER_LAYOUT(6),                      // SHADER_RESOURCE
            pResource: ManuallyDrop::new(Some(ID3D12Resource::from_raw(multi_ptr))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: 0,
                NumMipLevels: 0,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        };
        let grp_init = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_mip0_init },
        };
        mark_uav_dirty(ptr);
        uav_barrier_x(ptr, 1, &grp_init as *const _ as *const c_void);
        assert_eq!(list.take_sent(), vec![[0, 0, multi_lo, multi_hi, 0, 0, 0xC0, 0]]);

        // Now send `#146 LayoutBefore == UNDEFINED -> SHADER_RESOURCE` on mip 0 (which is ALREADY 0xC0).
        // `force_keep_noop` keeps `[0, 0, multi, 0, 0xC0, 0xC0, 0]`, then castable reconciliation hits
        // `Skip { need_uav_flush: false }`. Under Full mode we MUST fail closed to global UAV(NULL),
        // NEVER emit 0 barriers!
        let tb_mip0_undef = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS(0x8000_0000u32 as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(0x80),
            LayoutBefore: D3D12_BARRIER_LAYOUT(0xFFFF_FFFFu32 as i32), // UNDEFINED
            LayoutAfter: D3D12_BARRIER_LAYOUT(6),                      // SHADER_RESOURCE
            pResource: ManuallyDrop::new(Some(ID3D12Resource::from_raw(multi_ptr))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: 0,
                NumMipLevels: 0,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        };
        let grp_mip0_undef = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_mip0_undef },
        };
        mark_uav_dirty(ptr);
        uav_barrier_x(ptr, 1, &grp_mip0_undef as *const _ as *const c_void);
        assert_eq!(
            list.take_sent(),
            vec![uav_null],
            "multi-sub castable #146 UNDEFINED hitting Skip must fail closed to UAV(NULL), never 0 barriers"
        );

        // Control: mip 1 is still in COMMON (0), so `#146 UNDEFINED -> SHADER_RESOURCE` on mip 1
        // reconciles to a real `0 -> 0xC0` transition without emitting global UAV(NULL).
        let tb_mip1_undef = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS(0x8000_0000u32 as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(0x80),
            LayoutBefore: D3D12_BARRIER_LAYOUT(0xFFFF_FFFFu32 as i32), // UNDEFINED
            LayoutAfter: D3D12_BARRIER_LAYOUT(6),                      // SHADER_RESOURCE
            pResource: ManuallyDrop::new(Some(ID3D12Resource::from_raw(multi_ptr))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: 1,
                NumMipLevels: 0,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        };
        let grp_mip1_undef = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_mip1_undef },
        };
        mark_uav_dirty(ptr);
        uav_barrier_x(ptr, 1, &grp_mip1_undef as *const _ as *const c_void);
        assert_eq!(
            list.take_sent(),
            vec![[0, 0, multi_lo, multi_hi, 1, 0, 0xC0, 0]],
            "mip 1 truly moving 0 -> 0xC0 must emit its transition without spurious global UAV(NULL)"
        );

        // Hole 2 end-to-end: `#146 RENDER_TARGET (2) -> SHADER_RESOURCE (6)` with `AccessBefore = UAV`
        // MUST emit BOTH the RT -> SRV transition AND global UAV(NULL).
        let tb_rt_uav = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS(0x80), // SHADER_RESOURCE
            LayoutBefore: D3D12_BARRIER_LAYOUT(2),   // RENDER_TARGET
            LayoutAfter: D3D12_BARRIER_LAYOUT(6),    // SHADER_RESOURCE
            pResource: ManuallyDrop::new(Some(ID3D12Resource::from_raw(rt_raw as *mut c_void))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        };
        let grp_rt_uav = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_rt_uav },
        };
        mark_uav_dirty(ptr);
        uav_barrier_x(ptr, 1, &grp_rt_uav as *const _ as *const c_void);
        assert_eq!(
            list.take_sent(),
            vec![
                [0, 0, rt_lo, rt_hi, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x4, 0xC0, 0],
                uav_null,
            ],
            "UAV access on non-UAV layouts (RT -> SRV) must append global UAV(NULL)"
        );

        // Release list-held strong COM clones of `multi_res` before dropping `multi_obj`.
        drop(LISTS.remove(ptr as usize));
    }

    super::super::super::vram::forget_castable_primary(multi_raw);
    super::super::super::barrier_groups::forget(multi_raw);
    super::super::super::barrier_groups::forget(rt_raw);
    assert_eq!(multi_obj.refs.load(Ordering::SeqCst), 1);
    assert_eq!(rt_obj.refs.load(Ordering::SeqCst), 1);
}

#[test]
fn legacy_resource_barrier_uav_null_and_uav_trans_route_through_enhanced_barriers() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use super::super::super::barrier_stats::{
        ScopedBarriersMode, set_elide_clean_uav_barriers_for_test, set_scoped_barriers_mode_for_test,
    };
    use super::super::super::bind::{
        clear_rt_ds_dirty, is_rt_ds_dirty, is_uav_dirty, is_uma_uav_dirty, mark_rt_ds_dirty,
        mark_uav_dirty,
    };
    use super::super::enhanced_barriers;

    let _elide = set_elide_clean_uav_barriers_for_test(true);
    let _scoped = set_scoped_barriers_mode_for_test(ScopedBarriersMode::Off);
    let list = DirtyUavFakeList::new();
    let ptr = list.ptr();
    let (_buf_vt, buf_obj) = make_fake_resource(false);
    let buf_raw = &*buf_obj as *const *const usize as usize;
    let buf_lo = buf_raw as u32;
    let buf_hi = (buf_raw as u64 >> 32) as u32;

    let uav_null = [2u32, 0, 0, 0, 0, 0, 0, 0];
    let copy_tr = [0u32, 0, buf_lo, buf_hi, u32::MAX, 0x400, 0x800, 0];
    let uav_tr = [0u32, 0, buf_lo, buf_hi, u32::MAX, 0x8, 0x400, 0];

    let spy_allow = Arc::new(AtomicBool::new(true));
    let spy_allow_cb = spy_allow.clone();
    let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
    let rec_cb = recorded.clone();
    let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
        if !spy_allow_cb.load(Ordering::SeqCst) {
            return false;
        }
        let mut out = rec_cb.lock().unwrap();
        for g in groups {
            assert_eq!(g.Type, D3D12_BARRIER_TYPE_GLOBAL);
            out.push(unsafe { *g.Anonymous.pGlobalBarriers });
        }
        true
    });

    let expected_gb = enhanced_barriers::slot146_fallback_global_barrier(true);

    unsafe {
        // 1. Enabled: standalone legacy #26 UAV(NULL) emits `slot146_fallback_global_barrier(true)`
        //    when only `uma_uav_dirty` is set, and escalates to full `SYNC_ALL / ACCESS_COMMON`
        //    when `rt_ds_dirty` is set on DIRECT (never eliding when `uma_uav_dirty == false && rt_ds_dirty == true`).
        {
            let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
            mark_uav_dirty(ptr);
            clear_rt_ds_dirty(ptr);
            resource_barrier_x(ptr, 1, &uav_null);
            assert!(list.take_sent().is_empty(), "standalone legacy UAV(NULL) must not emit legacy ResourceBarrier");
            assert_eq!(std::mem::take(&mut *recorded.lock().unwrap()), vec![expected_gb]);
            assert!(
                !is_uma_uav_dirty(ptr) && !is_uav_dirty(ptr),
                "slot146_fallback_global_barrier must clear uma_uav_dirty"
            );
            assert!(
                enhanced_barriers::clears_uma_uav_dirty(&expected_gb, true)
                    && !enhanced_barriers::clears_rt_ds_dirty(&expected_gb, true),
                "slot146_fallback_global_barrier clears uma_uav_dirty only"
            );
            assert!(
                !enhanced_barriers::clears_uma_uav_dirty(
                    &enhanced_barriers::pre_compute_helper_global_barrier(),
                    true,
                ) && !enhanced_barriers::clears_uav_dirty(
                    &enhanced_barriers::pre_compute_helper_global_barrier(),
                    true,
                ),
                "narrow pre_compute_helper_global_barrier must not clear either dirty flag"
            );

            mark_rt_ds_dirty(ptr);
            super::super::super::bind::clear_uma_uav_dirty(ptr);
            assert!(!is_uma_uav_dirty(ptr) && is_rt_ds_dirty(ptr) && is_uav_dirty(ptr));
            resource_barrier_x(ptr, 1, &uav_null);
            assert!(list.take_sent().is_empty());
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![enhanced_barriers::full_global_barrier()],
                "#26 UAV(NULL) with rt_ds_dirty on DIRECT must not elide and must emit full SYNC_ALL/ACCESS_COMMON"
            );
            assert!(
                !is_uav_dirty(ptr),
                "full SYNC_ALL/ACCESS_COMMON #26 barrier must clear both uma_uav_dirty and rt_ds_dirty"
            );

            // Mixed legacy #26 [UAV(NULL), transition] splits cleanly into enhanced global + legacy transition.
            let mixed = [uav_null, copy_tr];
            mark_uav_dirty(ptr);
            resource_barrier_x(ptr, mixed.len() as u32, mixed.as_ptr());
            assert_eq!(list.take_sent(), vec![copy_tr], "mixed batch must emit ONLY the transition via legacy ResourceBarrier");
            assert_eq!(std::mem::take(&mut *recorded.lock().unwrap()), vec![expected_gb]);

            // Legacy #26 UAV-touching transition emits enhanced global + legacy transition (zero UAV(NULL)).
            mark_uav_dirty(ptr);
            resource_barrier_x(ptr, 1, &uav_tr);
            assert_eq!(list.take_sent(), vec![uav_tr], "UAV transition must emit ONLY the transition via legacy ResourceBarrier");
            assert_eq!(std::mem::take(&mut *recorded.lock().unwrap()), vec![expected_gb]);
        }

        // 2. Disabled: all three fall back cleanly to legacy UAV(NULL).
        {
            let _off = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
            mark_uav_dirty(ptr);
            resource_barrier_x(ptr, 1, &uav_null);
            assert_eq!(list.take_sent(), vec![uav_null]);
            assert!(recorded.lock().unwrap().is_empty());

            let mixed = [uav_null, copy_tr];
            mark_uav_dirty(ptr);
            resource_barrier_x(ptr, mixed.len() as u32, mixed.as_ptr());
            assert_eq!(list.take_sent(), vec![uav_null, copy_tr]);
            assert!(recorded.lock().unwrap().is_empty());

            mark_uav_dirty(ptr);
            resource_barrier_x(ptr, 1, &uav_tr);
            assert_eq!(list.take_sent(), vec![uav_tr, uav_null]);
            assert!(recorded.lock().unwrap().is_empty());
        }

        // 3. Enabled but unsupported list (spy returns false): falls back cleanly to legacy UAV(NULL).
        {
            let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
            spy_allow.store(false, Ordering::SeqCst);
            mark_uav_dirty(ptr);
            resource_barrier_x(ptr, 1, &uav_null);
            assert_eq!(list.take_sent(), vec![uav_null]);

            let mixed = [uav_null, copy_tr];
            mark_uav_dirty(ptr);
            resource_barrier_x(ptr, mixed.len() as u32, mixed.as_ptr());
            assert_eq!(list.take_sent(), vec![copy_tr, uav_null]);

            mark_uav_dirty(ptr);
            resource_barrier_x(ptr, 1, &uav_tr);
            assert_eq!(list.take_sent(), vec![uav_tr, uav_null]);
        }
    }
}

#[test]
fn full_mode_scoped_uav_transition_elision_does_not_double_count_from_enhanced() {
    // `#146` (`from_enhanced == true`) owns its single batch-level `note_uav_null_elided_scoped(1)`
    // count in `uav_barrier_x`; `resource_barrier_x_inner` must never add a second count.
    assert!(!should_count_scoped_uav_trans_elided(true, true, false, false));
    assert!(!should_count_scoped_uav_trans_elided(true, true, true, false));
    assert!(!should_count_scoped_uav_trans_elided(true, true, false, true));

    // Direct `#26` (`from_enhanced == false`) counts once per batch only when an unaliased
    // texture UAV transition actually elided the fallback global sync (no aliased fallback and no
    // explicit global UAV barrier in the same batch).
    assert!(should_count_scoped_uav_trans_elided(false, true, false, false));
    assert!(!should_count_scoped_uav_trans_elided(false, false, false, false));
    assert!(!should_count_scoped_uav_trans_elided(false, true, true, false));
    assert!(!should_count_scoped_uav_trans_elided(false, true, false, true));
}

#[test]
fn has_castable_ops_gates_non_castable_lists_and_is_buffer_uses_tls_cache() {
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
    };

    #[repr(C)]
    struct CountingRes {
        vt: *const usize,
        refs: AtomicUsize,
        desc: std::cell::Cell<D3D12_RESOURCE_DESC>,
        get_desc_calls: AtomicU32,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const CountingRes)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *const CountingRes)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
    }
    unsafe extern "system" fn get_desc(
        this: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        let obj = &*(this as *const CountingRes);
        obj.get_desc_calls.fetch_add(1, Ordering::SeqCst);
        out.write(obj.desc.get());
        out
    }

    let mut vt = Box::new([0usize; 16]);
    vt[1] = add_ref as usize;
    vt[2] = release as usize;
    vt[10] = get_desc as usize;
    let vt_addr = vt.as_ptr() as usize;
    super::super::super::real::register_test_ext_vtable(vt_addr);

    let list = DirtyUavFakeList::new();
    let ptr = list.ptr();
    let list_key = ptr as usize;
    drop(LISTS.replace(
        list_key,
        ListState { list_type: Some(D3D12_COMMAND_LIST_TYPE_DIRECT), ..Default::default() },
    ));
    assert!(!LISTS.has_castable_ops(list_key));

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 128,
        Height: 128,
        DepthOrArraySize: 1,
        MipLevels: 2,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };

    let res_obj = Box::new(CountingRes {
        vt: vt.as_ptr(),
        refs: AtomicUsize::new(1),
        desc: std::cell::Cell::new(buf_desc),
        get_desc_calls: AtomicU32::new(0),
    });
    let res_raw = &*res_obj as *const CountingRes as usize;
    let res_lo = res_raw as u32;
    let res_hi = (res_raw as u64 >> 32) as u32;
    super::super::super::barrier_groups::forget(res_raw);

    let cast_obj = Box::new(CountingRes {
        vt: vt.as_ptr(),
        refs: AtomicUsize::new(1),
        desc: std::cell::Cell::new(tex_desc),
        get_desc_calls: AtomicU32::new(0),
    });
    let cast_raw = &*cast_obj as *const CountingRes as usize;
    let cast_ptr = cast_raw as *mut c_void;
    let cast_lo = cast_raw as u32;
    let cast_hi = (cast_raw as u64 >> 32) as u32;
    const PAIR: &[DXGI_FORMAT] = &[DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
    super::super::super::barrier_groups::forget(cast_raw);

    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cast_res = ID3D12Resource::from_raw_borrowed(&cast_ptr).unwrap();
        super::super::super::vram::register_castable_primary_with_override(
            0x7E57_C400,
            0x7940_0000,
            &tex_desc,
            0,
            false,
            cast_res,
            PAIR,
        );

        // 1. Adopted buffer transition referencing BUFFER_ONLY_STATES queries GetDesc ONCE, hits TLS on repeat.
        let b_vb_to_srv = [0u32, 0, res_lo, res_hi, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x1, 0x80, 0];
        let b_srv_to_vb = [0u32, 0, res_lo, res_hi, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x80, 0x1, 0];
        resource_barrier_x(ptr, 1, &b_vb_to_srv);
        assert_eq!(list.take_sent(), vec![b_vb_to_srv]);
        assert_eq!(res_obj.get_desc_calls.load(Ordering::SeqCst), 1);

        resource_barrier_x(ptr, 1, &b_srv_to_vb);
        assert_eq!(list.take_sent(), vec![b_srv_to_vb]);
        assert_eq!(res_obj.get_desc_calls.load(Ordering::SeqCst), 1, "repeat buffer barrier must hit TLS cache");

        // Eviction invalidates cached Buffer classification so reused texture strips BUFFER_ONLY_STATES.
        super::super::super::barrier_groups::evict_desc_cache(res_raw);
        res_obj.desc.set(tex_desc);
        resource_barrier_x(ptr, 1, &b_vb_to_srv);
        assert_eq!(
            list.take_sent(),
            vec![[0, 0, res_lo, res_hi, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x80, 0]]
        );
        assert_eq!(res_obj.get_desc_calls.load(Ordering::SeqCst), 2);

        // Non-castable barriers never flip `has_castable_ops`, and close_castable_direct_primaries skips cleanly.
        assert!(!LISTS.has_castable_ops(list_key));
        close_castable_direct_primaries(ptr);
        assert!(list.take_sent().is_empty());

        // 2. First real castable transition sets `has_castable_ops = true`, enabling direct Close -> COMMON.
        let b_cast_rt = [0u32, 0, cast_lo, cast_hi, 0, 0, 0x4, 0];
        resource_barrier_x(ptr, 1, &b_cast_rt);
        assert_eq!(list.take_sent(), vec![b_cast_rt]);
        assert!(LISTS.has_castable_ops(list_key));

        close_castable_direct_primaries(ptr);
        assert_eq!(list.take_sent(), vec![[0, 0, cast_lo, cast_hi, 0, 0x4, 0, 0]]);

        // 3. Clearing list segment state resets `has_castable_ops` to false and drops retained refs.
        clear_segment_state(list_key);
        assert!(!LISTS.has_castable_ops(list_key));
        drop(LISTS.remove(list_key));
    }

    super::super::super::vram::forget_castable_primary(cast_raw);
    super::super::super::barrier_groups::forget(res_raw);
    super::super::super::barrier_groups::forget(cast_raw);
    super::super::super::real::unregister_test_ext_vtable(vt_addr);
    assert_eq!(res_obj.refs.load(Ordering::SeqCst), 1);
    assert_eq!(cast_obj.refs.load(Ordering::SeqCst), 1);
}
