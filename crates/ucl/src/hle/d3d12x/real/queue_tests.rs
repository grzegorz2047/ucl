use super::*;
use std::mem::{offset_of, size_of};
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue_Vtbl, ID3D12Fence_Vtbl};

// a fake adopted queue: the extension vtable's word before slot 0 points at the PC table
unsafe extern "system" fn get_desc(_: *mut c_void, out: usize) -> usize {
    let d = [1u32, 2, 3, 4];
    std::ptr::copy_nonoverlapping(d.as_ptr() as *const u8, out as *mut u8, 16);
    out
}
unsafe extern "system" fn signal(_: *mut c_void, _: usize, _: usize) -> i32 {
    0
}
unsafe extern "system" fn fake_fence_completed(_: *mut c_void) -> u64 {
    u64::MAX
}

#[repr(C)]
struct FakeFence {
    vtable: *const usize,
}

/// Removes the synthetic fence and queue entries from every global table that
/// `queue_dispatch(14, ...)` touches before the stack objects go out of scope.
struct Cleanup {
    fence: usize,
    queue: usize,
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        FENCES.write().unwrap_or_else(|e| e.into_inner()).retain(|&f| f != self.fence);
        super::super::fence_x::forget_fence_for_test(self.fence);
        super::super::list_x::forget_title_fence_for_test(self.fence, self.queue);
        QUEUE_OLDER.store(false, Ordering::Release);
    }
}

/// Queue #18 before the layout is known writes 8 bytes; after a Signal at #14 (the older
/// layout) it is GetDesc with all 16.
#[test]
fn queue_slot_18_before_the_layout_is_known_writes_8_bytes() {
    const SLOT: usize = size_of::<usize>();
    let mut pc = [0usize; 32];
    pc[14] = signal as usize;
    pc[18] = get_desc as usize;
    let mut ext = [0usize; 1 + size_of::<ID3D12CommandQueue_Vtbl>() / SLOT];
    ext[0] = pc.as_ptr() as usize;
    ext[1 + offset_of!(ID3D12CommandQueue_Vtbl, GetDesc) / SLOT] = get_desc as usize;
    let vtbl = unsafe { ext.as_ptr().add(1) } as usize;
    let mut obj = [vtbl];
    let this = obj.as_mut_ptr() as *mut c_void;
    // A valid minimal ID3D12Fence COM object while registered: if a parallel test inspects
    // `SYNC_GRAPH.title_fences` before `Cleanup::drop` runs, `GetCompletedValue` succeeds
    // cleanly instead of dereferencing an unmapped sentinel address.
    let mut fence_vtbl = [0usize; size_of::<ID3D12Fence_Vtbl>() / SLOT];
    fence_vtbl[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = fake_fence_completed as usize;
    let fake_fence = FakeFence { vtable: fence_vtbl.as_ptr() };
    let fence = (&fake_fence as *const FakeFence) as usize;
    let _cleanup = Cleanup { fence, queue: this as usize };
    QUEUE_SHIFTED.store(false, Ordering::Release);
    QUEUE_OLDER.store(false, Ordering::Release);
    unsafe {
        let mut out = [0xAAAA_AAAAu32; 4];
        let r = queue_dispatch(18, this, out.as_mut_ptr() as usize, 0, 0, 0);
        assert_eq!(r, out.as_ptr() as usize);
        assert_eq!(out, [1, 2, 0xAAAA_AAAA, 0xAAAA_AAAA], "only the first 8 bytes");
        FENCES.write().unwrap().push(fence);
        queue_dispatch(14, this, fence, 1, 0, 0);
        assert!(QUEUE_OLDER.load(Ordering::Acquire) && !QUEUE_SHIFTED.load(Ordering::Acquire));
        let mut out = [0xAAAA_AAAAu32; 4];
        queue_dispatch(18, this, out.as_mut_ptr() as usize, 0, 0, 0);
        assert_eq!(out, [1, 2, 3, 4], "older layout: the whole description");
    }
}

/// The queue's page-mapping method records the pages of a GPU view it names and returns
/// S_OK; a call it refuses records nothing and returns S_OK too. UCL_PAGE_MAPPINGS=0, and
/// only that, turns it off.
#[test]
fn the_queue_page_mapping_method_records_and_can_be_switched_off() {
    use crate::hle::kernelx::mirrors::{self, Shows, PAGE};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    assert!(mirrors::page_mappings_on(None) && mirrors::page_mappings_on(Some("1")));
    assert!(!mirrors::page_mappings_on(Some("0")));
    unsafe {
        // a pair of views of a size of the test's own (no other test's views pair with these)
        let size = 197 * PAGE;
        let cpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        let gpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(cpu != 0 && gpu != 0);
        mirrors::reserved(cpu, size, 0x2040_2000, 0x04);
        assert!(mirrors::reserved(gpu, size, 0x2040_2000, 0x801));
        // (no page of the title is mapped in this pool: a pool page named shows nothing)
        let pool = cpu + 100 * PAGE;
        let calls = mirrors::calls();
        // pool page 0 at view page 1, view page 2 unmapped (batch: destination, ranges, pointer)
        let ranges: [[u32; 3]; 2] = [[0, 0, 1], [2, 0, 1]];
        let batch = [(gpu + PAGE) as u64, 2, ranges.as_ptr() as u64];
        assert_eq!(q_copy_page_mappings(1, batch.as_ptr() as usize, pool, 4), S_OK);
        assert!(mirrors::calls() > calls, "the call is recorded");
        assert_eq!(mirrors::shows(gpu), Shows::Same(cpu), "a page not named shows its CPU view");
        assert_eq!(mirrors::shows(gpu + PAGE + 0x10), Shows::Nothing);
        assert_eq!(mirrors::shows(gpu + 2 * PAGE), Shows::Nothing);
        // a range of an unknown kind after a good one: nothing of the call is recorded
        let ranges: [[u32; 3]; 2] = [[2, 0, 1], [7, 0, 1]];
        let batch = [(gpu + 3 * PAGE) as u64, 2, ranges.as_ptr() as u64];
        assert_eq!(q_copy_page_mappings(1, batch.as_ptr() as usize, pool, 4), S_OK);
        assert_eq!(mirrors::shows(gpu + 3 * PAGE), Shows::Same(cpu + 3 * PAGE), "a refused call changes nothing");
        mirrors::released(cpu);
        assert_eq!(mirrors::shows(gpu + PAGE), Shows::NoView);
        VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
        VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
    }
}

/// The line of the queue's page mappings says each count in its place.
#[test]
fn the_page_mapping_line() {
    let t = crate::hle::kernelx::mirrors::Mapped { mapped: 30, unmapped: 4, empty: 0, elsewhere: 2 };
    assert_eq!(
        page_mapping_line(8, t, 0x7200_0000_0000, 99776, 5, 6, [7, 8, 9, 10], [11, 12]),
        "D3D12.X: queue CopyPageMappingsBatchX: 8 calls; GPU-view pages so far: 30 mapped, 4 unmapped, 0 named a pool page with no page mapped there, 2 elsewhere ignored (pool 0x720000000000, 99776 pages of 64 KiB); 5 moved with their physical page; textures: 6 read again for a mapping changed under them, pages of their uploads: 7 where the mapping put the page, 8 at the CPU view's same offset, 9 at that offset never mapped, 10 unmapped; tiles: 11 shown anew, 12 followed their page"
    );
}

/// The newer layout's DispatchMesh (#129) is the older layout's #127, where the two-pass
/// DispatchMesh is hooked; #128 is another method.
#[test]
fn newer_layout_maps_dispatch_mesh_to_slot_129_not_128() {
    assert!(NEWER_LIST_SLOTS.contains(&(129, 127)), "DispatchMesh must map to newer slot #129");
    assert!(!NEWER_LIST_SLOTS.iter().any(|&(newer, _)| newer == 128), "newer slot #128 must not map to DispatchMesh");
    let handler = console_slots(Kind::CommandList).into_iter().find(|e| e.0 == 127).map(|e| e.1);
    assert_eq!(handler, Some(super::super::bind::dispatch_mesh as usize), "the older slot runs DispatchMesh");
}

#[test]
fn own_work_execute_command_lists_bypasses_note_execute_and_drain() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CALLED: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" fn fake_qi(_this: *mut c_void, _iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if !out.is_null() {
            *out = std::ptr::null_mut();
        }
        -2147467262 // E_NOINTERFACE
    }
    unsafe extern "system" fn fake_ref(_this: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn fake_noop(_this: *mut c_void) {}
    unsafe extern "system" fn fake_execute(_this: *mut c_void, n: u32, _lists: *const *mut c_void) {
        CALLED.fetch_add(n as usize, Ordering::SeqCst);
    }

    let iface = layout::find("ID3D12CommandQueue").expect("ID3D12CommandQueue layout");
    let exec_slot = layout::slot(iface, "ExecuteCommandLists").expect("ExecuteCommandLists slot");
    let n = iface.methods.len();
    let mut fake_vtbl = vec![fake_noop as usize; n + 1];
    fake_vtbl[0] = fake_qi as usize;
    fake_vtbl[1] = fake_ref as usize;
    fake_vtbl[2] = fake_ref as usize;
    fake_vtbl[exec_slot] = fake_execute as usize;
    fake_vtbl[n] = 0;
    let orig = fake_vtbl.as_ptr() as usize;

    struct ClassCleanup(usize);
    impl Drop for ClassCleanup {
        fn drop(&mut self) {
            let mut exts = Vec::new();
            CLASSES.lock().unwrap().retain(|c| {
                if c.orig == self.0 {
                    exts.push(c.ext);
                    false
                } else {
                    true
                }
            });
            if let Some(set) = EXTS.lock().unwrap().as_mut() {
                for e in exts {
                    set.remove(&e);
                }
            };
        }
    }
    let _cleanup = ClassCleanup(orig);

    let mut obj = orig;
    let obj_ptr = &mut obj as *mut usize as *mut c_void;
    struct LeaseCleanup(usize);
    impl Drop for LeaseCleanup {
        fn drop(&mut self) {
            crate::hle::d3d12x::queue_submit::release(self.0, || 0);
        }
    }
    let _lease_cleanup = LeaseCleanup(obj_ptr as usize);
    let ext = unsafe { class_for(obj_ptr, orig, Kind::CommandQueue) };
    unsafe { *(obj_ptr as *mut usize) = ext; }

    let mut dummy_list = std::ptr::null_mut::<c_void>();
    let before_called = CALLED.load(Ordering::SeqCst);
    unsafe {
        crate::hle::d3d12x::title_textures::own_work(|| {
            q_execute_command_lists(obj_ptr, 1, &mut dummy_list as *mut *mut c_void);
        });
    }
    assert_eq!(CALLED.load(Ordering::SeqCst), before_called + 1, "original ExecuteCommandLists must still run");
    assert!(
        !crate::hle::d3d12x::present::queue_completion_snapshot()
            .active
            .iter()
            .any(|q| q.as_raw() == obj_ptr),
        "own_work submit must not register internal queues in present::QUEUES"
    );
}

static PAUSE_BEFORE_NOTE_EXECUTE: Mutex<Vec<(usize, std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>> =
    Mutex::new(Vec::new());

pub(in crate::hle::d3d12x) fn set_pause_before_note_execute(
    queue_raw: usize,
    entered_tx: std::sync::mpsc::Sender<()>,
    resume_rx: std::sync::mpsc::Receiver<()>,
) {
    let mut g = PAUSE_BEFORE_NOTE_EXECUTE.lock().unwrap_or_else(|e| e.into_inner());
    g.retain(|(target, _, _)| *target != queue_raw);
    g.push((queue_raw, entered_tx, resume_rx));
}

pub(in crate::hle::d3d12x) fn clear_pause_before_note_execute(queue_raw: usize) {
    let mut g = PAUSE_BEFORE_NOTE_EXECUTE.lock().unwrap_or_else(|e| e.into_inner());
    g.retain(|(target, _, _)| *target != queue_raw);
}

pub(in crate::hle::d3d12x) unsafe fn test_execute_command_lists(
    queue: *mut c_void,
    n: u32,
    lists: *const *mut c_void,
) {
    q_execute_command_lists(queue, n, lists);
}

pub(super) fn pause_before_note_execute(queue_raw: usize) {
    let hook = {
        let mut g = PAUSE_BEFORE_NOTE_EXECUTE.lock().unwrap_or_else(|e| e.into_inner());
        g.iter()
            .position(|(target, _, _)| *target == queue_raw)
            .map(|idx| g.remove(idx))
    };
    if let Some((_, entered_tx, resume_rx)) = hook {
        let _ = entered_tx.send(());
        let _ = resume_rx.recv();
    }
}

/// An adopted queue's very first submit stopped right between the driver ExecuteCommandLists
/// call and `present::note_execute` must already appear in `present::queue_completion_snapshot`.
#[test]
fn first_submit_tracks_queue_before_note_execute() {
    use std::sync::mpsc;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;

    let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    unsafe {
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
            .expect("queue");
        // Adopt through the real CommandQueue class so internal D3D12Core vtable slots stay
        // intact if background threads (e.g. late_release) inspect or signal this queue.
        adopt(queue.as_raw(), Kind::CommandQueue);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("allocator");
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).expect("command list");
        list.Close().expect("close list");

        let q_raw = queue.as_raw();
        let l_raw = list.as_raw();

        assert!(
            !crate::hle::d3d12x::present::queue_completion_snapshot()
                .active
                .iter()
                .any(|q| q.as_raw() == q_raw),
            "fresh native queue must not be tracked before its first submit"
        );

        let (entered_tx, entered_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        set_pause_before_note_execute(q_raw as usize, entered_tx, resume_rx);

        let q_addr = q_raw as usize;
        let l_addr = l_raw as usize;
        let worker = std::thread::spawn(move || {
            let lists = [l_addr as *mut c_void];
            q_execute_command_lists(q_addr as *mut c_void, 1, lists.as_ptr());
        });

        let entered = entered_rx.recv_timeout(std::time::Duration::from_secs(30));
        let tracked_before_note_execute = entered.is_ok()
            && crate::hle::d3d12x::present::queue_completion_snapshot()
                .active
                .iter()
                .any(|q| q.as_raw() == q_raw);

        // Always clear any unconsumed hook, resume and join the worker, and wait for the GPU
        // before dropping list/queue or asserting so slow runs never unwind under live raw ptrs.
        clear_pause_before_note_execute(q_addr);
        let _ = resume_tx.send(());
        drop(resume_tx);
        let joined = worker.join();

        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let _ = native_queue_signal(&queue, &fence, 1);
        let _ = crate::gpu::fence::wait(&fence, 1, &dev, None, 5000);

        drop(list);
        drop(queue);

        joined.expect("execute worker panicked");
        assert!(
            entered.is_ok(),
            "ExecuteCommandLists did not reach the point before note_execute within 30 s"
        );
        assert!(
            tracked_before_note_execute,
            "first submit queue missing from queue_completion_snapshot between driver execute and note_execute"
        );
    }
}
