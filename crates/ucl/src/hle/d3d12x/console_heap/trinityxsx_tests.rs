use super::*;

/// A console heap entry at a fake address far above user-mode space (UMA is reserved below
/// 1 TiB), so no real heap and no 32-bit console handle can fall into it; it is never
/// dereferenced on these paths. Removed by `obj` on drop - never through `unregister`,
/// which would free `shadow` as UMA memory. Other tests only look heaps up by their own
/// obj / address, so this entry is invisible to them.
struct FakeHeap(usize);

impl FakeHeap {
    fn push(obj: usize, shadow: usize, n: u32, pc_gpu: u64, inc: u32, sampler: bool, pages: Vec<u32>) -> Self {
        HEAPS.lock().unwrap().push(Heap {
            generation: 0,
            obj,
            shadow,
            n,
            pc_cpu: 0x10_0000,
            pc_gpu,
            inc,
            sampler,
            pages,
            own: Vec::new(), visible: pc_gpu != 0,
            memory: Memory::Uma,
        });
        FakeHeap(obj)
    }
}

impl Drop for FakeHeap {
    fn drop(&mut self) {
        HEAPS.lock().unwrap_or_else(|e| e.into_inner()).retain(|h| h.obj != self.0);
    }
}

/// A heap registered in unified memory, unregistered on drop.
struct Registered(usize);

impl Drop for Registered {
    fn drop(&mut self) {
        unregister(self.0);
    }
}

#[test]
fn pc_gpu_handle_of_null_is_none() {
    assert_eq!(pc_gpu_handle(0), None);
}

#[test]
fn pc_gpu_handle_of_a_view_slot_is_its_srv_in_the_heaps_own_shader_visible_heap() {
    const SHADOW: usize = 0x00AB_0022_0000_0000;
    // no pages: the heap is not in the shared heap
    let _h = FakeHeap::push(0x00AB_0022_0000_00A1, SHADOW, 4, 0x5000, 32, false, Vec::new());
    let at = |k: u64| SHADOW as u64 + k * SLOT as u64;
    // 2 PC descriptors per view slot: the SRV at 2k (the UAV at 2k + 1)
    assert_eq!(pc_gpu_handle(at(0)), Some(0x5000));
    assert_eq!(pc_gpu_handle(at(1)), Some(0x5000 + 2 * 32));
    assert_eq!(pc_gpu_handle(at(3)), Some(0x5000 + 6 * 32));
    assert_eq!(pc_gpu_handle(at(1) + 8), Some(0x5000 + 2 * 32), "an address inside a slot is that slot");
    assert_eq!(pc_gpu_handle(at(4)), None, "past the heap's last slot");
}

#[test]
fn pc_gpu_handle_of_a_sampler_slot_is_one_descriptor_per_slot() {
    const SHADOW: usize = 0x00AB_0022_0001_0000;
    let _h = FakeHeap::push(0x00AB_0022_0000_00A2, SHADOW, 2, 0x9000, 16, true, Vec::new());
    let at = |k: u64| SHADOW as u64 + k * SAMPLER_SLOT as u64;
    assert_eq!(pc_gpu_handle(at(0)), Some(0x9000));
    assert_eq!(pc_gpu_handle(at(1)), Some(0x9000 + 16));
    assert_eq!(pc_gpu_handle(at(2)), None, "past the last sampler slot");
}

#[test]
fn pc_gpu_handle_is_none_for_cpu_only_heaps_and_unknown_addresses() {
    const VIEWS: usize = 0x00AB_0022_0002_0000;
    const SAMPLERS: usize = 0x00AB_0022_0003_0000;
    let _v = FakeHeap::push(0x00AB_0022_0000_00A3, VIEWS, 4, 0, 32, false, Vec::new());
    let _s = FakeHeap::push(0x00AB_0022_0000_00A4, SAMPLERS, 4, 0, 16, true, Vec::new());
    assert_eq!(pc_gpu_handle(VIEWS as u64 + SLOT as u64), None, "a CPU-only view heap");
    assert_eq!(pc_gpu_handle(SAMPLERS as u64), None, "a CPU-only sampler heap");
    assert_eq!(pc_gpu_handle(0x00AB_0022_00FF_0000), None, "no console heap there");
}

#[test]
fn pc_gpu_handle_takes_32_bit_console_addresses_relative_to_unified_memory() {
    // same precondition as `tests::slots_copy_and_release`
    let Some(u) = crate::gpu::uma::get() else { return };
    let obj = 0x00AB_0022_0000_00A5;
    assert!(register(obj, 4, 0x1000, 0x5000, 32, false, false, true));
    let _r = Registered(obj);
    let v = start(obj).unwrap();
    let rel = v - u.base() as u64;
    assert!(rel + 4 * SLOT as u64 <= 1 << 32, "view heap must live in window 0");
    let slot2 = 2 * SLOT as u64;
    assert_eq!(pc_gpu_handle(rel + slot2), Some(0x5000 + 4 * 32));
    assert_eq!(pc_gpu_handle(rel + slot2), pc_gpu_handle(v + slot2), "the 32-bit and the full address agree");
}

#[test]
fn pc_gpu_handle_of_a_view_in_the_shared_heap_is_its_place_there() {
    const CHILD: &str = "UCL_TEST_TRINITYXSX_PC_GPU_HANDLE_SHARED_CHILD";
    // GLOBAL is process-wide: it is set only in a child process running this test alone
    // (the env var goes to the child only, as in `tests::window_views_do_not_hold_global_during_device_calls`)
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::console_heap::trinityxsx_tests::pc_gpu_handle_of_a_view_in_the_shared_heap_is_its_place_there",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::ffi::c_void;
    #[repr(C)]
    struct Object {
        vt: *const usize,
    }
    unsafe extern "system" fn retain(_this: *mut c_void) -> u32 {
        1
    }
    let mut vt = [0usize; 4];
    vt[1] = retain as usize;
    vt[2] = retain as usize;
    let mut device = Object { vt: vt.as_ptr() };
    let mut heap = Object { vt: vt.as_ptr() };
    const SHADOW: usize = 0x00AB_0022_0004_0000;
    unsafe {
        *GLOBAL.lock().unwrap() = Some(Global {
            dev: ID3D12Device::from_raw(&mut device as *mut _ as *mut c_void),
            heap: ID3D12DescriptorHeap::from_raw(&mut heap as *mut _ as *mut c_void),
            cpu: 0x1000,
            gpu: 0x2000,
            inc: 32,
            cap: 1024,
            next: 64,
            free: Vec::new(),
            retired: VecDeque::new(),
            nulls: None,
            leases: PublishLeases::default(),
        });
    }
    {
        // the heap also has its own shader-visible PC heap (0x5000): the shared heap wins
        let _h = FakeHeap::push(0x00AB_0022_0000_00A6, SHADOW, 4, 0x5000, 32, false, vec![UNMAPPED]);
        // the page gets its place at the shared heap's cursor (64): slot k's SRV is 64 + 2k
        assert_eq!(pc_gpu_handle(SHADOW as u64), Some(0x2000 + 64 * 32));
        assert_eq!(pc_gpu_handle((SHADOW + 2 * SLOT as usize) as u64), Some(0x2000 + 68 * 32));
    }
    *GLOBAL.lock().unwrap() = None;
}
