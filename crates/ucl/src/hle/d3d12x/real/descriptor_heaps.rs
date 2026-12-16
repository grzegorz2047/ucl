//! The title's descriptor heaps: making them, what they say of themselves, and their Release.
use super::*;

/// The descriptions console CBV/SRV/UAV and sampler heaps were made with (heap object, the
/// title's D3D12_DESCRIPTOR_HEAP_DESC), until the heap is released.
static CONSOLE_HEAP_DESCS: Mutex<Vec<(usize, [u32; 4])>> = Mutex::new(Vec::new());

/// The description console heap `obj` was made with (None: not a console heap).
fn console_heap_desc(obj: usize) -> Option<[u32; 4]> {
    CONSOLE_HEAP_DESCS.lock().unwrap().iter().find(|e| e.0 == obj).map(|e| e.1)
}

/// descriptor heap #8 GetDesc → D3D12_DESCRIPTOR_HEAP_DESC (16 bytes), returned through a hidden
/// pointer the C++ way (this, buffer) or the C way (buffer, this) (`this_first`). A console heap
/// answers what the title made it with, not the PC heap's description: that has twice the slots
/// of a view heap, 2 048 samplers in a shader-visible sampler heap (`console_heap::pc_samplers`)
/// and no shader-visible flag on a view heap in the shared heap. A title that sized its writes
/// from the PC count would make descriptors past its slots, where `console_heap::slot` finds
/// none and the PC method writes at the console address.
pub(super) unsafe extern "system" fn heap_get_desc_x(a: *mut c_void, b: *mut c_void) -> *mut [u32; 4] {
    let (this, ret) = if this_first(a, b) { (a, b as *mut [u32; 4]) } else { (b, a as *mut [u32; 4]) };
    if let Some(d) = console_heap_desc(this as usize) {
        if !ret.is_null() {
            ret.write_unaligned(d);
        }
        return ret;
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut [u32; 4]) -> *mut [u32; 4] = std::mem::transmute(orig_fn(this, 8));
    f(this, ret)
}

/// descriptor heap #9 / #10 GetCPU / GetGPUDescriptorHandleForHeapStart: console code
/// takes the handle in rax (only `this` passed); the PC methods return it through a hidden
/// pointer
pub(super) unsafe extern "system" fn heap_cpu_start_x(this: *mut c_void) -> u64 {
    if let Some(p) = super::super::console_heap::start(this as usize) {
        return p;
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut u64) -> *mut u64 = std::mem::transmute(orig_fn(this, 9));
    let mut h = 0u64;
    f(this, &mut h);
    h
}

pub(super) unsafe extern "system" fn heap_gpu_start_x(this: *mut c_void) -> u64 {
    if let Some(p) = super::super::console_heap::start(this as usize) {
        return p;
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut u64) -> *mut u64 = std::mem::transmute(orig_fn(this, 10));
    let mut h = 0u64;
    f(this, &mut h);
    h
}

/// The PC heap behind a console CBV/SRV/UAV or sampler heap of description `d` (PC type): views
/// an SRV / UAV pair per console slot (in the shared shader-visible heap, the title's own a
/// CPU-only mirror when `shared` – `console_heap`); samplers hold a standard half and a mirrored
/// comparison half (`console_heap::pc_samplers`).
fn pc_descriptor_heap_desc(d: [u32; 4], shared: bool) -> [u32; 4] {
    let sampler = d[0] == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32;
    let visible = d[2] & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32 != 0;
    let flags = if shared { d[2] & !(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32) } else { d[2] };
    let pc_visible = visible && !shared;
    let pc_n = if sampler { super::super::console_heap::pc_samplers(d[1], pc_visible) } else { d[1].saturating_mul(2) };
    [d[0], pc_n, flags, d[3]]
}

/// Every sampler of the PC sampler heap `heap`, all it holds: `[0..zero_split)` gets the standard
/// zero sampler and `[zero_split..NumDescriptors)` gets its comparison-filter counterpart, so
/// empty/unwritten console slots and indices past the title's slots sample cleanly for both
/// `image_sample*` and `image_sample_c*` without overwriting live standard slots when `n > 1024`.
unsafe fn zero_samplers(dev: &ID3D12Device, heap: &ID3D12DescriptorHeap, zero_split: u32) {
    let zero = super::super::console_heap::zero_sampler();
    let zero_cmp = super::super::console_heap::comparison_sampler_desc(&zero);
    let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
    let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as u64;
    let total = heap.GetDesc().NumDescriptors as u64;
    let split = (zero_split as u64).min(total);
    for k in 0..split {
        dev.CreateSampler(&zero, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + k * inc) as usize });
    }
    for k in split..total {
        dev.CreateSampler(&zero_cmp, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + k * inc) as usize });
    }
}

pub(super) unsafe extern "system" fn dev_create_descriptor_heap_x(this: *mut c_void, desc: *const [u32; 4], riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let mut d = if desc.is_null() { [u32::MAX; 4] } else { *desc };
    let title = d;
    d[0] = pc_heap_type(d[0]);
    let desc = if desc.is_null() { desc } else { &d as *const [u32; 4] };
    let sampler = d[0] == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32;
    if d[0] != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32 && !sampler {
        return dev_create_descriptor_heap(this, desc as usize, riid, ppv);
    }
    let visible = d[2] & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32 != 0;
    let shared = match ID3D12Device::from_raw_borrowed(&this) {
        Some(dev) if !sampler && !desc.is_null() => super::super::console_heap::shared_heap(dev),
        Some(dev) if sampler && !desc.is_null() => super::super::console_heap::shared_sampler_heap(dev),
        _ => false,
    };
    let mut pc = pc_descriptor_heap_desc(d, shared);
    // (a view heap in the shared heap keeps its own descriptors a page at a time: the PC heap is
    // only the object the title holds)
    let own_pages = shared && !sampler && super::super::console_heap::own_pages();
    if own_pages {
        pc[1] = 2;
    }
    let flags = pc[2];
    let hr = dev_create_descriptor_heap(this, pc.as_ptr() as usize, riid, ppv);
    if hr >= 0 {
        let raw = *ppv;
        let heap = ID3D12DescriptorHeap::from_raw_borrowed(&raw).unwrap();
        let dev = ID3D12Device::from_raw_borrowed(&this).unwrap();
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        let gpu = if flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32 != 0 { heap.GetGPUDescriptorHandleForHeapStart().ptr } else { 0 };
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE(d[0] as i32));
        if sampler {
            let pc_visible = flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32 != 0;
            if pc_visible && d[1] > super::super::console_heap::GLOBAL_SAMPLER_HALF {
                static LOGGED_OVER_HALF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !LOGGED_OVER_HALF.swap(true, Ordering::Relaxed) {
                    crate::xlog_error!(
                        "D3D12.X: unhosted shader-visible sampler heap created with {} slots (> {}); comparison-sampler mirroring reserves [1024..2048), so overlapping/high slots cannot be mirrored without aliasing (skipping conflicting mirror writes)",
                        d[1],
                        super::super::console_heap::GLOBAL_SAMPLER_HALF,
                    );
                }
            }
            let zero_split = super::super::console_heap::sampler_zero_split(d[1], pc_visible);
            zero_samplers(dev, heap, zero_split);
        } else if shared && !own_pages {
            super::super::console_heap::fill_null_descriptors(dev, cpu, inc, pc[1]);
        }
        {
            let mut descs = CONSOLE_HEAP_DESCS.lock().unwrap();
            descs.retain(|e| e.0 != raw as usize);
            descs.push((raw as usize, title));
        }
        if !super::super::console_heap::register(raw as usize, d[1], if own_pages { 0 } else { cpu }, gpu, inc, sampler, shared, visible) {
            crate::xlog_warn!("console descriptor heap: no room in UMA for {} slots", d[1]);
            // (the PC heap has none of the descriptors: views made from its start on would go past it)
            if own_pages {
                *ppv = std::ptr::null_mut();
                drop(ID3D12DescriptorHeap::from_raw(raw));
                return E_OUTOFMEMORY;
            }
        }
    }
    hr
}

pub(super) unsafe extern "system" fn dev_increment_size_x(this: *mut c_void, ty: u32) -> u32 {
    let ty = pc_heap_type(ty);
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32 {
        return super::super::console_heap::SLOT;
    }
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32 {
        return super::super::console_heap::SAMPLER_SLOT;
    }
    let f: unsafe extern "system" fn(*mut c_void, u32) -> u32 = std::mem::transmute(orig_fn(this, 15));
    f(this, ty)
}

/// descriptor heap Release (every caller): a console heap's slots go with it
pub(super) unsafe extern "system" fn heap_release(this: *mut c_void) -> u32 {
    let lifetime = super::super::console_heap::lock_lifetime();
    if lifetime.is_none() {
        return release_taking_first(
            this,
            || {
                CONSOLE_HEAP_DESCS.lock().unwrap().retain(|e| e.0 != this as usize);
                super::super::console_heap::take(this as usize)
            },
            |h| h.into_iter().for_each(super::super::console_heap::free),
        );
    }
    let generation = lifetime.as_ref().and_then(|_| super::super::console_heap::generation(this as usize));
    let mut taken = None;
    let n = release_taking_first(
        this,
        || {
            CONSOLE_HEAP_DESCS.lock().unwrap().retain(|e| e.0 != this as usize);
            super::super::console_heap::take_after_release(this as usize, generation, lifetime.as_ref())
        },
        |h| taken = h,
    );
    drop(lifetime);
    taken.into_iter().for_each(super::super::console_heap::free);
    n
}

#[cfg(test)]
mod descriptor_heap_tests;
