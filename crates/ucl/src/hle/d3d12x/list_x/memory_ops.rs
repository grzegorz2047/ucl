//! CopyMemoryToMemoryX, copy scratch pool, memory fills, immediate writes, and timestamps.
use super::*;

/// Write64BitValueBottomOfPipeX flags 1 / 2, Write64BitValueTopOfPipeX flags 4 / 8: the value
/// written is a GPU / system timestamp
pub(in crate::hle::d3d12x) const BOTTOM_TIMESTAMPS: u32 = 0x3;

pub(super) const TOP_TIMESTAMPS: u32 = 0xC;

/// fills larger than this are not done (one pattern buffer per value, up to this size)
const MAX_FILL: u64 = 256 << 20;

// ---------------------------------------------------------------------------------------
// memory copy / fill / immediate write / timestamp
// ---------------------------------------------------------------------------------------

/// command list #60 CopyMemoryToMemoryX(destination, source, size, flags)
pub(in crate::hle::d3d12x) unsafe extern "system" fn copy_memory_x(this: *mut c_void, dst: u64, src: u64, size: u64, _flags: u32) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Copy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    static N: AtomicU64 = AtomicU64::new(0);
    const W: &str = "CopyMemoryToMemoryX";
    let refused = size == 0 || !size.is_multiple_of(4);
    let _c = super::super::capture::op(this, || {
        use super::super::capture as c;
        Some(c::Op::Copy { kind: "memory", dst: c::Loc::Address(dst), src: c::Loc::Address(src), at: [0; 3], bx: None, bytes: Some(size), refused })
    });
    if refused {
        return warn(&N, W, format_args!("size {size:#x} is not a non-zero multiple of 4"));
    }
    // In a GPU view: its tiles, asked for here, are filled from the CPU view before the list runs,
    // and what the copy writes is read back to the CPU view (`note_write`)
    super::super::bind::want_view(super::super::gpu_view_demand::Path::MemoryOp, src, size);
    super::super::bind::want_view(super::super::gpu_view_demand::Path::MemoryOp, dst, size);
    let (Some((d, doff)), Some((s, soff))) = (real::uma_window_buffer_gpu(dst as usize, size as usize), real::uma_window_buffer_gpu(src as usize, size as usize)) else {
        note_gpu_write("CopyMemoryToMemoryX", dst as usize, size);
        return warn(&N, W, format_args!("{src:#x} → {dst:#x} ({size:#x} bytes) is not in unified memory"));
    };
    note_gpu_write("CopyMemoryToMemoryX", dst as usize, size);
    record_sparse_read(this, src as usize, usize::try_from(size).unwrap_or(usize::MAX));
    if d == s && dst < src + size && src < dst + size {
        return warn(&N, W, format_args!("{src:#x} → {dst:#x} ({size:#x} bytes) overlap"));
    }
    note_write(this as usize, WriteProducer::InSegmentGpu, dst, size);
    if d == s {
        // one window: one buffer cannot be in COPY_SOURCE and COPY_DEST at once (#958), so the
        // bytes go through a scratch buffer of the list
        let Some((t, capacity)) = copy_scratch(this, size) else {
            // none to be had: within the buffer, as D3D12 does not define it (the ranges do not overlap)
            as_copy_dest(this, d, || copy_buffer_region(this, d, doff, s, soff, size));
            return;
        };
        // Later copies in this recording may need more than its first allocation. The ranges
        // are disjoint, so each chunk can reuse the same scratch after writing its destination.
        for offset in (0..size).step_by(capacity as usize) {
            let bytes = (size - offset).min(capacity);
            transition(this, s, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            as_copy_dest(this, t, || copy_buffer_region(this, t, 0, s, soff + offset, bytes));
            transition(this, s, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            transition(this, t, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            as_copy_dest(this, d, || copy_buffer_region(this, d, doff + offset, t, 0, bytes));
            transition(this, t, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        }
        static SCRATCH_COPIES: AtomicU64 = AtomicU64::new(0);
        let count = SCRATCH_COPIES.fetch_add(1, Ordering::Relaxed) + 1;
        if count.is_power_of_two() {
            crate::xlog_info!("D3D12.X: CopyMemoryToMemoryX same-window scratch copies recorded: {count}");
        }
        return;
    }
    transition(this, s, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    as_copy_dest(this, d, || copy_buffer_region(this, d, doff, s, soff, size));
    transition(this, s, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
}

/// Process-wide committed scratch budget, including buffers awaiting GPU completion.
pub(super) const MAX_COPY_SCRATCH: u64 = 64 << 20;

pub(super) struct CopyScratch {
    pub(super) buffer: ID3D12Resource,
    pub(super) bytes: u64,
    pub(super) recorded: bool,
    pub(super) untracked_submission: bool,
    pub(super) marks: HashMap<usize, (ID3D12Fence, u64)>,
}

impl CopyScratch {
    pub(super) fn idle(&mut self) -> bool {
        self.marks.retain(|_, (fence, value)| unsafe { super::super::real::fence_completed(&fence) < *value });
        !self.untracked_submission && self.marks.is_empty()
    }
}

#[derive(Default)]
pub(super) struct CopyScratchCache {
    pub(super) active: HashMap<usize, CopyScratch>,
    pub(super) released: Vec<CopyScratch>,
    pub(super) fences: HashMap<usize, (ID3D12Fence, u64)>,
    pub(super) bytes: u64,
    pub(super) reaping: bool,
}

impl CopyScratchCache {
    pub(super) fn collect_released(&mut self) {
        self.released.retain_mut(|scratch| {
            if !scratch.idle() {
                return true;
            }
            self.bytes -= scratch.bytes;
            false
        });
    }

    pub(super) fn release(&mut self, list: usize) {
        if let Some(scratch) = self.active.remove(&list) {
            self.released.push(scratch);
        }
        self.collect_released();
    }

    pub(super) unsafe fn acquire(&mut self, list: *mut c_void, bytes: u64) -> Option<(usize, u64)> {
        self.collect_released();
        let key = list as usize;
        if let Some(scratch) = self.active.get_mut(&key) {
            // Reset can happen while the previous recording is executing on another queue.
            if !scratch.recorded && !scratch.idle() {
                return None;
            }
            if scratch.recorded || scratch.bytes >= bytes || bytes > MAX_COPY_SCRATCH - self.bytes + scratch.bytes {
                scratch.recorded = true;
                return Some((scratch.buffer.as_raw() as usize, scratch.bytes));
            }
            // Drop the old allocation before growing so the peak stays within the budget.
            self.bytes -= self.active.remove(&key).unwrap().bytes;
        }
        if bytes > MAX_COPY_SCRATCH - self.bytes {
            return None;
        }
        let buffer = make_copy_scratch(list, bytes)?;
        let raw = buffer.as_raw() as usize;
        self.active.insert(key, CopyScratch {
            buffer, bytes, recorded: true, untracked_submission: false, marks: HashMap::new(),
        });
        self.bytes += bytes;
        Some((raw, bytes))
    }
}

pub(super) static COPY_SCRATCH: LazyLock<Mutex<CopyScratchCache>> = LazyLock::new(|| Mutex::new(CopyScratchCache::default()));

pub(super) fn release_copy_scratch(list: usize) {
    let mut cache = COPY_SCRATCH.lock().unwrap();
    cache.release(list);
    if cache.reaping || !cache.released.iter().any(|s| !s.untracked_submission) {
        return;
    }
    // A title can stop submitting work after releasing the list. Reclaim its scratch when
    // the GPU finishes even if no call touches the cache again.
    cache.reaping = std::thread::Builder::new().name("ucl-copy-scratch".into()).spawn(|| loop {
        {
            let mut cache = COPY_SCRATCH.lock().unwrap();
            cache.collect_released();
            if !cache.released.iter().any(|s| !s.untracked_submission) {
                cache.reaping = false;
                return;
            }
        }
        std::thread::sleep(Duration::from_millis(16));
    }).is_ok();
}

pub(super) unsafe fn copy_scratch(list: *mut c_void, n: u64) -> Option<(usize, u64)> {
    if n > MAX_COPY_SCRATCH || list_type(list) == D3D12_COMMAND_LIST_TYPE_BUNDLE {
        return None;
    }
    let bytes = n.next_power_of_two().max(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64);
    COPY_SCRATCH.lock().unwrap().acquire(list, bytes)
}

pub(super) fn reset_copy_scratch(list: *mut c_void) {
    real::dispatch_chain::list_reset(list as usize);
    if let Some(scratch) = COPY_SCRATCH.lock().unwrap().active.get_mut(&(list as usize)) {
        scratch.recorded = false;
    }
}

/// Mark GPU ownership on the queue that actually submitted each PC list or split segment.
pub(in crate::hle::d3d12x) unsafe fn copy_scratch_submitted(queue: *mut c_void, lists: &[*mut c_void]) {
    let mut cache = COPY_SCRATCH.lock().unwrap();
    cache.collect_released();
    if !lists.iter().any(|l| cache.active.get(&(*l as usize)).is_some_and(|s| s.recorded)) {
        return;
    }
    let mark = (|| {
        let q = ID3D12CommandQueue::from_raw_borrowed(&queue)?;
        let key = queue as usize;
        if let std::collections::hash_map::Entry::Vacant(entry) = cache.fences.entry(key) {
            let mut dev: Option<ID3D12Device> = None;
            q.GetDevice(&mut dev).ok()?;
            entry.insert((dev?.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()?, 0));
        }
        let (fence, value) = cache.fences.get_mut(&key)?;
        let next = *value + 1;
        super::super::real::native_queue_signal(q, &*fence, next).ok()?;
        *value = next;
        Some((fence.clone(), next))
    })();
    for list in lists {
        if let Some(scratch) = cache.active.get_mut(&(*list as usize)).filter(|s| s.recorded) {
            if let Some((fence, value)) = &mark {
                scratch.marks.insert(fence.as_raw() as usize, (fence.clone(), *value));
            } else {
                // Without a completion mark the GPU could still access this buffer.
                scratch.untracked_submission = true;
            }
        }
    }
}

unsafe fn make_copy_scratch(list: *mut c_void, bytes: u64) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut b: Option<ID3D12Resource> = None;
    device_of(list)?
        .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b)
        .ok()?;
    if let Some(ref res) = b {
        real::claim_committed_default(res.as_raw() as usize, real::CommittedOwner::InternalHelper);
    }
    b
}

pub(super) unsafe fn device_of(list: *mut c_void) -> Option<ID3D12Device> {
    let mut dev: Option<ID3D12Device> = None;
    ID3D12GraphicsCommandList::from_raw_borrowed(&list)?.GetDevice(&mut dev).ok()?;
    dev
}

/// upload buffers holding a repeated 16-byte pattern: (pattern, buffer, bytes)
static PATTERNS: Mutex<Vec<([u8; 16], ID3D12Resource, u64)>> = Mutex::new(Vec::new());

/// A buffer of at least `n` bytes repeating `pat` (the device's upload heap).
unsafe fn pattern_buffer(list: *mut c_void, pat: [u8; 16], n: u64) -> Option<usize> {
    let mut cache = PATTERNS.lock().unwrap();
    if let Some((_, b, _)) = cache.iter().find(|(p, _, len)| *p == pat && *len >= n) {
        return Some(b.as_raw() as usize);
    }
    // a larger one replaces an older pattern buffer only when nothing may still read it: kept
    if cache.len() >= 32 {
        return None;
    }
    let dev = device_of(list)?;
    let len = n.next_power_of_two().max(0x1_0000);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut b: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &desc,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        None,
        &mut b,
    )
    .ok()?;
    let b = b?;
    let mut p: *mut c_void = std::ptr::null_mut();
    b.Map(0, None, Some(&mut p)).ok()?;
    for chunk in std::slice::from_raw_parts_mut(p as *mut u8, len as usize).chunks_exact_mut(16) {
        chunk.copy_from_slice(&pat);
    }
    b.Unmap(0, None);
    let raw = b.as_raw() as usize;
    cache.push((pat, b, len));
    Some(raw)
}

unsafe fn fill(list: *mut c_void, va: u64, size: u64, pat: [u8; 16], unit: u64, what: &str) {
    static N: AtomicU64 = AtomicU64::new(0);
    if size == 0 || !size.is_multiple_of(unit) || size > MAX_FILL {
        return warn(&N, what, format_args!("size {size:#x} (a non-zero multiple of {unit} up to {MAX_FILL:#x} is filled)"));
    }
    // (in a GPU view: on its tiles, read back to the CPU view after the submit)
    super::super::bind::want_view(super::super::gpu_view_demand::Path::MemoryOp, va, size);
    let Some((d, off)) = real::uma_window_buffer_gpu(va as usize, size as usize) else {
        return warn(&N, what, format_args!("{va:#x} ({size:#x} bytes) is not in unified memory"));
    };
    let Some(src) = pattern_buffer(list, pat, size) else {
        return warn(&N, what, format_args!("no pattern buffer for {pat:x?}"));
    };
    note_write(list as usize, WriteProducer::InSegmentGpu, va, size);
    as_copy_dest(list, d, || copy_buffer_region(list, d, off, src, 0, size));
}

pub(super) fn pattern(bytes: &[u8]) -> [u8; 16] {
    let mut p = [0u8; 16];
    for (i, b) in p.iter_mut().enumerate() {
        *b = bytes[i % bytes.len()];
    }
    p
}

/// command list #61 FillMemoryWith32BitValueX(address, size, value)
pub(in crate::hle::d3d12x) unsafe extern "system" fn fill32_x(this: *mut c_void, va: u64, size: u64, value: u32) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Copy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    fill(this, va, size, pattern(&value.to_le_bytes()), 4, "FillMemoryWith32BitValueX");
}

/// command list #62 FillMemoryWith64BitValueX(address, size, value)
pub(in crate::hle::d3d12x) unsafe extern "system" fn fill64_x(this: *mut c_void, va: u64, size: u64, value: u64) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Copy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    fill(this, va, size, pattern(&value.to_le_bytes()), 8, "FillMemoryWith64BitValueX");
}

/// command list #63 FillMemoryWith128BitValueX(address, size, value*)
pub(in crate::hle::d3d12x) unsafe extern "system" fn fill128_x(this: *mut c_void, va: u64, size: u64, value: *const [u8; 16]) {
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Copy);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    if !value.is_null() {
        fill(this, va, size, value.read_unaligned(), 16, "FillMemoryWith128BitValueX");
    }
}

/// `UCL_IMM_BY_CPU=0`: a bottom-of-pipe immediate into a window the GPU has a copy of comes
/// back to the CPU's view with a copy, like the lists' other memory writes. Otherwise UCL stores
/// the value it was given there once the submission is done on the GPU. A retail title's CPU
/// waits on such cells; copied back, one of them held a value up to 46 frames old in the CPU's
/// view (and older than it had held before) while its GPU fence was reached.
fn imm_by_cpu() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_IMM_BY_CPU").map_or(true, |v| v.trim() != "0"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ImmWriteRoute {
    /// Record via `note_imm` (`<= 2` words, `UCL_IMM_BY_CPU=1`, read-back window).
    CpuStore,
    /// Record via `note_write` (`> 2` words, `UCL_IMM_BY_CPU=0`, or non-read-back window).
    GpuReadback,
}

/// Name any GPU-view tiles covered by an immediate write in `sparse::IMM_TILES` and return the
/// recording route (`CpuStore` vs `GpuReadback`). Naming depends only on `imm_naming`, `is_view`,
/// and non-zero length — never on word count (> 2 words) or `UCL_IMM_BY_CPU=0`, so every immediate
/// targeting a GPU view replaces any page view with a pool tile before the list executes.
#[inline]
pub(super) fn name_imm_write(
    va: u64,
    words_len: usize,
    imm_naming: bool,
    is_view: bool,
    imm_by_cpu_on: bool,
    reads_back: bool,
) -> ImmWriteRoute {
    let len = words_len.saturating_mul(4);
    if super::super::sparse::should_name_imm_tile(imm_naming, is_view, len) {
        super::super::sparse::note_imm_tiles(va as usize, len);
    }
    if words_len <= 2 && imm_by_cpu_on && reads_back {
        ImmWriteRoute::CpuStore
    } else {
        ImmWriteRoute::GpuReadback
    }
}

/// Values written by the GPU at `va` (WriteBufferImmediate: MARKER_IN = when the command is
/// reached, MARKER_OUT = when the work before it is done).
pub(super) unsafe fn write(list: *mut c_void, va: u64, words: &[u32], mode: D3D12_WRITEBUFFERIMMEDIATE_MODE, what: &str) {
    super::super::submit_markers::note_op(list, super::super::submit_markers::OpKind::WriteImm);
    static N: AtomicU64 = AtomicU64::new(0);
    let n = 4 * words.len() as u64;
    if !va.is_multiple_of(n) {
        return warn(&N, what, format_args!("{va:#x} is not {n}-byte aligned"));
    }
    // (in a GPU view: on its tiles, and the CPU view gets the value after the submit)
    super::super::sparse::note_tile_write(list as usize, va, n);
    super::super::bind::want_view(super::super::gpu_view_demand::Path::MemoryOp, va, n);
    let (Some((d, _)), Some(at)) = (real::uma_window_buffer_gpu(va as usize, n as usize), real::uma_va_of(va as usize)) else {
        // the title's own memory: written by the CPU once the GPU is there (never a GPU view)
        if super::super::cpu_writes::writable(va as usize, n as usize) {
            if LISTS
                .with_if_present(list as usize, |s| {
                    s.note_write(WriteProducer::CpuAfterSegment, va, n);
                    s.cpu_writes.push(super::super::cpu_writes::Write::Immediate(va as usize, words.to_vec()));
                })
                .is_some()
            {
                return;
            }
        }
        return warn(&N, what, format_args!("{va:#x} is not in unified memory"));
    };
    // Name GPU-view tiles for any immediate write (including > 2 words and `UCL_IMM_BY_CPU=0`)
    // right after destination resolution; short-circuits on one relaxed load when naming is off.
    let naming_on = super::super::sparse::imm_naming_enabled();
    let is_view = naming_on && super::super::gpu_view_demand::is_view(va);
    let route = name_imm_write(va, words.len(), naming_on, is_view, imm_by_cpu(), read_back(va));
    // into a window the GPU only has a copy of: the CPU's view gets the value from UCL
    if route == ImmWriteRoute::CpuStore {
        let value = words.iter().enumerate().fold(0u64, |v, (i, &w)| v | (w as u64) << (32 * i));
        // a counter the title's queues write in turn (a `SyncCell` whose values only rose): a list
        // that runs late does not take the CPU's view of it back (`sparse::IMM_KEEP_MAX`)
        let counter = words.len() == 2 && SYNC_GRAPH.lock().unwrap().as_ref().and_then(|g| g.cells.get(&cpu_at(va))).is_some_and(|c| !c.non_monotonic && c.recorded_max != 0);
        let bytes = n as u8 | if counter { super::super::sparse::IMM_KEEP_MAX } else { 0 };
        LISTS.with(list as usize, |s| s.note_imm(va, value, bytes));
    } else {
        note_write(list as usize, WriteProducer::InSegmentGpu, va, n);
    }
    let params: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = words.iter().enumerate().map(|(i, &w)| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + 4 * i as u64, Value: w }).collect();
    let modes = vec![mode; words.len()];
    type F = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, *const D3D12_WRITEBUFFERIMMEDIATE_MODE);
    super::super::bind::mark_uav_dirty(list);
    as_copy_dest(list, d, || pc::<F>(list, PC_WRITE_BUFFER_IMMEDIATE)(list, params.len() as u32, params.as_ptr(), modes.as_ptr()));
}

/// timestamp queries (one heap per device, used round-robin) and a lazily created READBACK
/// buffer for timestamps targeting memory outside unified memory
struct TimestampPool {
    heap: ID3D12QueryHeap,
    /// `(buffer, mapped_base)` of `TIMESTAMP_SLOTS * 8` bytes in a READBACK heap
    readback: Option<(ID3D12Resource, usize)>,
}

// SAFETY: D3D12 query heaps and resources are free-threaded COM objects; the persistent
// readback mapping lives as long as `readback` is held.
unsafe impl Send for TimestampPool {}

static TIMESTAMPS: Mutex<Option<HashMap<usize, TimestampPool>>> = Mutex::new(None);

const TIMESTAMP_SLOTS: u32 = 4096;

static NEXT_TIMESTAMP: AtomicU32 = AtomicU32::new(0);

unsafe fn ensure_timestamp_readback(dev: &ID3D12Device, pool: &mut TimestampPool) -> Option<(ID3D12Resource, usize)> {
    if let Some((ref buf, base)) = pool.readback {
        return Some((buf.clone(), base));
    }
    let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let rd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: TIMESTAMP_SLOTS as u64 * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut rb: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).ok()?;
    let rb = rb?;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    rb.Map(0, None, Some(&mut ptr)).ok()?;
    if ptr.is_null() {
        return None;
    }
    let base = ptr as usize;
    pool.readback = Some((rb.clone(), base));
    Some((rb, base))
}

/// The GPU timestamp (the PC queue's ticks) written at `va` when the work before it is done.
unsafe fn timestamp(list: *mut c_void, va: u64, what: &str) {
    static N: AtomicU64 = AtomicU64::new(0);
    let ty = list_type(list);
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return warn(&N, what, format_args!("a timestamp on a type-{} list", ty.0));
    }
    if !va.is_multiple_of(8) {
        return warn(&N, what, format_args!("{va:#x} is not 8-byte aligned"));
    }
    // (in a GPU view: resolved into its tile, read back to the CPU view after the submit)
    super::super::sparse::note_tile_write(list as usize, va, 8);
    super::super::bind::want_view(super::super::gpu_view_demand::Path::MemoryOp, va, 8);
    let uma_dst = real::uma_window_buffer_gpu(va as usize, 8);
    if uma_dst.is_none() && !super::super::cpu_writes::writable(va as usize, 8) {
        return warn(&N, what, format_args!("{va:#x} is not in unified memory"));
    }
    let Some(dev) = device_of(list) else { return };
    let (heap, readback) = {
        let mut m = TIMESTAMPS.lock().unwrap();
        let m = m.get_or_insert_with(HashMap::new);
        let pool = match m.entry(dev.as_raw() as usize) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let mut h: Option<ID3D12QueryHeap> = None;
                let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: TIMESTAMP_SLOTS, NodeMask: 0 };
                match dev.CreateQueryHeap(&desc, &mut h) {
                    Ok(()) if h.is_some() => slot.insert(TimestampPool { heap: h.unwrap(), readback: None }),
                    _ => return warn(&N, what, format_args!("no timestamp query heap")),
                }
            }
        };
        let rb = if uma_dst.is_none() {
            match ensure_timestamp_readback(&dev, pool) {
                Some(rb) => Some(rb),
                None => return warn(&N, what, format_args!("no timestamp readback buffer")),
            }
        } else {
            None
        };
        (pool.heap.as_raw() as usize, rb)
    };
    let i = NEXT_TIMESTAMP.fetch_add(1, Ordering::Relaxed) % TIMESTAMP_SLOTS;
    type Resolve = unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32, u32, usize, u64);
    if let Some((d, off)) = uma_dst {
        note_write(list as usize, WriteProducer::InSegmentGpu, va, 8);
        super::super::bind::mark_uav_dirty(list);
        pc::<unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32)>(list, PC_END_QUERY)(list, heap, D3D12_QUERY_TYPE_TIMESTAMP, i);
        as_copy_dest(list, d, || pc::<Resolve>(list, PC_RESOLVE_QUERY_DATA)(list, heap, D3D12_QUERY_TYPE_TIMESTAMP, i, 1, d, off));
    } else if let Some((rb, base)) = readback {
        // Queue the CPU copy only if the list is tracked; otherwise avoid emitting an unused resolve.
        let rb_raw = rb.as_raw() as usize;
        let off = i as u64 * 8;
        let mut rb_opt = Some(rb);
        let tracked = LISTS
            .with_if_present(list as usize, |s| {
                s.note_write(WriteProducer::CpuAfterSegment, va, 8);
                s.cpu_writes.push(super::super::cpu_writes::Write::ReadbackU64 {
                    va: va as usize,
                    src: base + off as usize,
                    _buf: rb_opt.take().unwrap(),
                });
            })
            .is_some();
        if !tracked {
            drop(rb_opt);
            return warn(&N, what, format_args!("{va:#x} is not in unified memory"));
        }
        super::super::bind::mark_uav_dirty(list);
        pc::<unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32)>(list, PC_END_QUERY)(list, heap, D3D12_QUERY_TYPE_TIMESTAMP, i);
        pc::<Resolve>(list, PC_RESOLVE_QUERY_DATA)(list, heap, D3D12_QUERY_TYPE_TIMESTAMP, i, 1, rb_raw, off);
    }
}

/// command list #69 Write32BitValueBottomOfPipeX(address, value, flush, flags)
///
/// # Safety
/// `this` must be a valid adopted `ID3D12GraphicsCommandList` pointer.
pub unsafe extern "system" fn write32_bottom_x(this: *mut c_void, va: u64, value: u32, _flush: u32, flags: u32) {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    record_write_trace(this, va, value as u64, flags, "W32B");
    write(this, va, &[value], D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT, "Write32BitValueBottomOfPipeX");
}

/// command list #70 Write64BitValueBottomOfPipeX(address, value, flush, flags)
pub(in crate::hle::d3d12x) unsafe extern "system" fn write64_bottom_x(this: *mut c_void, va: u64, value: u64, _flush: u32, flags: u32) {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListCopy);
    const W: &str = "Write64BitValueBottomOfPipeX";
    record_write_trace(this, va, value, flags, "W64B");
    if flags & BOTTOM_TIMESTAMPS != 0 {
        return timestamp(this, va, W);
    }
    note_write64_recorded(this, va, value);
    write(this, va, &[value as u32, (value >> 32) as u32], D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT, W);
}

/// command list #88 Write32BitValueTopOfPipeX(address, value, flags)
pub(in crate::hle::d3d12x) unsafe extern "system" fn write32_top_x(this: *mut c_void, va: u64, value: u32, flags: u32) {
    record_write_trace(this, va, value as u64, flags, "W32T");
    write(this, va, &[value], D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN, "Write32BitValueTopOfPipeX");
}

/// command list #89 Write64BitValueTopOfPipeX(address, value, flags)
pub(in crate::hle::d3d12x) unsafe extern "system" fn write64_top_x(this: *mut c_void, va: u64, value: u64, flags: u32) {
    const W: &str = "Write64BitValueTopOfPipeX";
    record_write_trace(this, va, value, flags, "W64T");
    if flags & TOP_TIMESTAMPS != 0 {
        return timestamp(this, va, W);
    }
    note_write64_recorded(this, va, value);
    write(this, va, &[value as u32, (value >> 32) as u32], D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN, W);
}

/// command list #90 Write32BitValueBottomOfShaderX(address, value, stage)
pub(in crate::hle::d3d12x) unsafe extern "system" fn write32_bottom_of_shader_x(this: *mut c_void, va: u64, value: u32, stage: u32) {
    record_write_trace(this, va, value as u64, stage, "W32S");
    write(this, va, &[value], D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT, "Write32BitValueBottomOfShaderX");
}
