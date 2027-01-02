//! Where the title's buffers and committed textures go in unified memory.
use super::*;

/// Console buffer → a placed resource in the unified memory heap, so its console address is
/// what the recompiled shaders read through `mem`. None: not placed (fall back to committed).
/// A committed texture of console code: on the console its memory is unified memory too –
/// titles write it through its GPU address (game C clears one with memset). It gets memory
/// of the console's size (XG; the PC's where XG has no model) and is created as a texture at
/// that address (`device_x::create_placed_resource_x`: kept in step with the memory where XG
/// lays it out); GetGPUVirtualAddress returns the address. The memory is the coherent
/// window's, as long as it keeps `COHERENT_KEPT` free; beyond that the texture is a plain PC
/// one (None). Game D's 2.2 GB of committed textures filled the 512 MB window in its
/// first second, leaving no room for readback heaps. (In the sparse windows instead, game C
/// rendered black – not understood yet.)
/// bytes of the coherent window committed textures leave free: readback / write-back heaps
/// and buffers, UCL's blocks outside its arena pool
const COHERENT_KEPT: usize = 128 << 20;

pub(super) unsafe fn place_console_texture(this: *mut c_void, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let u = crate::gpu::uma::get()?;
    if ppv.is_null() || !crate::gpu::shader::readable(desc, 0x38) {
        return None;
    }
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    if !(2..=4).contains(&u32::from_le_bytes(x[0..4].try_into().unwrap())) {
        return None;
    }
    let (size, align) = match crate::hle::xg::Texture::new(&x) {
        Ok(t) if t.size() > 0 => (t.size(), t.alignment()),
        _ => {
            type F = unsafe extern "system" fn(*mut c_void, *mut [u64; 2], u32, u32, *const [u8; 0x38]) -> *mut [u64; 2];
            let pc: F = std::mem::transmute(orig_fn(this, 25));
            let mut d = super::super::device_x::pc_resource_desc_for_device(this, &x);
            let mut r = [0u64; 2];
            pc(this, &mut r, 0, 1, &d);
            if r[0] == u64::MAX {
                let f = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
                if (f & 6) == 6 {
                    d[0x30..0x34].copy_from_slice(&(f & !4).to_le_bytes());
                    pc(this, &mut r, 0, 1, &d);
                }
            }
            (r[0], r[1])
        }
    };
    if size == 0 || size == u64::MAX {
        return None;
    }
    let align = (align as usize).max(0x1_0000);
    let bytes = (size as usize).div_ceil(align) * align;
    if u.size().saturating_sub(u.used()) < bytes + COHERENT_KEPT {
        static FULL_WARN: AtomicU64 = AtomicU64::new(0);
        if FULL_WARN.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!(
                "D3D12.X: coherent UMA full for committed texture ({} KB needed, {} / {} MB used, {} MB kept) – falling back to PC texture (raise coherent_mb / UCL_COHERENT_MB)",
                bytes >> 10,
                u.used() >> 20,
                u.size() >> 20,
                COHERENT_KEPT >> 20
            );
        }
        return None;
    }
    let p = u.alloc(bytes, align)? as usize;
    let hr = super::super::device_x::create_placed_resource_x(this, p as u64, desc as *const u8, state as u32, clear as *const c_void, riid, ppv);
    if hr < 0 || (*ppv).is_null() {
        u.free(p);
        return None;
    }
    record_uma_buffer(*ppv as usize, p, size as usize, true);
    Some(hr)
}

/// Largest single `D3D12_HEAP_TYPE_READBACK` allocation kept on the coherent window; larger
/// ones spill to sparse VRAM so one big readback heap/buffer cannot exhaust coherent headroom.
pub(super) const COHERENT_READBACK_MAX: usize = 64 << 20;
/// Largest single `D3D12_HEAP_TYPE_CUSTOM` + `WRITE_BACK` `COPY_DEST` buffer kept on coherent RAM.
pub(super) const COHERENT_CUSTOM_WB_MAX: usize = 16 << 20;
/// Largest single `D3D12_HEAP_TYPE_UPLOAD` allocation kept on a non-shadowed coherent window
/// under Wine (where software write-watch on sparse windows triggers per-page `mprotect` and
/// `SIGSEGV` faults on every CPU upload). Larger allocations or excess pressure spill cleanly to
/// sparse VRAM while preserving `COHERENT_KEPT` headroom for UCL arenas and readbacks.
pub(super) const COHERENT_UPLOAD_MAX: usize = 64 << 20;

/// bytes of the coherent window readback heaps and buffers leave free (UCL's blocks outside its
/// arena pool)
const COHERENT_FLOOR: usize = 16 << 20;

/// A block of `size` bytes from `u` that one heap holds (`heap_of(p)`). A block across two
/// segments of a mixed window has none: it is held while the next fit is tried (which then starts
/// past it), and given back either way.
fn alloc_in_one_heap<T>(u: &crate::gpu::uma::Uma, size: usize, heap_of: impl Fn(usize) -> Option<T>) -> Option<(usize, T)> {
    let mut held = Vec::new();
    let found = loop {
        let Some(p) = u.alloc(size, 0x1_0000).map(|a| a as usize) else { break None };
        if let Some(h) = heap_of(p) {
            break Some((p, h));
        }
        held.push(p);
        if held.len() == 4 {
            break None;
        }
    };
    for p in held {
        u.free(p);
    }
    found
}

/// Whether a readback heap / buffer of `rounded` bytes may take coherent memory. The room
/// committed textures leave (`COHERENT_KEPT`) is kept for these: with the textures at that
/// limit (game D's), a second 128 MB of headroom sent every readback buffer to the
/// sparse windows.
pub(super) fn has_coherent_headroom(u: &crate::gpu::uma::Uma, rounded: usize) -> bool {
    u.size().saturating_sub(u.used()) >= COHERENT_FLOOR.min(u.size() / 8).saturating_add(rounded)
}

/// Upload allocations keep the full `COHERENT_KEPT` reserve untouched for UCL's own arenas,
/// textures, and readback buffers.
pub(super) fn has_coherent_upload_headroom(u: &crate::gpu::uma::Uma, rounded: usize) -> bool {
    u.size().saturating_sub(u.used()) >= COHERENT_KEPT.saturating_add(rounded)
}

/// Sparse-backed buffers whose `Map(0, NULL, ...)` should read back their full range from VRAM
/// (readback buffers that spilled to sparse VRAM or `COPY_DEST` buffers in `CUSTOM + WRITE_BACK`).
pub(super) static SPARSE_READBACK: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

pub(super) fn note_sparse_readback(res: usize) {
    SPARSE_READBACK.lock().unwrap().get_or_insert_with(HashSet::new).insert(res);
}

/// Whether `props` asks for CPU-cached readback memory. On Xbox UMA, `D3D12_HEAP_TYPE_CUSTOM`
/// with `D3D12_CPU_PAGE_PROPERTY_WRITE_BACK` is the general CPU-cached graphics pool (used for
/// hundreds of MB of VBs/IBs/CBs/UAVs), so only explicit `D3D12_HEAP_TYPE_READBACK` heaps — or
/// small non-UAV `COPY_DEST` buffers — stay in the 512 MB coherent window.
pub(super) fn is_coherent_readback_buffer(props: &D3D12_HEAP_PROPERTIES, state: u32, flags: D3D12_RESOURCE_FLAGS, bytes: usize) -> bool {
    if props.Type == D3D12_HEAP_TYPE_READBACK {
        return bytes <= COHERENT_READBACK_MAX;
    }
    props.Type == D3D12_HEAP_TYPE_CUSTOM
        && props.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
        && state == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32
        && (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0
        && bytes <= COHERENT_CUSTOM_WB_MAX
}

/// Whether an explicit `D3D12_HEAP_TYPE_UPLOAD` buffer should use a non-shadowed coherent UMA
/// window under Wine instead of write-watched sparse VRAM.
pub(super) fn is_coherent_upload_buffer(props: &D3D12_HEAP_PROPERTIES, flags: D3D12_RESOURCE_FLAGS, bytes: usize, under_wine: bool, shadowed: bool) -> bool {
    under_wine
        && !shadowed
        && props.Type == D3D12_HEAP_TYPE_UPLOAD
        && (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0
        && bytes <= COHERENT_UPLOAD_MAX
}

pub(super) fn is_cpu_readback_buffer(props: &D3D12_HEAP_PROPERTIES, state: u32, flags: D3D12_RESOURCE_FLAGS) -> bool {
    props.Type == D3D12_HEAP_TYPE_READBACK
        || (props.Type == D3D12_HEAP_TYPE_CUSTOM
            && props.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
            && state == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32
            && (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0)
}

pub(in crate::hle::d3d12x) fn insert_uma_buffer(res: usize, p: usize, bytes: usize, owned: bool) {
    forget_pc_buffer_va(res);
    crate::hle::kernelx::window_use::buffer(p, bytes, owned);
    record_uma_buffer(res, p, bytes, owned);
}

unsafe fn place_console_buffer_sparse(this: *mut c_void, d: &D3D12_RESOURCE_DESC, bytes: usize, state: u32, readback_on_null_map: bool, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let (p, _) = super::super::sparse::alloc(bytes, 0x1_0000)?;
    if let Some((hr, delta)) = placing_uma_buffer(|| super::super::sparse::place_buffer(this, p, d, state, riid, ppv)) {
        insert_uma_buffer(*ppv as usize, p, bytes, true);
        if delta != 0 {
            BUFFER_DELTA.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, delta as u64);
        }
        if readback_on_null_map {
            note_sparse_readback(*ppv as usize);
        }
        return Some(hr);
    }
    super::super::sparse::free(p);
    None
}

fn uma_shadowed() -> bool {
    crate::gpu::uma::get().is_some_and(|u| u.shadowed())
}

/// Sanitize a console buffer description and initial state for placement in a coherent
/// cross-adapter UMA heap (`OpenExistingHeapFromAddress`).
pub(super) fn sanitize_coherent_buffer(desc: &D3D12_RESOURCE_DESC, state: usize, cross_adapter: bool) -> (D3D12_RESOURCE_DESC, u32) {
    let mut d = *desc;
    d.Flags = D3D12_RESOURCE_FLAGS(d.Flags.0 & 0xFF);
    // a shadowed window's heap is video memory, not a cross-adapter heap over process memory;
    // nor is a driver heap (`uma_driver`)
    if cross_adapter && !uma_shadowed() {
        d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
    }
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Alignment = 0;
    (d, state as u32 & PC_RESOURCE_STATES)
}

pub(super) unsafe fn place_console_buffer(this: *mut c_void, props: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let u = crate::gpu::uma::get()?;
    if UMA_BUFFER.lock().unwrap().is_empty() || ppv.is_null() {
        return None;
    }
    let d: D3D12_RESOURCE_DESC = std::ptr::read(desc as *const D3D12_RESOURCE_DESC);
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || d.Width == 0 {
        return None;
    }
    let bytes = d.Width as usize;
    let st = state as u32 & PC_RESOURCE_STATES;
    let heap_props = (props != 0 && crate::gpu::shader::readable(props, std::mem::size_of::<D3D12_HEAP_PROPERTIES>()))
        .then(|| std::ptr::read_unaligned(props as *const D3D12_HEAP_PROPERTIES));
    let rounded = (bytes + 0xFFFF) & !0xFFFF;
    let prefer_coherent_rb = heap_props.as_ref().is_some_and(|hp| is_coherent_readback_buffer(hp, st, d.Flags, bytes))
        && has_coherent_headroom(u, rounded);
    let prefer_coherent_upload = heap_props
        .as_ref()
        .is_some_and(|hp| is_coherent_upload_buffer(hp, d.Flags, bytes, crate::util::under_wine(), u.shadowed()))
        && has_coherent_upload_headroom(u, rounded);
    let prefer_coherent = prefer_coherent_rb || prefer_coherent_upload;
    let readback_on_null_map = heap_props.as_ref().is_some_and(|hp| is_cpu_readback_buffer(hp, st, d.Flags));
    // Non-readback (and general CUSTOM+WRITE_BACK) committed console buffers live in sparse VRAM
    // windows; small genuine readback buffers (and, under Wine with a non-shadowed coherent
    // window, small explicit UPLOAD buffers) prefer coherent committed RAM, spilling to sparse.
    if !prefer_coherent && u.has_sparse() {
        if let Some(hr) = place_console_buffer_sparse(this, &d, bytes, st, readback_on_null_map, riid, ppv) {
            return Some(hr);
        }
    }
    let heap_of = |p: usize| u.window_of(p).and_then(|k| uma_heap_for(k, p - u.window(k).0, rounded).map(|h| (k, h)));
    let Some((p, (k, (heap, heap_off)))) = alloc_in_one_heap(u, rounded, heap_of) else {
        if prefer_coherent && u.has_sparse() {
            return place_console_buffer_sparse(this, &d, bytes, st, readback_on_null_map, riid, ppv);
        }
        return None;
    };
    // the heap from OpenExistingHeapFromAddress is cross-adapter: row-major + sanitized flags & state
    let (cd, cst) = sanitize_coherent_buffer(&d, state, !u.is_driver_window(k));
    let hr = placing_uma_buffer(|| dev_create_placed_resource(this, heap, heap_off, &cd as *const _ as usize, cst as usize, clear, riid, ppv));
    if hr < 0 || (*ppv).is_null() {
        u.free(p);
        if prefer_coherent && u.has_sparse() {
            if let Some(sparse_hr) = place_console_buffer_sparse(this, &d, bytes, st, readback_on_null_map, riid, ppv) {
                return Some(sparse_hr);
            }
        }
        static ONCE: AtomicU64 = AtomicU64::new(0);
        if ONCE.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::xlog_warn!("console buffer in UMA: CreatePlacedResource {hr:#x} – keeping a separate resource (the shader will not see it)");
        }
        return None;
    }
    insert_uma_buffer(*ppv as usize, p, bytes, true);
    // a readback buffer in a shadowed window: what the GPU copied into it is in video memory
    if readback_on_null_map && u.shadowed() {
        note_sparse_readback(*ppv as usize);
    }
    // Map must hand out the same memory the shaders read (checked once)
    static CHECKED: AtomicU64 = AtomicU64::new(0);
    if CHECKED.fetch_add(1, Ordering::Relaxed) == 0 {
        let raw = *ppv;
        if let Some(r) = ID3D12Resource::from_raw_borrowed(&raw) {
            let mut m: *mut c_void = std::ptr::null_mut();
            if r.Map(0, None, Some(&mut m)).is_ok() {
                r.Unmap(0, None);
                if m as usize != p {
                    crate::xlog_warn!("console buffer in UMA: Map returns {m:?}, not {p:#x} – CPU writes will not reach the console address");
                } else {
                    crate::xlog_info!("console buffers in UMA: Map = console address ({p:#x})");
                }
            }
        }
    }
    Some(hr)
}

/// Where a buffer of `bytes` the title places at `va` goes in unified memory: (its window, whether
/// it lies over the window's tiles – a sparse window, or a view window holding a GPU view of the
/// title's memory – rather than in the window's heap). None: not in a window, or past its end. A
/// buffer in a GPU view may run on into the next view windows (the view is one range across them,
/// `sparse::place_buffer` maps the tiles of each); any other may not.
pub(super) fn title_buffer_window(u: &crate::gpu::uma::Uma, va: usize, bytes: usize) -> Option<(usize, bool)> {
    let k = u.window_of(va)?;
    let (base, size) = u.window(k);
    if bytes == 0 {
        return None;
    }
    if u.is_view_window(k) {
        let last = u.window_of(va.checked_add(bytes - 1)?)?;
        return (k..=last).all(|j| u.is_view_window(j)).then_some((k, true));
    }
    if va - base + bytes > size {
        return None;
    }
    Some((k, u.is_sparse_window(k)))
}

/// Error from `map_mixed_buffer_tiles`: `timed_out` means the GPU queue may still reference `res`.
struct MapTileError {
    msg: String,
    timed_out: bool,
}

/// Map a reserved buffer's 64 KiB tiles onto the heaps of a `mixed:` coherent window's segments.
unsafe fn map_mixed_buffer_tiles(device: &ID3D12Device, res: &ID3D12Resource, spans: &[(u32, u32, u32, usize)]) -> Result<(), MapTileError> {
    struct MapQueue {
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        next: u64,
    }
    static QUEUES: Mutex<Option<BTreeMap<usize, MapQueue>>> = Mutex::new(None);
    let dev_key = device.as_raw() as usize;
    let mut g = QUEUES.lock().unwrap();
    let map = g.get_or_insert_with(BTreeMap::new);
    let entry = if let Some(q) = map.get_mut(&dev_key) {
        q
    } else {
        let queue: ID3D12CommandQueue = super::super::title_textures::own_work(|| {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        })
        .map_err(|e| MapTileError { msg: format!("CreateCommandQueue: {e}"), timed_out: false })?;
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .map_err(|e| MapTileError { msg: format!("CreateFence: {e}"), timed_out: false })?;
        map.entry(dev_key).or_insert(MapQueue { queue, fence, next: 0 })
    };
    for &(res_tile, heap_tile, tile_count, heap_raw) in spans {
        let hraw = heap_raw as *mut c_void;
        let Some(heap) = ID3D12Heap::from_raw_borrowed(&hraw) else {
            return Err(MapTileError { msg: format!("invalid mixed segment heap handle {heap_raw:#x}"), timed_out: false });
        };
        let coord = D3D12_TILED_RESOURCE_COORDINATE { X: res_tile, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: tile_count, UseBox: false.into(), ..Default::default() };
        let flag = D3D12_TILE_RANGE_FLAG_NONE;
        super::send_tile_mapping(&entry.queue, || {
            entry.queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                heap,
                1,
                Some(&flag),
                Some(&heap_tile),
                Some(&tile_count),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
    }
    entry.next = entry.next.wrapping_add(1);
    let val = entry.next;
    entry.queue.Signal(&entry.fence, val).map_err(|e| MapTileError { msg: format!("Signal: {e}"), timed_out: false })?;
    crate::gpu::fence::wait(&entry.fence, val, device, None, 2000).map_err(|e| MapTileError {
        timed_out: matches!(e, crate::gpu::fence::FenceError::Timeout(_)),
        msg: format!("tile mapping wait: {e}"),
    })?;
    Ok(())
}

/// Create and tile-map a reserved buffer across 2+ segments of a `mixed:` coherent window.
/// Shared directly by `place_at_title_address` and the unit test so the full registration path
/// (`console_buffer`, `BUFFER_DELTA`, `window_use::buffer`) is exercised verbatim.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn place_spanning_buffer(
    this: *mut c_void,
    va: usize,
    k: usize,
    d: &D3D12_RESOURCE_DESC,
    state: u32,
    writable: bool,
    spans: &[(u32, u32, u32, usize)],
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    let start = va & !0xFFFF;
    let delta = va - start;
    let bytes = d.Width as usize;
    let full_len = delta + bytes;
    let mut rd = *d;
    rd.Width = full_len as u64;
    rd.Alignment = 0;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // Reserved buffers only accept NONE or ALLOW_UNORDERED_ACCESS (strip console flags and ALLOW_CROSS_ADAPTER).
    rd.Flags &= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if state & (D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32 | D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32) != 0 {
        rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    let hr = placing_uma_buffer(|| dev_create_reserved_resource(this, &rd as *const _ as usize, state as usize, 0, riid, ppv));
    if hr < 0 || ppv.is_null() || (*ppv).is_null() {
        crate::xlog_error!(
            "D3D12.X: mixed-cut UMA buffer at {va:#x} ({bytes:#x} bytes, window {k}, {} segments) CreateReservedResource failed ({hr:#x}) – falling back to a resource of its own",
            spans.len()
        );
        return None;
    }
    let mapped = (|| -> Result<(), MapTileError> {
        let dev = ID3D12Device::from_raw_borrowed(&this).ok_or_else(|| MapTileError { msg: "invalid device handle".into(), timed_out: false })?;
        let res = ID3D12Resource::from_raw_borrowed(&*ppv).ok_or_else(|| MapTileError { msg: "invalid reserved buffer handle".into(), timed_out: false })?;
        map_mixed_buffer_tiles(dev, res, spans)
    })();
    if let Err(e) = mapped {
        crate::xlog_error!(
            "D3D12.X: mixed-cut UMA buffer at {va:#x} ({bytes:#x} bytes, window {k}, {} segments) tile mapping failed ({}) – falling back to a resource of its own",
            spans.len(),
            e.msg
        );
        let raw = *ppv;
        *ppv = std::ptr::null_mut();
        if !e.timed_out {
            drop(ID3D12Resource::from_raw(raw));
        }
        return None;
    }
    crate::hle::kernelx::window_use::buffer(va, bytes, writable);
    insert_uma_buffer(*ppv as usize, va, bytes, false);
    if delta != 0 {
        BUFFER_DELTA.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, delta as u64);
    }
    static SPANNING_N: AtomicU64 = AtomicU64::new(0);
    let n = SPANNING_N.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_info!(
            "D3D12.X: mixed-cut UMA buffer at {va:#x} ({bytes:#x} bytes, window {k}, {} segments, delta {delta}) placed as reserved tile-mapped buffer (#{n})",
            spans.len()
        );
    }
    Some(hr)
}

/// A buffer the title places at its own address (CreatePlacedResourceX): at a placement
/// boundary (64 KiB) in unified memory it is that memory, placed in the window's heap; the
/// title's allocation stays the title's. When a buffer crosses a `mixed:` coherent window's
/// segment cut, it is backed by a reserved buffer whose 64 KiB tiles are mapped to each segment's
/// heap (`uma_heaps_spanning`).
pub(in crate::hle::d3d12x) unsafe fn place_at_title_address(this: *mut c_void, va: usize, desc: &[u8; 0x38], state: u32, clear: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let u = crate::gpu::uma::get()?;
    let mut d: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(desc.as_ptr() as *const D3D12_RESOURCE_DESC);
    let bytes = d.Width as usize;
    let Some((k, tiles)) = title_buffer_window(u, va, bytes) else {
        if u.window_of(va).is_some_and(|wk| !u.is_sparse_window(wk) && !u.is_view_window(wk)) {
            crate::xlog_error!(
                "D3D12.X: coherent UMA buffer at {va:#x} ({bytes:#x} bytes) did not fit its window – falling back to a resource of its own"
            );
        }
        return None;
    };
    let base = u.window(k).0;
    // a placed PC buffer starts at 64 KiB: one at another address starts below it and UCL adds
    // the difference where PC methods take an offset into it (`buffer_delta`)
    let start = va & !0xFFFF;
    let delta = va - start;
    // the title's own memory (a sparse window), or a GPU view of it: a resource over the window's
    // video-memory tiles (a GPU view's show its CPU view), so its GPU address is the title's and
    // what reads it (indirect arguments, copies, vertex buffers) reads the title's bytes
    if tiles {
        let view = super::super::gpu_view_demand::want(super::super::gpu_view_demand::Path::PlacedBuffer, va as u64, bytes as u64);
        let Some((hr, delta)) = placing_uma_buffer(|| super::super::sparse::place_buffer(this, va, &d, state, riid, ppv)) else {
            if view {
                static ONCE: AtomicU64 = AtomicU64::new(0);
                if ONCE.fetch_add(1, Ordering::Relaxed) == 0 {
                    crate::xlog_warn!("D3D12.X: a buffer at GPU-view address {va:#x} ({bytes:#x} bytes) is not over its tiles – a resource of its own (the GPU does not see the title's bytes there)");
                }
            }
            return None;
        };
        insert_uma_buffer(*ppv as usize, va, bytes, false);
        if delta != 0 {
            BUFFER_DELTA.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, delta as u64);
        }
        return Some(hr);
    }
    let writable = d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let full_len = delta + bytes;
    if let Some((heap, heap_off)) = uma_heap_for(k, start - base, full_len) {
        if !u.shadowed() && !u.is_driver_window(k) {
            d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
        }
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        d.Alignment = 0;
        d.Width = full_len as u64;
        let hr = placing_uma_buffer(|| dev_create_placed_resource(this, heap, heap_off, &d as *const _ as usize, state as usize, clear as usize, riid, ppv));
        if hr < 0 || (*ppv).is_null() {
            crate::xlog_error!(
                "D3D12.X: coherent UMA buffer at {va:#x} ({bytes:#x} bytes, window {k}) CreatePlacedResource failed ({hr:#x}) – falling back to a resource of its own"
            );
            return None;
        }
        crate::hle::kernelx::window_use::buffer(va, bytes, writable);
        insert_uma_buffer(*ppv as usize, va, bytes, false);
        if delta != 0 {
            BUFFER_DELTA.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, delta as u64);
        }
        return Some(hr);
    }
    let Some(spans) = uma_heaps_spanning(k, start - base, full_len) else {
        crate::xlog_error!(
            "D3D12.X: coherent UMA buffer at {va:#x} ({bytes:#x} bytes, window {k}) has no covering heap segment(s) – falling back to a resource of its own"
        );
        return None;
    };
    place_spanning_buffer(this, va, k, &d, state, writable, &spans, riid, ppv)
}

/// buffers placed below their console address: resource → bytes before it
pub(super) static BUFFER_DELTA: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// Where offset 0 of a console buffer is in its PC resource (0 for most).
pub fn buffer_delta(res: usize) -> u64 {
    BUFFER_DELTA.lock().unwrap().as_ref().and_then(|m| m.get(&res).copied()).unwrap_or(0)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_buffer_delta(res: usize, delta: Option<u64>) {
    let mut g = BUFFER_DELTA.lock().unwrap();
    match delta {
        Some(d) => {
            g.get_or_insert_with(HashMap::new).insert(res, d);
        }
        None => {
            if let Some(m) = g.as_mut() {
                m.remove(&res);
            }
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_console_buffer(res: usize, entry: Option<(usize, usize)>) {
    match entry {
        Some((p, n)) => record_uma_buffer(res, p, n, false),
        None => remove_test_uma_buffer(res),
    }
}

#[cfg(test)]
mod uma_heap_tests;
