//! Console textures from console memory → PC textures. On the console a texture is the
//! memory a T# points at: the title writes it already tiled (GFX10 swizzle, mip chain and
//! slices as addrlib lays them out – its archives store textures that way) and samples it
//! directly. A PC texture has an opaque layout, so every mip level of every slice is detiled
//! (`tiling::Chain`) into a D3D12 subresource and copied in. SW_LINEAR resources use
//! the GFX10 256-byte row, level and slice alignment directly.
//!
//! 2D textures, arrays and cubes, 3D textures (thick and thin modes) and linear ones, the _X
//! modes with the console's pipe configuration (`console_pipes`). What is not here yet: MSAA,
//! and the binding to the console API that creates textures in title memory (and tells when
//! the title rewrote one) – that comes with the game executable.

use super::desc::{self, Image, ImageType};
use super::fence;
use super::tiling::{self, Chain, PipeConfig};
use windows::Win32::Graphics::Direct3D12::*;

/// Pipes / packers of the console's GB_ADDR_CONFIG – only the XOR (_X) modes depend on it.
/// From the console's own layout library: every texel of every mode matches with 32 pipes /
/// 8 packers by default (Series X), 8 pipes / 4 packers with its hardware version 4 (taken
/// to be Series S).
pub const CONSOLE_PIPES: PipeConfig = PipeConfig { pipes_log2: 5, pkrs_log2: 3 };
pub const SERIES_S_PIPES: PipeConfig = PipeConfig { pipes_log2: 3, pkrs_log2: 2 };

/// The pipe configuration of the console UCL reports to the title (`XSystemGetDeviceType`).
pub fn console_pipes() -> PipeConfig {
    if crate::state::config().is_series_s() {
        SERIES_S_PIPES
    } else {
        CONSOLE_PIPES
    }
}

/// Linear data of one subresource: `depth` slices (3D, else 1) of `rows` rows of `row_bytes`
/// (elements: pixels or 4×4 blocks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subresource {
    pub rows: usize,
    pub row_bytes: usize,
    pub depth: usize,
    pub data: Vec<u8>,
}

/// Where and how a T#'s texture lies in console memory.
pub struct Placement {
    /// first byte (the T# address rounded down to a block; the rest is the base swizzle)
    pub start: u64,
    pub bytes: usize,
    pub chain: Chain,
    /// array slices (cube faces), or the storage layers of a 3D texture.
    pub slices: usize,
}

pub fn placement(t: &Image, cfg: PipeConfig) -> Result<Placement, String> {
    if !desc::valid_image_shape(t) {
        return Err(format!("invalid {:?} texture dimensions, mip range or array view", t.ty));
    }
    if !desc::valid_cube_view(t) {
        return Err(format!("cube view {}..{} is not a nonempty whole number of faces", t.base_array, t.depth));
    }
    if matches!(t.ty, ImageType::D2Msaa | ImageType::D2MsaaArray) {
        return Err(format!("texture {:?} – not yet (MSAA)", t.ty));
    }
    let mut surface = *t;
    if matches!(surface.ty, ImageType::D1 | ImageType::D1Array) {
        // The T# height field is ignored for 1D resources, just as image_d3d12 ignores it.
        surface.height = 1;
    }
    // linear (SW_MODE 0) included: addrlib's 256-byte rows, levels from the smallest
    let chain = tiling::image_chain(&surface, cfg).ok_or_else(|| format!("SW_MODE {} / format {} without a tiling pattern", t.swizzle_mode, t.format))?;
    let slices = match t.ty {
        ImageType::D1Array | ImageType::D2Array | ImageType::Cube => t.depth.max(1) as usize,
        ImageType::D3 => chain.layers(),
        _ => 1,
    };
    let start = t.address & !(chain.layout.block_bytes as u64 - 1);
    let bytes = chain.slice_bytes.checked_mul(slices).ok_or("tiled texture size overflow")?;
    Ok(Placement { start, bytes, chain, slices })
}

/// The subresources of `t` in D3D12 order (mip + slice × mips) from `mem`, its bytes from
/// `Placement::start` on.
pub fn subresources(t: &Image, mem: &[u8], cfg: PipeConfig) -> Result<Vec<Subresource>, String> {
    let p = placement(t, cfg)?;
    if mem.len() < p.bytes {
        return Err(format!("{} B of memory, but the texture takes {} B", mem.len(), p.bytes));
    }
    let chain = &p.chain;
    let e = 1usize << chain.layout.elem_log2;
    if matches!(t.ty, ImageType::D3) {
        return Ok(chain
            .levels
            .iter()
            .enumerate()
            .map(|(i, l)| Subresource {
                rows: l.height,
                row_bytes: l.width * e,
                depth: l.depth,
                data: chain.detile_volume(mem, i),
            })
            .collect());
    }
    let mut out = Vec::with_capacity(p.slices * chain.levels.len());
    for s in 0..p.slices {
        let slice = &mem[s * chain.slice_bytes..(s + 1) * chain.slice_bytes];
        for (i, l) in chain.levels.iter().enumerate() {
            out.push(Subresource { depth: 1, rows: l.height, row_bytes: l.width * e, data: chain.detile_level(slice, i, s) });
        }
    }
    Ok(out)
}

/// The console memory a T#'s texture occupies, when it lies in the unified memory (UMA).
fn checked_span(start: u64, bytes: usize) -> Result<(usize, usize), String> {
    if bytes == 0 {
        return Err("empty texture memory span".into());
    }
    let start = usize::try_from(start).map_err(|_| "texture address does not fit the host address space")?;
    let end = start.checked_add(bytes).ok_or("texture memory span overflows the host address space")?;
    Ok((start, end))
}

pub fn uma_bytes(t: &Image, cfg: PipeConfig) -> Result<&'static [u8], String> {
    let p = placement(t, cfg)?;
    let u = super::uma::get().ok_or("no UMA")?;
    let (a, end) = checked_span(p.start, p.bytes)?;
    if !u.contains(a) || !u.contains(end - 1) {
        return Err(format!("texture {a:#x}+{:#x} outside UMA", p.bytes));
    }
    // SAFETY: inside the UMA reservation, which lives for the whole process
    Ok(unsafe { std::slice::from_raw_parts(a as *const u8, p.bytes) })
}

fn err(x: windows::core::Error) -> String {
    format!("{x}")
}

/// A PC texture (default heap, left in the shader-resource states) with the console
/// texture's contents: `mem` from `Placement::start` on.
pub unsafe fn create(dev: &ID3D12Device, queue: &ID3D12CommandQueue, t: &Image, mem: &[u8], cfg: PipeConfig) -> Result<ID3D12Resource, String> {
    let subs = subresources(t, mem, cfg)?;
    let (rd, _) = desc::image_d3d12(t).ok_or_else(|| format!("format {} without a DXGI equivalent", t.format))?;
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r)
        .map_err(|x| format!("CreateCommittedResource: {x}"))?;
    let r = r.ok_or("CreateCommittedResource without a resource")?;
    upload(dev, queue, &r, &subs, D3D12_RESOURCE_STATE_COPY_DEST, SHADER_READ)?;
    Ok(r)
}

/// The states `create` leaves a texture in.
pub const SHADER_READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

fn validate_subresources(subs: &[Subresource]) -> Result<(), String> {
    if subs.is_empty() {
        return Err("texture upload without subresources".into());
    }
    for (i, s) in subs.iter().enumerate() {
        if s.depth == 0 || s.rows == 0 || s.row_bytes == 0 {
            return Err(format!("texture subresource {i} has a zero dimension"));
        }
        let bytes = s
            .depth
            .checked_mul(s.rows)
            .and_then(|n| n.checked_mul(s.row_bytes))
            .ok_or_else(|| format!("texture subresource {i} size overflow"))?;
        if s.data.len() < bytes {
            return Err(format!("texture subresource {i} has {} B, needs {bytes} B", s.data.len()));
        }
    }
    Ok(())
}

fn validate_subresource_count(rd: &D3D12_RESOURCE_DESC, count: usize) -> Result<(), String> {
    let arrays = match rd.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D | D3D12_RESOURCE_DIMENSION_TEXTURE2D => rd.DepthOrArraySize as usize,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 1,
        _ => return Err("texture upload requires a texture resource".into()),
    };
    // Every format accepted by desc::image_d3d12 is single-plane. Add the plane count here if
    // planar formats are introduced later.
    let expected = (rd.MipLevels as usize)
        .checked_mul(arrays)
        .ok_or("texture resource subresource count overflow")?;
    if count != expected {
        return Err(format!("texture upload has {count} subresources, resource requires {expected}"));
    }
    Ok(())
}

/// Copy `subs` (all subresources, D3D12 order) into `res` on `queue` and wait; `res` is in
/// `before` and ends in `after` (e.g. again after the title rewrote the memory).
pub unsafe fn upload(dev: &ID3D12Device, queue: &ID3D12CommandQueue, res: &ID3D12Resource, subs: &[Subresource], before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> Result<(), String> {
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(err)?;
    let staging = record_upload(dev, &list, res, subs, before, after)?;
    list.Close().map_err(err)?;
    let list = windows::core::Interface::cast(&list).map_err(err)?;
    crate::hle::d3d12x::real::native_queue_execute(queue, &list);
    let r = wait(dev, queue);
    drop(staging);
    r
}

/// What `upload_batch` keeps for a queue between batches: its allocator and list, a fence, and
/// one persistently mapped upload buffer the batches' texels go through. Making them for every
/// batch – an upload buffer per texture, an allocator, a list and a fence per batch – cost a
/// retail game most of its frame once it streamed textures: each of those D3D12 calls waits for
/// the video memory manager, 200 – 650 ms apiece then.
struct Uploader {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
    /// (buffer, its mapped bytes, capacity)
    staging: Option<(ID3D12Resource, *mut u8, u64)>,
}

// D3D12 objects are free-threaded; the mapped pointer is only used by the holder of the uploader
unsafe impl Send for Uploader {}

/// queue (raw pointer) → its uploader, while no batch uses it
static UPLOADERS: std::sync::Mutex<Option<std::collections::HashMap<usize, Uploader>>> = std::sync::Mutex::new(None);

/// Drop every idle per-queue `Uploader` staging buffer (outside the lock) and return bytes freed.
pub(crate) fn drain_uploaders() -> u64 {
    let drained = {
        let mut g = UPLOADERS.lock().unwrap();
        g.take()
    };
    let Some(map) = drained else { return 0 };
    let bytes: u64 = map.values().filter_map(|u| u.staging.as_ref().map(|&(_, _, cap)| cap)).sum();
    drop(map);
    bytes
}

/// Drop oversized idle per-queue `Uploader` staging buffers (outside the lock) under memory
/// pressure, keeping each uploader's command allocator, list, and fence warm.
pub(crate) fn trim_uploaders_under_pressure() -> u64 {
    let hard_total = crate::hle::d3d12x::vram::hard_total_pressure_active();
    let host_phys_low = crate::hle::d3d12x::vram::host_phys_low();
    let non_local_low = crate::hle::d3d12x::vram::non_local_headroom_low();
    let dmem = crate::hle::d3d12x::governor::level();
    if !should_trim_uploaders(hard_total, host_phys_low, non_local_low, dmem) {
        return 0;
    }
    let cap = uploader_staging_keep_cap();
    let dropped: Vec<(ID3D12Resource, u64)> = {
        let mut g = UPLOADERS.lock().unwrap();
        let Some(map) = g.as_mut() else { return 0 };
        let mut out = Vec::new();
        for u in map.values_mut() {
            if u.staging.as_ref().is_some_and(|&(_, _, c)| c > cap) {
                if let Some((b, _, c)) = u.staging.take() {
                    out.push((b, c));
                }
            }
        }
        out
    };
    let mut freed = 0u64;
    for (b, c) in dropped {
        unsafe {
            b.Unmap(0, None);
        }
        drop(b);
        freed = freed.saturating_add(c);
    }
    freed
}

/// the smallest upload buffer made, and the placement alignment of texture data in it
const STAGING_MIN: u64 = 4 << 20;
const UPLOADER_KEEP_PRESSURE: u64 = STAGING_MIN;
const UPLOADER_KEEP_WINE: u64 = 16 << 20;
const UPLOADER_KEEP_TIGHT_HOST: u64 = 32 << 20;
const UPLOADER_KEEP_DEFAULT: u64 = 64 << 20;
const UPLOADER_TIGHT_HOST_RAM: u64 = 17 << 30;

const fn uploader_staging_keep_cap_for(
    under_wine: bool,
    total_host_ram: Option<u64>,
    host_phys_low: bool,
    dmem: crate::hle::d3d12x::governor::Level,
) -> u64 {
    use crate::hle::d3d12x::governor::Level;
    if host_phys_low || matches!(dmem, Level::Soft | Level::Hard | Level::Critical) {
        UPLOADER_KEEP_PRESSURE
    } else if under_wine {
        UPLOADER_KEEP_WINE
    } else if let Some(ram) = total_host_ram {
        if ram > 0 && ram <= UPLOADER_TIGHT_HOST_RAM {
            UPLOADER_KEEP_TIGHT_HOST
        } else {
            UPLOADER_KEEP_DEFAULT
        }
    } else {
        UPLOADER_KEEP_DEFAULT
    }
}

fn uploader_staging_keep_cap() -> u64 {
    uploader_staging_keep_cap_for(
        crate::util::under_wine(),
        crate::ram_budget::total_physical(),
        crate::hle::d3d12x::vram::host_phys_low(),
        crate::hle::d3d12x::governor::level(),
    )
}

const fn should_trim_uploaders(
    hard_total: bool,
    host_phys_low: bool,
    non_local_low: bool,
    dmem: crate::hle::d3d12x::governor::Level,
) -> bool {
    use crate::hle::d3d12x::governor::Level;
    hard_total
        || host_phys_low
        || non_local_low
        || matches!(dmem, Level::Soft | Level::Hard | Level::Critical)
}
const PLACEMENT: u64 = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;

fn staging_capacity(bytes: u64) -> Option<u64> {
    const LARGE: u64 = 64 << 20;
    const STEP: u64 = 16 << 20;
    if bytes <= LARGE {
        Some(bytes.max(STAGING_MIN).next_power_of_two())
    } else {
        bytes.checked_next_multiple_of(STEP)
    }
}

impl Uploader {
    unsafe fn new(dev: &ID3D12Device) -> Result<Uploader, String> {
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(err)?;
        list.Close().map_err(err)?;
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
        Ok(Uploader { alloc, list, fence, value: 0, staging: None })
    }

    /// An upload buffer of at least `bytes`, mapped: the one kept, or a bigger one.
    unsafe fn staging(&mut self, dev: &ID3D12Device, bytes: u64) -> Result<(ID3D12Resource, *mut u8), String> {
        if let Some((b, p, cap)) = &self.staging {
            if *cap >= bytes {
                return Ok((b.clone(), *p));
            }
        }
        let cap = staging_capacity(bytes).ok_or("texture upload buffer size overflow")?;
        // A cached uploader has passed its last copy fence. Return this reference before
        // acquiring the replacement so the growth path does not keep two buffers itself.
        drop(self.staging.take());
        let b = buffer(dev, cap)?;
        let mut p = std::ptr::null_mut();
        b.Map(0, None, Some(&mut p)).map_err(err)?;
        self.staging = Some((b.clone(), p as *mut u8, cap));
        Ok((b, p as *mut u8))
    }
}

pub(crate) type UploadBatchItem = (ID3D12Resource, Vec<Subresource>, Vec<D3D12_RESOURCE_STATES>);

/// Several uploads on one list, one wait: (resource, subresources, states) each – the states
/// the texture is in and is left in: one for every subresource, or one per subresource (D3D12
/// order). A failure of one is returned with its index; the others still run. The texels go
/// through the queue's kept upload buffer (`Uploader`).
pub unsafe fn upload_batch(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &[(ID3D12Resource, Vec<Subresource>, Vec<D3D12_RESOURCE_STATES>)]) -> Result<Vec<(usize, String)>, String> {
    upload_batch_with_zero_mips(dev, queue, items, &[])
}

/// As `upload_batch`, with an optional mask per item for subresources already verified to be all
/// zero. The copies still run, but these subresources all source the same zeroed staging span.
pub(crate) unsafe fn upload_batch_with_zero_mips(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    items: &[UploadBatchItem],
    zero_mips: &[Vec<bool>],
) -> Result<Vec<(usize, String)>, String> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let key = windows::core::Interface::as_raw(queue) as usize;
    let taken = UPLOADERS.lock().unwrap().as_mut().and_then(|m| m.remove(&key));
    let mut up = match taken {
        Some(u) => u,
        None => Uploader::new(dev)?,
    };
    // where each texture's texels go in the upload buffer
    let (failed, planned, zero) = plan_batch(dev, items, zero_mips)?;
    if planned.is_empty() {
        put_back(key, up);
        return Ok(failed);
    }
    let (staging, mapped) = up.staging(dev, zero.end)?;
    clear_staging_span(mapped, &zero);
    up.alloc.Reset().map_err(err)?;
    up.list.Reset(&up.alloc, None).map_err(err)?;
    for (k, l, offsets) in planned {
        let (res, subs, states) = &items[k];
        record_into(&up.list, res, subs, &l, states, states, &staging, mapped, offsets);
    }
    up.list.Close().map_err(err)?;
    let list = windows::core::Interface::cast(&up.list).map_err(err)?;
    crate::hle::d3d12x::real::native_queue_execute(queue, &list);
    up.value += 1;
    let copy_error = |e| format!("texture copy: {e}");
    if let Err(e) = crate::hle::d3d12x::real::native_queue_signal(queue, &up.fence, up.value) {
        let signal = copy_error(fence::api_error(dev, "Signal", e));
        drop_after_wait(up, wait(dev, queue))?;
        return Err(signal);
    }
    if let Err(e) = fence::wait(&up.fence, up.value, dev, None, 10_000) {
        // the GPU may still read the upload buffer and run the list: they stay alive (a fresh
        // uploader next time) – freeing them under the GPU removed the device
        std::mem::forget(up);
        return Err(copy_error(e));
    }
    put_back(key, up);
    Ok(failed)
}

unsafe fn plan_batch<'a>(
    dev: &ID3D12Device,
    items: &[UploadBatchItem],
    zero_mips: &'a [Vec<bool>],
) -> Result<(Vec<(usize, String)>, Vec<(usize, Layout, StagingOffsets<'a>)>, std::ops::Range<u64>), String> {
    let mut failed = Vec::new();
    let mut laid_out = Vec::with_capacity(items.len());
    for (k, (res, subs, states)) in items.iter().enumerate() {
        let zeros = zero_mips.get(k).map(Vec::as_slice).unwrap_or_default();
        match layout(dev, res, subs, states, states) {
            Ok(l) if zeros.is_empty() || zeros.len() == l.fps.len() => laid_out.push((k, l, zeros)),
            Ok(_) => failed.push((k, "texture upload zero mask does not match its subresources".into())),
            Err(e) => failed.push((k, e)),
        }
    }
    // A lone valid zero source cannot share and reserving its last row's padding could grow
    // staging. Count after validation so a failed item cannot enable that padded path.
    let share_zeros = laid_out.iter().flat_map(|(_, _, zeros)| *zeros).filter(|&&zero| zero).nth(1).is_some();
    let mut planned = Vec::with_capacity(laid_out.len());
    let mut storage = BatchStaging::default();
    for (k, mut l, zeros) in laid_out {
        let zeros = if share_zeros { zeros } else { &[] };
        match storage.add(&mut l, zeros) {
            Ok(base) => planned.push((k, l, StagingOffsets { base, zero: 0, zero_mips: zeros })),
            Err(e) => failed.push((k, e)),
        }
    }
    let zero = storage.zero_span()?;
    for (_, _, offsets) in &mut planned {
        offsets.zero = zero.start;
    }
    Ok((failed, planned, zero))
}

pub struct InFlight {
    _alloc: ID3D12CommandAllocator,
    _list: ID3D12GraphicsCommandList,
    _staging: ID3D12Resource,
    pub bytes: u64,
}

pub unsafe fn submit_batch(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &[(ID3D12Resource, Vec<Subresource>, Vec<D3D12_RESOURCE_STATES>)]) -> Result<(Vec<(usize, String)>, Option<InFlight>), String> {
    submit_batch_with_zero_mips(dev, queue, items, &[])
}

pub(crate) unsafe fn submit_batch_with_zero_mips(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    items: &[UploadBatchItem],
    zero_mips: &[Vec<bool>],
) -> Result<(Vec<(usize, String)>, Option<InFlight>), String> {
    let (failed, planned, zero) = plan_batch(dev, items, zero_mips)?;
    if planned.is_empty() {
        return Ok((failed, None));
    }
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(err)?;
    let staging = buffer(dev, zero.end)?;
    let mut mapped = std::ptr::null_mut();
    staging.Map(0, None, Some(&mut mapped)).map_err(err)?;
    clear_staging_span(mapped as *mut u8, &zero);
    for (k, layout, offsets) in planned {
        let (res, subs, states) = &items[k];
        record_into(&list, res, subs, &layout, states, states, &staging, mapped as *mut u8, offsets);
    }
    staging.Unmap(0, None);
    list.Close().map_err(err)?;
    let cmd = windows::core::Interface::cast(&list).map_err(err)?;
    crate::hle::d3d12x::real::native_queue_execute(queue, &cmd);
    Ok((failed, Some(InFlight { _alloc: alloc, _list: list, _staging: staging, bytes: zero.end })))
}

fn put_back(key: usize, mut up: Uploader) {
    if up.staging.as_ref().is_some_and(|&(_, _, cap)| cap > uploader_staging_keep_cap()) {
        if let Some((b, _, _)) = up.staging.take() {
            unsafe {
                b.Unmap(0, None);
            }
            drop(b);
        }
    }
    UPLOADERS.lock().unwrap().get_or_insert_with(Default::default).insert(key, up);
}

/// Record the copy of `subs` into `res` on `list` (barriers from `before` and back to `after`);
/// the staging buffer returned must live until the list has run.
pub unsafe fn record_upload(dev: &ID3D12Device, list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, subs: &[Subresource], before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource, String> {
    record_upload_states(dev, list, res, subs, &[before], &[after])
}

/// `record_upload` with the states per subresource: `before` / `after` hold one state for every
/// subresource or one per subresource (D3D12 order; a title can leave its mips in different
/// states).
pub unsafe fn record_upload_states(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    subs: &[Subresource],
    before: &[D3D12_RESOURCE_STATES],
    after: &[D3D12_RESOURCE_STATES],
) -> Result<ID3D12Resource, String> {
    let l = layout(dev, res, subs, before, after)?;
    let up = buffer(dev, l.total)?;
    let mut p = std::ptr::null_mut();
    up.Map(0, None, Some(&mut p)).map_err(err)?;
    record_into(list, res, subs, &l, before, after, &up, p as *mut u8, StagingOffsets::default());
    up.Unmap(0, None);
    Ok(up)
}

/// Where the texels of an upload go in an upload buffer: each subresource's footprint (offsets
/// from 0) and rows, and the bytes of all of them.
struct Layout {
    fps: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    total: u64,
}

#[derive(Default)]
struct BatchStaging {
    data_bytes: u64,
    zero_bytes: u64,
}

impl BatchStaging {
    /// Keep the driver's dimensions and pitches. Only repack offsets when an item can share the
    /// zero span. Each ordinary footprint keeps at least the byte range supplied by the driver.
    fn add(&mut self, l: &mut Layout, zeros: &[bool]) -> Result<u64, String> {
        let overflow = || "texture upload staging size overflow".to_string();
        if !zeros.is_empty() && zeros.len() != l.fps.len() {
            return Err("texture upload zero mask does not match its subresources".into());
        }
        let base = self.data_bytes.checked_next_multiple_of(PLACEMENT).ok_or_else(overflow)?;
        let mut next = l.total;
        let mut zero_bytes = self.zero_bytes;
        if zeros.contains(&true) {
            next = 0;
            for (k, &zero) in zeros.iter().enumerate() {
                let fp = l.fps[k];
                let end = l.fps.get(k + 1).map_or(l.total, |next| next.Offset);
                let bytes = end.checked_sub(fp.Offset).ok_or_else(overflow)?;
                if zero {
                    // Zero full pitched rows, including padding on the last row of each slice.
                    let pitched_bytes = u64::from(fp.Footprint.RowPitch)
                        .checked_mul(u64::from(l.rows[k]))
                        .and_then(|bytes| bytes.checked_mul(u64::from(fp.Footprint.Depth)))
                        .ok_or_else(overflow)?;
                    zero_bytes = zero_bytes.max(pitched_bytes.max(bytes));
                } else {
                    let at = next.checked_next_multiple_of(PLACEMENT).ok_or_else(overflow)?;
                    next = at.checked_add(bytes).ok_or_else(overflow)?;
                    l.fps[k].Offset = at;
                }
            }
        }
        self.data_bytes = base.checked_add(next).ok_or_else(overflow)?;
        self.zero_bytes = zero_bytes;
        Ok(base)
    }

    fn zero_span(&self) -> Result<std::ops::Range<u64>, String> {
        if self.zero_bytes == 0 {
            return Ok(self.data_bytes..self.data_bytes);
        }
        let overflow = || "texture upload staging size overflow".to_string();
        let start = self.data_bytes.checked_next_multiple_of(PLACEMENT).ok_or_else(overflow)?;
        let end = start.checked_add(self.zero_bytes).ok_or_else(overflow)?;
        Ok(start..end)
    }
}

/// The mapped staging buffer covers `span`, which can contain data from an earlier batch.
unsafe fn clear_staging_span(mapped: *mut u8, span: &std::ops::Range<u64>) {
    if !span.is_empty() {
        mapped.add(span.start as usize).write_bytes(0, (span.end - span.start) as usize);
    }
}

#[derive(Default)]
struct StagingOffsets<'a> {
    base: u64,
    zero: u64,
    zero_mips: &'a [bool],
}

impl StagingOffsets<'_> {
    fn is_zero(&self, sub: usize) -> bool {
        self.zero_mips.get(sub) == Some(&true)
    }

    fn at(&self, sub: usize, offset: u64) -> u64 {
        if self.is_zero(sub) { self.zero } else { self.base + offset }
    }
}

/// The `Layout` of uploading `subs` into `res`, checked against the resource.
unsafe fn layout(dev: &ID3D12Device, res: &ID3D12Resource, subs: &[Subresource], before: &[D3D12_RESOURCE_STATES], after: &[D3D12_RESOURCE_STATES]) -> Result<Layout, String> {
    validate_subresources(subs)?;
    let rd = res.GetDesc();
    let n = subs.len();
    validate_subresource_count(&rd, n)?;
    for s in [before, after] {
        if s.len() != 1 && s.len() != n {
            return Err(format!("{} subresource states for {n} subresources", s.len()));
        }
    }
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut row_bytes = vec![0u64; n];
    let mut total = 0u64;
    dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), Some(&mut total));
    if total == u64::MAX {
        return Err("invalid texture copy footprints".into());
    }
    for (i, ((s, fp), (&nrows, &nbytes))) in subs.iter().zip(&fps).zip(rows.iter().zip(&row_bytes)).enumerate() {
        if s.rows != nrows as usize || s.depth != fp.Footprint.Depth as usize || s.row_bytes != nbytes as usize {
            return Err(format!(
                "texture subresource {i} is {}x{}x{} B, resource expects {}x{}x{} B",
                s.row_bytes, s.rows, s.depth, nbytes, nrows, fp.Footprint.Depth
            ));
        }
    }
    Ok(Layout { fps, rows, total })
}

/// Write `subs` into the mapped upload buffer `up` (`mapped`) where `l` and `offsets` place them,
/// and record every copy into `res` on `list` (barriers from `before` and back to `after`).
#[allow(clippy::too_many_arguments)]
unsafe fn record_into(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, subs: &[Subresource], l: &Layout, before: &[D3D12_RESOURCE_STATES], after: &[D3D12_RESOURCE_STATES], up: &ID3D12Resource, mapped: *mut u8, offsets: StagingOffsets<'_>) {
    let n = subs.len();
    for (k, ((s, fp), &nrows)) in subs.iter().zip(&l.fps).zip(&l.rows).enumerate() {
        if offsets.is_zero(k) {
            continue;
        }
        let start = offsets.at(k, fp.Offset) as usize;
        let pitch = fp.Footprint.RowPitch as usize;
        let row = s.row_bytes.min(pitch);
        // depth slices are NumRows rows apart (rows of 4×4 blocks for BCn)
        let slice_pitch = pitch * nrows as usize;
        for z in 0..(fp.Footprint.Depth as usize).min(s.depth) {
            for y in 0..(nrows as usize).min(s.rows) {
                let at = start + z * slice_pitch + y * pitch;
                std::ptr::copy_nonoverlapping(s.data[(z * s.rows + y) * s.row_bytes..].as_ptr(), mapped.add(at), row);
            }
        }
    }
    let to_copy = transitions(res, before, &[D3D12_RESOURCE_STATE_COPY_DEST], n);
    if !to_copy.is_empty() {
        list.ResourceBarrier(&to_copy);
    }
    for (k, fp) in l.fps.iter().enumerate() {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(res),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k as u32 },
        };
        let placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offsets.at(k, fp.Offset), Footprint: fp.Footprint };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(up), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: placed } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
    }
    let back = transitions(res, &[D3D12_RESOURCE_STATE_COPY_DEST], after, n);
    if !back.is_empty() {
        list.ResourceBarrier(&back);
    }
}

/// The transitions of `r`'s `n` subresources from `from` to `to` (each one state for all, or one
/// per subresource): one for all subresources when both are uniform, else one per subresource
/// that changes.
fn transitions(r: &ID3D12Resource, from: &[D3D12_RESOURCE_STATES], to: &[D3D12_RESOURCE_STATES], n: usize) -> Vec<D3D12_RESOURCE_BARRIER> {
    if from.len() == 1 && to.len() == 1 {
        return if from[0] == to[0] { Vec::new() } else { vec![transition(r, from[0], to[0])] };
    }
    let at = |s: &[D3D12_RESOURCE_STATES], k: usize| if s.len() == 1 { s[0] } else { s[k] };
    (0..n).filter(|&k| at(from, k) != at(to, k)).map(|k| transition_sub(r, k as u32, at(from, k), at(to, k))).collect()
}

/// Wait until `queue` has run everything submitted so far.
pub unsafe fn wait(dev: &ID3D12Device, queue: &ID3D12CommandQueue) -> Result<(), String> {
    let copy_error = |e| format!("texture copy: {e}");
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)
        .map_err(|e| copy_error(fence::api_error(dev, "CreateFence", e)))?;
    crate::hle::d3d12x::real::native_queue_signal(queue, &fence, 1).map_err(|e| copy_error(fence::api_error(dev, "Signal", e)))?;
    fence::wait(&fence, 1, dev, None, 10_000).map_err(copy_error)
}

/// Release GPU submission objects only once a fallback queue wait made that safe. If the wait
/// itself fails, deliberately retain them: submitted work may still reference their resources.
pub(crate) fn drop_after_wait<T>(objects: T, waited: Result<(), String>) -> Result<(), String> {
    if waited.is_err() {
        std::mem::forget(objects);
    }
    waited
}

unsafe fn buffer(dev: &ID3D12Device, size: u64) -> Result<ID3D12Resource, String> {
    let rd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut r)
        .map_err(|x| format!("texture upload buffer: {x}"))?;
    r.ok_or_else(|| "texture upload buffer".into())
}

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    transition_sub(r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after)
}

fn transition_sub(r: &ID3D12Resource, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: sub,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

#[cfg(test)]
mod tests;
