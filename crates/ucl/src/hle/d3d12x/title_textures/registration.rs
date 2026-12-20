//! Registering a placed texture: its layout, the memory it is read from, the GPU-owned ones.
use super::*;

unsafe fn committed_allocation_bytes(device: *mut c_void, resource: *mut c_void, placed: bool, va: usize) -> u64 {
    if placed || !super::super::memory_report::enabled() { return 0 }
    let Some(dev) = ID3D12Device::from_raw_borrowed(&device) else { return 0 };
    let Some(res) = ID3D12Resource::from_raw_borrowed(&resource) else { return 0 };
    let desc = res.GetDesc();
    let bytes = super::super::real::committed_default_bytes_of(resource as usize).unwrap_or_else(|| {
        super::super::texture_cost::within(super::super::texture_cost::Part::Driver, || dev.GetResourceAllocationInfo(0, &[desc])).SizeInBytes
    });
    if bytes == u64::MAX { return 0 }
    // Diagnostic bucket counters (active only under UCL_ACTIVITY=1): expose which sampled
    // textures still fall back to committed resources instead of `small_tex` or lazy `Pages`.
    static BUCKETS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    static BIG_SAMPLES: AtomicU64 = AtomicU64::new(0);
    if bytes >= 512 * 1024 && BIG_SAMPLES.fetch_add(1, Ordering::Relaxed) < 16 {
        crate::xlog_info!(
            "D3D12.X: committed sampled fallback >=512K: dim={} {}x{}x{} mips={} fmt={} samples={} flags={:#x} layout={} va={:#x} pc={} KiB",
            desc.Dimension.0,
            desc.Width,
            desc.Height,
            desc.DepthOrArraySize,
            desc.MipLevels,
            desc.Format.0,
            desc.SampleDesc.Count,
            desc.Flags.0,
            desc.Layout.0,
            va,
            bytes >> 10,
        );
    }
    let b = match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 3,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if desc.DepthOrArraySize > 1 => 2,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if bytes < 128 * 1024 => 0,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => 1,
        _ => 4,
    };
    let _ = BUCKETS[b * 2].fetch_add(1, Ordering::Relaxed);
    BUCKETS[b * 2 + 1].fetch_add(bytes, Ordering::Relaxed);
    let total_n: u64 = (0..5).map(|i| BUCKETS[i * 2].load(Ordering::Relaxed)).sum();
    if total_n >= 64 && total_n.is_power_of_two() {
        let g = |i: usize| (BUCKETS[i * 2].load(Ordering::Relaxed), BUCKETS[i * 2 + 1].load(Ordering::Relaxed) >> 20);
        let (s2, a2, ar, t3, ot) = (g(0), g(1), g(2), g(3), g(4));
        crate::xlog_info!(
            "D3D12.X: committed sampled textures ({total_n} created): 2D<128K {} ({} MB), 2D>=128K {} ({} MB), 2D-array {} ({} MB), 3D {} ({} MB), other {} ({} MB)",
            s2.0, s2.1, a2.0, a2.1, ar.0, ar.1, t3.0, t3.1, ot.0, ot.1
        );
    }
    bytes
}

pub(super) fn update_lengths(t: &Table) {
    TEXTURES_LEN.store(t.by_res.len(), Ordering::Relaxed);
    CPU_TEXTURES_LEN.store(t.cpu_backed, Ordering::Relaxed);
    STALE_PENDING_REMAPS_LEN.store(t.stale_pending_remaps.len(), Ordering::Release);
}

/// Whether a non-depth render target / UAV texture is small enough to be a CPU-filled glyph or UI
/// atlas (`<= 1M` pixels, up to `2048` on either axis, e.g. a retail title's `2048x128` R8 glyph cache).
pub(super) fn is_small_cpu_filled_target(w: u64, h: u32, samples: u32, flags: u32) -> bool {
    let pixels = w.saturating_mul(h as u64);
    w <= 2048 && h <= 2048 && (64 * 64..=1024 * 1024).contains(&pixels) && samples <= 1 && flags & 0x2 == 0
}

/// A texture the title placed at `va` (its console desc `desc`): kept in step with the memory.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) unsafe fn register(device: *mut c_void, res: *mut c_void, va: usize, desc: &[u8; 0x38], state: D3D12_RESOURCE_STATES) -> Result<(), String> {
    register_with_reason(device, res, va, desc, state, CommittedReason::None)
}

/// Like `register`, recording why the resource fell back to a committed allocation when not placed.
pub(in crate::hle::d3d12x) unsafe fn register_with_reason(
    device: *mut c_void,
    res: *mut c_void,
    va: usize,
    desc: &[u8; 0x38],
    state: D3D12_RESOURCE_STATES,
    committed_reason: CommittedReason,
) -> Result<(), String> {
    let _table = super::super::texture_cost::part(super::super::texture_cost::Part::Table);
    // (a new texture object, or the address of an old one again: no stale fingerprint schedule)
    STREAM_RECHECK.lock().unwrap().remove(&(res as usize));
    let tex = super::super::texture_cost::within(super::super::texture_cost::Part::Layout, || xg::Texture::new(desc)).map_err(|hr| format!("layout {hr:#x}"))?;
    // the console's 32-bit 116 / 117 floats are half floats on the PC (`pc_resource_desc`): the
    // title's bytes are not the resource's texels
    if matches!(u32::from_le_bytes(desc[0x20..0x24].try_into().unwrap()), 116 | 117) {
        return Err("a console float format the PC holds as R16G16B16A16_FLOAT".into());
    }
    // Render targets and depth buffers are the GPU's (their metadata planes, empty planes) –
    // except a small single-sample colour target with texels: a retail title makes its glyph
    // caches that way (256x256 R8 with ALLOW_RENDER_TARGET, two planes) and fills them from the
    // CPU. Left to the GPU they stayed as they were made and its menus' body text lost most of
    // its letters. Such a target is uploaded like any texture when the CPU wrote its pages; one
    // the title only renders to is not CPU-written and so not uploaded over.
    // `UCL_SYNC_SMALL_TARGETS=0` turns this off.
    let small_target = {
        let (w, h) = (u64::from_le_bytes(desc[0x10..0x18].try_into().unwrap()), u32::from_le_bytes(desc[0x18..0x1c].try_into().unwrap()));
        let (samples, flags) = (u32::from_le_bytes(desc[0x24..0x28].try_into().unwrap()), u32::from_le_bytes(desc[0x30..0x34].try_into().unwrap()));
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("UCL_SYNC_SMALL_TARGETS").is_ok_and(|v| v.trim() == "0"));
        !off && is_small_cpu_filled_target(w, h, samples, flags)
    };
    if tex.texels().is_none() || (tex.planes.len() != 1 && !small_target) {
        return Err("a render target / depth buffer".into());
    }
    if tex.planes.len() != 1 {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 2 || n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: a small render target at {va:#x} ({} planes) is kept in step with the title's memory – a glyph cache the CPU fills ({n} so far)", tex.planes.len());
        }
    }
    if ID3D12Resource::from_raw_borrowed(&res).is_none() {
        return Err("no resource".into());
    }
    let (src, paged) = super::super::texture_cost::within(super::super::texture_cost::Part::Pages, || source_of(va, tex.size() as usize));
    if src != va {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 2 || n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: a texture at {va:#x} lies in a GPU view of the title's CPU memory: kept in step with {src:#x} ({n} so far)");
        }
    }
    if paged {
        note_paged(va);
    }
    let in_gpu_view = crate::hle::kernelx::mirrors::source(va).is_some();
    let placed = super::super::vram::is_placed_texture(res as usize);
    // (a small deferred texture is no placed one, but has no committed bytes of its own here
    // either: `memory_report` counts its committed resource once it has one)
    let committed_backed = placed || super::super::small_tex::is_placed(res as usize) || super::super::vram::is_small_deferred(res as usize);
    let committed_bytes = committed_allocation_bytes(device, res, committed_backed, va);
    if committed_bytes > 0 {
        super::super::real::claim_committed_default(res as usize, super::super::real::CommittedOwner::TrackedSampledTexture);
    }
    let e = Entry {
        device: device as usize,
        committed_bytes,
        committed_reason: if committed_backed { CommittedReason::None } else { committed_reason },
        va,
        src,
        in_gpu_view,
        in_view: false,
        paged,
        tex: Arc::new(tex),
        states: vec![state],
        pending: true,
        gpu_written: false,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: u32::from_le_bytes(desc[0x30..0x34].try_into().unwrap()) & 0x7 != 0,
    };
    let (hot_src, hot_bytes) = (e.src, e.tex.size() as usize);
    let to_unmap = {
        let mut t = super::super::texture_cost::within(super::super::texture_cost::Part::TableWait, || TEXTURES.lock().unwrap());
        let (delta, unmap_ptrs) = t.insert(res as usize, e);
        adjust_pending(delta);
        update_lengths(&t);
        clone_resources(&unmap_ptrs)
    };
    for r in &to_unmap {
        super::super::vram::unmap_superseded(r);
    }
    TEXTURES_GEN.fetch_add(1, Ordering::Release);
    // the data the title is about to write there is for the next submit
    mark_hot(hot_src, hot_bytes);
    Ok(())
}

/// Validate and retain the console layout of a GPU-owned UAV/render target. Depth/stencil,
/// MSAA, format-promoted resources, and multiple texel planes are deliberately unsupported:
/// their PC bytes cannot be tiled back into the console layout without conversion/metadata.
pub(super) fn gpu_owned_layout(desc: &[u8; 0x38], pc: &D3D12_RESOURCE_DESC) -> Result<xg::Texture, String> {
    let u = |o: usize| u32::from_le_bytes(desc[o..o + 4].try_into().unwrap());
    let flags = u(0x30);
    if flags & 2 != 0 || flags & 5 == 0 {
        return Err("not a supported colour render target / UAV".into());
    }
    if (pc.Flags.0 as u32) & 5 == 0 {
        return Err("not GPU-writable on the PC".into());
    }
    if u(0x24) != 1 || pc.SampleDesc.Count != 1 {
        return Err("a multisampled texture".into());
    }
    if u(0x20) != pc.Format.0 as u32 {
        return Err("a console format promoted on the PC".into());
    }
    if u(0) != pc.Dimension.0 as u32 || u64::from_le_bytes(desc[0x10..0x18].try_into().unwrap()) != pc.Width || u(0x18) != pc.Height {
        return Err("a PC resource shape different from its console layout".into());
    }
    let tex = xg::Texture::new(desc).map_err(|hr| format!("layout {hr:#x}"))?;
    let surfaces = tex.planes.iter().filter(|p| matches!(&p.kind, xg::PlaneKind::Surface(_))).count();
    let s = tex.texels().filter(|_| surfaces == 1).ok_or("not exactly one supported texel plane")?;
    let layers = if s.depth > 0 { s.depth } else { s.array };
    if s.chain.levels.is_empty()
        || pc.MipLevels as usize != s.chain.levels.len()
        || pc.DepthOrArraySize as u32 != layers
        || tex.size() == 0
        || usize::try_from(tex.size()).is_err()
    {
        return Err("console and PC subresources differ".into());
    }
    Ok(tex)
}

/// Register metadata for a successfully created GPU-owned placement. No COM reference is kept;
/// the resource's final Release removes this generation before its raw address can be reused.
pub(in crate::hle::d3d12x) unsafe fn register_gpu_owned(
    device: *mut c_void,
    res: *mut c_void,
    va: usize,
    desc: &[u8; 0x38],
    state: D3D12_RESOURCE_STATES,
) -> Result<(), String> {
    let _table = super::super::texture_cost::part(super::super::texture_cost::Part::Table);
    let resource = ID3D12Resource::from_raw_borrowed(&res).ok_or("no resource")?;
    let tex = super::super::texture_cost::within(super::super::texture_cost::Part::Layout, || gpu_owned_layout(desc, &resource.GetDesc()))?;
    let size = usize::try_from(tex.size()).map_err(|_| "texture size does not fit the title address space")?;
    va.checked_add(size).ok_or("texture address range overflows")?;
    let src = super::super::texture_cost::within(super::super::texture_cost::Part::Pages, || mirror_source(va));
    let e = Entry {
        device: device as usize,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va,
        src,
        in_gpu_view: crate::hle::kernelx::mirrors::source(va).is_some(),
        in_view: false,
        tex: Arc::new(tex),
        states: vec![state],
        pending: false,
        gpu_written: true,
        gpu_writers: Vec::new(),
        cpu_backed: false,
        placed: true,
        unmapped: false,
        generation: 0,
        paged: false,
        written_call: 0,
        known: Default::default(),
        target: false,
    };
    let to_unmap = {
        let mut t = super::super::texture_cost::within(super::super::texture_cost::Part::TableWait, || TEXTURES.lock().unwrap());
        let (delta, unmap_ptrs) = t.insert(res as usize, e);
        adjust_pending(delta);
        update_lengths(&t);
        clone_resources(&unmap_ptrs)
    };
    for r in &to_unmap {
        super::super::vram::unmap_superseded(r);
    }
    TEXTURES_GEN.fetch_add(1, Ordering::Release);
    Ok(())
}

/// Where a texture at `va` is read from: the CPU view behind a GPU view (`kernelx::mirrors`)
/// when nothing is mapped at `va` itself, else `va`. A physical page mapped at `va` counts
/// before its first use too, while it is still reserved memory (`kernelx::physical_page_at`).
pub(super) fn mirror_source(va: usize) -> usize {
    if let Some(cached) = super::super::vram::lookup_scoped_canonical_va(va) {
        return cached;
    }
    use super::super::barrier_stats::page_gap::{timed, Op};
    let Some(src) = timed(Op::Mirror, || crate::hle::kernelx::mirrors::source(va)) else {
        super::super::vram::store_scoped_canonical_va(va, va);
        return va;
    };
    if timed(Op::Physical, || crate::hle::kernelx::physical_page_at(va)) {
        super::super::vram::store_scoped_canonical_va(va, va);
        return va;
    }
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    #[cfg(test)]
    tests::QUERIES.with(|n| n.set(n.get() + 1));
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let mapped = timed(Op::Region, || unsafe { VirtualQuery(va as *const c_void, &mut m, std::mem::size_of_val(&m)) }) != 0 && m.State == MEM_COMMIT;
    let resolved = if mapped { va } else { src };
    super::super::vram::store_scoped_canonical_va(va, resolved);
    resolved
}

/// Where a texture at `va` of `size` bytes is read, and whether through a table of its pages: a
/// texture over pages of a GPU view the queue's page mappings named is read at `va`, each page
/// where it is kept (no lock of AWAY, no VirtualQuery); any other as `mirror_source` says.
pub(super) fn source_of(va: usize, size: usize) -> (usize, bool) {
    use super::super::barrier_stats::page_gap::{timed, Op};
    if timed(Op::Touched, || crate::hle::kernelx::mirrors::touched(va, size)) {
        return (va, true);
    }
    (mirror_source(va), false)
}

/// A texture at `va` is read through the pages the title mapped under it.
pub(super) fn note_paged(va: usize) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 2 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: a texture at {va:#x} lies in a GPU view whose pages the title mapped (CopyPageMappingsBatchX): read where each page is kept ({n} so far)");
    }
}
