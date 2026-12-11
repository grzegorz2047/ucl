//! The levels of a texture found in memory, probes of its content on the GPU, the upload queues.
use super::*;

/// (`vram::level_pages`) Before an upload of title texture `r`: the levels with texels in the title's
/// memory get their video memory pages if they have none, and those with pages and no texels now
/// give them back, a texture placed with lazy levels. Returns the newly mapped levels and whether
/// any requested non-trimmed level group was refused by `UCL_LOCAL_BUDGET`.
pub(super) unsafe fn map_levels_found_checked(r: &ID3D12Resource, found: &texture_upload::Levels) -> super::super::vram::MapLevelsOutcome {
    if !(found.array && !found.present.is_empty()) {
        super::super::vram::unmap_levels(r, &found.zero);
    }
    super::super::vram::map_levels_checked(r, Some(&found.present))
}

/// The bytes an upload of `changed` (None: all) of `tex` takes: whole blocks go up, and whole volumes.
pub(super) fn upload_bytes(changed: Option<&[(usize, usize)]>, tex: &xg::Texture) -> usize {
    const BLOCK: usize = 0x1_0000;
    let size = tex.size() as usize;
    let volume = tex.texels().is_some_and(|s| s.depth > 0);
    changed.filter(|_| !volume).map_or(size, |p| p.iter().map(|r| (r.1.div_ceil(BLOCK) - r.0 / BLOCK) * BLOCK).sum::<usize>().min(size))
}

/// Whether every write to the memory of a texture (`size` bytes at `src`, its pages where `pages`
/// says) shows in the looks over `watched`: all of it is write-watched, and the GPU does not write it
/// in place (`by_shaders`: it may, `sparse::shaders_write_pages`).
pub(super) fn writes_reported(src: usize, size: usize, pages: Option<&texture_upload::PageMap>, watched: &[(usize, usize)], by_shaders: bool) -> bool {
    #[cfg(test)]
    if REPORTED_FOR_TEST.load(Ordering::Relaxed) == src {
        return true;
    }
    let u = crate::gpu::uma::get();
    let seen = |at: usize, len: usize| !by_shaders && !u.is_some_and(|u| u.is_committed(at) && !u.shadowed()) && range_is_fully_watched(at, len, watched);
    match pages {
        None => seen(src, size),
        Some(m) => m.places(src, size).all(|((from, to), at)| seen(at, to - from)),
    }
}

/// The bytes (from, to) of `tex` its level `level` takes (of an array: all of it).
pub(super) fn level_part(tex: &xg::Texture, level: u32) -> (usize, usize) {
    match tex.texels().filter(|s| s.array <= 1) {
        Some(s) if (level as usize) < s.chain.levels.len() => {
            let b = s.chain.level_bytes(level as usize);
            (b.start, b.end)
        }
        _ => (0, tex.size() as usize),
    }
}

/// `changed` of `tex` (None: all of it) and the levels `fresh`, whose pages are new and hold what
/// another texture left there.
pub(super) fn with_fresh_levels(changed: Option<Vec<(usize, usize)>>, fresh: &[u32], tex: &xg::Texture) -> Option<Vec<(usize, usize)>> {
    let parts = changed?;
    if fresh.is_empty() {
        return Some(parts);
    }
    if tex.texels().is_none_or(|s| s.array > 1 || s.depth > 0) {
        return None;
    }
    match texture_upload::join(texture_upload::Change::Parts(parts), texture_upload::Change::Parts(fresh.iter().map(|&l| level_part(tex, l)).collect())) {
        texture_upload::Change::Parts(p) => Some(p),
        _ => None,
    }
}

/// (`vram::level_pages`) Before an upload of title texture `r`: its levels with texels in `subs`
/// (its subresources as they go up) get their video memory pages if they have none, and those
/// with pages and no texels now give them back (`vram::unmap_levels`) - a texture placed with
/// lazy levels; any other: nothing to do. A level of zeros has no texels: a streamed
/// texture's larger levels before the title has memory behind them (read as zeros,
/// `read_committed`). It keeps no pages, reads as zeros as it would with them, and its copy goes
/// to tiles that are not mapped, which drops it (tiled resources tier 2). Returns the levels that
/// got pages now (`vram::map_levels`).
#[cfg(test)]
unsafe fn map_levels_from_present(r: &ID3D12Resource, count: usize, present: Vec<u32>) -> Vec<u32> {
    // a level that had texels and has none now: the title took its memory, and it gives back its
    // pages (this upload would only have written zeros to them)
    let zero: Vec<u32> = (0..count as u32).filter(|l| !present.contains(l)).collect();
    super::super::vram::unmap_levels(r, &zero);
    super::super::vram::map_levels(r, Some(&present))
}

#[cfg(test)]
pub(super) unsafe fn map_levels_with_texels(r: &ID3D12Resource, subs: &[Subresource]) -> Vec<u32> {
    if !super::super::vram::has_lazy_levels(r.as_raw() as usize) {
        return Vec::new();
    }
    // (one slice: its subresources are its levels)
    let present: Vec<u32> = subs.iter().enumerate().filter(|(_, s)| !all_zero(&s.data)).map(|(i, _)| i as u32).collect();
    map_levels_from_present(r, subs.len(), present)
}

/// Whether every byte of `b` is zero (eight at a time: gigabytes a second where it is).
#[cfg(test)]
pub(super) fn all_zero(b: &[u8]) -> bool {
    let mut words = b.chunks_exact(8);
    words.all(|w| u64::from_ne_bytes(w.try_into().unwrap()) == 0) && words.remainder().iter().all(|&x| x == 0)
}

/// `UCL_TRACE_FRAME`: how much of a title texture's top level is not zero, each time it is
/// uploaded (the first 48 uploads of textures of 64x64 and more).
pub(super) fn note_content(va: usize, r: &ID3D12Resource, subs: &[texture::Subresource]) {
    static N: AtomicU64 = AtomicU64::new(0);
    let Some(top) = subs.first() else { return };
    let d = unsafe { r.GetDesc() };
    if d.Width < 64 || d.Height < 64 || N.fetch_add(1, Ordering::Relaxed) >= 48 {
        return;
    }
    let nonzero = top.data.iter().filter(|&&b| b != 0).count();
    crate::xlog_info!(
        "frame trace: title texture at {va:#x} ({}x{} format {}) uploaded: {nonzero} of {} bytes of level 0 not zero",
        d.Width,
        d.Height,
        d.Format.0,
        top.data.len()
    );
}

/// `UCL_TRACE_FRAME`: what the GPU holds in each level of the first slice of title texture `res`
/// (read back on UCL's queue; the texture is taken to be in a shader-resource state) against the
/// CPU's view of the memory now. Each texture once, four at most (`UCL_TRACE_PROBES=n`: n).
pub unsafe fn probe_gpu_content(res: usize) {
    static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("UCL_TRACE_PROBES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4));
    {
        let mut g = SEEN.lock().unwrap();
        if g.contains(&res) || g.len() >= most {
            return;
        }
        g.push(res);
    }
    let Some((device, va, tex, gpu_written, paged)) = TEXTURES.lock().unwrap().by_res.get(&res).map(|e| (e.device, e.src, Arc::clone(&e.tex), e.gpu_written, e.paged)) else { return };
    let d = device as *mut c_void;
    let deferred_real = if super::super::vram::is_deferred(res) {
        let Some(real) = super::super::vram::materialized_resource(res) else { return };
        Some(real)
    } else {
        None
    };
    let r = deferred_real.as_ref().map_or(res as *mut c_void, |x| x.as_raw());
    let (Some(dev), Some(r)) = (ID3D12Device::from_raw_borrowed(&d), ID3D12Resource::from_raw_borrowed(&r)) else { return };
    let rd = r.GetDesc();
    let levels = (rd.MipLevels as usize).clamp(1, 16);
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); levels];
    let (mut rows, mut row_bytes, mut total) = (vec![0u32; levels], vec![0u64; levels], 0u64);
    dev.GetCopyableFootprints(&rd, 0, levels as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), Some(&mut total));
    let result = own_work(|| -> Result<Vec<Vec<u8>>, String> {
        let queue = upload_queue(dev, device)?;
        super::super::vram::before_execute(&queue);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
        let _marker_guard = super::super::submit_markers::UclListGuard::new(list.as_raw());
        super::super::submit_markers::begin_ucl_list(dev, &list, "tex-probe");
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb,
        )
        .map_err(|e| e.to_string())?;
        let rb = rb.ok_or("no readback buffer")?;
        let barrier = |sub: u32, a: D3D12_RESOURCE_STATES, b: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(r), Subresource: sub, StateBefore: a, StateAfter: b }),
            },
        };
        let srv = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        for (i, fp) in fps.iter().enumerate() {
            list.ResourceBarrier(&[barrier(i as u32, srv, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.ResourceBarrier(&[barrier(i as u32, D3D12_RESOURCE_STATE_COPY_SOURCE, srv)]);
        }
        super::super::submit_markers::close_ucl_list(&list, super::super::submit_markers::OpKind::Copy).map_err(|e| e.to_string())?;
        let cmd: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
        super::super::real::native_queue_execute(&queue, &cmd);
        texture::wait(dev, &queue)?;
        let mut p: *mut c_void = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(levels);
        for (i, fp) in fps.iter().enumerate() {
            let mut level = Vec::with_capacity(rows[i] as usize * row_bytes[i] as usize);
            for y in 0..rows[i] as usize {
                level.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row_bytes[i] as usize));
            }
            out.push(level);
        }
        rb.Unmap(0, None);
        Ok(out)
    });
    // (a texture read through its pages: where they are kept, with a table of its own)
    let pages = if paged { page_map(va, tex.size() as usize, false) } else { None };
    let cpu = subresources_in(va, &tex, pages.as_deref());
    match result {
        Ok(gpu) => {
            let nonzero = |b: &[u8]| b.iter().filter(|&&x| x != 0).count();
            let per: Vec<String> = gpu
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    let c = cpu.get(i).map_or(&[][..], |s| s.data.as_slice());
                    format!("L{i} {} B: GPU {} not zero, CPU {}, {} equal", g.len(), nonzero(g), nonzero(c), g.iter().zip(c.iter()).filter(|(a, b)| a == b).count())
                })
                .collect();
            crate::xlog_info!(
                "frame trace: GPU content of title texture {res:#x} at {va:#x} ({}x{} format {}, {} mips, GPU-written {gpu_written}): {}; first bytes of level 0 {:02x?}",
                rd.Width,
                rd.Height,
                rd.Format.0,
                rd.MipLevels,
                per.join("; "),
                gpu.first().map_or(&[][..], |g| &g[..g.len().min(16)])
            );
        }
        Err(e) => crate::xlog_warn!("frame trace: GPU content of title texture {res:#x}: {e}"),
    }
}

/// UCL's upload queues made so far.
pub(in crate::hle::d3d12x) fn upload_queues() -> Vec<ID3D12CommandQueue> {
    QUEUES.lock().unwrap().values().cloned().collect()
}

/// UCL's queue for uploads on `dev`.
pub(super) unsafe fn upload_queue(dev: &ID3D12Device, device: usize) -> Result<ID3D12CommandQueue, String> {
    let mut q = QUEUES.lock().unwrap();
    if let Some(q) = q.get(&device) {
        return Ok(q.clone());
    }
    let made: ID3D12CommandQueue = own_work(|| {
        dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
    })
    .map_err(|e| e.to_string())?;
    q.insert(device, made.clone());
    Ok(made)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn create_upload_queue_for_test(dev: &ID3D12Device) -> Result<ID3D12CommandQueue, String> {
    upload_queue(dev, dev.as_raw() as usize)
}
