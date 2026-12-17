//! The res buffer of a recording, and binding the stages of a two-pass draw.
use super::*;

unsafe fn install_res_buffer(this: *mut c_void, entry: TwoPassBuf) -> (ID3D12Resource, u64, u64) {
    let (buf, cap) = (entry.res.clone(), entry.bytes);
    let va = buf.GetGPUVirtualAddress();
    let dred_ei = super::super::dred::dred_ei();
    let (raw, id) = if dred_ei { (entry.res.as_raw() as usize, entry.id) } else { (0, 0) };
    let taken = with(this, |s| {
        mark_two_pass_tracking(this, &mut s.res_untracked);
        if let Some(old) = s.res_buf.replace(entry) {
            s.res_retired.push(old);
        }
        dred_ei.then(|| (swap_hold(raw, id, cap, va, this as usize, s.serial), s.serial))
    });
    if let Some((prev, serial)) = taken {
        finish_take(prev, this as usize, serial);
    }
    track_two_pass_list(this as usize);
    (buf, va, cap)
}

pub(super) unsafe fn try_ensure_res_buffer_exact_with_cap(this: *mut c_void, need_bytes: u64, budget_cap: u64) -> Result<Option<(ID3D12Resource, u64, u64)>, String> {
    let need = record_buffer_bytes(need_bytes);
    if let Some((buf, cap)) = with(this, |s| s.res_buf.as_ref().filter(|b| b.bytes >= need).map(|b| (b.res.clone(), b.bytes))) {
        let va = buf.GetGPUVirtualAddress();
        return Ok(Some((buf, va, cap)));
    }
    let dev = super::super::real::list_device(this).ok_or("no device for two-pass buffer")?;
    let Some(entry) = acquire_two_pass_buf_with_cap(&dev, need, need.saturating_mul(2), u64::MAX, "two-pass res buffer", budget_cap, std::time::Duration::ZERO)? else {
        return Ok(None);
    };
    Ok(Some(install_res_buffer(this, entry)))
}

/// The record buffer of this list for `need_bytes` (shrinking to `min_fit_bytes` if the cap is
/// full after waiting on in-flight fences): buffer, address, bytes.
pub(super) unsafe fn ensure_res_buffer_with_cap(this: *mut c_void, need_bytes: u64, min_fit_bytes: u64, budget_cap: u64, total_cap: u64) -> Result<(ID3D12Resource, u64, u64), String> {
    let need = record_buffer_bytes(need_bytes);
    let existing = with(this, |s| s.res_buf.as_ref().map(|b| (b.res.clone(), b.bytes)));
    let existing_cap = existing.as_ref().map_or(0, |(_, c)| *c);
    if let Some((buf, cap)) = &existing {
        if *cap >= need {
            let va = buf.GetGPUVirtualAddress();
            return Ok((buf.clone(), va, *cap));
        }
    }
    let dev = super::super::real::list_device(this).ok_or("no device for two-pass buffer")?;
    let entry = match acquire_res_buf_with_cap(&dev, need, min_fit_bytes, existing_cap, budget_cap, FENCE_WAIT_LIMIT)? {
        Some(e) => e,
        None => {
            if let Some((buf, cur_cap)) = existing {
                if cur_cap >= record_buffer_bytes(min_fit_bytes) {
                    note_two_pass(TP_SHRUNK);
                    let va = buf.GetGPUVirtualAddress();
                    return Ok((buf, va, cur_cap));
                }
            }
            return Err(refuse_two_pass("two-pass res buffer", need, budget_cap, total_cap));
        }
    };
    Ok(install_res_buffer(this, entry))
}

/// The `io` block of a two-pass stage: its user SGPRs (`compute_pass`: the MS layout) with the
/// argument table at `table_at`, and the high dword of unified memory's base, as the other binds
/// write it (the translated pair picks each access's memory window from it). After the
/// arguments, the addresses of the view heap and the sampler heap set (`heaps`) when the root
/// signature has its shaders index them (`console_list::with_heaps`): the console's mesh
/// stages take them there as its compute and graphics stages do (s23 / s24 for a mesh stage
/// with three tables, a root view and two constants).
#[cfg(test)]
pub(super) fn two_pass_io(
    layout: Option<&Layout>,
    args: &[u8],
    table_at: u64,
    compute_pass: bool,
    uma_base: usize,
    heaps: [u32; 2],
) -> [u32; crate::gpu::recomp::KERNEL_SGPRS] {
    two_pass_io_with_quad_mask(layout, args, table_at, compute_pass, uma_base, heaps, 0)
}

pub(super) fn two_pass_io_with_quad_mask(
    layout: Option<&Layout>,
    args: &[u8],
    table_at: u64,
    compute_pass: bool,
    uma_base: usize,
    heaps: [u32; 2],
    quad_mask_inv: u64,
) -> [u32; crate::gpu::recomp::KERNEL_SGPRS] {
    let mut io = [0u32; crate::gpu::recomp::KERNEL_SGPRS];
    match layout {
        Some(l) if compute_pass => console_list::fill_user_data_ms(l, args, table_at, heaps, &mut io),
        Some(l) => console_list::fill_user_data_gfx(l, args, table_at, heaps, &mut io),
        None if compute_pass => {
            io[8] = table_at as u32;
            io[9] = (table_at >> 32) as u32;
        }
        None => {
            io[0] = table_at as u32;
            io[1] = (table_at >> 32) as u32;
        }
    }
    io[crate::gpu::recomp::IO_UMA_BASE_HI] = (uma_base as u64 >> 32) as u32;
    if !compute_pass {
        io[crate::gpu::recomp::IO_QUAD_SAMPLE_MASK_LO] = quad_mask_inv as u32;
        io[crate::gpu::recomp::IO_QUAD_SAMPLE_MASK_HI] = (quad_mask_inv >> 32) as u32;
    }
    io
}

pub(super) unsafe fn bind_two_pass_stage(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    real_mesh_pso: usize,
    tp: &super::super::real::TwoPassPso,
    res_va: u64,
    compute_pass: bool,
) -> Result<StageBind, String> {
    // the pair is translated with heap windows when they are on (`pso::mem_windows`): as `bind_abi`
    let stage = prepare_two_pass_stage_inner(this, real_mesh_pso, tp, res_va, compute_pass, 0, true)?;
    emit_two_pass_stage(list, &stage, compute_pass);
    Ok(stage)
}

/// What a two-pass stage binds: its root signature, pipeline and root views – the io block made
/// from the title's root arguments as they are when it is prepared, the records, the memory
/// windows (`prepare_two_pass_stage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StageBind {
    pub(super) rs: usize,
    pub(super) pso: usize,
    pub(super) views: [u64; 6],
}

/// `stage` on `list`: root signature, root views, pipeline (bypassing command-list hooks so
/// internal pass switches never clobber title `BindState` or `ListState`).
pub(super) unsafe fn emit_two_pass_stage(list: &ID3D12GraphicsCommandList, stage: &StageBind, compute_pass: bool) {
    let raw_list = list.as_raw();
    invalidate_pc_root_cache(raw_list, !compute_pass);
    let (rs_raw, pso_raw) = (stage.rs as *mut c_void, stage.pso as *mut c_void);
    if ID3D12RootSignature::from_raw_borrowed(&rs_raw).is_none()
        || ID3D12PipelineState::from_raw_borrowed(&pso_raw).is_none()
    {
        return;
    }
    if compute_pass {
        super::super::real::native_set_compute_root_signature(raw_list, stage.rs);
        for (k, &v) in stage.views.iter().enumerate() {
            super::super::real::native_set_compute_root_uav(raw_list, k as u32, v);
        }
    } else {
        super::super::real::native_set_graphics_root_signature(raw_list, stage.rs);
        for (k, &v) in stage.views.iter().enumerate() {
            super::super::real::native_set_graphics_root_uav(raw_list, k as u32, v);
        }
    }
    super::super::real::native_set_pipeline_state(raw_list, stage.pso);
}

/// Allocate (or reuse from `cached_table_ms` / `cached_table_gfx`) the argument table and write a
/// freshly allocated `io` block for one two-pass stage while holding `&mut State`.
pub(super) unsafe fn write_two_pass_stage_locked(
    s: &mut State,
    u: &crate::gpu::uma::Uma,
    compute_pass: bool,
    group_base: u32,
) -> Result<usize, String> {
    let args_len = s.args_gfx.len();
    let inline = s
        .layout_gfx
        .as_ref()
        .map_or(0, |l| if compute_pass { l.inline_ms } else { l.inline_gfx } as usize)
        .min(args_len);
    let cached = if compute_pass { s.cached_table_ms } else { s.cached_table_gfx };
    let table_at = match cached {
        Some(c) if c.inline == inline && c.args_len == args_len => c.table_at,
        _ => {
            let table_bytes = (args_len - inline).max(16);
            let p = s
                .arena
                .take(u, table_bytes, 256, &mut s.uma)
                .ok_or("unified memory is full")?;
            let spill = &s.args_gfx[inline..];
            if !spill.is_empty() {
                std::ptr::copy_nonoverlapping(spill.as_ptr(), p, spill.len());
            }
            let addr = p as usize;
            let entry = Some(CachedTable { inline, args_len, table_at: addr });
            if compute_pass {
                s.cached_table_ms = entry;
            } else {
                s.cached_table_gfx = entry;
            }
            addr
        }
    };
    let io_bytes = crate::gpu::recomp::KERNEL_SGPRS * std::mem::size_of::<u32>();
    let io_ptr = s
        .arena
        .take(u, io_bytes, 256, &mut s.uma)
        .ok_or("unified memory is full")?;
    let mut io = two_pass_io_with_quad_mask(
        s.layout_gfx.as_deref(),
        &s.args_gfx,
        table_at as u64,
        compute_pass,
        u.base(),
        s.heaps,
        s.quad_sample_mask_inv,
    );
    io[crate::gpu::recomp::IO_MESH_GROUP_BASE] = group_base;
    write_abi_io(&io, io_ptr);
    Ok(io_ptr as usize)
}

unsafe fn finish_stage_bind(
    this: *mut c_void,
    u: &crate::gpu::uma::Uma,
    first: u64,
    io_at: usize,
    res_va: u64,
    rs: usize,
    pso: usize,
    compute_pass: bool,
) -> Result<StageBind, String> {
    let stage_site = if compute_pass {
        super::super::va_checks::Site::TwoPassCompute
    } else {
        super::super::va_checks::Site::TwoPassGraphics
    };
    let va = |p: usize| match super::super::real::uma_va_of(p) {
        Some(v) => v,
        None => {
            super::super::va_checks::note(stage_site, super::super::va_checks::Reason::IoFallback, || super::super::va_checks::Detail {
                console: p as u64,
                pc: first,
                bytes: 256,
                cover: super::super::va_checks::Cover::None,
                list: this as usize,
                label: super::super::va_checks::pso_label(pso),
                cause: None,
            });
            first
        }
    };
    if rs == 0 {
        return Err("two-pass root signature".into());
    }
    if pso == 0 {
        return Err(if compute_pass { "two-pass compute pipeline" } else { "two-pass mesh pipeline" }.into());
    }
    let checked_windows = if super::super::va_checks::on() { u.shader_windows().min(4) } else { 0 };
    let w = |k: usize| {
        let win_va = super::super::real::uma_window_va(k).filter(|&v| v != 0);
        if win_va.is_none() && k < checked_windows {
            super::super::va_checks::note(stage_site, super::super::va_checks::Reason::WindowMissing, || super::super::va_checks::Detail {
                console: u.window(k).0 as u64,
                pc: first,
                bytes: 0,
                cover: super::super::va_checks::Cover::Window { k, buf: u.buffer_size(k) as u64, room: 0 },
                list: this as usize,
                label: super::super::va_checks::pso_label(pso),
                cause: None,
            });
        }
        win_va.unwrap_or(first)
    };
    Ok(StageBind { rs, pso, views: [va(io_at), res_va, w(0), w(1), w(2), w(3)] })
}

/// The binding of a two-pass stage with the title's root arguments as they are now, written to
/// unified memory (its io block and argument table): nothing is recorded on the list.
pub(super) unsafe fn prepare_two_pass_stage(
    this: *mut c_void, real_mesh_pso: usize, tp: &super::super::real::TwoPassPso,
    res_va: u64, compute_pass: bool, group_base: u32,
) -> Result<StageBind, String> {
    prepare_two_pass_stage_inner(this, real_mesh_pso, tp, res_va, compute_pass, group_base, false)
}

unsafe fn prepare_two_pass_stage_inner(
    this: *mut c_void,
    real_mesh_pso: usize,
    tp: &super::super::real::TwoPassPso,
    res_va: u64,
    compute_pass: bool,
    group_base: u32,
    ensure_heap: bool,
) -> Result<StageBind, String> {
    let Some(u) = crate::gpu::uma::get() else {
        if ensure_heap {
            ensure_view_heap_cached(this);
        }
        return Err("no unified memory".into());
    };
    let first = match first_window(super::super::real::uma_window_va(0), u.shadowed()) {
        Ok(v) => v,
        Err(e) => {
            if ensure_heap {
                ensure_view_heap_cached(this);
            }
            return Err(e);
        }
    };
    let span = view_span();
    let vw_gen = if span.1 != 0 { super::super::gpu_view_demand::generation() } else { (0, 0) };
    let check_va = super::super::va_checks::on();
    let mut wanted_views = SmallU64::<16>::new();
    let run_locked = |s: &mut State, set_heap: Option<super::super::list_x::EnsureViewHeapResult>, out_views: &mut SmallU64<16>| -> Result<Option<(usize, bool, Option<(Option<Arc<Layout>>, Vec<u8>)>)>, String> {
        match set_heap {
            Some(res) => {
                if res.cacheable {
                    s.heap_bound = true;
                    s.shared_view_bound = res.shared_view_bound;
                }
            }
            None => {
                if ensure_heap && !s.heap_bound {
                    return Ok(None);
                }
            }
        }
        let io_at = write_two_pass_stage_locked(s, u, compute_pass, group_base)?;
        let quad_mask_active = s.quad_sample_mask_inv != 0;
        collect_want_views_locked(s, true, span, vw_gen, super::super::gpu_view_demand::Path::MeshStage, out_views);
        let diag = check_va.then(|| (s.layout_gfx.clone(), s.args_gfx.clone()));
        Ok(Some((io_at, quad_mask_active, diag)))
    };
    let (io_at, quad_mask_active, diag) = match with(this, |s| run_locked(s, None, &mut wanted_views))? {
        Some(res) => res,
        None => {
            let shared = super::super::list_x::ensure_view_heap(this);
            with(this, |s| run_locked(s, Some(shared), &mut wanted_views))?.unwrap()
        }
    };
    let (stage_pso, rs) = if compute_pass {
        (tp.compute, tp.compute_rs)
    } else if quad_mask_active {
        super::super::real::quad_mask_variant::resolve_two_pass_or_base(real_mesh_pso, tp.mesh_rs)
    } else {
        (real_mesh_pso, tp.mesh_rs)
    };
    if let Some((layout, args)) = diag {
        check_root_views(layout.as_deref(), &args, super::super::va_checks::Site::TranslatedRootTwoPass, this as usize, stage_pso);
    }
    for &va in wanted_views.as_slice() {
        super::super::gpu_view_demand::want_with_gen(super::super::gpu_view_demand::Path::MeshStage, va, ROOT_VIEW_BYTES, vw_gen);
    }
    finish_stage_bind(this, u, first, io_at, res_va, rs, stage_pso, compute_pass)
}

/// Prepare both stages (`compute`, `mesh`, with `group_base == 0`) of a deferred two-pass draw
/// under a single bind-state lock, also ensuring descriptor heaps on the cold first draw.
pub(super) unsafe fn prepare_two_pass_pair(
    this: *mut c_void,
    real_mesh_pso: usize,
    tp: &super::super::real::TwoPassPso,
    res_va: u64,
) -> Result<(StageBind, StageBind), String> {
    let Some(u) = crate::gpu::uma::get() else {
        ensure_view_heap_cached(this);
        return Err("no unified memory".into());
    };
    let first = match first_window(super::super::real::uma_window_va(0), u.shadowed()) {
        Ok(v) => v,
        Err(e) => {
            ensure_view_heap_cached(this);
            return Err(e);
        }
    };
    let span = view_span();
    let vw_gen = if span.1 != 0 { super::super::gpu_view_demand::generation() } else { (0, 0) };
    let check_va = super::super::va_checks::on();
    let mut wanted_views = SmallU64::<16>::new();
    let run_locked = |s: &mut State, set_heap: Option<super::super::list_x::EnsureViewHeapResult>, out_views: &mut SmallU64<16>| -> Result<Option<(usize, usize, bool, Option<(Option<Arc<Layout>>, Vec<u8>)>)>, String> {
        match set_heap {
            Some(res) => {
                if res.cacheable {
                    s.heap_bound = true;
                    s.shared_view_bound = res.shared_view_bound;
                }
            }
            None => {
                if !s.heap_bound {
                    return Ok(None);
                }
            }
        }
        let io_compute = write_two_pass_stage_locked(s, u, true, 0)?;
        let io_mesh = write_two_pass_stage_locked(s, u, false, 0)?;
        let quad_mask_active = s.quad_sample_mask_inv != 0;
        collect_want_views_locked(s, true, span, vw_gen, super::super::gpu_view_demand::Path::MeshStage, out_views);
        let diag = check_va.then(|| (s.layout_gfx.clone(), s.args_gfx.clone()));
        Ok(Some((io_compute, io_mesh, quad_mask_active, diag)))
    };
    let (io_compute, io_mesh, quad_mask_active, diag) = match with(this, |s| run_locked(s, None, &mut wanted_views))? {
        Some(res) => res,
        None => {
            let shared = super::super::list_x::ensure_view_heap(this);
            with(this, |s| run_locked(s, Some(shared), &mut wanted_views))?.unwrap()
        }
    };
    let (mesh_pso, mesh_rs) = if quad_mask_active {
        super::super::real::quad_mask_variant::resolve_two_pass_or_base(real_mesh_pso, tp.mesh_rs)
    } else {
        (real_mesh_pso, tp.mesh_rs)
    };
    if let Some((layout, args)) = diag {
        check_root_views(layout.as_deref(), &args, super::super::va_checks::Site::TranslatedRootTwoPass, this as usize, tp.compute);
        check_root_views(layout.as_deref(), &args, super::super::va_checks::Site::TranslatedRootTwoPass, this as usize, mesh_pso);
    }
    for &va in wanted_views.as_slice() {
        super::super::gpu_view_demand::want_with_gen(super::super::gpu_view_demand::Path::MeshStage, va, ROOT_VIEW_BYTES, vw_gen);
    }
    let compute = finish_stage_bind(this, u, first, io_compute, res_va, tp.compute_rs, tp.compute, true)?;
    let mesh = finish_stage_bind(this, u, first, io_mesh, res_va, mesh_rs, mesh_pso, false)?;
    Ok((compute, mesh))
}
