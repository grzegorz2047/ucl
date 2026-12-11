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
pub(super) fn two_pass_io(layout: Option<&Layout>, args: &[u8], table_at: u64, compute_pass: bool, uma_base: usize, heaps: [u32; 2]) -> Vec<u32> {
    let mut io = match layout {
        Some(l) if compute_pass => console_list::with_heaps(l, None, console_list::user_data_ms(l, args, table_at), heaps),
        Some(l) => console_list::with_heaps(l, None, console_list::user_data_gfx(l, args, table_at), heaps),
        None if compute_pass => {
            let mut v = vec![0u32; 16];
            v[8] = table_at as u32;
            v[9] = (table_at >> 32) as u32;
            v
        }
        None => vec![table_at as u32, (table_at >> 32) as u32],
    };
    io.resize(crate::gpu::recomp::KERNEL_SGPRS, 0);
    io[crate::gpu::recomp::IO_UMA_BASE_HI] = (uma_base as u64 >> 32) as u32;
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
    super::super::list_x::ensure_view_heap(this);
    let stage = prepare_two_pass_stage(this, real_mesh_pso, tp, res_va, compute_pass, 0)?;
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

/// `stage` on `list`: root signature, root views, pipeline.
pub(super) unsafe fn emit_two_pass_stage(list: &ID3D12GraphicsCommandList, stage: &StageBind, compute_pass: bool) {
    let (rs_raw, pso_raw) = (stage.rs as *mut c_void, stage.pso as *mut c_void);
    let (Some(rs), Some(pc)) = (ID3D12RootSignature::from_raw_borrowed(&rs_raw), ID3D12PipelineState::from_raw_borrowed(&pso_raw)) else { return };
    if compute_pass {
        list.SetComputeRootSignature(rs);
        for (k, &v) in stage.views.iter().enumerate() {
            list.SetComputeRootUnorderedAccessView(k as u32, v);
        }
    } else {
        list.SetGraphicsRootSignature(rs);
        for (k, &v) in stage.views.iter().enumerate() {
            list.SetGraphicsRootUnorderedAccessView(k as u32, v);
        }
    }
    list.SetPipelineState(pc);
}

/// The binding of a two-pass stage with the title's root arguments as they are now, written to
/// unified memory (its io block and argument table): nothing is recorded on the list.
pub(super) unsafe fn prepare_two_pass_stage(
    this: *mut c_void, real_mesh_pso: usize, tp: &super::super::real::TwoPassPso,
    res_va: u64, compute_pass: bool, group_base: u32,
) -> Result<StageBind, String> {
    let u = crate::gpu::uma::get().ok_or("no unified memory")?;
    let first = first_window(super::super::real::uma_window_va(0), u.shadowed())?;
    let (layout, args, heaps) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone(), s.heaps));
    let stage_pso = if compute_pass { tp.compute } else { real_mesh_pso };
    check_root_views(layout.as_deref(), &args, super::super::va_checks::Site::TranslatedRootTwoPass, this as usize, stage_pso);
    want_root_views(layout.as_deref(), &args, super::super::view_want::Path::MeshStage);
    let copy = |bytes: &[u8]| -> Result<usize, String> {
        let p = with(this, |s| s.arena.take(u, bytes.len().max(16), 256, &mut s.uma)).ok_or("unified memory is full")?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        Ok(p as usize)
    };
    let inline = layout
        .as_ref()
        .map_or(0, |l| if compute_pass { l.inline_ms } else { l.inline_gfx } as usize)
        .min(args.len());
    let table_at = copy(&args[inline..])?;
    let mut io = two_pass_io(layout.as_deref(), &args, table_at as u64, compute_pass, u.base(), heaps);
    io[crate::gpu::recomp::IO_MESH_GROUP_BASE] = group_base;
    let io_at = copy(&io.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
    let stage_site = if compute_pass { super::super::va_checks::Site::TwoPassCompute } else { super::super::va_checks::Site::TwoPassGraphics };
    let va = |p: usize| match super::super::real::uma_va_of(p) {
        Some(v) => v,
        None => {
            super::super::va_checks::note(stage_site, super::super::va_checks::Reason::IoFallback, || super::super::va_checks::Detail {
                console: p as u64,
                pc: first,
                bytes: 256,
                cover: super::super::va_checks::Cover::None,
                list: this as usize,
                label: super::super::va_checks::pso_label(stage_pso),
                cause: None,
            });
            first
        }
    };
    let rs = if compute_pass { tp.compute_rs } else { tp.mesh_rs };
    if rs == 0 {
        return Err("two-pass root signature".into());
    }
    let pso = stage_pso;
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
