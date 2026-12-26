//! ExecuteIndirect of console code, and the order of its arguments.
use super::*;

/// #59 ExecuteIndirect(signature, max count, arguments, offset, count buffer, offset): with a
/// translated pipeline, on UCL's ABI with the kept root arguments (signatures that change root
/// arguments themselves cannot be – skipped, logged)
pub(in crate::hle::d3d12x) unsafe extern "system" fn execute_indirect(this: *mut c_void, sig: usize, max: u32, args: usize, args_off: u64, count_buf: usize, count_off: u64) {
    execute_indirect_classified(this, sig, max, args, args_off, count_buf, count_off, indirect_signature(sig))
}

pub(in crate::hle::d3d12x) unsafe fn execute_indirect_classified(
    this: *mut c_void, sig: usize, max: u32, args: usize, args_off: u64,
    count_buf: usize, count_off: u64, signature: IndirectSignatureInfo,
) {
    let inputs = (max != 0 && args != 0 && producer_links::enabled())
        .then(|| producer_links::read_addresses(args, args_off, count_buf, count_off));
    let (pso, resolution) = with(this, |state| {
        state.reads_indirect |= max != 0 && args != 0;
        if let Some(inputs) = inputs {
            state.indirect_inputs.extend(inputs.into_iter().flatten());
        }
        (state.pso, state.resolution.clone())
    });
    let _ = execute_indirect_snapshot(
        this, sig, max, args, args_off, count_buf, count_off, signature, pso, resolution, true,
    );
}

/// A put-off dispatching ExecuteIndirect recorded at the submit (`list_x`): as the title's call,
/// never put off again. Returns `true` iff indirect work was actually emitted onto `this`
/// (`false` when skipped or dropped).
pub(in crate::hle::d3d12x) unsafe fn execute_indirect_retained(
    this: *mut c_void, sig: usize, max: u32, args: usize, args_off: u64,
    count_buf: usize, count_off: u64, signature: IndirectSignatureInfo,
) -> bool {
    let (pso, resolution) = with(this, |state| (state.pso, state.resolution.clone()));
    execute_indirect_snapshot(
        this, sig, max, args, args_off, count_buf, count_off, signature, pso, resolution, false,
    )
}

/// The pipeline a DispatchMesh or ExecuteIndirect of the bound `pso` draws or dispatches with: its
/// retained bind resolved once (waited for within `UCL_PSO_WAIT_MS`), and whether that is still the
/// stand-in of a pipeline being built. None: the retained identity is unavailable (fail-closed).
pub(super) fn resolve_indirect_pipeline(
    list: usize,
    pso: usize,
    resolution: Option<super::super::pso_async::PipelineResolution>,
) -> Option<(usize, bool)> {
    match resolution {
        Some(resolution) => match resolution.resolve_for_indirect() {
            super::super::pso_async::IndirectPipelineChoice::Exact { raw, generation } => {
                super::super::list_x::record_native_generation(list, Some(generation));
                Some((raw, false))
            }
            super::super::pso_async::IndirectPipelineChoice::InitialFallback { raw, bound_unbuilt } => {
                Some((raw, bound_unbuilt))
            }
            super::super::pso_async::IndirectPipelineChoice::Unavailable => None,
        },
        None => (pso != 0).then_some((pso, false)),
    }
}

/// Host offset and corresponding remaining console range, if tracked. Native
/// resources without a console mapping still need aligned, non-wrapping offsets.
fn indirect_range(resource: usize, offset: u64, bytes: u64) -> Option<(u64, Option<(usize, usize)>)> {
    let host = offset.checked_add(super::super::real::buffer_delta(resource))?;
    if (offset | host) & 3 != 0 {
        return None;
    }
    host.checked_add(bytes)?;
    let console = match super::super::real::console_buffer(resource) {
        Some((base, size)) => {
            let remaining = size.checked_sub(usize::try_from(offset).ok()?)?;
            if bytes > remaining as u64 {
                return None;
            }
            base.checked_add(size)?;
            Some((base + offset as usize, remaining))
        }
        None => None,
    };
    Some((host, console))
}

unsafe fn execute_indirect_snapshot(
    this: *mut c_void, sig: usize, max: u32, args: usize, args_off: u64,
    count_buf: usize, count_off: u64, signature: IndirectSignatureInfo, raw_pso: usize,
    resolution: Option<super::super::pso_async::PipelineResolution>, allow_defer: bool,
) -> bool {
    type F = unsafe extern "system" fn(*mut c_void, usize, u32, usize, u64, usize, u64);
    let pc: F = std::mem::transmute(super::super::real::orig_fn(this, 59));
    let dispatches = signature.dispatches();
    let _detail = crate::stall::detail_span(if dispatches { crate::stall::StallKind::DetailDispatch } else { crate::stall::StallKind::DetailDraw });
    let _t = super::super::write_watch_stats::deep().then(|| {
        crate::hle::api_cost::time(if dispatches {
            crate::hle::api_cost::Call::DispatchRecord
        } else {
            crate::hle::api_cost::Call::DrawRecord
        })
    });
    // Validate before capture reads CPU addresses or the dispatch is deferred.
    if max == 0 {
        return false;
    }
    if left_out_for_parts(signature, false) {
        return false;
    }
    let stride = signature.record_stride();
    let arguments = indirect_range(args, args_off, u64::from(stride.max(4)));
    let counter = if count_buf == 0 { Some((0, None)) } else { indirect_range(count_buf, count_off, 4) };
    let (Some((pc_args, commands_at)), Some((pc_count, counter_at))) = (arguments, counter) else {
        count_indirect_skip(dispatches);
        return false;
    };
    let count_at = counter_at.map(|(at, _)| at);
    super::super::sparse::note_buffer_use(this as usize, args);
    super::super::sparse::note_buffer_use(this as usize, count_buf);
    let max = if let Some((_, n)) = commands_at.filter(|_| stride != 0) {
        let fits = commands_in(n, stride, max);
        if fits < max {
            // With a count buffer max is an upper bound. Without it dropping
            // the tail would silently change an exact command count.
            if count_buf == 0 {
                count_indirect_skip(dispatches);
                return false;
            }
            note_clamped_indirect(max, fits, n);
        }
        fits
    } else {
        max
    };
    if pc_args.checked_add(u64::from(max) * u64::from(stride)).is_none() {
        count_indirect_skip(dispatches);
        return false;
    }
    if super::super::title_textures::hot_looks_enabled() {
        if let Some((base, remaining)) = commands_at {
            let bytes = usize::try_from(u64::from(max).saturating_mul(u64::from(stride.max(4))))
                .unwrap_or(remaining)
                .min(remaining);
            super::super::list_x::record_sparse_read(this, base, bytes);
        }
        if let Some((base, _)) = counter_at {
            super::super::list_x::record_sparse_read(this, base, 4);
        }
    }
    let captured = super::super::capture::on() && dispatches;
    let _c = capture_work(this, || super::super::capture::indirect(sig, captured, max, args, args_off, count_buf, count_off), !captured);
    let retained_compute = resolution.as_ref().map(|resolution| resolution.is_compute());
    // (a dispatching one whose pipeline would be waited for here: at the submit, `list_x`;
    // recorded there through `execute_indirect_retained`, with everything below. The deferred
    // two-pass draws before it are recorded first)
    if allow_defer && dispatches && retained_compute == Some(true) {
        let resolution = resolution.as_ref().unwrap();
        if resolution.submit_demand_pending() {
            flush_two_pass(this, RunEnd::Draw);
        }
        if super::super::list_x::defer_retained(this, resolution, super::super::list_x::Deferred::Indirect {
            sig, max, args, args_off, count_buf, count_off, signature,
        }) {
            super::super::capture::outcome(super::super::capture::Outcome::Deferred);
            return false;
        }
    }
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::ExecuteIndirect);
    let Some((pso, bound_unbuilt)) = resolve_indirect_pipeline(this as usize, raw_pso, resolution) else {
        ei_work(this, dispatches, super::super::targets::SKIPPED);
        count_indirect_skip(dispatches);
        return false;
    };
    if !dispatches {
        super::super::list_x::note_quad_mask_draw(this, pso, false, max, 1);
    }
    if super::super::targets::enabled() && dispatches {
        super::super::targets::note_indirect_compute(raw_pso, commands_at, count_at, count_buf != 0, max, super::super::indirect_guard::plain_dispatch(sig));
    }
    let args_off_title = args_off;
    let (args_off, count_off) = (pc_args, pc_count);
    let tp = match draw_pipeline(pso, bound_unbuilt) {
        DrawPipeline::TwoPass(tp) => Some(tp),
        DrawPipeline::DirectMesh => {
            let Some(msig) = dispatch_mesh_sig_of(sig).filter(|_| !dispatches && !signature.root_changes()) else {
                ei_work(this, dispatches, super::super::targets::SKIPPED);
                count(DRAWS_SKIPPED);
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::xlog_warn!(
                        "D3D12.X: ExecuteIndirect with a direct 1-pass mesh pipeline and a non-plain DispatchMesh signature skipped"
                    );
                }
                return false;
            };
            if max == 0 || args == 0 {
                return false;
            }
            let validated = (|| -> Result<(usize, u32, Option<usize>), String> {
                let Some((src, n)) = commands_at else {
                    return Err(format!("its arguments are not in a console buffer in unified memory (buffer {args:#x} + {args_off_title:#x}, {max} commands of {} B)", msig.byte_stride));
                };
                let fits = commands_in(n, msig.byte_stride, max);
                if fits == 0 || (fits < max && count_buf == 0) {
                    return Err(format!("its commands do not fit its argument buffer (buffer {args:#x} + {args_off_title:#x}, {n} B left, {max} commands of {} B, count buffer {count_buf:#x})", msig.byte_stride));
                }
                if fits < max {
                    note_clamped_indirect(max, fits, n);
                }
                let count = match (count_buf, count_at) {
                    (0, _) => None,
                    (_, Some(p)) => Some(p),
                    _ => return Err("its count is not in a console buffer in unified memory".into()),
                };
                Ok((src, fits, count))
            })();
            let (src, max, count_ptr) = match validated {
                Ok(v) => v,
                Err(e) => {
                    ei_work(this, false, super::super::targets::SKIPPED);
                    count(DRAWS_SKIPPED);
                    if let Some(n) = indirect_skip_to_log(&e) {
                        crate::xlog_warn!(
                            "D3D12.X: direct 1-pass mesh ExecuteIndirect skipped: {e} ({n} for this reason so far)"
                        );
                    }
                    return false;
                }
            };
            if two_pass_defer()
                && defer_direct_mesh_indirect(this, pso, raw_pso, sig, msig, max, src, count_ptr)
            {
                return true;
            }
            flush_two_pass(this, RunEnd::Draw);
            let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return false };
            super::super::gpu_times::before(this, pso, super::super::gpu_times::Kind::DirectMesh, [max, 0, 0], true);
            let run = (|| -> Result<(), String> {
                let commands = max as usize * msig.byte_stride as usize;
                let batch = two_pass_batch();
                // Flatten `(x, y, z)` indirect dispatch grids into `(x * y * z, 1, 1)` on the GPU
                // so Y/Z planes never alias `v5` (`direct_mesh_init` cannot observe dynamic `SV_NumWorkgroups`).
                let (scaled, at, _scale) = make_scaled_args_buffer(
                    this, list, src, count_ptr, max, msig.byte_stride, msig.mesh_offset, 1, 65_535, 0, batch, None, 0,
                )?;
                let effective_pso = if quad_sample_mask_active(this) {
                    super::super::real::quad_mask_variant::resolve_graphics_or_base(pso)
                } else {
                    pso
                };
                let bind = bind_abi_direct_mesh_borrowed(this, list, raw_pso, effective_pso, None);
                if bind.is_ok() {
                    super::super::list_x::prepare_draw(this);
                    mark_rt_ds_dirty(this);
                    pc(this, sig, max, scaled.as_raw() as usize, at + commands as u64, 0, 0);
                }
                if !batch {
                    emit_transition(list, &scaled, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
                }
                bind
            })();
            super::super::gpu_times::after(this);
            match run {
                Ok(()) => {
                    ei_work(this, false, super::super::targets::RAN);
                    super::super::gpu_watchdog::note(raw_pso, super::super::gpu_watchdog::INDIRECT_DIRECT_MESH, [max, 0, 0]);
                    count(DRAWS);
                    return true;
                }
                Err(e) => {
                    ei_work(this, false, super::super::targets::SKIPPED);
                    count(DRAWS_SKIPPED);
                    if let Some(n) = indirect_skip_to_log(&e) {
                        crate::xlog_warn!(
                            "D3D12.X: direct 1-pass mesh ExecuteIndirect skipped: {e} ({n} for this reason so far)"
                        );
                    }
                    return false;
                }
            }
        }
        // A pipeline still being built (or whose build finished after the resolve): its
        // stand-in draws nothing, and the list may hold UCL's ABI root signature from a
        // translated draw before it – the PC call with that pair is invalid (debug layer 953,
        // "the currently set Root Signature doesn't match the currently set Pipeline State
        // Object"; a retail title's world then hung the GPU, 0x887a0006). Skipped, like a draw or
        // dispatch of such a pipeline.
        DrawPipeline::StandIn => {
            if dispatches {
                super::super::pso_async::note_cs_unbuilt_skip_pso(raw_pso);
            }
            ei_work(this, dispatches, super::super::targets::STANDIN);
            count_indirect_skip(dispatches);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: ExecuteIndirect with a pipeline that is still being built skipped");
            }
            return false;
        }
        DrawPipeline::Other => None,
    };
    if let Some(tp) = tp {
        // Only a noted DispatchMesh signature runs the two passes. Any other (one that changes
        // root arguments, or whose companion Dispatch signature could not be made) would reach
        // the PC call under the title's root signature with the pass-through mesh pipeline on
        // the list, whose shaders read their memory through root views the title's root
        // signature does not have.
        let Some(msig) = dispatch_mesh_sig_of(sig) else {
            ei_work(this, dispatches, super::super::targets::SKIPPED);
            count(DRAWS_SKIPPED);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: ExecuteIndirect with a two-pass pipeline and a signature that is not a plain DispatchMesh one (root arguments, or no companion Dispatch) skipped");
            }
            return false;
        };
        // (UCL_TWO_PASS_BATCH=2: one command whose arguments and count are in unified memory
        // deferred; anything else as without, after the deferred draws before it. Not with a vertex
        // shader, as in `dispatch_mesh`)
        if two_pass_defer() && tp.draw == TwoPassDraw::Mesh && max == 1 && args != 0 {
            let src = commands_at.filter(|&(_, n)| msig.byte_stride as usize <= n).map(|(p, _)| p);
            let count = match (count_buf, count_at) {
                (0, _) => Some(None),
                (_, Some(p)) => Some(Some(p)),
                _ => None,
            };
            if let (Some(src), Some(count)) = (src, count) {
                if defer_execute_indirect(this, &tp, pso, raw_pso, sig, msig, max, src, count) {
                    return true;
                }
            }
        }
        flush_two_pass(this, RunEnd::Draw);
        {
            let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return false };
            super::super::gpu_times::before(this, pso, super::super::gpu_times::Kind::Mesh(tp.kind), [max, 0, 0], true);
            let run = (|| -> Result<(), String> {
                if max == 0 || args == 0 {
                    return Ok(());
                }
                let Some((src, n)) = commands_at else {
                    return Err(format!("its arguments are not in a console buffer in unified memory (buffer {args:#x} + {args_off_title:#x}, {max} commands of {} B)", msig.byte_stride));
                };
                let fits = commands_in(n, msig.byte_stride, max);
                // (without a count buffer `max` is the number of commands itself)
                if fits == 0 || (fits < max && count_buf == 0) {
                    return Err(format!("its commands do not fit its argument buffer (buffer {args:#x} + {args_off_title:#x}, {n} B left, {max} commands of {} B, count buffer {count_buf:#x})", msig.byte_stride));
                }
                if fits < max {
                    note_clamped_indirect(max, fits, n);
                }
                let max = fits;
                let commands = max as usize * msig.byte_stride as usize;
                let record_bytes = tp.record.record_dwords() as u64 * 4;
                let batch = two_pass_batch();
                let fb_dev = super::super::real::list_device(this);
                let (fb_va, fb_slot, hint) = match fb_dev.as_ref().and_then(|d| feedback_for_pipeline(d, pso, Some(&tp), false)) {
                    Some((va, slot, h)) => (Some(va), slot, h),
                    None => (None, 0, None),
                };
                let need = indirect_record_need_hint(record_bytes, tp.mesh_groups_per_record, hint);
                let (res_buf, res_va, region, records) = records_for_draw(this, need, record_bytes, false, batch)?;
                let cap = record_groups(region, record_bytes, tp.mesh_groups_per_record);
                if cap == 0 {
                    return Err(format!("a record of {record_bytes} B does not fit the record buffer"));
                }
                let count = match (count_buf, count_at) {
                    (0, _) => None,
                    (_, Some(p)) => Some(p),
                    _ => return Err("its count is not in a console buffer in unified memory".into()),
                };
                // the groups past the record buffer, and the commands past the count, are dropped
                // on the GPU (`SCALE_ARGS_HLSL`)
                let draw = match tp.draw {
                    TwoPassDraw::Mesh => None,
                    TwoPassDraw::Vertices => Some(draw_signature(fb_dev.as_ref().ok_or("no device")?)?),
                };
                let vertices = draw.as_ref().map_or(0, |_| crate::gpu::recomp::emit::passthrough_draw_vertices(&tp.record));
                note_two_pass_raw(signature, tp.draw == TwoPassDraw::Vertices, this as usize, pso, args_off_title);
                let (scaled, at, scale) = make_scaled_args_buffer(this, list, src, count, max, msig.byte_stride, msig.mesh_offset, tp.mesh_groups_per_record, cap, vertices, batch, fb_va, fb_slot)?;
                let dred_ei = super::super::dred::dred_ei();
                let res_raw = res_buf.as_raw() as usize;
                let scaled_raw = scaled.as_raw() as usize;
                let mut ei_note_ctx = None;
                if dred_ei || (fb_dev.is_some() && fb_slot != 0) {
                    let dk = fb_dev.as_ref().map_or(0, |d| d.as_raw() as usize);
                    let ctx = with(this, |s| {
                        if dk != 0 && fb_slot != 0 {
                            s.fb_uses.push((dk, fb_slot, cap, tp.feedback_generation.clone()));
                        }
                        dred_ei.then(|| {
                            let (rec_id, rec_shared) = if let Some(sh) = s.shared.as_ref().filter(|sh| sh.buf.res.as_raw() as usize == res_raw) {
                                (sh.buf.id, true)
                            } else if let Some(b) = s.res_buf.as_ref().filter(|b| b.res.as_raw() as usize == res_raw) {
                                (b.id, false)
                            } else {
                                (0, false)
                            };
                            push_ei_ref(&mut s.ei_refs, scaled_raw);
                            if !rec_shared {
                                push_ei_ref(&mut s.ei_refs, res_raw);
                            }
                            (s.serial, rec_id, rec_shared, s.layout_gfx.clone(), s.args_gfx.clone(), s.heaps)
                        })
                    });
                    if dk != 0 && fb_slot != 0 {
                        track_two_pass_list(this as usize);
                    }
                    ei_note_ctx = ctx;
                }
                struct TwoPassEiBase {
                    serial: u64,
                    rec_id: u64,
                    rec_shared: bool,
                    title_args: super::super::dred::BufRef,
                    title_count: super::super::dred::BufRef,
                    scaled_base: u64,
                    addr: Vec<(u64, super::super::dred::AddrClass)>,
                    cpu_stale: bool,
                    pso_label: Option<String>,
                    root_args: Option<String>,
                    root_layout: Option<Arc<Layout>>,
                    root_bytes: Vec<u8>,
                    heaps: [u32; 2],
                    heap_ids: [Option<(usize, u64)>; 2],
                    table_heap_ids: Vec<(usize, Option<(usize, u64)>)>,
                }
                let ei_base = ei_note_ctx.map(|(serial, rec_id, rec_shared, layout_gfx, args_gfx, heaps)| {
                    let (_, addr, cpu_stale) = sample_indirect_addresses(sig, signature, commands_at, max, msig.byte_stride);
                    let pso_label = super::super::dred::label_of(pso)
                        .or_else(|| super::super::pso_async::describe(raw_pso));
                    let root_args = Some(format_root_args_summary(layout_gfx.as_deref(), &args_gfx));
                    let (heap_ids, table_heap_ids) = capture_ei_heap_ids(heaps, layout_gfx.as_deref(), &args_gfx);
                    TwoPassEiBase {
                        serial,
                        rec_id,
                        rec_shared,
                        title_args: buf_ref_of(args, args_off),
                        title_count: buf_ref_of(count_buf, count_off),
                        scaled_base: scale.dst_va.saturating_sub(at),
                        addr,
                        cpu_stale,
                        pso_label,
                        root_args,
                        root_layout: layout_gfx,
                        root_bytes: args_gfx,
                        heaps,
                        heap_ids,
                        table_heap_ids,
                    }
                });
                let probe = match (dred_ei, fb_dev.as_ref()) {
                    (true, Some(dev)) => super::indirect_probe::record_arg_probe(
                        this,
                        dev,
                        &super::indirect_probe::ArgProbe {
                            at,
                            max,
                            stride: msig.byte_stride,
                            mesh_offset: msig.mesh_offset,
                            vertices,
                            scaled: scaled_raw,
                            src_buf: scale.src_buf,
                            count_buf: scale.count_buf,
                            cap,
                            split: tp.mesh_groups_per_record,
                            region,
                            record_bytes,
                            max_vertices: tp.record.max_vertices,
                            vert_dwords: tp.record.vert_dwords() as u32,
                            max_primitives: tp.record.max_primitives,
                        },
                        commands_at,
                    ),
                    _ => None,
                };
                let plan = two_pass_plan(max, records, with(this, |s| s.record_open));
                let passes = run_two_pass_plan(this, list, &plan, &res_buf, res_va, region, |k, compute, va| {
                    let stage = bind_two_pass_stage(this, list, pso, &tp, va, compute)?;
                    if compute {
                        mark_uav_dirty(this);
                    } else {
                        super::super::list_x::prepare_draw(this);
                        mark_rt_ds_dirty(this);
                    }
                    if let (false, Some(draw)) = (compute, &draw) {
                        let first = at + 2 * commands as u64 + k as u64 * DRAW_COMMAND_BYTES;
                        let draw_sig = draw.as_raw() as usize;
                        let note = ei_base.as_ref().map(|base| {
                            super::super::dred::EiNote {
                                kind: "two-pass vertex",
                                at: crate::log::uptime(),
                                serial: base.serial,
                                sig: draw_sig,
                                stride: DRAW_COMMAND_BYTES as u32,
                                types: 1 << 0,
                                max,
                                k,
                                args: base.title_args,
                                count: base.title_count,
                                scratch: super::super::dred::BufRef {
                                    ptr: scaled_raw,
                                    id: scale.scratch_id,
                                    va: base.scaled_base.saturating_add(first),
                                    len: DRAW_COMMAND_BYTES,
                                    shared: false,
                                },
                                records: super::super::dred::BufRef {
                                    ptr: res_raw,
                                    id: base.rec_id,
                                    va,
                                    len: region,
                                    shared: base.rec_shared,
                                },
                                src_va: scale.src_va,
                                count_va: scale.count_va,
                                consts_va: scale.consts_va,
                                fb_va: fb_va.unwrap_or(0),
                                addr: base.addr.clone(),
                                cpu_stale: base.cpu_stale,
                                probe,
                                split_chain: None,
                                title_pso: raw_pso,
                                mesh_pso: pso,
                                compute_pso: tp.compute,
                                pso_label: base.pso_label.clone(),
                                root_args: base.root_args.clone(),
                                roots_captured: true,
                                root_layout: base.root_layout.clone(),
                                root_bytes: base.root_bytes.clone(),
                                heaps: base.heaps,
                                heap_ids: base.heap_ids,
                                table_heap_ids: base.table_heap_ids.clone(),
                                abi_views: stage.views,
                            }
                        });
                        super::super::list_x::with_triangle_list(this, || {
                            if let Some(n) = note {
                                super::super::dred::note_indirect(this, n);
                            }
                            pc(this, draw_sig, 1, scaled_raw, first, 0, 0);
                        });
                        if matches!(post_pass_stamp(false, k, max), PostPassStamp::MeshDone) {
                            if let Some(p) = &probe {
                                super::indirect_probe::record_mesh_done_probe(this, p);
                            }
                        }
                        return Ok(());
                    }
                    let (s, first) = if compute { (msig.companion_dispatch, at) } else { (sig, at + commands as u64) };
                    let cmd_off = first + k as u64 * msig.byte_stride as u64;
                    if let Some(base) = &ei_base {
                        super::super::dred::note_indirect(
                            this,
                            super::super::dred::EiNote {
                                kind: if compute { "two-pass compute" } else { "two-pass mesh" },
                                at: crate::log::uptime(),
                                serial: base.serial,
                                sig: s,
                                stride: msig.byte_stride,
                                types: signature.arg_types(),
                                max,
                                k,
                                args: base.title_args,
                                count: base.title_count,
                                scratch: super::super::dred::BufRef {
                                    ptr: scaled_raw,
                                    id: scale.scratch_id,
                                    va: base.scaled_base.saturating_add(cmd_off),
                                    len: msig.byte_stride as u64,
                                    shared: false,
                                },
                                records: super::super::dred::BufRef {
                                    ptr: res_raw,
                                    id: base.rec_id,
                                    va,
                                    len: region,
                                    shared: base.rec_shared,
                                },
                                src_va: scale.src_va,
                                count_va: scale.count_va,
                                consts_va: scale.consts_va,
                                fb_va: fb_va.unwrap_or(0),
                                addr: base.addr.clone(),
                                cpu_stale: base.cpu_stale,
                                probe,
                                split_chain: None,
                                title_pso: raw_pso,
                                mesh_pso: pso,
                                compute_pso: tp.compute,
                                pso_label: base.pso_label.clone(),
                                root_args: base.root_args.clone(),
                                roots_captured: true,
                                root_layout: base.root_layout.clone(),
                                root_bytes: base.root_bytes.clone(),
                                heaps: base.heaps,
                                heap_ids: base.heap_ids,
                                table_heap_ids: base.table_heap_ids.clone(),
                                abi_views: stage.views,
                            },
                        );
                    }
                    pc(this, s, 1, scaled_raw, cmd_off, 0, 0);
                    if let Some(p) = &probe {
                        match post_pass_stamp(compute, k, max) {
                            PostPassStamp::Records => {
                                super::indirect_probe::record_records_probe(this, list, &res_buf, va - res_va, p);
                            }
                            PostPassStamp::MeshDone => {
                                super::indirect_probe::record_mesh_done_probe(this, p);
                            }
                            PostPassStamp::None => {}
                        }
                    }
                    Ok(())
                });
                // (with `batch` the block stays in INDIRECT_ARGUMENT for the next rewrite)
                if !batch {
                    emit_transition(list, &scaled, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
                }
                passes
            })();
            super::super::gpu_times::after(this);
            match run {
                Ok(()) => {
                    mesh_work(this, super::super::targets::RAN);
                    super::super::gpu_watchdog::note(raw_pso, super::super::gpu_watchdog::INDIRECT_MESH, [max, 0, 0]);
                    count(DRAWS);
                    static LOGGED: AtomicU64 = AtomicU64::new(0);
                    let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 8 || n.is_power_of_two() {
                        crate::xlog_info!("D3D12.X: two-pass ExecuteIndirect(DispatchMesh) #{n} (max {max}, {} pass, split {}, kind {})", if tp.draw == TwoPassDraw::Vertices { "vertex" } else { "mesh" }, tp.mesh_groups_per_record, tp.kind);
                    }
                    return true;
                }
                Err(e) => {
                    mesh_work(this, super::super::targets::SKIPPED);
                    count(DRAWS_SKIPPED);
                    if let Some(n) = indirect_skip_to_log(&e) {
                        crate::xlog_warn!("D3D12.X: two-pass ExecuteIndirect skipped: {e} ({n} for this reason so far)");
                    }
                    return false;
                }
            }
        }
    }
    flush_two_pass(this, RunEnd::Draw);
    let (gfx, compute) = (super::super::real::is_translated_graphics(pso), super::super::real::is_translated_compute(pso));
    if !gfx && !compute {
        // (a pipeline still being built: skipped above, `DrawPipeline::StandIn`)
        // A finished two-pass MS/GS pipeline is a PC mesh shader pipeline (MS+PS) registered in
        // TWO_PASS rather than TRANSLATED_GRAPHICS. Falling through to raw PC ExecuteIndirect
        // with the title's graphics root signature (e.g. a non-DispatchMesh indirect draw or a
        // root-changing signature) invalidates the command list (Close → E_INVALIDARG).
        // (`DrawPipeline::TwoPass` above takes these; this catches one `draw_pipeline` did not
        // see as two-pass.)
        if super::super::real::two_pass_of_exact(pso).is_some() || super::super::real::is_direct_mesh_exact(pso) {
            ei_work(this, dispatches, super::super::targets::SKIPPED);
            count(DRAWS_SKIPPED);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!(
                    "D3D12.X: ExecuteIndirect with mesh pipeline ({pso:#x}) skipped – PC pipeline is a mesh shader"
                );
            }
            return false;
        }
        // a console compute program without a translation (its build failed): nothing to run,
        // as for Dispatch. The PC call would run it with the list's compute root signature, which
        // can still be UCL's ABI one from a translated dispatch before it (debug layer 953).
        // A native PC compute pipeline is not one of these and still goes to the PC call.
        // (The retained bind says whether the title's object is console compute; without one,
        // `CONSOLE_COMPUTE` holds the title's object, which for a shared stand-in differs from
        // the driver pipeline the resolve returned.)
        if dispatches && (retained_compute.unwrap_or_else(|| super::super::real::is_console_compute(raw_pso)) || super::super::real::is_console_compute(pso)) {
            super::super::targets::note_dispatch();
            count(DISPATCHES_SKIPPED);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: ExecuteIndirect dispatch with a pipeline that has no translated console shader ({raw_pso:#x}) skipped");
            }
            return false;
        }
        // a PC pipeline: the title's root signature, as for a draw (`graphics_bound`)
        // (a dispatch does not use it: it goes on without one)
        let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return false };
        if !dispatches {
            if let Err(why) = bind_title_root_signature(this, list) {
                note_title_root_skip(why);
                ei_work(this, dispatches, super::super::targets::SKIPPED);
                count(DRAWS_SKIPPED);
                return false;
            }
        } else {
            super::super::va_checks::note(
                super::super::va_checks::Site::IndirectPcCompute,
                super::super::va_checks::Reason::NoTitleRootSig,
                || super::super::va_checks::Detail {
                    console: args_off_title,
                    pc: 0,
                    bytes: 0,
                    cover: super::super::va_checks::Cover::None,
                    list: this as usize,
                    label: super::super::va_checks::pso_label(pso),
                    cause: None,
                },
            );
        }
        if signature.raw_records() {
            super::super::va_checks::note(
                super::super::va_checks::Site::IndirectPcExec,
                super::super::va_checks::Reason::RawRecords,
                || super::super::va_checks::Detail {
                    console: args_off_title,
                    pc: 0,
                    bytes: 0,
                    cover: super::super::va_checks::Cover::None,
                    list: this as usize,
                    label: super::super::va_checks::pso_label(pso),
                    cause: None,
                },
            );
        }
        ei_work(this, dispatches, super::super::targets::PC);
        let t = super::super::gpu_profile::begin(this, pso, super::super::gpu_profile::Kind::PcIndirect, [max, 0, 0]);
        fresh_indirect_arguments(this, || {
            stamp_plain_indirect(this, "pc pipeline", max, args, args_off, count_buf != 0, pso, 0, false);
            note_plain_indirect(this, "pc pipeline", sig, signature, max, args, args_off, count_buf, count_off, commands_at, pso, pso, [0; 6]);
            if dispatches {
                mark_uav_dirty(this);
            } else {
                super::super::list_x::prepare_draw(this);
                mark_rt_ds_dirty(this);
            }
            pc(this, sig, max, args, args_off, count_buf, count_off);
        });
        if dispatches && signature.root_changes() {
            invalidate_pc_root_cache(this, false);
        }
        super::super::gpu_profile::end(this, t);
        return true;
    }
    if signature.root_changes() {
        ei_work(this, dispatches, super::super::targets::SKIPPED);
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: ExecuteIndirect that changes root arguments with a translated pipeline skipped");
        }
        return false;
    }
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return false };
    if !gfx && super::super::real::skip_named_cs(pso) {
        return false;
    }
    // an indirect draw gets its frame trace line as a direct one (`graphics_bound`), marked
    if gfx && super::super::present::trace_frame() {
        trace_ui_draw(this, raw_pso, pso, true);
    }
    // a split compute program's one Dispatch-only command runs its chain (`dispatch_chain`)
    if compute
        && max == 1
        && count_buf == 0
        && signature.dispatch_only().is_some()
        && super::super::real::dispatch_chain::is_split(pso)
    {
        use super::super::real::dispatch_chain::Indirect;
        let chained = indirect_address(this as usize, pso, args, args_off_title, args_off).map_or(Ok(Indirect::Whole), |address| {
            struct SpanGuard {
                list: *mut c_void,
                pair: Option<Option<super::super::gpu_profile::Pair>>,
            }
            impl Drop for SpanGuard {
                fn drop(&mut self) {
                    if let Some(pair) = self.pair.take() {
                        unsafe {
                            super::super::gpu_profile::end(self.list, pair);
                        }
                    }
                }
            }
            let mut span = SpanGuard { list: this, pair: None };
            let res = super::super::real::dispatch_chain::execute_indirect_with(
                list,
                raw_pso,
                pso,
                with(this, |s| s.allocator),
                address,
                || {
                    span.pair = Some(super::super::gpu_profile::begin(
                        this,
                        pso,
                        super::super::gpu_profile::Kind::IndirectDispatch,
                        [max, 0, 0],
                    ));
                },
                |root| bind_abi_with_root_borrowed(this, list, raw_pso, pso, false, root, [0; 3], None, 0).map(|_| ()),
            );
            drop(span);
            res
        });
        match chained {
            Ok(Indirect::Ran) => {
                mark_uav_dirty(this);
                if super::super::tiny_uav_probe::recording() {
                    let (layout, args_bytes, view_heap) = with(this, |s| (s.layout.clone(), s.args.clone(), s.heaps[0]));
                    super::super::tiny_uav_probe::after_compute_dispatch(
                        this,
                        list,
                        pso,
                        super::super::tiny_uav_probe::DispatchMode::IndirectSplit,
                        [max, 0, 0],
                        layout.as_ref(),
                        &args_bytes,
                        view_heap,
                    );
                }
                if super::super::hdr_target_scan::recording() {
                    let (layout, args_bytes, view_heap) = with(this, |s| (s.layout.clone(), s.args.clone(), s.heaps[0]));
                    super::super::hdr_target_scan::after_compute_dispatch(
                        this,
                        list,
                        pso,
                        "indirect-split",
                        [max, 0, 0],
                        layout.as_ref(),
                        &args_bytes,
                        view_heap,
                    );
                }
                ei_work(this, dispatches, super::super::targets::RAN);
                count(DISPATCHES);
                return true;
            }
            Ok(Indirect::Whole) => {}
            Err(e) => {
                ei_work(this, dispatches, super::super::targets::SKIPPED);
                count(DISPATCHES_SKIPPED);
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::xlog_warn!("D3D12.X: split ExecuteIndirect skipped: {e}");
                }
                return false;
            }
        }
    }
    // (binds a compute root signature and a pipeline: before the dispatch's or draw's own)
    let checked = super::super::indirect_guard::check(this, pso, sig, max, args, args_off, count_buf);
    if checked.is_some() {
        super::super::real::note_native_pso_bind(this);
    }
    let effective_pso = if gfx && quad_sample_mask_active(this) {
        super::super::real::quad_mask_variant::resolve_graphics_or_base(pso)
    } else {
        pso
    };
    match bind_abi_resolved(this, list, raw_pso, effective_pso, gfx) {
        Ok(b) => {
            let mut whole = None;
            if compute {
                // a wave-local remapped program runs its whole form: the GPU's group counts
                // cannot be scaled
                if super::super::real::pso_dispatch_remap_exact(pso).is_some() {
                    match super::super::real::remap_fallback::whole_exact(pso) {
                        Ok(fallback) => whole = Some(fallback),
                        Err(e) => {
                            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                                crate::xlog_warn!("D3D12.X: ExecuteIndirect remap fallback skipped: {e}");
                            }
                            ei_work(this, dispatches, super::super::targets::SKIPPED);
                            count(DISPATCHES_SKIPPED);
                            return false;
                        }
                    }
                }
                match super::super::real::dispatch_chain::whole_ready(pso) {
                    Ok(super::super::real::dispatch_chain::Whole::Plain) => {}
                    Ok(super::super::real::dispatch_chain::Whole::Ready(w)) => whole = Some(w),
                    Ok(super::super::real::dispatch_chain::Whole::Late) => {
                        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 4 || n.is_power_of_two() {
                            crate::xlog_warn!("D3D12.X: ExecuteIndirect of a split compute program whose whole form is still being built skipped ({n} so far)");
                        }
                        ei_work(this, dispatches, super::super::targets::SKIPPED);
                        count(DISPATCHES_SKIPPED);
                        return false;
                    }
                    Err(e) => {
                        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if N.fetch_add(1, Ordering::Relaxed) < 4 {
                            crate::xlog_warn!("D3D12.X: ExecuteIndirect whole compute PSO: {e}");
                        }
                        ei_work(this, dispatches, super::super::targets::SKIPPED);
                        count(DISPATCHES_SKIPPED);
                        return false;
                    }
                }
            }
            // one dispatch: its group counts (as the guard let them through) folded or clamped on
            // the GPU (`clamp`, which writes a folded count into this dispatch's io), then the
            // binding set again. Only on a direct or compute list UCL keeps state for, as
            // `indirect_guard`: the pass records barriers, which a bundle cannot hold
            let mut clamped = None;
            let barriers = matches!(super::super::list_x::tracked_list_type(this), Some(t) if t == D3D12_COMMAND_LIST_TYPE_DIRECT || t == D3D12_COMMAND_LIST_TYPE_COMPUTE);
            if compute && max == 1 && dispatches && barriers {
                let (from, at) = checked.as_ref().map_or((args, args_off), |c| c.arguments());
                clamped = super::super::indirect_clamp::before(list, from, at, b.io + 4 * crate::gpu::recomp::IO_GROUP_LIMIT as u64);
                if clamped.is_some() {
                    rebind(this, list, &b, false);
                }
            }
            if let Some(whole) = &whole {
                let whole_raw = whole.as_raw() as usize;
                super::super::real::bind_pipeline_exact(this, raw_pso, whole_raw);
                set_pc_bound_pso_if_present(this, whole_raw);
            }
            if gfx && !dispatches {
                super::super::list_x::prepare_draw(this);
            }
            ei_work(this, dispatches, super::super::targets::RAN);
            count(if gfx { DRAWS } else { DISPATCHES });
            let t = super::super::gpu_profile::begin(this, pso, if gfx { super::super::gpu_profile::Kind::IndirectDraw } else { super::super::gpu_profile::Kind::IndirectDispatch }, [max, 0, 0]);
            if signature.raw_records() {
                super::super::va_checks::note(
                    super::super::va_checks::Site::IndirectTranslatedExec,
                    super::super::va_checks::Reason::RawRecords,
                    || super::super::va_checks::Detail {
                        console: args_off_title,
                        pc: 0,
                        bytes: 0,
                        cover: super::super::va_checks::Cover::None,
                        list: this as usize,
                        label: super::super::va_checks::pso_label(pso),
                        cause: None,
                    },
                );
            }
            let bound_pso = whole.as_ref().map_or(pso, |w| w.as_raw() as usize);
            let has_whole = whole.is_some();
            let cs_hash = if compute && super::super::dred::dred_ei() && super::super::submit_markers::on() {
                super::super::real::pso_shaders(pso).map_or(0, |(h, _)| h)
            } else {
                0
            };
            match (&checked, clamped) {
                (_, Some((from, at))) => {
                    if let Some(c) = &checked {
                        super::super::gpu_profile::note_counts(&t, c.slot);
                        // (`clamp` read the checked counts there)
                        c.read(this);
                    }
                    fresh_indirect_arguments(this, || {
                        stamp_plain_indirect(this, "clamped", max, from, at, count_buf != 0, bound_pso, cs_hash, has_whole);
                        note_plain_indirect(this, "clamped", sig, signature, max, from, at, count_buf, count_off, commands_at, bound_pso, pso, b.views);
                        if dispatches {
                            mark_uav_dirty(this);
                        } else {
                            mark_rt_ds_dirty(this);
                        }
                        pc(this, sig, max, from, at, count_buf, count_off);
                    });
                    super::super::indirect_clamp::done(list);
                }
                (Some(c), None) => {
                    super::super::gpu_profile::note_counts(&t, c.slot);
                    c.run(this, |buffer, off| {
                        stamp_plain_indirect(this, "guard", 1, buffer, off, false, bound_pso, cs_hash, has_whole);
                        note_plain_indirect(this, "guard", sig, signature, 1, buffer, off, 0, 0, commands_at, bound_pso, pso, b.views);
                        if dispatches {
                            mark_uav_dirty(this);
                        } else {
                            mark_rt_ds_dirty(this);
                        }
                        pc(this, sig, 1, buffer, off, 0, 0);
                    });
                }
                (None, None) => fresh_indirect_arguments(this, || {
                    stamp_plain_indirect(this, "translated", max, args, args_off, count_buf != 0, bound_pso, cs_hash, has_whole);
                    note_plain_indirect(this, "translated", sig, signature, max, args, args_off, count_buf, count_off, commands_at, bound_pso, pso, b.views);
                    if dispatches {
                        mark_uav_dirty(this);
                    } else {
                        mark_rt_ds_dirty(this);
                    }
                    pc(this, sig, max, args, args_off, count_buf, count_off);
                }),
            }
            super::super::gpu_profile::end(this, t);
            if compute && super::super::tiny_uav_probe::recording() {
                let mode = if has_whole {
                    super::super::tiny_uav_probe::DispatchMode::IndirectWhole
                } else {
                    super::super::tiny_uav_probe::DispatchMode::IndirectPlain
                };
                let (layout, args_bytes, view_heap) = with(this, |s| (s.layout.clone(), s.args.clone(), s.heaps[0]));
                super::super::tiny_uav_probe::after_compute_dispatch(
                    this,
                    list,
                    pso,
                    mode,
                    [max, 0, 0],
                    layout.as_ref(),
                    &args_bytes,
                    view_heap,
                );
            } else if gfx && super::super::tiny_uav_probe::follow_recording() {
                let (layout, args_bytes, view_heap) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone(), s.heaps[0]));
                super::super::tiny_uav_probe::after_graphics_draw(
                    this,
                    list,
                    bound_pso,
                    pso,
                    layout.as_ref(),
                    &args_bytes,
                    view_heap,
                );
            }
            if compute && super::super::hdr_target_scan::recording() {
                let mode_label = if has_whole { "indirect-whole" } else { "indirect-plain" };
                let (layout, args_bytes, view_heap) = with(this, |s| (s.layout.clone(), s.args.clone(), s.heaps[0]));
                super::super::hdr_target_scan::after_compute_dispatch(
                    this,
                    list,
                    pso,
                    mode_label,
                    [max, 0, 0],
                    layout.as_ref(),
                    &args_bytes,
                    view_heap,
                );
            } else if gfx && super::super::hdr_target_scan::recording() {
                super::super::hdr_target_scan::after_graphics_draw(this, list, bound_pso, pso);
            }
            true
        }
        Err(e) => {
            ei_work(this, dispatches, super::super::targets::SKIPPED);
            count(if gfx { DRAWS_SKIPPED } else { DISPATCHES_SKIPPED });
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: ExecuteIndirect with a translated pipeline skipped: {e}");
            }
            false
        }
    }
}

/// Side-effect-free classification of a `u64` address read from an indirect argument buffer
/// or a root/table descriptor. Never ensures windows, commits pages, or logs collisions.
pub(in crate::hle::d3d12x) fn classify_indirect_address(v: u64) -> super::super::dred::AddrClass {
    use super::super::dred::AddrClass;
    if v == 0 {
        return AddrClass::Zero;
    }
    if let Some(u) = crate::gpu::uma::get() {
        if let Some(k) = u.window_of(v as usize) {
            if u.is_title_address(v as usize) {
                let pc = super::super::real::uma_window_va(k)
                    .filter(|&base| base != 0)
                    .and_then(|base| v.checked_sub(u.window(k).0 as u64).and_then(|off| base.checked_add(off)));
                return AddrClass::TitleVa(pc);
            }
        }
    }
    if super::super::real::live_pc_buffer_room(v, 1).is_some() {
        AddrClass::PcLive
    } else {
        AddrClass::Unknown
    }
}

/// Resolve a committed CPU-readable base address for `len` bytes at UMA address `src` without
/// side effects: GPU-view addresses resolve via `list_x::cpu_at` (marked stale), GPU-copied
/// ranges are marked stale, and uncommitted/non-UMA ranges return `None`.
pub(super) unsafe fn cpu_read_base(src: usize, len: usize) -> (Option<usize>, bool) {
    let Some(u) = crate::gpu::uma::get() else {
        return (None, false);
    };
    let is_view = u.is_view(src);
    let read_base = if is_view {
        super::super::list_x::cpu_at(src as u64) as usize
    } else {
        src
    };
    let cpu_stale = is_view || u.is_gpu_copy(src);
    if read_base == 0 || !u.in_committed_window(read_base, len) {
        return (None, cpu_stale);
    }
    (Some(read_base), cpu_stale)
}

/// Read command 0's `(x, y, z)` dispatch triple from CPU memory if committed and readable.
pub(super) unsafe fn cpu_groups(commands_at: Option<(usize, usize)>, mesh_offset: u32) -> (Option<[u32; 3]>, bool) {
    let Some((src, n)) = commands_at else {
        return (None, false);
    };
    let off = mesh_offset as usize;
    let Some(need) = off.checked_add(12) else {
        return (None, false);
    };
    if n < need {
        return (None, false);
    }
    let (base, stale) = cpu_read_base(src, need);
    let Some(base) = base else {
        return (None, stale);
    };
    let p = (base + off) as *const u32;
    let groups = [
        std::ptr::read_unaligned(p),
        std::ptr::read_unaligned(p.add(1)),
        std::ptr::read_unaligned(p.add(2)),
    ];
    (Some(groups), stale)
}

/// Sample up to `min(max, 4, bytes_left / stride)` commands' address-bearing `u64` fields for
/// `UCL_DRED_EI=1`, strictly without side effects: only reads memory inside a committed coherent
/// window (mapping GPU-view addresses through `list_x::cpu_at` and marking them stale; sparse or
/// unreadable windows emit `AddrClass::Unread`).
pub(in crate::hle::d3d12x) unsafe fn sample_indirect_addresses(
    sig: usize,
    signature: IndirectSignatureInfo,
    commands_at: Option<(usize, usize)>,
    max: u32,
    stride_hint: u32,
) -> (u32, Vec<(u64, super::super::dred::AddrClass)>, bool) {
    use super::super::dred::AddrClass;
    let layout = indirect_sig_layout(sig);
    let stride = if stride_hint != 0 {
        stride_hint
    } else {
        layout.as_ref().map_or(0, |l| l.byte_stride)
    };
    if !signature.address_args() {
        return (stride, Vec::new(), false);
    }
    let offsets = layout.as_ref().map(|l| l.address_offsets.as_slice()).unwrap_or(&[]);
    if offsets.is_empty() || stride == 0 || max == 0 {
        return (stride, Vec::new(), false);
    }
    let Some((src, n)) = commands_at else {
        return (stride, vec![(0, AddrClass::Unread)], false);
    };
    if crate::gpu::uma::get().is_none() {
        return (stride, vec![(0, AddrClass::Unread)], false);
    }
    let count = (max as usize).min(4).min(n / stride as usize);
    if count == 0 {
        return (stride, Vec::new(), false);
    }
    let total_len = count.saturating_mul(stride as usize);
    let (read_base, cpu_stale) = cpu_read_base(src, total_len);
    let Some(read_base) = read_base else {
        return (stride, vec![(0, AddrClass::Unread)], cpu_stale);
    };
    let mut out = Vec::with_capacity(count * offsets.len());
    for cmd in 0..count {
        let cmd_base = read_base + cmd * stride as usize;
        for &off in offsets {
            let off = off as usize;
            if off.checked_add(8).is_some_and(|end| end <= stride as usize) {
                let v = std::ptr::read_unaligned((cmd_base + off) as *const u64);
                out.push((v, classify_indirect_address(v)));
            }
        }
    }
    (stride, out, cpu_stale)
}

/// Build a diagnostic `BufRef` for a PC `ID3D12Resource` pointer at byte offset `off` (`id: 0`,
/// resolved by pointer at report time).
pub(in crate::hle::d3d12x) unsafe fn buf_ref_of(raw: usize, off: u64) -> super::super::dred::BufRef {
    if raw == 0 {
        return super::super::dred::BufRef::default();
    }
    let p = raw as *mut c_void;
    let (va, len) = ID3D12Resource::from_raw_borrowed(&p).map_or((0, 0), |r| {
        let base = r.GetGPUVirtualAddress();
        let va = if base != 0 { base.saturating_add(off) } else { 0 };
        let d = r.GetDesc();
        let len = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            d.Width.saturating_sub(off)
        } else {
            0
        };
        (va, len)
    });
    super::super::dred::BufRef { ptr: raw, id: 0, va, len, shared: false }
}

/// Record a `va_checks` raw-records hit when a two-pass `ExecuteIndirect` carries address-bearing
/// argument types (`TwoPassCompute` for compute/mesh passes, `TwoPassGraphics` for vertex pass).
pub(super) fn note_two_pass_raw(
    signature: IndirectSignatureInfo,
    vertex: bool,
    list: usize,
    pso: usize,
    args_off_title: u64,
) {
    if signature.raw_records() || signature.address_args() {
        let site = if vertex {
            super::super::va_checks::Site::TwoPassGraphics
        } else {
            super::super::va_checks::Site::TwoPassCompute
        };
        super::super::va_checks::note(
            site,
            super::super::va_checks::Reason::RawRecords,
            || super::super::va_checks::Detail {
                console: args_off_title,
                pc: 0,
                bytes: 0,
                cover: super::super::va_checks::Cover::None,
                list,
                label: super::super::va_checks::pso_label(pso),
                cause: None,
            },
        );
    }
}

/// Snapshot `(heap_obj, generation)` for `heaps[0..2]` and every `Param::Table` parameter in
/// `layout`/`args` under one non-blocking `HEAPS.try_lock()` (`UCL_DRED_EI=1` only).
fn capture_ei_heap_ids(
    heaps: [u32; 2],
    layout: Option<&Layout>,
    args: &[u8],
) -> ([Option<(usize, u64)>; 2], Vec<(usize, Option<(usize, u64)>)>) {
    let mut addrs = Vec::with_capacity(6);
    addrs.push(heaps[0]);
    addrs.push(heaps[1]);
    let mut table_indices = Vec::new();
    if let Some(l) = layout {
        for (i, &param) in l.params.iter().take(16).enumerate() {
            if let Param::Table { at } = param {
                let off = at as usize;
                let a = args
                    .get(off..off + 4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .unwrap_or(0);
                table_indices.push(i);
                addrs.push(a);
            }
        }
    }
    let ids = super::super::console_heap::peek_heap_identities(&addrs);
    let heap_ids = [ids[0], ids[1]];
    let table_heap_ids = table_indices
        .into_iter()
        .zip(ids.into_iter().skip(2))
        .collect();
    (heap_ids, table_heap_ids)
}

#[allow(clippy::too_many_arguments)]
unsafe fn stamp_plain_indirect(
    this: *mut c_void,
    kind: &'static str,
    max_count: u32,
    args_buf: usize,
    args_off: u64,
    has_count_buf: bool,
    pso: usize,
    cs_hash: u64,
    has_whole: bool,
) {
    if !super::super::dred::dred_ei() || !super::super::submit_markers::on() {
        return;
    }
    let args_va = buf_ref_of(args_buf, args_off).va;
    let _ = super::super::submit_markers::stamp_compute_ei(
        this,
        super::super::submit_markers::ComputeEiMeta {
            kind,
            pso,
            cs_hash,
            pieces: 0,
            rounds: 0,
            has_whole,
            max_count,
            has_count_buf,
            args_va,
        },
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn note_plain_indirect(
    this: *mut c_void,
    kind: &'static str,
    sig: usize,
    signature: IndirectSignatureInfo,
    max: u32,
    args_buf: usize,
    args_off: u64,
    count_buf: usize,
    count_off: u64,
    commands_at: Option<(usize, usize)>,
    bound_pso: usize,
    label_fallback_pso: usize,
    abi_views: [u64; 6],
) {
    if !super::super::dred::dred_ei() {
        return;
    }
    let is_compute = signature.dispatches();
    let (serial, raw_pso, layout, root_bytes, heaps) = with(this, |s| {
        let (layout, bytes) = if is_compute {
            (s.layout.clone(), s.args.clone())
        } else {
            (s.layout_gfx.clone(), s.args_gfx.clone())
        };
        (s.serial, s.pso, layout, bytes, s.heaps)
    });
    let pso_label = (bound_pso != 0)
        .then(|| super::super::dred::label_of(bound_pso))
        .flatten()
        .or_else(|| (label_fallback_pso != 0).then(|| super::super::dred::label_of(label_fallback_pso)).flatten())
        .or_else(|| super::super::dred::label_of(raw_pso))
        .or_else(|| super::super::pso_async::describe(raw_pso));
    let root_args = if layout.is_some() || !root_bytes.is_empty() {
        Some(format_root_args_summary(layout.as_deref(), &root_bytes))
    } else {
        None
    };
    let (heap_ids, table_heap_ids) = capture_ei_heap_ids(heaps, layout.as_deref(), &root_bytes);
    let (stride, addr, cpu_stale) = sample_indirect_addresses(sig, signature, commands_at, max, 0);
    super::super::dred::note_indirect(
        this,
        super::super::dred::EiNote {
            kind,
            at: crate::log::uptime(),
            serial,
            sig,
            stride,
            types: signature.arg_types(),
            max,
            k: 0,
            args: buf_ref_of(args_buf, args_off),
            count: buf_ref_of(count_buf, count_off),
            scratch: super::super::dred::BufRef::default(),
            records: super::super::dred::BufRef::default(),
            src_va: 0,
            count_va: 0,
            consts_va: 0,
            fb_va: 0,
            addr,
            cpu_stale,
            probe: None,
            split_chain: None,
            title_pso: raw_pso,
            mesh_pso: if !is_compute { bound_pso } else { 0 },
            compute_pso: if is_compute { bound_pso } else { 0 },
            pso_label,
            root_args,
            roots_captured: true,
            root_layout: layout,
            root_bytes,
            heaps,
            heap_ids,
            table_heap_ids,
            abi_views,
        },
    );
}

/// Which probe stamp follows pass `(k, compute)` of a `max`-command two-pass `ExecuteIndirect`.
/// Command 0's compute pass is followed by the record probe (`RECS_DONE_AT`); the final
/// pass-through mesh/vertex pass (`k + 1 == max`) is followed by `MESH_DONE_AT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PostPassStamp {
    None,
    Records,
    MeshDone,
}

pub(super) fn post_pass_stamp(compute: bool, k: u32, max: u32) -> PostPassStamp {
    if compute && k == 0 {
        PostPassStamp::Records
    } else if !compute && k + 1 == max {
        PostPassStamp::MeshDone
    } else {
        PostPassStamp::None
    }
}

/// Compact summary of the bound graphics root signature arguments for `UCL_DRED_EI=1` diagnostics.
pub(super) fn format_root_args_summary(layout: Option<&Layout>, args: &[u8]) -> String {
    let u32_at = |off: usize| -> Option<u32> {
        args.get(off..off + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let u64_at = |off: usize| -> Option<u64> {
        args.get(off..off + 8)
            .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    };
    let Some(layout) = layout else {
        let n = (args.len() / 4).min(8);
        let words: Vec<String> = (0..n)
            .filter_map(|i| u32_at(i * 4).map(|v| format!("{v:#x}")))
            .collect();
        let more = if args.len() > n * 4 {
            format!(", +{}B", args.len() - n * 4)
        } else {
            String::new()
        };
        return format!("raw({}B)=[{}{more}]", args.len(), words.join(", "));
    };
    const MAX_PARAMS: usize = 16;
    let mut out = Vec::new();
    for (i, &param) in layout.params.iter().take(MAX_PARAMS).enumerate() {
        match param {
            Param::Table { at } => match u32_at(at as usize) {
                Some(v) => out.push(format!("p{i}:tbl={v:#x}")),
                None => out.push(format!("p{i}:tbl=<short>")),
            },
            Param::Descriptor { at } => match u64_at(at as usize) {
                Some(v) => out.push(format!("p{i}:va={v:#x}")),
                None => out.push(format!("p{i}:va=<short>")),
            },
            Param::Constants { at, count } => {
                let show = (count as usize).min(4);
                let vals: Vec<String> = (0..show)
                    .filter_map(|j| u32_at(at as usize + j * 4).map(|v| format!("{v:#x}")))
                    .collect();
                let tail = if count as usize > show { ",.." } else { "" };
                out.push(format!("p{i}:c[{count}]=[{}{tail}]", vals.join(",")));
            }
        }
    }
    if layout.params.len() > MAX_PARAMS {
        out.push(format!("+{} params", layout.params.len() - MAX_PARAMS));
    }
    out.join(" ")
}

/// Record ONE DRED `EiNote` for a split-compute `dispatch_chain::execute_indirect` title call
/// (replacing per-`(round, piece)` notes). Captures bound compute roots and heaps once per title EI.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn note_dispatch_chain_indirect(
    this: *mut c_void,
    sig: usize,
    title_pso: usize,
    compute_pso: usize,
    args_va: u64,
    scratch: super::super::dred::BufRef,
    commands: super::super::dred::BufRef,
    split: super::super::dred::SplitChainMeta,
) {
    if !super::super::dred::dred_ei() {
        return;
    }
    let (serial, layout, root_bytes, heaps) = with(this, |s| {
        (s.serial, s.layout.clone(), s.args.clone(), s.heaps)
    });
    let pso_label = (compute_pso != 0)
        .then(|| super::super::dred::label_of(compute_pso))
        .flatten()
        .or_else(|| super::super::dred::label_of(title_pso))
        .or_else(|| super::super::pso_async::describe(title_pso));
    let root_args = if layout.is_some() || !root_bytes.is_empty() {
        Some(format_root_args_summary(layout.as_deref(), &root_bytes))
    } else {
        None
    };
    let (heap_ids, table_heap_ids) = capture_ei_heap_ids(heaps, layout.as_deref(), &root_bytes);
    super::super::dred::note_indirect(
        this,
        super::super::dred::EiNote {
            kind: "dispatch chain",
            at: crate::log::uptime(),
            serial,
            sig,
            stride: 12,
            types: 1u16 << (D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u16),
            max: 1,
            k: 0,
            args: super::super::dred::BufRef {
                ptr: 0,
                id: 0,
                va: args_va,
                len: 12,
                shared: false,
            },
            count: super::super::dred::BufRef::default(),
            scratch,
            records: commands,
            src_va: args_va,
            count_va: 0,
            consts_va: 0,
            fb_va: 0,
            addr: Vec::new(),
            cpu_stale: false,
            probe: None,
            split_chain: Some(split),
            title_pso,
            mesh_pso: 0,
            compute_pso,
            pso_label,
            root_args,
            roots_captured: true,
            root_layout: layout,
            root_bytes,
            heaps,
            heap_ids,
            table_heap_ids,
            abi_views: [0; 6],
        },
    );
}

/// Record a DRED `EiNote` for an `ExecuteIndirect` reaching the PC hook `cl_execute_indirect`
/// (`"title PC call"` by default; suppressed for `"dispatch chain"` where one outer note is
/// recorded per title EI).
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn note_pc_execute_indirect(
    this: *mut c_void,
    kind: &'static str,
    sig: usize,
    max: u32,
    args_buf: usize,
    args_off: u64,
    count_buf: usize,
    count_off: u64,
) {
    let signature = indirect_signature(sig);
    let delta = super::super::real::buffer_delta(args_buf);
    let title_off = args_off.saturating_sub(delta);
    let commands_at = super::super::real::console_buffer(args_buf)
        .map(|(p, n)| (p + title_off as usize, n.saturating_sub(title_off as usize)));
    note_plain_indirect(this, kind, sig, signature, max, args_buf, args_off, count_buf, count_off, commands_at, 0, 0, [0; 6]);
}

/// `UCL_DUMP_TARGETS`: an ExecuteIndirect with `outcome` (a dispatch signature's: a dispatch)
unsafe fn ei_work(this: *mut c_void, dispatches: bool, outcome: usize) {
    if !super::super::targets::enabled() {
        return;
    }
    if dispatches {
        super::super::targets::note_dispatch();
    } else {
        super::super::targets::note_draw(this, outcome);
    }
}

fn count_indirect_skip(dispatches: bool) {
    count(if dispatches { DISPATCHES_SKIPPED } else { DRAWS_SKIPPED });
    #[cfg(test)]
    INDIRECT_SKIP_COUNTS.with(|counts| {
        let mut next = counts.get();
        next[dispatches as usize] += 1;
        counts.set(next);
    });
}

#[cfg(test)]
thread_local! {
    static INDIRECT_SKIP_COUNTS: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
}

#[cfg(test)]
pub(super) fn take_indirect_skip_counts() -> [u32; 2] {
    INDIRECT_SKIP_COUNTS.with(|counts| counts.replace([0; 2]))
}

/// Classify a 12-byte console indirect-dispatch record against its UMA window buffer size and
/// resolved GPU VA (`va`), distinguishing out-of-range / boundary crossings (`PastEnd`) from
/// missing window backing (`Unbacked`) without changing `uma_va_of` control flow.
pub(in crate::hle::d3d12x) fn classify_slicer_console_va(
    at: usize,
    window_bounds: impl FnOnce(usize) -> Option<(usize, usize)>,
    va: Option<u64>,
) -> Option<super::super::va_checks::Reason> {
    let Some((win_base, buf_size)) = window_bounds(at) else {
        return Some(super::super::va_checks::Reason::Unbacked);
    };
    let Some(off) = at.checked_sub(win_base) else {
        return Some(super::super::va_checks::Reason::Unbacked);
    };
    if off.checked_add(12).is_none_or(|end| end > buf_size) {
        return Some(super::super::va_checks::Reason::PastEnd);
    }
    if va.is_none() {
        return Some(super::super::va_checks::Reason::Unbacked);
    }
    None
}

/// Which VA source `indirect_address` selected (or why it fell back to `Indirect::Whole`) for a
/// split-compute `ExecuteIndirect` slicer read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SlicerVaSource {
    ConsoleUma,
    ConsoleUmaNone,
    ConsolePastEnd,
    PcResource,
    PcResourceNone,
}

impl SlicerVaSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::ConsoleUma => "console_uma",
            Self::ConsoleUmaNone => "console_uma_none",
            Self::ConsolePastEnd => "console_past_end",
            Self::PcResource => "pc_res",
            Self::PcResourceNone => "pc_res_none",
        }
    }
}

/// UMA window class covering `console_at` when `console_buffer` matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum UmaWindowKind {
    Coherent,
    Sparse,
    View,
    Other,
    Unmapped,
    NonConsole,
}

impl UmaWindowKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Coherent => "coherent",
            Self::Sparse => "sparse",
            Self::View => "view",
            Self::Other => "other",
            Self::Unmapped => "unmapped",
            Self::NonConsole => "non_console",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlicerVaPairDiag {
    source: SlicerVaSource,
    window_kind: UmaWindowKind,
    selected_va: Option<u64>,
    uma_va: Option<u64>,
    res_va: Option<u64>,
    console_at: Option<u64>,
    title_offset: u64,
    pc_offset: u64,
    buffer_delta: u64,
    pso: usize,
    resource: usize,
}

impl SlicerVaPairDiag {
    fn va_match(&self) -> Option<bool> {
        match (self.uma_va, self.res_va) {
            (Some(u), Some(r)) => Some(u == r),
            _ => None,
        }
    }

    fn va_diff(&self) -> Option<i128> {
        match (self.uma_va, self.res_va) {
            (Some(u), Some(r)) => Some(u as i128 - r as i128),
            _ => None,
        }
    }

    fn format_sample(&self) -> String {
        let fmt_opt = |v: Option<u64>| v.map_or_else(|| "none".to_string(), |x| format!("{x:#x}"));
        let match_str = match self.va_match() {
            Some(true) => "true",
            Some(false) => "false",
            None => "n/a",
        };
        let diff_str = match self.va_diff() {
            Some(d) if d >= 0 => format!("+{d:#x}"),
            Some(d) => format!("-{:#x}", d.unsigned_abs()),
            None => "n/a".to_string(),
        };
        format!(
            "D3D12.X: split indirect args VA diag: source={} win={} match={} selected={} uma_va={} res_va={} diff={} console_at={} title_off={:#x} pc_off={:#x} delta={:#x} pso={:#x} res={:#x}",
            self.source.as_str(),
            self.window_kind.as_str(),
            match_str,
            fmt_opt(self.selected_va),
            fmt_opt(self.uma_va),
            fmt_opt(self.res_va),
            diff_str,
            fmt_opt(self.console_at),
            self.title_offset,
            self.pc_offset,
            self.buffer_delta,
            self.pso,
            self.resource,
        )
    }
}

#[derive(Default)]
struct SlicerVaDiagState {
    total_calls: u64,
    src_console_uma: u64,
    src_console_uma_none: u64,
    src_console_past_end: u64,
    src_pc_res: u64,
    src_pc_res_none: u64,
    pair_match: u64,
    pair_mismatch: u64,
    pair_one_missing: u64,
    win_coherent: u64,
    win_sparse: u64,
    win_view: u64,
    win_other: u64,
    win_unmapped: u64,
    logged_mismatches: std::collections::BTreeSet<(u8, u8, usize)>,
    logged_others: std::collections::BTreeSet<(u8, u8, u8, usize)>,
    last_logged_total: u64,
}

impl SlicerVaDiagState {
    /// Record one split-indirect VA pair observation; returns a formatted sample log line when
    /// this `(source, window_kind, match, pso)` key is within the bounded sample cap (16 distinct
    /// mismatch keys + 16 distinct non-mismatch keys).
    fn record(&mut self, sample: SlicerVaPairDiag) -> Option<String> {
        self.total_calls += 1;
        match sample.source {
            SlicerVaSource::ConsoleUma => self.src_console_uma += 1,
            SlicerVaSource::ConsoleUmaNone => self.src_console_uma_none += 1,
            SlicerVaSource::ConsolePastEnd => self.src_console_past_end += 1,
            SlicerVaSource::PcResource => self.src_pc_res += 1,
            SlicerVaSource::PcResourceNone => self.src_pc_res_none += 1,
        }
        match sample.va_match() {
            Some(true) => self.pair_match += 1,
            Some(false) => self.pair_mismatch += 1,
            None => self.pair_one_missing += 1,
        }
        match sample.window_kind {
            UmaWindowKind::Coherent => self.win_coherent += 1,
            UmaWindowKind::Sparse => self.win_sparse += 1,
            UmaWindowKind::View => self.win_view += 1,
            UmaWindowKind::Other => self.win_other += 1,
            UmaWindowKind::Unmapped => self.win_unmapped += 1,
            UmaWindowKind::NonConsole => {}
        }
        let src_tag = sample.source as u8;
        let win_tag = sample.window_kind as u8;
        let emit = if sample.va_match() == Some(false) {
            self.logged_mismatches.len() < 16
                && self.logged_mismatches.insert((src_tag, win_tag, sample.pso))
        } else {
            let m_tag = match sample.va_match() {
                Some(true) => 1,
                Some(false) => 2,
                None => 0,
            };
            self.logged_others.len() < 16
                && self.logged_others.insert((src_tag, win_tag, m_tag, sample.pso))
        };
        emit.then(|| sample.format_sample())
    }

    fn format_summary(&mut self, force: bool) -> Option<String> {
        if self.total_calls == 0 || (!force && self.total_calls == self.last_logged_total) {
            return None;
        }
        self.last_logged_total = self.total_calls;
        Some(format!(
            "D3D12.X: split indirect args VA summary: calls={} sources(console_uma={} uma_none={} past_end={} pc_res={} pc_none={}) pair(match={} mismatch={} one_missing={}) win(coherent={} sparse={} view={} other={} unmapped={})",
            self.total_calls,
            self.src_console_uma,
            self.src_console_uma_none,
            self.src_console_past_end,
            self.src_pc_res,
            self.src_pc_res_none,
            self.pair_match,
            self.pair_mismatch,
            self.pair_one_missing,
            self.win_coherent,
            self.win_sparse,
            self.win_view,
            self.win_other,
            self.win_unmapped,
        ))
    }
}

static SLICER_VA_DIAG: Mutex<SlicerVaDiagState> = Mutex::new(SlicerVaDiagState {
    total_calls: 0,
    src_console_uma: 0,
    src_console_uma_none: 0,
    src_console_past_end: 0,
    src_pc_res: 0,
    src_pc_res_none: 0,
    pair_match: 0,
    pair_mismatch: 0,
    pair_one_missing: 0,
    win_coherent: 0,
    win_sparse: 0,
    win_view: 0,
    win_other: 0,
    win_unmapped: 0,
    logged_mismatches: std::collections::BTreeSet::new(),
    logged_others: std::collections::BTreeSet::new(),
    last_logged_total: 0,
});

fn classify_uma_window_kind(at: usize) -> UmaWindowKind {
    let Some(u) = crate::gpu::uma::get() else {
        return UmaWindowKind::Unmapped;
    };
    let Some(k) = u.window_of(at) else {
        return UmaWindowKind::Unmapped;
    };
    if u.is_view_window(k) {
        UmaWindowKind::View
    } else if u.is_sparse_window(k) {
        UmaWindowKind::Sparse
    } else if u.in_committed_window(at, 12) {
        UmaWindowKind::Coherent
    } else {
        UmaWindowKind::Other
    }
}

unsafe fn res_gpu_va_at(resource: usize, pc_offset: u64) -> Option<u64> {
    let raw = resource as *mut c_void;
    let r = ID3D12Resource::from_raw_borrowed(&raw)?;
    Some(r.GetGPUVirtualAddress())
        .filter(|&address| address != 0)
        .and_then(|address| address.checked_add(pc_offset))
}

fn note_slicer_va_pair(sample: SlicerVaPairDiag) {
    let line = SLICER_VA_DIAG
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record(sample);
    if let Some(line) = line {
        crate::xlog_info!("{line}");
    }
}

/// Log the aggregated `UCL_SPLIT_INDIRECT_STATS=1` slicer VA-pair summary (periodic or shutdown).
/// Uses `try_lock` so calling from `NtTerminateProcess` / shutdown paths can never deadlock.
pub(crate) fn log_slicer_va_summary(force: bool) {
    if !super::super::real::dispatch_chain::indirect_stats_enabled() {
        return;
    }
    let line = SLICER_VA_DIAG
        .try_lock()
        .ok()
        .and_then(|mut st| st.format_summary(force));
    if let Some(line) = line {
        crate::xlog_info!("{line}");
    }
}

/// The GPU address of the 12 bytes of a dispatch's arguments at `at`. In a GPU view they have to
/// lie in one window's buffer, all of them open (`in_one_window` makes the window's buffer and
/// maps its parts, and comes first): the program that reads them has no bounds. None: the whole
/// program runs on the title's own buffer, a resource of its own (`sparse::place_buffer`).
pub(super) fn argument_va(at: usize, view: bool, in_one_window: impl Fn(usize, usize) -> bool, va_of: impl Fn(usize) -> Option<u64>) -> Option<u64> {
    (!view || in_one_window(at, 12)).then(|| va_of(at)).flatten()
}

/// Whether an ExecuteIndirect is left out because its records may hold GPU addresses
/// (`IndirectSignatureInfo::allowed`), and says so. `internal`: its commands are UCL's own.
pub(in crate::hle::d3d12x) fn left_out_for_parts(signature: IndirectSignatureInfo, internal: bool) -> bool {
    if signature.allowed(super::super::view_parts::global().is_some(), internal) {
        return false;
    }
    count_indirect_skip(signature.dispatches());
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_warn!("view parts: ExecuteIndirect with addresses in its records skipped ({n} so far, argument types {:#x})", signature.arg_types());
    }
    true
}

unsafe fn indirect_address(list: usize, pso: usize, resource: usize, title_offset: u64, pc_offset: u64) -> Option<u64> {
    use super::super::va_checks::{self, Cover, Detail, Reason, Site};
    let diag_on = super::super::real::dispatch_chain::indirect_stats_enabled();
    match super::super::real::console_buffer(resource) {
        Some((base, size)) if title_offset.checked_add(12).is_some_and(|end| end <= size as u64) => {
            let at = base + title_offset as usize;
            let va = argument_va(
                at,
                crate::gpu::uma::get().is_some_and(|u| u.is_view(at)),
                |p, n| super::super::real::uma_window_buffer_gpu(p, n).is_some(),
                super::super::real::uma_va_of,
            );
            if diag_on {
                note_slicer_va_pair(SlicerVaPairDiag {
                    source: if va.is_some() { SlicerVaSource::ConsoleUma } else { SlicerVaSource::ConsoleUmaNone },
                    window_kind: classify_uma_window_kind(at),
                    selected_va: va,
                    uma_va: va,
                    res_va: res_gpu_va_at(resource, pc_offset),
                    console_at: Some(at as u64),
                    title_offset,
                    pc_offset,
                    buffer_delta: super::super::real::buffer_delta(resource),
                    pso,
                    resource,
                });
            }
            if va_checks::on() {
                let reason = crate::gpu::uma::get().map_or(Some(Reason::Unbacked), |u| {
                    classify_slicer_console_va(
                        at,
                        |p| u.window_of(p).map(|k| (u.window(k).0, u.buffer_size(k))),
                        va,
                    )
                });
                if let Some(reason) = reason {
                    va_checks::note(Site::IndirectSlicer, reason, || {
                        let cover = crate::gpu::uma::get().map_or(Cover::None, |u| {
                            va_checks::window_cover(at as u64, u.base() as u64, u.shader_windows(), |k| u.buffer_size(k) as u64)
                        });
                        Detail {
                            console: at as u64,
                            pc: va.unwrap_or(0),
                            bytes: 12,
                            cover,
                            list,
                            label: va_checks::pso_label(pso),
                            cause: Some("slicer_window_range"),
                        }
                    });
                }
            }
            va
        }
        Some((base, size)) => {
            if diag_on {
                let at = (base as u64).wrapping_add(title_offset);
                note_slicer_va_pair(SlicerVaPairDiag {
                    source: SlicerVaSource::ConsolePastEnd,
                    window_kind: classify_uma_window_kind(at as usize),
                    selected_va: None,
                    uma_va: None,
                    res_va: res_gpu_va_at(resource, pc_offset),
                    console_at: Some(at),
                    title_offset,
                    pc_offset,
                    buffer_delta: super::super::real::buffer_delta(resource),
                    pso,
                    resource,
                });
            }
            va_checks::note(Site::IndirectSlicer, Reason::PastEnd, || Detail {
                console: (base as u64).wrapping_add(title_offset),
                pc: 0,
                bytes: 12,
                cover: Cover::PcBuffer { room: (size as u64).saturating_sub(title_offset) },
                list,
                label: va_checks::pso_label(pso),
                cause: Some("slicer_console_past_size"),
            });
            None
        }
        None => {
            let raw = resource as *mut c_void;
            let Some(r) = ID3D12Resource::from_raw_borrowed(&raw) else {
                if diag_on {
                    note_slicer_va_pair(SlicerVaPairDiag {
                        source: SlicerVaSource::PcResourceNone,
                        window_kind: UmaWindowKind::NonConsole,
                        selected_va: None,
                        uma_va: None,
                        res_va: None,
                        console_at: None,
                        title_offset,
                        pc_offset,
                        buffer_delta: super::super::real::buffer_delta(resource),
                        pso,
                        resource,
                    });
                }
                return None;
            };
            let Some(address) = Some(r.GetGPUVirtualAddress())
                .filter(|&address| address != 0)
                .and_then(|address| address.checked_add(pc_offset))
            else {
                if diag_on {
                    note_slicer_va_pair(SlicerVaPairDiag {
                        source: SlicerVaSource::PcResourceNone,
                        window_kind: UmaWindowKind::NonConsole,
                        selected_va: None,
                        uma_va: None,
                        res_va: None,
                        console_at: None,
                        title_offset,
                        pc_offset,
                        buffer_delta: super::super::real::buffer_delta(resource),
                        pso,
                        resource,
                    });
                }
                return None;
            };
            if diag_on {
                note_slicer_va_pair(SlicerVaPairDiag {
                    source: SlicerVaSource::PcResource,
                    window_kind: UmaWindowKind::NonConsole,
                    selected_va: Some(address),
                    uma_va: None,
                    res_va: Some(address),
                    console_at: None,
                    title_offset,
                    pc_offset,
                    buffer_delta: super::super::real::buffer_delta(resource),
                    pso,
                    resource,
                });
            }
            if va_checks::on() {
                let d = r.GetDesc();
                if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && va_checks::args_past_width(pc_offset, 12, d.Width) {
                    va_checks::note(Site::IndirectSlicer, Reason::PastEnd, || Detail {
                        console: 0,
                        pc: address,
                        bytes: 12,
                        cover: Cover::PcBuffer { room: d.Width.saturating_sub(pc_offset) },
                        list,
                        label: va_checks::pso_label(pso),
                        cause: Some("slicer_pc_past_width"),
                    });
                }
            }
            Some(address)
        }
    }
}

#[cfg(test)]
mod slicer_va_diag_tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;

    #[test]
    fn slicer_va_diag_records_sources_pairs_diffs_and_caps() {
        let mut st = SlicerVaDiagState::default();
        assert!(st.format_summary(true).is_none());

        // Matching console UMA VA vs resource GPU VA.
        let s_match = SlicerVaPairDiag {
            source: SlicerVaSource::ConsoleUma,
            window_kind: UmaWindowKind::Coherent,
            selected_va: Some(0x1_0000_1000),
            uma_va: Some(0x1_0000_1000),
            res_va: Some(0x1_0000_1000),
            console_at: Some(0x5000_1000),
            title_offset: 0x1000,
            pc_offset: 0x1000,
            buffer_delta: 0,
            pso: 0xAAA1,
            resource: 0xBBB1,
        };
        let line1 = st.record(s_match).expect("first sample must log");
        assert!(line1.contains("source=console_uma"));
        assert!(line1.contains("win=coherent"));
        assert!(line1.contains("match=true"));
        assert!(line1.contains("diff=+0x0"));
        // Same key dedups on repeat.
        assert!(st.record(s_match).is_none());

        // Mismatching UMA VA vs resource GPU VA (negative signed diff).
        let s_mismatch = SlicerVaPairDiag {
            source: SlicerVaSource::ConsoleUma,
            window_kind: UmaWindowKind::Sparse,
            selected_va: Some(0x2_0000_0000),
            uma_va: Some(0x2_0000_0000),
            res_va: Some(0x2_0000_1000),
            console_at: Some(0x6000_0000),
            title_offset: 0x40,
            pc_offset: 0x1040,
            buffer_delta: 0x1000,
            pso: 0xAAA2,
            resource: 0xBBB2,
        };
        let line2 = st.record(s_mismatch).expect("mismatch sample must log");
        assert!(line2.contains("source=console_uma"));
        assert!(line2.contains("win=sparse"));
        assert!(line2.contains("match=false"));
        assert!(line2.contains("diff=-0x1000"));
        assert!(line2.contains("delta=0x1000"));

        // Unbacked console UMA + non-console PC resource.
        let s_uma_none = SlicerVaPairDiag {
            source: SlicerVaSource::ConsoleUmaNone,
            window_kind: UmaWindowKind::View,
            selected_va: None,
            uma_va: None,
            res_va: Some(0x3_0000_0000),
            console_at: Some(0x7000_0000),
            title_offset: 0,
            pc_offset: 0,
            buffer_delta: 0,
            pso: 0xAAA3,
            resource: 0xBBB3,
        };
        let line3 = st.record(s_uma_none).expect("uma_none sample must log");
        assert!(line3.contains("source=console_uma_none"));
        assert!(line3.contains("win=view"));
        assert!(line3.contains("match=n/a"));
        assert!(line3.contains("selected=none"));
        assert!(line3.contains("res_va=0x300000000"));

        let s_pc = SlicerVaPairDiag {
            source: SlicerVaSource::PcResource,
            window_kind: UmaWindowKind::NonConsole,
            selected_va: Some(0x4_0000_0080),
            uma_va: None,
            res_va: Some(0x4_0000_0080),
            console_at: None,
            title_offset: 0x80,
            pc_offset: 0x80,
            buffer_delta: 0,
            pso: 0xAAA4,
            resource: 0xBBB4,
        };
        let line4 = st.record(s_pc).expect("pc_res sample must log");
        assert!(line4.contains("source=pc_res"));
        assert!(line4.contains("win=non_console"));

        let summary = st.format_summary(false).expect("summary must emit on first call");
        assert!(summary.contains("calls=5"));
        assert!(summary.contains("console_uma=3"));
        assert!(summary.contains("uma_none=1"));
        assert!(summary.contains("pc_res=1"));
        assert!(summary.contains("match=2"));
        assert!(summary.contains("mismatch=1"));
        assert!(summary.contains("one_missing=2"));
        assert!(summary.contains("coherent=2 sparse=1 view=1"));

        // Unchanged total skips periodic summary, but force=true emits final summary.
        assert!(st.format_summary(false).is_none());
        assert!(st.format_summary(true).is_some());

        // Cap distinct mismatch samples at 16.
        for i in 0..20usize {
            let mut m = s_mismatch;
            m.pso = 0xC000 + i;
            let _ = st.record(m);
        }
        assert_eq!(st.logged_mismatches.len(), 16);
    }
}

/// UCL's own buffer for `fresh_indirect_arguments` (device, buffer): COMMON between its uses
static ARGUMENT_ORDER: Mutex<Option<(usize, ID3D12Resource)>> = Mutex::new(None);

/// `op` (an ExecuteIndirect on `list`) reading the arguments and count the list wrote before it.
///
/// The console orders a dispatch that writes indirect arguments before the ExecuteIndirect that
/// reads them with a barrier that reaches the PC as a UAV barrier (`list_x::resource_barrier_x`).
/// NVIDIA's driver (RTX 5090) fetches an ExecuteIndirect's arguments without waiting for that
/// barrier: it ran the count that was there before the list in all but a few of 100 tries, also
/// when the dispatch wrote them through another resource over the same memory, as translated
/// shaders do through the memory window buffers (`execute_indirect_reads_the_arguments_written_before_it`).
/// A retail title's ExecuteIndirect after the dispatch that writes its group count then runs
/// whatever count the memory held before. A transition to INDIRECT_ARGUMENT makes the driver
/// wait for the writes – of any buffer, as measured there. The title's buffer is in the title's
/// state (its transitions reach the PC list), so a buffer of UCL's own takes it, COMMON ->
/// INDIRECT_ARGUMENT before and back after. Only on a list UCL made (`list_x::on_create`) and
/// not a bundle, which cannot hold barriers; its type comes from UCL's state, not a call to it.
pub(super) unsafe fn fresh_indirect_arguments(list: *mut c_void, op: impl FnOnce()) {
    let tracked = super::super::list_x::tracked_list_type(list).is_some_and(|t| t != D3D12_COMMAND_LIST_TYPE_BUNDLE);
    let buffer = if tracked { ID3D12GraphicsCommandList::from_raw_borrowed(&list).and_then(|l| argument_order_buffer(l)) } else { None };
    let Some(buffer) = buffer else { return op() };
    let b = buffer.as_raw() as usize;
    super::super::list_x::transition(list, b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    op();
    super::super::list_x::transition(list, b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
}

/// The device's buffer for `fresh_indirect_arguments` (made on first use)
unsafe fn argument_order_buffer(list: &ID3D12GraphicsCommandList) -> Option<ID3D12Resource> {
    let mut dev: Option<ID3D12Device> = None;
    list.GetDevice(&mut dev).ok()?;
    let dev = dev?;
    let mut g = ARGUMENT_ORDER.lock().unwrap();
    if let Some((_, b)) = g.as_ref().filter(|(d, _)| *d == dev.as_raw() as usize) {
        return Some(b.clone());
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut b: Option<ID3D12Resource> = None;
    if let Err(e) = dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: ExecuteIndirect: no buffer to order its arguments after the writes before it ({e}) – it may read old ones");
        }
        return None;
    }
    let b = b?;
    super::super::real::claim_committed_default(b.as_raw() as usize, super::super::real::CommittedOwner::InternalHelper);
    *g = Some((dev.as_raw() as usize, b.clone()));
    Some(b)
}
