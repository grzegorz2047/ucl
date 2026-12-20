//! DispatchMesh: the pipeline it draws with, the title's root signature, and its two passes.
use super::*;

/// What a DispatchMesh or ExecuteIndirect draws with, decided once from `resolved`, what the
/// retained bind of the title's pipeline resolved to (`resolve_indirect_pipeline`).
pub(super) enum DrawPipeline {
    /// a pipeline UCL built from console MS / GS code: its two passes, with `resolved` as the
    /// mesh pass's pipeline
    TwoPass(Arc<super::super::real::TwoPassPso>),
    /// a direct 1-pass `ms_6_6` pipeline (`UCL_DIRECT_MESH=1`)
    DirectMesh,
    /// the stand-in of a pipeline being built (or built since the resolve: the draw still has
    /// the stand-in, which was made with the title's root signature, not the two passes')
    StandIn,
    /// anything else: a PC pipeline, a translated one, a failed build's stand-in
    Other,
}

pub(super) fn draw_pipeline(resolved: usize, bound_unbuilt: bool) -> DrawPipeline {
    if let Some(tp) = super::super::real::two_pass_of_exact(resolved) {
        return DrawPipeline::TwoPass(tp);
    }
    if super::super::real::is_direct_mesh_exact(resolved) {
        return DrawPipeline::DirectMesh;
    }
    if bound_unbuilt {
        return DrawPipeline::StandIn;
    }
    DrawPipeline::Other
}

/// Before a draw with a PC pipeline (also a stand-in or fallback, made with the title's root
/// signature): the title's graphics root signature, which nothing else binds on the PC list – a
/// draw without one is invalid (the debug layer reports it on every GPU; WARP faults on it).
/// False: the list has none (the draw is skipped – it would run under whatever root signature a
/// translated draw left, UCL's ABI or a two-pass one), except on a bundle, which takes its
/// caller's.
pub(super) unsafe fn bind_title_root_signature(this: *mut c_void, list: &ID3D12GraphicsCommandList) -> Result<(), TitleRootSkip> {
    let (rs, mut ops) = with(this, |s| (s.rs_gfx, s.pc_gfx_ops.clone()));
    let rs_ptr = rs as *mut c_void;
    if let Some(r) = ID3D12RootSignature::from_raw_borrowed(&rs_ptr) {
        resolve_pc_graphics_ops(&mut ops, this as usize, rs)?;
        if ops.iter().any(|op| matches!(op, PcGfxOp::Table(_, _))) {
            ensure_view_heap_cached(this);
        }
        list.SetGraphicsRootSignature(r);
        let table_slots = super::super::console_list::table_all_slots_of(rs);
        replay_pc_graphics_ops(list, ops, table_slots.as_deref().map(Vec::as_slice));
        return Ok(());
    }
    if super::super::list_x::tracked_list_type(this) == Some(D3D12_COMMAND_LIST_TYPE_BUNDLE) {
        Ok(())
    } else {
        Err(TitleRootSkip::NoRootSignature)
    }
}

/// A draw skipped by `bind_title_root_signature` (rate-limited).
pub(super) fn note_title_root_skip(why: TitleRootSkip) {
    match why {
        TitleRootSkip::NoRootSignature => {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: a draw with a PC pipeline on a list with no graphics root signature set skipped");
            }
        }
        TitleRootSkip::UnbackedRootView(kind, slot, va) => {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let k = N.fetch_add(1, Ordering::Relaxed) + 1;
            if k <= 8 || k.is_power_of_two() {
                crate::xlog_warn!(
                    "D3D12.X: a draw with a PC pipeline skipped: root {kind} at slot {slot} ({va:#x}) has no live backing (#{k})"
                );
            }
        }
    }
}

/// Plan the PC `DispatchMesh(dx, dy, dz)` grid and optional 3D linearization strides for a
/// direct 1-pass `ms_6_6` draw:
/// - Flattens `(x, y, z)` to `(groups, 1, 1)` when `groups <= 65_535` so `gid.x` matches console
///   linear group ordering with zero extra `io` stride arithmetic.
/// - When `groups > 65_535`, preserves `(x, y, z)` (within D3D12 per-axis `65_535` limits) and
///   supplies `[x, y, z]` so `direct_mesh_init` computes `gx + gy * dim_x + gz * dim_xy`.
pub(super) fn direct_mesh_dispatch_plan(x: u32, y: u32, z: u32) -> Option<(u32, u32, u32, Option<[u32; 3]>)> {
    let groups = x.checked_mul(y).and_then(|xy| xy.checked_mul(z))?;
    if groups == 0 {
        return Some((0, 0, 0, None));
    }
    if y <= 1 && z <= 1 {
        Some((x, 1, 1, None))
    } else if groups <= 65_535 {
        Some((groups, 1, 1, None))
    } else {
        Some((x, y, z, Some([x, y, z])))
    }
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn dispatch_mesh(this: *mut c_void, x: u32, y: u32, z: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailDraw);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::DrawRecord);
    let _c = capture_work(this, || super::super::capture::WorkKind::DispatchMesh([x, y, z]), true);
    type PcDm = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
    let pc_dm: PcDm = std::mem::transmute(super::super::real::orig_fn(this, 79));
    let (raw_pso, resolution) = with(this, |s| (s.pso, s.resolution.clone()));
    let Some((pso, bound_unbuilt)) = resolve_indirect_pipeline(this as usize, raw_pso, resolution) else {
        super::super::list_x::note_dropped_draw(this);
        mesh_work(this, super::super::targets::SKIPPED);
        count(DRAWS_SKIPPED);
        return;
    };
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::DispatchMesh);
    super::super::list_x::note_quad_mask_draw(this, pso, false, x.saturating_mul(y).saturating_mul(z), 1);
    let tp = match draw_pipeline(pso, bound_unbuilt) {
        DrawPipeline::TwoPass(tp) => Some(tp),
        DrawPipeline::DirectMesh => {
            let Some((dx, dy, dz, dims_io)) = direct_mesh_dispatch_plan(x, y, z) else {
                mesh_work(this, super::super::targets::SKIPPED);
                count(DRAWS_SKIPPED);
                return;
            };
            if dx == 0 {
                return;
            }
            if two_pass_defer()
                && DEFERRING_LISTS.load(Ordering::Relaxed) != 0
                && DEFERRING.contains(this as usize)
                && defer_direct_mesh(this, pso, raw_pso, [dx, dy, dz], dims_io, [x, y, z])
            {
                return;
            }
            flush_two_pass(this, RunEnd::Draw);
            let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return };
            super::super::gpu_times::before(this, pso, super::super::gpu_times::Kind::DirectMesh, [x, y, z], false);
            let effective_pso = if quad_sample_mask_active(this) {
                super::super::real::quad_mask_variant::resolve_graphics_or_base(pso)
            } else {
                pso
            };
            let run = bind_abi_direct_mesh_borrowed(this, list, raw_pso, effective_pso, dims_io);
            if run.is_ok() {
                super::super::list_x::prepare_draw(this);
                mark_rt_ds_dirty(this);
                pc_dm(this, dx, dy, dz);
            }
            super::super::gpu_times::after(this);
            match run {
                Ok(()) => {
                    mesh_work(this, super::super::targets::RAN);
                    super::super::gpu_watchdog::note(raw_pso, super::super::gpu_watchdog::DIRECT_MESH, [x, y, z]);
                    count(DRAWS);
                }
                Err(e) => {
                    mesh_work(this, super::super::targets::SKIPPED);
                    count(DRAWS_SKIPPED);
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::xlog_warn!("D3D12.X: direct 1-pass DispatchMesh skipped: {e}");
                    }
                }
            }
            return;
        }
        DrawPipeline::StandIn => {
            mesh_work(this, super::super::targets::STANDIN);
            count(DRAWS_SKIPPED);
            return;
        }
        DrawPipeline::Other => None,
    };
    // (UCL_TWO_PASS_BATCH=2: deferred, or the deferred ones recorded before this one. A draw by a
    // vertex shader is not: a run's draws are DispatchMesh calls)
    if let Some(tp) = &tp {
        if two_pass_defer() && tp.draw == TwoPassDraw::Mesh {
            if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
                super::super::list_x::prepare_draw(this);
            }
            if defer_dispatch_mesh(this, tp, pso, raw_pso, [x, y, z]) {
                return;
            }
        }
    }
    flush_two_pass(this, RunEnd::Draw);
    if let Some(tp) = tp {
        let groups = x.saturating_mul(y).saturating_mul(z);
        if groups == 0 {
            return;
        }
        let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return };
        let record_bytes = tp.record.record_dwords() as u64 * 4;
        let need = (groups as u64).saturating_mul(record_bytes);
        super::super::gpu_times::before(this, pso, super::super::gpu_times::Kind::Mesh(tp.kind), [x, y, z], false);
        let run = (|| -> Result<(), String> {
            let batch = two_pass_batch();
            let can_slice = can_slice_two_pass_mesh(tp.kind, groups, record_bytes, tp.mesh_groups_per_record);
            let (res_buf, res_va, cap, records) = records_for_draw(this, need, record_bytes, can_slice, batch)?;
            let n = groups.min(record_groups(cap, record_bytes, tp.mesh_groups_per_record));
            if n == 0 {
                return Err(format!("a record of {record_bytes} B does not fit the record buffer"));
            }
            // (UCL_TWO_PASS_SLICE: fewer groups a mesh draw; slices need the whole record buffer)
            let n = match two_pass_slice() {
                Some(most) if records == Records::Whole => n.min(most),
                _ => n,
            };
            // Slice ordinary mesh draws that would fit a full-sized record buffer. The
            // compute shader gets the original group ID while each slice reuses record 0.
            let draw_groups = if can_slice { groups } else { n };
            let slices = draw_groups.div_ceil(n);
            let staged = if slices > 1 {
                // A half-buffer layout is selected only when the requested group count fits.
                debug_assert_eq!(records, Records::Whole);
                ensure_view_heap_cached(this);
                let mesh = prepare_two_pass_stage(this, pso, &tp, res_va, false, 0)?;
                let compute = (0..slices)
                    .map(|slice| prepare_two_pass_stage(this, pso, &tp, res_va, true, slice * n))
                    .collect::<Result<Vec<_>, _>>()?;
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_info!("D3D12.X: two-pass DispatchMesh of {groups} groups in {slices} slices ({n} groups fit the record buffer)");
                }
                Some((mesh, compute))
            } else {
                None
            };
            if draw_groups < groups {
                note_two_pass(TP_DIRECT_CUT);
                note_two_pass_add(TP_DIRECT_GROUPS_DROPPED, (groups - draw_groups) as u64);
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!("D3D12.X: two-pass DispatchMesh of {groups} groups: {} past the record buffer dropped", groups - draw_groups);
                }
            }
            let plan = two_pass_plan(slices, records, with(this, |s| s.record_open));
            run_two_pass_plan(this, list, &plan, &res_buf, res_va, cap, |slice, compute, va| {
                if !compute && two_pass_no_mesh() {
                    return Ok(());
                }
                let first = slice * n;
                let count = n.min(draw_groups - first);
                if let Some((mesh, stages)) = &staged {
                    let stage = if compute { &stages[slice as usize] } else { mesh };
                    emit_two_pass_stage(list, stage, compute);
                } else {
                    let _ = bind_two_pass_stage(this, list, pso, &tp, va, compute)?;
                }
                if compute {
                    mark_uav_dirty(this);
                } else {
                    super::super::list_x::prepare_draw(this);
                    mark_rt_ds_dirty(this);
                }
                if compute {
                    list.Dispatch(count, 1, 1);
                } else if tp.draw == TwoPassDraw::Vertices {
                    // (the PC call, not the hooked one: the title's draws may swap the pipeline)
                    type PcDraw = unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32);
                    let pc_draw: PcDraw = std::mem::transmute(super::super::real::orig_fn(this, 12));
                    let vertices = crate::gpu::recomp::emit::passthrough_draw_vertices(&tp.record);
                    super::super::list_x::with_triangle_list(this, || pc_draw(this, vertices, count, 0, 0));
                } else {
                    pc_dm(this, count * tp.mesh_groups_per_record, 1, 1);
                }
                Ok(())
            })
        })();
        super::super::gpu_times::after(this);
        match run {
            Ok(()) => {
                mesh_work(this, super::super::targets::RAN);
                super::super::gpu_watchdog::note(raw_pso, super::super::gpu_watchdog::MESH, [groups, 0, 0]);
                count(DRAWS);
                static LOGGED: AtomicU64 = AtomicU64::new(0);
                let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    crate::xlog_info!(
                        "D3D12.X: two-pass DispatchMesh #{n} ({groups} groups, {} pass, split {}, kind {}, {} view(s){}, pass-through of {} vertices / {} triangles a group)",
                        if tp.draw == TwoPassDraw::Vertices { "vertex" } else { "mesh" }, tp.mesh_groups_per_record, tp.kind, super::super::real::two_pass_views(pso),
                        if super::super::real::two_pass_no_view_instancing() { " left out" } else { "" },
                        tp.record.max_vertices, tp.record.max_primitives
                    );
                }
            }
            Err(e) => {
                mesh_work(this, super::super::targets::SKIPPED);
                count(DRAWS_SKIPPED);
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!("D3D12.X: two-pass DispatchMesh skipped: {e}");
                }
            }
        }
        return;
    }
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return };
    if let Err(why) = bind_title_root_signature(this, list) {
        note_title_root_skip(why);
        mesh_work(this, super::super::targets::SKIPPED);
        count(DRAWS_SKIPPED);
        return;
    }
    super::super::list_x::prepare_draw(this);
    mesh_work(this, super::super::targets::PC);
    count(DRAWS_PC);
    super::super::gpu_watchdog::note(raw_pso, super::super::gpu_watchdog::PC_MESH, [x, y, z]);
    mark_rt_ds_dirty(this);
    pc_dm(this, x, y, z);
}

/// `UCL_DUMP_TARGETS`: a DispatchMesh (the two passes of a translated mesh pipeline count as the
/// one draw they stand for) with `outcome`
pub(super) unsafe fn mesh_work(this: *mut c_void, outcome: usize) {
    if super::super::targets::enabled() {
        super::super::targets::note_draw(this, outcome);
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::direct_mesh_dispatch_plan;

    #[test]
    fn direct_mesh_dispatch_plan_flattens_small_3d_grids_and_preserves_large_axes() {
        assert_eq!(direct_mesh_dispatch_plan(0, 4, 2), Some((0, 0, 0, None)));
        assert_eq!(direct_mesh_dispatch_plan(4, 0, 2), Some((0, 0, 0, None)));
        assert_eq!(direct_mesh_dispatch_plan(12, 1, 1), Some((12, 1, 1, None)));
        assert_eq!(direct_mesh_dispatch_plan(4, 2, 1), Some((8, 1, 1, None)));
        assert_eq!(direct_mesh_dispatch_plan(3, 2, 4), Some((24, 1, 1, None)));
        assert_eq!(
            direct_mesh_dispatch_plan(1000, 100, 1),
            Some((1000, 100, 1, Some([1000, 100, 1])))
        );
        assert_eq!(direct_mesh_dispatch_plan(u32::MAX, 2, 1), None);
    }

    #[test]
    fn dispatch_mesh_flushes_pending_dynamic_depth_bias_before_pc_dispatch_mesh() {
        use super::*;

        #[derive(Debug, PartialEq, Eq)]
        enum Event {
            SetGfxRs(usize),
            SetDepthBias(u32, u32, u32),
            DispatchMesh(u32, u32, u32),
        }

        #[repr(C)]
        struct FakeMeshCl {
            vt: *const usize,
            events: Mutex<Vec<Event>>,
        }

        unsafe extern "system" fn fake_qi(
            this: *mut c_void,
            riid: *const windows::core::GUID,
            ppv: *mut *mut c_void,
        ) -> i32 {
            if !riid.is_null() && *riid == ID3D12GraphicsCommandList9::IID {
                *ppv = this;
                0
            } else {
                *ppv = std::ptr::null_mut();
                0x8000_4002u32 as i32
            }
        }
        unsafe extern "system" fn fake_addref(_this: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_this: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_set_gfx_rs(this: *mut c_void, rs: *mut c_void) {
            (*(this as *const FakeMeshCl)).events.lock().unwrap().push(Event::SetGfxRs(rs as usize));
        }
        unsafe extern "system" fn fake_set_depth_bias(this: *mut c_void, b: f32, c: f32, s: f32) {
            (*(this as *const FakeMeshCl))
                .events
                .lock()
                .unwrap()
                .push(Event::SetDepthBias(b.to_bits(), c.to_bits(), s.to_bits()));
        }
        unsafe extern "system" fn fake_dispatch_mesh(this: *mut c_void, x: u32, y: u32, z: u32) {
            (*(this as *const FakeMeshCl)).events.lock().unwrap().push(Event::DispatchMesh(x, y, z));
        }

        let mut orig_vt = [0usize; 84];
        orig_vt[79] = fake_dispatch_mesh as usize;
        let mut ext_backing = [0usize; 85];
        ext_backing[0] = orig_vt.as_ptr() as usize;
        ext_backing[1] = fake_qi as usize;
        ext_backing[2] = fake_addref as usize;
        ext_backing[3] = fake_release as usize;
        ext_backing[1 + 30] = fake_set_gfx_rs as usize;
        ext_backing[1 + 82] = fake_set_depth_bias as usize;

        let fake = Box::new(FakeMeshCl {
            vt: unsafe { ext_backing.as_ptr().add(1) },
            events: Mutex::new(Vec::new()),
        });
        let list_ptr = &*fake as *const FakeMeshCl as *mut c_void;
        let list_key = list_ptr as usize;
        let alloc = 0x5545_1001usize;
        let mesh_pso = 0x5545_2001usize;
        let fake_rs = 0x5545_3001usize;

        crate::hle::d3d12x::device_x::forget_base(mesh_pso);
        unsafe {
            crate::hle::d3d12x::list_x::on_create(list_ptr, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            with(list_ptr, |s| {
                s.pso = mesh_pso;
                s.rs_gfx = fake_rs;
            });
            // Bind and bias while the mesh stream PSO is not yet registered (simulating lazy build).
            crate::hle::d3d12x::list_x::on_set_pipeline_state(list_ptr, mesh_pso);
            crate::hle::d3d12x::list_x::apply_depth_bias(list_ptr, -6.25, 0.1, 1.5);
            assert!(fake.events.lock().unwrap().is_empty());

            // Register the resolved dynamic-bias mesh PSO, then dispatch.
            crate::hle::d3d12x::device_x::note_dynamic_depth_bias_pso(
                mesh_pso,
                crate::hle::d3d12x::device_x::DepthBias::ZERO,
            );
            dispatch_mesh(list_ptr, 4, 2, 1);
        }

        assert_eq!(
            *fake.events.lock().unwrap(),
            vec![
                Event::SetGfxRs(fake_rs),
                Event::SetDepthBias((-6.25f32).to_bits(), 0.1f32.to_bits(), 1.5f32.to_bits()),
                Event::DispatchMesh(4, 2, 1),
            ],
            "dispatch_mesh must flush pending dynamic depth bias onto RS before DispatchMesh"
        );

        crate::hle::d3d12x::device_x::forget_base(mesh_pso);
        crate::hle::d3d12x::list_x::on_release(list_key);
        remove_state_for_test(list_ptr);
        crate::hle::d3d12x::alloc_pool::forget_list(list_key);
        unsafe { crate::hle::d3d12x::alloc_pool::forget(alloc) };
    }
}
