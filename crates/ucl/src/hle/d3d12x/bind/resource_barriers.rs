//! The UAV barriers and transitions two-pass work puts on a list.
use super::*;

/// Whether `res` is a verified non-console `D3D12_RESOURCE_DIMENSION_BUFFER` eligible for
/// Enhanced `D3D12_BUFFER_BARRIER` emission (fails closed when Enhanced Barriers are off,
/// `UCL_DRED_EI=1` diagnostic probes may mix legacy transitions, `res` is a title console buffer
/// whose legacy state may be non-`COMMON`, or `res` is a texture/unknown mock object).
#[inline]
pub(super) unsafe fn is_safe_enhanced_two_pass_buffer(res: &ID3D12Resource) -> bool {
    super::super::list_x::enhanced_barriers::enabled()
        && !super::super::dred::dred_ei()
        && super::super::real::console_buffer(res.as_raw() as usize).is_none()
        && super::super::list_x::enhanced_barriers::is_verified_uav_buffer_resource(res)
}

/// Emit a scoped `D3D12_BUFFER_BARRIER` on a verified non-console buffer with explicit stage
/// sync/access parameters when Enhanced Barriers are active, falling back cleanly to
/// [`emit_uav_barrier`] otherwise.
pub(super) unsafe fn emit_uav_barrier_with_params(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    params: super::super::list_x::enhanced_barriers::BufferBarrierParams,
) {
    if is_safe_enhanced_two_pass_buffer(res)
        && super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
        && super::super::list_x::enhanced_barriers::emit_buffer_barriers(
            list.as_raw(),
            &[(res, params)],
        )
    {
        super::super::barrier_stats::note_uav_scoped_two_pass();
        return;
    }
    emit_uav_barrier_legacy(list, Some(res));
}

pub(super) unsafe fn emit_uav_barrier(list: &ID3D12GraphicsCommandList, res: Option<&ID3D12Resource>) {
    if let Some(r) = res {
        if is_safe_enhanced_two_pass_buffer(r)
            && super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
        {
            let direct = super::super::list_x::enhanced_barriers::is_direct_list(list);
            let params = super::super::list_x::enhanced_barriers::two_pass_uav_buffer_params(direct);
            if super::super::list_x::enhanced_barriers::emit_buffer_barriers(
                list.as_raw(),
                &[(r, params)],
            ) {
                super::super::barrier_stats::note_uav_scoped_two_pass();
                return;
            }
        }
    } else if super::super::list_x::enhanced_barriers::emit_scaled_args_global_barrier(list) {
        clear_uma_uav_dirty(list.as_raw());
        super::super::list_x::clear_pending_direct_console_buf_write(list.as_raw());
        return;
    }
    emit_uav_barrier_legacy(list, res);
}

unsafe fn emit_uav_barrier_legacy(list: &ID3D12GraphicsCommandList, res: Option<&ID3D12Resource>) {
    if res.is_none() {
        super::super::barrier_stats::note_uav_null(super::super::barrier_stats::UavNullOrigin::ScaledArgs);
    } else {
        super::super::barrier_stats::note_uav_scoped_two_pass();
    }
    super::super::barrier_stats::note_pc_barrier_batch(0, 0);
    let mut b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(res.cloned()),
            }),
        },
    };
    list.ResourceBarrier(&[std::ptr::read(&b)]);
    std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.UAV).pResource);
    if res.is_none() {
        clear_uav_dirty(list.as_raw());
        super::super::list_x::clear_pending_direct_console_buf_write(list.as_raw());
    }
}

pub(super) unsafe fn emit_transition(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    if is_safe_enhanced_two_pass_buffer(res)
        && super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
    {
        if let Some(params) =
            super::super::list_x::enhanced_barriers::two_pass_scratch_transition_params(before, after)
        {
            if super::super::list_x::enhanced_barriers::emit_buffer_barriers(
                list.as_raw(),
                &[(res, params)],
            ) {
                return;
            }
        }
    }
    emit_transition_legacy(list, res, before, after);
}

unsafe fn emit_transition_legacy(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    super::super::barrier_stats::note_pc_barrier_batch(1, 0);
    let mut b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    list.ResourceBarrier(&[std::ptr::read(&b)]);
    std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.Transition).pResource);
}

/// Emit scoped UAV barriers on `uavs` plus a transition of `dst` (`before -> after`), batching
/// verified non-console buffers into a single `D3D12_BUFFER_BARRIER` group (and keeping any
/// console buffers strictly on legacy `ResourceBarrier(UAV)` so `dst` never mixes enhanced and
/// legacy states), else falling back safely per resource.
pub(super) unsafe fn emit_scoped_uavs_and_transition(
    list: &ID3D12GraphicsCommandList,
    uavs: &[ID3D12Resource],
    dst: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    if !uavs.is_empty()
        && is_safe_enhanced_two_pass_buffer(dst)
        && super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
    {
        if let Some(dst_params) =
            super::super::list_x::enhanced_barriers::two_pass_scratch_transition_params(before, after)
        {
            let direct = super::super::list_x::enhanced_barriers::is_direct_list(list);
            let uav_params = super::super::list_x::enhanced_barriers::two_pass_uav_buffer_params(direct);
            let mut specs: Vec<(&ID3D12Resource, super::super::list_x::enhanced_barriers::BufferBarrierParams)> =
                Vec::with_capacity(uavs.len() + 1);
            let mut leg_uavs: Vec<&ID3D12Resource> = Vec::new();
            for r in uavs {
                if is_safe_enhanced_two_pass_buffer(r) {
                    specs.push((r, uav_params));
                } else {
                    leg_uavs.push(r);
                }
            }
            specs.push((dst, dst_params));
            if super::super::list_x::enhanced_barriers::emit_buffer_barriers(list.as_raw(), &specs) {
                for r in leg_uavs {
                    emit_uav_barrier_legacy(list, Some(r));
                }
                super::super::barrier_stats::note_uav_scoped_two_pass();
                return;
            }
        }
    }
    if let Some((last, rest)) = uavs.split_last() {
        for r in rest {
            emit_uav_barrier(list, Some(r));
        }
        emit_uav_and_transition(list, Some(last), dst, before, after);
    } else {
        emit_uav_and_transition(list, None, dst, before, after);
    }
}

/// A UAV barrier on `uav` (None: global sync via Enhanced `D3D12_GLOBAL_BARRIER` when enabled,
/// else legacy `UAV(NULL)`) and a transition of `res` from `before` to `after`.
pub(super) unsafe fn emit_uav_and_transition(list: &ID3D12GraphicsCommandList, uav: Option<&ID3D12Resource>, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    if uav.is_none() {
        if is_safe_enhanced_two_pass_buffer(res)
            && super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
        {
            if let Some(params) =
                super::super::list_x::enhanced_barriers::two_pass_scratch_transition_params(before, after)
            {
                let direct = super::super::list_x::enhanced_barriers::is_direct_list(list);
                let gb = super::super::list_x::enhanced_barriers::slot146_fallback_global_barrier(direct);
                if super::super::list_x::enhanced_barriers::emit_buffers_and_global_barrier(
                    list.as_raw(),
                    &[(res, params)],
                    gb,
                ) {
                    if super::super::list_x::enhanced_barriers::clears_rt_ds_dirty(&gb, direct) {
                        clear_rt_ds_dirty(list.as_raw());
                    }
                    if super::super::list_x::enhanced_barriers::clears_uma_uav_dirty(&gb, direct) {
                        clear_uma_uav_dirty(list.as_raw());
                    }
                    if super::super::list_x::enhanced_barriers::flushes_uma_buffer_scopes(
                        &gb,
                        direct,
                    ) {
                        super::super::list_x::clear_pending_direct_console_buf_write(list.as_raw());
                    }
                    return;
                }
            }
        }
        if super::super::list_x::enhanced_barriers::emit_scaled_args_global_barrier(list) {
            clear_uma_uav_dirty(list.as_raw());
            super::super::list_x::clear_pending_direct_console_buf_write(list.as_raw());
            emit_transition_legacy(list, res, before, after);
            return;
        }
        super::super::barrier_stats::note_uav_null(super::super::barrier_stats::UavNullOrigin::ScaledArgs);
    } else {
        let u = uav.unwrap();
        if is_safe_enhanced_two_pass_buffer(res)
            && super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
        {
            if let Some(tr_params) =
                super::super::list_x::enhanced_barriers::two_pass_scratch_transition_params(before, after)
            {
                if is_safe_enhanced_two_pass_buffer(u) {
                    let direct = super::super::list_x::enhanced_barriers::is_direct_list(list);
                    let uav_params = super::super::list_x::enhanced_barriers::two_pass_uav_buffer_params(direct);
                    if super::super::list_x::enhanced_barriers::emit_buffer_barriers(
                        list.as_raw(),
                        &[(u, uav_params), (res, tr_params)],
                    ) {
                        super::super::barrier_stats::note_uav_scoped_two_pass();
                        return;
                    }
                } else if super::super::list_x::enhanced_barriers::emit_buffer_barriers(
                    list.as_raw(),
                    &[(res, tr_params)],
                ) {
                    emit_uav_barrier_legacy(list, Some(u));
                    return;
                }
            }
        }
        super::super::barrier_stats::note_uav_scoped_two_pass();
    }
    super::super::barrier_stats::note_pc_barrier_batch(1, 0);
    let mut b = [
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(uav.cloned()) }) },
        },
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        },
    ];
    list.ResourceBarrier(&b);
    std::mem::ManuallyDrop::drop(&mut (*b[0].Anonymous.UAV).pResource);
    std::mem::ManuallyDrop::drop(&mut (*b[1].Anonymous.Transition).pResource);
    if uav.is_none() {
        clear_uav_dirty(list.as_raw());
        super::super::list_x::clear_pending_direct_console_buf_write(list.as_raw());
    }
}

pub(super) unsafe fn default_uav_buffer(dev: &ID3D12Device, bytes: u64, what: &str) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &desc,
        D3D12_RESOURCE_STATE_COMMON,
        None,
        &mut res,
    )
    .map_err(|e| format!("{what} ({bytes:#x} B): {e}"))?;
    // (a name for what a device removal reports about an address, `real::log_device_removed`;
    // and where the first ones lie: an address just past one's end has no allocation to name)
    if let Some(r) = &res {
        super::super::real::claim_committed_default(r.as_raw() as usize, super::super::real::CommittedOwner::TwoPass);
        super::super::vram::note_local_budget_default_alloc(dev, bytes);
        let _ = r.SetName(&windows::core::HSTRING::from(format!("ucl {what}")));
        static MADE: AtomicU64 = AtomicU64::new(0);
        let n = MADE.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 48 || n.is_power_of_two() {
            let va = r.GetGPUVirtualAddress();
            crate::xlog_info!("D3D12.X: {what} #{n}: GPU addresses {va:#x} .. {:#x}", va + bytes);
        }
    }
    res.ok_or_else(|| format!("null {what}"))
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Mutex};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    #[test]
    fn scoped_buffer_barriers_emit_for_verified_buffers_and_fail_closed_for_aliased_or_non_buffers() {
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for resource_barriers test");
            return;
        };

        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            legacy_calls: AtomicUsize,
        }
        unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        }
        unsafe extern "system" fn fake_resource_barrier(
            this: *mut c_void,
            n: u32,
            _: *const D3D12_RESOURCE_BARRIER,
        ) {
            (*(this as *const FakeList))
                .legacy_calls
                .fetch_add(n as usize, Ordering::Relaxed);
        }

        let mut vt = [0usize; 64];
        vt[1] = fake_addref as usize;
        vt[2] = fake_release as usize;
        vt[8] = fake_get_type as usize;
        vt[26] = fake_resource_barrier as usize;
        let fake_list = FakeList {
            vt: vt.as_ptr(),
            legacy_calls: AtomicUsize::new(0),
        };
        let list_raw = (&fake_list as *const FakeList) as *mut c_void;

        // Minimal mock resource whose vtable slot 10 (GetDesc) is null -> MUST fail closed.
        #[repr(C)]
        struct MinimalFakeRes {
            vt: *const usize,
        }
        let mut min_vt = [0usize; 16];
        min_vt[1] = fake_addref as usize;
        min_vt[2] = fake_release as usize;
        let min_res_obj = MinimalFakeRes { vt: min_vt.as_ptr() };
        let min_res_raw = (&min_res_obj as *const MinimalFakeRes) as *mut c_void;

        let recorded: Arc<Mutex<Vec<(D3D12_BARRIER_TYPE, u32)>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let _spy = super::super::super::list_x::enhanced_barriers::set_barrier_spy_for_test(
            move |_list, groups| {
                let mut out = rec_cb.lock().unwrap();
                for g in groups {
                    out.push((g.Type, g.NumBarriers));
                }
                true
            },
        );
        let _on = super::super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(
            Some(true),
        );

        unsafe {
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
            let min_res = ID3D12Resource::from_raw_borrowed(&min_res_raw).unwrap();

            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let bdesc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buf_a: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &bdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf_a)
                .expect("buf_a");
            let buf_a = buf_a.unwrap();

            let mut buf_b: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &bdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf_b)
                .expect("buf_b");
            let buf_b = buf_b.unwrap();

            let tdesc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 16,
                Height: 16,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &tdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex)
                .expect("tex");
            let tex = tex.unwrap();

            // 0. Default `UCL_ENHANCED_TP_BUF_BARRIER=0` (with Enhanced Barriers ON):
            //    emits ZERO `D3D12_BUFFER_BARRIER`s across every `resource_barriers` helper,
            //    keeping `emit_uav_and_transition(None, ...)` on `D3D12_GLOBAL_BARRIER` + legacy
            //    transition and all scoped transitions/UAVs strictly on legacy `ResourceBarrier`.
            {
                let _tp_off =
                    super::super::super::list_x::enhanced_barriers::set_enhanced_tp_buf_barrier_for_test(
                        Some(false),
                    );
                let params = super::super::super::list_x::enhanced_barriers::two_pass_uav_buffer_params(true);
                emit_uav_barrier_with_params(list, &buf_a, params);
                emit_uav_barrier(list, Some(&buf_a));
                emit_transition(list, &buf_b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                emit_uav_and_transition(
                    list,
                    Some(&buf_a),
                    &buf_b,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                );
                emit_uav_and_transition(
                    list,
                    None,
                    &buf_b,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                emit_scoped_uavs_and_transition(
                    list,
                    std::slice::from_ref(&buf_a),
                    &buf_b,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let ev_off = std::mem::take(&mut *recorded.lock().unwrap());
                assert_eq!(
                    ev_off,
                    vec![(D3D12_BARRIER_TYPE_GLOBAL, 1)],
                    "tp_buf_barrier=0 must emit zero D3D12_BUFFER_BARRIERs (only 1 scaled-args GLOBAL), got {ev_off:?}"
                );
                // 1 + 1 + 1 + 2 (UAV+trans) + 1 (trans after GLOBAL) + 2 (UAV+trans) = 8 legacy barriers
                assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 8);
                fake_list.legacy_calls.store(0, Ordering::Relaxed);
            }

            // 1. With `UCL_ENHANCED_TP_BUF_BARRIER=1`, verified non-console buffers emit
            //    D3D12_BUFFER_BARRIER and increment enhanced_buf.
            let _tp_on =
                super::super::super::list_x::enhanced_barriers::set_enhanced_tp_buf_barrier_for_test(
                    Some(true),
                );
            let buf_before = super::super::super::barrier_stats::enhanced_counts_total().1;
            emit_uav_barrier(list, Some(&buf_a));
            emit_transition(list, &buf_b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            emit_uav_and_transition(
                list,
                Some(&buf_a),
                &buf_b,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            );
            emit_uav_and_transition(
                list,
                None,
                &buf_b,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            emit_scoped_uavs_and_transition(
                list,
                std::slice::from_ref(&buf_a),
                &buf_b,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 0);
            assert!(
                super::super::super::barrier_stats::enhanced_counts_total().1 >= buf_before + 7,
                "expected >= 7 scoped D3D12_BUFFER_BARRIER emissions"
            );
            let events = std::mem::take(&mut *recorded.lock().unwrap());
            assert!(events.contains(&(D3D12_BARRIER_TYPE_BUFFER, 1)));
            assert!(events.contains(&(D3D12_BARRIER_TYPE_BUFFER, 2)));
            assert!(events.contains(&(D3D12_BARRIER_TYPE_GLOBAL, 1)));

            // 2. Fail closed to legacy on: non-buffer texture, minimal mock (null GetDesc),
            //    COPY_* transitions, and console-aliased buffers.
            emit_uav_barrier(list, Some(&tex));
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 1);
            assert!(recorded.lock().unwrap().is_empty());

            emit_uav_barrier(list, Some(min_res));
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 2);
            assert!(recorded.lock().unwrap().is_empty());

            emit_transition(list, &buf_b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 3);
            assert!(recorded.lock().unwrap().is_empty());

            let raw_a = buf_a.as_raw() as usize;
            super::super::super::real::set_test_console_buffer(raw_a, Some((0x6E58_0000, 256)));
            emit_uav_barrier(list, Some(&buf_a));
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 4);
            assert!(recorded.lock().unwrap().is_empty());

            // 2b. Mixed [console_buf_a, buf_c] + transition(buf_b): enhanced-safe buffers
            //     stay on D3D12_BUFFER_BARRIER while ONLY console_buf_a goes to legacy UAV(a),
            //     never mixing legacy transitions onto `buf_b`.
            let mut buf_c: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &bdesc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buf_c,
            )
            .expect("buf_c");
            let buf_c = buf_c.unwrap();
            emit_scoped_uavs_and_transition(
                list,
                &[buf_a.clone(), buf_c.clone()],
                &buf_b,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 5);
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![(D3D12_BARRIER_TYPE_BUFFER, 2)],
                "mixed scoped UAVs + scratch transition must keep enhanced-safe buffers + dst on D3D12_BUFFER_BARRIER"
            );
            emit_uav_and_transition(
                list,
                Some(&buf_a),
                &buf_b,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            );
            super::super::super::real::set_test_console_buffer(raw_a, None);
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 6);
            assert_eq!(
                std::mem::take(&mut *recorded.lock().unwrap()),
                vec![(D3D12_BARRIER_TYPE_BUFFER, 1)]
            );

            // 3. Opt-out (`UCL_ENHANCED_BARRIERS=0`) fails closed cleanly to legacy.
            drop(_on);
            let _off = super::super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(
                Some(false),
            );
            emit_uav_barrier(list, Some(&buf_a));
            emit_transition(list, &buf_b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 8);
            assert!(recorded.lock().unwrap().is_empty());
        }
    }
}
