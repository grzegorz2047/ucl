//! The UAV barriers and transitions two-pass work puts on a list.
use super::*;

pub(super) unsafe fn emit_uav_barrier(list: &ID3D12GraphicsCommandList, res: Option<&ID3D12Resource>) {
    if res.is_none() {
        if super::super::list_x::enhanced_barriers::emit_scaled_args_global_barrier(list) {
            return;
        }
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
    }
}

pub(super) unsafe fn emit_transition(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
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

/// A UAV barrier on `uav` (None: global sync via Enhanced `D3D12_GLOBAL_BARRIER` when enabled,
/// else legacy `UAV(NULL)`) and a transition of `res` from `before` to `after`.
pub(super) unsafe fn emit_uav_and_transition(list: &ID3D12GraphicsCommandList, uav: Option<&ID3D12Resource>, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    if uav.is_none() {
        if super::super::list_x::enhanced_barriers::emit_scaled_args_global_barrier(list) {
            emit_transition(list, res, before, after);
            return;
        }
        super::super::barrier_stats::note_uav_null(super::super::barrier_stats::UavNullOrigin::ScaledArgs);
    } else {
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
