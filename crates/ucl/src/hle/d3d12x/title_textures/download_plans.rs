//! The plan of a download of a texture into the title's memory, and preparing it.
use super::*;

pub(super) struct TrackedDownloadList(pub(super) ID3D12CommandList);

impl Drop for TrackedDownloadList {
    fn drop(&mut self) {
        super::super::submit_markers::forget_list(self.0.as_raw());
    }
}

pub(super) struct DownloadObjects {
    /// none once the bytes are out (`complete_fence_downloads`)
    pub(super) source: Option<ID3D12Resource>,
    pub(super) readback: ID3D12Resource,
    pub(super) _allocator: ID3D12CommandAllocator,
    pub(super) list: TrackedDownloadList,
    pub(super) _queue: ID3D12CommandQueue,
    pub(super) _fence_hold: ID3D12Fence,
}

/// A closed command list and every object it may reference. The caller must hold its state/order
/// serialization from the supplied state snapshot until `submit` inserts this list immediately
/// after the writers represented by that snapshot; otherwise the recorded barriers are stale.
#[allow(dead_code)]
pub(in crate::hle::d3d12x) struct TextureDownloadPlan {
    device: ID3D12Device,
    queue_type: D3D12_COMMAND_LIST_TYPE,
    tex: Arc<xg::Texture>,
    source: ID3D12Resource,
    readback: ID3D12Resource,
    allocator: ID3D12CommandAllocator,
    list: TrackedDownloadList,
    fence: ID3D12Fence,
    footprints: Vec<DownloadSubresource>,
    bytes: usize,
}

#[allow(dead_code)]
pub(in crate::hle::d3d12x) struct SubmittedDownload {
    pub ticket: PendingDownload,
    /// `Some` means Execute had no reportable result and the following Signal failed. The ticket
    /// can never be mapped and deliberately retains/leaks its objects rather than releasing them.
    pub signal_error: Option<String>,
}

#[allow(dead_code)]
pub(in crate::hle::d3d12x) struct PendingDownload {
    pub(super) tex: Arc<xg::Texture>,
    pub(super) objects: Option<DownloadObjects>,
    pub(super) fence: ID3D12Fence,
    pub(super) fence_value: Option<u64>,
    pub(super) footprints: Vec<DownloadSubresource>,
    pub(super) bytes: usize,
}

impl Drop for PendingDownload {
    fn drop(&mut self) {
        let done = self.fence_value.is_some_and(|v| {
            let got = unsafe { super::super::real::native_fence_completed(&self.fence) };
            got != u64::MAX && got >= v
        });
        if !done {
            if let Some(objects) = self.objects.take() {
                std::mem::forget(objects);
            }
        }
    }
}

#[allow(dead_code)]
impl PendingDownload {
    pub fn is_complete(&self) -> bool {
        self.fence_value.is_some_and(|v| {
            let got = unsafe { super::super::real::native_fence_completed(&self.fence) };
            got != u64::MAX && got >= v
        })
    }

    /// Copy the mapped readback only after the submission fence is observed. No wait is done.
    pub unsafe fn readback_bytes(&self) -> Result<Option<Vec<u8>>, String> {
        self.with_completed_bytes(|src| {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(src.len()).map_err(|_| "cannot allocate completed texture download")?;
            bytes.extend_from_slice(src);
            Ok(bytes)
        })
    }

    /// The mapped span never escapes the callback or outlives the completed ticket.
    pub(super) unsafe fn with_completed_bytes<T>(&self, f: impl FnOnce(&[u8]) -> Result<T, String>) -> Result<Option<T>, String> {
        if !self.is_complete() { return Ok(None); }
        let objects = self.objects.as_ref().ok_or("download objects unavailable")?;
        struct Mapped<'a>(&'a ID3D12Resource);
        impl Drop for Mapped<'_> {
            fn drop(&mut self) {
                unsafe { self.0.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) }
            }
        }
        let mut p = std::ptr::null_mut();
        objects
            .readback
            .Map(0, Some(&D3D12_RANGE { Begin: 0, End: self.bytes }), Some(&mut p))
            .map_err(|e| e.to_string())?;
        let _map = Mapped(&objects.readback);
        if p.is_null() || self.bytes > isize::MAX as usize { return Err("invalid download Map".into()); }
        f(std::slice::from_raw_parts(p.cast::<u8>(), self.bytes)).map(Some)
    }

    pub fn footprints(&self) -> &[DownloadSubresource] { &self.footprints }
    pub fn layout(&self) -> &xg::Texture { &self.tex }

    pub(super) fn arm(&self, event: windows::Win32::Foundation::HANDLE) {
        if let Some(value) = self.fence_value { unsafe { let _ = self.fence.SetEventOnCompletion(value, event); } }
    }
}

#[allow(dead_code)]
impl TextureDownloadPlan {
    /// Execute the already-closed list at the caller's serialized queue position. Ownership is
    /// transferred to the pending ticket before Execute because ExecuteCommandLists has no status.
    pub unsafe fn submit(self, queue: &ID3D12CommandQueue) -> Result<SubmittedDownload, String> {
        let mut queue_device: Option<ID3D12Device> = None;
        queue.GetDevice(&mut queue_device).map_err(|e| e.to_string())?;
        if queue.GetDesc().Type != self.queue_type
            || queue_device.as_ref().is_none_or(|d| d.as_raw() != self.device.as_raw())
        {
            return Err("texture download queue type or source device differs from its plan".into());
        }
        let mut pending = PendingDownload {
            tex: self.tex,
            objects: Some(DownloadObjects {
                source: Some(self.source),
                readback: self.readback,
                _allocator: self.allocator,
                list: self.list,
                _queue: queue.clone(),
                _fence_hold: self.fence.clone(),
            }),
            fence: self.fence,
            fence_value: None,
            footprints: self.footprints,
            bytes: self.bytes,
        };
        let list = pending.objects.as_ref().unwrap().list.0.clone();
        super::super::real::native_queue_execute(queue, &list);
        let signal_error = match super::super::real::native_queue_signal(queue, &pending.fence, 1) {
            Ok(()) => { pending.fence_value = Some(1); None }
            Err(e) => Some(e.to_string()),
        };
        Ok(SubmittedDownload { ticket: pending, signal_error })
    }
}

pub(super) fn download_queue_type_supported(ty: D3D12_COMMAND_LIST_TYPE) -> bool {
    matches!(ty, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
}

/// Build but do not submit a download. Preparation performs no global lookup or queue operation.
#[allow(dead_code)]
pub(in crate::hle::d3d12x) unsafe fn prepare_texture_download(
    dev: &ID3D12Device,
    source: &ID3D12Resource,
    queue_type: D3D12_COMMAND_LIST_TYPE,
    tex: Arc<xg::Texture>,
    format: u32,
    selected: &[(u32, D3D12_RESOURCE_STATES)],
) -> Result<TextureDownloadPlan, String> {
    if !download_queue_type_supported(queue_type) {
        return Err("texture download requires a direct or compute queue".into());
    }
    let mut source_device: Option<ID3D12Device> = None;
    source.GetDevice(&mut source_device).map_err(|e| e.to_string())?;
    if source_device.as_ref().is_none_or(|d| d.as_raw() != dev.as_raw()) {
        return Err("texture download source belongs to another device".into());
    }
    let desc = source.GetDesc();
    let mut queried = Vec::new();
    queried.try_reserve_exact(selected.len()).map_err(|_| "cannot allocate driver footprints")?;
    let mut base = 0u64;
    for &(subresource, _) in selected {
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut ignored_total) = (0u32, 0u64, 0u64);
        dev.GetCopyableFootprints(&desc, subresource, 1, base, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut ignored_total));
        queried.push((fp, rows, row_bytes));
        let pitch = fp.Footprint.RowPitch as u64;
        let slice_pitch = pitch.checked_mul(rows as u64).ok_or("driver footprint overflow")?;
        base = fp.Offset
            .checked_add(slice_pitch.checked_mul(fp.Footprint.Depth.saturating_sub(1) as u64).ok_or("driver footprint overflow")?)
            .and_then(|n| n.checked_add(pitch.checked_mul(rows.saturating_sub(1) as u64)?))
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or("driver footprint overflow")?;
    }
    let (footprints, bytes) = validate_download_layout(&tex, &desc, format, selected, &queried)?;
    let allocator = dev.CreateCommandAllocator(queue_type).map_err(|e| e.to_string())?;
    let graphics: ID3D12GraphicsCommandList = dev.CreateCommandList(0, queue_type, &allocator, None).map_err(|e| e.to_string())?;
    let marker_guard = super::super::submit_markers::UclListGuard::new(graphics.as_raw());
    super::super::submit_markers::begin_ucl_list(dev, &graphics, "tex-download");
    let mut readback = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
        &mut readback,
    ).map_err(|e| e.to_string())?;
    let readback = readback.ok_or("no readback resource")?;
    let barrier = |subresource, before, after| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
            pResource: std::mem::transmute_copy(source), Subresource: subresource, StateBefore: before, StateAfter: after,
        }) },
    };
    for sub in &footprints {
        if sub.state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            graphics.ResourceBarrier(&[barrier(sub.subresource, sub.state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: sub.footprint.offset as u64,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32), Width: sub.footprint.width, Height: sub.footprint.height, Depth: sub.footprint.depth, RowPitch: sub.footprint.row_pitch as u32 },
        } } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(source), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub.subresource } };
        if super::super::vram::check_deferred_placeholder_enabled() {
            super::super::vram::check_pc_resource_not_placeholder("download_plans", queue_type.0, "src", source.as_raw() as usize);
        }
        graphics.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        if sub.state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            graphics.ResourceBarrier(&[barrier(sub.subresource, D3D12_RESOURCE_STATE_COPY_SOURCE, sub.state)]);
        }
    }
    super::super::submit_markers::close_ucl_list(&graphics, super::super::submit_markers::OpKind::Copy).map_err(|e| e.to_string())?;
    let list: ID3D12CommandList = graphics.cast().map_err(|e| e.to_string())?;
    let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
    std::mem::forget(marker_guard);
    Ok(TextureDownloadPlan { device: dev.clone(), queue_type, tex, source: source.clone(), readback, allocator, list: TrackedDownloadList(list), fence, footprints, bytes })
}
