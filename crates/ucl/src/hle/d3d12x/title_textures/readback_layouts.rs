//! The layout of a subresource read back into the title's memory, and checking it.
use super::*;

/// The bounded part of a mapped D3D12 readback buffer which holds one subresource.
/// `width`, `height`, and `depth` are texels (not format blocks); `size` bounds all reads.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // Stage 3 seam; queue/readback activation is a later change.
pub(in crate::hle::d3d12x) struct ReadbackFootprint {
    pub offset: usize,
    pub size: usize,
    pub row_pitch: usize,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub format: u32,
}

#[derive(Debug, PartialEq, Eq)]
#[allow(dead_code)] // Stage 3 seam; queue/readback activation is a later change.
pub(in crate::hle::d3d12x) enum ReverseLayoutError {
    UnsupportedLayout,
    Format,
    Subresource,
    Dimensions,
    RowPitch,
    Footprint,
    Destination,
}

/// Put one exact PC readback footprint back into its XG-tiled subresource. This is deliberately
/// pure: callers own both byte slices, and no resource, queue, title address, or COM object is
/// touched. Metadata planes and format conversions are not reconstructible and fail closed.
#[allow(dead_code)] // Stage 3 seam; queue/readback activation is a later change.
pub(in crate::hle::d3d12x) fn reverse_layout_subresource(
    tex: &xg::Texture,
    format: u32,
    subresource: u32,
    footprint: ReadbackFootprint,
    readback: &[u8],
    console: &mut [u8],
) -> Result<(), ReverseLayoutError> {
    if tex.main != 0 || tex.planes.len() != 1 {
        return Err(ReverseLayoutError::UnsupportedLayout);
    }
    let (surface, plane_offset) = tex.plane_surface(0).ok_or(ReverseLayoutError::UnsupportedLayout)?;
    let (elem_log2, side) = xg::element(format).ok_or(ReverseLayoutError::Format)?;
    if footprint.format != format || surface.bpe != 1u32 << elem_log2 || surface.side != side {
        return Err(ReverseLayoutError::Format);
    }
    let mips = surface.chain.levels.len();
    let (mip, slice) = if surface.depth > 0 {
        let mip = usize::try_from(subresource).map_err(|_| ReverseLayoutError::Subresource)?;
        if mip >= mips {
            return Err(ReverseLayoutError::Subresource);
        }
        (mip, None)
    } else {
        let total = mips.checked_mul(surface.array as usize).ok_or(ReverseLayoutError::Subresource)?;
        let sub = usize::try_from(subresource).map_err(|_| ReverseLayoutError::Subresource)?;
        if sub >= total {
            return Err(ReverseLayoutError::Subresource);
        }
        (sub % mips, Some(sub / mips))
    };
    let level = &surface.chain.levels[mip];
    let width = (surface.width >> mip).max(1);
    let height = (surface.height >> mip).max(1);
    let depth = if surface.depth > 0 { (surface.depth >> mip).max(1) } else { 1 };
    if footprint.width != width || footprint.height != height || footprint.depth != depth {
        return Err(ReverseLayoutError::Dimensions);
    }
    let row_bytes = level.width.checked_mul(surface.bpe as usize).ok_or(ReverseLayoutError::Footprint)?;
    if level.width != (width as usize).div_ceil(side as usize)
        || level.height != (height as usize).div_ceil(side as usize)
        || level.depth != depth as usize
    {
        return Err(ReverseLayoutError::UnsupportedLayout);
    }
    if footprint.row_pitch < row_bytes || footprint.row_pitch % 256 != 0 || footprint.offset % 512 != 0 {
        return Err(ReverseLayoutError::RowPitch);
    }
    let slice_pitch = footprint.row_pitch.checked_mul(level.height).ok_or(ReverseLayoutError::Footprint)?;
    let last_slice = slice_pitch.checked_mul(level.depth.saturating_sub(1)).ok_or(ReverseLayoutError::Footprint)?;
    let last_row = footprint.row_pitch.checked_mul(level.height.saturating_sub(1)).ok_or(ReverseLayoutError::Footprint)?;
    let used = last_slice.checked_add(last_row).and_then(|n| n.checked_add(row_bytes)).ok_or(ReverseLayoutError::Footprint)?;
    let footprint_end = footprint.offset.checked_add(footprint.size).ok_or(ReverseLayoutError::Footprint)?;
    if used > footprint.size || footprint_end > readback.len() {
        return Err(ReverseLayoutError::Footprint);
    }
    let console_size = usize::try_from(tex.size()).map_err(|_| ReverseLayoutError::Destination)?;
    if console.len() < console_size {
        return Err(ReverseLayoutError::Destination);
    }
    let linear_size = row_bytes
        .checked_mul(level.height)
        .and_then(|n| n.checked_mul(level.depth))
        .ok_or(ReverseLayoutError::Footprint)?;
    let plane_at = usize::try_from(plane_offset).map_err(|_| ReverseLayoutError::Destination)?;
    let dst = if let Some(slice) = slice {
        let at = plane_at
            .checked_add(slice.checked_mul(surface.chain.slice_bytes).ok_or(ReverseLayoutError::Destination)?)
            .ok_or(ReverseLayoutError::Destination)?;
        let end = at.checked_add(surface.chain.slice_bytes).ok_or(ReverseLayoutError::Destination)?;
        console.get_mut(at..end).ok_or(ReverseLayoutError::Destination)?
    } else {
        let bytes = usize::try_from(surface.size()).map_err(|_| ReverseLayoutError::Destination)?;
        let end = plane_at.checked_add(bytes).ok_or(ReverseLayoutError::Destination)?;
        console.get_mut(plane_at..end).ok_or(ReverseLayoutError::Destination)?
    };
    let src = &readback[footprint.offset..footprint_end];
    if surface.chain.layout.elem_log2 == elem_log2 && surface.chain.try_tile_readback(dst, mip, slice, src, footprint.row_pitch) {
        return Ok(());
    }

    // Preserve the packed path for layouts outside the direct copy's bounds.
    let mut linear = Vec::new();
    linear.try_reserve_exact(linear_size).map_err(|_| ReverseLayoutError::Footprint)?;
    linear.resize(linear_size, 0);
    for z in 0..level.depth {
        for y in 0..level.height {
            let from = footprint.offset + z * slice_pitch + y * footprint.row_pitch;
            let to = (z * level.height + y) * row_bytes;
            linear[to..to + row_bytes].copy_from_slice(&readback[from..from + row_bytes]);
        }
    }
    if let Some(slice) = slice {
        surface.chain.tile_level(dst, mip, slice, &linear);
    } else {
        surface.chain.tile_volume(dst, mip, &linear);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(in crate::hle::d3d12x) struct DownloadSubresource {
    pub subresource: u32,
    pub state: D3D12_RESOURCE_STATES,
    pub footprint: ReadbackFootprint,
}

/// Validate driver footprints against the immutable XG layout and explicit tracked states.
/// The driver may add only the required D3D row/placement alignment, never enlarge the work.
pub(super) fn validate_download_layout(
    tex: &xg::Texture,
    desc: &D3D12_RESOURCE_DESC,
    format: u32,
    selected: &[(u32, D3D12_RESOURCE_STATES)],
    driver: &[(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64)],
) -> Result<(Vec<DownloadSubresource>, usize), String> {
    let surface = tex.texels().ok_or("no texel surface")?;
    let (elem_log2, side) = xg::element(format).ok_or("unsupported texture format")?;
    if tex.main != 0
        || tex.planes.len() != 1
        || surface.bpe != 1u32 << elem_log2
        || surface.side != side
        || desc.Dimension.0 as u32 != tex.dimension()
        || desc.SampleDesc.Count != 1
        || desc.SampleDesc.Quality != 0
        || desc.Format.0 as u32 != format
    {
        return Err("unsupported metadata, samples, or format conversion".into());
    }
    let mips = surface.chain.levels.len();
    let layers = if surface.depth > 0 { surface.depth } else { surface.array };
    if desc.Width != surface.width as u64
        || desc.Height != surface.height
        || desc.DepthOrArraySize as u32 != layers
        || desc.MipLevels as usize != mips
        || selected.is_empty()
        || selected.len() != driver.len()
    {
        return Err("resource shape or selection differs from the retained layout".into());
    }
    let subresources = if surface.depth > 0 { mips } else { mips.checked_mul(surface.array as usize).ok_or("subresource count overflow")? };
    let mut seen = Vec::new();
    seen.try_reserve_exact(subresources).map_err(|_| "cannot allocate download selection")?;
    seen.resize(subresources, false);
    let mut out = Vec::new();
    out.try_reserve_exact(selected.len()).map_err(|_| "cannot allocate download layout")?;
    let mut total = 0usize;
    for (&(subresource, state), &(placed, rows, driver_row_bytes)) in selected.iter().zip(driver) {
        if state.0 < 0 {
            return Err("invalid tracked resource state".into());
        }
        let sub = subresource as usize;
        let (mip, depth) = if surface.depth > 0 {
            if sub >= mips { return Err("subresource out of range".into()) }
            (sub, (surface.depth >> sub).max(1))
        } else {
            let count = mips.checked_mul(surface.array as usize).ok_or("subresource count overflow")?;
            if sub >= count { return Err("subresource out of range".into()) }
            (sub % mips, 1)
        };
        if std::mem::replace(&mut seen[sub], true) { return Err("duplicate subresource".into()) }
        let level = &surface.chain.levels[mip];
        let width = (surface.width >> mip).max(1);
        let height = (surface.height >> mip).max(1);
        let row_bytes = level.width.checked_mul(surface.bpe as usize).ok_or("row size overflow")?;
        let expected_pitch = row_bytes.checked_next_multiple_of(256).ok_or("row pitch overflow")?;
        let expected_offset = total.checked_next_multiple_of(512).ok_or("footprint offset overflow")?;
        if placed.Offset != expected_offset as u64
            || placed.Footprint.Format.0 as u32 != format
            || placed.Footprint.Width != width
            || placed.Footprint.Height != height
            || placed.Footprint.Depth != depth
            || placed.Footprint.RowPitch as usize != expected_pitch
            || rows as usize != level.height
            || driver_row_bytes != row_bytes as u64
            || level.depth != depth as usize
        {
            return Err("driver footprint differs from the exact subresource".into());
        }
        let slice_pitch = expected_pitch.checked_mul(level.height).ok_or("slice pitch overflow")?;
        let used = slice_pitch
            .checked_mul(level.depth.saturating_sub(1))
            .and_then(|n| n.checked_add(expected_pitch.checked_mul(level.height.saturating_sub(1))?))
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or("footprint size overflow")?;
        total = expected_offset.checked_add(used).ok_or("download size overflow")?;
        out.push(DownloadSubresource {
            subresource,
            state,
            footprint: ReadbackFootprint { offset: expected_offset, size: used, row_pitch: expected_pitch, width, height, depth, format },
        });
    }
    Ok((out, total))
}
