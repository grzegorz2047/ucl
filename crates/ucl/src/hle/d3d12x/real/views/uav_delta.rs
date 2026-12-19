use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN};

#[derive(Clone, Copy)]
struct Options {
    apply: bool,
    trace: bool,
}

fn options() -> Options {
    static OPTIONS: std::sync::OnceLock<Options> = std::sync::OnceLock::new();
    *OPTIONS.get_or_init(|| Options {
        apply: std::env::var("UCL_BUFFER_UAV_DELTA").as_deref() == Ok("1"),
        trace: std::env::var("UCL_BUFFER_UAV_TRACE").as_deref() == Ok("1"),
    })
}

type Desc = D3D12_UNORDERED_ACCESS_VIEW_DESC;

#[derive(Clone, Copy, Debug, Default)]
struct Placement {
    delta: u64,
    title: u64,
    bytes: u64,
}

fn placement(res: usize, delta: u64) -> Option<Placement> {
    let (title, bytes) = console_buffer(res)?;
    Some(Placement {
        delta,
        title: title as u64,
        bytes: bytes as u64,
    })
}

fn element_bytes(v: &Desc, b: D3D12_BUFFER_UAV) -> Option<u64> {
    if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        return (b.StructureByteStride == 0 && v.Format == DXGI_FORMAT_R32_TYPELESS).then_some(4);
    }
    if b.StructureByteStride != 0 {
        return (v.Format == DXGI_FORMAT_UNKNOWN).then_some(u64::from(b.StructureByteStride));
    }
    // Same conversion as buffer_view. Unsupported image formats must not default to 4 bytes.
    let fmt = crate::gpu::desc::gfx10_format(v.Format)?;
    (1..=77).contains(&fmt).then(|| u64::from(crate::gpu::desc::format_bytes(fmt)))
}

// native = (title - delta) + FirstElement_pc * element_size.
// Rebase both fields as a single transaction. No rounding and no adjustment of console V#.
fn rebase(v: &Desc, data: Placement, width: u64, counter: Option<Placement>) -> Result<Desc, &'static str> {
    if v.ViewDimension != D3D12_UAV_DIMENSION_BUFFER {
        return Err("dimension");
    }
    let mut b = unsafe { v.Anonymous.Buffer };
    let elem = element_bytes(v, b).ok_or("format")?;
    if data.delta % elem != 0 {
        return Err("unaligned");
    }
    let n = u64::from(b.NumElements);
    let end = b.FirstElement.checked_add(n).and_then(|x| x.checked_mul(elem)).ok_or("overflow")?;
    if n == 0 || end > data.bytes || !data.delta.checked_add(end).is_some_and(|x| x <= width) {
        return Err("bounds");
    }
    b.FirstElement = b.FirstElement.checked_add(data.delta / elem).ok_or("overflow")?;
    if let Some(c) = counter {
        if b.StructureByteStride == 0 || !b.CounterOffsetInBytes.checked_add(4).is_some_and(|x| x <= c.bytes) {
            return Err("counter_bounds");
        }
        let offset = b.CounterOffsetInBytes.checked_add(c.delta).ok_or("counter_overflow")?;
        if offset % u64::from(D3D12_UAV_COUNTER_PLACEMENT_ALIGNMENT) != 0 || offset.checked_add(4).is_none() {
            return Err("counter_alignment");
        }
        b.CounterOffsetInBytes = offset;
    }
    let mut pc = *v;
    pc.Anonymous.Buffer = b;
    Ok(pc)
}

/// Only the final native CreateUnorderedAccessView call consumes the returned copy.
/// Non-representable views keep the previous path, with an explicit diagnostic on request.
pub(super) fn native(v: &Desc, res: usize, width: u64, counter: usize, at: u64) -> Option<Desc> {
    if v.ViewDimension != D3D12_UAV_DIMENSION_BUFFER {
        return None;
    }
    let opt = options();
    if !opt.apply && !opt.trace {
        return None;
    }
    let delta = buffer_delta(res);
    let cd = if counter == 0 { 0 } else { buffer_delta(counter) };
    if delta == 0 && cd == 0 {
        return None;
    }
    let data = placement(res, delta).or_else(|| {
        (delta == 0).then_some(Placement {
            bytes: width,
            ..Default::default()
        })
    });
    let count = if cd == 0 { None } else { placement(counter, cd) };
    let plan = match (data, count) {
        (_, None) if cd != 0 => Err("counter_not_live"),
        (None, _) => Err("data_not_live"),
        (Some(d), c) => rebase(v, d, width, c),
    };
    if opt.trace {
        static N: AtomicU64 = AtomicU64::new(0);
        let seq = N.fetch_add(1, Ordering::Relaxed) + 1;
        if seq <= 128 || seq.is_power_of_two() {
            let b = unsafe { v.Anonymous.Buffer };
            let elem = element_bytes(v, b).unwrap_or(0);
            let base = data.map_or(0, |p| p.title);
            let status = match &plan {
                Ok(_) if opt.apply => "patched",
                Ok(_) => "baseline",
                Err(reason) => *reason,
            };
            let pc = if opt.apply { plan.as_ref().unwrap_or(v) } else { v };
            let p = unsafe { pc.Anonymous.Buffer };
            crate::xlog_info!(
                "buffer UAV create #{seq} {status} res={res:#x} cpu={at:#x} base={base:#x} delta={delta:#x} elem={elem} first={} pc_first={} n={} counter={counter:#x} cd={cd:#x} off={} pc_off={}",
                b.FirstElement, p.FirstElement, b.NumElements, b.CounterOffsetInBytes, p.CounterOffsetInBytes
            );
        }
    }
    plan.ok().filter(|_| opt.apply)
}

/// Both native and recorded-list clears pass here. Never read a live heap slot or wait on the GPU.
pub(in crate::hle::d3d12x) fn trace_buffer_uav_clear(
    list: usize,
    res: usize,
    gpu: Option<crate::hle::d3d12x::console_heap::Slot>,
    values: Option<[u32; 4]>,
    float: bool,
) {
    if !options().trace {
        return;
    }
    let delta = buffer_delta(res);
    if delta == 0 {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let seq = N.fetch_add(1, Ordering::Relaxed) + 1;
    if seq <= 128 || seq.is_power_of_two() {
        let (base, bytes) = console_buffer(res).unwrap_or_default();
        let cpu = gpu.map_or(0, |s| s.pc_uav);
        let handle = gpu.map_or(0, |s| s.pc_gpu_uav);
        crate::xlog_info!(
            "buffer UAV clear request #{seq} list={list:#x} res={res:#x} cpu={cpu:#x} gpu={handle:#x} base={base:#x} bytes={bytes:#x} delta={delta:#x} float={float} values={values:?}"
        );
    }
}

#[cfg(all(test, feature = "t-d3d12x-real"))]
mod tests;

#[cfg(all(test, feature = "t-d3d12x-real"))]
mod hardware;
