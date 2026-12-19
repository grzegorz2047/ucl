use super::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN};

type Srv = D3D12_SHADER_RESOURCE_VIEW_DESC;

fn trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("UCL_BUFFER_NATIVE_TRACE").as_deref() == Ok("1"))
}

fn enabled() -> bool {
    static APPLY: OnceLock<bool> = OnceLock::new();
    *APPLY.get_or_init(|| std::env::var("UCL_BUFFER_SRV_DELTA").as_deref() == Ok("1"))
}

// Unlike a buffer SRV, a CBV already carries an absolute VA. Never add a
// placement delta to it. Report potential title/native collisions separately.
pub(super) fn note_cbv(d: Option<&D3D12_CONSTANT_BUFFER_VIEW_DESC>) {
    if !trace() {
        return;
    }
    let Some(d) = d.filter(|d| d.BufferLocation != 0) else { return };
    static N: AtomicU64 = AtomicU64::new(0);
    let seq = N.fetch_add(1, Ordering::Relaxed) + 1;
    if seq <= 64 || seq.is_power_of_two() {
        let va = d.BufferLocation;
        let native_room = live_pc_buffer_room(va, 1);
        let title_room = console_buffer_room_at_va(va);
        crate::xlog_info!(
            "buffer native CBV #{seq} va={va:#x} bytes={} title_room={title_room:?} native_room={native_room:?}",
            d.SizeInBytes
        );
    }
}

fn first(v: &Srv, delta: u64, bytes: u64, width: u64) -> Result<u64, &'static str> {
    if v.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
        return Err("dimension");
    }
    if bytes.checked_add(delta) != Some(width) {
        return Err("width");
    }
    let b = unsafe { v.Anonymous.Buffer };
    let stride = u64::from(b.StructureByteStride);
    let elem = if b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        if stride != 0 || v.Format != DXGI_FORMAT_R32_TYPELESS {
            return Err("raw_format");
        }
        4
    } else if stride != 0 {
        if v.Format != DXGI_FORMAT_UNKNOWN {
            return Err("structured_format");
        }
        stride
    } else {
        let fmt = crate::gpu::desc::gfx10_format(v.Format)
            .filter(|f| (1..=77).contains(f))
            .ok_or("typed_format")?;
        u64::from(crate::gpu::desc::format_bytes(fmt))
    };
    if delta % elem != 0 {
        return Err("unaligned");
    }
    let end = b
        .FirstElement
        .checked_add(u64::from(b.NumElements))
        .and_then(|n| n.checked_mul(elem))
        .ok_or("overflow")?;
    if b.NumElements == 0 || end > bytes {
        return Err("bounds");
    }
    b.FirstElement.checked_add(delta / elem).ok_or("overflow")
}

// Only called on the guest entry, when no console slot exists. The normal
// path intentionally publishes a null descriptor plus an exact console V#.
pub(super) fn native(desc: Option<&Srv>, rd: Option<&D3D12_RESOURCE_DESC>, res: usize, backing: usize, cpu: u64) -> Option<Srv> {
    let v = desc.filter(|v| v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER)?;
    if !enabled() && !trace() {
        return None;
    }
    if res == 0 || backing != res {
        return None;
    }
    let width = rd.filter(|d| d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)?.Width;
    let delta = buffer_delta(res);
    if delta == 0 {
        return None;
    }
    let info = console_buffer(res);
    let plan = info.ok_or("not_live").and_then(|(_, n)| first(v, delta, n as u64, width));
    if trace() {
        static N: AtomicU64 = AtomicU64::new(0);
        let seq = N.fetch_add(1, Ordering::Relaxed) + 1;
        if seq <= 64 || seq.is_power_of_two() {
            let b = unsafe { v.Anonymous.Buffer };
            let base = info.map_or(0, |(a, _)| a);
            crate::xlog_info!(
                "buffer native SRV #{seq} res={res:#x} cpu={cpu:#x} base={base:#x} delta={delta:#x} width={width:#x} first={} count={} proposed={plan:?} apply={}",
                b.FirstElement,b.NumElements,enabled() && plan.is_ok()
            );
        }
    }
    if !enabled() {
        return None;
    }
    let mut pc = *v;
    pc.Anonymous.Buffer.FirstElement = plan.ok()?;
    Some(pc)
}

#[cfg(all(test, feature = "t-d3d12x-real"))]
mod tests;
