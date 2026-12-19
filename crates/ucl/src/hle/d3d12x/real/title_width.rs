//! Placed buffers may have a native 64 KiB-aligned prefix. Only the title
//! sees a pointer past that prefix, so only its GetDesc result loses it.
use super::*;

#[derive(Clone, Copy, Default)]
struct Options {
    apply: bool,
    trace: bool,
}

fn options() -> Options {
    static O: OnceLock<Options> = OnceLock::new();
    *O.get_or_init(|| Options {
        apply: std::env::var("UCL_BUFFER_TITLE_WIDTH").as_deref() == Ok("1"),
        trace: std::env::var("UCL_BUFFER_TITLE_TRACE").as_deref() == Ok("1"),
    })
}

// Invoked only for Kind::Resource after the PC overrides are installed. Never
// append GetDesc1 on older interfaces or replace a runtime-private method.
pub(super) fn install(iface: &Iface, v: &mut [usize]) {
    install_with(iface, v, options(), super::super::guard::make_split);
}

fn install_with(iface: &Iface, v: &mut [usize], opt: Options, mut split: impl FnMut(usize, usize) -> usize) {
    if !opt.apply && !opt.trace {
        return;
    }
    for (name, title) in [
        (
            "GetDesc",
            if opt.apply {
                title_desc::<true> as usize
            } else {
                title_desc::<false> as usize
            },
        ),
        (
            "GetDesc1",
            if opt.apply {
                title_desc1::<true> as usize
            } else {
                title_desc1::<false> as usize
            },
        ),
    ] {
        if let Some(slot) = layout::slot(iface, name) {
            let pc = v[1 + slot];
            v[1 + slot] = split(title, pc);
        }
    }
}

// Both C and C++ sret conventions return the address of the supplied result.
// Use the other argument as a registry key only. No raw resource dereference.
fn title_width(a: *mut c_void, b: *mut c_void, out: *mut c_void, width: u64, method: &str) -> Option<u64> {
    let res = if a == out {
        b
    } else if b == out {
        a
    } else {
        return None;
    } as usize;
    let (base, n) = console_buffer(res)?;
    let bytes = u64::try_from(n).ok()?;
    if bytes == 0 || bytes == width {
        return None;
    }
    let delta = buffer_delta(res);
    if delta == 0 {
        return None;
    }
    // Require agreement between the current registrations and native width.
    // In particular, never infer a delta from the low bits of an alias VA.
    let matched = bytes.checked_add(delta) == Some(width);
    let opt = options();
    if opt.trace {
        static N: AtomicU64 = AtomicU64::new(0);
        let seq = N.fetch_add(1, Ordering::Relaxed) + 1;
        if seq <= 64 || seq.is_power_of_two() {
            crate::xlog_info!(
                "buffer title width #{seq} {method} res={res:#x} base={base:#x} native={width:#x} title={bytes:#x} delta={delta:#x} matched={matched} apply={}",
                matched && opt.apply
            );
        }
    }
    matched.then_some(bytes)
}

macro_rules! title_descriptor {
    ($entry:ident, $ty:ty, $pc:ident, $method:literal) => {
        unsafe extern "system" fn $entry<const APPLY: bool>(a: *mut c_void, b: *mut c_void) -> *mut $ty {
            let out = resource_calls::$pc(a, b);
            if !out.is_null() {
                let mut d = out.read_unaligned();
                if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    if let Some(width) = title_width(a, b, out.cast(), d.Width, $method) {
                        if APPLY {
                            d.Width = width;
                            out.write_unaligned(d);
                        }
                    }
                }
            }
            out
        }
    };
}

title_descriptor!(title_desc, D3D12_RESOURCE_DESC, res_get_desc, "GetDesc");
title_descriptor!(title_desc1, D3D12_RESOURCE_DESC1, res_get_desc1, "GetDesc1");

#[cfg(all(test, feature = "t-d3d12x-real"))]
mod tests;
