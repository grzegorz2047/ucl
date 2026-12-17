//! Which root views a draw or dispatch wants as GPU views of unified memory.
use super::*;

/// Bytes asked for at a root view's address in a GPU view (`gpu_view_demand`). A root view names an
/// address and no size, and no lookup by address says which of the title's buffers it lies in.
pub(super) const ROOT_VIEW_BYTES: u64 = 64 << 10;

/// The view windows of unified memory as one range (start, bytes; 0 bytes: none, as in every
/// layout below 16 windows). The layout is fixed when unified memory is made, so an address the
/// title gives costs one compare to be told apart from a GPU view.
pub(in crate::hle::d3d12x) fn view_span() -> (u64, u64) {
    static SPAN: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *SPAN.get_or_init(|| crate::gpu::uma::get().map_or((0, 0), view_span_of))
}

/// `view_span` of `u` (its view windows follow each other).
pub(in crate::hle::d3d12x) fn view_span_of(u: &crate::gpu::uma::Uma) -> (u64, u64) {
    let mut views = (0..u.shader_windows()).filter(|&k| u.is_view_window(k)).map(|k| u.window(k));
    let Some((start, bytes)) = views.next() else { return (0, 0) };
    let end = views.last().map_or(start + bytes, |(at, bytes)| at + bytes);
    (start as u64, (end - start) as u64)
}

/// Whether `va` lies in `span` (a `view_span`).
pub(in crate::hle::d3d12x) fn in_span((start, bytes): (u64, u64), va: u64) -> bool {
    va.wrapping_sub(start) < bytes
}

/// Whether `va` lies in a view window.
pub(in crate::hle::d3d12x) fn in_views(va: u64) -> bool {
    in_span(view_span(), va)
}

/// `gpu_view_demand::want` for an address the title gave the GPU: one compare for any other address.
pub(in crate::hle::d3d12x) fn want_view(path: super::super::gpu_view_demand::Path, va: u64, len: u64) -> bool {
    in_views(va) && super::super::gpu_view_demand::want(path, va, len)
}

/// The root views of `args` (packed by `layout`) in the view windows `span`, and the bytes asked
/// for at each.
pub(super) fn root_views_wanted<'a>(layout: &'a Layout, args: &'a [u8], span: (u64, u64)) -> impl Iterator<Item = (u64, u64)> + 'a {
    console_list::root_views(layout, args).filter(move |&va| in_span(span, va)).map(|va| (va, ROOT_VIEW_BYTES))
}

/// A bind of the root arguments `args`: the tiles of the root views among them that lie in a GPU
/// view are asked for (on `path`), before the list that reads them is submitted. Without view
/// windows one compare a bind.
pub(in crate::hle::d3d12x) fn want_root_views(layout: Option<&Layout>, args: &[u8], path: super::super::gpu_view_demand::Path) {
    let span = view_span();
    if span.1 == 0 {
        return;
    }
    let Some(l) = layout else { return };
    for (va, len) in root_views_wanted(l, args, span) {
        super::super::gpu_view_demand::want(path, va, len);
    }
}

/// Record-time check of the console root views packed in `args` (by `layout`) against the UMA
/// memory windows. A root view names an address without a size, so only the address itself (1 byte)
/// is checked against its window buffer. Runs independently of `view_span()` so committed/sparse
/// windows are checked too.
pub(in crate::hle::d3d12x) fn check_root_views(
    layout: Option<&Layout>,
    args: &[u8],
    site: super::super::va_checks::Site,
    list: usize,
    pso: usize,
) {
    use super::super::va_checks;
    if !va_checks::on() {
        return;
    }
    let Some(l) = layout else { return };
    let Some(u) = crate::gpu::uma::get() else { return };
    let base = u.base() as u64;
    let shader_windows = u.shader_windows();
    for va in console_list::root_views(l, args) {
        if let Some(reason) = va_checks::classify_window(
            va,
            1,
            base,
            shader_windows,
            |k| u.buffer_size(k) as u64,
            super::super::real::uma_window_va,
        ) {
            va_checks::note(site, reason, || va_checks::Detail {
                console: va,
                pc: 0,
                bytes: 1,
                cover: va_checks::window_cover(va, base, shader_windows, |k| u.buffer_size(k) as u64),
                list,
                label: va_checks::pso_label(pso),
                cause: None,
            });
        }
    }
}
