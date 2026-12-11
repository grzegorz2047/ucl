//! What the traces of draws write: kinds, formats, reads of watched resources, UI draws, root arguments.
use super::*;

/// `UCL_TRACE_FRAME`: draws into a presented buffer (the UI) once the title has presented for a
/// while – their pipeline, root arguments and the resources their descriptor tables start with
/// (format, size, kept in step with title memory or not). The first 24.
/// `UCL_TRACE_FRAME`, after 300 presents: one line per distinct (VS, PS, render target) drawn –
/// the shaders' dump hashes, the target and the textures of the first descriptor table.
/// ExecuteIndirect draws (`indirect`) are kinds of their own, marked.
unsafe fn trace_draw_kinds(this: *mut c_void, pso: usize, indirect: bool) {
    // keyed by the target's shape, not the object: a UI library's transient targets (Renoir's
    // layers) are new objects every frame and would fill the list at once
    static SEEN: Mutex<Vec<(u64, u64, Option<(u64, u32, i32, u32)>, bool)>> = Mutex::new(Vec::new());
    if super::super::present::activity().0 < 300 {
        return;
    }
    let Some((vs, ps)) = super::super::real::pso_shaders(pso) else { return };
    let rt = super::super::present::rt0_resource(this as usize).unwrap_or(0);
    let desc = |r: usize| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| { let d = x.GetDesc(); (d.Width, d.Height, d.Format.0, d.SampleDesc.Count) });
    // `UCL_TRACE_FORMATS=26,29` (DXGI format numbers): only draws into targets of those formats –
    // the first 160 kinds of a busy frame are its first passes, and the ones looked for (a
    // lighting target's) never got a line
    let formats = trace_formats();
    // (`UCL_TRACE_DSV_FORMATS`: or draws whose depth buffer, at least 2560 wide, has one of those
    // PC formats – the passes that write or test a depth buffer and draw into no target of the
    // formats above; known while `UCL_DUMP_TARGETS` keeps what a DSV names)
    let depth_wanted = || {
        let dsv = trace_dsv_formats();
        !dsv.is_empty()
            && super::super::list_x::bound_dsv(this).and_then(super::super::present::rtv_resource).and_then(desc).is_some_and(|d| d.0 >= 2560 && dsv.contains(&d.2))
    };
    if !formats.is_empty() && !desc(rt).is_some_and(|d| formats.contains(&d.2)) && !depth_wanted() {
        return;
    }
    // `UCL_TRACE_AFTER_S=110`: no kind is listed before that many seconds of the run (a title's
    // menus fill the list long before its world draws), and each kind listed then also gets its
    // root arguments: constants, the first words of root buffers, the first slots of its tables
    // with what the GPU holds of the title textures there (`root_args_summary`)
    static AFTER: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    let after = *AFTER.get_or_init(|| std::env::var("UCL_TRACE_AFTER_S").ok().and_then(|v| v.trim().parse().ok()));
    if after.is_some_and(|s| crate::log::uptime() < s) {
        return;
    }
    {
        let mut g = SEEN.lock().unwrap();
        let key = (vs, ps, desc(rt), indirect);
        if g.len() >= 160 || g.contains(&key) {
            return;
        }
        g.push(key);
    }
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    let mut tex = Vec::new();
    if let (Some(layout), Some(u)) = (layout, crate::gpu::uma::get()) {
        for p in layout.params.iter() {
            if let Param::Table { at } = *p {
                let t = word(at as usize) as usize;
                for k in 0..4usize {
                    if let Some(r) = super::super::console_heap::resource_at(u.base() + t + 32 * k) {
                        tex.push(format!("{:?}{}", desc(r), super::super::title_textures::address(r).map_or(String::new(), |a| format!(" at {a:#x}"))));
                    }
                }
            }
            if tex.len() >= 4 {
                break;
            }
        }
    }
    crate::xlog_info!(
        "frame trace: draws vs {vs:016x} ps {ps:016x} into {:?}{}{} – textures {}; {}",
        desc(rt),
        if super::super::present::is_presented(rt) { " (presented)" } else { "" },
        if indirect { " (ExecuteIndirect)" } else { "" },
        tex.join(", "),
        super::super::list_x::state_summary(this)
    );
    if after.is_some() {
        crate::xlog_info!("frame trace: … its root arguments: {}", root_args_summary(this, 8));
        // and, once, what the view heaps hold at that point of the run
        static CENSUS: std::sync::Once = std::sync::Once::new();
        CENSUS.call_once(super::super::console_heap::census);
    }
}

/// `UCL_TRACE_FORMATS=26,29` (DXGI format numbers): the render target formats the frame trace
/// keeps to – the kinds of draws it lists, and the pipelines whose state it logs. Empty: all.
pub(in crate::hle::d3d12x) fn trace_formats() -> &'static [i32] {
    static FORMATS: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();
    FORMATS.get_or_init(|| std::env::var("UCL_TRACE_FORMATS").unwrap_or_default().split(',').filter_map(|f| f.trim().parse().ok()).collect())
}

/// `UCL_TRACE_DSV_FORMATS=53,55` (DXGI format numbers): depth buffer formats the frame trace
/// also keeps to – draws whose bound depth buffer has one of them as its PC format (53: a D16
/// buffer), and pipelines whose DSV format is one of them (55). Empty: none.
pub(in crate::hle::d3d12x) fn trace_dsv_formats() -> &'static [i32] {
    static FORMATS: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();
    FORMATS.get_or_init(|| std::env::var("UCL_TRACE_DSV_FORMATS").unwrap_or_default().split(',').filter_map(|f| f.trim().parse().ok()).collect())
}

/// `UCL_TRACE_SHADERS=hash,…` (dump hashes, hex): the draws traced with their root arguments
/// are those whose vertex or pixel shader is listed – into any target, at any time (the first
/// 24); without it, draws into a presented target (or any – `UCL_TRACE_UI_ANY`) after 300
/// presents.
fn traced_shaders() -> &'static [u64] {
    static S: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    S.get_or_init(|| std::env::var("UCL_TRACE_SHADERS").unwrap_or_default().split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect())
}

/// `UCL_TRACE_FRAME` with a watched target (`present::watch_rt`): draws whose descriptor
/// tables name it – that object, or another at its title address (the first 16). An
/// ExecuteIndirect draw (`indirect`) has no arguments UCL reads: no line of them.
unsafe fn trace_reads_of_watched(this: *mut c_void, pso: usize, indirect: bool) {
    let Some(w) = super::super::present::watched_rt() else { return };
    let w_addr = super::super::real::title_address(w).or_else(|| super::super::title_textures::address(w));
    let Some(u) = crate::gpu::uma::get() else { return };
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let Some(layout) = layout else { return };
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    for p in layout.params.iter() {
        let Param::Table { at } = *p else { continue };
        let t = word(at as usize) as usize;
        for k in 0..16usize {
            let Some(r) = super::super::console_heap::resource_at(u.base() + t + 32 * k) else { continue };
            let addr = super::super::real::title_address(r).or_else(|| super::super::title_textures::address(r));
            if super::super::present::is_watched(r) || (addr.is_some() && addr == w_addr) {
                let rt = super::super::present::rt0_resource(this as usize).unwrap_or(0);
                // each (source, target, shaders) once
                static SEEN: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
                {
                    let mut g = SEEN.lock().unwrap();
                    if g.len() >= 32 || g.contains(&(r, rt, pso)) {
                        return;
                    }
                    g.push((r, rt, pso));
                }
                if !super::super::present::is_presented(rt) {
                    super::super::present::follow(rt);
                }
                if let Some(dsv) = super::super::list_x::bound_dsv(this) {
                    super::super::list_x::watch_dsv(dsv);
                }
                let d = |r: usize| ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| { let d = x.GetDesc(); (d.Width, d.Height, d.Format.0, d.Flags.0) });
                crate::xlog_info!(
                    "frame trace: a draw (shaders {:x?}, {}) reads a watched target {r:#x} {:?} at {addr:x?} (slot {k}), drawing into {rt:#x} {:?}{} – {}",
                    super::super::real::pso_shaders(pso),
                    super::super::list_x::state_summary(this),
                    d(r),
                    d(rt),
                    if super::super::present::is_presented(rt) { " (presented)" } else { "" },
                    root_args_summary(this, 32)
                );
                if indirect {
                    return;
                }
                let args = DRAW_ARGS.with(|d| d.get());
                crate::xlog_info!(
                    "frame trace: … that draw: {args:?} (indexed, count, instances, first, base vertex); input layout [{}]; {}",
                    super::super::real::pso_layout(pso).unwrap_or_default(),
                    super::super::list_x::geometry_summary(this, args)
                );
                return;
            }
        }
    }
}

/// `UCL_TRACE_FRAME`: render targets a draw into the watched target samples (a UI library's
/// layers) are dumped with it (`present::follow`).
unsafe fn follow_layer_sources(this: *mut c_void) {
    let (Some(w), Some(rt)) = (super::super::present::watched_rt(), super::super::present::rt0_resource(this as usize)) else { return };
    if rt != w {
        return;
    }
    let Some(u) = crate::gpu::uma::get() else { return };
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let Some(layout) = layout else { return };
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    for p in layout.params.iter() {
        let Param::Table { at } = *p else { continue };
        let t = word(at as usize) as usize;
        for k in 0..4usize {
            let Some(r) = super::super::console_heap::resource_at(u.base() + t + 32 * k) else { continue };
            let layer = ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).is_some_and(|x| {
                let d = x.GetDesc();
                d.Flags.0 & 1 != 0 && d.Width >= 64 && d.Height >= 32 && d.SampleDesc.Count == 1
            });
            if layer && r != w {
                super::super::present::follow(r);
            }
        }
    }
}

/// `original`: the pipeline the title bound; `pso`: what it resolved to. `indirect`: an
/// ExecuteIndirect draw, whose arguments are in GPU memory (`DRAW_ARGS` holds the last direct
/// draw's).
pub(super) unsafe fn trace_ui_draw(this: *mut c_void, original: usize, pso: usize, indirect: bool) {
    trace_draw_kinds(this, pso, indirect);
    trace_reads_of_watched(this, pso, indirect);
    follow_layer_sources(this);
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    // `UCL_TRACE_MANY=n`: n draws instead of 24 (a whole frame of a UI)
    static CAP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("UCL_TRACE_MANY").ok().and_then(|v| v.parse().ok()).unwrap_or(24));
    if N.load(std::sync::atomic::Ordering::Relaxed) >= cap {
        return;
    }
    let Some(rt) = super::super::present::rt0_resource(this as usize) else { return };
    let wanted = traced_shaders();
    if wanted.is_empty() {
        // draws into a presented target, or – `UCL_TRACE_UI_ANY` – into any target
        if super::super::present::activity().0 < 300 || (!super::super::present::is_presented(rt) && std::env::var_os("UCL_TRACE_UI_ANY").is_none()) {
            return;
        }
    } else if !super::super::real::pso_shaders(pso).is_some_and(|(v, p)| wanted.contains(&v) || wanted.contains(&p)) {
        return;
    } else {
        super::super::present::watch_rt(rt);
    }
    N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let sh = super::super::real::pso_shaders(pso).map(|(v, p)| format!("vs {v:016x} ps {p:016x}"));
    crate::xlog_info!("frame trace: UI draw (pipeline {original:#x}, {}{}): {}", sh.unwrap_or_default(), if indirect { ", ExecuteIndirect" } else { "" }, root_args_summary(this, 16));
    if !wanted.is_empty() && !indirect {
        // the picked shaders' geometry too (vertices dumped at the next present)
        let args = DRAW_ARGS.with(|d| d.get());
        crate::xlog_info!(
            "frame trace: … that draw: {args:?} (indexed, count, instances, first, base vertex); input layout [{}]; {}",
            super::super::real::pso_layout(pso).unwrap_or_default(),
            super::super::list_x::geometry_summary(this, args)
        );
    }
}

/// A draw's root arguments for the frame trace: constants, root buffers (their first words, as
/// the CPU sees them), the first slots of descriptor tables (the PC resources they name).
unsafe fn root_args_summary(this: *mut c_void, buffer_words: usize) -> String {
    let Some(u) = crate::gpu::uma::get() else { return String::new() };
    let (layout, args) = with(this, |s| (s.layout_gfx.clone(), s.args_gfx.clone()));
    let Some(layout) = layout else { return String::new() };
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    // `UCL_TRACE_SLOTS=n`: the first n slots of each table instead of 4, with all eight words
    // of their image descriptors (a view's levels and its smallest level of detail are in the
    // later ones)
    static SLOTS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let more = *SLOTS.get_or_init(|| std::env::var("UCL_TRACE_SLOTS").ok().and_then(|v| v.trim().parse().ok()));
    let (slots, words) = (more.unwrap_or(4).clamp(1, 64), if more.is_some() { 8 } else { 4 });
    let mut what = Vec::new();
    for (i, p) in layout.params.iter().enumerate() {
        match *p {
            Param::Constants { at, count } => what.push(format!("p{i} constants {:x?}", (0..count.min(8) as usize).map(|k| word(at as usize + 4 * k)).collect::<Vec<_>>())),
            Param::Descriptor { at } => {
                let va = (word(at as usize) as u64 | (word(at as usize + 4) as u64) << 32) as usize;
                let w: Vec<u32> = if va != 0 && crate::gpu::shader::readable(va, 4 * buffer_words) { (0..buffer_words).map(|k| ((va + 4 * k) as *const u32).read_unaligned()).collect() } else { Vec::new() };
                what.push(format!("p{i} buffer {va:#x} {w:x?}"));
            }
            Param::Table { at } => {
                let t = word(at as usize) as usize;
                let slots: Vec<String> = (0..slots)
                    .map(|k| {
                        let at = u.base() + t + 32 * k;
                        let w = super::super::console_heap::words_at((t + 32 * k) as u32);
                        // with `UCL_TRACE_SLOTS`: the image the T# describes (format, width,
                        // height, first and last level of the view, levels of the texture, smallest
                        // level of detail), the slot's own index in the shared heap, and the
                        // resource the T#'s index names there – a T# the title copied as memory
                        // carries its source slot's index, and samples whatever that slot holds now
                        let image = w.filter(|_| more.is_some()).and_then(|w| crate::gpu::desc::image(&w)).map_or(String::new(), |t| {
                            let own = super::super::console_heap::slot(at as u64).map(|s| s.index);
                            let named = super::super::console_heap::named_by_index(w.map_or(0, |w| w[0]));
                            let nd = (named != 0 && named != super::super::console_heap::GONE).then(|| ID3D12Resource::from_raw_borrowed(&(named as *mut c_void)).map(|x| x.GetDesc())).flatten();
                            if nd.is_some() && super::super::title_textures::address(named).is_some() {
                                super::super::title_textures::probe_gpu_content(named);
                            }
                            format!(
                                " image {:?}, own index {own:?}, its index names {named:#x} {:?} title {:?}",
                                (t.format, t.width, t.height, t.base_level, t.last_level, t.max_mip, t.min_lod),
                                nd.map(|d| (d.Width, d.Height, d.Format.0, d.MipLevels)),
                                super::super::title_textures::address(named).map(|a| format!("{a:#x}"))
                            )
                        });
                        match super::super::console_heap::resource_at(at) {
                            Some(r) => {
                                if super::super::title_textures::address(r).is_some() {
                                    super::super::title_textures::probe_gpu_content(r);
                                }
                                let d = ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| x.GetDesc());
                                format!("[{k}] {r:#x} {:?} title {:?} T# {:x?}{image}", d.map(|d| (d.Dimension.0, d.Width, d.Height, d.Format.0)), super::super::title_textures::address(r).map(|a| format!("{a:#x}")), w.map(|w| w[..words].to_vec()))
                            }
                            None => format!("[{k}] - T# {:x?}{image}", w.map(|w| w[..words].to_vec())),
                        }
                    })
                    .collect();
                what.push(format!("p{i} table {t:#x}: {}", slots.join(", ")));
            }
        }
    }
    what.join("; ")
}
