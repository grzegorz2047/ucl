use super::*;

/// A console resource description: 2D, `w`x`h`, one slice and mip, `samples`, `flags`.
fn desc(dim: u32, w: u64, h: u32, format: u32, samples: u32, flags: u32) -> [u8; 0x38] {
    let mut x = [0u8; 0x38];
    x[0..4].copy_from_slice(&dim.to_le_bytes());
    x[0x10..0x18].copy_from_slice(&w.to_le_bytes());
    x[0x18..0x1C].copy_from_slice(&h.to_le_bytes());
    x[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
    x[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
    x[0x20..0x24].copy_from_slice(&format.to_le_bytes());
    x[0x24..0x28].copy_from_slice(&samples.to_le_bytes());
    x[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
    x
}

fn cell_of(res: usize) -> Option<Arc<Cell>> {
    OBJECTS.get(res).map(|o| o.cell)
}

#[test]
fn the_switch_reads_0_and_1() {
    assert!(!on(Some("0"), true));
    assert!(on(Some("1"), false));
    assert!(on(Some(" 1\n"), false), "trimmed");
    assert!(on(Some("yes"), true) && !on(Some("yes"), false), "anything else: the default");
    assert!(on(None, true) && !on(None, false));
}

#[test]
fn only_depth_buffers_that_allow_unordered_access_are_kept() {
    let base = 0x7A00_0000_0000usize;
    // console D24S8 (45), D16S8 (118), D32 (40), D16 (55), D32S8 (20) with flags 6
    for (k, f) in [45u32, 118, 40, 55, 20].into_iter().enumerate() {
        let res = base + k * 0x100;
        assert!(register(res, &desc(3, 64, 32, f, 1, 6), Some(res), 0x10), "format {f}");
        assert_eq!(cell_of(res).unwrap().key.format, [44, 44, 39, 53, 19][k]);
        forget(res);
        assert!(cell_of(res).is_none());
    }
    let refused = [
        ("depth only", desc(3, 64, 32, 45, 1, 2)),
        ("unordered access only", desc(3, 64, 32, 41, 1, 4)),
        ("4 samples", desc(3, 64, 32, 45, 4, 6)),
        ("a 3D texture", desc(4, 64, 32, 45, 1, 6)),
        ("a colour format", desc(3, 64, 32, 28, 1, 6)),
    ];
    for (k, (what, x)) in refused.iter().enumerate() {
        let res = base + 0x1_0000 + k * 0x100;
        assert!(!register(res, x, None, 0x10), "{what}");
        assert!(cell_of(res).is_none(), "{what}");
    }
}

#[test]
fn depth_buffers_at_one_title_address_share_a_cell_until_the_last_is_released() {
    let (a, b, c, at) = (0x7B00_0000_1000usize, 0x7B00_0000_2000usize, 0x7B00_0000_3000usize, 0x2_0000_0000usize);
    let x = desc(3, 2560, 1440, 45, 1, 6);
    assert!(register(a, &x, Some(at), 0x10));
    assert!(register(b, &x, Some(at), 0));
    let (ca, cb) = (cell_of(a).unwrap(), cell_of(b).unwrap());
    assert!(Arc::ptr_eq(&ca, &cb), "one address, one shape: one Cell");
    assert_eq!(ca.inner.lock().unwrap().members, 2);
    assert_eq!((OBJECTS.get(a).unwrap().state, OBJECTS.get(b).unwrap().state), (0x10, 0), "each object keeps its own state");
    // another shape at the address, and memory of its own: Cells of their own
    assert!(register(c, &desc(3, 1280, 720, 45, 1, 6), Some(at), 0x10));
    assert!(!Arc::ptr_eq(&ca, &cell_of(c).unwrap()));
    let own = 0x7B00_0000_4000usize;
    assert!(register(own, &x, None, 0x10));
    let co = cell_of(own).unwrap();
    assert!(!co.key.placed && co.key.at == own && !Arc::ptr_eq(&ca, &co));

    let in_cells = |k: &Key| CELLS.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(k));
    forget(a);
    assert!(in_cells(&ca.key) && ca.inner.lock().unwrap().members == 1, "b still holds it");
    forget(b);
    assert!(!in_cells(&ca.key), "the last release takes the Cell");
    // a second registration of one address without a release gives the first one's membership back
    assert!(register(own, &x, None, 0x10));
    assert_eq!(cell_of(own).unwrap().inner.lock().unwrap().members, 1);
    forget(own);
    forget(c);
    assert!(!in_cells(&co.key) && cell_of(c).is_none());
}

/// The library's tests run with the switch as the process has it (by default as DEFAULT_ON).
#[test]
fn the_switch_decides_whether_a_buffer_is_kept_and_its_uavs_redirected() {
    let res = 0x7B20_0000_1000usize;
    note_created(res as *mut c_void, &desc(3, 64, 64, 45, 1, 6), Some(0x2_2000_0000), 0x10);
    assert_eq!(kept(res), enabled(), "registered only with the switch on");
    let rd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R24G8_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    // (no device: with the switch on the twin cannot be made, it is never a twin here)
    let why = match unsafe { resolve_uav(std::ptr::null_mut(), res as *mut c_void, Some(&rd), Some(&uav2d(DXGI_FORMAT_X24_TYPELESS_G8_UINT, 1))) } {
        Resolve::Null(why) => Some(why),
        Resolve::Twin(..) | Resolve::NotOurs => None,
    };
    if enabled() {
        assert_eq!(why, Some("the twin could not be made"));
    } else {
        assert_eq!(why, Some("UCL_DEPTH_UAV_TWIN is off"), "off: a null view, as before the twins");
    }
    forget(res);
    assert!(!kept(res));
}

#[test]
fn the_state_a_buffer_was_made_in_is_that_of_the_titles_object() {
    let (view, title, at) = (0x7B10_0000_1000usize, 0x7B10_0000_2000usize, 0x2_1000_0000usize);
    let x = desc(3, 2560, 1440, 45, 1, 6);
    // the object of a view by address comes first and is made in COMMON: not the buffer's state
    assert!(by_address(|| register(view, &x, Some(at), 0)));
    assert_eq!(made_in(view), Some((None, Some(at))));
    assert!(!BY_ADDRESS.with(std::cell::Cell::get), "the mark ends with the call");
    assert!(register(title, &x, Some(at), 0x10));
    assert_eq!(made_in(view), Some((Some(0x10), Some(at))), "the title's object gives it");
    // a later object, or one made by address again, does not change it
    assert!(by_address(|| register(view, &x, Some(at), 0)));
    assert_eq!(made_in(title), Some((Some(0x10), Some(at))));
    forget(view);
    forget(title);
    assert!(cell_of(title).is_none());
}

#[test]
fn a_copied_dsv_names_what_its_source_names() {
    let (res, inc) = (0x7C00_0000_1000usize, 0x20u64);
    let (heap, other) = (0x5_0000_0000u64, 0x6_0000_0000u64);
    assert!(register(res, &desc(3, 64, 64, 45, 1, 6), None, 0x10));
    note_dsv(heap as usize, res, 2);
    assert!(DSVS.get(heap as usize).is_some_and(|d| d.res == res && d.flags == 2));
    // a DSV of a resource that is not kept: not known (and an older entry there goes)
    note_dsv(heap as usize + 0x20, 0x7C00_0000_9000, 0);
    assert!(DSVS.get(heap as usize + 0x20).is_none());

    // two descriptors from `heap`: the first names `res`, the second nothing
    note_dsv(other as usize + 0x20, res, 0);
    copy_dsvs(2, other, heap, inc);
    assert!(DSVS.get(other as usize).is_some_and(|d| d.res == res && d.flags == 2 && d.cell.upgrade().is_some()));
    assert!(DSVS.get(other as usize + 0x20).is_none(), "a copy from an unknown handle forgets the destination");

    // ranges are cut where either side ends
    assert_eq!(pieces(&[(0x100, 3)], &[(0x500, 1), (0x900, 2)], inc), vec![(0x100, 0x500, 1), (0x120, 0x900, 2)]);
    assert_eq!(pieces(&[(0x100, 1), (0x300, 2)], &[(0x500, 2)], inc), vec![(0x100, 0x500, 1), (0x300, 0x520, 1)]);
    assert_eq!(pieces(&[(0x100, 0), (0x300, 1)], &[(0x500, 1)], inc), vec![(0x300, 0x500, 1)]);

    forget(res);
    assert!(DSVS.get(other as usize).is_some_and(|d| d.cell.upgrade().is_none()), "a DSV of a buffer that went names no Cell");
    forget_dsv(heap as usize);
    forget_dsv(other as usize);
}

fn uav2d(format: DXGI_FORMAT, plane: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: plane } },
    }
}

fn uav2d_array(format: DXGI_FORMAT, mip: u32, first: u32, n: u32, plane: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: first, ArraySize: n, PlaneSlice: plane } },
    }
}

#[test]
fn a_view_names_the_stencil_plane_by_format_or_plane_slice() {
    // X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, the R8 formats, the console's X16_TYPELESS_G8_UINT
    for f in [22, 47, 60, 61, 62, 63, 64, 120] {
        assert!(stencil_view(Some(&uav2d(DXGI_FORMAT(f), 0))), "format {f}");
    }
    assert!(stencil_view(Some(&uav2d(DXGI_FORMAT_R32_UINT, 1))), "plane slice 1");
    assert!(stencil_view(Some(&uav2d_array(DXGI_FORMAT_UNKNOWN, 0, 0, 2, 1))), "plane slice 1 of an array view");
    // R24_UNORM_X8_TYPELESS, R32_FLOAT, R16_UNORM, R32_UINT, R32_FLOAT_X8X24_TYPELESS on plane 0; no view
    for f in [46, 41, 56, 42, 21] {
        assert!(!stencil_view(Some(&uav2d(DXGI_FORMAT(f), 0))), "format {f}");
    }
    assert!(!stencil_view(None));
}

#[test]
fn the_twins_view_keeps_the_slices_and_the_r8_class_asked_for() {
    let v = twin_view(Some(&uav2d_array(DXGI_FORMAT_X24_TYPELESS_G8_UINT, 1, 2, 3, 1)), 6);
    assert_eq!((v.Format, v.ViewDimension), (DXGI_FORMAT_R8_UINT, D3D12_UAV_DIMENSION_TEXTURE2DARRAY));
    let a = unsafe { v.Anonymous.Texture2DArray };
    assert_eq!((a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice), (1, 2, 3, 0));
    let v = twin_view(Some(&uav2d(DXGI_FORMAT(120), 1)), 1);
    assert_eq!((v.Format, v.ViewDimension, unsafe { v.Anonymous.Texture2D.PlaneSlice }), (DXGI_FORMAT_R8_UINT, D3D12_UAV_DIMENSION_TEXTURE2D, 0));
    for f in [DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_SNORM, DXGI_FORMAT_R8_SINT, DXGI_FORMAT_R8_UINT] {
        assert_eq!(twin_view(Some(&uav2d(f, 0)), 1).Format, f, "{f:?}");
    }
    // no view: the whole buffer
    let v = twin_view(None, 4);
    assert_eq!((v.Format, v.ViewDimension, unsafe { v.Anonymous.Texture2DArray.ArraySize }), (DXGI_FORMAT_R8_UINT, D3D12_UAV_DIMENSION_TEXTURE2DARRAY, 4));
    let v = twin_view(None, 1);
    assert_eq!((v.Format, v.ViewDimension, unsafe { v.Anonymous.Texture2D.PlaneSlice }), (DXGI_FORMAT_R8_UINT, D3D12_UAV_DIMENSION_TEXTURE2D, 0));
}

#[test]
fn a_depth_view_is_a_view_of_a_twin_of_the_planes_size() {
    assert_eq!(
        [
            twin_format(39, 40, 0),
            twin_format(19, 20, 0),
            twin_format(53, 55, 0),
            twin_format(44, 118, 0),
            twin_format(44, 45, 0),
            twin_format(44, 45, 1),
            twin_format(19, 20, 1),
        ],
        [
            DXGI_FORMAT_R32_TYPELESS,
            DXGI_FORMAT_R32_TYPELESS,
            DXGI_FORMAT_R16_TYPELESS,
            DXGI_FORMAT_R16_TYPELESS,
            DXGI_FORMAT_R32_TYPELESS,
            DXGI_FORMAT_R8_TYPELESS,
            DXGI_FORMAT_R8_TYPELESS,
        ],
        "D32, D32S8, D16, console D16S8 (R16), D24S8 (R32) depth; stencil"
    );
    // an R32 twin: the depth as a float unless the title asked for another R32 class
    for (asked, got) in [
        (DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT),
        (DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT),
        (DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT),
        (DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_R32_FLOAT),
        (DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_R32_FLOAT),
        (DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_UINT),
    ] {
        assert_eq!(depth_twin_view(Some(&uav2d(asked, 0)), 1, false).Format, got, "{asked:?}");
    }
    // an R16 one: UNORM unless another R16 class was asked for
    for (asked, got) in [
        (DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16_UNORM),
        (DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_UNORM),
        (DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM),
        (DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16_UNORM),
        (DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16_UINT),
    ] {
        assert_eq!(depth_twin_view(Some(&uav2d(asked, 0)), 1, true).Format, got, "{asked:?}");
    }
    let v = depth_twin_view(Some(&uav2d_array(DXGI_FORMAT_R32_FLOAT, 1, 2, 3, 0)), 6, false);
    let a = unsafe { v.Anonymous.Texture2DArray };
    assert_eq!((v.ViewDimension, a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice), (D3D12_UAV_DIMENSION_TEXTURE2DARRAY, 1, 2, 3, 0));
    // no view: the whole buffer
    let v = depth_twin_view(None, 4, true);
    assert_eq!((v.Format, v.ViewDimension, unsafe { v.Anonymous.Texture2DArray.ArraySize }), (DXGI_FORMAT_R16_UNORM, D3D12_UAV_DIMENSION_TEXTURE2DARRAY, 4));
    // (the stencil twin's view is as it was)
    assert_eq!(twin_view(None, 1).Format, DXGI_FORMAT_R8_UINT);
}

/// The library's tests run with the switch as the process has it (by default as DEFAULT_ON).
#[test]
fn a_depth_uav_of_any_kept_depth_buffer_asks_for_a_twin() {
    let rd = |format| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    let base = 0x7B30_0000_1000usize;
    // console D32, D16, D32S8, D24S8, D16S8; all ask for a depth twin (no device here -> cannot be made)
    for (k, (console, pc, view, on)) in [
        (40u32, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT, "the twin could not be made"),
        (55, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM, "the twin could not be made"),
        (20, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, "the twin could not be made"),
        (45, DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R24_UNORM_X8_TYPELESS, "the twin could not be made"),
        (118, DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT(119), "the twin could not be made"),
    ]
    .into_iter()
    .enumerate()
    {
        let res = base + k * 0x100;
        note_created(res as *mut c_void, &desc(3, 64, 64, console, 1, 6), None, 0x10);
        // (no device: with the switch on a twin is asked for and cannot be made)
        let why = match unsafe { resolve_uav(std::ptr::null_mut(), res as *mut c_void, Some(&rd(pc)), Some(&uav2d(view, 0))) } {
            Resolve::Null(why) => Some(why),
            Resolve::Twin(..) | Resolve::NotOurs => None,
        };
        assert_eq!(why, Some(if enabled() { on } else { "UCL_DEPTH_UAV_TWIN is off" }), "console format {console}");
        forget(res);
    }
}

#[test]
fn the_resource_of_a_uav_clear_is_what_the_view_names() {
    let (twin, buffer, other) = (0x7D00_0000_1000usize, 0x7D00_0000_2000usize, 0x7D00_0000_3000usize);
    let twinned = [None, Some(twin)];
    assert_eq!(clear_choice(twinned, Some(twin)), Clear::Twin(twin), "the view names the twin");
    assert_eq!(clear_choice(twinned, Some(other)), Clear::AsIs, "a view of another resource");
    assert_eq!(clear_choice(twinned, None), Clear::NotDone, "a slot outside the shared heap: not known");
    // 0: a null view, or a copy of a slot outside the shared heap (which may hold the twin's
    // view); GONE: the null view of a destroyed resource
    assert_eq!(clear_choice(twinned, Some(0)), Clear::NotDone, "0: not known");
    assert_eq!(clear_choice(twinned, Some(super::super::console_heap::GONE)), Clear::NotDone, "GONE");
    // a buffer without a twin, whatever the slot
    for named in [None, Some(0), Some(buffer)] {
        assert_eq!(clear_choice([None, None], named), Clear::AsIs, "{named:?}");
    }

    // the lookup: a kept buffer with a stand-in twin (a COM object that only counts
    // references), one without a twin, and one UCL does not keep
    unsafe extern "system" fn add_ref(_this: *mut c_void) -> u32 {
        1
    }
    let vt: &'static [usize; 3] = Box::leak(Box::new([0, add_ref as usize, add_ref as usize]));
    let fake: &'static mut *const usize = Box::leak(Box::new(vt.as_ptr()));
    let fake = fake as *mut *const usize as *mut c_void;
    let untwinned = 0x7D00_0000_4000usize;
    assert!(register(buffer, &desc(3, 64, 64, 45, 1, 6), None, 0x10));
    assert!(register(untwinned, &desc(3, 32, 32, 45, 1, 6), None, 0x10));
    {
        let o = OBJECTS.get(buffer).unwrap();
        TWINS.fetch_add(1, Ordering::Relaxed);
        o.cell.inner.lock().unwrap().twins[1] = Some(Twin::eager(unsafe { ID3D12Resource::from_raw(fake) }, 0, None));
    }
    let t = fake as usize;
    let before = clears();
    assert_eq!(clear_target(buffer, Some(t)), Clear::Twin(t), "the slot names the twin");
    assert_eq!(clear_target(buffer, None), Clear::NotDone, "not known");
    assert_eq!(clear_target(buffer, Some(0)), Clear::NotDone, "0");
    assert_eq!(clear_target(buffer, Some(other)), Clear::AsIs, "a view of another resource");
    assert_eq!(clear_target(untwinned, None), Clear::AsIs, "a kept buffer without a twin");
    assert_eq!(clear_target(other, None), Clear::AsIs, "a buffer UCL does not keep");
    let after = clears();
    assert_eq!((after.0 - before.0, after.1 - before.1), (1, 2), "one clear on the twin, two not done");
    // (the last release takes the stand-in twin with the Cell)
    forget(buffer);
    forget(untwinned);
}

/// A stand-in for a twin: a COM object that only counts references.
fn stand_in() -> ID3D12Resource {
    unsafe extern "system" fn add_ref(_this: *mut c_void) -> u32 {
        1
    }
    let vt: &'static [usize; 3] = Box::leak(Box::new([0, add_ref as usize, add_ref as usize]));
    let fake: &'static mut *const usize = Box::leak(Box::new(vt.as_ptr()));
    unsafe { ID3D12Resource::from_raw(fake as *mut *const usize as *mut c_void) }
}

/// `res` (kept) gets the stand-in twin `t` for its depth plane.
fn plant_depth_twin(res: usize, t: &ID3D12Resource) {
    let o = OBJECTS.get(res).unwrap();
    TWINS.fetch_add(1, Ordering::Relaxed);
    o.cell.inner.lock().unwrap().twins[0] = Some(Twin::eager(t.clone(), 0, None));
}

fn tr(res: usize, sub: u32, before: u32, after: u32) -> [u32; 8] {
    [0, 0, res as u32, (res as u64 >> 32) as u32, sub, before, after, 0]
}

const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
const UA: u32 = UNORDERED_ACCESS;
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

/// (the copies of a plan: (object, subresource of the transition, subresources copied, twin))
fn copies(c: &[PlaneCopy]) -> Vec<(usize, u32, Vec<u32>, usize)> {
    c.iter().map(|c| (c.depth, c.sub, c.subs.clone(), c.twin.as_raw() as usize)).collect()
}

#[test]
fn the_titles_unordered_access_of_a_depth_buffer_is_parked_and_its_twin_copied_around_it() {
    let res = 0x7E00_0000_1000usize;
    // a console D32 with unordered access, made in DEPTH_WRITE, with a depth twin
    assert!(register(res, &desc(3, 64, 64, 40, 1, 6), None, DEPTH_WRITE));
    let t = stand_in();
    plant_depth_twin(res, &t);
    let tw = t.as_raw() as usize;
    assert_eq!(depth_twin_of(res), Some(tw));
    let id = cell_of(res).unwrap().id;
    let asked = std::cell::Cell::new(0);
    let mut twin = |_r: usize, o: &Object| {
        asked.set(asked.get() + 1);
        twin_if_made(o)
    };
    let mut in_step = Vec::new();
    let mut plan = |b: [u32; 8], direct: bool, in_step: &mut Vec<u64>| {
        let mut v = vec![b];
        let p = plan_with(&mut v, direct, in_step, &mut twin);
        (v, copies(&p.to_plane), copies(&p.to_twin))
    };
    let one = |sub: u32| vec![(res, sub, vec![0], tw)];

    // into UNORDERED_ACCESS: the buffer goes to PARK, its plane is copied into the twin after
    // the barriers; the two are in step
    assert_eq!(plan(tr(res, ALL, DEPTH_WRITE, UA), true, &mut in_step), (vec![tr(res, ALL, DEPTH_WRITE, PARK)], vec![], one(ALL)));
    assert_eq!(in_step, [id]);
    // out of it into DEPTH_READ: the twin is copied into the plane first, the transition goes
    // on from COPY_DEST; still in step (nothing writes the plane in DEPTH_READ)
    assert_eq!(plan(tr(res, ALL, UA, DEPTH_READ), true, &mut in_step), (vec![tr(res, ALL, COPY_DEST, DEPTH_READ)], one(ALL), vec![]));
    assert_eq!(in_step, [id]);
    // into it again from DEPTH_READ: the twin holds the plane, no copy
    let (_, _, skipped) = plane_copies();
    assert_eq!(plan(tr(res, ALL, DEPTH_READ, UA), true, &mut in_step), (vec![tr(res, ALL, DEPTH_READ, PARK)], vec![], vec![]));
    assert!(plane_copies().2 > skipped, "counted as not needed");
    // out into DEPTH_WRITE: copied back; the plane is drawn into from then on
    assert_eq!(plan(tr(res, ALL, UA, DEPTH_WRITE), true, &mut in_step), (vec![tr(res, ALL, COPY_DEST, DEPTH_WRITE)], one(ALL), vec![]));
    assert!(in_step.is_empty());
    // so into it again is a copy again
    assert_eq!(plan(tr(res, ALL, DEPTH_WRITE, UA), true, &mut in_step), (vec![tr(res, ALL, DEPTH_WRITE, PARK)], vec![], one(ALL)));
    // a split transition out: its beginning goes, its end is done whole, with the copy
    let mut begin = tr(res, ALL, UA, DEPTH_WRITE);
    begin[1] = BEGIN_ONLY;
    assert_eq!(plan(begin, true, &mut in_step), (vec![], vec![], vec![]));
    let mut end = tr(res, ALL, UA, DEPTH_WRITE);
    end[1] = END_ONLY;
    assert_eq!(plan(end, true, &mut in_step), (vec![tr(res, ALL, COPY_DEST, DEPTH_WRITE)], one(ALL), vec![]));
    // a transition that leaves nothing to do (COPY_SOURCE is PARK) still copies
    assert_eq!(plan(tr(res, ALL, PARK, UA), true, &mut in_step).2, one(ALL));
    assert_eq!(plan(tr(res, ALL, UA, PARK), true, &mut in_step), (vec![tr(res, ALL, COPY_DEST, PARK)], one(ALL), vec![]));
    // on a compute list: parked, nothing copied – and a twin whose way in was not copied is
    // not copied back on the next DIRECT list either (it does not hold the plane)
    let before = asked.get();
    assert_eq!(plan(tr(res, ALL, DEPTH_READ, UA), false, &mut Vec::new()), (vec![tr(res, ALL, DEPTH_READ, PARK)], vec![], vec![]));
    assert_eq!(plan(tr(res, ALL, UA, DEPTH_READ), true, &mut Vec::new()), (vec![tr(res, ALL, PARK, DEPTH_READ)], vec![], vec![]));
    assert_eq!(asked.get(), before, "no twin asked for on a compute list or on the way out");
    // other transitions go as they came
    assert_eq!(plan(tr(res, ALL, DEPTH_READ, DEPTH_WRITE), true, &mut in_step), (vec![tr(res, ALL, DEPTH_READ, DEPTH_WRITE)], vec![], vec![]));
    forget(res);
}

#[test]
fn only_depth_plane_subresources_are_copied_and_other_buffers_go_as_they_came() {
    let (res, d24, in_ua, unknown) = (0x7E10_0000_1000usize, 0x7E10_0000_2000usize, 0x7E10_0000_3000usize, 0x7E10_0000_4000usize);
    // a console D32S8 of 2 mips: depth plane subresources 0 and 1, stencil 2 and 3
    let mut x = desc(3, 64, 64, 20, 1, 6);
    x[0x1E..0x20].copy_from_slice(&2u16.to_le_bytes());
    assert!(register(res, &x, None, DEPTH_WRITE));
    let t = stand_in();
    plant_depth_twin(res, &t);
    let tw = t.as_raw() as usize;
    let mut twin = |_r: usize, o: &Object| twin_if_made(o);
    let mut plan = |b: [u32; 8]| {
        let mut v = vec![b];
        let p = plan_with(&mut v, true, &mut Vec::new(), &mut twin);
        (v, copies(&p.to_twin))
    };
    assert_eq!(plan(tr(res, ALL, DEPTH_WRITE, UA)), (vec![tr(res, ALL, DEPTH_WRITE, PARK)], vec![(res, ALL, vec![0, 1], tw)]));
    assert_eq!(plan(tr(res, 1, DEPTH_WRITE, UA)), (vec![tr(res, 1, DEPTH_WRITE, PARK)], vec![(res, 1, vec![1], tw)]));
    assert_eq!(plan(tr(res, 2, DEPTH_WRITE, UA)), (vec![tr(res, 2, DEPTH_WRITE, PARK)], vec![]), "a stencil subresource: parked, not copied");

    // a D24S8 without a depth twin yet: parked, its depth plane not copied
    assert!(register(d24, &desc(3, 64, 64, 45, 1, 6), None, DEPTH_WRITE));
    assert_eq!(plan(tr(d24, ALL, DEPTH_WRITE, UA)), (vec![tr(d24, ALL, DEPTH_WRITE, PARK)], vec![]));
    // once a D24S8 (or console D16S8) has a depth twin + staging buffer, its depth plane copies both ways
    let (d24_twin, d24_through) = (stand_in(), stand_in());
    {
        let o = OBJECTS.get(d24).unwrap();
        TWINS.fetch_add(1, Ordering::Relaxed);
        o.cell.inner.lock().unwrap().twins[0] = Some(Twin::eager(d24_twin.clone(), 0, Some(d24_through.clone())));
    }
    let d24_tw = d24_twin.as_raw() as usize;
    let mut d24_in_step = Vec::new();
    let mut v_in = vec![tr(d24, ALL, DEPTH_WRITE, UA)];
    let p_in = plan_with(&mut v_in, true, &mut d24_in_step, &mut |_, o| twin_if_made(o));
    assert_eq!(v_in, vec![tr(d24, ALL, DEPTH_WRITE, PARK)]);
    assert_eq!(copies(&p_in.to_twin), vec![(d24, ALL, vec![0], d24_tw)]);
    assert!(p_in.to_twin[0].d24.as_ref().is_some_and(|s| !s.r16 && s.through.as_raw() == d24_through.as_raw()));
    // aliasing barrier invalidates `d24_in_step`
    let mut v_alias = vec![[1, 0, 0, 0, d24 as u32, (d24 as u64 >> 32) as u32, 0, 0]];
    let _ = plan_with(&mut v_alias, true, &mut d24_in_step, &mut |_, o| twin_if_made(o));
    assert!(d24_in_step.is_empty(), "aliasing barrier must invalidate in_step for the aliased depth buffer");
    let mut v_out = vec![tr(d24, ALL, UA, DEPTH_READ)];
    let p_out = plan_with(&mut v_out, true, &mut d24_in_step, &mut |_, o| twin_if_made(o));
    assert_eq!(v_out, vec![tr(d24, ALL, DEPTH_WRITE, DEPTH_READ)]);
    assert_eq!(copies(&p_out.to_plane), vec![(d24, ALL, vec![0], d24_tw)]);
    assert!(p_out.to_plane[0].d24.is_some());
    // an object made in UNORDERED_ACCESS, one UCL does not keep, a UAV barrier: as they came
    assert!(register(in_ua, &desc(3, 64, 64, 40, 1, 6), None, UA));
    let uav_barrier = [2, 0, res as u32, (res as u64 >> 32) as u32, 0, 0, 0, 0];
    for b in [tr(in_ua, ALL, UA, DEPTH_WRITE), tr(unknown, ALL, DEPTH_WRITE, UA), uav_barrier] {
        assert_eq!(plan(b), (vec![b], vec![]), "{b:x?}");
    }
    forget(res);
    forget(d24);
    forget(in_ua);
}

/// The stencil twin of a D24S8 (console D16S8) and of a D32S8: the plane is copied into it on
/// a DIRECT list's way into UNORDERED_ACCESS and back on the way out, only after such a way in
/// (not after one on a compute list, nor before the twin was made); the buffer is parked.
#[test]
fn a_stencil_twin_is_copied_around_unordered_access_after_a_copied_way_in() {
    let stencil = |c: &[StencilCopy]| c.iter().map(|c| (c.depth, c.subs.clone(), c.first, c.twin.as_raw() as usize)).collect::<Vec<_>>();
    for (k, console) in [118u32, 20].into_iter().enumerate() {
        let res = 0x7E30_0000_1000usize + k * 0x1000;
        assert!(register(res, &desc(3, 64, 64, console, 1, 6), None, DEPTH_WRITE));
        let plan = |b: [u32; 8], direct: bool| {
            let mut v = vec![b];
            let p = plan_with(&mut v, direct, &mut Vec::new(), &mut |_, _| None);
            (v, stencil(&p.stencil_to_twin), stencil(&p.stencil_to_plane))
        };
        // no twin yet: parked, nothing copied
        assert_eq!(plan(tr(res, ALL, DEPTH_WRITE, UA), true), (vec![tr(res, ALL, DEPTH_WRITE, PARK)], vec![], vec![]), "console {console}");
        let (t, through) = (stand_in(), stand_in());
        {
            let o = OBJECTS.get(res).unwrap();
            TWINS.fetch_add(1, Ordering::Relaxed);
            o.cell.inner.lock().unwrap().twins[1] = Some(Twin::eager(t.clone(), 0, Some(through)));
        }
        let tw = t.as_raw() as usize;
        // made since the way in: not copied back
        assert_eq!(plan(tr(res, ALL, UA, DEPTH_READ), true), (vec![tr(res, ALL, PARK, DEPTH_READ)], vec![], vec![]), "console {console}");
        // a DIRECT list's way in and out: copied both ways (the stencil plane is subresource 1)
        let one = vec![(res, vec![0], 1, tw)];
        assert_eq!(plan(tr(res, ALL, DEPTH_READ, UA), true).1, one, "console {console}");
        assert_eq!(plan(tr(res, ALL, UA, DEPTH_READ), true).2, one, "console {console}");
        // a compute list's way in: the twin is not copied back after it
        assert_eq!(plan(tr(res, ALL, DEPTH_READ, UA), false), (vec![tr(res, ALL, DEPTH_READ, PARK)], vec![], vec![]), "console {console}");
        assert_eq!(plan(tr(res, ALL, UA, DEPTH_READ), true).2, vec![], "console {console}");
        // the stencil subresource alone
        assert_eq!(plan(tr(res, 1, DEPTH_READ, UA), true).1, one, "console {console}");
        assert_eq!(plan(tr(res, 1, UA, DEPTH_READ), true).2, one, "console {console}");
        forget(res);
    }
}

/// The library's tests run with the switch as the process has it (by default as DEFAULT_ON).
#[test]
fn with_the_switch_off_the_titles_barriers_go_as_they_came() {
    let res = 0x7E20_0000_1000usize;
    note_created(res as *mut c_void, &desc(3, 64, 64, 40, 1, 6), None, DEPTH_WRITE);
    let mut b = vec![tr(res, ALL, DEPTH_WRITE, UA)];
    // (no device: no twin is made here)
    let p = plan_with(&mut b, true, &mut Vec::new(), &mut |_, _| None);
    if enabled() {
        assert_eq!(b, [tr(res, ALL, DEPTH_WRITE, PARK)], "on: parked");
    } else {
        assert_eq!(b, [tr(res, ALL, DEPTH_WRITE, UA)], "off: as it came");
    }
    assert!(p.to_plane.is_empty() && p.to_twin.is_empty());
    forget(res);
}

#[test]
fn the_values_of_a_twin_are_counted_by_row_pitch() {
    // 3x2 texels, rows 8 bytes apart: the padding (0xEE) is not counted
    let data = [0, 8, 8, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 7, 8, 0, 0xEE];
    let c = byte_counts(&data, 3, 2, 8);
    assert_eq!((c[0], c[7], c[8], c[0xEE]), (2, 1, 3, 0));
    let (top, distinct, zero) = most_frequent(&c);
    assert_eq!((top, distinct), (vec![(8, 3), (0, 2), (7, 1)], 3));
    assert!((zero - 100.0 * 2.0 / 6.0).abs() < 1e-9, "{zero}");
    // a buffer shorter than the rows it should hold: the rows that are there
    assert_eq!(byte_counts(&data[..10], 3, 2, 8).iter().sum::<u64>(), 3);
    // ten values once each and 200 three times: 200 first, then the smaller values, eight in all
    let mut c = [0u64; 256];
    (1..=10).for_each(|v| c[v] = 1);
    c[200] = 3;
    let (top, distinct, zero) = most_frequent(&c);
    assert_eq!((top, distinct, zero), (vec![(200, 3), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)], 11, 0.0));
    assert_eq!(most_frequent(&[0; 256]), (vec![], 0, 0.0), "nothing counted");
}

#[test]
fn lazy_backing_switch_defaults_on_and_respects_override() {
    assert!(on(None, true));
    assert!(on(Some("1"), true));
    assert!(!on(Some("0"), true));
    if std::env::var_os("UCL_DEPTH_UAV_LAZY_BACKING").is_none() {
        assert!(lazy_backing_enabled(), "lazy depth twin backing must default on");
    }
    let _g = TestLazyBackingGuard::set(false);
    assert!(!lazy_backing_enabled());
    let _g2 = TestLazyBackingGuard::set(true);
    assert!(lazy_backing_enabled());
}

#[test]
fn gpu_lazy_depth_twin_allocates_zero_vram_at_uav_and_backs_on_first_barrier() {
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no D3D12 device");
        return;
    };
    let _vram_lock = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lazy = TestLazyBackingGuard::set(true);
    let dev_raw = dev.as_raw();
    let dev_key = dev_raw as usize;

    let ds_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    let heap_props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut ds_res: Option<ID3D12Resource> = None;
    unsafe {
        dev.CreateCommittedResource(
            &heap_props,
            D3D12_HEAP_FLAG_NONE,
            &ds_desc,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
            &mut ds_res,
        )
        .expect("create depth resource");
    }
    let ds_res = ds_res.unwrap();
    let res_raw = ds_res.as_raw() as usize;
    let bytes_before = lazy_backing_bytes_for(dev_key);
    assert!(register(res_raw, &desc(3, 256, 256, 40, 1, 6), None, DEPTH_WRITE));

    let resolved = unsafe { resolve_uav(dev_raw, ds_res.as_raw(), Some(&ds_desc), Some(&uav2d(DXGI_FORMAT_R32_FLOAT, 0))) };
    let twin_raw = match resolved {
        Resolve::Twin(p, _) => p as usize,
        _ => panic!("expected Resolve::Twin for lazy depth twin"),
    };
    assert_ne!(twin_raw, 0);
    assert_eq!(
        lazy_backing_bytes_for(dev_key),
        bytes_before,
        "lazy twin must consume 0 physical VRAM at CreateUnorderedAccessView"
    );
    {
        let o = OBJECTS.get(res_raw).unwrap();
        let inner = o.cell.inner.lock().unwrap();
        let t = inner.twins[0].as_ref().expect("depth twin created");
        assert!(t.unbacked, "twin must start unbacked");
        assert!(t.backing.is_none(), "no backing heap yet");
    }

    let mut barriers = vec![tr(res_raw, ALL, DEPTH_WRITE, UA)];
    let plan = plan_barriers(&mut barriers, true, &mut Vec::new());
    assert_eq!(plan.to_twin.len(), 1, "first UAV entry must plan copy to twin");
    assert!(
        lazy_backing_bytes_for(dev_key) > bytes_before,
        "first UAV transition must map dedicated physical backing heap"
    );
    {
        let o = OBJECTS.get(res_raw).unwrap();
        let inner = o.cell.inner.lock().unwrap();
        let t = inner.twins[0].as_ref().expect("depth twin alive");
        assert!(!t.unbacked, "twin must be backed after first barrier");
        assert!(t.backing.is_some(), "dedicated heap must be held");
    }
    assert_eq!(twin_state(twin_raw), Some(D3D12_RESOURCE_STATE_UNORDERED_ACCESS), "backed twin must report UNORDERED_ACCESS");

    drop(plan);
    forget(res_raw);
    assert_eq!(
        lazy_backing_bytes_for(dev_key),
        bytes_before,
        "dropping lazy twin must decrement lazy_backing_bytes_for back to baseline"
    );
    assert_eq!(twin_state(twin_raw), None, "dropped twin must not remain in TWIN_RES");
}

#[test]
fn u16_counts_and_most_frequent_u16_decode_r16_twins() {
    // 4x2 R16 image with row pitch 16 (8 bytes padding per row):
    // row 0: [0, 17, 65535, 17]
    // row 1: [65535, 65535, 0, 42]
    let mut data = vec![0xAAu8; 32];
    let r0: [u16; 4] = [0, 17, 65535, 17];
    let r1: [u16; 4] = [65535, 65535, 0, 42];
    for (i, v) in r0.iter().enumerate() {
        data[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in r1.iter().enumerate() {
        data[16 + i * 2..16 + i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    let counts = u16_counts(&data, 4, 2, 16);
    let (top, distinct, zero_pct) = most_frequent_u16(&counts);
    assert_eq!(distinct, 4);
    assert_eq!(top, vec![(65535, 3), (0, 2), (17, 2), (42, 1)]);
    assert!((zero_pct - 25.0).abs() < 1e-6);
}

#[test]
fn values_all_zero_and_zero_clear_skip_switch() {
    assert!(values_all_zero(Some([0, 0, 0, 0])));
    assert!(!values_all_zero(None));
    // -0.0f32 has sign bit set (0x8000_0000); 1.0f32 is 0x3F80_0000 — neither is bit-zero.
    assert!(!values_all_zero(Some([(-0.0f32).to_bits(), 0, 0, 0])));
    assert!(!values_all_zero(Some([(1.0f32).to_bits(), 0, 0, 0])));
    assert!(!values_all_zero(Some([0, 0, 0, 1])));
    let _g = TestZeroClearSkipGuard::set(false);
    assert!(!zero_clear_skip_enabled());
    let _g2 = TestZeroClearSkipGuard::set(true);
    assert!(zero_clear_skip_enabled());
}

#[test]
fn gpu_lazy_depth_twin_skips_backing_on_zero_clear_and_backs_on_nonzero_clear() {
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no D3D12 device");
        return;
    };
    let _vram_lock = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lazy = TestLazyBackingGuard::set(true);
    let _skip = TestZeroClearSkipGuard::set(true);
    let dev_raw = dev.as_raw();
    let dev_key = dev_raw as usize;

    let ds_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    let heap_props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut ds_res: Option<ID3D12Resource> = None;
    unsafe {
        dev.CreateCommittedResource(
            &heap_props,
            D3D12_HEAP_FLAG_NONE,
            &ds_desc,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
            &mut ds_res,
        )
        .expect("create depth resource");
    }
    let ds_res = ds_res.unwrap();
    let res_raw = ds_res.as_raw() as usize;
    let bytes_before = lazy_backing_bytes_for(dev_key);
    let skipped_before = zero_clears_skipped();
    assert!(register(res_raw, &desc(3, 256, 256, 40, 1, 6), None, DEPTH_WRITE));

    let resolved = unsafe { resolve_uav(dev_raw, ds_res.as_raw(), Some(&ds_desc), Some(&uav2d(DXGI_FORMAT_R32_FLOAT, 0))) };
    let twin_raw = match resolved {
        Resolve::Twin(p, _) => p as usize,
        _ => panic!("expected Resolve::Twin for lazy depth twin"),
    };

    // 1. Bit-zero float/uint clear on unbacked lazy twin must skip backing and stay 0 B.
    assert!(matches!(
        clear_target_retained_with_values(res_raw, Some(twin_raw), Some([0, 0, 0, 0]), true),
        ClearRetained::SkippedZeroUnbacked
    ));
    assert_eq!(lazy_backing_bytes_for(dev_key), bytes_before, "bit-zero clear must leave lazy twin at 0 B");
    assert_eq!(zero_clears_skipped(), skipped_before + 1);
    assert!(OBJECTS.get(res_raw).unwrap().cell.inner.lock().unwrap().twins[0].as_ref().unwrap().unbacked);

    // 2. Non-zero clear (e.g. 1.0f depth clear) must back the twin immediately.
    let backed = clear_target_retained_with_values(res_raw, Some(twin_raw), Some([1.0f32.to_bits(), 0, 0, 0]), true);
    assert!(matches!(backed, ClearRetained::Twin(_)), "non-zero clear must back and return the twin");
    assert!(lazy_backing_bytes_for(dev_key) > bytes_before, "non-zero clear must allocate physical backing");
    assert!(!OBJECTS.get(res_raw).unwrap().cell.inner.lock().unwrap().twins[0].as_ref().unwrap().unbacked);
    drop(backed);

    // 3. Subsequent bit-zero clear on an ALREADY-backed twin must still return Twin (to overwrite non-zero texels).
    let clear_again = clear_target_retained_with_values(res_raw, Some(twin_raw), Some([0, 0, 0, 0]), true);
    assert!(matches!(clear_again, ClearRetained::Twin(_)), "already-backed twin must execute bit-zero clear");
    drop(clear_again);

    forget(res_raw);
    assert_eq!(lazy_backing_bytes_for(dev_key), bytes_before);
}
