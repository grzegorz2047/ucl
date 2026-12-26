#![cfg(feature = "t-d3d12x-misc")]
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

    let in_cells = |k: &Key| KEY_STATE.lock().unwrap().as_ref().is_some_and(|s| s.cells.contains_key(k));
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
        Resolve::Native(..) | Resolve::Twin(..) | Resolve::NotOurs => None,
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
            Resolve::Native(..) | Resolve::Twin(..) | Resolve::NotOurs => None,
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
fn stencil_only_compute_transition_preserves_pending_direct_depth_writeback() {
    let res = 0x7E10_0000_5100usize;
    assert!(register(res, &desc(3, 64, 64, 20, 1, 6), None, DEPTH_READ));
    plant_depth_twin(res, &stand_in());
    let record = |sub, before, after, direct| {
        let mut v = vec![tr(res, sub, before, after)];
        plan_with(&mut v, direct, &mut Vec::new(), &mut |_, o| twin_if_made(o))
    };
    // Independent subresources, recorded on different command lists.
    let srv = 0x40;
    assert_eq!(record(0, DEPTH_READ, UA, true).to_twin.len(), 1);
    assert!(record(1, srv, UA, false).to_twin.is_empty());
    let back = record(0, UA, DEPTH_WRITE, true);
    assert_eq!(back.to_plane.len(), 1);
    assert_eq!(back.to_plane[0].subs, [0]);
    // A compute transition of the depth plane itself still cancels writeback.
    assert!(record(0, srv, UA, false).to_twin.is_empty());
    assert!(record(0, UA, DEPTH_READ, true).to_plane.is_empty());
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

/// A buffer made in UNORDERED_ACCESS that leaves it: its twin was never filled, so nothing is copied
/// back, and the twin gets no memory for that. The next way in gives it its memory and the copy.
#[test]
fn gpu_lazy_depth_twin_gets_no_memory_on_a_way_out_without_a_copy() {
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

    let mut barriers = vec![tr(res_raw, ALL, UA, DEPTH_WRITE)];
    let plan = plan_barriers(&mut barriers, true, &mut Vec::new());
    assert!(plan.to_plane.is_empty(), "nothing was copied into the twin: nothing to copy back");
    assert_eq!(lazy_backing_bytes_for(dev_key), bytes_before, "a way out without a copy must not back the twin");
    drop(plan);

    let mut barriers = vec![tr(res_raw, ALL, DEPTH_WRITE, UA)];
    let plan = plan_barriers(&mut barriers, true, &mut Vec::new());
    assert_eq!(plan.to_twin.len(), 1, "the way in plans the copy into the twin");
    assert!(lazy_backing_bytes_for(dev_key) > bytes_before, "and gives the twin its memory");
    drop(plan);

    let mut barriers = vec![tr(res_raw, ALL, UA, DEPTH_WRITE)];
    let plan = plan_barriers(&mut barriers, true, &mut Vec::new());
    assert_eq!(plan.to_plane.len(), 1, "the way out after it copies back");
    drop(plan);
    forget(res_raw);
    assert_eq!(lazy_backing_bytes_for(dev_key), bytes_before);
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

#[test]
fn native_depth_uav_eligibility_enforces_switch_caps_formats_and_msaa() {
    // Pure predicate matrix: requires env=true AND uav_of_depth=true.
    assert!(native_depth_uav_eligible_with(3, 39, 1, 6, true, true), "2D R32_TYPELESS DS|UAV");
    assert!(native_depth_uav_eligible_with(3, 53, 1, 6, true, true), "2D R16_TYPELESS DS|UAV");
    assert!(native_depth_uav_eligible_with(2, 39, 1, 6, true, true), "1D R32_TYPELESS DS|UAV");
    assert!(native_depth_uav_eligible_with(2, 53, 0, 6, true, true), "1D R16_TYPELESS DS|UAV (samples=0)");
    assert!(native_depth_uav_eligible_with(3, 39, 1, 0xE, true, true), "DS|UAV|DENY_SHADER_RESOURCE");

    // Switch off or device capability false -> always rejected (twin fallback).
    assert!(!native_depth_uav_eligible_with(3, 39, 1, 6, false, true));
    assert!(!native_depth_uav_eligible_with(3, 39, 1, 6, true, false));
    assert!(!native_depth_uav_eligible_with(3, 53, 1, 6, false, true));
    assert!(!native_depth_uav_eligible_with(3, 53, 1, 6, true, false));

    // Dual-plane D32S8 (19) and D24S8 / widened D16S8 (44) must stay on twin fallback.
    assert!(!native_depth_uav_pc_format_eligible(19));
    assert!(!native_depth_uav_pc_format_eligible(44));
    assert!(!native_depth_uav_eligible_with(3, 19, 1, 6, true, true));
    assert!(!native_depth_uav_eligible_with(3, 44, 1, 6, true, true));
    // Typed depth formats (40/55) and colour formats (28/41) are not eligible PC resource formats.
    for fmt in [20u32, 28, 40, 41, 45, 55] {
        assert!(!native_depth_uav_eligible_with(3, fmt, 1, 6, true, true), "format {fmt}");
    }

    // MSAA, invalid dimensions, missing DS/UAV bits, and incompatible flags must be rejected.
    assert!(!native_depth_uav_eligible_with(3, 39, 2, 6, true, true), "2x MSAA");
    assert!(!native_depth_uav_eligible_with(3, 39, 4, 6, true, true), "4x MSAA");
    assert!(!native_depth_uav_eligible_with(3, 53, 8, 6, true, true), "8x MSAA");
    assert!(!native_depth_uav_eligible_with(1, 39, 1, 6, true, true), "buffer");
    assert!(!native_depth_uav_eligible_with(4, 39, 1, 6, true, true), "3D texture");
    assert!(!native_depth_uav_eligible_with(3, 39, 1, 2, true, true), "DS only");
    assert!(!native_depth_uav_eligible_with(3, 39, 1, 4, true, true), "UAV only");
    assert!(!native_depth_uav_eligible_with(3, 39, 1, 7, true, true), "RT|DS|UAV");
    assert!(!native_depth_uav_eligible_with(3, 39, 1, 0x16, true, true), "cross-adapter");
    assert!(!native_depth_uav_eligible_with(3, 39, 1, 0x26, true, true), "simultaneous-access");

    // Thread-local test guard controls `native_depth_uav_active()` and `native_depth_uav_eligible()`.
    {
        let _off = TestNativeDepthUavGuard::set(false, true, true);
        assert!(!native_depth_uav_active());
        assert!(!native_depth_uav_eligible(3, 39, 1, 6));
    }
    {
        let _no_cap = TestNativeDepthUavGuard::set(true, false, false);
        assert!(!native_depth_uav_active());
        assert!(!native_depth_uav_eligible(3, 39, 1, 6));
    }
    for interleaved in [false, true] {
        let _on = TestNativeDepthUavGuard::set(true, true, interleaved);
        assert!(native_depth_uav_active());
        assert!(native_depth_uav_eligible(3, 39, 1, 6));
        assert!(native_depth_uav_eligible(3, 53, 1, 6));
        assert!(!native_depth_uav_eligible(3, 19, 1, 6), "D32S8 stays on twin fallback (interleaved={interleaved})");
        assert!(!native_depth_uav_eligible(3, 44, 1, 6), "D24S8 stays on twin fallback");
    }
}

#[test]
fn native_depth_uav_resolve_returns_native_view_without_allocating_twins() {
    let make_rd = |dim, fmt, array| D3D12_RESOURCE_DESC {
        Dimension: dim,
        Width: 128,
        Height: if dim == D3D12_RESOURCE_DIMENSION_TEXTURE1D { 1 } else { 128 },
        DepthOrArraySize: array,
        MipLevels: 1,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let fake_res = 0x7F10_0000_1000usize as *mut c_void;
    let twins_before = TWINS.load(Ordering::Relaxed);
    let views_before = native_depth_uav_stats().views;

    // R32_TYPELESS 2D: default/NULL, D32_FLOAT, R32_FLOAT, R32_UINT, R32_SINT; PlaneSlice forced to 0.
    let rd32 = make_rd(D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_TYPELESS, 1);
    for (view_in, want_fmt) in [
        (None, DXGI_FORMAT_R32_FLOAT),
        (Some(uav2d(DXGI_FORMAT_D32_FLOAT, 1)), DXGI_FORMAT_R32_FLOAT),
        (Some(uav2d(DXGI_FORMAT_UNKNOWN, 0)), DXGI_FORMAT_R32_FLOAT),
        (Some(uav2d(DXGI_FORMAT_R32_TYPELESS, 0)), DXGI_FORMAT_R32_FLOAT),
        (Some(uav2d(DXGI_FORMAT_R32_FLOAT, 0)), DXGI_FORMAT_R32_FLOAT),
        (Some(uav2d(DXGI_FORMAT_R32_UINT, 1)), DXGI_FORMAT_R32_UINT),
        (Some(uav2d(DXGI_FORMAT_R32_SINT, 0)), DXGI_FORMAT_R32_SINT),
    ] {
        match unsafe { resolve_uav(std::ptr::null_mut(), fake_res, Some(&rd32), view_in.as_ref()) } {
            Resolve::Native(p, v) => {
                assert_eq!(p, fake_res);
                assert_eq!(v.Format, want_fmt);
                assert_eq!(v.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2D);
                assert_eq!(unsafe { v.Anonymous.Texture2D.PlaneSlice }, 0);
            }
            _ => panic!(
                "expected Resolve::Native for R32_TYPELESS view {:?}",
                view_in.map(|v| (v.Format.0, v.ViewDimension.0))
            ),
        }
    }

    // R16_TYPELESS 2D array (NULL desc synthesizes Texture2DArray with PlaneSlice=0 and R16_UNORM).
    let rd16_arr = make_rd(D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R16_TYPELESS, 4);
    match unsafe { resolve_uav(std::ptr::null_mut(), fake_res, Some(&rd16_arr), None) } {
        Resolve::Native(p, v) => {
            assert_eq!(p, fake_res);
            assert_eq!(v.Format, DXGI_FORMAT_R16_UNORM);
            assert_eq!(v.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
            let a = unsafe { v.Anonymous.Texture2DArray };
            assert_eq!((a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice), (0, 0, 4, 0));
        }
        _ => panic!("expected Resolve::Native for R16_TYPELESS 2D array"),
    }
    match unsafe {
        resolve_uav(
            std::ptr::null_mut(),
            fake_res,
            Some(&rd16_arr),
            Some(&uav2d_array(DXGI_FORMAT_R16_UINT, 0, 1, 2, 1)),
        )
    } {
        Resolve::Native(p, v) => {
            assert_eq!(p, fake_res);
            assert_eq!(v.Format, DXGI_FORMAT_R16_UINT);
            let a = unsafe { v.Anonymous.Texture2DArray };
            assert_eq!((a.FirstArraySlice, a.ArraySize, a.PlaneSlice), (1, 2, 0));
        }
        _ => panic!("expected Resolve::Native for R16_UINT array view"),
    }

    // 1D array with NULL desc synthesizes Texture1DArray.
    let rd1d_arr = make_rd(D3D12_RESOURCE_DIMENSION_TEXTURE1D, DXGI_FORMAT_R32_TYPELESS, 3);
    match unsafe { resolve_uav(std::ptr::null_mut(), fake_res, Some(&rd1d_arr), None) } {
        Resolve::Native(p, v) => {
            assert_eq!(p, fake_res);
            assert_eq!(v.Format, DXGI_FORMAT_R32_FLOAT);
            assert_eq!(v.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE1DARRAY);
            assert_eq!(unsafe { v.Anonymous.Texture1DArray.ArraySize }, 3);
        }
        _ => panic!("expected Resolve::Native for R32_TYPELESS 1D array"),
    }

    // Mismatched 3D view on a 2D native depth resource fails closed to Resolve::Null.
    let uav3d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        ..Default::default()
    };
    assert!(matches!(
        unsafe { resolve_uav(std::ptr::null_mut(), fake_res, Some(&rd32), Some(&uav3d)) },
        Resolve::Null(_)
    ));

    assert_eq!(TWINS.load(Ordering::Relaxed), twins_before, "native resolve must allocate zero twins");
    assert!(native_depth_uav_stats().views >= views_before + 10);
}

#[test]
fn plan_barriers_preserves_native_depth_uav_without_park_or_twin_copies() {
    let res_native = 0x7F20_0000_1000usize;
    let res_twin = 0x7F20_0000_2000usize;
    let console_d32 = desc(3, 64, 64, 40, 1, 6);
    let pc_native = desc(3, 64, 64, 39, 1, 6);
    let pc_twin = desc(3, 64, 64, 39, 1, 2);

    let stats_before = native_depth_uav_stats();
    note_created_with_pc(res_native as *mut c_void, &console_d32, &pc_native, None, DEPTH_WRITE);
    assert!(is_native(res_native), "native depth+UAV resource must be tracked as native");
    assert!(!kept(res_native), "native depth+UAV resource must bypass twin OBJECTS tracking");
    assert!(native_depth_uav_stats().resources > stats_before.resources);

    let res_twin_via_pc = 0x7F20_0000_3000usize;
    note_created_with_pc(res_twin_via_pc as *mut c_void, &console_d32, &pc_twin, None, DEPTH_WRITE);
    assert!(!is_native(res_twin_via_pc), "stripped PC flags must not mark resource native");
    assert_eq!(kept(res_twin_via_pc), enabled());
    forget(res_twin_via_pc);

    // Register a separate non-native depth+UAV resource with a twin so `any_kept()` and `any()` are both true.
    assert!(register(res_twin, &console_d32, None, DEPTH_WRITE));
    let stand = stand_in();
    plant_depth_twin(res_twin, &stand);
    let stand_raw = stand.as_raw() as usize;
    assert!(kept(res_twin) && !is_native(res_twin));

    // Fast pre-check skips native-only batches while still flagging twin-tracked batches.
    assert!(!barriers_may_need_plan(&[tr(res_native, ALL, DEPTH_WRITE, UA)]));
    assert!(barriers_may_need_plan(&[tr(res_twin, ALL, DEPTH_WRITE, UA)]));

    // Mixed batch: native transitions stay verbatim (no PARK, no split stripping, no copies);
    // twin transitions still redirect to PARK and plan depth copies.
    let mut split_begin = tr(res_native, ALL, DEPTH_READ, UA);
    split_begin[1] = BEGIN_ONLY;
    let mut split_end = tr(res_native, ALL, DEPTH_READ, UA);
    split_end[1] = END_ONLY;
    let native_in = tr(res_native, ALL, DEPTH_WRITE, UA);
    let native_out = tr(res_native, ALL, UA, DEPTH_WRITE);
    let twin_in = tr(res_twin, ALL, DEPTH_WRITE, UA);
    let twin_out = tr(res_twin, ALL, UA, DEPTH_READ);

    let mut batch = vec![native_in, twin_in, split_begin, split_end, native_out, twin_out];
    let mut in_step = Vec::new();
    let plan = plan_with(&mut batch, true, &mut in_step, &mut |_, o| twin_if_made(o));

    assert_eq!(
        batch,
        vec![
            native_in,
            tr(res_twin, ALL, DEPTH_WRITE, PARK),
            split_begin,
            split_end,
            native_out,
            tr(res_twin, ALL, COPY_DEST, DEPTH_READ),
        ],
        "native depth+UAV transitions must stay verbatim while twin transitions keep PARK"
    );
    assert_eq!(copies(&plan.to_twin), vec![(res_twin, ALL, vec![0], stand_raw)]);
    assert_eq!(copies(&plan.to_plane), vec![(res_twin, ALL, vec![0], stand_raw)]);
    assert!(plan.stencil_to_twin.is_empty() && plan.stencil_to_plane.is_empty());

    // ClearUnorderedAccessView on native depth resource goes straight through (`AsIs`).
    assert!(matches!(
        clear_target_retained_with_values(res_native, None, Some([1, 0, 0, 0]), false),
        ClearRetained::AsIs
    ));

    forget(res_native);
    forget(res_twin);
    assert!(!is_native(res_native));
    assert!(!kept(res_twin));
}

/// Live GPU verification test for Agility SDK 1.621.0 `D3D12_FEATURE_UAV_OF_DEPTH_STENCIL`:
/// creates real `R32_TYPELESS` (`D32_FLOAT`) and `R16_TYPELESS` (`D16_UNORM`) depth+UAV textures
/// on the live adapter, creates DSVs + typed UAVs (`R32_FLOAT`, `R32_UINT`, `R16_UNORM`, `R16_UINT`),
/// records `DEPTH_WRITE -> UNORDERED_ACCESS -> DEPTH_WRITE` barriers + `ClearDepthStencilView`,
/// executes on a real `DIRECT` queue, and verifies clean GPU completion (`GetDeviceRemovedReason == Ok`).
#[test]
fn gpu_agility_1621_native_depth_uav_live_roundtrip() {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6,
    };

    if crate::gpu::agility::loaded().is_none() {
        return crate::gpu::recomp::runner::skip_test("Agility SDK 1.621.0 not loaded");
    }
    let factory: IDXGIFactory6 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        Ok(f) => f,
        Err(_) => return crate::gpu::recomp::runner::skip_test("no DXGI factory"),
    };
    let list = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
    let crate::gpu::adapter::Device { device, name, .. } =
        match crate::gpu::adapter::create_device(&factory, &list) {
            Ok(d) => d,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
        };

    let caps = super::super::agility_features::probe_device(&device);
    if !caps.uav_of_depth_stencil {
        return crate::gpu::recomp::runner::skip_test("adapter/runtime lacks UAV_OF_DEPTH_STENCIL");
    }
    eprintln!(
        "gpu_agility_1621_native_depth_uav_live_roundtrip: adapter={name:?}, uav_of_depth={}, d32s8_interleaved={}",
        caps.uav_of_depth_stencil, caps.d32s8_interleaved
    );

    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("CreateCommandQueue");
        let alloc: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("CreateCommandAllocator");
        let cmd: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .expect("CreateCommandList");

        let dsv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("DSV heap");
        let uav_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 8,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("UAV heap");
        let dsv_inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
        let uav_inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let dsv_base = dsv_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let uav_base = uav_heap.GetCPUDescriptorHandleForHeapStart().ptr;

        let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let ds_uav_flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let make_tex_desc = |fmt: DXGI_FORMAT, layout: D3D12_TEXTURE_LAYOUT| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: layout,
            Flags: ds_uav_flags,
        };

        let emit_transition = |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
            let mut bs = [D3D12_RESOURCE_BARRIER {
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
            }];
            cmd.ResourceBarrier(&bs);
            std::mem::ManuallyDrop::drop(&mut (*bs[0].Anonymous.Transition).pResource);
        };
        let emit_uav_barrier = |res: &ID3D12Resource| {
            let mut bs = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                    }),
                },
            }];
            cmd.ResourceBarrier(&bs);
            std::mem::ManuallyDrop::drop(&mut (*bs[0].Anonymous.UAV).pResource);
        };

        // 1. Committed R32_TYPELESS (D32_FLOAT) + DSV + R32_FLOAT & R32_UINT UAVs + barrier roundtrip.
        let desc_r32 = make_tex_desc(DXGI_FORMAT_R32_TYPELESS, D3D12_TEXTURE_LAYOUT_UNKNOWN);
        let mut r32_opt: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &desc_r32,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                None,
                &mut r32_opt,
            )
            .expect("CreateCommittedResource(R32_TYPELESS, DS|UAV)");
        let r32 = r32_opt.unwrap();
        let dsv32 = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 } },
        };
        let dsv32_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv_base };
        device.CreateDepthStencilView(&r32, Some(&dsv32), dsv32_h);
        let uav32_f = native_depth_uav_view(&desc_r32, Some(&uav2d(DXGI_FORMAT_R32_FLOAT, 0))).expect("R32_FLOAT UAV desc");
        let uav32_u = native_depth_uav_view(&desc_r32, Some(&uav2d(DXGI_FORMAT_R32_UINT, 0))).expect("R32_UINT UAV desc");
        device.CreateUnorderedAccessView(&r32, None, Some(&uav32_f), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: uav_base });
        device.CreateUnorderedAccessView(&r32, None, Some(&uav32_u), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: uav_base + uav_inc });

        cmd.ClearDepthStencilView(dsv32_h, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
        emit_transition(&r32, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        emit_uav_barrier(&r32);
        emit_transition(&r32, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_DEPTH_WRITE);

        // 2. Committed R16_TYPELESS (D16_UNORM) + DSV + R16_UNORM & R16_UINT UAVs + barrier roundtrip.
        let desc_r16 = make_tex_desc(DXGI_FORMAT_R16_TYPELESS, D3D12_TEXTURE_LAYOUT_UNKNOWN);
        let mut r16_opt: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &desc_r16,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                None,
                &mut r16_opt,
            )
            .expect("CreateCommittedResource(R16_TYPELESS, DS|UAV)");
        let r16 = r16_opt.unwrap();
        let dsv16 = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D16_UNORM,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 } },
        };
        let dsv16_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv_base + dsv_inc };
        device.CreateDepthStencilView(&r16, Some(&dsv16), dsv16_h);
        let uav16_n = native_depth_uav_view(&desc_r16, Some(&uav2d(DXGI_FORMAT_R16_UNORM, 0))).expect("R16_UNORM UAV desc");
        let uav16_u = native_depth_uav_view(&desc_r16, Some(&uav2d(DXGI_FORMAT_R16_UINT, 0))).expect("R16_UINT UAV desc");
        device.CreateUnorderedAccessView(&r16, None, Some(&uav16_n), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: uav_base + 2 * uav_inc });
        device.CreateUnorderedAccessView(&r16, None, Some(&uav16_u), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: uav_base + 3 * uav_inc });

        cmd.ClearDepthStencilView(dsv16_h, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
        emit_transition(&r16, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        emit_uav_barrier(&r16);
        emit_transition(&r16, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_DEPTH_WRITE);

        // 3. Placed R32_TYPELESS (DS|UAV) in a DEFAULT heap + initial UNORDERED_ACCESS state check.
        let alloc_info = device.GetResourceAllocationInfo(0, &[desc_r32]);
        assert!(alloc_info.SizeInBytes != 0 && alloc_info.SizeInBytes != u64::MAX);
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        let tier2 = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                &mut opts as *mut _ as *mut c_void,
                std::mem::size_of_val(&opts) as u32,
            )
            .is_ok()
            && opts.ResourceHeapTier.0 >= 2;
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: alloc_info.SizeInBytes.next_multiple_of(alloc_info.Alignment.max(0x1_0000)),
            Properties: default_heap,
            Alignment: alloc_info.Alignment.max(0x1_0000),
            Flags: if tier2 { D3D12_HEAP_FLAG_NONE } else { D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES },
        };
        let mut placed_heap: Option<ID3D12Heap> = None;
        device.CreateHeap(&heap_desc, &mut placed_heap).expect("CreateHeap for placed DS|UAV");
        let placed_heap = placed_heap.unwrap();
        let mut placed_r32_opt: Option<ID3D12Resource> = None;
        device
            .CreatePlacedResource(
                &placed_heap,
                0,
                &desc_r32,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut placed_r32_opt,
            )
            .expect("CreatePlacedResource(R32_TYPELESS, DS|UAV, UNORDERED_ACCESS)");
        let placed_r32 = placed_r32_opt.unwrap();
        emit_transition(&placed_r32, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_DEPTH_WRITE);

        // 4. Probe CreateReservedResource(64KB_UNDEFINED_SWIZZLE, R32_TYPELESS, DS|UAV) and D32S8
        //    (logged for driver matrix verification; UCL keeps D32S8 on twin fallback regardless).
        let desc_r32_res = make_tex_desc(DXGI_FORMAT_R32_TYPELESS, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
        let mut reserved_r32: Option<ID3D12Resource> = None;
        let res_hr = device.CreateReservedResource(
            &desc_r32_res,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
            &mut reserved_r32,
        );
        let desc_d32s8 = make_tex_desc(DXGI_FORMAT_R32G8X24_TYPELESS, D3D12_TEXTURE_LAYOUT_UNKNOWN);
        let mut d32s8_res: Option<ID3D12Resource> = None;
        let d32s8_hr = device.CreateCommittedResource(
            &default_heap,
            D3D12_HEAP_FLAG_NONE,
            &desc_d32s8,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            None,
            &mut d32s8_res,
        );
        eprintln!(
            "  probes: reserved_r32_ds_uav={:?}, committed_d32s8_ds_uav={:?} (d32s8_interleaved={}, ucl_eligible={})",
            res_hr.is_ok(),
            d32s8_hr.is_ok(),
            caps.d32s8_interleaved,
            native_depth_uav_pc_format_eligible(19),
        );
        assert!(!native_depth_uav_pc_format_eligible(19), "D32S8 must remain on twin fallback");

        // Close, execute on the live DIRECT queue, wait on fence, and assert device stayed healthy.
        cmd.Close().expect("CommandList::Close");
        let cl: ID3D12CommandList = cmd.cast().expect("cast ID3D12CommandList");
        queue.ExecuteCommandLists(&[Some(cl)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
        queue.Signal(&fence, 1).expect("Queue::Signal");
        crate::gpu::fence::wait(&fence, 1, &device, None, 5000).expect("GPU fence wait");
        device.GetDeviceRemovedReason().expect("device must remain healthy after native depth UAV roundtrip");

        drop(d32s8_res);
        drop(reserved_r32);
        drop(placed_r32);
        drop(placed_heap);
        drop(r16);
        drop(r32);
    }
}

#[test]
fn native_depth_uav_format_rejects_typed_depth_resource_formats() {
    // Only typeless single-plane depth resource formats (39 R32_TYPELESS, 53 R16_TYPELESS) may
    // bind concrete UAV sibling views; D3D12 forbids typed-to-typed UAV casting from D32_FLOAT (40)
    // or D16_UNORM (55).
    assert_eq!(native_depth_uav_format(39, 41), Some(41));
    assert_eq!(native_depth_uav_format(39, 42), Some(42));
    assert_eq!(native_depth_uav_format(53, 56), Some(56));
    assert_eq!(native_depth_uav_format(53, 57), Some(57));
    assert_eq!(native_depth_uav_format(40, 41), None, "typed D32_FLOAT resource must not cast to R32_FLOAT UAV");
    assert_eq!(native_depth_uav_format(40, 0), None);
    assert_eq!(native_depth_uav_format(55, 56), None, "typed D16_UNORM resource must not cast to R16_UNORM UAV");
    assert_eq!(native_depth_uav_format(55, 0), None);

    let fake_res = 0x7F31_0000_1000usize as *mut c_void;
    for fmt in [DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D16_UNORM] {
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert!(
            matches!(
                unsafe { resolve_uav(std::ptr::null_mut(), fake_res, Some(&rd), None) },
                Resolve::Null(_)
            ),
            "typed depth resource {fmt:?} must resolve to Null rather than invalid typed-to-typed UAV"
        );
    }
}

#[test]
fn native_depth_uav_placed_key_lookup_by_address_and_twin_suppression() {
    let _on = TestNativeDepthUavGuard::set(true, true, true);
    let va_native = 0x5_4100_0000usize;
    let va_twin = 0x5_4200_0000usize;
    let r1 = 0x7F32_0000_1000usize;
    let r1_1d = 0x7F32_0000_2000usize;
    let r_srv = 0x7F32_0000_3000usize;
    let r_twin = 0x7F32_0000_4000usize;

    let console_d32_2d = desc(3, 128, 64, 40, 1, 6);
    let console_r32_2d = desc(3, 128, 64, 39, 1, 6);
    let pc_native_2d = desc(3, 128, 64, 39, 1, 6);
    let console_d32_1d = desc(2, 128, 1, 40, 1, 6);
    let pc_native_1d = desc(2, 128, 1, 39, 1, 6);

    // 1. Live placed native R1 at (va_native, 2D) resolves across both D32_FLOAT and R32_TYPELESS
    //    console descriptions, and does not collide with a 1D texture at the same VA.
    note_created_with_pc(r1 as *mut c_void, &console_d32_2d, &pc_native_2d, Some(va_native), DEPTH_WRITE);
    assert_eq!(find_native_raw_at(va_native, &console_d32_2d), Some(r1));
    assert_eq!(find_native_raw_at(va_native, &console_r32_2d), Some(r1));
    assert_eq!(find_native_raw_at(va_native, &console_d32_1d), None, "1D lookup must not hit 2D native resource");
    assert!(!should_suppress_native_placed(va_native, &console_d32_2d));

    // A 1D native resource at the same VA is tracked under its own dimension key.
    note_created_with_pc(r1_1d as *mut c_void, &console_d32_1d, &pc_native_1d, Some(va_native), DEPTH_WRITE);
    assert_eq!(find_native_raw_at(va_native, &console_d32_1d), Some(r1_1d));
    assert_eq!(find_native_raw_at(va_native, &console_d32_2d), Some(r1));

    // 2. Inside `by_address` (`view_at`): native bypass is suppressed in both `native_depth_uav_eligible`
    //    and `should_suppress_native_placed`, and registering a `by_address` SRV handle at a VA already
    //    owned by live native `R1` does NOT open a competing twin `Cell`.
    let (elig_in_ba, suppress_in_ba, reg_while_native) = by_address(|| {
        (
            native_depth_uav_eligible(3, 39, 1, 6),
            should_suppress_native_placed(va_native, &console_d32_2d),
            register(r_srv, &console_d32_2d, Some(va_native), 0),
        )
    });
    assert!(!elig_in_ba, "by_address must suppress native_depth_uav_eligible");
    assert!(suppress_in_ba, "by_address must suppress native placed creation");
    assert!(!reg_while_native, "must not open a competing twin Cell while a live native owns (va, shape)");
    assert!(!has_twin_cell(va_native, &console_d32_2d));
    assert!(native_depth_uav_eligible(3, 39, 1, 6), "by_address guard resets cleanly");

    // Forgetting R1 removes it from both NATIVE_RES and native_by_key.
    forget(r1);
    forget(r1_1d);
    assert_eq!(find_native_raw_at(va_native, &console_d32_2d), None);
    assert_eq!(find_native_raw_at(va_native, &console_d32_1d), None);

    // 3. When a twin Cell already owns `(va_twin, shape)` (e.g. created by `view_at` before the
    //    title's `CreatePlacedResourceX`, or after a native fallback), `should_suppress_native_placed`
    //    returns true and `find_native_raw_at` returns None so same-VA handles stay unified on the twin.
    assert!(register(r_twin, &console_d32_2d, Some(va_twin), DEPTH_WRITE));
    assert!(has_twin_cell(va_twin, &console_d32_2d));
    assert!(should_suppress_native_placed(va_twin, &console_d32_2d));
    assert_eq!(find_native_raw_at(va_twin, &console_d32_2d), None);
    forget(r_twin);
    assert!(!has_twin_cell(va_twin, &console_d32_2d));
    assert!(!should_suppress_native_placed(va_twin, &console_d32_2d));
}

#[test]
fn native_depth_uav_forget_gen_prevents_aba_on_reused_pointer() {
    let va_aba = 0x5_4300_0000usize;
    let res_native = 0x7F33_0000_1000usize;
    let res_twin = 0x7F33_0000_2000usize;
    let console_d32 = desc(3, 64, 64, 40, 1, 6);
    let pc_native = desc(3, 64, 64, 39, 1, 6);

    // Native ABA: capture generation for lifetime #1, simulate pointer reuse by lifetime #2,
    // verify stale `forget_gen(gen1)` leaves lifetime #2 intact while `forget_gen(gen2)` removes it.
    note_created_with_pc(res_native as *mut c_void, &console_d32, &pc_native, Some(va_aba), DEPTH_WRITE);
    let gen1 = release_ticket(res_native).expect("ticket for native lifetime #1");
    note_created_with_pc(res_native as *mut c_void, &console_d32, &pc_native, Some(va_aba), DEPTH_WRITE);
    let gen2 = release_ticket(res_native).expect("ticket for native lifetime #2");
    assert!(gen2 > gen1, "generation must advance monotonically");

    forget_gen(res_native, gen1);
    assert!(is_native(res_native), "stale generation must not erase reused native pointer");
    assert_eq!(find_native_raw_at(va_aba, &console_d32), Some(res_native));

    forget_gen(res_native, gen2);
    assert!(!is_native(res_native), "matching generation must remove native entry");
    assert_eq!(find_native_raw_at(va_aba, &console_d32), None);

    // Twin ABA: same guarantee for `OBJECTS` / `KEY_STATE.cells`.
    assert!(register(res_twin, &console_d32, Some(va_aba), DEPTH_WRITE));
    let tgen1 = release_ticket(res_twin).expect("ticket for twin lifetime #1");
    assert!(register(res_twin, &console_d32, Some(va_aba), DEPTH_WRITE));
    let tgen2 = release_ticket(res_twin).expect("ticket for twin lifetime #2");
    assert!(tgen2 > tgen1);

    forget_gen(res_twin, tgen1);
    assert!(kept(res_twin), "stale generation must not erase reused twin pointer");
    forget_gen(res_twin, tgen2);
    assert!(!kept(res_twin), "matching generation must remove twin entry");
}

#[test]
fn is_unbacked_twin_distinguishes_lazy_from_backed() {
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no D3D12 device");
        return;
    };
    let mut res_opt: Option<ID3D12Resource> = None;
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 64 << 10,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    unsafe {
        dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res_opt).unwrap();
    }
    let lazy_res = res_opt.unwrap();
    let lazy_raw = lazy_res.as_raw() as usize;

    let mut backed_opt: Option<ID3D12Resource> = None;
    unsafe {
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &buf_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut backed_opt,
        ).unwrap();
    }
    let backed_res = backed_opt.unwrap();
    let backed_raw = backed_res.as_raw() as usize;

    assert!(!is_unbacked_twin(0));
    assert!(!is_unbacked_twin(backed_raw));

    let va = 0x5_4400_0000usize;
    let key = Key {
        dim: 3,
        at: va,
        placed: true,
        width: 64,
        height: 64,
        array: 1,
        mips: 1,
        format: 39,
    };
    let cell = Arc::new(Cell {
        key,
        id: 0xDEAD_7777,
        console_format: 40,
        twinned: AtomicBool::new(true),
        entered: AtomicBool::new(false),
        stencil_entered: AtomicBool::new(false),
        inner: Mutex::new(Inner {
            members: 1,
            made_in: Some(D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32),
            twins: [Some(Twin::lazy(lazy_res.clone(), 0xDEAD_7777)), None],
        }),
    });
    {
        let mut g = KEY_STATE.lock().unwrap();
        let ks = g.get_or_insert_with(KeyState::default);
        ks.cells.insert(key, Arc::clone(&cell));
    }
    TWINS.fetch_add(1, Ordering::Relaxed);

    assert!(is_unbacked_twin(lazy_raw), "lazy 0-byte twin must return true");
    assert!(!is_unbacked_twin(backed_raw), "unrelated resource must return false");

    // Flip to backed and verify `is_unbacked_twin` returns false.
    {
        let mut inner = cell.inner.lock().unwrap();
        if let Some(t) = inner.twins[0].as_mut() {
            t.unbacked = false;
        }
    }
    assert!(!is_unbacked_twin(lazy_raw), "backed twin must return false");

    {
        let mut g = KEY_STATE.lock().unwrap();
        if let Some(ks) = g.as_mut() {
            ks.cells.remove(&key);
        }
    }
    // (the last Cell reference takes the twin with it, and `Twin::drop` takes it off TWINS: taken
    // off here too, the count wraps and `any()` says no twin is alive while another test has one)
    drop(cell);
}
