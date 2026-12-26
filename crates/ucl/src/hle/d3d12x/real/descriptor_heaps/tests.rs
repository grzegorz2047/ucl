#![cfg(feature = "t-d3d12x-real")]
use super::*;

/// A device on the software adapter, adopted as a title's is.
fn warp_device() -> Option<ID3D12Device> {
    let mut dev: Option<ID3D12Device> = None;
    unsafe {
        let warp = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()).ok()?;
        D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).ok()?;
        adopt(dev.as_ref()?.as_raw(), Kind::Device);
    }
    dev
}

/// A shader-visible console sampler heap of 128 slots made through device #14 initializes its
/// standard half (`[0..cmp_stride)`) with the standard zero sampler and its mirrored comparison
/// half (`[cmp_stride..NumDescriptors)`) with the comparison zero sampler (and likewise for the
/// shared `GLOBAL_SAMPLER` heap: `[0..1024)` std, `[1024..2048)` cmp). On WARP.
#[test]
fn a_shader_visible_sampler_heap_has_the_zero_sampler_at_every_index() {
    use crate::gpu::recomp::runner;

    // GLOBAL_SAMPLER belongs to the first device that creates it in this process.
    // Both heaps must belong to WARP before comparing descriptor bytes at WARP's stride.
    const CHILD: &str = "UCL_TEST_WARP_ZERO_SAMPLER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return runner::run_child_test(
            "hle::d3d12x::real::descriptor_heaps::tests::a_shader_visible_sampler_heap_has_the_zero_sampler_at_every_index",
            CHILD,
            "WARP zero sampler initialization",
        );
    }
    let Some(dev) = warp_device() else { runner::child_skip("no WARP device") };
    let title = [D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32, 128, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32, 0];
    let riid = &ID3D12DescriptorHeap::IID as *const windows::core::GUID as *const GUID;
    unsafe {
        let mut p = std::ptr::null_mut();
        let hr = dev_create_descriptor_heap_x(dev.as_raw(), &title, riid, &mut p);
        assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
        let heap = ID3D12DescriptorHeap::from_raw(p);
        let desc = heap.GetDesc();
        let total = desc.NumDescriptors as usize;
        let pc_visible = desc.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
        let half = super::super::super::console_heap::sampler_cmp_stride(128, pc_visible) as usize;
        assert_eq!(total, if pc_visible { 2048 } else { 256 }, "the PC heap");
        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
        let at = |k: usize| std::slice::from_raw_parts((start + k * inc) as *const u8, inc);
        assert!(at(0).iter().any(|&b| b != 0), "the zero sampler is not zero bytes on WARP");
        assert_ne!(at(half), at(0), "comparison half must differ from standard half");
        for k in 1..half {
            assert_eq!(at(k), at(0), "PC standard sampler {k}");
        }
        for k in half + 1..total {
            assert_eq!(at(k), at(half), "PC comparison sampler {k}");
        }
        if let Some(shared) = super::super::super::console_heap::global_sampler_heap() {
            assert_eq!(shared.GetDesc().NumDescriptors, 2048, "GLOBAL_SAMPLER size");
            let gstart = shared.GetCPUDescriptorHandleForHeapStart().ptr;
            let gat = |k: usize| std::slice::from_raw_parts((gstart + k * inc) as *const u8, inc);
            assert_eq!(gat(0), at(0), "GLOBAL_SAMPLER[0] must be standard zero sampler");
            assert_eq!(gat(1024), at(half), "GLOBAL_SAMPLER[1024] must be comparison zero sampler");
        }
    }
}

/// Descriptor heap #8 GetDesc of a console heap, called the C++ way and the C way, answers
/// what the title made it with: a shader-visible sampler heap of 128 made through device #14
/// (its PC heap holds 2 048), and a view heap of 64 slots of the console type 4 (its PC heap:
/// 128 descriptors of type 0). Another heap answers the PC description, UCL's own call the PC
/// one always, and a released heap is forgotten. On WARP.
#[test]
fn a_console_heap_describes_itself_as_the_title_made_it() {
    assert!(console_slots(Kind::DescriptorHeap).contains(&(8, heap_get_desc_x as usize)), "the title's #8");
    let Some(dev) = warp_device() else { return crate::gpu::recomp::runner::skip_test("no WARP device") };
    let get = |a: *mut c_void, b: *mut c_void| unsafe { heap_get_desc_x(a, b) };
    // (the C++ way, the C way), each with the pointer it returned
    let both = |p: *mut c_void| {
        let (mut x, mut y) = ([0u32; 4], [0u32; 4]);
        let (px, py) = (x.as_mut_ptr() as *mut c_void, y.as_mut_ptr() as *mut c_void);
        assert_eq!(get(p, px) as *mut c_void, px);
        assert_eq!(get(py, p) as *mut c_void, py);
        (x, y)
    };
    let sampler = [D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32, 128, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32, 0];
    let riid = &ID3D12DescriptorHeap::IID as *const windows::core::GUID as *const GUID;
    unsafe {
        let mut p = std::ptr::null_mut();
        let hr = dev_create_descriptor_heap_x(dev.as_raw(), &sampler, riid, &mut p);
        assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
        let heap = ID3D12DescriptorHeap::from_raw(p);
        assert_eq!(both(p), (sampler, sampler), "the sampler heap");
        let pc_visible = heap.GetDesc().Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
        assert_eq!(heap.GetDesc().NumDescriptors, if pc_visible { 2048 } else { 256 }, "UCL's own call");
        drop(heap);
        assert!(console_heap_desc(p as usize).is_none(), "released");

        // a view heap made the PC way, then known as a console heap
        let pc = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 128, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 };
        let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&pc).expect("a view heap");
        let p = heap.as_raw();
        assert!(is_adopted(p));
        let d = heap.GetDesc();
        let own = [d.Type.0 as u32, d.NumDescriptors, d.Flags.0 as u32, d.NodeMask];
        assert_eq!(own[..3], [0, 128, 0]);
        assert_eq!(both(p), (own, own), "not a console heap: the PC description");
        let view = [XBOX_EXTRA_CBV_SRV_UAV, 64, 0, 0];
        CONSOLE_HEAP_DESCS.lock().unwrap().push((p as usize, view));
        assert_eq!(both(p), (view, view), "the view heap");
        assert_eq!(heap.GetDesc().NumDescriptors, 128, "UCL's own call");
        drop(heap);
        assert!(console_heap_desc(p as usize).is_none(), "released");
    }
}

/// A view of a texture in a CPU-only console heap, the texture destroyed (its view in the
/// shared heap made the null view), then the slot copied into a shader-visible heap, as from
/// a stale material table: the title's own heap still holds the destroyed texture's view, but
/// the copy in the shared heap is the null view and is recorded so (`console_heap::GONE`), as
/// is a copy of that copy. On WARP, in a process of its own (the shared heap is the process's).
#[test]
fn a_copy_of_a_destroyed_resources_view_is_the_null_view() {
    const CHILD: &str = "UCL_TEST_GONE_VIEW_COPY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::real::descriptor_heaps::tests::a_copy_of_a_destroyed_resources_view_is_the_null_view", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use super::super::super::console_heap::{in_global, names_of, slot, start, GONE, SLOT};
    let Some(dev) = warp_device() else { return crate::gpu::recomp::runner::skip_test("no WARP device") };
    if crate::gpu::uma::get().is_none() {
        return crate::gpu::recomp::runner::skip_test("no UMA");
    }
    let riid = &ID3D12DescriptorHeap::IID as *const windows::core::GUID as *const GUID;
    unsafe {
        let heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| {
            let d = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32, 4, flags.0 as u32, 0];
            let mut p = std::ptr::null_mut();
            let hr = dev_create_descriptor_heap_x(dev.as_raw(), &d, riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
            ID3D12DescriptorHeap::from_raw(p)
        };
        let (cpu_only, visible) = (heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE));
        assert!(in_global(cpu_only.as_raw() as usize) && in_global(visible.as_raw() as usize), "both heaps in the shared heap");
        // slot 0 of the CPU-only heap, slots 0 and 1 of the shader-visible one
        let (a, b) = (start(cpu_only.as_raw() as usize).unwrap(), start(visible.as_raw() as usize).unwrap());
        let c = b + SLOT as u64;
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex).expect("a texture");
        let tex = tex.unwrap();
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        dev_create_srv_x(dev.as_raw(), tex.as_raw(), &view, a);
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let bytes = |at: u64| std::slice::from_raw_parts(at as *const u8, inc).to_vec();
        let (sa, sb, sc) = (slot(a).unwrap(), slot(b).unwrap(), slot(c).unwrap());
        let texture_view = bytes(sa.pc_srv);
        assert_eq!(bytes(sa.shared_srv), texture_view, "the view in the shared heap");
        assert_eq!(names_of(&sa).0, tex.as_raw() as usize);
        resource_ending(tex.as_raw() as usize);
        let null = bytes(sa.shared_srv);
        assert_ne!(null, texture_view, "the texture's view in the shared heap is the null view now");
        assert_eq!(names_of(&sa).0, GONE);
        assert_eq!(bytes(sa.pc_srv), texture_view, "the title's heap keeps the destroyed texture's view");
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, b, a, XBOX_EXTRA_CBV_SRV_UAV);
        assert_eq!(bytes(sb.pc_srv), texture_view, "the title's heap: a copy of what it held");
        assert_eq!(bytes(sb.shared_srv), null, "the copy in the shared heap: the null view");
        assert_eq!(names_of(&sb).0, GONE, "recorded as a destroyed resource's null view");
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, c, b, XBOX_EXTRA_CBV_SRV_UAV);
        assert_eq!((bytes(sc.shared_srv), names_of(&sc).0), (null, GONE), "a copy of the copy");
    }
}

/// A view heap in the shared heap has descriptors of its own only for the pages whose slots were
/// used; a copy across pages that begin at different slots copies each view; a page given back
/// with its heap holds null views when the next heap gets it.
#[test]
fn a_view_heap_has_its_own_descriptors_a_page_at_a_time() {
    const CHILD: &str = "UCL_TEST_OWN_DESCRIPTOR_PAGES_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::real::descriptor_heaps::tests::a_view_heap_has_its_own_descriptors_a_page_at_a_time", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use super::super::super::console_heap::{own_counts, slot, start, unregister, PAGE_SLOTS, SLOT};
    let Some(dev) = warp_device() else { return crate::gpu::recomp::runner::skip_test("no WARP device") };
    if crate::gpu::uma::get().is_none() {
        return crate::gpu::recomp::runner::skip_test("no UMA");
    }
    let riid = &ID3D12DescriptorHeap::IID as *const windows::core::GUID as *const GUID;
    unsafe {
        let heap = |pages: u32| {
            let d = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32, pages * PAGE_SLOTS, D3D12_DESCRIPTOR_HEAP_FLAG_NONE.0 as u32, 0];
            let mut p = std::ptr::null_mut();
            let hr = dev_create_descriptor_heap_x(dev.as_raw(), &d, riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
            ID3D12DescriptorHeap::from_raw(p)
        };
        let (a, b) = (heap(100), heap(100));
        assert_eq!(own_counts(), (0, 1), "no slot used: one PC heap of ready pages, none of them taken");
        let at = |h: &ID3D12DescriptorHeap, k: u32| start(h.as_raw() as usize).unwrap() + k as u64 * SLOT as u64;
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let bytes = |at: u64| std::slice::from_raw_parts(at as *const u8, inc).to_vec();
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        // four views over the end of a page of `a`
        let (from, to) = (PAGE_SLOTS - 2, 3 * PAGE_SLOTS - 1);
        let mut textures = Vec::new();
        for k in 0..4 {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4 << k,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: view.Format,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex).expect("a texture");
            dev_create_srv_x(dev.as_raw(), tex.as_ref().unwrap().as_raw(), &view, at(&a, from + k));
            textures.push(tex);
        }
        let views: Vec<_> = (0..4).map(|k| bytes(slot(at(&a, from + k)).unwrap().pc_srv)).collect();
        assert!((1..4).all(|k| views[k] != views[0]), "four different views");
        assert_eq!(own_counts(), (2, 1), "the two pages with views");
        // to `b`, where the page ends after the first of them
        dev_copy_descriptors_simple_x(dev.as_raw(), 4, at(&b, to), at(&a, from), XBOX_EXTRA_CBV_SRV_UAV);
        for k in 0..4 {
            let s = slot(at(&b, to + k)).unwrap();
            assert_eq!(bytes(s.pc_srv), views[k as usize], "view {k} in the heap");
            assert_eq!(bytes(s.shared_srv), views[k as usize], "view {k} in the shared heap");
        }
        assert_eq!(own_counts(), (4, 1), "and two pages of the other heap");
        unregister(a.as_raw() as usize);
        assert_eq!(own_counts(), (2, 1), "a released heap gives its pages back");
        // more pages than were ready: the two given back are among them
        let c = heap(100);
        for p in 0..20 {
            let s = slot(at(&c, p * PAGE_SLOTS + PAGE_SLOTS - 2)).unwrap();
            let t = slot(at(&c, p * PAGE_SLOTS + 1)).unwrap();
            assert!(!views.contains(&bytes(s.pc_srv)) && !views.contains(&bytes(t.pc_srv)), "page {p} shows a view of the released heap");
        }
        assert_eq!(own_counts().0, 22);
        // a copy past a heap's end stops there
        let d = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32, 10, D3D12_DESCRIPTOR_HEAP_FLAG_NONE.0 as u32, 0];
        let mut p = std::ptr::null_mut();
        assert!(dev_create_descriptor_heap_x(dev.as_raw(), &d, riid, &mut p) >= 0);
        let small = ID3D12DescriptorHeap::from_raw(p);
        let last = slot(at(&small, 9)).unwrap().pc_srv;
        let past = bytes(last + 2 * inc as u64);
        dev_copy_descriptors_simple_x(dev.as_raw(), 4, at(&small, 8), at(&b, to), XBOX_EXTRA_CBV_SRV_UAV);
        assert_eq!((bytes(last), bytes(last + 2 * inc as u64)), (views[1].clone(), past));
        // slots for which there is no place: no heap, not one whose views would go past the PC heap's end
        let d = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32, 1 << 27, D3D12_DESCRIPTOR_HEAP_FLAG_NONE.0 as u32, 0];
        let mut p = std::ptr::null_mut();
        assert_eq!(dev_create_descriptor_heap_x(dev.as_raw(), &d, riid, &mut p), E_OUTOFMEMORY);
        assert!(p.is_null());
    }
}

#[test]
fn deferred_lazy_srv_and_copies_rewrite_on_materialization_and_null_on_release() {
    const CHILD: &str = "UCL_TEST_DEFERRED_SRV_REWRITE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::real::descriptor_heaps::tests::deferred_lazy_srv_and_copies_rewrite_on_materialization_and_null_on_release", "--nocapture"])
            .env(CHILD, "1")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use super::super::super::console_heap::{in_global, names_of, slot, start, GONE, SLOT};
    let Some(dev) = warp_device() else { return crate::gpu::recomp::runner::skip_test("no WARP device") };
    if crate::gpu::uma::get().is_none() {
        return crate::gpu::recomp::runner::skip_test("no UMA");
    }
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe {
        if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            return crate::gpu::recomp::runner::skip_test("WARP tiled tier < 2");
        }
    }
    let heap_iid = &ID3D12DescriptorHeap::IID as *const windows::core::GUID as *const GUID;
    let res_iid = &ID3D12Resource::IID as *const windows::core::GUID as *const GUID;
    unsafe {
        let heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| {
            let d = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32, 4, flags.0 as u32, 0];
            let mut p = std::ptr::null_mut();
            let hr = dev_create_descriptor_heap_x(dev.as_raw(), &d, heap_iid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
            ID3D12DescriptorHeap::from_raw(p)
        };
        let (cpu_only, visible) = (heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE));
        assert!(in_global(cpu_only.as_raw() as usize) && in_global(visible.as_raw() as usize));
        let (a, b) = (start(cpu_only.as_raw() as usize).unwrap(), start(visible.as_raw() as usize).unwrap());
        let c = b + SLOT as u64;
        let d = b + 2 * SLOT as u64;

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut raw = std::ptr::null_mut();
        let hr = super::super::super::vram::place_pages_with_reason(
            dev.as_raw(),
            0x5000_0000,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            Some(2 << 20),
            res_iid,
            &mut raw,
        )
        .expect("deferred placement");
        assert!(hr >= 0 && !raw.is_null(), "{hr:#x}");
        let placeholder = ID3D12Resource::from_raw(raw);
        let key = placeholder.as_raw() as usize;
        assert!(super::super::super::vram::is_deferred(key));
        assert!(super::super::super::vram::materialized_resource(key).is_none());
        let got_desc = placeholder.GetDesc();
        assert_eq!((got_desc.Width, got_desc.Height, got_desc.MipLevels), (512, 512, 10));
        // `placements` knows it from its placement on, by the title's object.
        assert!(super::super::super::placements::is_live(key), "deferred placeholder registered when placed");

        // A target placed later over its first page: newer, so the texture materializing
        // after it must not supersede it.
        let target_desc = D3D12_RESOURCE_DESC { Width: 64, Height: 64, MipLevels: 1, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..desc };
        let mut target: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &target_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut target).unwrap();
        let target = target.unwrap();
        let target_key = target.as_raw() as usize;
        let victims = super::super::super::placements::placed(
            target_key,
            0x5000_0000,
            (0x5000_0000, 0x5000_0000 + 0x1_0000),
            super::super::super::placements::Backing::Pages(dev.as_raw() as usize),
            super::super::super::placements::Kind::Target,
            &target_desc,
        );
        assert!(victims.is_empty(), "a sampled placeholder is not superseded");

        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 2, MipLevels: 5, ..Default::default() },
            },
        };
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, a);
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, b, a, XBOX_EXTRA_CBV_SRV_UAV);

        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let bytes = |at: u64| std::slice::from_raw_parts(at as *const u8, inc).to_vec();
        let (sa, sb, sc, sd) = (slot(a).unwrap(), slot(b).unwrap(), slot(c).unwrap(), slot(d).unwrap());
        let placeholder_view = bytes(sa.pc_srv);
        assert_eq!(bytes(sa.shared_srv), placeholder_view);
        assert_eq!(bytes(sb.shared_srv), placeholder_view);
        assert_eq!((names_of(&sa).0, names_of(&sb).0), (key, key));

        // Materialize and flush deferred SRV rewrites: both original and copied slots update.
        // (no real resource yet: its next upload is of all of it, whatever pages were written)
        assert!(super::super::super::vram::deferred_upload_whole(key));
        let real_res = super::super::super::vram::materialize_deferred(key, false, super::super::super::vram::MaterializeWhy::Upload).expect("materialize");
        assert!(!super::super::super::vram::deferred_upload_whole(key), "materialized by its upload: later uploads go by written pages");
        // its VA shows in the materialized-VA line (one reserved texture, its tiles from `Pages`)
        let va_line = super::super::super::vram::deferred_materialized_va_line().expect("materialized VA line");
        assert!(va_line.contains("1 reserved textures hold"), "{va_line}");
        assert_ne!(real_res.as_raw() as usize, key);
        assert!(!super::super::super::placements::is_superseded(target_key), "materializing later must not make the older texture supersede a newer target");
        assert!(!super::super::super::placements::is_live(real_res.as_raw() as usize), "the real resource is not a placement of its own");

        // While a pending shared-view epoch defers bulk rewrites of `a` and `b`, copying the
        // still-placeholder slot `a` into shared-heap slot `d` writes the real view immediately
        // (keeping NAMES on placeholder and dropping `d`'s tracked entry when eviction is off).
        let epoch = super::super::super::vram::reserve_shared_view_epoch();
        let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
        super::super::super::vram::attach_shared_view_epoch(epoch, receipt);
        super::super::super::vram::flush_deferred_srv_rewrites();
        assert_eq!(bytes(sa.pc_srv), placeholder_view, "pending epoch must keep slot a on placeholder");
        assert_eq!(bytes(sb.shared_srv), placeholder_view, "pending epoch must keep slot b on placeholder");

        dev_copy_descriptors_simple_x(dev.as_raw(), 1, d, a, XBOX_EXTRA_CBV_SRV_UAV);
        let real_view_d = bytes(sd.pc_srv);
        assert_ne!(real_view_d, placeholder_view, "copying from materialized deferred source must write real view immediately");
        assert_eq!(bytes(sd.shared_srv), real_view_d, "shared slot d must publish the real view immediately");
        assert_eq!(names_of(&sd).0, key, "NAMES on slot d must stay keyed on placeholder");
        assert!(!super::super::super::vram::is_srv_tracked_for_test(&sd), "slot d must drop its tracked entry when eviction is off");

        completed.store(1, std::sync::atomic::Ordering::Release);
        super::super::super::vram::flush_deferred_srv_rewrites();

        let real_view_a = bytes(sa.pc_srv);
        let real_view_b = bytes(sb.pc_srv);
        assert_ne!(real_view_a, placeholder_view, "slot a PC SRV must rewrite from placeholder to real resource");
        assert_eq!(real_view_d, real_view_a, "immediate copy into slot d must match flushed real view");
        assert_eq!(bytes(sa.shared_srv), real_view_a, "slot a shared SRV must match rewritten PC SRV");
        assert_eq!(real_view_b, real_view_a, "copied slot b must also rewrite to real resource");
        assert_eq!(bytes(sb.shared_srv), real_view_b, "copied slot b shared SRV must match rewritten PC SRV");
        assert_eq!((names_of(&sa).0, names_of(&sb).0), (key, key), "NAMES stays keyed on placeholder for release nulling");

        // New SRV created after materialization binds the real resource directly.
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, c);
        assert_eq!(bytes(sc.pc_srv), real_view_a, "post-materialization SRV binds real resource directly");
        assert_eq!(bytes(sc.shared_srv), real_view_a);
        assert_eq!(names_of(&sc).0, key);

        // Releasing placeholder nulls every shared-heap SRV (a, b, c, d) before real_res drops.
        drop(real_res);
        resource_ending(key);
        assert_eq!((names_of(&sa).0, names_of(&sb).0, names_of(&sc).0, names_of(&sd).0), (GONE, GONE, GONE, GONE));
        assert_ne!(bytes(sa.shared_srv), real_view_a);
        assert_ne!(bytes(sb.shared_srv), real_view_a);
        assert_ne!(bytes(sc.shared_srv), real_view_a);
        assert_ne!(bytes(sd.shared_srv), real_view_a);
        drop(placeholder);
        assert!(!super::super::super::vram::is_deferred(key));
        super::super::super::placements::gone(target_key);
        drop(target);
    }
}

#[test]
fn deferred_small_below_threshold_stays_on_placeholder_and_materializes_committed_with_srv_rewrites() {
    const CHILD: &str = "UCL_TEST_DEFERRED_SMALL_COMMITTED_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::real::descriptor_heaps::tests::deferred_small_below_threshold_stays_on_placeholder_and_materializes_committed_with_srv_rewrites",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env_remove("UCL_SRV_REWRITE_FULL_WAIT")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "512")
            .env("UCL_VRAM_DEFERRED_SMALL_MIN_KB", "64")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use super::super::super::console_heap::{in_global, names_of, slot, start, GONE, SLOT};
    let Some(dev) = warp_device() else { return crate::gpu::recomp::runner::skip_test("no WARP device") };
    if crate::gpu::uma::get().is_none() {
        return crate::gpu::recomp::runner::skip_test("no UMA");
    }
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe {
        if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            return crate::gpu::recomp::runner::skip_test("WARP tiled tier < 2");
        }
    }
    let heap_iid = &ID3D12DescriptorHeap::IID as *const windows::core::GUID as *const GUID;
    let res_iid = &ID3D12Resource::IID as *const windows::core::GUID as *const GUID;
    unsafe {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 128,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let console_bytes = Some(128 * 1024);

        // Baseline OFF: below-threshold 128 KiB texture is rejected with BelowThreshold.
        super::super::super::vram::DEFERRED_SMALL_MIN_BYTES_FOR_TEST.store(u64::MAX, std::sync::atomic::Ordering::SeqCst);
        let mut raw_off = std::ptr::null_mut();
        let err = super::super::super::vram::place_pages_with_reason(
            dev.as_raw(),
            0x5100_0000,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            console_bytes,
            res_iid,
            &mut raw_off,
        );
        assert_eq!(err, Err(super::super::super::title_textures::CommittedReason::BelowThreshold));
        assert!(raw_off.is_null());

        // Opt-in ON (`UCL_VRAM_DEFERRED_SMALL_MIN_KB=64`): same 128 KiB texture stays on the
        // 4x4 placeholder without touching `LEVEL_STATS[0]` or `placements`.
        super::super::super::vram::DEFERRED_SMALL_MIN_BYTES_FOR_TEST.store(0, std::sync::atomic::Ordering::SeqCst);
        let lazy_before = super::super::super::vram::lazy_level_live_count();

        let heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| {
            let d = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32, 4, flags.0 as u32, 0];
            let mut p = std::ptr::null_mut();
            let hr = dev_create_descriptor_heap_x(dev.as_raw(), &d, heap_iid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
            ID3D12DescriptorHeap::from_raw(p)
        };
        let (cpu_only, visible) = (heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE));
        assert!(in_global(cpu_only.as_raw() as usize) && in_global(visible.as_raw() as usize));
        let (a, b) = (start(cpu_only.as_raw() as usize).unwrap(), start(visible.as_raw() as usize).unwrap());
        let c = b + SLOT as u64;

        let mut raw = std::ptr::null_mut();
        let hr = super::super::super::vram::place_pages_with_reason(
            dev.as_raw(),
            0x5100_0000,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            console_bytes,
            res_iid,
            &mut raw,
        )
        .expect("small below-threshold texture must be deferred when opt-in is enabled");
        assert!(hr >= 0 && !raw.is_null(), "{hr:#x}");
        let placeholder = ID3D12Resource::from_raw(raw);
        let key = placeholder.as_raw() as usize;
        assert!(super::super::super::vram::is_deferred(key));
        assert!(super::super::super::vram::materialized_resource(key).is_none());
        assert_eq!(super::super::super::vram::lazy_level_live_count(), lazy_before, "small deferred must not bump LEVEL_STATS[0]");
        assert!(!super::super::super::placements::is_live(key), "small deferred->committed does not enter placements");
        // No texture on the title's pages: an aliasing barrier names it with the wildcard,
        // as any committed texture, and `title_textures` keeps format aliases of it in step.
        assert!(super::super::super::vram::is_small_deferred(key));
        assert!(!super::super::super::vram::is_placed_texture(key), "a small deferred texture must not count as placed");
        let got_desc = placeholder.GetDesc();
        assert_eq!((got_desc.Width, got_desc.Height, got_desc.MipLevels), (256, 128, 1));

        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, a);
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, b, a, XBOX_EXTRA_CBV_SRV_UAV);

        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let bytes = |at: u64| std::slice::from_raw_parts(at as *const u8, inc).to_vec();
        let (sa, sb, sc) = (slot(a).unwrap(), slot(b).unwrap(), slot(c).unwrap());
        let placeholder_view = bytes(sa.pc_srv);
        assert_eq!(bytes(sa.shared_srv), placeholder_view);
        assert_eq!(bytes(sb.shared_srv), placeholder_view);

        // Materialize directly as committed: must skip CreateReservedResource and keep
        // LEVEL_STATS[0] unchanged while rewriting all tracked SRVs.
        // Materialized by a view, not an upload: its new memory holds what it held, so its next
        // upload is of all of it even when only a few pages were written.
        assert!(super::super::super::vram::deferred_upload_whole(key));
        let real_res = super::super::super::vram::materialize_deferred(key, false, super::super::super::vram::MaterializeWhy::View).expect("materialize committed");
        assert!(super::super::super::vram::deferred_upload_whole(key), "materialized by a view: the next upload is whole");
        super::super::super::vram::deferred_uploaded_whole(key);
        assert!(!super::super::super::vram::deferred_upload_whole(key));
        let real_key = real_res.as_raw() as usize;
        assert_ne!(real_key, key);
        assert_eq!(super::super::super::vram::materialized_is_reserved(key), Some(false), "small texture must materialize directly as committed");
        assert!(!super::super::super::vram::has_lazy_levels(key) && !super::super::super::vram::has_lazy_levels(real_key));
        assert_eq!(super::super::super::vram::lazy_level_live_count(), lazy_before, "committed materialization must not bump LEVEL_STATS[0]");

        // Production default zero-wait flush returns promptly when a shared-view submission
        // is in flight, leaving both slots on the placeholder until the receipt completes.
        let epoch = super::super::super::vram::reserve_shared_view_epoch();
        let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
        super::super::super::vram::attach_shared_view_epoch(epoch, receipt);
        let flush_t0 = std::time::Instant::now();
        super::super::super::vram::flush_deferred_srv_rewrites();
        let busy_elapsed = flush_t0.elapsed();
        assert!(
            busy_elapsed < std::time::Duration::from_millis(100),
            "default flush_deferred_srv_rewrites must return promptly while not quiet (took {busy_elapsed:?})"
        );
        assert_eq!(bytes(sa.pc_srv), placeholder_view, "slot a PC SRV stays on placeholder while busy");
        assert_eq!(bytes(sa.shared_srv), placeholder_view, "slot a shared SRV stays on placeholder while busy");
        assert_eq!(bytes(sb.pc_srv), placeholder_view, "slot b PC SRV stays on placeholder while busy");
        assert_eq!(bytes(sb.shared_srv), placeholder_view, "slot b shared SRV stays on placeholder while busy");
        let busy_summary = super::super::super::vram::deferred_lazy_summary().expect("deferred summary while busy");
        assert!(
            busy_summary.contains("1 not quiet;") && busy_summary.contains("1 textures waiting"),
            "busy flush summary must report waiting texture: {busy_summary}"
        );

        std::thread::sleep(std::time::Duration::from_millis(20));
        completed.store(1, std::sync::atomic::Ordering::Release);
        super::super::super::vram::flush_deferred_srv_rewrites();

        let real_view_a = bytes(sa.pc_srv);
        assert_ne!(real_view_a, placeholder_view, "slot a SRV must rewrite to committed resource");
        assert_eq!(bytes(sa.shared_srv), real_view_a);
        assert_eq!(bytes(sb.pc_srv), real_view_a, "copied slot b must rewrite to committed resource");
        assert_eq!(bytes(sb.shared_srv), real_view_a);

        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, c);
        assert_eq!(bytes(sc.pc_srv), real_view_a);
        assert_eq!(bytes(sc.shared_srv), real_view_a);

        let summary = super::super::super::vram::deferred_lazy_summary().expect("deferred summary");
        assert!(summary.contains("small->committed: live 0 never-mat"), "{summary}");
        assert!(summary.contains("+ 1 committed ("), "{summary}");
        assert!(summary.contains("committed by: upload 0, barrier 0, barrier-read-only 0, copy 0, view 1,"), "small materializations are counted with the small ones: {summary}");
        assert!(summary.contains("; materialized by: upload 0,"), "and not with the large ones: {summary}");
        assert!(
            super::super::super::vram::deferred_small_committed_bytes_for(dev.as_raw() as usize) >= 128 * 1024,
            "memory_report counts the committed resource of a materialized small texture"
        );
        assert!(summary.contains("srv-rewrite flushes 2"), "{summary}");
        assert!(summary.contains("1 not quiet;") && summary.contains("0 textures waiting"), "{summary}");
        assert!(!summary.contains("max waited 0 ms"), "waited rewrite must report non-zero max waited: {summary}");

        drop(real_res);
        resource_ending(key);
        assert_eq!((names_of(&sa).0, names_of(&sb).0, names_of(&sc).0), (GONE, GONE, GONE));
        drop(placeholder);
        assert!(!super::super::super::vram::is_deferred(key));
    }
}

#[test]
fn deferred_lazy_srv_stays_tracked_after_materialization_under_local_budget() {
    const CHILD: &str = "UCL_TEST_DEFERRED_LAZY_REFUSED_TRACK_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::real::descriptor_heaps::tests::deferred_lazy_srv_stays_tracked_after_materialization_under_local_budget",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env_remove("UCL_TEXTURE_BUDGET_EVICT")
            .env_remove("UCL_SRV_REWRITE_FULL_WAIT")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_REFUSED_MIP_CLAMP", "1")
            .env("UCL_LOCAL_BUDGET", "4096")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use super::super::super::console_heap::{in_global, slot, start, SLOT};
    let Some(dev) = warp_device() else { return crate::gpu::recomp::runner::skip_test("no WARP device") };
    if crate::gpu::uma::get().is_none() {
        return crate::gpu::recomp::runner::skip_test("no UMA");
    }
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe {
        if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            return crate::gpu::recomp::runner::skip_test("WARP tiled tier < 2");
        }
    }
    assert!(super::super::super::vram::refused_mip_clamp_enabled());
    assert!(super::super::super::vram::local_budget_any_active());
    assert!(!super::super::super::vram::budget_evict_enabled());

    let heap_iid = &ID3D12DescriptorHeap::IID as *const windows::core::GUID as *const GUID;
    let res_iid = &ID3D12Resource::IID as *const windows::core::GUID as *const GUID;
    unsafe {
        let heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| {
            let d = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32, 4, flags.0 as u32, 0];
            let mut p = std::ptr::null_mut();
            let hr = dev_create_descriptor_heap_x(dev.as_raw(), &d, heap_iid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
            ID3D12DescriptorHeap::from_raw(p)
        };
        let (cpu_only, visible) = (heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE));
        assert!(in_global(cpu_only.as_raw() as usize) && in_global(visible.as_raw() as usize));
        let (a, b) = (start(cpu_only.as_raw() as usize).unwrap(), start(visible.as_raw() as usize).unwrap());
        let c = b + SLOT as u64;
        let d = b + 2 * SLOT as u64;

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut raw = std::ptr::null_mut();
        let hr = super::super::super::vram::place_pages_with_reason(
            dev.as_raw(),
            0x5200_0000,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            Some(2 << 20),
            res_iid,
            &mut raw,
        )
        .expect("deferred placement");
        assert!(hr >= 0 && !raw.is_null(), "{hr:#x}");
        let placeholder = ID3D12Resource::from_raw(raw);
        let key = placeholder.as_raw() as usize;

        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 10, ..Default::default() },
            },
        };
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, a);
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, b, a, XBOX_EXTRA_CBV_SRV_UAV);

        let (sa, sb, sc, sd) = (slot(a).unwrap(), slot(b).unwrap(), slot(c).unwrap(), slot(d).unwrap());
        let real_res = super::super::super::vram::materialize_deferred(key, false, super::super::super::vram::MaterializeWhy::Upload).expect("materialize");
        assert!(super::super::super::vram::has_lazy_levels(key));

        // While bulk rewrite of a/b is paused by an in-flight epoch, direct real-view copy into d
        // must keep d tracked under active refused-mip clamp + local budget.
        let epoch = super::super::super::vram::reserve_shared_view_epoch();
        let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
        super::super::super::vram::attach_shared_view_epoch(epoch, receipt);
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, d, a, XBOX_EXTRA_CBV_SRV_UAV);
        assert!(
            super::super::super::vram::is_srv_tracked_for_test(&sd),
            "direct copy of materialized lazy-level texture must remain tracked under local budget"
        );

        // Flushing deferred rewrites must also keep slots a and b in TRACKED_SRVS so subsequent
        // refused_min_mip clamp/unclamp passes can rewrite them.
        completed.store(1, std::sync::atomic::Ordering::Release);
        super::super::super::vram::flush_deferred_srv_rewrites();
        assert!(
            super::super::super::vram::is_srv_tracked_for_test(&sa),
            "slot a must remain in TRACKED_SRVS after materialization rewrite"
        );
        assert!(
            super::super::super::vram::is_srv_tracked_for_test(&sb),
            "slot b must remain in TRACKED_SRVS after materialization rewrite"
        );

        // Fresh post-materialization SRV in slot c must also enter TRACKED_SRVS.
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, c);
        assert!(
            super::super::super::vram::is_srv_tracked_for_test(&sc),
            "post-materialization SRV of lazy-level texture must be tracked under local budget"
        );

        // Overwriting slot d clears its tracked entry; releasing placeholder clears a/b/c.
        let null_buf = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_buf, d);
        assert!(!super::super::super::vram::is_srv_tracked_for_test(&sd), "slot overwrite must clear tracked entry");

        drop(real_res);
        resource_ending(key);
        drop(placeholder);
        assert!(!super::super::super::vram::is_srv_tracked_for_test(&sa), "release must clear slot a");
        assert!(!super::super::super::vram::is_srv_tracked_for_test(&sb), "release must clear slot b");
        assert!(!super::super::super::vram::is_srv_tracked_for_test(&sc), "release must clear slot c");
    }
}

fn run_dead_texture_test_child(child_env: &str, test_name: &str) -> bool {
    if std::env::var_os(child_env).is_some() {
        return true;
    }
    let full = format!("hle::d3d12x::real::descriptor_heaps::tests::{test_name}");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &full, "--nocapture"])
        .env(child_env, "1")
        .env("UCL_TEXTURE_LEVEL_PAGES", "1")
        .env("UCL_VRAM_DEFERRED_LAZY", "1")
        .env("UCL_RELEASE_DEAD_TEXTURES", "1")
        .output()
        .unwrap();
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    false
}

unsafe fn dead_test_setup_env() -> Option<(ID3D12Device, ID3D12DescriptorHeap, u64, u32)> {
    let dev = warp_device()?;
    if crate::gpu::uma::get().is_none() {
        return None;
    }
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
        || opts.ResourceHeapTier.0 < 2
        || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
    {
        return None;
    }
    let heap_iid = &ID3D12DescriptorHeap::IID as *const windows::core::GUID as *const GUID;
    let d = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 as u32, 0];
    let mut p = std::ptr::null_mut();
    let hr = dev_create_descriptor_heap_x(dev.as_raw(), &d, heap_iid, &mut p);
    assert!(hr >= 0 && !p.is_null(), "{hr:#x}");
    let visible = ID3D12DescriptorHeap::from_raw(p);
    assert!(super::super::super::console_heap::in_global(visible.as_raw() as usize));
    let base = super::super::super::console_heap::start(visible.as_raw() as usize).unwrap();
    let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    Some((dev, visible, base, inc))
}

fn dead_test_tex_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512,
        Height: 512,
        DepthOrArraySize: 1,
        MipLevels: 10,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    }
}

fn dead_test_srv_desc(desc: &D3D12_RESOURCE_DESC) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 2, MipLevels: 5, ..Default::default() },
        },
    }
}

unsafe fn dead_test_place_deferred(dev: &ID3D12Device, va: usize, desc: &D3D12_RESOURCE_DESC) -> (ID3D12Resource, usize) {
    let res_iid = &ID3D12Resource::IID as *const windows::core::GUID as *const GUID;
    let mut raw = std::ptr::null_mut();
    let hr = super::super::super::vram::place_pages_with_reason(
        dev.as_raw(),
        va,
        desc,
        D3D12_RESOURCE_STATE_COMMON.0 as u32,
        std::ptr::null(),
        Some(2 << 20),
        res_iid,
        &mut raw,
    )
    .expect("deferred placement");
    assert!(hr >= 0 && !raw.is_null(), "{hr:#x}");
    let placeholder = ID3D12Resource::from_raw(raw);
    let key = placeholder.as_raw() as usize;
    assert!(super::super::super::vram::is_deferred(key));
    (placeholder, key)
}

unsafe fn dead_test_committed(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
    let small = D3D12_RESOURCE_DESC { Width: 64, Height: 64, MipLevels: 1, ..*desc };
    let mut res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &small,
        D3D12_RESOURCE_STATE_COMMON,
        None,
        &mut res,
    )
    .unwrap();
    res.unwrap()
}

#[test]
fn dead_texture_comeback_restores_unchanged_views() {
    if !run_dead_texture_test_child("UCL_TEST_DEAD_RESTORE_UNCHANGED", "dead_texture_comeback_restores_unchanged_views") {
        return;
    }
    use super::super::super::console_heap::{names_of, slot, GONE, SLOT};
    use super::super::super::vram::{dead_textures, flush_deferred_srv_rewrites, materialize_deferred, MaterializeWhy};
    unsafe {
        let Some((dev, _visible, base, inc)) = dead_test_setup_env() else {
            return crate::gpu::recomp::runner::skip_test("no WARP tiled tier >= 2 / UMA");
        };
        let bytes = |at: u64| std::slice::from_raw_parts(at as *const u8, inc as usize).to_vec();
        let (a, b, c, ref_slot) = (base, base + SLOT as u64, base + 2 * SLOT as u64, base + 3 * SLOT as u64);
        let (sa, sb, sc, sref) = (slot(a).unwrap(), slot(b).unwrap(), slot(c).unwrap(), slot(ref_slot).unwrap());
        let desc = dead_test_tex_desc();
        let view = dead_test_srv_desc(&desc);
        let (placeholder, key) = dead_test_place_deferred(&dev, 0x5100_0000, &desc);

        // Slot a: pre-materialization SRV.
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, a);
        let real_1 = materialize_deferred(key, false, MaterializeWhy::Upload).expect("materialize 1");
        flush_deferred_srv_rewrites();
        // Slot b: post-materialization SRV; slot c: post-materialization copy.
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, b);
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, c, b, XBOX_EXTRA_CBV_SRV_UAV);
        assert!(super::super::super::vram::is_srv_tracked_for_test(&sa));
        assert!(super::super::super::vram::is_srv_tracked_for_test(&sb));
        assert!(super::super::super::vram::is_srv_tracked_for_test(&sc));
        drop(real_1);

        let before = dead_textures::stats_for_test();
        let (ended_real, nulled) = dead_textures::end_for_test(key, D3D12_RESOURCE_STATE_COMMON.0 as u32).expect("end dead texture");
        assert_eq!(nulled, 3);
        let null_view_a = bytes(sa.shared_srv);
        let null_view_b = bytes(sb.shared_srv);
        let null_view_c = bytes(sc.shared_srv);
        assert_eq!((names_of(&sa).0, names_of(&sb).0, names_of(&sc).0), (GONE, GONE, GONE));

        // Comeback: keep `ended_real` alive so the new resource is guaranteed distinct.
        let real_2 = materialize_deferred(key, false, MaterializeWhy::Upload).expect("materialize 2");
        assert_ne!(real_2.as_raw(), ended_real.as_raw());
        flush_deferred_srv_rewrites();
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, ref_slot);
        let expected = bytes(sref.shared_srv);
        assert_ne!(expected, null_view_a);
        assert_ne!(expected, null_view_b);
        assert_ne!(expected, null_view_c);
        assert_eq!((names_of(&sa).0, names_of(&sb).0, names_of(&sc).0), (key, key, key));
        assert_eq!(bytes(sa.shared_srv), expected);
        assert_eq!(bytes(sb.shared_srv), expected);
        assert_eq!(bytes(sc.shared_srv), expected);
        let after = dead_textures::stats_for_test();
        assert_eq!(after[2] - before[2], 1, "came back count");
        assert_eq!(after[4] - before[4], 3, "views restored count");
        drop(ended_real);
        drop(real_2);
        drop(placeholder);
    }
}

#[test]
fn dead_texture_comeback_leaves_rewritten_slots_as_title_left_them() {
    if !run_dead_texture_test_child("UCL_TEST_DEAD_RESTORE_REWRITE", "dead_texture_comeback_leaves_rewritten_slots_as_title_left_them") {
        return;
    }
    use super::super::super::console_heap::{names_of, slot, GONE, SLOT};
    use super::super::super::vram::{dead_textures, flush_deferred_srv_rewrites, materialize_deferred, MaterializeWhy};
    unsafe {
        let Some((dev, _visible, base, inc)) = dead_test_setup_env() else {
            return crate::gpu::recomp::runner::skip_test("no WARP tiled tier >= 2 / UMA");
        };
        let bytes = |at: u64| std::slice::from_raw_parts(at as *const u8, inc as usize).to_vec();
        let (a, b, c, ref_slot) = (base, base + SLOT as u64, base + 2 * SLOT as u64, base + 3 * SLOT as u64);
        let (sa, sb, sc, sref) = (slot(a).unwrap(), slot(b).unwrap(), slot(c).unwrap(), slot(ref_slot).unwrap());
        let desc = dead_test_tex_desc();
        let view = dead_test_srv_desc(&desc);
        let (placeholder, key) = dead_test_place_deferred(&dev, 0x5200_0000, &desc);
        let other = dead_test_committed(&dev, &desc);
        let other_key = other.as_raw() as usize;

        let real_1 = materialize_deferred(key, false, MaterializeWhy::Upload).expect("materialize 1");
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, a);
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, b);
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, c);
        drop(real_1);

        let before = dead_textures::stats_for_test();
        let (ended_real, nulled) = dead_textures::end_for_test(key, D3D12_RESOURCE_STATE_COMMON.0 as u32).expect("end dead texture");
        assert_eq!(nulled, 3);
        assert_eq!((names_of(&sa).0, names_of(&sb).0, names_of(&sc).0), (GONE, GONE, GONE));

        // While ended, rewrite b to `other` and c to a null SRV.
        let other_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        dev_create_srv_x(dev.as_raw(), other.as_raw(), &other_view, b);
        let expected_b = bytes(sb.shared_srv);
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &view, c);
        let expected_c = bytes(sc.shared_srv);
        assert_eq!(names_of(&sb).0, other_key);
        assert_eq!(names_of(&sc).0, 0);

        let real_2 = materialize_deferred(key, false, MaterializeWhy::Upload).expect("materialize 2");
        flush_deferred_srv_rewrites();
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, ref_slot);
        let expected_a = bytes(sref.shared_srv);

        assert_eq!(names_of(&sa).0, key);
        assert_eq!(bytes(sa.shared_srv), expected_a);
        assert_eq!(names_of(&sb).0, other_key);
        assert_eq!(bytes(sb.shared_srv), expected_b);
        assert_eq!(names_of(&sc).0, 0);
        assert_eq!(bytes(sc.shared_srv), expected_c);
        let after = dead_textures::stats_for_test();
        assert_eq!(after[2] - before[2], 1);
        assert_eq!(after[4] - before[4], 1, "only untouched slot a restored");
        drop(ended_real);
        drop(real_2);
        drop(placeholder);
        drop(other);
    }
}

#[test]
fn dead_texture_comeback_leaves_copied_over_slots_as_title_left_them() {
    if !run_dead_texture_test_child("UCL_TEST_DEAD_RESTORE_COPY", "dead_texture_comeback_leaves_copied_over_slots_as_title_left_them") {
        return;
    }
    use super::super::super::console_heap::{names_of, slot, GONE, SLOT};
    use super::super::super::vram::{dead_textures, flush_deferred_srv_rewrites, materialize_deferred, MaterializeWhy};
    unsafe {
        let Some((dev, _visible, base, inc)) = dead_test_setup_env() else {
            return crate::gpu::recomp::runner::skip_test("no WARP tiled tier >= 2 / UMA");
        };
        let bytes = |at: u64| std::slice::from_raw_parts(at as *const u8, inc as usize).to_vec();
        let (a, b, c, f, g, src_other, src_null, ref_slot) = (
            base,
            base + SLOT as u64,
            base + 2 * SLOT as u64,
            base + 3 * SLOT as u64,
            base + 4 * SLOT as u64,
            base + 5 * SLOT as u64,
            base + 6 * SLOT as u64,
            base + 7 * SLOT as u64,
        );
        let (sa, sb, sc, sf, sg, sref) = (
            slot(a).unwrap(),
            slot(b).unwrap(),
            slot(c).unwrap(),
            slot(f).unwrap(),
            slot(g).unwrap(),
            slot(ref_slot).unwrap(),
        );
        let desc = dead_test_tex_desc();
        let view = dead_test_srv_desc(&desc);
        let (tex_a, key_a) = dead_test_place_deferred(&dev, 0x5300_0000, &desc);
        let (tex_b, key_b) = dead_test_place_deferred(&dev, 0x5400_0000, &desc);
        let other = dead_test_committed(&dev, &desc);
        let other_key = other.as_raw() as usize;
        let other_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        dev_create_srv_x(dev.as_raw(), other.as_raw(), &other_view, src_other);
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &view, src_null);

        let real_a1 = materialize_deferred(key_a, false, MaterializeWhy::Upload).expect("materialize A1");
        let real_b1 = materialize_deferred(key_b, false, MaterializeWhy::Upload).expect("materialize B1");
        dev_create_srv_x(dev.as_raw(), tex_a.as_raw(), &view, a);
        dev_create_srv_x(dev.as_raw(), tex_a.as_raw(), &view, b);
        dev_create_srv_x(dev.as_raw(), tex_a.as_raw(), &view, c);
        dev_create_srv_x(dev.as_raw(), tex_a.as_raw(), &view, f);
        dev_create_srv_x(dev.as_raw(), tex_b.as_raw(), &view, g);
        drop(real_a1);
        drop(real_b1);

        let before = dead_textures::stats_for_test();
        let (ended_a, nulled_a) = dead_textures::end_for_test(key_a, D3D12_RESOURCE_STATE_COMMON.0 as u32).expect("end A");
        let (ended_b, nulled_b) = dead_textures::end_for_test(key_b, D3D12_RESOURCE_STATE_COMMON.0 as u32).expect("end B");
        assert_eq!((nulled_a, nulled_b), (4, 1));
        assert_eq!((names_of(&sa).0, names_of(&sb).0, names_of(&sc).0, names_of(&sf).0, names_of(&sg).0), (GONE, GONE, GONE, GONE, GONE));

        // Copy live `other` into b, null into c, and B's GONE slot g into f.
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, b, src_other, XBOX_EXTRA_CBV_SRV_UAV);
        let expected_b = bytes(sb.shared_srv);
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, c, src_null, XBOX_EXTRA_CBV_SRV_UAV);
        let expected_c = bytes(sc.shared_srv);
        dev_copy_descriptors_simple_x(dev.as_raw(), 1, f, g, XBOX_EXTRA_CBV_SRV_UAV);
        let null_f = bytes(sf.shared_srv);
        assert_eq!((names_of(&sb).0, names_of(&sc).0, names_of(&sf).0), (other_key, 0, GONE));

        // Bringing A back restores only a; b, c, and f stay as the title left them.
        let real_a2 = materialize_deferred(key_a, false, MaterializeWhy::Upload).expect("materialize A2");
        flush_deferred_srv_rewrites();
        dev_create_srv_x(dev.as_raw(), tex_a.as_raw(), &view, ref_slot);
        let expected_a = bytes(sref.shared_srv);
        assert_eq!(names_of(&sa).0, key_a);
        assert_eq!(bytes(sa.shared_srv), expected_a);
        assert_eq!(names_of(&sb).0, other_key);
        assert_eq!(bytes(sb.shared_srv), expected_b);
        assert_eq!(names_of(&sc).0, 0);
        assert_eq!(bytes(sc.shared_srv), expected_c);
        assert_eq!(names_of(&sf).0, GONE);
        assert_eq!(bytes(sf.shared_srv), null_f);
        let mid = dead_textures::stats_for_test();
        assert_eq!(mid[2] - before[2], 1);
        assert_eq!(mid[4] - before[4], 1, "only slot a restored on A comeback");

        // Bringing B back now restores both g and the copied slot f to B's new resource.
        let real_b2 = materialize_deferred(key_b, false, MaterializeWhy::Upload).expect("materialize B2");
        flush_deferred_srv_rewrites();
        dev_create_srv_x(dev.as_raw(), tex_b.as_raw(), &view, ref_slot);
        let expected_b2 = bytes(sref.shared_srv);
        assert_eq!((names_of(&sg).0, names_of(&sf).0), (key_b, key_b));
        assert_eq!(bytes(sg.shared_srv), expected_b2);
        assert_eq!(bytes(sf.shared_srv), expected_b2);
        let after = dead_textures::stats_for_test();
        assert_eq!(after[2] - mid[2], 1);
        assert_eq!(after[4] - mid[4], 2, "slots g and f restored on B comeback");
        drop(ended_a);
        drop(ended_b);
        drop(real_a2);
        drop(real_b2);
        drop(tex_a);
        drop(tex_b);
        drop(other);
    }
}

#[test]
fn dead_texture_ended_twice_restores_cleanly_without_growth() {
    if !run_dead_texture_test_child("UCL_TEST_DEAD_RESTORE_TWICE", "dead_texture_ended_twice_restores_cleanly_without_growth") {
        return;
    }
    use super::super::super::console_heap::{names_of, slot, GONE, SLOT};
    use super::super::super::vram::{dead_textures, flush_deferred_srv_rewrites, materialize_deferred, tracked_srv_count_for_test, MaterializeWhy};
    unsafe {
        let Some((dev, _visible, base, inc)) = dead_test_setup_env() else {
            return crate::gpu::recomp::runner::skip_test("no WARP tiled tier >= 2 / UMA");
        };
        let bytes = |at: u64| std::slice::from_raw_parts(at as *const u8, inc as usize).to_vec();
        let (a, ref_slot) = (base, base + SLOT as u64);
        let (sa, sref) = (slot(a).unwrap(), slot(ref_slot).unwrap());
        let desc = dead_test_tex_desc();
        let view = dead_test_srv_desc(&desc);
        let (placeholder, key) = dead_test_place_deferred(&dev, 0x5500_0000, &desc);

        let real_1 = materialize_deferred(key, false, MaterializeWhy::Upload).expect("materialize 1");
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, a);
        assert_eq!(tracked_srv_count_for_test(key), 1);
        drop(real_1);

        let s0 = dead_textures::stats_for_test();
        let (ended_1, nulled_1) = dead_textures::end_for_test(key, D3D12_RESOURCE_STATE_COMMON.0 as u32).expect("end 1");
        assert_eq!(nulled_1, 1);
        assert_eq!(names_of(&sa).0, GONE);
        let null_1 = bytes(sa.shared_srv);

        let real_2 = materialize_deferred(key, false, MaterializeWhy::Upload).expect("materialize 2");
        flush_deferred_srv_rewrites();
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, ref_slot);
        let expected_2 = bytes(sref.shared_srv);
        assert_ne!(expected_2, null_1);
        assert_eq!(names_of(&sa).0, key);
        assert_eq!(bytes(sa.shared_srv), expected_2);
        let s1 = dead_textures::stats_for_test();
        assert_eq!((s1[2] - s0[2], s1[4] - s0[4]), (1, 1));
        assert_eq!(tracked_srv_count_for_test(key), 2, "slot a + reference slot");
        drop(real_2);

        // End a second time, then come back again (overwrite ref_slot with null first so only slot a remains).
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &view, ref_slot);
        assert_eq!(tracked_srv_count_for_test(key), 1);
        let (ended_2, nulled_2) = dead_textures::end_for_test(key, D3D12_RESOURCE_STATE_COMMON.0 as u32).expect("end 2");
        assert_eq!(nulled_2, 1);
        assert_eq!(names_of(&sa).0, GONE);
        let null_2 = bytes(sa.shared_srv);

        let real_3 = materialize_deferred(key, false, MaterializeWhy::Upload).expect("materialize 3");
        flush_deferred_srv_rewrites();
        dev_create_srv_x(dev.as_raw(), placeholder.as_raw(), &view, ref_slot);
        let expected_3 = bytes(sref.shared_srv);
        assert_ne!(expected_3, null_2);
        assert_eq!(names_of(&sa).0, key);
        assert_eq!(bytes(sa.shared_srv), expected_3);
        let s2 = dead_textures::stats_for_test();
        assert_eq!((s2[2] - s1[2], s2[4] - s1[4]), (1, 1));
        // Remove scratch ref_slot and verify tracked count for `key` is still exactly 1.
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &view, ref_slot);
        assert_eq!(tracked_srv_count_for_test(key), 1, "ended twice must not grow tracked SRVs");
        drop(ended_1);
        drop(ended_2);
        drop(real_3);
        drop(placeholder);
    }
}

/// `#4153` A2: with `UCL_RELEASE_DEAD_SMALL_TEXTURES=1`, a dead `prefer_committed` deferred texture
/// unmaterializes (dropping `deferred_small_committed_bytes_for` to 0 and returning its driver
/// resource through `late_release`), nulls its shared-heap SRV, and on comeback *without* any new
/// CPU WriteWatch write re-uploads the full texture so GPU texels still match `0xA7`.
#[test]
fn dead_small_committed_comeback_reuploads_texels_and_drops_bytes() {
    const CHILD: &str = "UCL_TEST_DEAD_SMALL_COMEBACK";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::real::descriptor_heaps::tests::dead_small_committed_comeback_reuploads_texels_and_drops_bytes",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "512")
            .env("UCL_VRAM_DEFERRED_SMALL_MIN_KB", "64")
            .env("UCL_RELEASE_DEAD_TEXTURES", "1")
            .env("UCL_RELEASE_DEAD_SMALL_TEXTURES", "1")
            .env("UCL_LATE_RELEASE", "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use super::super::super::console_heap::{names_of, slot, GONE, SLOT};
    use super::super::super::title_textures;
    use super::super::super::vram::{self, dead_textures};
    use crate::gpu::texture;
    use crate::hle::xg;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    let _vram_guard = vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let Some((dev, _visible, srv_base, inc)) = dead_test_setup_env() else {
            return crate::gpu::recomp::runner::skip_test("no WARP tiled tier >= 2 / UMA");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let Some(uma) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no UMA");
        };
        let Some(base) = uma.alloc(4usize << 20, 0x1_0000).map(|p| p as usize) else {
            return crate::gpu::recomp::runner::skip_test("UMA alloc failed");
        };
        let dev_key = dev.as_raw() as usize;
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const GUID;
        let console_desc = |w: u64, h: u32| {
            let mut d = [0u8; 0x38];
            d[0..4].copy_from_slice(&3u32.to_le_bytes()); // TEXTURE2D
            d[0x10..0x18].copy_from_slice(&w.to_le_bytes());
            d[0x18..0x1c].copy_from_slice(&h.to_le_bytes());
            d[0x1c..0x1e].copy_from_slice(&1u16.to_le_bytes());
            d[0x1e..0x20].copy_from_slice(&1u16.to_le_bytes());
            d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes()); // R8G8B8A8_UNORM
            d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
            d[0x2c..0x30].copy_from_slice(&0x109u32.to_le_bytes());
            d
        };
        let write_tiled = |va: usize, desc: &[u8; 0x38], seed: u8| {
            let tex = xg::Texture::new(desc).unwrap();
            let s = tex.texels().unwrap();
            let bytes = std::slice::from_raw_parts_mut(va as *mut u8, tex.size() as usize);
            bytes.fill(0);
            for (m, l) in s.chain.levels.iter().enumerate() {
                let pat: Vec<u8> = (0..l.width * l.height * s.bpe as usize)
                    .map(|k| seed.wrapping_add((k * 13) as u8))
                    .collect();
                s.chain.tile_level(bytes, m, 0, &pat);
            }
        };
        let read_sub = |r: &ID3D12Resource| -> Vec<u8> {
            let rd = r.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
            dev.GetCopyableFootprints(&rd, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: total,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb,
            )
            .unwrap();
            let rb = rb.unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&rb),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(r),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            title_textures::own_work(|| {
                vram::before_execute(&queue);
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&dev, &queue).unwrap();
            });
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
            for y in 0..rows as usize {
                out.extend_from_slice(std::slice::from_raw_parts(
                    (p as *const u8).add(y * fp.Footprint.RowPitch as usize),
                    row_bytes as usize,
                ));
            }
            rb.Unmap(0, None);
            out
        };

        // `P`: 256x128 RGBA8 (128 KiB -> prefer_committed deferred texture).
        let p_desc = console_desc(256, 128);
        let mut p_raw = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            base as u64,
            p_desc.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut p_raw,
        );
        assert!(hr >= 0 && !p_raw.is_null(), "CreatePlacedResourceX(P) failed: {hr:#x}");
        let p_res = ID3D12Resource::from_raw(p_raw);
        let p_key = p_res.as_raw() as usize;
        assert!(vram::is_small_deferred(p_key), "expected prefer_committed small deferred texture");

        let p_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        let (srv_a, srv_ref) = (srv_base, srv_base + SLOT as u64);
        let (sa, sref) = (slot(srv_a).unwrap(), slot(srv_ref).unwrap());
        let bytes_at = |at: u64| std::slice::from_raw_parts(at as *const u8, inc as usize).to_vec();
        dev_create_srv_x(dev.as_raw(), p_res.as_raw(), &p_srv_desc, srv_a);

        // First upload materializes `P` as committed and fills exact `0xA7` texels.
        write_tiled(base, &p_desc, 0xA7);
        let want_a7 = title_textures::subresources(base, &xg::Texture::new(&p_desc).unwrap()).swap_remove(0).data;
        title_textures::refresh(queue.as_raw());
        vram::flush_deferred_srv_rewrites();
        assert_eq!(vram::materialized_is_reserved(p_key), Some(false), "must be committed");
        assert!(vram::deferred_small_committed_bytes_for(dev_key) >= 128 * 1024);
        let real_1 = vram::materialized_resource(p_key).expect("materialized 1");
        assert_eq!(read_sub(&real_1), want_a7, "initial upload texels must match");
        drop(real_1);

        // Different-range placement `Q` (256x256, 256 KiB) supersedes `P`.
        let q_desc = console_desc(256, 256);
        let mut q_raw = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            base as u64,
            q_desc.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut q_raw,
        );
        assert!(hr >= 0 && !q_raw.is_null(), "CreatePlacedResourceX(Q) failed: {hr:#x}");
        let q_res = ID3D12Resource::from_raw(q_raw);
        let q_key = q_res.as_raw() as usize;

        assert!(
            title_textures::covered_for_dead_textures(Some(p_key), false).is_empty(),
            "sub-switch off must not select non-placed prefer_committed entry"
        );
        assert_eq!(
            title_textures::covered_for_dead_textures(Some(p_key), true).len(),
            1,
            "sub-switch on must select shadowed prefer_committed entry"
        );

        // End `P`: committed bytes MUST drop to 0 and SRV slot becomes GONE.
        let (ended_real, nulled) = dead_textures::end_for_test(p_key, D3D12_RESOURCE_STATE_COMMON.0 as u32)
            .expect("end dead small committed texture");
        assert_eq!(nulled, 1);
        assert_eq!(names_of(&sa).0, GONE);
        assert_eq!(vram::deferred_small_committed_bytes_for(dev_key), 0, "committed bytes must fall to 0");
        super::super::super::late_release::hold_owned_resource(ended_real);
        super::super::super::late_release::drain_known(true);
        assert_eq!(super::super::super::late_release::held_bytes_for(dev_key), 0);

        // Comeback WITHOUT modifying CPU memory (base still holds 0xA7, no new WriteWatch dirty).
        title_textures::forget(q_key);
        drop(q_res);
        title_textures::refresh(queue.as_raw());
        vram::flush_deferred_srv_rewrites();

        let real_2 = vram::materialized_resource(p_key).expect("P must come back on refresh");
        assert_eq!(vram::materialized_is_reserved(p_key), Some(false));
        assert!(vram::deferred_small_committed_bytes_for(dev_key) >= 128 * 1024);
        dev_create_srv_x(dev.as_raw(), p_res.as_raw(), &p_srv_desc, srv_ref);
        assert_eq!(names_of(&sa).0, p_key);
        assert_eq!(bytes_at(sa.shared_srv), bytes_at(sref.shared_srv), "SRV must be restored on comeback");
        assert_eq!(
            read_sub(&real_2),
            want_a7,
            "comeback must re-upload whole texture even without new CPU WriteWatch writes"
        );

        drop(real_2);
        title_textures::forget(p_key);
        drop(p_res);
    }
}
