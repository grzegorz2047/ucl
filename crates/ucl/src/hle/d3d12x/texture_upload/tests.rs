#![cfg(feature = "t-d3d12x-sparse")]
use super::*;

#[test]
fn grouped_compare_accepts_all_33_changes_and_a_repeated_dirty_address() {
    let len = 128 << 10;
    let mem = vec![0x4bu8; len + 2 * PAGE];
    let base = (mem.as_ptr() as usize).next_multiple_of(PAGE);
    let at = base + 27;
    let known: Known = Default::default();
    let mut dirty: Vec<usize> = (0..33).map(|i| base + i * PAGE).collect();
    all_sent(&known, at, len);
    let compare = |pages: &[usize]| unsafe {
        changed(&[Written { src: at, size: len, dirty: pages, known: &known, pages: None }], true)
    };
    assert_eq!(compare(&dirty), (vec![Change::Parts(vec![(0, len)])], len));
    dirty.insert(7, dirty[7]);
    all_sent(&known, at, len);
    assert_eq!(compare(&dirty), (vec![Change::Parts(vec![(0, len)])], len + PAGE));
    assert_eq!(compare(&dirty), (vec![Change::None], len + PAGE));
}

#[test]
fn grouped_compare_unaligned_mapped_read_preserves_partial_pages() {
    const VIEW: usize = 64 << 10;
    let mut mem = vec![0u8; 3 * VIEW];
    let ptr = mem.as_mut_ptr() as usize;
    let base = ptr.next_multiple_of(VIEW);
    let bytes = &mut mem[base - ptr..base - ptr + 2 * VIEW];
    // Map the two backing pages in reverse order.
    let map = PageMap::new(base, vec![base + VIEW, base]);
    let at = base + 13;
    let dirty: Vec<_> = (0..17).map(|i| base + i * PAGE).collect();
    let known: Known = Default::default();
    all_zero(&known, at, VIEW);
    let compare = || unsafe {
        changed(&[Written { src: at, size: VIEW, dirty: &dirty, known: &known, pages: Some(&map) }], true)
    };
    assert_eq!(compare(), (vec![Change::None], VIEW));
    bytes[VIEW + 12] = 9;
    bytes[13] = 3;
    assert_eq!(compare(), (vec![Change::None], VIEW));
    bytes[VIEW + 13] = 2;
    bytes[12] = 1;
    let want = Change::Parts(vec![(0, PAGE - 13), (VIEW - 13, VIEW)]);
    assert_eq!(compare(), (vec![want], VIEW));
    assert_eq!(compare(), (vec![Change::None], VIEW));
}

// Scalar oracle: walk the texture by page, without building any read groups.
// Check the resulting slots too, including those omitted from the dirty list.
fn check_grouped_pages(data: &[u8], dirty: &[usize], known: &Known, trust: bool) -> (Change, usize) {
    let src = data.as_ptr() as usize;
    let size = data.len();
    let mut expected = known.lock().unwrap().hashes.clone();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut bytes = 0;
    let mut lo = 0;
    let mut touched = false;
    while lo < size {
        let page = (src + lo) / PAGE * PAGE;
        let hi = (page + PAGE - src).min(size);
        if dirty.contains(&page) {
            touched = true;
            if !expected.is_empty() {
                bytes += hi - lo;
                let slot = &mut expected[page / PAGE - src / PAGE];
                let hash = content_hash(&data[lo..hi]);
                if !trust || *slot != hash {
                    if let Some(last) = ranges.last_mut().filter(|r| r.1 == lo) {
                        last.1 = hi;
                    } else {
                        ranges.push((lo, hi));
                    }
                }
                if trust {
                    *slot = hash;
                }
            }
        }
        lo = hi;
    }
    let change = if touched && expected.is_empty() {
        Change::All
    } else if ranges.is_empty() {
        Change::None
    } else {
        Change::Parts(ranges)
    };
    let item = Written { src, size, dirty, known, pages: None };
    // SAFETY: data remains live and immutable through completion of the compares.
    let got = unsafe { changed(&[item], trust) };
    assert_eq!(got, (vec![change.clone()], bytes));
    assert_eq!(known.lock().unwrap().hashes, expected);
    (change, bytes)
}

#[test]
fn grouped_compare_128_kib_covers_33_pages_and_both_partial_ends() {
    let size = 128 << 10;
    let mut mem = vec![0u8; size + 3 * PAGE];
    let ptr = mem.as_ptr() as usize;
    let base = ptr.next_multiple_of(PAGE);
    for skew in [1, 37, PAGE - 1] {
        mem.fill(0);
        let offset = base + skew - ptr;
        let dirty: Vec<_> = (0..33).map(|i| base + i * PAGE).collect();
        let known: Known = Default::default();
        all_zero(&known, base + skew, size);
        assert_eq!(known.lock().unwrap().hashes.len(), 33);
        mem[offset - 1] = 9;
        mem[offset + size] = 11;
        let data = &mut mem[offset..offset + size];
        assert_eq!(check_grouped_pages(data, &dirty, &known, true), (Change::None, size));
        data[0] = 1;
        data[size - 1] = 2;
        // Untrusted compares report all touched bytes but must not seed the next trusted pass.
        assert_eq!(check_grouped_pages(data, &dirty, &known, false), (Change::Parts(vec![(0, size)]), size));
        let edges = Change::Parts(vec![(0, PAGE - skew), (size - skew, size)]);
        assert_eq!(check_grouped_pages(data, &dirty, &known, true), (edges, size));
        assert_eq!(check_grouped_pages(data, &dirty, &known, true), (Change::None, size));
    }
}

#[test]
fn grouped_compare_dirty_holes_preserve_unvisited_slots_and_break_runs() {
    let mut mem = vec![0u8; 34 * PAGE];
    let ptr = mem.as_ptr() as usize;
    let src = ptr.next_multiple_of(PAGE);
    let size = 33 * PAGE;
    let data = &mut mem[src - ptr..src - ptr + size];
    let known: Known = Default::default();
    let pages: Vec<_> = (0..33).map(|i| src + i * PAGE).collect();
    let dirty: Vec<_> = pages.iter().copied().filter(|&p| p != pages[16]).collect();
    all_zero(&known, src, size);
    data[16 * PAGE] = 7;
    check_grouped_pages(data, &pages, &known, true);
    // Page 3 has unknown history even though its bytes are zero. Page 16 has a
    // stored nonzero hash and changes again, but is absent from both sparse passes.
    known.lock().unwrap().hashes[3] = 0;
    data[15 * PAGE..18 * PAGE].fill(5);
    let forced = Change::Parts(vec![(0, 16 * PAGE), (17 * PAGE, size)]);
    assert_eq!(check_grouped_pages(data, &dirty, &known, false), (forced, size - PAGE));
    let sparse = Change::Parts(vec![(3 * PAGE, 4 * PAGE), (15 * PAGE, 16 * PAGE), (17 * PAGE, 18 * PAGE)]);
    assert_eq!(check_grouped_pages(data, &dirty, &known, true), (sparse, size - PAGE));
    let missed = Change::Parts(vec![(16 * PAGE, 17 * PAGE)]);
    assert_eq!(check_grouped_pages(data, &pages, &known, true), (missed, size));
    assert_eq!(check_grouped_pages(data, &pages, &known, true), (Change::None, size));
}

#[test]
fn grouped_compare_adjacent_textures_keep_distinct_histories_and_counts() {
    let mem = vec![0xabu8; 33 * PAGE];
    let src = (mem.as_ptr() as usize).next_multiple_of(PAGE);
    let cut = 16 * PAGE + 9;
    let size = 32 * PAGE;
    let dirty: Vec<_> = (0..32).map(|i| src + i * PAGE).collect();
    let (a, b, unknown): (Known, Known, Known) = Default::default();
    all_sent(&a, src, cut);
    all_sent(&b, src + cut, size - cut);
    // The two adjacent textures share page 16. A third has no hash table at all.
    let batch = [
        Written { src, size: cut, dirty: &dirty, known: &a, pages: None },
        Written { src, size, dirty: &dirty, known: &unknown, pages: None },
        Written { src: src + cut, size: size - cut, dirty: &dirty, known: &b, pages: None },
    ];
    let all = vec![Change::Parts(vec![(0, cut)]), Change::All, Change::Parts(vec![(0, size - cut)])];
    // SAFETY: every source interval lies within mem, unchanged through all calls.
    unsafe {
        assert_eq!(changed(&batch, true), (all.clone(), size));
        assert_eq!(changed(&batch, false), (all, size));
        assert_eq!(changed(&batch, true), (vec![Change::None, Change::All, Change::None], size));
    }
    assert!(unknown.lock().unwrap().hashes.is_empty());
    assert_eq!(a.lock().unwrap().hashes[16], content_hash(&[0xab; 9]));
    assert_eq!(b.lock().unwrap().hashes[0], content_hash(&[0xab; PAGE - 9]));
}

/// The written pages of a texture are compared one by one: a page never compared has changed,
/// one that holds what it held has not, the bytes next to the texture on its first and last
/// page are not the texture's, and a texture nothing is known of changed as a whole.
#[test]
fn written_pages_are_compared_with_what_they_held() {
    let mut mem = vec![0u8; 12 * PAGE];
    let base = (mem.as_mut_ptr() as usize).next_multiple_of(PAGE);
    // a texture from the middle of the second page to the middle of the ninth
    let (src, size) = (base + PAGE + 0x800, 7 * PAGE);
    let known: Known = Default::default();
    let dirty: Vec<usize> = (0..11).map(|k| base + k * PAGE).collect();
    let look = |dirty: &[usize]| unsafe { changed(&[Written { src, size, dirty, known: &known, pages: None }], true) };
    assert_eq!(look(&[]).0, vec![Change::None]);
    assert_eq!(look(&dirty).0, vec![Change::All], "nothing is known of it");
    assert_eq!(look(&dirty[9..]).0, vec![Change::None], "pages it does not lie on");
    all_sent(&known, src, size);
    assert_eq!(known.lock().unwrap().hashes.len(), 8);
    // each page is known from its first look on
    assert_eq!(look(&dirty[3..5]).0, vec![Change::Parts(vec![(PAGE + 0x800, 3 * PAGE + 0x800)])]);
    assert_eq!(look(&dirty[3..5]).0, vec![Change::None]);
    assert_eq!(look(&dirty), (vec![Change::Parts(vec![(0, PAGE + 0x800), (3 * PAGE + 0x800, size)])], size), "the others, up to the texture's ends");
    assert_eq!(look(&dirty).0, vec![Change::None]);
    // what lies next to the texture on its pages is another's
    let write = |at: usize, v: u8| unsafe { (at as *mut u8).write_volatile(v) };
    write(src - 1, 1);
    write(src + size, 1);
    assert_eq!(look(&dirty).0, vec![Change::None]);
    write(src, 1);
    write(src + 4 * PAGE, 1);
    write(src + size - 1, 1);
    // (only what was written is looked at)
    assert_eq!(look(&[base + 5 * PAGE]).0, vec![Change::Parts(vec![(3 * PAGE + 0x800, 4 * PAGE + 0x800)])]);
    assert_eq!(look(&dirty).0, vec![Change::Parts(vec![(0, 0x800), (6 * PAGE + 0x800, size)])]);
    // (without trust every written page has)
    assert_eq!(unsafe { changed(&[Written { src, size, dirty: &dirty[2..3], known: &known, pages: None }], false) }.0, vec![Change::Parts(vec![(0x800, PAGE + 0x800)])]);
    forget(&known);
    assert_eq!(look(&dirty[2..3]).0, vec![Change::All]);
    // found to be zeros (a deferred texture left on its placeholder): written pages that still
    // hold zeros change nothing, and a non-zero byte is a change of only its page
    mem.iter_mut().for_each(|b| *b = 0);
    let base_now = (mem.as_mut_ptr() as usize).next_multiple_of(PAGE);
    assert_eq!(base_now, base);
    all_zero(&known, src, size);
    assert_eq!(look(&dirty).0, vec![Change::None], "zeros, as found");
    write(src + 2 * PAGE + 7, 9);
    assert_eq!(look(&dirty).0, vec![Change::Parts(vec![(PAGE + 0x800, 2 * PAGE + 0x800)])]);
    assert_eq!(look(&dirty).0, vec![Change::None]);
    // nothing taken for what the PC texture holds: all of it at the next write, and what was to
    // go up again stays
    all_sent(&known, src, size);
    assert_eq!(look(&dirty[3..5]).0, vec![Change::Parts(vec![(PAGE + 0x800, 3 * PAGE + 0x800)])]);
    known.lock().unwrap().again = Some((Change::Parts(vec![(0, 64)]), Vec::new()));
    unknown(&known);
    assert!(known.lock().unwrap().again.is_some());
    assert_eq!(look(&dirty[3..5]).0, vec![Change::All]);
    known.lock().unwrap().again = None;
    // several textures at once, many pages: the same as one by one
    let big = vec![7u8; 600 * PAGE];
    let at = (big.as_ptr() as usize).next_multiple_of(PAGE);
    let (a, b): (Known, Known) = (Default::default(), Default::default());
    all_sent(&a, at, 300 * PAGE);
    all_sent(&b, at + 300 * PAGE, 290 * PAGE);
    let pages: Vec<usize> = (0..590).map(|k| at + k * PAGE).collect();
    let both = || unsafe { changed(&[Written { src: at, size: 300 * PAGE, dirty: &pages, known: &a, pages: None }, Written { src: at + 300 * PAGE, size: 290 * PAGE, dirty: &pages, known: &b, pages: None }], true).0 };
    assert_eq!(both(), vec![Change::Parts(vec![(0, 300 * PAGE)]), Change::Parts(vec![(0, 290 * PAGE)])]);
    assert_eq!(both(), vec![Change::None, Change::None]);
}

/// The default adapter's device, else WARP's (`UCL_ADAPTER=warp`: WARP's); None, the test
/// skipped, where there is neither (a DXGI that refuses the factory, #2238).
unsafe fn test_device() -> Option<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    let warp_only = crate::gpu::adapter::Selector::from_env_or("auto") == crate::gpu::adapter::Selector::Warp;
    let mut dev: Option<ID3D12Device> = None;
    if warp_only || D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
        dev = None;
        if let Ok(warp) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
            let _ = D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev);
        }
    }
    if dev.is_none() {
        crate::gpu::recomp::runner::skip_test("no D3D12 device");
    }
    dev
}

/// Textures of every kind: (dimension, width, height, slices or depth, levels, format, layout).
const KINDS: [(u32, u64, u32, u16, u16, u32, u32); 10] = [
    (3, 64, 64, 2, 3, 28, 0x105),
    (3, 200, 72, 1, 5, 28, 0x105),
    (4, 40, 24, 6, 3, 28, 0x105),
    (3, 256, 256, 1, 9, 98, 0x10A),
    (3, 4, 4, 1, 1, 28, 0x105),
    (3, 1030, 516, 3, 8, 71, 0x109),
    (3, 777, 555, 2, 1, 61, 1),
    (3, 512, 300, 6, 10, 10, 0x11B),
    (2, 300, 1, 1, 1, 28, 1),
    (3, 2048, 1024, 1, 12, 98, 0x11B),
];

struct Made {
    res: ID3D12Resource,
    tex: Arc<xg::Texture>,
}

unsafe fn make(dev: &ID3D12Device, k: (u32, u64, u32, u16, u16, u32, u32)) -> Made {
    let console = super::super::title_textures::tests::console_desc(k.0, k.1, k.2, k.3, k.4, k.5, k.6);
    let pc: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(&console).as_ptr() as *const _);
    let mut res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &pc, D3D12_RESOURCE_STATE_COMMON, None, &mut res)
        .unwrap_or_else(|e| panic!("{k:?}: {e}"));
    Made { res: res.unwrap(), tex: Arc::new(xg::Texture::new(&console).unwrap_or_else(|e| panic!("{k:?}: {e:#x}"))) }
}

fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n.div_ceil(8))
        .flat_map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x.to_le_bytes()
        })
        .take(n)
        .collect()
}

/// Some pages of a texture, as ranges of its bytes.
fn some_ranges(size: usize, seed: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut at = seed * 37 % size.div_ceil(PAGE) * PAGE;
    let mut n = seed;
    while at < size && out.len() < 6 {
        n = n.wrapping_mul(1103515245).wrapping_add(12345);
        let to = (at + PAGE * (1 + n / 65536 % 4)).min(size);
        out.push((at, to));
        at = to + PAGE * (1 + n / 16 % (size / PAGE / 5 + 2));
    }
    out
}

/// What the pieces of an upload hold is what the texture's levels detile to, every kind of
/// texture, all of it and some of its bytes, with the workers and without.
#[test]
fn pieces_hold_the_texels_of_their_levels() {
    unsafe {
        let Some(dev) = test_device() else { return };
        for (n, kind) in KINDS.into_iter().enumerate() {
            let m = make(&dev, kind);
            let s = m.tex.texels().unwrap();
            let size = m.tex.size() as usize;
            let mem = random_bytes(size, n as u64 * 977 + 5);
            let want = super::super::title_textures::subresources(mem.as_ptr() as usize, &m.tex);
            for round in 0..5 {
                let changed = (round > 0).then(|| some_ranges(size, n * 11 + round));
                let items = [Item { res: m.res.clone(), src: mem.as_ptr() as usize, tex: Arc::clone(&m.tex), states: vec![D3D12_RESOURCE_STATE_COMMON], changed: changed.clone(), known: None, pages: None, mapped_levels: None, subresource_filter: None }];
                let (mut pieces, mut bytes) = (Vec::new(), 0u64);
                plan_item(&dev, 0, &items[0], &mut bytes, &mut pieces).unwrap_or_else(|e| panic!("{kind:?}: {e}"));
                if round == 0 {
                    assert_eq!(pieces.len(), want.len(), "{kind:?}: all subresources");
                }
                for share in [0, u64::MAX] {
                    let mut buf = vec![0xA5u8; bytes as usize + 1];
                    fill(&items, &pieces, &work_of(&items, &pieces), buf.as_mut_ptr(), share);
                    assert_eq!(buf[bytes as usize], 0xA5, "{kind:?}: past the buffer");
                    for p in &pieces {
                        let (w, f) = (&want[p.sub as usize], p.footprint);
                        let (row, rows) = ((p.rect.x1 - p.rect.x0) * s.bpe as usize, (p.rect.y1 - p.rect.y0) * f.Depth as usize);
                        assert_eq!(p.at % 512, 0);
                        assert_eq!((f.RowPitch % 256, f.Width, p.to.0), (0, (p.rect.x1 - p.rect.x0) as u32 * s.side, p.rect.x0 as u32 * s.side));
                        for y in 0..rows {
                            let got = &buf[p.at as usize + y * f.RowPitch as usize..][..row];
                            let from = (p.rect.y0 + y) * w.row_bytes + p.rect.x0 * s.bpe as usize;
                            assert!(got == &w.data[from..from + row], "{kind:?} {changed:x?}: subresource {} row {y} of {:?}", p.sub, p.rect);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn prepared_upload_samples_live_bytes_only_at_fill_and_rejects_bad_items() {
    unsafe {
        let Some(dev) = test_device() else { return };
        let m = make(&dev, KINDS[0]);
        let mut src = vec![0x11u8; m.tex.size() as usize];
        let item = |states| Item {
            res: m.res.clone(), src: src.as_ptr() as usize, tex: Arc::clone(&m.tex),
            states, changed: None, known: None, pages: None, mapped_levels: None, subresource_filter: None,
        };
        let items = [item(Vec::new()), item(vec![D3D12_RESOURCE_STATE_COMMON])];
        let plan = prepare(&dev, &items);
        assert_eq!(plan.failed.len(), 1);
        assert_eq!(plan.failed[0].0, 0);
        assert!(!plan.pieces.is_empty());
        assert!(plan.pieces.iter().all(|p| p.item == 1));
        src.fill(0x77);
        let mut dst = vec![0u8; plan.bytes as usize];
        fill(&items, &plan.pieces, &plan.work, dst.as_mut_ptr(), plan.bytes);
        for piece in &plan.pieces {
            assert_eq!(dst[piece.at as usize], 0x77);
        }
    }
}

/// Parts of a texture that go up change those texels and no others, on the GPU: every kind of
/// texture, its levels left in different states, and the lists and buffers used again.
#[test]
fn gpu_parts_of_a_texture_go_up_and_the_rest_stays() {
    unsafe {
        let Some(dev) = test_device() else { return };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut value = 0;
        let mut run = |items: &[Item]| {
            let (failed, job, bytes) = submit(&dev, &queue, items).unwrap();
            assert!(failed.is_empty(), "{failed:?}");
            value += 1;
            queue.Signal(&fence, value).unwrap();
            crate::gpu::fence::wait(&fence, value, &dev, None, 20_000).unwrap();
            let job = job.expect("a job");
            let buffer = job.buf.as_raw() as usize;
            give_back(job);
            (buffer, bytes)
        };
        let mut buffers = Vec::new();
        for (n, kind) in KINDS.into_iter().enumerate() {
            let m = make(&dev, kind);
            let s = m.tex.texels().unwrap();
            let size = m.tex.size() as usize;
            let first = random_bytes(size, n as u64 * 31 + 3);
            let item = |mem: &[u8], changed| Item { res: m.res.clone(), src: mem.as_ptr() as usize, tex: Arc::clone(&m.tex), states: vec![D3D12_RESOURCE_STATE_COMMON], changed, known: None, pages: None, mapped_levels: None, subresource_filter: None };
            let (_, all) = run(&[item(&first, None)]);
            let mut want = super::super::title_textures::subresources(first.as_ptr() as usize, &m.tex);
            assert!(read_back(&dev, &queue, &m.res, want.len()) == want.iter().map(|w| w.data.clone()).collect::<Vec<_>>(), "{kind:?}: all of it");
            for round in 1..4 {
                // all of the memory is written again, but only these bytes of it are taken to be
                let mem = random_bytes(size, n as u64 * 31 + 100 * round as u64);
                let changed = some_ranges(size, n * 13 + round);
                let it = item(&mem, Some(changed.clone()));
                let (mut pieces, mut bytes) = (Vec::new(), 0u64);
                plan_item(&dev, 0, &it, &mut bytes, &mut pieces).unwrap();
                if pieces.is_empty() {
                    continue;
                }
                let new = super::super::title_textures::subresources(mem.as_ptr() as usize, &m.tex);
                for p in &pieces {
                    let w = &mut want[p.sub as usize];
                    for y in p.rect.y0..p.rect.y1 * p.footprint.Depth as usize {
                        let (from, n) = (y * w.row_bytes + p.rect.x0 * s.bpe as usize, (p.rect.x1 - p.rect.x0) * s.bpe as usize);
                        w.data[from..from + n].copy_from_slice(&new[p.sub as usize].data[from..from + n]);
                    }
                }
                let (buffer, sent) = run(&[it]);
                buffers.push(buffer);
                assert!(sent <= all, "{kind:?}: {sent} of {all} bytes");
                assert!(read_back(&dev, &queue, &m.res, want.len()) == want.iter().map(|w| w.data.clone()).collect::<Vec<_>>(), "{kind:?}: {changed:x?}");
            }
        }
        buffers.sort_unstable();
        let made = buffers.len();
        buffers.dedup();
        assert!(buffers.len() < made, "an upload buffer is used again");
        dev.GetDeviceRemovedReason().unwrap();
    }
}

/// The rows of each subresource of `r` (in the common state).
unsafe fn read_back(dev: &ID3D12Device, queue: &ID3D12CommandQueue, r: &ID3D12Resource, n: usize) -> Vec<Vec<u8>> {
    let rd = r.GetDesc();
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let (mut rows, mut row_bytes, mut total) = (vec![0u32; n], vec![0u64; n], 0u64);
    dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), Some(&mut total));
    let mut rb: Option<ID3D12Resource> = None;
    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
    let rb = rb.unwrap();
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
    list.ResourceBarrier(&[transition(r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
    for (k, fp) in fps.iter().enumerate() {
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k as u32 } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
    }
    list.ResourceBarrier(&[transition(r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
    list.Close().unwrap();
    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
    crate::gpu::texture::wait(dev, queue).unwrap();
    let mut p = std::ptr::null_mut();
    rb.Map(0, None, Some(&mut p)).unwrap();
    (0..n)
        .map(|k| {
            let f = &fps[k];
            (0..rows[k] as usize * f.Footprint.Depth as usize)
                .flat_map(|y| std::slice::from_raw_parts((p as *const u8).add(f.Offset as usize + y * f.Footprint.RowPitch as usize), row_bytes[k] as usize).to_vec())
                .collect()
        })
        .collect()
}

/// What is kept of a texture's pages is what went up: after an upload of all of it, or of a part
/// (the pages read along with the changed ones too), the same bytes written again are nothing to
/// send; bytes that were others, or not there, while they were read go up when they come back.
#[test]
fn what_is_kept_is_what_went_up() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        let Some(dev) = test_device() else { return };
        // 64 KiB blocks: 256x256 RGBA8 in 64KB_S, 4 of them
        let m = make(&dev, (3, 256, 256, 1, 1, 28, 0x109));
        let size = m.tex.size() as usize;
        assert_eq!(size, 4 * 0x1_0000);
        let src = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        let content = random_bytes(size, 77);
        let put = |from: usize, to: usize| std::ptr::copy_nonoverlapping(content.as_ptr().add(from), (src + from) as *mut u8, to - from);
        put(0, size);
        let known: Known = Default::default();
        let pages: Vec<usize> = (0..size / PAGE).map(|k| src + k * PAGE).collect();
        let look = |of: &[usize]| changed(&[Written { src, size, dirty: of, known: &known, pages: None }], true).0.remove(0);
        let upload = |changed: Option<Vec<(usize, usize)>>| {
            let it = [Item { res: m.res.clone(), src, tex: Arc::clone(&m.tex), states: vec![D3D12_RESOURCE_STATE_COMMON], changed, known: Some(Arc::clone(&known)), pages: None, mapped_levels: None, subresource_filter: None }];
            let (mut p, mut bytes) = (Vec::new(), 0u64);
            plan_item(&dev, 0, &it[0], &mut bytes, &mut p).unwrap();
            let mut buf = vec![0u8; bytes as usize];
            fill(&it, &p, &work_of(&it, &p), buf.as_mut_ptr(), bytes);
        };
        all_sent(&known, src, size);
        upload(None);
        assert_eq!(look(&pages), Change::None, "all of it went up as it is");
        // a page changes; while its block is read its neighbours are not there
        *((src + 0x1_0000) as *mut u8) ^= 1;
        assert_eq!(look(&pages), Change::Parts(vec![(0x1_0000, 0x1_1000)]));
        assert_ne!(VirtualFree((src + 0x1_8000) as *mut c_void, 0x8000, MEM_DECOMMIT), 0);
        upload(Some(vec![(0x1_0000, 0x1_1000)]));
        assert!(!VirtualAlloc((src + 0x1_8000) as *const c_void, 0x8000, MEM_COMMIT, PAGE_READWRITE).is_null());
        put(0x1_8000, 0x2_0000);
        assert_eq!(look(&pages[0x18..0x20]), Change::Parts(vec![(0x1_8000, 0x2_0000)]), "they went up as zeros");
        upload(Some(vec![(0x1_8000, 0x2_0000)]));
        assert_eq!(look(&pages), Change::None);
        // written between the comparison and the upload, and back again
        *((src + 5) as *mut u8) ^= 1;
        assert_eq!(look(&pages), Change::Parts(vec![(0, PAGE)]));
        std::ptr::write_bytes(src as *mut u8, 0, PAGE);
        upload(Some(vec![(0, PAGE)]));
        put(0, PAGE);
        *((src + 5) as *mut u8) ^= 1;
        assert_eq!(look(&pages), Change::Parts(vec![(0, PAGE)]), "the cleared page is what went up");
        VirtualFree(src as *mut c_void, 0, MEM_RELEASE);
    }
}

/// An upload on another queue than an older one of the same texture that has not run yet goes
/// up again behind it: on that queue, or anywhere once it has run. A queue that waited for the
/// other one's uploads needs none.
#[test]
fn an_upload_that_may_be_overtaken_goes_up_again() {
    unsafe {
        let Some(dev) = test_device() else { return };
        let (direct, own, other) = (0x1000usize, 0x2000usize, 0x3000usize);
        let fence = || -> ID3D12Fence { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let (fd, fo, fx) = (fence(), fence(), fence());
        let at = |queue: usize, f: &ID3D12Fence, value: u64| Sent { queue, fence: f.clone(), value };
        let known: Known = Default::default();
        // all of it on the direct queue (which waits for UCL's own), then parts on UCL's own
        assert!(!sent(&known, None, &at(direct, &fd, 1), own));
        assert!(sent(&known, Some(&[(0, 64), (4096, 8192)]), &at(own, &fo, 1), 0), "the direct queue's is older and may run later");
        assert_eq!(take_again(&known, own, 0), Again::NotYet);
        assert_eq!(take_again(&known, other, own), Again::NotYet, "another queue has no order with it");
        assert!(sent(&known, Some(&[(100, 5000)]), &at(own, &fo, 2), 0));
        assert_eq!(take_again(&known, direct, own), Again::Now(Change::Parts(vec![(0, 64), (100, 8192)])), "both, behind it on its queue");
        assert_eq!(take_again(&known, direct, own), Again::Nothing);
        // sent again there: the direct queue waited for the own one, nothing is overtaken
        assert!(!sent(&known, Some(&[(0, 64), (100, 8192)]), &at(direct, &fd, 2), own));
        // once the older one has run, it goes up wherever
        assert!(sent(&known, None, &at(own, &fo, 3), 0));
        assert!(sent(&known, None, &at(other, &fx, 1), own), "two of the title's queues");
        assert_eq!(take_again(&known, own, 0), Again::NotYet);
        fd.Signal(2).unwrap();
        assert_eq!(take_again(&known, own, 0), Again::Now(Change::All));
        // an upload of all of it, or nothing known of it: what was to go up again is moot
        assert!(sent(&known, Some(&[(0, 64)]), &at(own, &fo, 4), 0), "(the other queue's is still to run)");
        all_sent(&known, 0x10_0000, 4096);
        assert_eq!(take_again(&known, other, own), Again::Nothing);
        assert!(sent(&known, Some(&[(0, 64)]), &at(own, &fo, 5), 0));
        forget(&known);
        assert_eq!(take_again(&known, other, own), Again::Nothing);
        // another texture over the same video memory takes them over
        assert!(!sent(&Known::default(), None, &at(own, &fo, 6), 0));
        let over: Known = Default::default();
        inherit(&over, &known);
        assert!(sent(&over, None, &at(own, &fo, 7), 0), "behind the other queue's, which is still to run");
        assert_eq!(take_again(&over, own, 0), Again::NotYet);
        assert_eq!(take_again(&over, other, own), Again::Now(Change::All));
        // nothing pending: nothing overtaken
        for (f, v) in [(&fd, 9), (&fo, 9), (&fx, 9)] {
            f.Signal(v).unwrap();
        }
        assert!(!sent(&known, None, &at(own, &fo, 10), 0));
    }
}

/// A queue that went is not the queue made later at its address: what has to come behind its
/// uploads waits for their fence, on that queue too.
#[test]
fn a_queue_that_went_is_not_the_next_one_at_its_address() {
    unsafe {
        let Some(dev) = test_device() else { return };
        let (direct, own) = (0x1000usize, 0x2000usize);
        let fence = || -> ID3D12Fence { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let (fd, fo, fd2) = (fence(), fence(), fence());
        let at = |queue: usize, f: &ID3D12Fence, value: u64| Sent { queue, fence: f.clone(), value };
        let known: Known = Default::default();
        assert!(!sent(&known, None, &at(direct, &fd, 1), 0));
        assert!(sent(&known, Some(&[(0, 64)]), &at(own, &fo, 1), 0), "the direct queue's may run later");
        forget_queue(&known, direct);
        assert_eq!(take_again(&known, direct, own), Again::NotYet, "a new queue at the old address has no order with it");
        // two queues that went one after the other at one address, uploads of both still to run
        let two: Known = Default::default();
        assert!(!sent(&two, None, &at(direct, &fd, 1), own));
        forget_queue(&two, direct);
        assert!(sent(&two, None, &at(direct, &fd2, 1), own), "the new queue's may land before the old one's");
        forget_queue(&two, direct);
        let over: Known = Default::default();
        inherit(&over, &two);
        assert_eq!(over.lock().unwrap().last.iter().filter(|s| s.queue == GONE_QUEUE).count(), 2, "two queues that went, two fences");
        fd.Signal(1).unwrap();
        assert_eq!(take_again(&known, direct, own), Again::Now(Change::Parts(vec![(0, 64)])), "once it has run");
    }
}

#[test]
fn large_buffers_grow_in_steps_of_sixteen_mib() {
    let mib = 1 << 20;
    assert_eq!(capacity(1), Some(mib));
    assert_eq!(capacity(33 * mib), Some(64 * mib));
    assert_eq!(capacity(64 * mib + 1), Some(80 * mib));
    assert_eq!(capacity(138_713_408), Some(144 * mib));
    assert_eq!(capacity(256 * mib + 1), Some(272 * mib));
    assert_eq!(capacity(u64::MAX), None);
}

#[test]
fn wine_caps_idle_upload_pool_tighter_than_native_windows() {
    assert_eq!(free_bytes_cap_for(false), FREE_BYTES);
    assert_eq!(free_bytes_cap_for(true), WINE_FREE_BYTES);
    assert!(WINE_FREE_BYTES < FREE_BYTES);
    assert!(WINE_FREE_BYTES >= 64 << 20);
}

#[test]
fn range_all_zero_skips_unmapped_pagemap_pages_and_detects_nonzero_bytes() {
    let mut page0 = vec![0u8; PageMap::PAGE];
    let mut page2 = vec![0u8; PageMap::PAGE];
    let view = 0x2400_0000usize;
    let map = PageMap::new(view, vec![page0.as_ptr() as usize, 0, page2.as_ptr() as usize]);
    unsafe {
        assert!(range_all_zero(Some(&map), view, 3 * PageMap::PAGE));
        // Writing to an unmapped hole is still treated as zero; writing to a mapped page flips it.
        page2[PageMap::PAGE - 1] = 0x42;
        assert!(range_all_zero(Some(&map), view, 2 * PageMap::PAGE));
        assert!(!range_all_zero(Some(&map), view, 3 * PageMap::PAGE));
        assert!(!range_all_zero(Some(&map), view + 2 * PageMap::PAGE, PageMap::PAGE));
        // Plain memory path without a PageMap.
        assert!(range_all_zero(None, page0.as_ptr() as usize, page0.len()));
        page0[17] = 1;
        assert!(!range_all_zero(None, page0.as_ptr() as usize, page0.len()));
    }
}

/// What is known of a part that does not go up: its own pages as zeros, or not at all; a page it
/// shares with its neighbour not at all, and the neighbour's pages as they were.
#[test]
fn a_part_left_out_is_known_as_zeros_or_not_at_all() {
    let (src, size) = (0x7000_0800usize, 5 * PAGE);
    // (the texture begins and ends inside a page: six pages)
    assert_eq!((pages_in(src, size, (0, size)), pages_in(src, size, (PAGE, 2 * PAGE))), ((0..6, 0..6), (1..3, 2..2)));
    assert_eq!((pages_in(src, size, (0, 2 * PAGE)), pages_in(src, size, (3 * PAGE, size))), ((0..3, 0..2), (3..6, 4..6)));
    assert_eq!(pages_in(src, size, (size, size + PAGE)), (0..0, 0..0));
    let known = Known::default();
    let hashes = || known.lock().unwrap().hashes.clone();
    left_out(&known, src, size, (0, size), true);
    assert!(hashes().is_empty() && !held_zeros(&known, src, size, (0, size)), "nothing known stays that");
    all_zero(&known, src, size);
    let zeros = hashes();
    assert!(held_zeros(&known, src, size, (0, size)));
    known.lock().unwrap().hashes.fill(7);
    left_out(&known, src, size, (3 * PAGE, size), true);
    assert_eq!(hashes(), [7, 7, 7, 0, zeros[4], zeros[5]]);
    assert!(held_zeros(&known, src, size, (4 * PAGE, size)) && !held_zeros(&known, src, size, (3 * PAGE, size)));
    left_out(&known, src, size, (4 * PAGE, size), false);
    assert_eq!(hashes(), [7, 7, 7, 0, 0, 0]);
    assert!(!held_zeros(&known, src, size, (4 * PAGE, size)));
}

/// What moved under a texture since its last look: pages kept elsewhere, and memory that changed
/// where its pages are; told once, and not known any more.
#[test]
fn what_moved_is_told_once() {
    const P: usize = PageMap::PAGE;
    let (src, size) = (0xB000_0000_0800usize, 3 * P);
    let (a, b) = (0xB100_0000_0000usize, 0xB200_0000_0000usize);
    let map = |at: [usize; 4]| Some(Arc::new(PageMap::new(src, at.to_vec())));
    let known = Known::default();
    let one = map([a, a + P + 1, 0, b]);
    assert_eq!(moved(&known, src, size, &one, 1), Change::None, "never looked at");
    let now = crate::hle::kernelx::memory_changes::now;
    let note = crate::hle::kernelx::note_memory_change_for_test;
    all_zero(&known, src, size);
    looked_at(&known, now(), &one, true);
    assert_eq!(moved(&known, src, size, &one, now()), Change::None);
    // (the second page: 0x200 bytes of it from its 0x1000 on; its third shows nothing; of the
    // fourth only the first 0x800 bytes are the texture's)
    note(a + P + 0x1000, a + P + 0x1200);
    note(b + 0x800, b + P);
    note(src, src + size);
    assert_eq!(moved(&known, src, size, &one, now()), Change::Parts(vec![(P + 0x800, P + 0xA00)]));
    assert_eq!(moved(&known, src, size, &one, now()), Change::None, "told once");
    assert!(!held_zeros(&known, src, size, (P + 0x800, P + 0xA00)) && held_zeros(&known, src, size, (0, P)));
    // another page under its first 64 KiB, one under its third
    let two = map([b + P, a + P + 1, a, b]);
    assert_eq!(moved(&known, src, size, &two, now()), Change::Parts(vec![(0, P - 0x800), (2 * P - 0x800, 3 * P - 0x800)]));
    // read in place now: anything may have changed
    assert_eq!(moved(&known, src, size, &None, now()), Change::All);
    assert!(known.lock().unwrap().hashes.is_empty());
    all_zero(&known, src, size);
    looked_at(&known, now(), &None, true);
    note(src + P, src + P + 1);
    assert_eq!(moved(&known, src, size, &None, now()), Change::Parts(vec![(P, P + 1)]));
    assert!(!held_zeros(&known, src, size, (P, P + 1)));
    // once the GPU writes it nothing is known; of one that went up whole its pages still are
    gpu_writes(&known);
    assert!(known.lock().unwrap().hashes.is_empty());
    note(src, src + 1);
    assert_eq!(moved(&known, src, size, &None, now()), Change::None);
    all_zero(&known, src, size);
    looked_at(&known, now(), &None, false);
    gpu_writes(&known);
    note(src, src + 1);
    assert_eq!(moved(&known, src, size, &None, now()), Change::None);
    assert!(held_zeros(&known, src, size, (0, size)));
}

/// The levels with a byte that is not zero, wherever it lies in them, for textures of every kind
/// in one look (so many bytes that the workers share it) and each on its own.
#[test]
fn the_levels_with_texels_are_found() {
    let textures: Vec<xg::Texture> = KINDS.iter().map(|k| xg::Texture::new(&super::super::title_textures::tests::console_desc(k.0, k.1, k.2, k.3, k.4, k.5, k.6)).unwrap()).collect();
    let mut seen = [0; 2];
    for round in 0..12usize {
        let (mut mems, mut want) = (Vec::new(), Vec::new());
        for (n, t) in textures.iter().enumerate() {
            let s = t.texels().unwrap();
            let (c, mips) = (&s.chain, s.chain.levels.len());
            let mut mem = vec![0u8; t.size() as usize];
            // (round 0: nothing) one byte in some of the levels: the first, the last, one between
            let mut has = vec![false; mips];
            for l in (0..mips).filter(|l| round > 0 && (l * 5 + n + round) % 3 == 0) {
                let of = c.level_bytes(l);
                mem[[of.start, of.end - 1, of.start + of.len() / 2 + 1][(l + round) % 3]] = 1;
                (0..mips).filter(|&o| o == l || (c.levels[o].tail.is_some() && c.levels[l].tail.is_some())).for_each(|o| has[o] = true);
            }
            let levels = |with: bool| (0..mips as u32).filter(|&l| has[l as usize] == with).collect::<Vec<_>>();
            let array = s.array > 1;
            let (present, zero) = match has.contains(&true) {
                true if array => (vec![0], Vec::new()),
                _ => (levels(true), levels(false)),
            };
            seen[has.contains(&true) as usize] += 1;
            mems.push(mem);
            want.push(Some(Levels { present, zero, array }));
        }
        let known = Known::default();
        let looked: Vec<Looked> = textures.iter().zip(&mems).map(|(tex, m)| Looked { src: m.as_ptr() as usize, tex, pages: None, known: &known, changed: None }).collect();
        unsafe {
            assert_eq!(present_levels(&looked), want, "round {round}");
            for (k, l) in looked.iter().enumerate() {
                assert_eq!(present_levels(std::slice::from_ref(l))[0], want[k], "round {round}, texture {k}");
            }
        }
    }
    assert!(seen.iter().all(|&n| n >= KINDS.len()), "{seen:?}");
}

/// A level of more bytes than a worker looks at in one go is looked at to its end.
#[test]
fn a_large_level_is_looked_at_to_its_end() {
    const MIB: usize = 1 << 20;
    let tex = xg::Texture::new(&super::super::title_textures::tests::console_desc(3, 4096, 2048, 1, 13, 98, 0x11B)).unwrap();
    let (c, size) = (&tex.texels().unwrap().chain, tex.size() as usize);
    let l0 = c.level_bytes(0);
    assert!(l0.len() >= 8 * MIB, "{l0:?}");
    let mut mem = vec![0u8; size];
    let known = Known::default();
    let present = |mem: &[u8]| unsafe { present_levels(&[Looked { src: mem.as_ptr() as usize, tex: &tex, pages: None, known: &known, changed: None }]).pop().flatten().unwrap().present };
    assert_eq!(present(&mem), Vec::<u32>::new());
    for at in (l0.start..l0.end).step_by(MIB).chain([l0.end - 1]) {
        mem[at] = 1;
        assert_eq!(present(&mem), [0], "a byte at {at:#x} of {l0:?}");
        mem[at] = 0;
    }
}

/// A level known to have held zeros is read again only when something of it changed, or when
/// nothing is known of what did.
#[test]
fn levels_that_held_zeros_are_not_read_again() {
    let k = KINDS[9];
    let tex = xg::Texture::new(&super::super::title_textures::tests::console_desc(k.0, k.1, k.2, k.3, k.4, k.5, k.6)).unwrap();
    let (c, size) = (&tex.texels().unwrap().chain, tex.size() as usize);
    let mut mem = vec![0u8; size + PAGE];
    let src = (mem.as_ptr() as usize).next_multiple_of(PAGE);
    let off = src - mem.as_ptr() as usize;
    let known = Known::default();
    all_zero(&known, src, size);
    let (l0, l1) = (c.level_bytes(0), c.level_bytes(1));
    // (both hold texels now; what is said to have changed is in level 1)
    mem[off + l0.start] = 1;
    mem[off + l1.start] = 1;
    let present = |changed: Option<&[(usize, usize)]>| unsafe { present_levels(&[Looked { src, tex: &tex, pages: None, known: &known, changed }]).pop().flatten().unwrap().present };
    assert_eq!(present(Some(&[(l1.start, l1.start + PAGE)])), [1]);
    assert_eq!(present(Some(&[(l1.start, l1.start + PAGE), (l0.end - PAGE, l0.end)])), [0, 1]);
    assert_eq!(present(None), [0, 1]);
    left_out(&known, src, size, (l0.start, l0.end), false);
    assert_eq!(present(Some(&[(l1.start, l1.start + PAGE)])), [0, 1], "not known: read");
}

/// Memory that is not there is left out a region at a time, not asked for piece by piece, and
/// what lies behind it is found: where the title's address is read, and through a table whose
/// pages the title never mapped.
#[test]
fn memory_that_is_not_there_is_passed_over_at_once() {
    use super::super::title_textures::{region_scope, reads_for_test};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const N: usize = 64 * PageMap::PAGE;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let view = 0x2400_0000usize;
        let table = PageMap::new(view, (0..64).map(|k| (base + k * PageMap::PAGE) | 1).collect());
        let look = |pages: Option<&PageMap>| {
            let _scope = region_scope();
            let before = reads_for_test();
            let zero = range_all_zero(pages, if pages.is_some() { view } else { base }, N);
            (zero, reads_for_test() - before)
        };
        for pages in [None, Some(&table)] {
            assert_eq!(look(pages), (true, 1), "one read says there is nothing");
        }
        // the last page but one is there: zeros, then a byte at its end
        let there = base + N - 2 * PageMap::PAGE;
        assert!(!VirtualAlloc(there as *const c_void, PageMap::PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        for pages in [None, Some(&table)] {
            let (zero, reads) = look(pages);
            assert!(zero && reads <= 3, "{reads} reads");
        }
        *((there + PageMap::PAGE - 1) as *mut u8) = 1;
        for pages in [None, Some(&table)] {
            assert!(!look(pages).0);
        }
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// A page the title decommits while it is read (or that never was committed) reads as zeros.
#[test]
fn memory_that_is_not_there_reads_as_zeros() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        let p = VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        VirtualAlloc((p + PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE);
        std::ptr::write_bytes((p + PAGE) as *mut u8, 0x77, PAGE);
        // (what an earlier read left in the scratch memory does not show)
        read(None, p + PAGE, PAGE, |b| assert!(b.iter().all(|&x| x == 0x77)));
        read(None, p, 4 * PAGE, |b| {
            assert_eq!(b.len(), 4 * PAGE);
            assert!(b[..PAGE].iter().all(|&x| x == 0) && b[PAGE..2 * PAGE].iter().all(|&x| x == 0x77) && b[2 * PAGE..].iter().all(|&x| x == 0));
        });
        VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
    }
}

/// A texture whose GPU-view pages are kept apart is read through its table, in one read across
/// them: two pages where they are kept, a page that shows nothing, a page never mapped (read as
/// any memory) and a page whose memory is gone; and `changed` compares through the table.
#[test]
fn an_upload_reads_pages_kept_apart() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const VIEW: usize = 0x1_0000;
    unsafe {
        let page = |v: u8| {
            let p = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            std::ptr::write_bytes(p as *mut u8, v, VIEW);
            p
        };
        let (a, b, c, gone) = (page(0x11), page(0x22), page(0x33), page(0x44));
        // (its address stays taken: an allocation of another test would lie there)
        VirtualFree(gone as *mut c_void, VIEW, MEM_DECOMMIT);
        // (the texture's own address: a GPU view's, never touched here)
        let first = 0x7E5A_0000_0000usize;
        let m = PageMap::new(first + 0x8000, vec![a, b, 0, c | 1, gone]);
        let want = |off: usize| match off / VIEW {
            0 => 0x11,
            1 => 0x22,
            3 => 0x33,
            _ => 0,
        };
        read(Some(&m), first + 0x8000, 5 * VIEW - 0x8000, |got| {
            assert_eq!(got.len(), 5 * VIEW - 0x8000);
            assert!(got.iter().enumerate().all(|(k, &x)| x == want(k + 0x8000)), "each page from where it is kept");
        });
        read(Some(&m), first + VIEW - 0x1000, 0x2000, |got| assert!(got[..0x1000].iter().all(|&x| x == 0x11) && got[0x1000..].iter().all(|&x| x == 0x22)));
        // past the table: nothing
        read(Some(&m), first + 5 * VIEW, PAGE, |got| assert!(got.iter().all(|&x| x == 0)));
        // the written pages compared through the table
        let (src, size) = (first, 4 * VIEW);
        let known: Known = Default::default();
        let dirty: Vec<usize> = (0..size / PAGE).map(|k| src + k * PAGE).collect();
        let look = || changed(&[Written { src, size, dirty: &dirty, known: &known, pages: Some(&m) }], true).0.remove(0);
        all_sent(&known, src, size);
        assert_eq!(look(), Change::Parts(vec![(0, size)]), "nothing was known of them");
        assert_eq!(look(), Change::None);
        *((b + 0x1005) as *mut u8) ^= 1;
        assert_eq!(look(), Change::Parts(vec![(VIEW + 0x1000, VIEW + 0x2000)]), "the page that differs where it is kept");
        for p in [a, b, c, gone] {
            VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

#[test]
fn upload_free_bytes_cap_tightens_under_hard_vram_pressure() {
    assert_eq!(free_bytes_cap_for_pressure(false, false), FREE_BYTES);
    assert_eq!(free_bytes_cap_for_pressure(true, false), WINE_FREE_BYTES);
    assert_eq!(free_bytes_cap_for_pressure(false, true), HARD_FREE_BYTES);
    assert_eq!(free_bytes_cap_for_pressure(true, true), HARD_FREE_BYTES);
    assert!(HARD_FREE_BYTES <= WINE_FREE_BYTES && WINE_FREE_BYTES < TIGHT_FREE_BYTES && TIGHT_FREE_BYTES < FREE_BYTES);
}

#[test]
fn staging_cap_keeps_buffers_on_local_only_pressure_and_frees_on_non_local_pressure() {
    use super::super::vram::{
        hard_total_pressure_active, set_test_hard_pressure_level, set_test_hard_reclaim_enabled,
        set_test_host_memory_avail, HardPressureLevel, HostMemoryAvail,
    };
    let _en = set_test_hard_reclaim_enabled(true);
    let _healthy_host = set_test_host_memory_avail(Some(HostMemoryAvail {
        avail_phys: 4 << 30,
        avail_commit: 10 << 30,
    }));
    // Local-only VRAM pressure with healthy non-local RAM/commit keeps staging warm (512 MiB).
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::LocalOverOsBudget);
        assert!(!hard_total_pressure_active());
        assert_eq!(free_bytes_cap_for_pressure(false, hard_total_pressure_active()), FREE_BYTES);
    }
    // Non-local / total OS budget pressure frees staging down to HARD_FREE_BYTES (16 MiB).
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::TotalNearOsBudget);
        assert!(hard_total_pressure_active());
        assert_eq!(free_bytes_cap_for_pressure(false, hard_total_pressure_active()), HARD_FREE_BYTES);
    }
    // Low host commit (< 2 GiB) also frees staging even when DXGI local-only pressure is reported.
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::LocalOverOsBudget);
        let _low_commit = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 256 << 20,
            avail_commit: 1024 << 20,
        }));
        assert!(hard_total_pressure_active());
        assert_eq!(free_bytes_cap_for_pressure(false, hard_total_pressure_active()), HARD_FREE_BYTES);
    }
    // Cooldown prevents repeating periodic staging trims every 2 s.
    let t0 = std::time::Instant::now();
    assert!(should_run_hard_trim(t0, None, HARD_TRIM_COOLDOWN));
    assert!(!should_run_hard_trim(t0 + std::time::Duration::from_secs(2), Some(t0), HARD_TRIM_COOLDOWN));
    assert!(should_run_hard_trim(t0 + HARD_TRIM_COOLDOWN, Some(t0), HARD_TRIM_COOLDOWN));
}

#[test]
fn dmem_idle_trim_admits_each_tighter_limit_and_restarts_cooldown() {
    use super::super::governor::Level::*;
    use std::time::{Duration, Instant};
    let t = Instant::now();
    let mut last = None;
    for (ms, level, mib) in [(0, Soft, 48u64), (500, Hard, 32), (1000, Critical, 16)] {
        let now = t + Duration::from_millis(ms);
        let cap = idle_cap(WINE_FREE_BYTES, false, level);
        assert_eq!(cap, mib << 20);
        assert!(admit_idle_trim(&mut last, now, cap, level));
        assert!(!admit_idle_trim(&mut last, now, cap, level));
        assert_eq!(last, Some((now, cap)));
    }
    let cap = idle_cap(WINE_FREE_BYTES, false, Critical);
    assert!(!admit_idle_trim(&mut last, t + HARD_TRIM_COOLDOWN, cap, Critical));
    assert!(admit_idle_trim(&mut last, t + HARD_TRIM_COOLDOWN + Duration::from_secs(1), cap, Critical));
}

#[test]
fn dmem_idle_trim_preserves_explicit_caps_and_ignores_relaxation() {
    use super::super::governor::Level::*;
    use std::time::{Duration, Instant};
    let t = Instant::now();
    for steady in [0u64, 8 << 20, 16 << 20, 24 << 20] {
        let mut last = None;
        let initial = idle_cap(steady, false, Soft);
        assert!(admit_idle_trim(&mut last, t, initial, Soft));
        let next = t + Duration::from_secs(1);
        let smaller = idle_cap(steady, false, Critical);
        let expected = steady > (16 << 20);
        assert_eq!(admit_idle_trim(&mut last, next, smaller, Critical), expected);
        let saved = last;
        assert!(!admit_idle_trim(&mut last, next, initial, Soft));
        assert_eq!(last, saved);
    }
}

#[test]
fn dmem_idle_trim_keeps_host_only_cooldown_and_handles_overlap() {
    use super::super::governor::Level::*;
    use std::time::{Duration, Instant};
    let t = Instant::now();
    let mut last = None;
    let host = idle_cap(FREE_BYTES, true, Green);
    assert!(admit_idle_trim(&mut last, t, host, Green));
    let next = t + Duration::from_secs(2);
    assert!(!admit_idle_trim(&mut last, next, host, Green));
    assert!(!admit_idle_trim(&mut last, next, host / 2, Green));
    assert_eq!(last, Some((t, host)));
    let critical = idle_cap(FREE_BYTES, true, Critical);
    assert!(admit_idle_trim(&mut last, next, critical, Critical));
    assert!(!admit_idle_trim(&mut last, next, host, Green));
    assert_eq!(last, Some((next, critical)));
}

#[test]
fn upload_free_bytes_cap_adapts_to_tight_vram_and_host_ram_and_honors_env() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    // Plentiful local VRAM (>= 6.5 GiB) and > 17 GiB host RAM keep the 512 MiB default.
    assert_eq!(TIGHT_FREE_BYTES, 384 * MIB);
    assert_eq!(HARD_FREE_BYTES, 64 * MIB);
    assert_eq!(free_bytes_cap_for_host(None, false, false, Some(12 * GIB), Some(32 * GIB)), FREE_BYTES);
    assert_eq!(free_bytes_cap_for_host(None, false, false, None, None), FREE_BYTES);
    // Tight local VRAM (< 6.5 GiB) tightens steady-state cap to 384 MiB even with 32 GiB RAM.
    assert_eq!(
        free_bytes_cap_for_host(None, false, false, Some(TIGHT_VRAM_BUDGET_BYTES - 1), Some(32 * GIB)),
        TIGHT_FREE_BYTES
    );
    assert_eq!(free_bytes_cap_for_host(None, false, false, Some(5 * GIB), Some(32 * GIB)), TIGHT_FREE_BYTES);
    // <= 16 GiB physical RAM (including 15.73 GiB laptops) tightens steady-state cap to 384 MiB.
    assert_eq!(free_bytes_cap_for_host(None, false, false, Some(12 * GIB), Some(16 * GIB)), TIGHT_FREE_BYTES);
    assert_eq!(
        free_bytes_cap_for_host(None, false, false, Some(12 * GIB), Some(15_730 * MIB)),
        TIGHT_FREE_BYTES
    );
    // Wine keeps 64 MiB default regardless of host VRAM/RAM.
    assert_eq!(free_bytes_cap_for_host(None, true, false, Some(16 * GIB), Some(64 * GIB)), WINE_FREE_BYTES);
    // UCL_UPLOAD_POOL_MB overrides defaults cleanly (0 disables caching; positive values clamp 16..=2048 MiB).
    assert_eq!(free_bytes_cap_for_host(Some("0"), false, false, Some(12 * GIB), Some(32 * GIB)), 0);
    assert_eq!(free_bytes_cap_for_host(Some("4"), false, false, Some(12 * GIB), Some(32 * GIB)), 16 * MIB);
    assert_eq!(free_bytes_cap_for_host(Some("256"), false, false, Some(5 * GIB), Some(16 * GIB)), 256 * MIB);
    assert_eq!(free_bytes_cap_for_host(Some("9999"), false, false, Some(5 * GIB), Some(16 * GIB)), 2048 * MIB);
    assert_eq!(free_bytes_cap_for_host(Some("bogus"), false, false, Some(5 * GIB), Some(32 * GIB)), TIGHT_FREE_BYTES);
    // Hard pressure caps at min(steady, HARD_FREE_BYTES = 64 MiB) and never raises an explicit 0 cap.
    assert_eq!(free_bytes_cap_for_host(None, false, true, Some(12 * GIB), Some(32 * GIB)), HARD_FREE_BYTES);
    assert_eq!(free_bytes_cap_for_host(None, false, true, Some(5 * GIB), Some(16 * GIB)), HARD_FREE_BYTES);
    assert_eq!(free_bytes_cap_for_host(Some("0"), false, true, Some(12 * GIB), Some(32 * GIB)), 0);
    assert_eq!(free_bytes_cap_for_host(Some("256"), false, true, Some(12 * GIB), Some(32 * GIB)), HARD_FREE_BYTES);
    assert_eq!(free_bytes_cap_for_host(Some("32"), false, true, Some(12 * GIB), Some(32 * GIB)), 32 * MIB);
}

#[test]
fn upload_pool_pressure_keeps_staging_on_local_only_and_trims_on_non_local_or_low_host() {
    use super::super::vram::{
        set_test_hard_pressure_level, set_test_hard_reclaim_enabled, set_test_host_memory_avail,
        HardPressureLevel, HostMemoryAvail,
    };
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    // Healthy host (>= 384 MiB phys) and inactive non-local/total pressure keep the 384 MiB tight-host cap.
    assert!(!upload_pool_pressure_active_for(false, false, Some(UPLOAD_HOST_PHYS_TRIM_BYTES)));
    assert!(!upload_pool_pressure_active_for(false, false, Some(2 * GIB)));
    assert!(!upload_pool_pressure_active_for(false, false, None));

    // Total pressure, low non-local headroom, or available host physical RAM < 384 MiB triggers 64 MiB trim.
    assert!(upload_pool_pressure_active_for(true, false, Some(2 * GIB)));
    assert!(upload_pool_pressure_active_for(false, true, Some(2 * GIB)));
    assert!(upload_pool_pressure_active_for(false, false, Some(UPLOAD_HOST_PHYS_TRIM_BYTES - 1)));

    let _en = set_test_hard_reclaim_enabled(true);
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::None);
        let _ok_host = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 512 * MIB,
            avail_commit: 8 * GIB,
        }));
        assert!(!upload_pool_pressure_active());
        assert_eq!(
            free_bytes_cap_for_host(None, false, upload_pool_pressure_active(), Some(5 * GIB), Some(16 * GIB)),
            384 * MIB
        );
    }
    // Local-only VRAM pressure with healthy non-local & host RAM MUST NOT shrink non-local UPLOAD staging.
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::LocalOverOsBudget);
        let _ok_host = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 2 * GIB,
            avail_commit: 8 * GIB,
        }));
        assert!(!upload_pool_pressure_active());
        assert_eq!(
            free_bytes_cap_for_host(None, false, upload_pool_pressure_active(), Some(5 * GIB), Some(16 * GIB)),
            384 * MIB
        );
    }
    // Total/non-local pressure trims non-local UPLOAD staging down to 64 MiB.
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::TotalNearOsBudget);
        let _ok_host = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 2 * GIB,
            avail_commit: 8 * GIB,
        }));
        assert!(upload_pool_pressure_active());
        assert_eq!(
            free_bytes_cap_for_host(None, false, upload_pool_pressure_active(), Some(5 * GIB), Some(16 * GIB)),
            64 * MIB
        );
    }
    // Low host physical RAM (< 384 MiB) trims non-local UPLOAD staging down to 64 MiB even under idle DXGI.
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::None);
        let _low_phys = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 300 * MIB,
            avail_commit: 8 * GIB,
        }));
        assert!(upload_pool_pressure_active());
        assert_eq!(
            free_bytes_cap_for_host(None, false, upload_pool_pressure_active(), Some(5 * GIB), Some(16 * GIB)),
            64 * MIB
        );
    }
    // Low host commit (< 2 GiB) trims non-local UPLOAD staging even under local-only DXGI pressure.
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::LocalOverOsBudget);
        let _low_commit = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 2 * GIB,
            avail_commit: 1024 * MIB,
        }));
        assert!(upload_pool_pressure_active());
        assert_eq!(
            free_bytes_cap_for_host(None, false, upload_pool_pressure_active(), Some(5 * GIB), Some(16 * GIB)),
            64 * MIB
        );
    }
}

#[test]
fn content_hash_and_bytes_all_zero_avx2_parity_and_zero_skip_invariants() {
    fn reference_hash(b: &[u8]) -> u64 {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut h = [K, K.rotate_left(17), K.rotate_left(31), K.rotate_left(47)];
        let mut chunks = b.chunks_exact(32);
        for c in &mut chunks {
            for (k, lane) in h.iter_mut().enumerate() {
                let v = u64::from_le_bytes(c[k * 8..k * 8 + 8].try_into().unwrap());
                *lane = (*lane ^ v).wrapping_mul(K).rotate_left(29);
            }
        }
        let mut tail = b.len() as u64;
        for (k, &x) in chunks.remainder().iter().enumerate() {
            tail = (tail ^ ((x as u64) << (8 * (k % 8)))).wrapping_mul(K).rotate_left(23);
        }
        h.iter().fold(tail, |a, &l| (a ^ l).wrapping_mul(K).rotate_left(27)).max(1)
    }

    let mut data = vec![0u8; 2 * PAGE + 137];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131)) ^ (i >> 2)) as u8;
    }
    for len in (0..=260).chain([1024, 4096, 4097, data.len()]) {
        assert_eq!(content_hash(&data[..len]), reference_hash(&data[..len]), "len={len}");
    }

    let zeros = vec![0u8; PAGE + 99];
    assert!(bytes_all_zero(&zeros));
    assert!(bytes_all_zero_scalar(&zeros));
    for pos in [0, 1, 31, 32, 63, 127, 128, 255, 511, PAGE - 1, PAGE, zeros.len() - 1] {
        let mut bad = zeros.clone();
        bad[pos] = 0x40;
        assert!(!bytes_all_zero(&bad), "non-zero byte at {pos} missed");
    }

    // Verify `changed()` whole-page zero skip stays exact on untouched zeros and detects any write.
    let mut page_buf = vec![0u8; 4 * PAGE];
    let src = (page_buf.as_mut_ptr() as usize).next_multiple_of(PAGE);
    let known: Known = Default::default();
    all_zero(&known, src, 2 * PAGE);
    let dirty = [src, src + PAGE];
    let (ch, bytes) = unsafe { changed(&[Written { src, size: 2 * PAGE, dirty: &dirty, known: &known, pages: None }], true) };
    assert_eq!(ch, vec![Change::None]);
    assert_eq!(bytes, 2 * PAGE);
    unsafe { ((src + PAGE + 4095) as *mut u8).write_volatile(1) };
    let (ch2, _) = unsafe { changed(&[Written { src, size: 2 * PAGE, dirty: &dirty, known: &known, pages: None }], true) };
    assert_eq!(ch2, vec![Change::Parts(vec![(PAGE, 2 * PAGE)])]);
}

#[test]
fn fill_hashed_skips_clean_neighbors_and_fresh_dirty_pages_while_catching_decommit_and_aba() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetWriteWatch(
            flags: u32,
            base: *const c_void,
            size: usize,
            addresses: *mut *mut c_void,
            count: *mut usize,
            granularity: *mut u32,
        ) -> u32;
        fn ResetWriteWatch(base: *const c_void, size: usize) -> u32;
    }

    unsafe {
        let Some(dev) = test_device() else { return };
        // 256x256 RGBA8 in 64KB_S: 4 x 64 KiB blocks (64 x 4 KiB pages total).
        let m = make(&dev, (3, 256, 256, 1, 1, 28, 0x109));
        let size = m.tex.size() as usize;
        assert_eq!(size, 4 * 0x1_0000);
        let src = VirtualAlloc(
            std::ptr::null(),
            size,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(src, 0);

        let content = random_bytes(size, 123);
        let put = |from: usize, to: usize| {
            std::ptr::copy_nonoverlapping(content.as_ptr().add(from), (src + from) as *mut u8, to - from);
        };
        put(0, size);

        let known: Known = Default::default();
        let pages: Vec<usize> = (0..size / PAGE).map(|k| src + k * PAGE).collect();
        let look = |of: &[usize]| changed(&[Written { src, size, dirty: of, known: &known, pages: None }], true).0.remove(0);
        let upload_with = |changed: Option<Vec<(usize, usize)>>, fresh: bool| -> usize {
            let it = [Item {
                res: m.res.clone(),
                src,
                tex: Arc::clone(&m.tex),
                states: vec![D3D12_RESOURCE_STATE_COMMON],
                changed,
                known: Some(Arc::clone(&known)),
                pages: None,
                mapped_levels: None,
                subresource_filter: None,
            }];
            let (mut p, mut bytes) = (Vec::new(), 0u64);
            plan_item(&dev, 0, &it[0], &mut bytes, &mut p).unwrap();
            let mut buf = vec![0u8; bytes as usize];
            FILL_NOTE_HASHES.with(|c| c.set(0));
            fill_with_fresh(&it, &p, &work_of(&it, &p), buf.as_mut_ptr(), bytes, &[fresh]);
            FILL_NOTE_HASHES.with(|c| c.get())
        };

        // Verify cached partial footprint format matches native `GetCopyableFootprints`.
        let rd = m.res.GetDesc();
        let mut expected_fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        dev.GetCopyableFootprints(&rd, 0, 1, 0, Some(&mut expected_fp), None, None, None);
        assert_eq!(copyable_footprint_format(&dev, &rd), expected_fp.Footprint.Format);
        assert_eq!(copyable_footprint_format(&dev, &rd), expected_fp.Footprint.Format);

        // Initial whole upload populates all 64 page hashes.
        all_sent(&known, src, size);
        let _ = upload_with(None, false);
        assert_eq!(look(&pages), Change::None);

        // 1. `hashes_fresh = false`: without a post-fill `GetWriteWatch(0)` guard, `Hashes::note`
        //    must hash ALL copied whole pages (dirty page AND committed neighbors in the 64 KiB
        //    block) so a concurrent write to a committed neighbor cannot cause stale-hash ABA.
        *((src + 0x1_0000) as *mut u8) ^= 1;
        assert_eq!(look(&[src + 0x1_0000]), Change::Parts(vec![(0x1_0000, 0x1_1000)]));
        let orig_neighbor = std::slice::from_raw_parts((src + 0x1_1000) as *const u8, PAGE).to_vec();
        // Concurrent CPU overwrite of still-committed neighbor page B after `look(A)` and before `fill`:
        *((src + 0x1_1000) as *mut u8) ^= 0x55;
        let hashed_unfresh = upload_with(Some(vec![(0x1_0000, 0x1_1000)]), false);
        assert_eq!(
            hashed_unfresh, 16,
            "hashes_fresh=false must hash all 16 copied pages (dirty page + 15 neighbors)"
        );
        // Restore neighbor page B to its original bytes: must still report `Change::Parts(B)`.
        std::ptr::copy_nonoverlapping(orig_neighbor.as_ptr(), (src + 0x1_1000) as *mut u8, PAGE);
        assert_eq!(
            look(&[src + 0x1_1000]),
            Change::Parts(vec![(0x1_1000, 0x1_2000)]),
            "committed neighbor overwritten before unfresh fill and then restored must re-upload"
        );
        let _ = upload_with(Some(vec![(0x1_1000, 0x1_2000)]), false);
        assert_eq!(look(&pages), Change::None);

        // 2. Decommitted neighbor safety: even with `hashes_fresh = true`, a decommitted neighbor
        //    produces `all_committed == false`, so `Hashes::note` still records `whole_zero` for it.
        *((src + 0x1_0000) as *mut u8) ^= 1;
        assert_eq!(look(&[src + 0x1_0000]), Change::Parts(vec![(0x1_0000, 0x1_1000)]));
        assert_ne!(VirtualFree((src + 0x1_8000) as *mut c_void, 0x8000, MEM_DECOMMIT), 0);
        let hashed_decommit = upload_with(Some(vec![(0x1_0000, 0x1_1000)]), true);
        assert!(hashed_decommit > 0, "decommitted block must not skip hashing");
        assert!(!VirtualAlloc((src + 0x1_8000) as *const c_void, 0x8000, MEM_COMMIT, PAGE_READWRITE).is_null());
        put(0x1_8000, 0x2_0000);
        assert_eq!(
            look(&pages[0x18..0x20]),
            Change::Parts(vec![(0x1_8000, 0x2_0000)]),
            "decommitted neighbors must have been recorded as zeros"
        );
        let _ = upload_with(Some(vec![(0x1_8000, 0x2_0000)]), false);
        assert_eq!(look(&pages), Change::None);

        // 3. `hashes_fresh = true`: when dirty pages were freshly hashed by `changed()`
        //    and all pages stay committed, `fill_with_fresh` executes ZERO `content_hash` calls!
        *((src + 0x2_0000) as *mut u8) ^= 1;
        *((src + 0x2_1000) as *mut u8) ^= 1;
        assert_eq!(ResetWriteWatch(src as *const c_void, size), 0);
        assert_eq!(
            look(&[src + 0x2_0000, src + 0x2_1000]),
            Change::Parts(vec![(0x2_0000, 0x2_2000)])
        );
        let hashed_layer2 = upload_with(Some(vec![(0x2_0000, 0x2_2000)]), true);
        assert_eq!(hashed_layer2, 0, "hashes_fresh=true must skip hashing both dirty pages and clean neighbors in fill");

        // 4. `hashes_fresh = true` concurrent-write ABA protection (BOTH dirty page AND committed
        //    neighbor in the same 64 KiB block): mutate page 0 -> reset watch -> `changed()`
        //    records `mutated` -> concurrent writes overwrite BOTH page 0 and neighbor page 1
        //    before `fill` -> `fill` skips re-hashing -> post-fill `GetWriteWatch(0)` over the
        //    entire texture extent detects BOTH pages and invalidates them via `not_known` ->
        //    ABA revert back to prior bytes MUST still report `Change::Parts` for BOTH, while
        //    untouched clean neighbor page 2 stays known (`Change::None`).
        *((src + 5) as *mut u8) ^= 1;
        let mutated_page0 = std::slice::from_raw_parts(src as *const u8, PAGE).to_vec();
        let orig_neighbor1 = std::slice::from_raw_parts((src + PAGE) as *const u8, PAGE).to_vec();
        assert_eq!(ResetWriteWatch(src as *const c_void, size), 0);
        assert_eq!(look(&[src]), Change::Parts(vec![(0, PAGE)]));
        // Concurrent CPU writes between `changed()` and `fill()` to dirty page 0 and neighbor page 1:
        std::ptr::write_bytes(src as *mut u8, 0, PAGE);
        *((src + PAGE) as *mut u8) ^= 0xAA;
        let hashed_aba = upload_with(Some(vec![(0, PAGE)]), true);
        assert_eq!(hashed_aba, 0, "hashes_fresh=true skips fill hashing while post-fill watch guards ABA");
        // Post-fill non-reset `GetWriteWatch(0)` across `[src, src + size)` catches BOTH writes.
        let mut watch_buf = [std::ptr::null_mut::<c_void>(); 64];
        let (mut count, mut gran) = (watch_buf.len(), PAGE as u32);
        assert_eq!(
            GetWriteWatch(0, src as *const c_void, size, watch_buf.as_mut_ptr(), &mut count, &mut gran),
            0
        );
        let dirtied: Vec<(usize, usize)> = watch_buf[..count]
            .iter()
            .filter_map(|&p| {
                let p = p as usize;
                let lo = p.max(src);
                let hi = (p + gran as usize).min(src + size);
                (lo < hi).then_some((lo - src, hi - src))
            })
            .collect();
        assert!(dirtied.contains(&(0, PAGE)), "GetWriteWatch(0) must detect concurrent write to page 0: {dirtied:?}");
        assert!(
            dirtied.contains(&(PAGE, 2 * PAGE)),
            "GetWriteWatch(0) over full texture extent must detect concurrent write to neighbor page 1: {dirtied:?}"
        );
        not_known(&known, src, Some(&dirtied));
        // ABA revert BOTH page 0 and neighbor page 1 back to prior bytes:
        std::ptr::copy_nonoverlapping(mutated_page0.as_ptr(), src as *mut u8, PAGE);
        std::ptr::copy_nonoverlapping(orig_neighbor1.as_ptr(), (src + PAGE) as *mut u8, PAGE);
        assert_eq!(
            look(&[src]),
            Change::Parts(vec![(0, PAGE)]),
            "ABA revert of dirty page 0 after post-fill GetWriteWatch(0) invalidation must still upload"
        );
        assert_eq!(
            look(&[src + PAGE]),
            Change::Parts(vec![(PAGE, 2 * PAGE)]),
            "ABA revert of committed neighbor page 1 after post-fill GetWriteWatch(0) invalidation must still upload"
        );
        assert_eq!(
            look(&[src + 2 * PAGE]),
            Change::None,
            "untouched clean neighbor page 2 must stay known without re-upload"
        );

        VirtualFree(src as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn committed_neighbor_aba_when_hashes_fresh_false_still_reuploads_restored_neighbor() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    unsafe {
        let Some(dev) = test_device() else { return };
        let m = make(&dev, (3, 256, 256, 1, 1, 28, 0x109));
        let size = m.tex.size() as usize;
        assert_eq!(size, 4 * 0x1_0000);
        let src = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(src, 0);

        let content = random_bytes(size, 456);
        std::ptr::copy_nonoverlapping(content.as_ptr(), src as *mut u8, size);

        let known: Known = Default::default();
        let look = |of: &[usize]| changed(&[Written { src, size, dirty: of, known: &known, pages: None }], true).0.remove(0);
        let upload_with = |changed: Option<Vec<(usize, usize)>>, fresh: bool| {
            let it = [Item {
                res: m.res.clone(),
                src,
                tex: Arc::clone(&m.tex),
                states: vec![D3D12_RESOURCE_STATE_COMMON],
                changed,
                known: Some(Arc::clone(&known)),
                pages: None,
                mapped_levels: None,
                subresource_filter: None,
            }];
            let (mut p, mut bytes) = (Vec::new(), 0u64);
            plan_item(&dev, 0, &it[0], &mut bytes, &mut p).unwrap();
            let mut buf = vec![0u8; bytes as usize];
            fill_with_fresh(&it, &p, &work_of(&it, &p), buf.as_mut_ptr(), bytes, &[fresh]);
        };

        // Initial whole upload records known hashes for all pages.
        all_sent(&known, src, size);
        upload_with(None, false);

        // Dirty page A at 0x10000, run look(A), then concurrently overwrite still-committed
        // neighbor page B at 0x11000 in the same 64 KiB block before `upload_with(A, false)`.
        const PAGE_A: usize = 0x1_0000;
        const PAGE_B: usize = 0x1_1000;
        *((src + PAGE_A) as *mut u8) ^= 1;
        assert_eq!(look(&[src + PAGE_A]), Change::Parts(vec![(PAGE_A, PAGE_A + PAGE)]));
        let orig_b = std::slice::from_raw_parts((src + PAGE_B) as *const u8, PAGE).to_vec();
        *((src + PAGE_B) as *mut u8) ^= 0xFF;

        upload_with(Some(vec![(PAGE_A, PAGE_A + PAGE)]), false);

        // Restore page B back to its original bytes: because `fill` uploaded temporary B and
        // recorded its hash, `look(B)` MUST report `Change::Parts` covering B.
        std::ptr::copy_nonoverlapping(orig_b.as_ptr(), (src + PAGE_B) as *mut u8, PAGE);
        assert_eq!(
            look(&[src + PAGE_B]),
            Change::Parts(vec![(PAGE_B, PAGE_B + PAGE)]),
            "restored committed neighbor page B must re-upload after temporary B was copied by unfresh fill"
        );

        VirtualFree(src as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn volume_upload_preserves_gaps_and_unmapped_mips() {
    unsafe {
        let Some(dev) = test_device() else { return };
        let m = make(&dev, (4, 68, 40, 32, 4, 28, 0x105));
        let mem = random_bytes(m.tex.size() as usize, 397);
        let want = super::super::title_textures::subresources(mem.as_ptr() as usize, &m.tex);
        let items = [Item {
            res: m.res.clone(), src: mem.as_ptr() as usize, tex: Arc::clone(&m.tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON], changed: None, known: None,
            pages: None, mapped_levels: Some(0b1101), subresource_filter: None,
        }];
        let (mut pieces, mut bytes) = (Vec::new(), 137u64);
        plan_item(&dev, 0, &items[0], &mut bytes, &mut pieces).unwrap();
        assert_eq!(pieces.iter().map(|p| p.sub).collect::<Vec<_>>(), [0, 2, 3]);
        assert_eq!(pieces[0].at, 512);
        let work = work_of(&items, &pieces);
        assert!(matches!(work.as_slice(), [Work::Volume { .. }]));
        let mut expected = vec![0xA5; bytes as usize + 59];
        for p in &pieces {
            let w = &want[p.sub as usize];
            let pitch = p.footprint.RowPitch as usize;
            assert_eq!(pitch, w.row_bytes.next_multiple_of(256));
            assert_eq!(w.data.len(), w.row_bytes * p.footprint.Height as usize * p.footprint.Depth as usize);
            for (i, row) in w.data.chunks_exact(w.row_bytes).enumerate() {
                let at = p.at as usize + i * pitch;
                expected[at..at + w.row_bytes].copy_from_slice(row);
            }
        }
        for share in [0, u64::MAX] {
            let mut buf = vec![0xA5; expected.len()];
            fill(&items, &pieces, &work, buf.as_mut_ptr(), share);
            assert!(buf == expected, "volume row, alignment gap or padding mismatch");
        }
    }
}
