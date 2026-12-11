use super::*;

/// The GPU's write of a texture read through its pages counts from the submit of the list
/// that records it: a mapping changed by a later call takes the texture back (its pages go up
/// again as they are), one changed before that submit leaves it the GPU's – a list recorded
/// before the call and submitted after it, a list submitted again – and a list reset writes
/// nothing more.
#[test]
fn a_gpu_write_counts_from_the_submit_of_its_list() {
    use crate::hle::kernelx::mirrors::{self, PAGE};
    use texture_upload::{Again, Change};
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // (no submit looks while a texture of no resource is in the table)
    let _refresh = REFRESH.lock().unwrap();
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let (cpu, gpu, pages, home) = paged_views(181 * PAGE, 2);
        map_pages(gpu, &[[0, 0, 1]], home, 2);
        recheck_gpu_view_sources();
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
        assert_eq!(tex.size() as usize, PAGE);
        // a key of no resource, never dereferenced
        let res = 0x7E57_0000_5000usize;
        let known: texture_upload::Known = Default::default();
        texture_upload::all_sent(&known, gpu, PAGE);
        let e = Entry { device: 0, va: gpu, src: gpu, in_gpu_view: true, in_view: false, paged: true, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, written_call: 0, placed: false, unmapped: false, generation: 0, known: Arc::clone(&known), target: false, committed_bytes: 0, committed_reason: CommittedReason::None, gpu_writers: Vec::new(), cpu_backed: true };
        TEXTURES.lock().unwrap().insert(res, e);
        TEXTURES_LEN.fetch_add(1, Ordering::Relaxed);
        let state = || TEXTURES.lock().unwrap().by_res.get(&res).map(|e| (e.gpu_written, e.written_call)).unwrap();
        let again = || (AGAIN.lock().unwrap().remove(&res), texture_upload::take_again(&known, 0, 0));
        let page_again = || (true, Again::Now(Change::Parts(vec![(0, PAGE)])));
        let queue = WriterQueueId { raw: 0x7E57_0000_6000, generation: 1 };
        let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        // recorded before a call, submitted after it
        let w1 = capture_gpu_write(res, all).unwrap();
        assert_eq!(state(), (false, 0), "nothing is marked as it is recorded");
        map_pages(gpu, &[[0, 1, 1]], home, 2);
        let c1 = mirrors::calls();
        publish_gpu_writes(queue, &[w1]);
        assert!(state().0 && state().1 >= c1, "marked and stamped at its submit");
        recheck_gpu_view_sources();
        assert!(state().0, "the GPU's write came after the mapping");
        assert_eq!(again(), (false, Again::Nothing));
        // a mapping changed by a later call takes it back
        map_pages(gpu, &[[2, 0, 1]], home, 2);
        recheck_gpu_view_sources();
        assert!(!state().0, "an older GPU write gives way");
        assert_eq!(again(), page_again(), "the page goes up again as it is, with no comparison");
        // a segment submitted before a call and again after it
        let w2 = capture_gpu_write(res, all).unwrap();
        publish_gpu_writes(queue, &[w2]);
        map_pages(gpu, &[[0, 0, 1]], home, 2);
        publish_gpu_writes(queue, &[w1, w2]);
        recheck_gpu_view_sources();
        assert!(state().0, "the second submit came after the mapping");
        assert_eq!(again(), (false, Again::Nothing));
        // a submit of segments that write nothing marks nothing
        map_pages(gpu, &[[0, 1, 1]], home, 2);
        publish_gpu_writes(queue, &[]);
        recheck_gpu_view_sources();
        assert!(!state().0);
        assert_eq!(again(), page_again());
        forget(res);
        drop_paged_views(cpu, gpu, pages);
    }
}

/// What a texture's pages held is forgotten when its texels come from the title's memory again
/// after a GPU write, and for the parts another page is mapped under.
#[test]
fn a_texture_back_from_the_gpu_is_not_known() {
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x105)).unwrap());
    let (src, size) = (0x7E58_0000_0000usize, tex.size() as usize);
    let known: texture_upload::Known = Default::default();
    let mut e = Entry { device: 0, va: src, src, in_gpu_view: true, in_view: false, paged: true, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, written_call: 0, placed: false, unmapped: false, generation: 0, known: Arc::clone(&known), target: false, committed_bytes: 0, committed_reason: CommittedReason::None, gpu_writers: Vec::new(), cpu_backed: true };
    let zeros = |part| texture_upload::held_zeros(&known, src, size, part);
    texture_upload::all_zero(&known, src, size);
    assert!(mapping_changed(&mut e, 1, vec![(0, 0x1_0000)], true));
    assert!(!zeros((0, 0x1000)) && !zeros((0xF000, 0x1_0000)) && zeros((0x1_0000, size)), "the page that is another one");
    texture_upload::all_zero(&known, src, size);
    e.gpu_written = true;
    assert!(mapping_changed(&mut e, 1, vec![(0, 0x1_0000)], true) && !e.gpu_written);
    assert!(!zeros((0x1_0000, 0x1_1000)) && !zeros((size - 0x1000, size)), "all of what the GPU wrote");
    // nothing is kept of a look going on either
    texture_upload::all_zero(&known, src, size);
    from_memory_again(&mut e);
    assert!(zeros((0, size)), "it was not the GPU's");
}

/// Every write shows in the looks only where all of the memory is watched, also that of each page
/// a texture is read through, and no shader writes the title's pages in place.
#[test]
fn writes_are_reported_where_all_is_watched() {
    const P: usize = 0x1_0000;
    let (src, watched) = (0x7E59_0000_0000usize, [(0x7E59_0000_0000usize, 4 * P), (0x7E5A_0000_0000, P)]);
    assert!(!super::super::writes_reported(src, 4 * P, None, &watched, true), "a page view may show it to a shader");
    let writes_reported = |src, size, pages: Option<&texture_upload::PageMap>, watched: &[(usize, usize)]| super::super::writes_reported(src, size, pages, watched, false);
    assert!(writes_reported(src, 4 * P, None, &watched) && !writes_reported(src, 4 * P + 1, None, &watched) && !writes_reported(src, P, None, &[]));
    let view = 0x7E5B_0000_0000usize;
    let map = |at: Vec<usize>| texture_upload::PageMap::new(view, at);
    assert!(writes_reported(view, 3 * P, Some(&map(vec![src + P, 0, 0x7E5A_0000_0001])), &watched), "what shows nothing is not written");
    assert!(!writes_reported(view, 3 * P, Some(&map(vec![src + P, 0, 0x7E5A_0001_0000])), &watched));
    assert!(writes_reported(view, 2 * P, Some(&map(vec![src + P, 0, 0x7E5A_0001_0000])), &watched), "the page behind it");
}

/// What goes up is counted in whole blocks, and a volume whole.
#[test]
fn an_upload_is_counted_in_blocks() {
    let flat = xg::Texture::new(&console_desc(3, 1024, 1024, 1, 1, 28, 0x109)).unwrap();
    let volume = xg::Texture::new(&console_desc(4, 128, 128, 32, 1, 28, 0x105)).unwrap();
    let parts = [(0x1000usize, 0x2000usize), (0x1_F000, 0x2_1000)];
    assert_eq!(upload_bytes(Some(&parts), &flat), 3 << 16);
    assert_eq!((upload_bytes(None, &flat), upload_bytes(Some(&parts), &volume)), (flat.size() as usize, volume.size() as usize));
}

/// A texture read through its pages finds its written pages through the GPU-view pages a
/// write reaches: a write where a mapped page is kept, and one in the CPU view under a page
/// the queue's page mappings never named; those that differ from what went up are sent.
#[test]
fn an_untouched_page_of_a_paged_texture_is_found_written() {
    use crate::hle::kernelx::mirrors::{views_of_written, PAGE};
    use texture_upload::{Change, Written};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let (cpu, gpu, pages, home) = paged_views(191 * PAGE, 1);
        assert_eq!(VirtualAlloc((cpu + PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, cpu + PAGE);
        std::ptr::write_bytes(home as *mut u8, 0x21, PAGE);
        std::ptr::write_bytes((cpu + PAGE) as *mut u8, 0x43, PAGE);
        // a texture over view pages 0 (the pool page mapped there) and 1 (never named)
        map_pages(gpu, &[[0, 0, 1]], home, 1);
        let m = page_map(gpu, 2 * PAGE, false).expect("a table");
        let known: texture_upload::Known = Default::default();
        texture_upload::all_sent(&known, gpu, 2 * PAGE);
        let compare = |dirty: &[usize]| texture_upload::changed(&[Written { src: gpu, size: 2 * PAGE, dirty, known: &known, pages: Some(&m) }], true).0.remove(0);
        let all: Vec<usize> = (0..2 * PAGE / 0x1000).map(|k| gpu + k * 0x1000).collect();
        assert_eq!(compare(&all), Change::Parts(vec![(0, 2 * PAGE)]), "nothing was known of it");
        // a write where the mapped page is kept, and one in the CPU view under the other page
        let (a, b) = (home + 0x2000, cpu + PAGE + 0x3000);
        let mut written = vec![a, b];
        written.sort_unstable();
        let look = |written: &[usize]| {
            let mut twins = Vec::new();
            views_of_written(written, &mut twins);
            twins.sort_unstable();
            twins.dedup();
            assert!(twins.contains(&(gpu + 0x2000)) && twins.contains(&(gpu + PAGE + 0x3000)), "{twins:x?}");
            compare(&twins)
        };
        assert_eq!(look(&written), Change::None, "they hold what went up");
        *(a as *mut u8) ^= 1;
        *(b as *mut u8) ^= 1;
        assert_eq!(look(&written), Change::Parts(vec![(0x2000, 0x3000), (PAGE + 0x3000, PAGE + 0x4000)]));
        assert_eq!(look(&written), Change::None);
        drop_paged_views(cpu, gpu, pages);
    }
}

/// `written_pages` reports what was written and not taken, at any number, and leaves it reported.
#[test]
fn written_pages_are_reported_without_being_taken() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const N: usize = 1500;
    unsafe {
        let p = VirtualAlloc(std::ptr::null(), N << 12, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(p, 0);
        assert!(written_pages(p, N << 12).is_empty());
        for k in 0..N {
            *((p + (k << 12) + 5) as *mut u8) = 1;
        }
        let all: Vec<usize> = (0..N).map(|k| p + (k << 12)).collect();
        assert_eq!(written_pages(p, N << 12), all);
        assert_eq!(written_pages(p + 0x1800, 0x1000), vec![p + 0x1000, p + 0x2000], "the pages a range lies on");
        // (they are still there for a look)
        let (mut buf, mut dirty, mut page) = (vec![std::ptr::null_mut(); 4096], Vec::new(), 0x1000);
        take_written(p, N << 12, &mut buf, &mut dirty, &mut page, None);
        assert_eq!(dirty, all);
        assert!(written_pages(p, N << 12).is_empty());
        VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
        let plain = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        *(plain as *mut u8) = 1;
        assert!(written_pages(plain, 0x1000).is_empty(), "memory that is not watched");
        VirtualFree(plain as *mut c_void, 0, MEM_RELEASE);
    }
}

/// A submit whose lists were closed before the last look began goes without a look of its own
/// (`UCL_LOOK_SKIP`) – not once the walk has found a written block since: no look took that one.
#[test]
fn a_block_the_walk_found_since_ends_the_skip() {
    let list = 0x7E57_1157usize as *mut c_void;
    note_list_closed(list as usize);
    std::thread::sleep(std::time::Duration::from_millis(2));
    // (other tests' submits only raise the time of the last look)
    let frame = super::super::super::present::activity().0;
    note_look_began(now_us(), frame);
    let (began, _) = last_look();
    if WALK_FOUND.load(Ordering::Acquire) < began {
        assert!(closed_before_last_look(&[list]));
    }
    WALK_FOUND.store(u64::MAX, Ordering::Release);
    assert!(!closed_before_last_look(&[list]), "the look before did not take the block the walk found");
    // (the next submit of the process looks for itself: nothing is lost by this)
    WALK_FOUND.store(now_us(), Ordering::Release);
    forget_list_closed(list as usize);
}

#[test]
fn closed_timestamp_cleared_on_list_reset() {
    let list = 0x7E57_2001usize as *mut c_void;
    note_list_closed(list as usize);
    let began = now_us() + 1000;
    assert!(closed_before_last_look_in(&[list], began, 5, 5, 0));
    // (a Reset of the list: list_x forgets its close)
    forget_list_closed(list as usize);
    assert!(!is_list_closed_for_test(list as usize), "a reset must clear CLOSED");
    assert!(!closed_before_last_look_in(&[list], began, 5, 5, 0), "reset list must not keep a stale CLOSED timestamp");
}

#[test]
fn closed_timestamp_cleared_on_release_and_pointer_reuse() {
    let list = 0x7E57_2002usize as *mut c_void;
    note_list_closed(list as usize);
    let began = now_us() + 1000;
    assert!(closed_before_last_look_in(&[list], began, 7, 7, 0));
    // Release removes CLOSED before deallocation so a newly allocated list at the same
    // address does not inherit the old object's pre-look close timestamp.
    forget_list_closed(list as usize);
    assert!(!is_list_closed_for_test(list as usize));
    assert!(!closed_before_last_look_in(&[list], began, 7, 7, 0), "reused list pointer must not skip before closing");
}

#[test]
fn new_frame_forces_look_even_for_pre_closed_list() {
    let list = 0x7E57_2003usize as *mut c_void;
    note_list_closed(list as usize);
    let began = now_us() + 1000;
    assert!(closed_before_last_look_in(&[list], began, 10, 10, 0), "same frame skips pre-closed list");
    assert!(!closed_before_last_look_in(&[list], began, 10, 11, 0), "new frame must force at least one fresh look");
    assert!(should_look(closed_before_last_look_in(&[list], began, 10, 11, 0), true, false));
    // `advance_look` advances monotonically across frames and never rewinds on a late round.
    let mut st = (0u64, u64::MAX);
    advance_look(&mut st, 100, 0);
    assert_eq!(st, (100, 0));
    advance_look(&mut st, 200, 0);
    assert_eq!(st, (200, 0));
    advance_look(&mut st, 150, 0);
    assert_eq!(st, (200, 0));
    advance_look(&mut st, 250, 1);
    assert_eq!(st, (250, 1));
    advance_look(&mut st, 300, 0);
    assert_eq!(st, (250, 1));
    forget_list_closed(list as usize);
}

#[test]
fn same_frame_pre_closed_lists_skip_look_when_enabled() {
    let l1 = 0x7E57_2004usize as *mut c_void;
    let l2 = 0x7E57_2005usize as *mut c_void;
    note_list_closed(l1 as usize);
    note_list_closed(l2 as usize);
    let began = now_us() + 1000;
    let old = closed_before_last_look_in(&[l1, l2], began, 12, 12, began - 1);
    assert!(old);
    assert!(!should_look(old, true, false), "UCL_LOOK_SKIP=1 skips look for same-frame pre-closed lists");
    assert!(should_look(old, false, false), "default off still runs look");
    forget_list_closed(l1 as usize);
    forget_list_closed(l2 as usize);
}

#[test]
fn list_closed_after_look_began_runs_look() {
    let l1 = 0x7E57_2006usize as *mut c_void;
    let l2 = 0x7E57_2007usize as *mut c_void;
    note_list_closed(l1 as usize);
    std::thread::sleep(std::time::Duration::from_millis(2));
    let began = now_us();
    std::thread::sleep(std::time::Duration::from_millis(2));
    note_list_closed(l2 as usize);
    let old = closed_before_last_look_in(&[l1, l2], began, 15, 15, 0);
    assert!(!old, "list closed after LOOK_BEGAN must force a look even in the same frame");
    assert!(should_look(old, true, false));
    forget_list_closed(l1 as usize);
    forget_list_closed(l2 as usize);
}

#[test]
fn walk_found_at_or_after_look_began_runs_look() {
    let list = 0x7E57_2008usize as *mut c_void;
    note_list_closed(list as usize);
    let began = now_us() + 1000;
    assert!(closed_before_last_look_in(&[list], began, 20, 20, began - 1));
    assert!(!closed_before_last_look_in(&[list], began, 20, 20, began), "WALK_FOUND == LOOK_BEGAN must run look");
    assert!(!closed_before_last_look_in(&[list], began, 20, 20, began + 1), "WALK_FOUND > LOOK_BEGAN must run look");
    assert!(should_look(closed_before_last_look_in(&[list], began, 20, 20, began), true, false));
    forget_list_closed(list as usize);
}

/// Pages found ahead of a submit are kept until one takes them, are not reported again, and a
/// page written after that is found again.
#[test]
fn pages_found_ahead_are_kept_for_the_next_submit() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const N: usize = 256;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), N << 12, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let mut buf = vec![std::ptr::null_mut::<c_void>(); 64];
        let ahead = Mutex::new(Vec::new());
        let write = |k: usize| ((base + (k << 12)) as *mut u8).write_volatile(1);
        for k in (0..N).step_by(2) {
            write(k);
        }
        assert_eq!(take_piece(base, N << 12, &mut buf, &ahead), N / 2, "past a full buffer too");
        assert_eq!(*ahead.lock().unwrap(), (0..N).step_by(2).map(|k| base + (k << 12)).collect::<Vec<_>>());
        let (mut dirty, mut page) = (Vec::new(), 0u32);
        take_written(base, N << 12, &mut buf, &mut dirty, &mut page, None);
        assert!(dirty.is_empty(), "a look does not find them again");
        write(8);
        write(9);
        assert_eq!(take_piece(base, N << 12, &mut buf, &ahead), 2);
        assert_eq!(ahead.lock().unwrap()[N / 2..], [base + 0x8000, base + 0x9000], "written again: found again, behind the others");
        // (only of its own piece)
        write(0);
        write(200);
        assert_eq!(take_piece(base + (100 << 12), 100 << 12, &mut buf, &ahead), 0);
        assert_eq!(take_piece(base + (100 << 12), 101 << 12, &mut buf, &ahead), 1);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// More written pages than one call reports: each is found once, in order, and the look
/// resets them – a buffer that fills in the middle of the range and one that fills exactly.
#[test]
fn written_pages_past_a_full_buffer_are_all_found_once() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const PAGES: usize = 1000;
    const PAGE: usize = 0x1000;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert!(base != 0);
        let mut buf = vec![std::ptr::null_mut::<c_void>(); 64];
        let (mut dirty, mut page) = (Vec::new(), 0u32);
        take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, None);
        for written in [(0..PAGES).filter(|i| i % 7 != 3).collect::<Vec<_>>(), (0..128).map(|i| i * 5).collect()] {
            let want: Vec<usize> = written.iter().map(|i| base + i * PAGE).collect();
            for &a in &want {
                (a as *mut u8).write_volatile(1);
            }
            dirty.clear();
            take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, None);
            assert_eq!(page as usize, PAGE);
            assert_eq!(dirty, want, "{} pages written", want.len());
            dirty.clear();
            take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, None);
            assert!(dirty.is_empty(), "the look reset what it reported");
        }
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
#[ignore = "manual Windows GetWriteWatch timing"]
fn benchmark_write_watch_calls_against_gap_bytes() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const PAGE: usize = 0x1000;
    const SIZE: usize = 49 << 20;
    fn distribution(mut samples: Vec<u64>) -> (u64, u64, u64) {
        samples.sort_unstable();
        (samples[0], samples[samples.len() / 2], samples[samples.len() - 1])
    }
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let mut buf = vec![std::ptr::null_mut::<c_void>(); 64];
        let (mut dirty, mut page) = (Vec::with_capacity(64), 0u32);
        assert!(take_written(base, SIZE, &mut buf, &mut dirty, &mut page, None));
        for gap_mb in [4usize, 6, 8, 10, 16] {
            let gap = gap_mb << 20;
            let spans: Vec<usize> = (0..4).map(|i| base + i * (PAGE + gap)).collect();
            let mut samples: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
            for trial in 0..9 {
                let order = if trial % 2 == 0 { [false, true] } else { [true, false] };
                for merged in order {
                    for written in [false, true] {
                        dirty.clear();
                        assert!(take_written(base, SIZE, &mut buf, &mut dirty, &mut page, None));
                        dirty.clear();
                        if written {
                            for &at in &spans { (at as *mut u8).write_volatile(1) }
                        }
                        let mut measurement = WatchMeasurement::default();
                        if merged {
                            assert!(take_written(spans[0], spans[3] + PAGE - spans[0], &mut buf, &mut dirty, &mut page, Some(&mut measurement)));
                            assert_eq!(measurement.calls, 1);
                        } else {
                            for &at in &spans {
                                assert!(take_written(at, PAGE, &mut buf, &mut dirty, &mut page, Some(&mut measurement)));
                            }
                            assert_eq!(measurement.calls, spans.len() as u64);
                        }
                        dirty.sort_unstable();
                        assert_eq!(dirty, if written { spans.clone() } else { Vec::new() });
                        samples[(merged as usize) * 2 + written as usize].push(measurement.elapsed_ns);
                    }
                }
            }
            println!("gap {gap_mb} MiB ns min/median/max: separate clean {:?}, dirty {:?}; merged clean {:?}, dirty {:?}", distribution(samples[0].clone()), distribution(samples[1].clone()), distribution(samples[2].clone()), distribution(samples[3].clone()));
        }
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn cold_walk_ranges_subtracts_fresh_hot_blocks_and_covers_entire_watched_span() {
    let base0 = 0x2_0000_0000usize;
    let base1 = 0x3_0000_0000usize;
    // Range 0 starts mid-block (+64 KiB) and spans 6 blocks; range 1 spans 3 blocks.
    let ranges = vec![
        (base0 + 0x1_0000, 6 * HOT_BLOCK - 0x2_0000),
        (base1, 3 * HOT_BLOCK),
    ];
    let hot = vec![
        base0,                     // overlaps start of range 0 partially
        base0 + 2 * HOT_BLOCK,     // interior block
        base0 + 3 * HOT_BLOCK,     // adjacent interior block
        base0 + 5 * HOT_BLOCK,     // overlaps end of range 0 partially
        base1 + HOT_BLOCK,         // middle of range 1
    ];
    let cold = cold_walk_ranges(&ranges, &hot);
    assert_eq!(
        cold,
        vec![
            (base0 + HOT_BLOCK, HOT_BLOCK),
            (base0 + 4 * HOT_BLOCK, HOT_BLOCK),
            (base1, HOT_BLOCK),
            (base1 + 2 * HOT_BLOCK, HOT_BLOCK),
        ]
    );
    // Every page of every watched range is covered by either `hot` or `cold` (zero blind spots),
    // and every cold span stays inside a single input allocation.
    for &(r_base, r_len) in &ranges {
        let mut pg = r_base;
        while pg < r_base + r_len {
            let in_hot = hot.iter().any(|&b| b <= pg && pg < b + HOT_BLOCK);
            let in_cold = cold.iter().any(|&(c_base, c_len)| c_base <= pg && pg < c_base + c_len);
            assert!(in_hot ^ in_cold, "page {pg:#x} coverage mismatch: hot={in_hot}, cold={in_cold}");
            pg += 0x1_0000;
        }
    }
    for &(c_base, c_len) in &cold {
        assert!(
            c_len > 0 && ranges.iter().any(|&(r_base, r_len)| r_base <= c_base && c_base + c_len <= r_base + r_len),
            "cold span {c_base:#x}+{c_len:#x} left its allocation"
        );
    }
    assert_eq!(cold_walk_ranges(&ranges, &[]), ranges);
}

/// Cold-block write coverage test: skipping freshly-hot blocks in `ucl-watch-walk` while keeping
/// all cold blocks and near-expiry margin blocks scanned guarantees a CPU write to a cold block
/// (or a block on the verge of cooling) is promoted without clearing its OS dirty bit and is
/// captured by the next submit's `hot_runs` + `take_written` with zero stale miss.
#[test]
fn cold_block_write_is_discovered_by_walk_and_taken_by_submit_without_miss() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    unsafe {
        let alloc = VirtualAlloc(
            std::ptr::null(),
            4 * HOT_BLOCK,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(alloc, 0);
        let base0 = (alloc + HOT_BLOCK - 1) & !(HOT_BLOCK - 1);
        let (b0, b1, b2) = (base0, base0 + HOT_BLOCK, base0 + 2 * HOT_BLOCK);
        let ranges = Arc::new(vec![(base0, 3 * HOT_BLOCK)]);

        let mut buf = vec![std::ptr::null_mut::<c_void>(); 256];
        let (mut dirty, mut page) = (Vec::new(), 0x1000u32);
        // Clear any initial write-watch state on the fresh allocation.
        assert!(take_written(base0, 3 * HOT_BLOCK, &mut buf, &mut dirty, &mut page, None));
        dirty.clear();

        let keep = std::time::Duration::from_millis(1500);
        let t0 = std::time::Instant::now();
        let mut hb = HotBlocks::default();
        // Seed `known` with all three blocks at `t0`.
        let _ = hot_runs_in(&mut hb, &ranges, t0, keep, hot_gap_for(None));

        // At `t_walk = t0 + 2000ms`:
        // - `b0` was written 100ms ago -> freshly hot (skipped by walk, scanned by submit)
        // - `b1` was written 1400ms ago -> within 500ms cooling margin (scanned by walk AND submit)
        // - `b2` was last written at `t0` (2000ms ago) -> cold (expired by submit, scanned by walk)
        let t_walk = t0 + std::time::Duration::from_millis(2000);
        hb.hot.insert(b0, t0 + std::time::Duration::from_millis(1900));
        hb.hot.insert(b1, t0 + std::time::Duration::from_millis(600));
        let _ = hot_runs_in(&mut hb, &ranges, t_walk, keep, hot_gap_for(None));
        assert!(hb.hot.contains_key(&b0) && hb.hot.contains_key(&b1) && !hb.hot.contains_key(&b2));

        // CPU writes to all three blocks: freshly hot `b0`, cooling-margin `b1`, and cold `b2`.
        let (p0, p1, p2) = (b0 + 0x1000, b1 + 0x2000, b2 + 0x3000);
        (p0 as *mut u8).write_volatile(0xA1);
        (p1 as *mut u8).write_volatile(0xB2);
        (p2 as *mut u8).write_volatile(0xC3);

        // One walk pass skips only freshly-hot `b0`, scanning `b1` and cold `b2` without reset.
        let hot_fresh = fresh_hot_blocks_in(&hb, t_walk, keep).expect("keep >= 500 ms enables hot-block skip");
        assert_eq!(hot_fresh, vec![b0]);
        let cold = cold_walk_ranges(&ranges, &hot_fresh);
        assert_eq!(cold, vec![(b1, 2 * HOT_BLOCK)]);

        let mut found = Vec::new();
        let mut promoted = 0u64;
        scan_walk_ranges(&cold, 32 << 20, &mut buf, &mut found, false, |blocks| {
            promoted += promote_walk_blocks(&mut hb, blocks, t_walk);
        });
        assert_eq!(promoted, 1, "walk must promote cold block b2");
        assert!(hb.hot.contains_key(&b2), "cold block b2 must now be hot");
        assert_eq!(hb.hot.get(&b1).copied(), Some(t_walk), "cooling-margin block b1 must refresh before expiry");

        // Submit runs 150ms later (past b1's original expiry): ALL THREE writes must be taken.
        let t_submit = t_walk + std::time::Duration::from_millis(150);
        let (runs, _) = hot_runs_in(&mut hb, &ranges, t_submit, keep, hot_gap_for(None));
        for &(base, size) in &runs {
            assert!(take_written(base, size, &mut buf, &mut dirty, &mut page, None));
        }
        dirty.sort_unstable();
        assert_eq!(dirty, vec![p0, p1, p2], "every hot, cooling-margin, and cold write must be captured");

        // All write-watch bits were atomically reset by the submit look.
        dirty.clear();
        assert!(take_written(base0, 3 * HOT_BLOCK, &mut buf, &mut dirty, &mut page, None));
        assert!(dirty.is_empty());

        VirtualFree(alloc as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn walk_hot_margin_bypasses_short_keep_and_clamps_normal_keep() {
    use std::time::Duration;

    // Below 500 ms, hot-block skipping in `walk()` must be bypassed completely.
    assert_eq!(walk_hot_margin(Duration::from_millis(20)), None);
    assert_eq!(walk_hot_margin(Duration::from_millis(250)), None);
    assert_eq!(walk_hot_margin(Duration::from_millis(499)), None);

    // At >= 500 ms, margin is `(keep / 3).clamp(250ms, 500ms)`.
    assert_eq!(walk_hot_margin(Duration::from_millis(500)), Some(Duration::from_millis(250)));
    assert_eq!(walk_hot_margin(Duration::from_millis(750)), Some(Duration::from_millis(250)));
    assert_eq!(walk_hot_margin(Duration::from_millis(900)), Some(Duration::from_millis(300)));
    assert_eq!(walk_hot_margin(Duration::from_millis(1200)), Some(Duration::from_millis(400)));
    assert_eq!(walk_hot_margin(Duration::from_millis(1500)), Some(Duration::from_millis(500)));
    assert_eq!(walk_hot_margin(Duration::from_millis(3000)), Some(Duration::from_millis(500)));

    let t0 = std::time::Instant::now();
    let now = t0 + Duration::from_millis(2000);
    let base = 0x4_0000_0000usize;
    let mut hb = HotBlocks::default();
    hb.hot.insert(base, t0 + Duration::from_millis(1990)); // age 10 ms
    hb.hot.insert(base + HOT_BLOCK, t0 + Duration::from_millis(1001)); // age 999 ms
    hb.hot.insert(base + 2 * HOT_BLOCK, t0 + Duration::from_millis(1000)); // age 1000 ms (at 500 ms margin edge)
    hb.hot.insert(base + 3 * HOT_BLOCK, t0 + Duration::from_millis(900)); // age 1100 ms (in 500 ms cooling margin)

    // Short keep (< 500 ms) bypasses hot-block skipping even for a 10 ms-old block.
    assert_eq!(fresh_hot_blocks_in(&hb, now, Duration::from_millis(400)), None);
    assert_eq!(fresh_hot_blocks_in(&hb, now, Duration::from_millis(499)), None);

    // Default keep = 1500 ms -> margin 500 ms -> fresh_limit 1000 ms.
    assert_eq!(
        fresh_hot_blocks_in(&hb, now, Duration::from_millis(1500)),
        Some(vec![base, base + HOT_BLOCK]),
        "only blocks strictly younger than keep - margin (1000 ms) may be skipped by walk"
    );
}
