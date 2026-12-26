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
        let e = Entry { device: 0, va: gpu, src: gpu, in_gpu_view: true, in_view: false, paged: true, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, written_call: 0, placed: false, unmapped: false, generation: 0, known: Arc::clone(&known), target: false, dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None, committed_bytes: 0, committed_reason: CommittedReason::None, gpu_writers: Vec::new(), cpu_backed: true };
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
    let mut e = Entry { device: 0, va: src, src, in_gpu_view: true, in_view: false, paged: true, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, written_call: 0, placed: false, unmapped: false, generation: 0, known: Arc::clone(&known), target: false, dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None, committed_bytes: 0, committed_reason: CommittedReason::None, gpu_writers: Vec::new(), cpu_backed: true };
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

        // Also verify coarser runtime block-size promotion (`512 KiB = 2 * HOT_BLOCK`):
        // promoting a dirty page in a cold 512 KiB group activates every constituent 256 KiB
        // `HOT_BLOCK` without clearing OS dirty bits, and submit captures the write losslessly.
        let coarse_size = 2 * HOT_BLOCK;
        let b_coarse = (base0 + coarse_size - 1) & !(coarse_size - 1);
        assert!(b_coarse + coarse_size <= base0 + 3 * HOT_BLOCK);
        hb.hot.clear();
        let p_coarse = b_coarse + 0x1000;
        (p_coarse as *mut u8).write_volatile(0xD4);
        let mut found_coarse = Vec::new();
        scan_walk_ranges_with_block(
            &[(b_coarse, coarse_size)],
            32 << 20,
            coarse_size,
            &mut buf,
            &mut found_coarse,
            false,
            |blocks| {
                let _ = promote_walk_blocks(&mut hb, blocks, t_submit);
            },
        );
        assert!(hb.hot.contains_key(&b_coarse) && hb.hot.contains_key(&(b_coarse + HOT_BLOCK)));
        dirty.clear();
        let (coarse_runs, _) = hot_runs_in(&mut hb, &ranges, t_submit, keep, hot_gap_for(None));
        for &(base, size) in &coarse_runs {
            assert!(take_written(base, size, &mut buf, &mut dirty, &mut page, None));
        }
        assert_eq!(dirty, vec![p_coarse]);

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

#[test]
fn watch_parallel_env_eligibility_and_byte_partitioning() {
    let m = 1usize << 20;
    // Under Wine parallel GetWriteWatch is always disabled (1 thread).
    assert_eq!(watch_parallel_threads_for(None, true, true), 1);
    assert_eq!(watch_parallel_threads_for(Some("1"), true, true), 1);
    assert_eq!(watch_parallel_threads_for(Some("3"), true, true), 1);

    // Native Windows parsing.
    assert_eq!(watch_parallel_threads_for(None, false, true), DEFAULT_WATCH_THREADS);
    assert_eq!(watch_parallel_threads_for(None, false, false), 1);
    assert_eq!(watch_parallel_threads_for(Some("0"), false, true), 1);
    assert_eq!(watch_parallel_threads_for(Some("false"), false, true), 1);
    assert_eq!(watch_parallel_threads_for(Some("off"), false, true), 1);
    assert_eq!(watch_parallel_threads_for(Some("1"), false, false), DEFAULT_WATCH_THREADS);
    assert_eq!(watch_parallel_threads_for(Some("true"), false, false), DEFAULT_WATCH_THREADS);
    assert_eq!(watch_parallel_threads_for(Some("2"), false, false), 2);
    assert_eq!(watch_parallel_threads_for(Some("3"), false, false), 3);
    assert_eq!(watch_parallel_threads_for(Some("4"), false, false), 4);
    assert_eq!(watch_parallel_threads_for(Some("16"), false, false), MAX_WATCH_THREADS);

    // Eligibility guards: (>= 4 runs & >= 64 MiB) OR (>= 16 runs & >= 16 MiB), >= 2 distinct OS
    // allocations, strictly disjoint sorted spans, >= 2 threads.
    let allocs_multi = [(100 * m, 64 * m), (200 * m, 64 * m), (300 * m, 64 * m), (400 * m, 64 * m)];
    let ok_runs = [(100 * m, 16 * m), (200 * m, 16 * m), (300 * m, 16 * m), (400 * m, 16 * m)];
    let ok_groups = group_runs_by_alloc(&ok_runs, &allocs_multi);
    assert_eq!(ok_groups, vec![0..1, 1..2, 2..3, 3..4]);
    assert!(should_parallelize_runs(&ok_runs, &ok_groups, 64 * m, 3));
    assert!(!should_parallelize_runs(&ok_runs, &ok_groups, 64 * m, 1));
    assert!(!should_parallelize_runs(&ok_runs[..3], &ok_groups[..3], 64 * m, 3));
    assert!(!should_parallelize_runs(&ok_runs, &ok_groups, 63 * m, 3));
    let sixteen_runs: Vec<(usize, usize)> = (0..4)
        .flat_map(|a| (0..4).map(move |k| ((100 + a * 100) * m + k * 2 * m, m)))
        .collect();
    let sixteen_groups = group_runs_by_alloc(&sixteen_runs, &allocs_multi);
    assert_eq!(sixteen_groups, vec![0..4, 4..8, 8..12, 12..16]);
    assert!(should_parallelize_runs(&sixteen_runs, &sixteen_groups, 16 * m, 3));
    assert!(!should_parallelize_runs(&sixteen_runs, &sixteen_groups, 15 * m, 3));
    // Single OS allocation (all 4 runs in 1 VirtualAlloc) MUST stay sequential (avoids per-VAD lock contention!).
    let single_alloc = [(100 * m, 512 * m)];
    let single_groups = group_runs_by_alloc(&ok_runs, &single_alloc);
    assert_eq!(single_groups, vec![0..4]);
    assert!(!should_parallelize_runs(&ok_runs, &single_groups, 64 * m, 3));
    // Empty alloc_regions -> unknown boundaries -> stay sequential.
    assert!(group_runs_by_alloc(&ok_runs, &[]).is_empty());
    let overlapping = [(100 * m, 20 * m), (110 * m, 20 * m), (200 * m, 20 * m), (300 * m, 20 * m)];
    assert!(!should_parallelize_runs(&overlapping, &ok_groups, 80 * m, 3));

    // Per-allocation LPT packing: never splits an OS allocation, puts heaviest allocation on
    // bucket 0 (caller thread), balances remaining allocations across workers.
    let uneven_allocs = [
        (100 * m, 400 * m), // A: 300M (runs 0..2)
        (600 * m, 200 * m), // B: 150M (runs 2..4)
        (900 * m, 200 * m), // C: 100M (run 4..5)
        (1200 * m, 200 * m), // D: 50M (run 5..6)
    ];
    let uneven_runs = [
        (100 * m, 150 * m),
        (260 * m, 150 * m),
        (600 * m, 75 * m),
        (690 * m, 75 * m),
        (900 * m, 100 * m),
        (1200 * m, 50 * m),
    ];
    let uneven_groups = group_runs_by_alloc(&uneven_runs, &uneven_allocs);
    assert_eq!(uneven_groups, vec![0..2, 2..4, 4..5, 5..6]);
    let mut buckets: [Vec<std::ops::Range<usize>>; MAX_WATCH_THREADS] = std::array::from_fn(|_| Vec::new());
    let used = assign_alloc_groups_lpt(&uneven_runs, &uneven_groups, 3, &mut buckets);
    assert_eq!(used, 3);
    assert_eq!(buckets[0], vec![0..2]); // 300M on caller
    assert_eq!(buckets[1], vec![2..4]); // 150M on worker 0
    assert_eq!(buckets[2], vec![4..5, 5..6]); // 100M + 50M = 150M on worker 1

    // Tiny secondary allocation (< MIN_WORKER_OFFLOAD_BYTES = 8 MiB) declines parallel dispatch.
    let tiny_secondary = [(100 * m, 100 * m), (600 * m, 4 * m)];
    let tiny_groups = group_runs_by_alloc(&tiny_secondary, &uneven_allocs);
    assert_eq!(assign_alloc_groups_lpt(&tiny_secondary, &tiny_groups, 3, &mut buckets), 0);
}

#[test]
fn watch_lpt_rejects_bad_partitions_before_any_page_reset() {
    // All nonempty groups are large enough for parallel execution. No OS calls.
    let m = 1usize << 20;
    let runs = [(16 * m, 16 * m), (32 * m, 16 * m), (48 * m, 16 * m), (64 * m, 16 * m)];
    let groups = [0..2, 2..4];
    let mut buckets: [Vec<std::ops::Range<usize>>; MAX_WATCH_THREADS] = std::array::from_fn(|_| Vec::new());
    assert_eq!(assign_alloc_groups_lpt(&runs, &groups, 3, &mut buckets), 2);
    assert_eq!(buckets[0], vec![0..2]);
    assert_eq!(buckets[1], vec![2..4]);

    let mut reject = |r: &[(usize, usize)], g: &[std::ops::Range<usize>]| {
        // A rejected plan must never leave a previous assignment for a worker.
        for bucket in &mut buckets {
            bucket.push(0..1);
        }
        assert_eq!(assign_alloc_groups_lpt(r, g, 3, &mut buckets), 0);
        assert!(buckets.iter().all(Vec::is_empty));
    };
    reject(&runs, &[0..2, 1..3]); // duplicate index 1 and missing 3, lengths still sum to 4
    reject(&runs, &[0..1, 2..4, 3..4]); // hole and duplicate tail
    reject(&runs, &[2..4, 0..2]); // out of order
    reject(&runs, &[0..2, 2..3]); // missing tail
    reject(&runs, &[0..2, 2..2, 2..4]);
    reject(&runs, &[0..2, 2..5]);

    let mut bad = runs;
    bad[1].0 -= 1; // overlapping bytes inside one group
    reject(&bad, &groups);
    bad = runs;
    bad[2].0 -= 1; // overlapping groups
    reject(&bad, &groups);
    bad = runs;
    bad[1].1 -= 4;
    bad[2].0 -= 2; // no overlapping bytes, but one 4 KiB page shared between workers
    reject(&bad, &groups);
    bad = runs;
    bad[1].1 = 0;
    reject(&bad, &groups);
    bad = runs;
    bad[3] = (usize::MAX - 4095, 4096);
    reject(&bad, &groups);

    // Non-page-aligned endpoints are legal when the next group starts on a new page.
    let mut valid = runs;
    valid[1].1 -= 4;
    valid[2].0 += 2;
    valid[2].1 -= 2;
    assert_eq!(assign_alloc_groups_lpt(&valid, &groups, 3, &mut buckets), 2);
    let mut assigned = buckets.iter().flatten().cloned().collect::<Vec<_>>();
    assigned.sort_by_key(|r| r.start);
    assert_eq!(assigned.as_slice(), &groups[..]);
}

#[test]
fn walk_step_and_idle_pacing_avoid_blind_windows() {
    use std::time::Duration;
    assert_eq!(WALK_STEP, 8 << 20);
    assert_eq!(WALK_ACTIVE_PAUSE, Duration::from_millis(50));
    assert_eq!(WALK_IDLE_THRESHOLD_US, 5_000_000);
    assert_eq!(WALK_IDLE_POLL_INTERVAL, Duration::from_millis(50));
    assert_eq!(WATCH_BUF_LEN, 65536);

    // Before first submit (`last_submit == 0`), walk always runs.
    assert!(walk_should_run(0, 1_000_000, Duration::from_millis(0)));
    // Active submissions (`<= 5 s` since last submit, including low-FPS 550 ms frame spikes)
    // always run on every active tick.
    assert!(walk_should_run(1_000_000, 1_550_000, Duration::from_millis(20)));
    assert!(walk_should_run(1_000_000, 6_000_000, Duration::from_millis(20)));
    // Genuinely idle (`> 5 s` since last submit) skips intermediate ticks to avoid VM-lock
    // contention...
    assert!(!walk_should_run(1_000_000, 6_100_000, Duration::from_millis(20)));
    assert!(!walk_should_run(1_000_000, 6_100_000, Duration::from_millis(49)));
    // ...yet still polls once `WALK_IDLE_POLL_INTERVAL` (50 ms) elapses so cold writes during
    // long idle pauses never sit in a wide blind window.
    assert!(walk_should_run(1_000_000, 6_100_000, Duration::from_millis(50)));

    // Reusable scratch helpers produce identical results to allocating helpers without dropping blocks.
    let base = 0x5_0000_0000usize;
    let ranges = vec![(base, 5 * HOT_BLOCK)];
    let t0 = std::time::Instant::now();
    let now = t0 + Duration::from_millis(1200);
    let mut hb = HotBlocks::default();
    hb.hot.insert(base + HOT_BLOCK, t0 + Duration::from_millis(1100)); // fresh
    hb.hot.insert(base + 3 * HOT_BLOCK, t0 + Duration::from_millis(100)); // cooling margin

    let mut hot_scratch = vec![0xDEADusize; 4];
    let mut cold_scratch = vec![(0xBEEFusize, 1)];
    assert!(fresh_hot_blocks_into_in(&hb, now, Duration::from_millis(1500), &mut hot_scratch));
    assert_eq!(hot_scratch, vec![base + HOT_BLOCK]);
    cold_walk_ranges_into(&ranges, &hot_scratch, &mut cold_scratch);
    assert_eq!(cold_scratch, cold_walk_ranges(&ranges, &hot_scratch));
    assert_eq!(cold_scratch, vec![(base, HOT_BLOCK), (base + 2 * HOT_BLOCK, 3 * HOT_BLOCK)]);
}

/// Live Windows 11 test proving parallel `WatchPool` `GetWriteWatch` over real disjoint
/// `VirtualAlloc(MEM_WRITE_WATCH)` allocations achieves 100% lossless exact-set parity with
/// sequential `take_runs_sequential` AND recovers cleanly via `scan_coalesced_or_fallback` when
/// any worker receives an invalid bridged span.
#[test]
fn live_windows_parallel_take_hot_exact_parity_and_fallback() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const MB: usize = 1 << 20;
    const PAGE: usize = 0x1000;
    const ALLOC_COUNT: usize = 6;
    const ALLOC_SIZE: usize = 16 * MB; // 6 * 16 MiB = 96 MiB (>= 64 MiB parallel threshold)

    unsafe {
        let mut allocs: Vec<(usize, usize)> = Vec::with_capacity(ALLOC_COUNT);
        for _ in 0..ALLOC_COUNT {
            let p = VirtualAlloc(
                std::ptr::null(),
                ALLOC_SIZE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            assert_ne!(p, 0, "VirtualAlloc(MEM_WRITE_WATCH) failed");
            allocs.push((p, ALLOC_SIZE));
        }
        allocs.sort_unstable();

        // Split each 16 MiB allocation into 2 disjoint 8 MiB runs -> 12 runs, 96 MiB total.
        let mut runs: Vec<(usize, usize)> = Vec::with_capacity(ALLOC_COUNT * 2);
        for &(base, size) in &allocs {
            runs.push((base, size / 2));
            runs.push((base + size / 2, size / 2));
        }
        let alloc_groups = group_runs_by_alloc(&runs, &allocs);
        assert_eq!(alloc_groups.len(), ALLOC_COUNT);
        assert!(should_parallelize_runs(&runs, &alloc_groups, ALLOC_COUNT * ALLOC_SIZE, 3));

        let mut buf = vec![std::ptr::null_mut::<c_void>(); WATCH_BUF_LEN];
        let mut page = PAGE as u32;
        let mut dirty = Vec::new();
        // Reset initial commit write-watch bits.
        take_runs_sequential(&runs, &runs, &mut buf, &mut dirty, &mut page, None);
        dirty.clear();

        // Build deterministic dirty page pattern across every single run (edges, middle, and bursts).
        let mut expected_pages = Vec::new();
        for (idx, &(r_base, r_size)) in runs.iter().enumerate() {
            let last_page = r_base + r_size - PAGE;
            expected_pages.push(r_base);
            expected_pages.push(r_base + ((idx + 1) * 7) * PAGE);
            expected_pages.push(r_base + r_size / 2);
            for k in 0..16 {
                expected_pages.push(r_base + (256 + k) * PAGE);
            }
            expected_pages.push(last_page);
        }
        expected_pages.sort_unstable();
        expected_pages.dedup();

        let write_pattern = |val: u8| {
            for &p in &expected_pages {
                (p as *mut u8).write_volatile(val);
            }
        };

        // 1. Sequential pass captures the exact ground-truth set and resets all bits.
        write_pattern(0x11);
        let mut seq_dirty = Vec::new();
        let mut seq_m = WatchMeasurement::default();
        take_runs_sequential(&runs, &runs, &mut buf, &mut seq_dirty, &mut page, Some(&mut seq_m));
        seq_dirty.sort_unstable();
        seq_dirty.dedup();
        assert_eq!(seq_dirty, expected_pages);
        assert_eq!(seq_m.calls, runs.len() as u64);

        // 2. Parallel pass (3 threads: caller + 2 persistent workers) captures the EXACT same set!
        let pool = WatchPool::new(2).expect("WatchPool::new(2)");
        for iter in 0..3u8 {
            write_pattern(0x20 + iter);
            let mut par_dirty = Vec::new();
            let mut par_m = WatchMeasurement::default();
            let ran_par = pool.execute(
                &runs,
                &alloc_groups,
                &runs,
                &mut buf,
                &mut par_dirty,
                &mut page,
                Some(&mut par_m),
                3,
            );
            assert!(ran_par, "expected parallel execution on 12 runs / 96 MiB");
            assert_eq!(par_m.calls, runs.len() as u64);
            par_dirty.sort_unstable();
            par_dirty.dedup();
            assert_eq!(
                par_dirty, seq_dirty,
                "parallel take_hot must match sequential dirty page set 100% losslessly (iter {iter})"
            );

            // Confirm atomic WRITE_WATCH_FLAG_RESET left zero dirty pages behind.
            dirty.clear();
            take_runs_sequential(&runs, &runs, &mut buf, &mut dirty, &mut page, None);
            assert!(dirty.is_empty(), "parallel pass must atomically reset all reported pages");
        }

        // 3. Fallback test inside parallel workers: pair `plain` (non-write-watch) with the
        //    nearest `allocs[chosen]` in address order so `[bad_lo, bad_hi)` is guaranteed
        //    strictly disjoint from all other 5 allocations (10 valid runs) under any ASLR layout,
        //    fails `GetWriteWatch` on the worker, and recovers both `sub0` and `sub1` via fallback!
        let plain = VirtualAlloc(std::ptr::null(), 64 * 1024, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(plain, 0);
        let pos = allocs.partition_point(|&(b, _)| b < plain);
        let chosen = if pos == 0 { 0 } else { pos - 1 };
        let (a_bad_base, a_bad_size) = allocs[chosen];
        let sub0 = (a_bad_base, 4 * MB);
        let sub1 = (a_bad_base + 8 * MB, 4 * MB);
        let bad_lo = a_bad_base.min(plain);
        let bad_hi = (a_bad_base + a_bad_size).max(plain + 64 * 1024);

        let mut fb_runs: Vec<(usize, usize)> = runs
            .iter()
            .copied()
            .filter(|&(b, s)| b + s <= bad_lo || b >= bad_hi)
            .collect();
        assert_eq!(fb_runs.len(), (ALLOC_COUNT - 1) * 2, "nearest-alloc pairing must keep all other runs disjoint");
        let mut fb_ranges = fb_runs.clone();
        fb_ranges.push(sub0);
        fb_ranges.push(sub1);
        fb_ranges.sort_unstable();
        fb_runs.push((bad_lo, bad_hi - bad_lo));
        fb_runs.sort_unstable();

        // Dirty 1 page in every surviving valid run PLUS both sides (`sub0`, `sub1`) of the
        // bridged invalid run.
        let mut fb_expected = Vec::new();
        for &(b, s) in &fb_ranges {
            let p = b + 2 * PAGE;
            assert!(p < b + s);
            (p as *mut u8).write_volatile(0x7E);
            fb_expected.push(p);
        }
        fb_expected.sort_unstable();

        let fb_groups = group_runs_by_alloc(&fb_runs, &allocs);
        let mut fb_dirty = Vec::new();
        let mut fb_m = WatchMeasurement::default();
        let ran_fb_par = pool.execute(
            &fb_runs,
            &fb_groups,
            &fb_ranges,
            &mut buf,
            &mut fb_dirty,
            &mut page,
            Some(&mut fb_m),
            3,
        );
        assert!(ran_fb_par);
        assert!(
            fb_m.calls >= fb_runs.len() as u64 + 2,
            "expected failed bridged call + 2 fallback sub-range calls, got {}",
            fb_m.calls
        );
        fb_dirty.sort_unstable();
        fb_dirty.dedup();
        assert_eq!(
            fb_dirty, fb_expected,
            "parallel worker fallback must capture every dirty page on both sides of invalid bridged span"
        );

        drop(pool);
        VirtualFree(plain as *mut c_void, 0, MEM_RELEASE);
        for (p, _) in allocs {
            VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

#[test]
fn uncovered_cold_spans_and_warm_seed_helpers() {
    const M: usize = 1 << 20;
    assert!(uncovered_cold_spans(100 * M, 102 * M, &[(100 * M, 4 * M)]).is_empty());
    assert_eq!(uncovered_cold_spans(100 * M, 102 * M, &[]), vec![(100 * M, 102 * M)]);
    assert_eq!(
        uncovered_cold_spans(100 * M, 110 * M, &[(102 * M, 2 * M), (106 * M, 2 * M)]),
        vec![(100 * M, 102 * M), (104 * M, 106 * M), (108 * M, 110 * M)]
    );
    let mut warm_hb = HotBlocks::default();
    let warm_now = std::time::Instant::now();
    seed_hot_range_in_at(&mut warm_hb, 0x2000_0000, HOT_BLOCK, warm_now, 42);
    assert!(warm_hb.hot.contains_key(&0x2000_0000));
    let keep = std::time::Duration::from_millis(1500);
    let mut out = Vec::new();
    // Seeded cold block starts in Tier 1 (`write_frames = 0`): expires strictly at `keep` even if frame == 42.
    assert!(fresh_hot_blocks_into_in_framed(
        &warm_hb,
        warm_now + std::time::Duration::from_millis(1600),
        42,
        keep,
        16,
        std::time::Duration::from_millis(10_000),
        &mut out,
    ));
    assert!(out.is_empty());

    // Live 16-range parallel `take_call_ranges` exact parity check across 4 VirtualAlloc regions.
    unsafe {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGE: usize = 0x1000;
        let mut allocs = Vec::new();
        for _ in 0..4 {
            let p = VirtualAlloc(
                std::ptr::null(),
                8 * M,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            assert_ne!(p, 0);
            allocs.push((p, 8 * M));
        }
        allocs.sort_unstable();
        let mut ranges_16 = Vec::with_capacity(16);
        let mut expected = Vec::new();
        let mut buf = vec![std::ptr::null_mut::<c_void>(); WATCH_BUF_LEN];
        let mut page = PAGE as u32;
        let mut dirty = Vec::new();
        for &(base, sz) in &allocs {
            take_runs_sequential(&[(base, sz)], &allocs, &mut buf, &mut dirty, &mut page, None);
            dirty.clear();
            for sub in 0..4 {
                let s = base + sub * (2 * M);
                ranges_16.push((s, 2 * M));
                let target = s + 3 * PAGE;
                (target as *mut u8).write_volatile(0x3C);
                expected.push(target);
            }
        }
        expected.sort_unstable();
        let groups_16 = group_runs_by_alloc(&ranges_16, &allocs);
        assert!(should_parallelize_runs(&ranges_16, &groups_16, 32 * M, 3));
        let pool = WatchPool::new(2).unwrap();
        let mut got = Vec::new();
        assert!(pool.execute(&ranges_16, &groups_16, &ranges_16, &mut buf, &mut got, &mut page, None, 3));
        got.sort_unstable();
        got.dedup();
        assert_eq!(got, expected);
        for (base, _) in allocs {
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

/// Live Windows 11 microbenchmark comparing sequential (1T) vs parallel (2T, 3T, 4T) `take_hot`
/// over real `VirtualAlloc(MEM_WRITE_WATCH)` allocations (both multi-allocation and single-alloc).
#[test]
#[ignore = "manual Windows 11 parallel vs sequential take_hot benchmark"]
fn benchmark_parallel_vs_sequential_take_hot() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const MB: usize = 1 << 20;
    const PAGE: usize = 0x1000;

    fn median_us(mut v: Vec<u64>) -> f64 {
        v.sort_unstable();
        v[v.len() / 2] as f64 / 1000.0
    }
    fn mean_us(v: &[u64]) -> f64 {
        (v.iter().sum::<u64>() as f64 / v.len().max(1) as f64) / 1000.0
    }

    unsafe fn bench_scenario(
        label: &str,
        alloc_specs: &[(usize, usize, usize)], // (alloc_size, runs_per_alloc, run_size)
        dirty_pages_total: usize,
    ) {
        let mut alloc_with_spec = Vec::with_capacity(alloc_specs.len());
        for &(sz, rpa, rsz) in alloc_specs {
            let p = VirtualAlloc(
                std::ptr::null(),
                sz,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            assert_ne!(p, 0, "VirtualAlloc failed for {label}");
            // Touch 1 byte per 4 KiB page once so pages are physically faulted into working set
            // (matches live committed title memory rather than demand-zero PTEs).
            let mut off = 0;
            while off < sz {
                ((p + off) as *mut u8).write_volatile(1);
                off += PAGE;
            }
            alloc_with_spec.push((p, sz, rpa, rsz));
        }
        alloc_with_spec.sort_unstable_by_key(|&(p, _, _, _)| p);
        let allocs: Vec<(usize, usize)> = alloc_with_spec.iter().map(|&(p, sz, _, _)| (p, sz)).collect();

        // Build disjoint hot runs separated by > 8 MiB gaps inside each allocation.
        let mut runs = Vec::new();
        for &(base, sz, runs_per_alloc, run_size) in &alloc_with_spec {
            let stride = sz / runs_per_alloc;
            assert!(run_size <= stride);
            for k in 0..runs_per_alloc {
                runs.push((base + k * stride, run_size));
            }
        }
        runs.sort_unstable();
        let alloc_groups = group_runs_by_alloc(&runs, &allocs);
        let covered_mb: usize = runs.iter().map(|r| r.1).sum::<usize>() >> 20;

        // Deterministic dirty page list spread evenly across runs.
        let mut dirty_targets = Vec::with_capacity(dirty_pages_total);
        if dirty_pages_total > 0 {
            let per_run = (dirty_pages_total / runs.len()).max(1);
            for &(base, sz) in &runs {
                let max_pages = sz / PAGE;
                let step = (max_pages / per_run).max(1);
                for k in 0..per_run {
                    if dirty_targets.len() >= dirty_pages_total {
                        break;
                    }
                    dirty_targets.push(base + (k * step) * PAGE);
                }
            }
        }

        let mut buf = vec![std::ptr::null_mut::<c_void>(); WATCH_BUF_LEN];
        let mut dirty = Vec::with_capacity(dirty_targets.len() + 64);
        let mut page = PAGE as u32;
        let pool2 = WatchPool::new(1).unwrap();
        let pool3 = WatchPool::new(2).unwrap();
        let pool4 = WatchPool::new(3).unwrap();

        // Clear initial faulting dirty bits.
        for &(base, sz) in &allocs {
            take_written(base, sz, &mut buf, &mut dirty, &mut page, None);
            dirty.clear();
        }

        const WARMUP: usize = 6;
        const TRIALS: usize = 30;
        let mut samples: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::with_capacity(TRIALS));

        for trial in 0..(WARMUP + TRIALS) {
            // Rotate execution order every trial to eliminate order/thermal bias.
            let modes = [0usize, 1, 2, 3];
            for k in 0..4 {
                let mode = modes[(trial + k) % 4];
                for &p in &dirty_targets {
                    (p as *mut u8).write_volatile((trial as u8).wrapping_add(k as u8));
                }
                dirty.clear();
                let t0 = std::time::Instant::now();
                let ran_par = match mode {
                    0 => {
                        take_runs_sequential(&runs, &runs, &mut buf, &mut dirty, &mut page, None);
                        false
                    }
                    1 => pool2.execute(&runs, &alloc_groups, &runs, &mut buf, &mut dirty, &mut page, None, 2),
                    2 => pool3.execute(&runs, &alloc_groups, &runs, &mut buf, &mut dirty, &mut page, None, 3),
                    3 => pool4.execute(&runs, &alloc_groups, &runs, &mut buf, &mut dirty, &mut page, None, 4),
                    _ => unreachable!(),
                };
                if mode > 0 && !ran_par {
                    take_runs_sequential(&runs, &runs, &mut buf, &mut dirty, &mut page, None);
                }
                let elapsed_ns = t0.elapsed().as_nanos() as u64;
                assert_eq!(
                    dirty.len(),
                    dirty_targets.len(),
                    "{label} mode={mode} dirty count mismatch"
                );
                if trial >= WARMUP {
                    samples[mode].push(elapsed_ns);
                }
            }
        }

        let seq_med = median_us(samples[0].clone());
        let p2_med = median_us(samples[1].clone());
        let p3_med = median_us(samples[2].clone());
        let p4_med = median_us(samples[3].clone());
        println!(
            "[{label}] allocs={} groups={} runs={} covered={} MiB dirty_pages={}",
            allocs.len(),
            alloc_groups.len(),
            runs.len(),
            covered_mb,
            dirty_targets.len()
        );
        println!(
            "  1T(seq): med={:.3} ms (mean={:.3} ms) | 2T: med={:.3} ms ({:+.1}%) | 3T: med={:.3} ms ({:+.1}%) | 4T: med={:.3} ms ({:+.1}%)",
            seq_med / 1000.0,
            mean_us(&samples[0]) / 1000.0,
            p2_med / 1000.0,
            (1.0 - p2_med / seq_med) * 100.0,
            p3_med / 1000.0,
            (1.0 - p3_med / seq_med) * 100.0,
            p4_med / 1000.0,
            (1.0 - p4_med / seq_med) * 100.0,
        );

        drop(pool4);
        drop(pool3);
        drop(pool2);
        for (p, _) in allocs {
            VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
        }
    }

    unsafe {
        // Multi-allocation realistic hot-block distribution (~600 MiB covered in 60 runs across 6 OS allocations).
        let six_allocs = [(160 * MB, 10, 10 * MB); 6];
        bench_scenario("multi-6alloc-clean", &six_allocs, 0);
        bench_scenario("multi-6alloc-256dirty", &six_allocs, 256);
        bench_scenario("multi-6alloc-4096dirty", &six_allocs, 4096);

        // 3 disjoint OS allocations (matching UMA + 2 graphics reservations, 576 MiB hot in 48 runs).
        let three_allocs = [(320 * MB, 16, 12 * MB); 3];
        bench_scenario("multi-3alloc-256dirty", &three_allocs, 256);
        bench_scenario("multi-3alloc-4096dirty", &three_allocs, 4096);

        // Uneven 4-allocation realistic layout (300 MiB + 150 MiB + 100 MiB + 50 MiB = 600 MiB hot).
        let uneven_4allocs = [
            (450 * MB, 30, 10 * MB), // 300 MiB hot
            (240 * MB, 15, 10 * MB), // 150 MiB hot
            (160 * MB, 10, 10 * MB), // 100 MiB hot
            (80 * MB, 5, 10 * MB),   // 50 MiB hot
        ];
        bench_scenario("uneven-4alloc-256dirty", &uneven_4allocs, 256);
        bench_scenario("uneven-4alloc-4096dirty", &uneven_4allocs, 4096);

        // Single large OS allocation (600 MiB hot in 60 runs inside 1 VAD): LPT declines parallel
        // dispatch and falls back cleanly to sequential with ~0% regression!
        let one_alloc = [(960 * MB, 60, 10 * MB)];
        bench_scenario("single-1alloc-256dirty", &one_alloc, 256);
        bench_scenario("single-1alloc-4096dirty", &one_alloc, 4096);
    }
}

#[test]
fn cold_consumer_runs_clips_to_alloc_ranges_and_subtracts_scanned() {
    const M: usize = 1 << 20;
    const PAGE: usize = 0x1000;
    // Two disjoint watched VirtualAlloc ranges (100..104 MiB and 104..108 MiB) must stay split.
    let ranges = vec![(100 * M, 4 * M), (104 * M, 4 * M)];
    // One already-hot scanned run covering 101..102 MiB.
    let scanned = vec![(101 * M, 1 * M)];
    // Consumer reads: unaligned copy crossing range boundary + overlapping root CBV + out-of-range addr.
    let reads = vec![
        (100 * M + 0x200, 5 * M),      // spans 100..105 MiB + 1 page
        (101 * M + 0x100, 64 * 1024),  // already covered by `scanned`
        (200 * M, 4096),               // outside watched ranges
    ];
    let cold = cold_consumer_runs(&reads, &ranges, &scanned);
    assert_eq!(
        cold,
        vec![
            (100 * M, 1 * M),             // 100..101 MiB (before scanned)
            (102 * M, 2 * M),             // 102..104 MiB (clipped to first alloc)
            (104 * M, 1 * M + PAGE),      // 104..105 MiB + 1 page (clipped to second alloc)
        ]
    );
    // Already-covered consumer read emits zero cold runs.
    assert!(cold_consumer_runs(&[(101 * M + 0x100, 0x2000)], &ranges, &scanned).is_empty());

    // `any_range_cold_in_at` must detect both absent and expired Tier-1 blocks so `UCL_LOOK_SKIP=1`
    // still forces a look at submit time.
    let mut hb = HotBlocks::default();
    let t0 = std::time::Instant::now();
    let keep = std::time::Duration::from_millis(1500);
    let max_keep = std::time::Duration::from_millis(10_000);
    seed_hot_range_in_at(&mut hb, 100 * M, HOT_BLOCK, t0, 1);
    assert!(!any_range_cold_in_at(&hb, &[(100 * M, 4096)], t0 + std::time::Duration::from_millis(500), 1, keep, 16, max_keep));
    assert!(any_range_cold_in_at(&hb, &[(100 * M, 4096)], t0 + std::time::Duration::from_millis(2300), 1, keep, 16, max_keep));
    assert!(any_range_cold_in_at(&hb, &[(101 * M, 4096)], t0 + std::time::Duration::from_millis(500), 1, keep, 16, max_keep));
}

/// Deterministic regression test for cooled-block `UCL_WATCH_HOT=1` staleness (#2623/#2629/#2630):
/// with an expired `HotBlocks` clock and NO background `ucl-watch-walk`, the very first submit-time
/// cold-consumer scan across CopyBufferRegion, ExecuteIndirect arg buffer, and root CBV/SRV spans
/// catches 100% of partial CPU writes on persistent memory, leaves clean pages unreported (never
/// clobbering unobserved GPU writes), and never pollutes `HOT` with clean static consumer buffers.
#[test]
fn cold_consumer_scan_catches_expired_pages_without_walk_and_leaves_clean_blocks_cold() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const PAGE: usize = 0x1000;
    const SIZE: usize = 5 * HOT_BLOCK; // 5 x 256 KiB so 4 aligned 256 KiB HOT_BLOCKs fit inside
    unsafe {
        let raw_base = VirtualAlloc(
            std::ptr::null(),
            SIZE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(raw_base, 0, "MEM_WRITE_WATCH VirtualAlloc failed");
        let base = (raw_base + HOT_BLOCK - 1) & !(HOT_BLOCK - 1);

        let ranges = vec![(raw_base, SIZE)];
        let mut buf = vec![std::ptr::null_mut::<c_void>(); WATCH_BUF_LEN];
        let mut page = PAGE as u32;
        let mut dirty = Vec::new();
        // Initial reset so only post-idle writes are dirty.
        take_runs_sequential(&ranges, &ranges, &mut buf, &mut dirty, &mut page, None);
        dirty.clear();

        // Simulate expired Tier-1 hot blocks (e.g. after a 2300 ms idle or slow Frame-0 PSO build)
        // with NO background `ucl-watch-walk` running.
        let t0 = std::time::Instant::now();
        let t_expired = t0 + std::time::Duration::from_millis(2300);
        let keep = std::time::Duration::from_millis(1500);
        let max_keep = std::time::Duration::from_millis(10_000);
        let mut hb = HotBlocks::default();
        let ranges_arc = Arc::new(ranges.clone());
        let _ = hot_runs_in_allocs_framed(&mut hb, &ranges_arc, &ranges, t0, 1, keep, 16, max_keep, 0);
        // After 2300 ms idle, hot_runs is empty (all blocks cooled out of HOT).
        let (hot_runs, hot_now) =
            hot_runs_in_allocs_framed(&mut hb, &ranges_arc, &ranges, t_expired, 1, keep, 16, max_keep, 0);
        assert!(hot_runs.is_empty(), "all blocks must be cooled after 2300 ms idle");
        assert_eq!(hot_now, 0);

        // Partial CPU writes on persistent pointers (NO Unmap!):
        // - block 0 (CopyBufferRegion source): write page +0 and page +16
        // - block 1 (ExecuteIndirect args): write page +2
        // - block 2 (Root CBV/SRV): write page +5
        // - block 3 (clean static consumer buffer): NO CPU write (simulates GPU-only or static VB)
        let copy_src = base;
        let indirect_arg = base + HOT_BLOCK + 2 * PAGE;
        let root_srv = base + 2 * HOT_BLOCK + 5 * PAGE;
        let clean_vb = base + 3 * HOT_BLOCK;
        (copy_src as *mut u8).write_volatile(0xA1);
        ((copy_src + 16 * PAGE) as *mut u8).write_volatile(0xA2);
        (indirect_arg as *mut u8).write_volatile(0xB1);
        (root_srv as *mut u8).write_volatile(0xC1);

        let consumer_reads = vec![
            (copy_src, HOT_BLOCK),
            (indirect_arg, 16),
            (root_srv, 4096),
            (clean_vb, HOT_BLOCK),
        ];
        assert!(any_range_cold_in_at(&hb, &consumer_reads, t_expired, 1, keep, 16, max_keep));

        // First post-idle submit scan: take_hot saw `hot_runs = []`, then cold_consumer_runs scans
        // strictly the uncovered consumer ranges.
        let mut scanned = hot_runs;
        let cold_runs = cold_consumer_runs(&consumer_reads, &ranges, &scanned);
        assert!(!cold_runs.is_empty());
        take_runs_sequential(&cold_runs, &ranges, &mut buf, &mut dirty, &mut page, None);
        dirty.sort_unstable();
        dirty.dedup();
        assert_eq!(
            dirty,
            vec![copy_src, copy_src + 16 * PAGE, indirect_arg, root_srv],
            "first submit must catch 100% of partial writes and report zero clean/unwritten pages"
        );

        // Only dirty blocks re-enter HOT; clean block 3 stays cold (no HOT pollution).
        keep_hot_in_at(&mut hb, &dirty, t_expired, 2);
        assert!(hb.hot.contains_key(&(base)));
        assert!(hb.hot.contains_key(&(base + HOT_BLOCK)));
        assert!(hb.hot.contains_key(&(base + 2 * HOT_BLOCK)));
        assert!(!hb.hot.contains_key(&clean_vb), "clean static consumer must not pollute HOT");

        // Merging scanned runs makes the subsequent `uncovered_cold_spans` check report zero gaps.
        merge_scanned_runs(&mut scanned, &cold_runs);
        assert!(cold_consumer_runs(&consumer_reads, &ranges, &scanned).is_empty());

        VirtualFree(raw_base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn dirty_regions_diagnostic_is_gated_behind_deep_stats() {
    assert!(!should_note_dirty_regions(false));
    assert!(should_note_dirty_regions(true));
}

#[test]
fn cold_consumer_reads_parallel_plan_gates_on_alloc_groups_and_matches_sequential_dirty_pages() {
    const MB: usize = 1 << 20;
    const PAGE: usize = 0x1000;
    const ALLOC_COUNT: usize = 4;
    const ALLOC_SIZE: usize = 16 * MB;

    // 1. Decision gating: threads < 2, single alloc group, or below byte threshold stay sequential.
    let small_runs = [(0x1000_0000, 4 * MB), (0x2000_0000, 4 * MB)];
    let small_allocs = [(0x1000_0000, 16 * MB), (0x2000_0000, 16 * MB)];
    assert!(should_parallelize_cold_consumer_runs(&small_runs, &small_allocs, 1).is_none());
    assert!(should_parallelize_cold_consumer_runs(&small_runs, &small_allocs, 3).is_none());

    let single_alloc_runs = [
        (0x1000_0000, 16 * MB),
        (0x1100_0000, 16 * MB),
        (0x1200_0000, 16 * MB),
        (0x1300_0000, 16 * MB),
    ];
    assert!(should_parallelize_cold_consumer_runs(&single_alloc_runs, &[(0x1000_0000, 64 * MB)], 3).is_none());

    let multi_alloc_runs = [
        (0x1000_0000, 16 * MB),
        (0x2000_0000, 16 * MB),
        (0x3000_0000, 16 * MB),
        (0x4000_0000, 16 * MB),
    ];
    let multi_allocs = [
        (0x1000_0000, 16 * MB),
        (0x2000_0000, 16 * MB),
        (0x3000_0000, 16 * MB),
        (0x4000_0000, 16 * MB),
    ];
    let (groups, total) = should_parallelize_cold_consumer_runs(&multi_alloc_runs, &multi_allocs, 3)
        .expect("4 x 16 MiB across 4 allocs must parallelize");
    assert_eq!(total, 64 * MB);
    assert_eq!(groups.len(), 4);

    // 2. Real MEM_WRITE_WATCH multi-allocation parity: WatchPool::execute vs take_runs_sequential.
    unsafe {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;

        let mut allocs = Vec::with_capacity(ALLOC_COUNT);
        for _ in 0..ALLOC_COUNT {
            let p = VirtualAlloc(
                std::ptr::null(),
                ALLOC_SIZE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            assert_ne!(p, 0, "MEM_WRITE_WATCH VirtualAlloc failed");
            allocs.push((p, ALLOC_SIZE));
        }
        allocs.sort_unstable();

        let mut cold_runs = allocs.clone();
        let mut buf = vec![std::ptr::null_mut::<c_void>(); WATCH_BUF_LEN];
        let mut page = PAGE as u32;
        let mut scratch = Vec::new();
        // Initial reset so only our controlled writes are dirty.
        take_runs_sequential(&cold_runs, &allocs, &mut buf, &mut scratch, &mut page, None);

        let write_pattern = |seed: u8| {
            let mut expected = Vec::new();
            for (i, &(base, size)) in allocs.iter().enumerate() {
                let p0 = base + (i + 1) * PAGE;
                let p1 = base + size - (i + 2) * PAGE;
                (p0 as *mut u8).write_volatile(seed.wrapping_add(i as u8));
                (p1 as *mut u8).write_volatile(seed.wrapping_add(i as u8).wrapping_add(1));
                expected.push(p0);
                expected.push(p1);
            }
            expected.sort_unstable();
            expected
        };

        let expected_seq = write_pattern(0x31);
        let mut seq_dirty = Vec::new();
        take_runs_sequential(&cold_runs, &allocs, &mut buf, &mut seq_dirty, &mut page, None);
        seq_dirty.sort_unstable();
        seq_dirty.dedup();
        assert_eq!(seq_dirty, expected_seq);

        cold_runs.sort_unstable_by_key(|&(b, _)| b);
        let (plan_groups, plan_bytes) = should_parallelize_cold_consumer_runs(&cold_runs, &allocs, 3)
            .expect("real 4 x 16 MiB cold runs must parallelize");
        assert_eq!(plan_bytes, ALLOC_COUNT * ALLOC_SIZE);

        let pool = WatchPool::new(2).expect("WatchPool::new(2)");
        let expected_par = write_pattern(0x63);
        let mut par_dirty = Vec::new();
        let mut par_m = WatchMeasurement::default();
        let ran_par = pool.execute(
            &cold_runs,
            &plan_groups,
            &allocs,
            &mut buf,
            &mut par_dirty,
            &mut page,
            Some(&mut par_m),
            3,
        );
        assert!(ran_par, "expected parallel execution on 4 x 16 MiB cold consumer runs");
        assert_eq!(par_m.calls, cold_runs.len() as u64);
        par_dirty.sort_unstable();
        par_dirty.dedup();
        assert_eq!(par_dirty, expected_par);

        for (base, _) in allocs {
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}
