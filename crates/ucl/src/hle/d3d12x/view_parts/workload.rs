//! A small title in a process of its own: a device, lists and a queue as a title gets them, a
//! GPU view of its memory over the view windows, and a kernel that has no memory for a part now
//! and then. What the GPU was told to write has to be there in the end.
#![cfg(feature = "t-d3d12x-sparse")]
use super::*;
use std::collections::HashSet;
use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;

use crate::hle::d3d12x::{device_x, list_x, real, sparse, title_list, vram};
use crate::hle::kernelx;

const MODE: &str = "UCL_TEST_PARTS_WORKLOAD";
const NAME: &str = "hle::d3d12x::view_parts::workload::a_small_title_in_two_windows";
const V4: usize = GUARDED_FIRST as usize;
/// The title's views, 24 GiB each.
const SIZE: usize = 24 << 30;
const LATE: Duration = Duration::from_millis(300);

#[derive(Default)]
struct Kernel {
    refuse: HashSet<u32>,
    refused: usize,
    given: HashSet<(u64, u32)>,
}
static KERNEL: Mutex<Option<Kernel>> = Mutex::new(None);

fn kernel<R>(f: impl FnOnce(&mut Kernel) -> R) -> R {
    f(KERNEL.lock().unwrap().get_or_insert_with(Kernel::default))
}

struct Maker;
impl PartMaker for Maker {
    fn there(&self) -> Result<(), i32> {
        Ok(())
    }
    fn id(&self, va: u64, _: usize) -> Result<u64, i32> {
        Ok(va >> 16)
    }
    fn adopt(&self, _: u64, _: usize, _: u64) -> Result<i32, i32> {
        Ok(OK)
    }
    fn prepare(&self, va: u64, _: usize, _: u64, part: u32) -> Result<i32, i32> {
        kernel(|k| {
            if k.refuse.contains(&part) {
                k.refused += 1;
                return Ok(NO_MEMORY);
            }
            assert!(k.given.insert((va, part)), "part {part} is mapped once");
            Ok(OK)
        })
    }
}

/// The kernel has nothing for `parts` for `LATE`, or for good.
fn refuse(parts: &[u32], for_good: bool) -> Instant {
    kernel(|k| k.refuse = parts.iter().copied().collect());
    if !for_good {
        std::thread::spawn(|| {
            std::thread::sleep(LATE);
            kernel(|k| k.refuse.clear());
        });
    }
    Instant::now()
}

/// The list object the title has. Its methods run, for the title's calls, these functions on the
/// PC list it records into now (`title_list`); a call from UCL's own code would get the PC's.
#[derive(Clone, Copy)]
struct List(*mut c_void);

impl List {
    fn pc(self) -> *mut c_void {
        let mut all = Vec::new();
        assert!(title_list::push_segments(self.0, &mut all), "the title's own kind of list");
        all.pop().unwrap()
    }
    unsafe fn copy(self, dst: usize, dst_at: u64, src: usize, src_at: u64, bytes: u64) {
        list_x::copy_buffer_region_x(self.pc(), dst, dst_at, src, src_at, bytes)
    }
    unsafe fn write64(self, at: usize, value: u64, flags: u32) {
        list_x::write64_bottom_x(self.pc(), at as u64, value, 0, flags)
    }
    /// The time, written at the bottom of the pipe. A software adapter ends the process when it
    /// resolves a timestamp into a reserved buffer (a plain D3D12 program does it too): there a
    /// value stands for the time, one that rises as the time does.
    unsafe fn write_time(self, at: usize) {
        static NEXT: AtomicU64 = AtomicU64::new(0x7100_0000_0000_0000);
        if software_adapter() {
            self.write64(at, NEXT.fetch_add(1, Ordering::Relaxed), 0)
        } else {
            self.write64(at, 0, list_x::BOTTOM_TIMESTAMPS)
        }
    }
    unsafe fn kickoff(self) {
        list_x::kickoff_x(self.pc())
    }
}

/// What the title's call `make(IID, out)` of the device gives.
unsafe fn made<T: Interface>(make: impl FnOnce(*const windows_sys::core::GUID, *mut *mut c_void) -> i32) -> T {
    let mut raw = std::ptr::null_mut();
    let hr = make(&T::IID as *const _ as *const _, &mut raw);
    assert!(hr >= 0 && !raw.is_null(), "{hr:#x}");
    T::from_raw(raw)
}

struct Title {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    at: u64,
}

impl Title {
    unsafe fn new(dev: &ID3D12Device) -> Title {
        let queue = made(|iid, out| device_x::create_command_queue_x(dev.as_raw(), std::ptr::null(), iid, out));
        let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        Title { dev: dev.clone(), queue, fence, at: 0 }
    }

    /// The 8 bytes the GPU has at each of `ats`, all in the window that begins at `base`.
    unsafe fn gpu_values(&mut self, base: usize, ats: &[usize]) -> Vec<u64> {
        let (back, got) = self.mapped(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 8 * ats.len());
        self.run(|l| {
            for (i, &at) in ats.iter().enumerate() {
                let (window, _) = real::uma_window_buffer_gpu(at, 8).expect("the window's buffer");
                l.copy(back.as_raw() as usize, 8 * i as u64, window, (at - base) as u64, 8);
            }
        });
        got.chunks(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect()
    }

    unsafe fn run(&mut self, record: impl FnOnce(List)) {
        let alloc: ID3D12CommandAllocator = made(|iid, out| device_x::create_command_allocator_x(self.dev.as_raw(), 0, iid, out));
        let list: ID3D12GraphicsCommandList = made(|iid, out| device_x::create_command_list_pc(self.dev.as_raw(), 0, 0, alloc.as_raw() as usize, 0, iid, out));
        record(List(list.as_raw()));
        list.Close().expect("Close");
        self.queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
        self.at += 1;
        self.queue.Signal(&self.fence, self.at).expect("Signal");
        self.fence.SetEventOnCompletion(self.at, HANDLE::default()).expect("wait");
        self.dev.GetDeviceRemovedReason().expect("the device is there");
    }

    unsafe fn mapped(&self, ty: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, bytes: usize) -> (ID3D12Resource, &'static mut [u8]) {
        let mut r: Option<ID3D12Resource> = None;
        self.dev
            .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc(bytes), state, None, &mut r)
            .expect("buffer");
        let r = r.expect("buffer");
        let mut at = std::ptr::null_mut();
        r.Map(0, None, Some(&mut at)).expect("Map");
        (r, std::slice::from_raw_parts_mut(at as *mut u8, bytes))
    }
}

fn desc(bytes: usize) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

/// `commit`s the title's pages behind GPU address `g` and returns what the CPU sees them as.
unsafe fn commit(g: usize, bytes: usize) -> usize {
    let c = kernelx::mirrors::source(g).expect("the view names the title's memory");
    let at = c & !0xffff;
    let len = (c + bytes).next_multiple_of(0x1_0000) - at;
    assert_eq!(kernelx::VirtualAlloc(at as *const c_void, len, 0x1000, 4) as usize, at, "commit");
    c
}

/// View tile `tile` shows another page of the title's from here on, all `fill`, as the queue's page
/// mappings have it. Where the CPU has that page.
unsafe fn show_another(tile: usize, fill: u64) -> usize {
    let (mut n, mut page) = (1usize, 0usize);
    assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, &mut page), 1);
    let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, &mut page) as usize;
    assert!(home != 0 && home % TILE == 0);
    std::slice::from_raw_parts_mut(home as *mut u64, TILE / 8).fill(fill);
    // (a batch: the first destination, the number of ranges, a pointer to them)
    let ranges = [[0u32, 0, 1]];
    let batch = [tile as u64, 1, ranges.as_ptr() as u64];
    let done = kernelx::mirrors::apply_batches(1, batch.as_ptr() as usize, home, 1);
    assert!(done.is_some_and(|d| d.mapped == 1) && sparse::shown_from(tile) == Some(home), "the view shows the page");
    home
}

unsafe extern "system" fn zz_handler(p: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::System::LibraryLoader::*;
    static N: AtomicU64 = AtomicU64::new(0);
    let r = &*(*p).ExceptionRecord;
    if r.ExceptionCode as u32 == 0xC0000005 && N.fetch_add(1, Ordering::Relaxed) < 6 {
        let mut m = std::ptr::null_mut();
        GetModuleHandleExW(4 | 2, r.ExceptionAddress as *const u16, &mut m);
        let mut name = [0u16; 260];
        let n = GetModuleFileNameW(m, name.as_mut_ptr(), 260) as usize;
        eprintln!("ZZ AV at {:?} = {}+{:#x}, access {} of {:#x}\n{}", r.ExceptionAddress, String::from_utf16_lossy(&name[..n]), r.ExceptionAddress as usize - m as usize,
            r.ExceptionInformation[0], r.ExceptionInformation[1], std::backtrace::Backtrace::force_capture());
    }
    0
}

unsafe fn title(mode: &str) {
    windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(zz_handler));
    let u = crate::gpu::uma::get().expect("unified memory");
    let mut dev = std::ptr::null_mut();
    let hr = crate::hle::d3d12x::D3D12XboxCreateDevice(std::ptr::null_mut(), std::ptr::null(), &ID3D12Device::IID as *const _ as *const c_void, &mut dev);
    if hr < 0 || crate::hle::d3d12x::backend() != crate::hle::d3d12x::Backend::Real {
        crate::gpu::recomp::runner::child_skip("no D3D12 device");
    }
    assert!(global().is_some(), "the windows are mapped in parts");
    let dev = ID3D12Device::from_raw(dev);
    let mut t = Title::new(&dev);

    let pages = 0x2000 | 0x2040_0000;
    let c = kernelx::VirtualAlloc(std::ptr::null(), SIZE, pages, 4) as usize;
    let g = kernelx::VirtualAlloc(std::ptr::null(), SIZE, pages, 1 | 0x800) as usize;
    assert!(c != 0 && g != 0 && u.is_view(g));
    let bytes = 3 * TILE;
    for k in V4..V4 + WINDOWS {
        let (base, size) = u.window(k);
        assert!(base >= g && base + size <= g + SIZE && size == 64 * PART, "window {k} is all in the view");
        // a buffer over the border of parts 2 and 3, the second of which cannot be had
        let at = base + 3 * PART - TILE;
        std::slice::from_raw_parts_mut(commit(at, bytes) as *mut u8, bytes).fill(0x11);
        refuse(&[3], true);
        let d: [u8; 0x38] = std::mem::transmute(desc(bytes));
        let mut raw = std::ptr::null_mut();
        let hr = real::place_at_title_address(t.dev.as_raw(), at, &d, 0, std::ptr::null(), &ID3D12Resource::IID as *const _ as *const _, &mut raw);
        assert!(hr.is_some_and(|hr| hr >= 0) && !raw.is_null(), "window {k}: {hr:?}");
        assert!(sparse::has_owed_buffers(), "window {k}: it lacks two tiles");
        let (up, from) = t.mapped(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, bytes);
        for (i, b) in from.iter_mut().enumerate() {
            *b = (i / 253 + i * 3 + k) as u8;
        }
        let mut other = Title::new(&t.dev);
        let since = refuse(&[3], mode == "no part");
        let (n, longest) = meanwhile(&mut other, || true, || {
            t.run(|l| l.copy(raw as usize, 0, up.as_raw() as usize, 0, bytes as u64));
            assert!(since.elapsed() >= LATE, "window {k}: the submit waited for the part, {:?}", since.elapsed());
        });
        println!("window {k}: {n} submits of another queue meanwhile, the longest {longest:?}");
        assert!(n > 0 && longest < LATE / 2, "window {k}: the other queue stood still");
        assert!(!sparse::has_owed_buffers());
        let (back, got) = t.mapped(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, bytes);
        t.run(|l| l.copy(back.as_raw() as usize, 0, raw as usize, 0, bytes as u64));
        assert!(got == from, "window {k}: what the list wrote is in the buffer");

        // single values, into parts that cannot be had while the list is recorded
        let (imm, time) = (base + 5 * PART + TILE + 0x40, base + 9 * PART + TILE + 0x80);
        let (imm_c, time_c) = (commit(imm, 8), commit(time, 8));
        let since = refuse(&[5, 9], false);
        let value = 0x5043_0000_0000_0001 + k as u64;
        let (window, _) = real::uma_window_buffer_gpu(at, 8).expect("the window's buffer");
        let (next, seen) = t.mapped(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 8);
        t.run(|l| {
            l.write64(imm, value, 0);
            l.copy(next.as_raw() as usize, 0, window, (imm - base) as u64, 8);
            l.write_time(time);
        });
        assert!(since.elapsed() >= LATE, "window {k}: the list waited for the parts, {:?}", since.elapsed());
        assert_eq!(*seen, value.to_le_bytes(), "window {k}: what follows in the list reads the value");
        let got = t.gpu_values(base, &[imm, time]);
        assert_eq!(got[0], value, "window {k}: the GPU has the value");
        assert_ne!(got[1], 0, "window {k}: and the time");
        // and the title's CPU sees both
        let since = Instant::now();
        while (imm_c as *const u64).read_volatile() != value || (time_c as *const u64).read_volatile() == 0 {
            assert!(since.elapsed() < Duration::from_secs(5), "window {k}: the CPU does not see them");
            t.run(|_| ());
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(ID3D12Resource::from_raw(raw));

        // no free tile: a value into memory nothing has asked for yet still gets there
        let at = |part: usize, tile: usize| base + part * PART + (tile + 1) * TILE + 0x10;
        let mut n = value << 8;
        let mut write = |l: List, at: usize| {
            n += 1;
            l.write64(at, n, 0);
            n
        };
        let (one, kicked, nothing) = (at(12, 0), at(12, 1), at(12, 2));
        commit(one, 8);
        commit(kicked, 8);
        sparse::no_tiles_until(Instant::now() + Duration::from_secs(3600));
        let mut want = Vec::new();
        t.run(|l| want.push(write(l, one)));
        t.run(|l| {
            want.push(write(l, kicked));
            l.kickoff();
            assert!(sparse::nothing_named(), "window {k}: the list begins anew");
        });
        // (the title has nothing there: not into what other places read either)
        t.run(|l| want.push(write(l, nothing)));
        // the pages there are others by the time the list runs, more than a submit fills
        t.run(|l| {
            for (i, at) in [one, kicked].into_iter().enumerate() {
                want[i] = write(l, at);
                show_another(at & !(TILE - 1), 0);
            }
        });
        assert_eq!(t.gpu_values(base, &[one, kicked, nothing, at(12, 3)]), [want[0], want[1], want[2], 0], "window {k}");
        // or a queue took the view's page away, and nothing is shown there any more
        let gone = nothing & !(TILE - 1);
        t.run(|l| {
            want[2] = write(l, nothing);
            kernelx::mirrors::set_for_watch_test(gone, 0, 0);
            sparse::remapped(&[gone]);
        });
        assert_eq!(t.gpu_values(base, &[one, kicked, nothing, at(12, 3)]), [want[0], want[1], want[2], 0], "window {k}");
        kernelx::mirrors::unset_for_watch_test(gone);
        sparse::remapped(&[gone]);
        // or a tile is gone when the submit looks again, behind a long queue of changed pages: the
        // submit waits with nothing held, and the value is in the page shown by then
        for kick in [false, true] {
            let mut since = Instant::now();
            let (n, longest) = meanwhile(&mut other, || sparse::rechecks_refused() > 0, || {
                t.run(|l| {
                    want[0] = write(l, one);
                    l.write_time(one + 0x100);
                    show_another(one & !(TILE - 1), 0);
                    sparse::remap_backlog();
                    // (what the CPU writes meanwhile is found by the first try only)
                    ((imm_c + 0x400) as *mut u64).write_volatile(want[0]);
                    since = Instant::now();
                    sparse::refuse_recheck_until(since + if mode == "no recheck" { Duration::from_secs(3600) } else { LATE });
                    if kick {
                        l.kickoff();
                    }
                });
                assert!(since.elapsed() >= LATE, "window {k}: the submit waited, {:?}", since.elapsed());
            });
            println!("window {k}: {n} submits of another queue while one began again, the longest {longest:?}");
            assert!(sparse::rechecks_refused() > 1 && n > 0 && longest < LATE / 2, "window {k}: the other queue stood still");
            sparse::refuse_recheck_until(Instant::now());
            for _ in 0..2 {
                let got = t.gpu_values(base, &[one, one + 0x100, one + 0x200, kicked, imm + 0x400]);
                assert_eq!(got[4], want[0], "window {k}: what the CPU wrote");
                assert_ne!(got[1], 0, "window {k}: the time");
                assert_eq!([got[0], got[2], got[3]], [want[0], 0, want[1]], "window {k}, KickOff {kick}");
            }
        }
        // or the memory goes while a submit waits inside for the CPU, and comes back only when
        // compaction could have made room: what ran before the wait does not run again. The pages
        // change meanwhile too: what is left of the submit writes into those shown then, and only
        // these count as the GPU's
        sparse::no_tiles_until(Instant::now());
        let pin = std::env::var(PIN).is_ok_and(|v| v == "1");
        let (timed, shaded, before) = (at(12, 4), at(12, 5), at(12, 6));
        let moved = [kicked, timed, shaded, before].map(|at| at & !(TILE - 1));
        for at in [timed, shaded, before] {
            commit(at, 8);
        }
        for kick in [false, true] {
            // (less than what the list writes: a value does not go over a later one, `imm_jobs`)
            let old = 0x42 + kick as u64;
            let effect: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
            let (src, from) = t.mapped(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 8);
            let (dst, got) = t.mapped(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 8);
            let (from, got) = (from.as_mut_ptr() as usize, got.as_ptr() as usize);
            let (first, flag) = (value + 0x100, 0x500 + 8 * kick as usize);
            (from as *mut u64).write_volatile(first);
            let began = Instant::now();
            sparse::refuse_recheck_until(began);
            list_x::RAN.lock().unwrap().clear();
            *list_x::WATCHED.lock().unwrap() = moved.to_vec();
            let page = std::thread::scope(|s| {
                let meanwhile = s.spawn(move || {
                    let there = |what: &str, is: &dyn Fn() -> bool| {
                        while !is() {
                            assert!(began.elapsed() < Duration::from_secs(20), "window {k}: {what}");
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    };
                    there("the first piece", &|| effect.load(Ordering::Acquire) == first && (got as *const u64).read_volatile() == first);
                    // (both would change again if it ran twice)
                    effect.store(7, Ordering::Release);
                    (from as *mut u64).write_volatile(first + 1);
                    let never = mode == "no recheck inside";
                    if never {
                        // (less than a wait for the CPU may take)
                        std::thread::sleep(Duration::from_millis(1500));
                    }
                    sparse::refuse_recheck_until(Instant::now() + Duration::from_secs(3600));
                    ((imm_c + flag) as *mut u64).write_volatile(1);
                    while never {
                        println!("INSIDE {}", began.elapsed().as_millis());
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    there("compaction cannot start", &|| sparse::rechecks_refused() > 0 && real::handoffs_free());
                    let new = moved.map(|tile| show_another(tile, old));
                    vram::mapping_made_for_test();
                    sparse::refuse_recheck_until(Instant::now());
                    new[0]
                });
                t.run(|l| {
                    l.copy(dst.as_raw() as usize, 0, src.as_raw() as usize, 0, 8);
                    l.write64(effect.as_ptr() as usize, first, 0);
                    want[0] = write(l, one);
                    write(l, before);
                    list_x::wait64_x(l.pc(), (imm + flag) as u64, 7, 1, 0, 0);
                    want[1] = write(l, kicked);
                    l.write_time(timed);
                    // (as a shader's write is announced; none runs)
                    sparse::note_tile_write(l.pc() as usize, shaded as u64, 8);
                    sparse::shader_will_write(shaded, 8);
                    if kick {
                        l.kickoff();
                    }
                });
                meanwhile.join().unwrap()
            });
            list_x::WATCHED.lock().unwrap().clear();
            let ran: Vec<_> = list_x::RAN.lock().unwrap().iter().filter(|r| r.0 == t.queue.as_raw() as usize).cloned().collect();
            println!("window {k}: split, KickOff {kick}, after {:?}: {ran:x?}", began.elapsed());
            assert!(ran.len() == 2 + kick as usize && ran[0].1 != ran[1].1, "window {k}: each piece once {ran:x?}");
            assert!(ran[1].2 && ran[1].3, "window {k}: the second piece is ordered behind what moved, inside the gates {ran:x?}");
            assert_eq!(t.gpu_values(base, &[one, kicked]), want[..2], "window {k}, KickOff {kick}");
            let new_pages = t.gpu_values(base, &[timed, kicked + 0x200, timed + 0x200, shaded, before]);
            assert!(new_pages[0] != 0 && new_pages[0] != old, "window {k}: the time {:#x}", new_pages[0]);
            assert_eq!(new_pages[1..], [old; 4], "window {k}, KickOff {kick}: and all else is the new pages'");
            let gpus = [true, true, pin];
            assert_eq!(ran[1].4, [gpus, gpus, gpus, [false; 3]], "window {k}, KickOff {kick}: the pages shown now are the GPU's, but for the first piece's");
            // the CPU's bytes, old again, do not go over what the GPU wrote if its page is pinned
            let c = (page + kicked % TILE) as *mut u64;
            let since = Instant::now();
            while c.read_volatile() != want[1] {
                assert!(since.elapsed() < Duration::from_secs(5), "window {k}: the CPU does not see the value");
                t.run(|_| ());
                std::thread::sleep(Duration::from_millis(5));
            }
            t.run(|_| ());
            assert_eq!(sparse::evict_cold(moved[0]), !pin, "window {k}, KickOff {kick}: only a page that is not pinned goes");
            // (asked for again, as by a view of the title's)
            sparse::map_mirror(kicked, 8);
            assert_eq!(t.gpu_values(base, &[kicked]), want[1..2], "window {k}, KickOff {kick}");
            c.write_volatile(old);
            assert_eq!(windows_sys::Win32::System::Memory::ResetWriteWatch(page as *const c_void, 0x1000), 0, "nobody is told");
            sparse::refill(moved[0]);
            t.run(|_| ());
            assert_eq!(t.gpu_values(base, &[kicked]), [if pin { want[1] } else { old }], "window {k}, KickOff {kick}, pinned {pin}");
            c.write_volatile(want[1]);
            t.run(|_| ());
            assert_eq!(t.gpu_values(base, &[kicked]), want[1..2], "window {k}: what the CPU writes itself gets there");
            assert_eq!((effect.load(Ordering::Acquire), (got as *const u64).read_volatile()), (7, first), "window {k}: the first piece ran once");
        }
        drop(other);
        // more of them than tiles are kept: the list waits for the pool
        let many: Vec<usize> = (0..20).map(|i| at(13, i)).collect();
        let since = Instant::now();
        sparse::no_tiles_until(since + if mode == "no tile" { Duration::from_secs(3600) } else { LATE });
        want.clear();
        t.run(|l| want.extend(many.iter().map(|&at| write(l, at))));
        assert!(since.elapsed() >= LATE, "window {k}: the list waited for tiles, {:?}", since.elapsed());
        assert_eq!(t.gpu_values(base, &many), want, "window {k}");
        assert!(sparse::nothing_named(), "window {k}: released lists name nothing");
    }
    let (refused, given) = kernel(|k| (k.refused, k.given.len()));
    println!("WORKLOAD_DONE: {refused} refusals, {given} parts mapped of {}", 2 * 64);
    assert!(refused >= 2 * 4 && given < 2 * 16);
}

/// `other` submits work of its own from when `from` says so until `work` is done. How often, and
/// how long the longest took.
unsafe fn meanwhile(other: &mut Title, from: impl Fn() -> bool + Sync, work: impl FnOnce()) -> (usize, Duration) {
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        let others = s.spawn(|| {
            let (mut n, mut longest, since) = (0, Duration::ZERO, Instant::now());
            while !done.load(Ordering::Relaxed) && since.elapsed() < Duration::from_secs(20) {
                if !from() {
                    std::thread::yield_now();
                    continue;
                }
                let t = Instant::now();
                other.run(|_| ());
                longest = longest.max(t.elapsed());
                n += 1;
            }
            (n, longest)
        });
        work();
        done.store(true, Ordering::Relaxed);
        others.join().unwrap()
    })
}

const PIN: &str = "UCL_GPU_WRITTEN_MIRROR_PIN";
const SOFTWARE: &str = "UCL_TEST_PARTS_WORKLOAD_SOFTWARE";

/// Whether the title runs on a software adapter, as the parent found (`child`).
fn software_adapter() -> bool {
    std::env::var_os(SOFTWARE).is_some()
}

/// The child process, in a folder of its own: `UCL` writes its logs where it is started.
fn child(mode: &str, pin: &str, software: bool) -> (std::process::Output, Duration) {
    let dir = std::env::temp_dir().join(format!("ucl-parts-workload-{}-{mode}-{pin}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let since = Instant::now();
    let mut run = std::process::Command::new(std::env::current_exe().unwrap());
    run.args(["--exact", NAME, "--nocapture"]).current_dir(&dir);
    run.env(MODE, mode).env("UCL_HEAP_WINDOWS", "1").env("UCL_UMA_WINDOWS", "16").env("UCL_COHERENT_MB", "512");
    run.env(PIN, pin).env("UCL_PART_GUARD", "1").env("UCL_VIEW_PARTS", "1").env("UCL_MIRROR_FILL_MB", "0");
    if software {
        // (it makes no reserved buffer of 4 GiB: 16 parts to a window, more than the title uses)
        run.env(SOFTWARE, "1");
        for size in ["UCL_VIEW_WINDOW_MB", "UCL_SPARSE_WINDOW0_MB", "UCL_SPARSE_WINDOW_MB"] {
            run.env(size, "1024");
        }
    }
    let (out, err) = (std::fs::File::create(dir.join("out")).unwrap(), std::fs::File::create(dir.join("err")).unwrap());
    let mut p = run.stdout(out).stderr(err).spawn().unwrap();
    let status = loop {
        if let Some(s) = p.try_wait().unwrap() {
            break s;
        }
        if since.elapsed() > Duration::from_secs(50) {
            p.kill().unwrap();
            break p.wait().unwrap();
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let took = since.elapsed();
    let (stdout, stderr) = (std::fs::read(dir.join("out")).unwrap(), std::fs::read(dir.join("err")).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    (std::process::Output { status, stdout, stderr }, took)
}

#[test]
fn a_small_title_in_two_windows() {
    if let Ok(mode) = std::env::var(MODE) {
        assert!(TEST_MAKER.set(|| Box::new(Maker)).is_ok());
        return unsafe { title(&mode) };
    }
    let say = |o: &std::process::Output| {
        let tail = |b: &[u8]| {
            let s = String::from_utf8_lossy(b).into_owned();
            s.lines().rev().take(400).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")
        };
        format!("{:?}\n{}\n{}", o.status, tail(&o.stdout), tail(&o.stderr))
    };
    let software = unsafe { sparse::tests::software(&sparse::tests::test_device()) };
    // (with what the GPU wrote pinned, and without)
    let both = std::thread::scope(|s| ["0", "1"].map(|pin| s.spawn(move || child("late", pin, software))).map(|c| c.join().unwrap().0));
    for (o, pin) in both.iter().zip(["0", "1"]) {
        let out = String::from_utf8_lossy(&o.stdout).into_owned();
        if let Some(why) = out.lines().find_map(|l| l.strip_prefix("CHILD_SKIP: ")) {
            return crate::gpu::recomp::runner::skip_test(why);
        }
        assert!(o.status.success() && out.contains("WORKLOAD_DONE"), "pin {pin}: {}", say(o));
    }
    // the part, or the tiles, never come: the title ends, it does not go on without what it wrote
    std::thread::scope(|s| {
        for mode in ["no part", "no tile", "no recheck", "no recheck inside"] {
            s.spawn(move || {
                let (o, took) = child(mode, "0", software);
                let all = say(&o);
                assert_eq!(o.status.code(), Some(0x8000_4005u32 as i32), "{mode}: {all}");
                assert!(took >= Duration::from_secs(5) && all.contains("the title is stopped before its "), "{mode}: {took:?} {all}");
                if mode == "no recheck inside" {
                    // (the wait for the CPU is part of the time)
                    let out = String::from_utf8_lossy(&o.stdout).into_owned();
                    let last = out.lines().filter_map(|l| l.strip_prefix("INSIDE ")?.parse::<u64>().ok()).last();
                    assert!(last.is_some_and(|ms| (4500..6000).contains(&ms)), "{last:?} ms, {all}");
                }
                assert!(!String::from_utf8_lossy(&o.stdout).contains("WORKLOAD_DONE"), "{mode}: {all}");
            });
        }
    });
}
