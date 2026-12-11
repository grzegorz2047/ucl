use super::*;

/// A refused GPU-view tile (`NO_TILES`) has no entry in `mapped` yet, but is linked in
/// `mirror_src`. An 8-byte immediate at `w + 0x100` must still land at `c + 0x100` after the
/// fence (respecting `IMM_KEEP_MAX`), skip safely without faulting if the CPU page is
/// decommitted before landing, and land if a `mapped` entry for the same `c` appears before
/// landing.
#[test]
fn immediate_on_refused_view_tile_lands_and_handles_decommit_and_late_entry() {
    unsafe {
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        std::ptr::write_bytes(c as *mut u8, 0, TILE);
        let title = v.title.clone();

        {
            let _no_tiles = NoTilesGuard::on();
            v.s.asks.push(w);
            v.submit(&[]);
        }
        assert_eq!(v.s.mirror_src.get(&w), Some(&c));
        assert!(!v.s.mapped.contains_key(&w));

        let drain_imms = |s: &mut State| {
            let t0 = std::time::Instant::now();
            while !s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < std::time::Duration::from_secs(5), "immediate job did not finish");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        // Case 1: refused GPU-view tile over committed `c`, no entry in `mapped`.
        v.s.after_execute(&title, &[], &[(w + 0x100, 0x1122_3344_5566_7788, 8)]);
        drain_imms(&mut v.s);
        assert_eq!(
            *((c + 0x100) as *const u64),
            0x1122_3344_5566_7788,
            "8-byte immediate on refused GPU-view tile did not land at c + 0x100"
        );
        assert_eq!(v.s.counts.imm_without_tile, 1);

        // IMM_KEEP_MAX rule still applies on the no-entry fallback path.
        v.s.after_execute(&title, &[], &[(w + 0x108, 0x2000, 8 | IMM_KEEP_MAX)]);
        drain_imms(&mut v.s);
        v.s.after_execute(&title, &[], &[(w + 0x108, 0x1000, 8 | IMM_KEEP_MAX)]);
        drain_imms(&mut v.s);
        assert_eq!(*((c + 0x108) as *const u64), 0x2000, "IMM_KEEP_MAX did not keep larger value without a tile");

        // Case 2: CPU page decommitted between recording and landing: nothing written, no fault.
        v.s.after_execute(&title, &[], &[(w + PAGE + 0x100, 0xCAFE_BABE_DEAD_BEEF, 8)]);
        assert_ne!(VirtualFree((c + PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
        drain_imms(&mut v.s);
        assert_eq!(v.s.counts.imm_dropped, 1, "decommitted CPU page should count as a dropped immediate");

        // Case 3: tile entry appears between recording (`gen == 0`) and landing (`src == link`).
        v.s.after_execute(&title, &[], &[(w + 0x200, 0xABCD_EF01_2345_6789, 8)]);
        v.s.no_memory = None;
        assert!(v.s.new_mirror(w, c, 1u16 << 1, MirrorForce::Asked));
        assert_eq!(v.s.mapped[&w].src, c);
        assert_ne!(v.s.mapped[&w].gen, 0);
        drain_imms(&mut v.s);
        assert_eq!(
            *((c + 0x200) as *const u64),
            0xABCD_EF01_2345_6789,
            "immediate did not land after tile entry appeared for the same linked CPU view"
        );
        assert_eq!(v.s.counts.imm_dropped, 1);
    }
}

/// When a submission contains both a write range `(w, 256)` and an overlapping immediate at
/// `w + 0x40`, skipping the covering copy (because `w` has no tile entry or because the
/// queue's `ran_behind` is below `not_before`) must still deliver the immediate into `c`
/// while leaving every other byte in `(c, 256)` unchanged.
#[test]
fn overlapping_immediate_lands_when_view_copy_skipped_for_no_entry_or_not_before() {
    unsafe {
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        v.write(1, 1, 501);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        // Give Q1 an initial non-zero wait via sibling tile `w + TILE`.
        v.s.asks.push(w + TILE);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);

        // Refuse `w` so it is linked to `c` with no entry in `mapped`.
        {
            let _no_tiles = NoTilesGuard::on();
            v.s.asks.push(w);
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
        }
        assert_eq!(v.s.mirror_src.get(&w), Some(&c));
        assert!(!v.s.mapped.contains_key(&w));

        let drain_all = |s: &mut State| {
            let t0 = std::time::Instant::now();
            loop {
                let empty = {
                    let rq = s.readbacks.lock().unwrap();
                    rq.rb_jobs.is_empty() && rq.imm_jobs.is_empty()
                };
                if empty {
                    break;
                }
                let _ = s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < std::time::Duration::from_secs(5), "readback/imm jobs did not finish");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        // Case 1: copy skipped because `w` has no entry.
        std::ptr::write_bytes(c as *mut u8, 0x33, 256);
        v.s.after_execute(&q1, &[(w, 256)], &[(w + 0x40, 0xDEAD_BEEF_1234_5678, 8)]);
        assert!(v.s.readbacks.lock().unwrap().rb_jobs.is_empty(), "expected no copy batch when tile has no entry");
        drain_all(&mut v.s);
        assert_eq!(
            *((c + 0x40) as *const u64),
            0xDEAD_BEEF_1234_5678,
            "overlapping immediate was lost when covering copy had no tile entry"
        );
        let bytes = std::slice::from_raw_parts(c as *const u8, 256);
        for (i, &b) in bytes.iter().enumerate() {
            if !(0x40..0x48).contains(&i) {
                assert_eq!(b, 0x33, "byte {i:#x} changed despite skipped copy");
            }
        }

        // Case 2: Q2 allocates `w` (`not_before > waited[q1]`); Q1's covering copy is skipped
        // by `ran_behind < not_before`, so the overlapping immediate must still land via `imm`.
        v.s.no_memory = None;
        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        assert!(v.s.mapped.contains_key(&w));
        assert!(v.s.waited[&(q1.as_raw() as usize)] < v.s.mapped[&w].not_before);

        std::ptr::write_bytes(c as *mut u8, 0x44, 256);
        v.s.after_execute(&q1, &[(w, 256)], &[(w + 0x40, 0x5566_7788_99AA_BBCC, 8)]);
        assert!(v.s.readbacks.lock().unwrap().rb_jobs.is_empty(), "expected no copy batch when ran_behind < not_before");
        drain_all(&mut v.s);
        assert_eq!(
            *((c + 0x40) as *const u64),
            0x5566_7788_99AA_BBCC,
            "overlapping immediate was lost when covering copy was skipped for ran_behind < not_before"
        );
        let bytes = std::slice::from_raw_parts(c as *const u8, 256);
        for (i, &b) in bytes.iter().enumerate() {
            if !(0x40..0x48).contains(&i) {
                assert_eq!(b, 0x44, "byte {i:#x} changed despite skipped copy");
            }
        }
    }
}

/// When a submission writes range `(base, 256)` and an overlapping immediate at `base + 0x40`
/// onto an own sparse tile still in `LAZY` (no pool tile yet), skipping the covering copy must
/// still deliver the immediate while leaving the remaining bytes untouched.
#[test]
fn overlapping_immediate_lands_when_own_tile_copy_skipped_for_lazy() {
    unsafe {
        let dev = test_device();
        let mut reserved: Option<ID3D12Resource> = None;
        if dev
            .CreateReservedResource(&buffer_desc(TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
            .is_err()
        {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        }
        let reserved = reserved.expect("reserved buffer");
        let base = VirtualAlloc(std::ptr::null(), TILE, MEM_COMMIT | windows_sys::Win32::System::Memory::MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(base != 0 && base % TILE == 0);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        let mut s = new_state(&dev, vec![(base, reserved)]).expect("state");
        if s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        s.mapped.insert(base, TileEntry::with_holes(LAZY, 0));
        std::ptr::write_bytes(base as *mut u8, 0x55, 256);

        let title: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        s.after_execute(&title, &[(base, 256)], &[(base + 0x40, 0x7788_99AA_BBCC_DDEE, 8)]);
        assert!(s.readbacks.lock().unwrap().rb_jobs.is_empty(), "expected no copy batch for LAZY tile");

        let t0 = std::time::Instant::now();
        while !s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "immediate job did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(
            *((base + 0x40) as *const u64),
            0x7788_99AA_BBCC_DDEE,
            "overlapping immediate was lost when covering copy was skipped for LAZY tile"
        );
        let bytes = std::slice::from_raw_parts(base as *const u8, 256);
        for (i, &b) in bytes.iter().enumerate() {
            if !(0x40..0x48).contains(&i) {
                assert_eq!(b, 0x55, "byte {i:#x} changed despite skipped LAZY copy");
            }
        }
    }
}

/// An immediate recorded with a live mapped entry (`gen != 0`) must be dropped (not stored
/// through the no-entry fallback) if the CPU tile is fully decommitted and recommitted before
/// landing with no submit in between.
#[test]
fn immediate_recorded_with_live_entry_does_not_land_after_full_decommit_recommit() {
    unsafe {
        let Some(mut v) = Views::new(4) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        std::ptr::write_bytes(c as *mut u8, 0, TILE);
        let title = v.title.clone();
        v.s.asks.push(w);
        v.submit(&[]);
        assert!(v.s.mapped.get(&w).is_some_and(|e| e.gen != 0 && e.src == c));

        // Record an immediate while the entry is live (`gen != 0`), then fully decommit and
        // recommit `c` with new data before landing (no submit in between).
        v.s.after_execute(&title, &[], &[(w + 0x100, 0x1111_2222_3333_4444, 8)]);
        v.s.source_decommitted_in(c, TILE);
        assert!(!v.s.mapped.contains_key(&w) && v.s.mirror_src.get(&w) == Some(&c));
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        v.commit(0, 1);
        *((c + 0x100) as *mut u64) = 0xAAAA_BBBB_CCCC_DDDD;

        let t0 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "immediate job did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(
            *((c + 0x100) as *const u64),
            0xAAAA_BBBB_CCCC_DDDD,
            "stale immediate recorded with live gen overwrote recommitted CPU memory"
        );
        assert_eq!(v.s.counts.imm_dropped, 1);
    }
}

/// Q1 executes while `w` shows CPU source A; before Q1's after-execute stage, Q2 relinks `w`
/// to CPU source B and allocates B's tile (`not_before > Q1.ran_behind`). Q1's copy is
/// skipped and Q1's immediate (overlapping or not) must be dropped rather than landing in B.
/// Conversely, a `retarget(whole)` move of the same page keeps the immediate valid, and a
/// refused link established in a submit with no GPU Wait still lets that submit's immediate
/// land.
#[test]
fn immediate_dropped_when_view_relinked_to_different_cpu_source_before_after_execute() {
    unsafe {
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, a, b) = (v.w, v.c, v.c + TILE);
        v.commit(0, 3);
        std::ptr::write_bytes(a as *mut u8, 0x11, TILE);
        std::ptr::write_bytes(b as *mut u8, 0x22, TILE);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        // Q1 prepares while `w` is linked to A.
        v.s.asks.push(w);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);
        assert_eq!(v.s.mirror_src.get(&w), Some(&a));

        // Q2 unlinks `w` from A, links `w` to B, gives it a tile (`not_before > Q1's wait`),
        // and submits.
        v.s.drop_mirror(w);
        v.s.link_mirror(w, b);
        assert!(v.s.new_mirror(w, b, 0, MirrorForce::Asked));
        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        assert_eq!(v.s.mirror_src.get(&w), Some(&b));
        assert!(v.s.waited[&(q1.as_raw() as usize)] < v.s.mapped[&w].not_before);

        // Q1's after-execute runs with an overlapping immediate and a plain immediate.
        v.s.after_execute(
            &q1,
            &[(w, 256)],
            &[(w + 0x40, 0xDEAD_BEEF_CAFE_BABE, 8), (w + 0x200, 0x1234_5678_9ABC_DEF0, 8)],
        );
        assert!(v.s.readbacks.lock().unwrap().rb_jobs.is_empty(), "Q1 copy must be skipped");
        let t0 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            std::slice::from_raw_parts(b as *const u8, TILE).iter().all(|&x| x == 0x22),
            "Q1's immediate landed in B after Q2 relinked w from A to B"
        );
        assert_eq!(v.s.counts.imm_dropped, 2, "both stale Q1 immediates should be dropped");

        // `retarget(whole)` moving the same page B -> C2 preserves the binding so Q2's
        // immediate lands at C2.
        let c2 = v.c + 2 * TILE;
        std::ptr::copy_nonoverlapping(b as *const u8, c2 as *mut u8, TILE);
        v.s.retarget(w, b, c2, true);
        v.s.after_execute(&q2, &[], &[(w + 0x80, 0x9988_7766_5544_3322, 8)]);
        let t1 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t1.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(*((c2 + 0x80) as *const u64), 0x9988_7766_5544_3322, "retarget(whole) should keep immediate valid");
    }
}

/// An immediate delivered after a skipped copy (`ran_behind < not_before` or `LAZY` at
/// recording) must NOT call `sync_sent_range`, so even when the CPU chunk was clean before
/// landing, the next upload pushes the immediate value to the GPU pool tile.
#[test]
fn immediate_after_skipped_copy_stays_unsynced_and_uploads_to_gpu_on_next_submit() {
    unsafe {
        // Part 1: refused GPU-view tile allocated and filled by Q2 (clean chunk!), then Q1's
        // overlapping immediate lands and must upload to the GPU on the next submit.
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        std::ptr::write_bytes(c as *mut u8, 0x44, TILE);
        v.write(1, 1, 601);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        v.s.asks.push(w + TILE);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);
        {
            let _no_tiles = NoTilesGuard::on();
            v.s.asks.push(w);
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
        }
        v.s.no_memory = None;
        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        // Do NOT touch `c` after Q2's fill: the chunk at `w + 0x40` is clean!
        assert!(v.s.chunk_clean(w + 0x40), "precondition: chunk at w + 0x40 must be clean after Q2's fill");
        assert!(v.s.waited[&(q1.as_raw() as usize)] < v.s.mapped[&w].not_before);

        const IMM_VAL: u64 = 0x1357_2468_ABCD_EF01;
        v.s.after_execute(&q1, &[(w, 256)], &[(w + 0x40, IMM_VAL, 8)]);
        let t0 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(*((c + 0x40) as *const u64), IMM_VAL);
        assert!(
            !v.s.chunk_clean(w + 0x40),
            "immediate from skipped copy was falsely marked sent (chunk still clean)"
        );
        // Next submit with `c`'s page dirty must upload IMM_VAL to the GPU pool tile.
        let _ = v.s.before_execute_on(&q2, &[c], PAGE);
        let buf = v.buf.clone();
        let gpu = v.gpu_bytes(&buf, 0x40, 8);
        assert_eq!(
            u64::from_le_bytes(gpu.try_into().unwrap()),
            IMM_VAL,
            "GPU pool tile did not receive immediate value on next upload"
        );

        // Part 2: own tile `LAZY` at recording, materialized & filled cleanly before landing.
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        assert!(!VirtualAlloc(base as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::write_bytes(base as *mut u8, 0, TILE);
        s.mapped.insert(base, TileEntry::with_holes(LAZY, 0));
        let tq: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("tq");
        let tq2: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("tq2");
        // Hold `tq` behind `gate` so the LAZY-recorded immediate stays in flight while `base`
        // is materialized and flushed cleanly by `tq2`, then release `gate` to land it.
        let gate: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
        let _unblock = SignalOnDrop(gate.clone(), 1);
        tq.Wait(&gate, 1).expect("gate tq");
        const LAZY_IMM: u64 = 0x2468_1357_FEDC_BA98;
        s.after_execute(&tq, &[(base, 256)], &[(base + 0x40, LAZY_IMM, 8)]);
        // Materialize and submit cleanly BEFORE the immediate lands.
        let mut reused = Vec::new();
        assert_eq!(s.materialize(base, TILE, true, &mut reused), (1, 0));
        s.to_zero.extend(reused);
        let _ = s.before_execute_on(&tq2, &[], PAGE);
        assert!(!s.readbacks.lock().unwrap().imm_jobs.is_empty(), "precondition: LAZY immediate still in flight");
        assert!(s.chunk_clean(base + 0x40), "precondition: materialized tile chunk is clean zeros");

        gate.Signal(1).expect("release gate");
        let t1 = std::time::Instant::now();
        while !s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = s.drain_readbacks(Drain::TitleDone);
            assert!(t1.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(*((base + 0x40) as *const u64), LAZY_IMM);
        assert!(
            !s.chunk_clean(base + 0x40),
            "immediate recorded while tile was LAZY was falsely marked sent after materialization"
        );
        let _ = s.before_execute_on(&tq2, &[base], PAGE);
        let win_res = s.windows[0].1.clone();
        let lo = read_global_res_u32(&mut s, &win_res, 0x40);
        let hi = read_global_res_u32(&mut s, &win_res, 0x44);
        assert_eq!((lo as u64) | ((hi as u64) << 32), LAZY_IMM, "GPU did not receive LAZY-recorded immediate on next upload");
    }
}

/// When an overlapping immediate's covering copy DOES run (`ran_behind >= not_before`), it
/// must come back only with the copy and NOT also be queued into `imm_jobs`.
#[test]
fn overlapping_immediate_covered_by_copy_is_not_queued_in_imm_jobs() {
    unsafe {
        let Some(mut v) = Views::new(4) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, _c) = (v.w, v.c);
        v.commit(0, 1);
        let title = v.title.clone();
        v.s.asks.push(w);
        let _ = v.s.before_execute_on(&title, &[], PAGE);
        assert!(v.s.waited[&(title.as_raw() as usize)] >= v.s.mapped[&w].not_before);

        v.s.after_execute(&title, &[(w, 256)], &[(w + 0x40, 0xDEAD_BEEF, 8)]);
        let (rb_n, imm_n) = {
            let rq = v.s.readbacks.lock().unwrap();
            (rq.rb_jobs.len(), rq.imm_jobs.len())
        };
        let t0 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().rb_jobs.is_empty() || !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(rb_n, 1, "expected covering readback copy batch");
        assert_eq!(imm_n, 0, "covered overlapping immediate must not also be queued into imm_jobs");
    }
}

/// Through the real `before_execute_locked` + `readback_after_execute_with` path, a refused
/// GPU-view tile linked in a submit that needs no GPU `Wait` (`s.value == 0`) still advances
/// `RAN_BEHIND`'s `link_epoch`, so its immediate lands; if another submit relinks `w` to a
/// different CPU source before `readback_after_execute_with`, the stale immediate is dropped.
#[test]
fn ran_behind_records_link_epoch_without_gpu_wait_and_drops_on_relink() {
    unsafe {
        let Some(iv) = IsolatedViews::new(4) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if iv.state.lock().unwrap().as_ref().unwrap().rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, a, b) = (iv.w, iv.c, iv.c + TILE);
        iv.commit(0, 2);
        std::ptr::write_bytes(a as *mut u8, 0x11, TILE);
        std::ptr::write_bytes(b as *mut u8, 0x22, TILE);
        let q = iv.title.clone();
        let q_raw = q.as_raw() as usize;

        // Prepare `q` while `NO_TILES` refuses `w`: `w` links to `a` with `s.value == 0`, so
        // `before_execute_locked` takes the no-GPU-Wait path and still records `link_epoch`.
        {
            let _no_tiles = NoTilesGuard::on();
            iv.state.lock().unwrap().as_mut().unwrap().asks.push(w);
            let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
            let mut look = None;
            let outcome = before_execute_locked(
                &iv.state,
                &q,
                &[],
                PAGE,
                q_raw,
                std::time::Instant::now(),
                None,
                &mut look,
                &mut uploads,
                &mut timing,
            );
            let _ = timing.finish();
            drop(uploads.take());
            assert_eq!(outcome, PreparationOutcome::Ready);
        }
        {
            let g = iv.state.lock().unwrap();
            let s = g.as_ref().unwrap();
            assert_eq!(s.value, 0, "expected no GPU wait needed on refused tile");
            assert_eq!(s.mirror_src.get(&w), Some(&a));
            assert_eq!(ran_behind_for(q_raw), Some((s.generation, 0, s.link_epoch)));
        }

        let drain_imms = |state: &Mutex<Option<State>>, rb: &Arc<SharedReadbacks>| {
            let t0 = std::time::Instant::now();
            while !rb.lock().unwrap().imm_jobs.is_empty() {
                assert!(settle_readbacks_with(state, rb, Drain::TitleDone, 2000, None));
                assert!(t0.elapsed() < std::time::Duration::from_secs(5), "immediate job did not finish");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        // Immediate on the refused tile must land at `a + 0x100`.
        super::super::super::queue_submit::with(q_raw, || {
            readback_after_execute_with(&iv.state, &q, &[], &[(w + 0x100, 0x1122_3344_5566_7788, 8)]);
        });
        drain_imms(&iv.state, &iv.rb);
        assert_eq!(*((a + 0x100) as *const u64), 0x1122_3344_5566_7788);

        // Relinking `w` to `b` without re-preparing `q` drops a subsequent `q` immediate.
        {
            let mut g = iv.state.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.drop_mirror(w);
            s.link_mirror(w, b);
        }
        super::super::super::queue_submit::with(q_raw, || {
            readback_after_execute_with(&iv.state, &q, &[], &[(w + 0x100, 0xDEAD_BEEF_CAFE_BABE, 8)]);
        });
        drain_imms(&iv.state, &iv.rb);
        assert!(
            std::slice::from_raw_parts(b as *const u8, TILE).iter().all(|&x| x == 0x22),
            "stale immediate landed in B through readback_after_execute_with"
        );
        assert_eq!(iv.state.lock().unwrap().as_ref().unwrap().counts.imm_dropped, 1);
    }
}

/// Whole-tile CPU source decommit (`source_decommitted_in` covering `[t, t + TILE)`) keeps
/// `mirror_src[w]` intact but advances `w`'s binding epoch even when `w` has no mapped pool
/// entry, dropping stale immediates both between execution and record and between record and
/// landing. A partial (4 KiB) decommit on page 3 does NOT bump the tile's binding epoch, so
/// an immediate for page 0 on a refused view still lands.
#[test]
fn whole_tile_source_decommit_drops_immediates_while_partial_decommit_keeps_other_pages() {
    unsafe {
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        std::ptr::write_bytes(c as *mut u8, 0x11, TILE);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        let drain_imms = |s: &mut State| {
            let t0 = std::time::Instant::now();
            while !s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < std::time::Duration::from_secs(5), "immediate job did not finish");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        // Case 1: whole-tile decommit + recommit + new pool tile between Q1 execution and Q1
        // record while the link `w -> c` stays unchanged.
        v.s.asks.push(w);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);
        assert_eq!(v.s.mirror_src.get(&w), Some(&c));
        assert!(v.s.mapped.contains_key(&w));

        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        v.commit(0, 1);
        std::ptr::write_bytes(c as *mut u8, 0x22, TILE);
        // Q2 materializes a fresh pool entry for the same `c` under the unchanged link.
        let _ = v.s.before_execute_on(&q2, &[c], PAGE);
        assert_eq!(v.s.mirror_src.get(&w), Some(&c));
        assert!(v.s.mapped.get(&w).is_some_and(|e| e.src == c));

        v.s.after_execute(&q1, &[], &[(w + 0x100, 0xDEAD_BEEF_1111_2222, 8)]);
        drain_imms(&mut v.s);
        assert!(
            std::slice::from_raw_parts(c as *const u8, TILE).iter().all(|&b| b == 0x22),
            "stale immediate landed after whole-tile decommit+recommit between execution and record"
        );
        assert_eq!(v.s.counts.imm_dropped, 1);

        // Case 2: `w` refused (`gen == 0`), whole-tile decommit + recommit with new bytes
        // between record and landing.
        v.s.drop_mirror(w);
        let _ = v.s.flush_parked();
        settle_quarantined(&mut v.s);
        {
            let _no_tiles = NoTilesGuard::on();
            v.s.asks.push(w);
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
        }
        assert_eq!(v.s.mirror_src.get(&w), Some(&c));
        assert!(!v.s.mapped.contains_key(&w));

        let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
        let _unblock = SignalOnDrop(gate.clone(), 1);
        q1.Wait(&gate, 1).expect("gate q1");
        v.s.after_execute(&q1, &[], &[(w + 0x200, 0xCAFE_BABE_3333_4444, 8)]);

        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        v.commit(0, 1);
        std::ptr::write_bytes(c as *mut u8, 0x33, TILE);
        gate.Signal(1).expect("release gate");
        drain_imms(&mut v.s);
        assert!(
            std::slice::from_raw_parts(c as *const u8, TILE).iter().all(|&b| b == 0x33),
            "stale gen-0 immediate landed after whole-tile decommit+recommit between record and landing"
        );
        assert_eq!(v.s.counts.imm_dropped, 2);

        // Case 3: partial decommit of page 3 between execution and record on refused `w`:
        // an immediate for page 0 must STILL land at `c + 0x100`.
        {
            let _no_tiles = NoTilesGuard::on();
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
        }
        v.s.source_decommitted_in(c + 3 * PAGE, PAGE);
        assert_ne!(VirtualFree((c + 3 * PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
        v.s.after_execute(&q1, &[], &[(w + 0x100, 0x5566_7788_99AA_BBCC, 8)]);
        drain_imms(&mut v.s);
        assert_eq!(
            *((c + 0x100) as *const u64),
            0x5566_7788_99AA_BBCC,
            "partial decommit of page 3 wrongly dropped an immediate targeting page 0"
        );
        assert_eq!(v.s.counts.imm_dropped, 2);
    }
}

/// An immediate recorded on a refused GPU-view tile (`gen == 0`) must still land at the new
/// CPU address `to` when `retarget(whole = true)` moves the page before landing — both while
/// `w` remains refused (no entry) and when a mapped entry over `to` is created before landing.
#[test]
fn immediate_on_refused_view_lands_at_new_address_after_whole_retarget() {
    unsafe {
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, a, b) = (v.w, v.c, v.c + TILE);
        v.commit(0, 2);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        let drain_imms = |s: &mut State| {
            let t0 = std::time::Instant::now();
            while !s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < std::time::Duration::from_secs(5), "immediate job did not finish");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        for materialize_before_land in [false, true] {
            v.s.drop_mirror(w);
            let _ = v.s.flush_parked();
            settle_quarantined(&mut v.s);
            std::ptr::write_bytes(a as *mut u8, 0x11, TILE);
            std::ptr::write_bytes(b as *mut u8, 0x00, TILE);

            {
                let _no_tiles = NoTilesGuard::on();
                v.s.asks.push(w);
                let _ = v.s.before_execute_on(&q1, &[], PAGE);
            }
            assert_eq!(v.s.mirror_src.get(&w), Some(&a));
            assert!(!v.s.mapped.contains_key(&w));

            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            q1.Wait(&gate, 1).expect("gate q1");
            let val = if materialize_before_land { 0xCAFE_1111_2222_3333u64 } else { 0xBEEF_4444_5555_6666u64 };
            v.s.after_execute(&q1, &[], &[(w + 0x100, val, 8)]);

            // Whole-page move A -> B while the immediate is still gated in flight.
            std::ptr::copy_nonoverlapping(a as *const u8, b as *mut u8, TILE);
            v.s.retarget(w, a, b, true);
            assert_eq!(v.s.mirror_src.get(&w), Some(&b));

            if materialize_before_land {
                v.s.no_memory = None;
                let _ = v.s.before_execute_on(&q2, &[b], PAGE);
                assert!(v.s.mapped.get(&w).is_some_and(|e| e.src == b), "expected late entry over B");
            } else {
                assert!(!v.s.mapped.contains_key(&w), "w should remain refused");
            }

            gate.Signal(1).expect("open gate");
            drain_imms(&mut v.s);
            assert_eq!(
                *((b + 0x100) as *const u64),
                val,
                "materialize={materialize_before_land}: gen-0 immediate did not land at moved address B after retarget(whole)"
            );
        }
    }
}

/// On the real `before_execute_locked` Wait path (`s.value > 0` requiring a GPU `Wait`),
/// `record_ran_behind` must publish `s.link_epoch` (not 0), so an immediate targeting a linked
/// GPU view in that submit lands instead of being dropped.
#[test]
fn before_execute_wait_path_records_link_epoch_so_view_immediate_lands() {
    unsafe {
        let Some(iv) = IsolatedViews::new(4) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if iv.state.lock().unwrap().as_ref().unwrap().rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, a) = (iv.w, iv.c);
        iv.commit(0, 2);
        std::ptr::write_bytes(a as *mut u8, 0x33, TILE);
        let q = iv.title.clone();
        let q_raw = q.as_raw() as usize;

        // Ask for `w` with tiles enabled so `before_execute_locked` maps a tile (`s.value > 0`)
        // and takes the GPU `Wait` branch (`record_ran_behind(q, generation, value, link_epoch)`).
        iv.state.lock().unwrap().as_mut().unwrap().asks.push(w);
        let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
        let mut look = None;
        let outcome = before_execute_locked(
            &iv.state,
            &q,
            &[a],
            PAGE,
            q_raw,
            std::time::Instant::now(),
            None,
            &mut look,
            &mut uploads,
            &mut timing,
        );
        let _ = timing.finish();
        drop(uploads.take());
        assert_eq!(outcome, PreparationOutcome::Ready);

        let (state_gen, state_val, state_epoch) = {
            let g = iv.state.lock().unwrap();
            let s = g.as_ref().unwrap();
            assert!(s.value > 0, "expected Wait path with s.value > 0");
            assert!(s.link_epoch > 0, "expected non-zero link_epoch after linking w");
            assert_eq!(ran_behind_for(q_raw), Some((s.generation, s.value, s.link_epoch)));
            (s.generation, s.value, s.link_epoch)
        };
        assert!(state_gen > 0 && state_val > 0 && state_epoch > 0);

        super::super::super::queue_submit::with(q_raw, || {
            readback_after_execute_with(&iv.state, &q, &[], &[(w + 0x100, 0x7788_99AA_BBCC_DDEE, 8)]);
        });
        let t0 = std::time::Instant::now();
        while !iv.rb.lock().unwrap().imm_jobs.is_empty() {
            assert!(settle_readbacks_with(&iv.state, &iv.rb, Drain::TitleDone, 2000, None));
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "immediate job did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(
            *((a + 0x100) as *const u64),
            0x7788_99AA_BBCC_DDEE,
            "Wait-path immediate to linked GPU view was dropped"
        );
        assert_eq!(iv.state.lock().unwrap().as_ref().unwrap().counts.imm_dropped, 0);
    }
}

/// A gen-0 immediate whose tile later receives a new mapped entry for the SAME CPU source `c`
/// after a whole-tile decommit+recommit (changing the binding epoch) must be dropped by the
/// mapped-entry `same_epoch()` check in `store_imm`.
#[test]
fn immediate_dropped_when_late_entry_has_same_source_but_changed_epoch() {
    unsafe {
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        std::ptr::write_bytes(c as *mut u8, 0x11, TILE);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        {
            let _no_tiles = NoTilesGuard::on();
            v.s.asks.push(w);
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
        }
        assert_eq!(v.s.mirror_src.get(&w), Some(&c));
        assert!(!v.s.mapped.contains_key(&w));

        let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
        let _unblock = SignalOnDrop(gate.clone(), 1);
        q1.Wait(&gate, 1).expect("gate q1");
        v.s.after_execute(&q1, &[], &[(w + 0x100, 0xDEAD_BEEF_CAFE_0001, 8)]);

        // Whole-tile decommit + recommit advances `mirror_link_epoch[w]`, then Q2 creates a
        // late mapped entry for `w` over the same CPU address `c` before Q1's immediate lands.
        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        v.commit(0, 1);
        std::ptr::write_bytes(c as *mut u8, 0x44, TILE);
        v.s.no_memory = None;
        let _ = v.s.before_execute_on(&q2, &[c], PAGE);
        assert!(v.s.mapped.get(&w).is_some_and(|e| e.src == c && e.gen != 0));

        gate.Signal(1).expect("open gate");
        let t0 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            std::slice::from_raw_parts(c as *const u8, TILE).iter().all(|&b| b == 0x44),
            "stale gen-0 immediate landed through late mapped entry with same source after epoch change"
        );
        assert_eq!(v.s.counts.imm_dropped, 1);
    }
}

/// An immediate recorded with a live mapped entry (`gen != 0`) must still be dropped when the
/// CPU source is decommitted in two halves (neither half is a whole-tile decommit, so the
/// link epoch stays unchanged while all 16 pages hole and `w` leaves `mapped`) and recommitted
/// before landing — both when `w` has no mapped entry at landing (`gen == 0` no-entry branch)
/// and when another queue's submit rematerializes a fresh entry with a new `gen` (`gen == 0`
/// late-entry branch).
#[test]
fn immediate_recorded_with_live_entry_is_dropped_after_two_half_decommits() {
    unsafe {
        for materialize_before_land in [false, true] {
            let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
            if v.s.rbq.is_none() {
                return crate::gpu::recomp::runner::skip_test("no async readback queue");
            }
            let (w, c) = (v.w, v.c);
            v.commit(0, 1);
            std::ptr::write_bytes(c as *mut u8, 0x11, TILE);
            let q1 = v.title.clone();

            v.s.asks.push(w);
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
            let gen_before = v.s.mapped.get(&w).expect("live mapped entry").gen;
            assert!(gen_before != 0 && v.s.mapped[&w].src == c);
            let epoch_before = v.s.mirror_link_epoch[&w];

            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            q1.Wait(&gate, 1).expect("gate q1");
            v.s.after_execute(&q1, &[], &[(w + 0x100, 0xDEAD_BEEF_CAFE_0002, 8)]);

            // Decommit the 64 KiB tile in two 32 KiB halves: `mirror_link_epoch[w]` is unchanged,
            // `w` leaves `mapped` (all 16 pages holed), and `mirror_src[w] == c` stays live.
            v.s.source_decommitted_in(c, TILE / 2);
            assert_ne!(VirtualFree(c as *mut c_void, TILE / 2, MEM_DECOMMIT), 0);
            v.s.source_decommitted_in(c + TILE / 2, TILE / 2);
            assert_ne!(VirtualFree((c + TILE / 2) as *mut c_void, TILE / 2, MEM_DECOMMIT), 0);
            assert_eq!(v.s.mirror_link_epoch[&w], epoch_before, "partial halves must not bump link epoch");
            assert!(!v.s.mapped.contains_key(&w), "all-holed tile should leave mapped");
            assert_eq!(v.s.mirror_src.get(&w), Some(&c));

            v.commit(0, 1);
            std::ptr::write_bytes(c as *mut u8, 0x55, TILE);

            if materialize_before_land {
                let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");
                let dirty: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| c + o).collect();
                let _ = v.s.before_execute_on(&q2, &dirty, PAGE);
                assert!(
                    v.s.mapped.get(&w).is_some_and(|e| e.src == c && e.gen != 0 && e.gen != gen_before),
                    "expected fresh mapped entry with new gen for w"
                );
                assert_eq!(v.s.mirror_link_epoch[&w], epoch_before, "rematerializing must keep link epoch");
            }

            gate.Signal(1).expect("open gate");
            let t0 = std::time::Instant::now();
            while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = v.s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < std::time::Duration::from_secs(5));
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(
                std::slice::from_raw_parts(c as *const u8, TILE).iter().all(|&b| b == 0x55),
                "materialize={materialize_before_land}: stale live-gen immediate landed after two-half decommit+recommit"
            );
            assert_eq!(v.s.counts.imm_dropped, 1);
        }
    }
}
