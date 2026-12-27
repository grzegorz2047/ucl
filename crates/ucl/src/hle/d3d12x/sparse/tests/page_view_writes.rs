use super::*;

/// `IMM_NAMING` off/on deduplication, non-view rejection, and clearing `IMM_TILES` when a GPU
/// view reservation is released so a reused VA is not permanently barred from page views.
#[test]
fn imm_naming_deduplicates_ignores_non_views_and_clears_on_view_release() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
    const CHILD: &str = "UCL_TEST_IMM_NAMING_RELEASE_CHILD";
    const MEM_64K_PAGES: u32 = 0x2040_0000;
    const PAGE_GRAPHICS_NOACCESS: u32 = 0x800;

    if std::env::var_os(CHILD).is_some() {
        unsafe {
            let Some(u) = crate::gpu::uma::get() else {
                return crate::gpu::recomp::runner::skip_test("no UMA");
            };
            if !(0..u.shader_windows()).any(|k| u.is_view_window(k)) {
                return crate::gpu::recomp::runner::skip_test("no view windows");
            }
            // Unique size (`37 * TILE`) so `mirrors::would_pair` cannot collide with another allocation.
            let cpu_sz = 37 * TILE;
            let cpu = crate::hle::kernelx::VirtualAlloc(
                std::ptr::null(),
                cpu_sz,
                MEM_RESERVE | MEM_64K_PAGES,
                PAGE_READWRITE,
            ) as usize;
            let gpu = crate::hle::kernelx::VirtualAlloc(
                std::ptr::null(),
                cpu_sz,
                MEM_RESERVE | MEM_64K_PAGES,
                PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS,
            ) as usize;
            assert_ne!(cpu, 0, "CPU view reservation failed");
            assert_ne!(gpu, 0, "GPU view reservation failed");
            assert!(u.is_view(gpu), "GPU view reservation {gpu:#x} must land in a view window");
            assert!(super::super::super::gpu_view_demand::is_view(gpu as u64));

            note_imm_tiles(gpu + 0x80, 8);
            note_imm_tiles(gpu + TILE + 0x10, 4);
            assert!(is_imm_tile(gpu) && is_imm_tile(gpu + TILE));

            // Release the GPU view: `kernelx::VirtualFree` calls `forget_imm_tiles` before `view_release`.
            assert_ne!(crate::hle::kernelx::VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE), 0);
            assert!(
                !is_imm_tile(gpu) && !is_imm_tile(gpu + TILE),
                "releasing a GPU view must clear its tiles from IMM_TILES so reused addresses are not barred"
            );
            assert_ne!(crate::hle::kernelx::VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE), 0);
        }
        return;
    }

    // 1) Pure/isolated check of `should_name_imm_tile` + `IMM_TILES` deduplication:
    //    - `IMM_NAMING` off: 1000 calls record 0 entries.
    //    - `IMM_NAMING` on: 1000 calls on the same cell record 1 entry; non-view address 0.
    let fake_view_va = 0x6123_0000_0000usize;
    let fake_non_view_va = 0x6124_0000_0000usize;
    forget_imm_tiles(fake_view_va, 2 * TILE);
    forget_imm_tiles(fake_non_view_va, 2 * TILE);

    for _ in 0..1000 {
        if should_name_imm_tile(false, true, 8) {
            note_imm_tiles(fake_view_va + 0x40, 8);
        }
    }
    assert!(!is_imm_tile(fake_view_va), "IMM_NAMING off must leave IMM_TILES empty");

    for _ in 0..1000 {
        if should_name_imm_tile(true, false, 8) {
            note_imm_tiles(fake_non_view_va + 0x40, 8);
        }
        if should_name_imm_tile(true, true, 8) {
            note_imm_tiles(fake_view_va + 0x40, 8);
        }
    }
    assert!(!is_imm_tile(fake_non_view_va), "address outside GPU views must never enter IMM_TILES");
    assert!(is_imm_tile(fake_view_va), "named GPU-view tile must enter IMM_TILES.all");
    {
        let g = IMM_TILES.lock().unwrap();
        let fresh_cnt = g.as_ref().map_or(0, |t| t.fresh.iter().filter(|&&w| w == fake_view_va).count());
        assert_eq!(fresh_cnt, 1, "1000 repeats on the same cell must produce exactly 1 fresh entry");
    }
    forget_imm_tiles(fake_view_va, TILE);
    assert!(!is_imm_tile(fake_view_va));

    // 2) End-to-end GPU view release via `kernelx::VirtualFree(..., MEM_RELEASE)` in a
    //    16-window child process so `u.is_view(gpu)` holds and `forget_imm_tiles` actually runs.
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "hle::d3d12x::sparse::tests::page_view_writes::imm_naming_deduplicates_ignores_non_views_and_clears_on_view_release",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env("UCL_HEAP_WINDOWS", "1")
        .env("UCL_UMA_WINDOWS", "16")
        .env("UCL_COHERENT_MB", "512")
        .output()
        .expect("spawn imm_naming child");
    let out = String::from_utf8_lossy(&output.stdout);
    let err = String::from_utf8_lossy(&output.stderr);
    for line in out.lines().filter(|l| l.starts_with("SKIPPED ")) {
        println!("{line}");
    }
    assert!(
        output.status.success() && out.contains("1 passed"),
        "imm_naming release child failed (status={:?}):\n{out}\n{err}",
        output.status.code()
    );
}

/// Immediate targeting a live page view replaces it with a pool tile in step 3 BEFORE the list
/// executes so a late `5` behind a `7` (`IMM_KEEP_MAX`) leaves `7` in CPU memory; and an
/// immediate on a tile in `again` under `NO_TILES` unmaps any view, leaves `again`, enters
/// `refused`, increments `imm_without_tile`, and still lands its value in CPU memory via `store_imm`.
#[test]
fn immediate_into_live_view_uses_pool_tile_and_keeps_max_against_late_list() {
    use std::time::{Duration, Instant};

    unsafe {
        // Part A: live view -> `note_imm_tiles` -> submit replaces view with pool tile BEFORE
        // list executes; Q2 writes 7 first, late gated Q1 writes 5 -> CPU keeps 7 even after `gpu_to_cpu`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            if v.s.rbq.is_none() {
                return crate::gpu::recomp::runner::skip_test("no async readback queue");
            }
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            std::ptr::write_bytes(c as *mut u8, 0, TILE);
            std::ptr::write_volatile((c + 0x40) as *mut u64, 3);
            let _ = v.insert_live_view(w, c);

            let q1 = v.title.clone();
            let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

            // Recording an immediate on `w + 0x40` names tile `w` in `IMM_TILES`.
            note_imm_tiles(w + 0x40, 8);
            assert!(is_imm_tile(w));

            // Prepare Q1 (step 3 replaces live view with a pool tile BEFORE Q1 runs).
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
            v.s.views_are_apart();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(!pv.live.contains_key(&w), "step 3 must replace live view with a pool tile");
                assert!(pv.leaving.is_empty());
                assert_eq!(pv.gone.len(), 1);
                assert!(v.s.mapped.contains_key(&w), "w must now be backed by a pool tile");
            }

            // Gate Q1 (late writer of 5), run Q2 (writes 7 first and lands it).
            let late_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("late gate");
            let _unblock = SignalOnDrop(late_gate.clone(), 1);
            q1.Wait(&late_gate, 1).expect("gate q1");
            v.s.after_execute(&q1, &[], &[(w + 0x40, 5, 8 | IMM_KEEP_MAX)]);

            let _ = v.s.before_execute_on(&q2, &[], PAGE);
            v.gpu_fill(&q2, 0x40, &7u64.to_le_bytes());
            v.s.after_execute(&q2, &[], &[(w + 0x40, 7, 8 | IMM_KEEP_MAX)]);

            // Drain Q2's immediate (`7`): CPU reads `7`.
            let t0 = Instant::now();
            while std::ptr::read_volatile((c + 0x40) as *const u64) != 7 {
                let _ = v.s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < Duration::from_secs(5), "Q2's 7 did not land");
                std::thread::sleep(Duration::from_millis(1));
            }

            // Now Q1's late `5` runs on the pool tile (not the old view) and lands through `store_imm`.
            late_gate.Signal(1).expect("signal late gate");
            v.gpu_fill(&q1, 0x40, &5u64.to_le_bytes());
            let t1 = Instant::now();
            while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = v.s.drain_readbacks(Drain::TitleDone);
                assert!(t1.elapsed() < Duration::from_secs(5), "Q1's late 5 did not drain");
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(
                std::ptr::read_volatile((c + 0x40) as *const u64),
                7,
                "late 5 must not overwrite 7 in CPU memory"
            );
            // Confirm Q1's GPU write of `5` hit the pool tile and NEVER touched the old
            // view's backing tile (which still holds its initial `3` when read back).
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 0x40, 8), 5u64.to_le_bytes());
            assert!(v.s.wait_for(v.s.value));
            ctrl.gpu_to_cpu();
            assert_eq!(
                std::ptr::read_volatile((c + 0x40) as *const u64),
                3,
                "old unmapped view tile must remain untouched by Q1's late write of 5"
            );
            forget_imm_tiles(w, TILE);
            super::super::super::queue_submit::release(q2.as_raw() as usize, || 0);
        }

        // Part B: `w` in `again` + named by an immediate + `NO_TILES`:
        //         view unmapped, out of `again`/`emptied`, in `refused`, `imm_without_tile == 1`,
        //         and the immediate value still lands in CPU memory via `store_imm`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            if v.s.rbq.is_none() {
                return crate::gpu::recomp::runner::skip_test("no async readback queue");
            }
            let _ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w, c0, c1) = (v.w, v.c, v.c + TILE);
            std::ptr::write_bytes(c1 as *mut u8, 0, TILE);
            let _ = v.insert_live_view(w, c0);
            v.s.retarget(w, c0, c1, true);
            assert!(v.s.page_views.as_ref().unwrap().again.contains(&w));
            assert!(v.s.page_views.as_ref().unwrap().leaving.contains_key(&w));

            note_imm_tiles(w + 0x20, 8);
            let tq = v.title.clone();
            {
                let _no = NoTilesGuard::on();
                let _ = v.s.before_execute_on(&tq, &[], PAGE);
            }
            v.s.views_are_apart();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(!pv.live.contains_key(&w));
                assert!(!pv.leaving.contains_key(&w));
                assert!(!pv.again.contains(&w), "named immediate tile with NO_TILES must leave again");
                assert!(!pv.emptied.contains(&w));
                assert_eq!(pv.counts.imm_without_tile, 1);
                assert!(v.s.refused.contains(&w));
                assert!(is_imm_tile(w));
            }
            v.s.after_execute(&tq, &[], &[(w + 0x20, 0xCAFE_BEEF, 8)]);
            let t0 = Instant::now();
            while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = v.s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(
                std::ptr::read_volatile((c1 + 0x20) as *const u64),
                0xCAFE_BEEF,
                "immediate on refused tile must still land in CPU memory"
            );
            forget_imm_tiles(w, TILE);
        }
    }
}

/// Page-view GPU write notices:
/// 1. Copy into a live view emits a notes-only `ImmJob` waiting on `fences.0` (not before gate).
/// 2. View retired between execute and `prepare_after_execute` (`leaving`) still notifies `c`.
/// 3. `notify_views_in_range` (`readback_now`) calls `title_textures::gpu_wrote`.
/// 4. Q1 prepared while view live, Q2 replaces view with pool tile, Q1's fill goes to `c` ->
///    0 copies, 1 note for `c` after `fences.0`; next submit uploads the new bytes into the pool tile.
/// 5. `w` shows `c1` (unmapped `U1`), then `c2` (unmapped `U2`), marks open:
///    `ran_behind < U1` -> notes for `c1` & `c2`; `U1 <= ran_behind < U2` -> only `c2`; `>= U2` -> none.
#[test]
fn view_write_notices_wait_for_fence_handle_retired_and_replaced_views_and_scan_all_gone_batches() {
    use std::time::{Duration, Instant};

    unsafe {
        let _refresh = super::super::super::title_textures::hold_refresh_for_test();
        // 1, 2, 3) Live view (notes-only plan behind gate), retired (`leaving`) view, and `readback_now`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            if v.s.rbq.is_none() {
                return crate::gpu::recomp::runner::skip_test("no async readback queue");
            }
            let _ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w0, c0) = (v.w, v.c);
            let (w1, c1) = (v.w + TILE, v.c + TILE);
            super::super::super::title_textures::forget_known_in(c0, 2 * TILE);

            let _ = v.insert_live_view(w0, c0);
            let tq = v.title.clone();
            let _ = v.s.before_execute_on(&tq, &[], PAGE);

            // Gate title queue so `fences.0` does not complete yet.
            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("notice gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            tq.Wait(&gate, 1).expect("gate title");

            // Copy into live view `w0` (no pool tile, no immediates -> notes-only plan).
            v.s.after_execute(&tq, &[(w0 + 0x100, 0x200)], &[]);
            {
                let rq = v.s.readbacks.lock().unwrap();
                assert!(rq.rb_jobs.is_empty(), "live view write needs no pool-tile readback copy");
                assert_eq!(rq.imm_jobs.len(), 1, "notes-only plan must not be dropped by early returns");
                assert!(rq.imm_jobs[0].writes.is_empty());
                assert_eq!(rq.imm_jobs[0].notes, vec![(w0 + 0x100, c0 + 0x100, 0x200)]);
            }
            let _ = v.s.drain_readbacks(Drain::Finished);
            assert!(
                super::super::super::title_textures::known_in(c0, TILE).is_empty(),
                "notice must wait for fences.0, not fire before GPU completion"
            );

            gate.Signal(1).expect("signal gate");
            let t0 = Instant::now();
            while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = v.s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(
                super::super::super::title_textures::known_in(c0, TILE),
                vec![(c0 + 0x100, 0x200)],
                "notice must land in title_textures::KNOWN after fences.0"
            );
            super::super::super::title_textures::forget_known_in(c0, TILE);

            // View retired (`live -> leaving`) between execute and `prepare_after_execute`.
            let _ = v.insert_live_view(w1, c1);
            let _ = v.s.before_execute_on(&tq, &[], PAGE);
            v.s.retire_view(w1);
            assert!(v.s.page_views.as_ref().unwrap().leaving.contains_key(&w1));
            v.s.after_execute(&tq, &[(w1 + 0x40, 0x80)], &[]);
            let t1 = Instant::now();
            while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = v.s.drain_readbacks(Drain::TitleDone);
                assert!(t1.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(super::super::super::title_textures::known_in(c1, TILE), vec![(c1 + 0x40, 0x80)]);
            super::super::super::title_textures::forget_known_in(c1, TILE);

            // `finish_readback_now` (the tail of `readback_now_locked`) notifies views in range.
            let _ = v.s.finish_readback_now(w0 + 0x200, 0x100);
            assert_eq!(super::super::super::title_textures::known_in(c0, TILE), vec![(c0 + 0x200, 0x100)]);
            super::super::super::title_textures::forget_known_in(c0, 2 * TILE);

            // Synchronous copy-back path (`rbq = None`) also delivers view write notices.
            v.s.rbq = None;
            let _ = v.s.before_execute_on(&tq, &[], PAGE);
            v.s.after_execute(&tq, &[(w0 + 0x300, 0x80)], &[]);
            assert_eq!(
                super::super::super::title_textures::known_in(c0, TILE),
                vec![(c0 + 0x300, 0x80)],
                "synchronous after_execute path (rbq = None) must emit gpu_wrote for page views"
            );
            super::super::super::title_textures::forget_known_in(c0, 2 * TILE);
        }

        // 4) Q1 prepared while view live (`0x11`), Q2 replaces view with pool tile, Q1's fill
        //    goes to `c` (`0x88`): Q1's after-execute produces 0 copies and 1 note for `c`
        //    after `fences.0`; next submit scanning `c` updates the pool tile to `0x88`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            if v.s.rbq.is_none() {
                return crate::gpu::recomp::runner::skip_test("no async readback queue");
            }
            let _ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            std::ptr::write_bytes(c as *mut u8, 0x11, TILE);
            super::super::super::title_textures::forget_known_in(c, TILE);

            let q1 = v.title.clone();
            let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

            let _ = v.insert_live_view(w, c);
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
            let q1_ran_behind = v.s.waited.get(&(q1.as_raw() as usize)).copied().unwrap_or(0);

            // Q2 replaces `w`'s view with a pool tile (unmapped at U > q1_ran_behind; pool tile filled with 0x11).
            let tiles = v.s.buffer_tiles(w, TILE);
            assert_eq!(tiles.len(), 1);
            let _ = v.s.before_execute_on(&q2, &[], PAGE);
            assert!(v.s.page_views.as_ref().unwrap().gone[0].unmapped > q1_ran_behind);
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x11));

            // Q1's fill wrote `0x88` into `c` through the old view; gate Q1 before its after-execute.
            std::ptr::write_bytes(c as *mut u8, 0x88, 256);
            let q1_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("q1 gate");
            let _unblock = SignalOnDrop(q1_gate.clone(), 1);
            q1.Wait(&q1_gate, 1).expect("gate q1");
            v.s.after_execute(&q1, &[(w, 256)], &[]);
            {
                let rq = v.s.readbacks.lock().unwrap();
                assert!(rq.rb_jobs.is_empty(), "Q1 must skip pool-tile copy (not_before > q1_ran_behind)");
                assert_eq!(v.s.counts.early_copy_view, 1);
                assert_eq!(rq.imm_jobs.len(), 1);
                assert_eq!(rq.imm_jobs[0].notes, vec![(w, c, 256)]);
            }
            assert!(super::super::super::title_textures::known_in(c, TILE).is_empty());

            q1_gate.Signal(1).expect("signal q1 gate");
            let t0 = Instant::now();
            while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                let _ = v.s.drain_readbacks(Drain::TitleDone);
                assert!(t0.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            let known = super::super::super::title_textures::known_in(c, TILE);
            assert_eq!(known, vec![(c, 256)]);
            super::super::super::title_textures::forget_known_in(c, TILE);

            // Feed the noticed page into the next submit's dirty list -> pool tile gets `0x88`.
            let dirty_pages: Vec<usize> = known
                .into_iter()
                .flat_map(|(a, n)| ((a & !(PAGE - 1))..a + n).step_by(PAGE))
                .collect();
            v.submit(&dirty_pages);
            assert!(
                v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x88),
                "next submit after notice must upload Q1's new bytes into Q2's pool tile"
            );
            super::super::super::queue_submit::release(q2.as_raw() as usize, || 0);
        }

        // 5) `w` shows `c1` (unmapped `U1`), then `c2` (unmapped `U2`), marks open:
        //    `ran_behind < U1` -> notes for BOTH `c1` and `c2`;
        //    `U1 <= ran_behind < U2` -> ONLY `c2`;
        //    `ran_behind >= U2` -> NONE.
        //    Also verify moved `mirror_src[w] == c3` adds `c3` cleanly (deduplicated).
        {
            let Some(mut v) = Views::new(6) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 3);
            let (w, c1, c2, c3) = (v.w, v.c, v.c + TILE, v.c + 2 * TILE);

            let _ = v.insert_live_view(w, c1);
            v.s.drop_mirror(w);
            assert_eq!(v.s.flush_views(), 1);
            let u1 = v.s.value;
            assert!(v.s.wait_for(u1));

            let _ = v.insert_live_view(w, c2);
            v.s.drop_mirror(w);
            assert_eq!(v.s.flush_views(), 1);
            let u2 = v.s.value;
            assert!(u2 > u1);
            assert!(v.s.wait_for(u2));
            assert_eq!(v.s.page_views.as_ref().unwrap().gone.len(), 2);

            let range = [(w + 0x80, 0x100)];
            let notes_before_u1 = v.s.collect_view_write_notes(&range, u1 - 1);
            assert_eq!(
                notes_before_u1,
                vec![(w + 0x80, c1 + 0x80, 0x100), (w + 0x80, c2 + 0x80, 0x100)],
                "ran_behind < U1 must collect notes for both c1 and c2 without stopping at first match"
            );
            let notes_between = v.s.collect_view_write_notes(&range, u1);
            assert_eq!(
                notes_between,
                vec![(w + 0x80, c2 + 0x80, 0x100)],
                "U1 <= ran_behind < U2 must collect note only for c2"
            );
            let notes_after_u2 = v.s.collect_view_write_notes(&range, u2);
            assert!(notes_after_u2.is_empty(), "ran_behind >= U2 must collect no notes");

            // Link `w` to moved page `c3` while batch 2 (`c2`, `U2`) is still in `gone`:
            // `ran_behind == u1` must emit both `c2` and `c3` (deduplicated).
            v.s.link_mirror(w, c3);
            let mut notes_moved = v.s.collect_view_write_notes(&range, u1);
            notes_moved.sort_unstable();
            let mut want = vec![(w + 0x80, c2 + 0x80, 0x100), (w + 0x80, c3 + 0x80, 0x100)];
            want.sort_unstable();
            assert_eq!(notes_moved, want, "differing mirror_src[w] must also be noticed");
        }
    }
}

/// Tracked GPU write still queued when its view is replaced by a pool tile:
/// Q1 is gated before its fill, `after_execute` runs while the view is still live, Q2 names
/// the tile and replaces the view with pool tile P, then Q1 is released so its fill lands only
/// in P. On landing, `land_finished_readbacks` detects `ran_behind < not_before`, reads back
/// from P via `readback_ranges(..., false)` (preserving newer CPU writes in other chunks),
/// increments `late_pool_readback`, delivers Q1's bytes to CPU `c`, and emits `gpu_wrote`.
/// Also verifies that a tile still in `pending`/`to_zero`/`fill` is skipped safely.
#[test]
fn tracked_write_into_view_replaced_by_pool_tile_before_execution_lands_via_readback_ranges() {
    use std::time::{Duration, Instant};

    unsafe {
        let _refresh = super::super::super::title_textures::hold_refresh_for_test();
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let _ctrl = v.attach_fake_gpu();
        v.commit(0, 2);
        let (w0, c0) = (v.w, v.c);
        let (w1, c1) = (v.w + TILE, v.c + TILE);
        std::ptr::write_bytes(c0 as *mut u8, 0x11, TILE);
        std::ptr::write_bytes(c1 as *mut u8, 0x22, TILE);
        super::super::super::title_textures::forget_known_in(c0, 2 * TILE);

        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        // Insert live view `w0 -> c0` and prepare Q1 while `w0` is still live.
        let _ = v.insert_live_view(w0, c0);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);

        // Gate Q1 before its GPU fill of `0x77` into `[w0 + 0x100, w0 + 0x200)` so the fill
        // has NOT started on the GPU when Q1's `after_execute` runs.
        let q1_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("q1 gate");
        let _unblock = SignalOnDrop(q1_gate.clone(), 1);
        q1.Wait(&q1_gate, 1).expect("gate q1");

        // Record Q1's copy of `0x77` (256 bytes) into `w0 + 0x100` (queued behind `q1_gate`).
        let mut up_d = buffer_desc(256);
        up_d.Flags = D3D12_RESOURCE_FLAG_NONE;
        let mut up: Option<ID3D12Resource> = None;
        v.dev
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &up_d,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .expect("upload buf");
        let up = up.expect("upload buf");
        let mut up_ptr = std::ptr::null_mut();
        up.Map(0, None, Some(&mut up_ptr)).expect("map");
        std::ptr::write_bytes(up_ptr as *mut u8, 0x77, 256);
        up.Unmap(0, None);
        let q1_alloc: ID3D12CommandAllocator = v.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let q1_list: ID3D12GraphicsCommandList =
            v.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &q1_alloc, None).expect("list");
        q1_list.CopyBufferRegion(&v.buf, 0x100, &up, 0, 256);
        q1_list.Close().expect("close");
        let q1_cmd: ID3D12CommandList = q1_list.cast().expect("cmd");
        super::super::super::real::native_queue_execute(&q1, &q1_cmd);

        // Q1's after_execute runs while `w0` is STILL live: 0 rb_jobs, 1 notes-only imm_job.
        v.s.after_execute(&q1, &[(w0 + 0x100, 256)], &[]);
        {
            let rq = v.s.readbacks.lock().unwrap();
            assert!(rq.rb_jobs.is_empty());
            assert_eq!(rq.imm_jobs.len(), 1);
        }

        // Now an immediate names `w0` and Q2 submits: step 3 replaces live view `w0` with pool
        // tile P (`not_before > q1_ran_behind`) and uploads `0x11` from `c0` into P.
        note_imm_tiles(w0 + 0x40, 8);
        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        assert!(v.s.mapped.contains_key(&w0));
        assert!(v.s.wait_for(v.s.value));

        // Make a newer CPU write in chunk `[0x140..0x180)` BEFORE Q1 lands: `readback_ranges`
        // with `gpu_written = false` must keep this newer CPU chunk intact while landing `0x77`
        // in the unchanged chunks `[0x100..0x140)` and `[0x180..0x200)`.
        std::ptr::write_bytes((c0 + 0x140) as *mut u8, 0xCC, 64);

        // Release Q1: its fill runs NOW against pool tile P (`0x77` lands in P, NOT in `c0`).
        q1_gate.Signal(1).expect("release q1");
        let t0 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < Duration::from_secs(5), "Q1 notice job did not land");
            std::thread::sleep(Duration::from_millis(1));
        }

        assert_eq!(v.s.page_views.as_ref().unwrap().counts.late_pool_readback, 1);
        let c0_slice = std::slice::from_raw_parts((c0 + 0x100) as *const u8, 256);
        assert!(c0_slice[0..64].iter().all(|&b| b == 0x77), "first chunk must receive Q1's fill from P");
        assert!(c0_slice[64..128].iter().all(|&b| b == 0xCC), "newer CPU write chunk must not be overwritten");
        assert!(c0_slice[128..256].iter().all(|&b| b == 0x77), "trailing chunks must receive Q1's fill from P");
        assert_eq!(
            super::super::super::title_textures::known_in(c0, TILE),
            vec![(c0 + 0x100, 256)],
            "gpu_wrote notice must arrive in KNOWN after late pool readback"
        );
        super::super::super::title_textures::forget_known_in(c0, TILE);
        forget_imm_tiles(w0, TILE);

        // Guard check: if a replacement pool tile is still in `pending` / `to_zero` / `fill`,
        // landing skips the synchronous readback so uninitialized pool bytes are never copied.
        let _ = v.insert_live_view(w1, c1);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);
        v.s.after_execute(&q1, &[(w1 + 0x100, 64)], &[]);
        assert!(v.s.new_mirror(w1, c1, 0, MirrorForce::Always));
        assert!(v.s.pending.contains(&w1) || v.s.fill.contains(&w1));
        let count_before = v.s.page_views.as_ref().unwrap().counts.late_pool_readback;
        let t1 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t1.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            v.s.page_views.as_ref().unwrap().counts.late_pool_readback,
            count_before,
            "unflushed pending/to_zero/fill pool tile must be skipped on landing"
        );
        super::super::super::title_textures::forget_known_in(c1, TILE);
        super::super::super::queue_submit::release(q2.as_raw() as usize, || 0);
    }
}

/// View write notices for post-after moves (`mirror_src[w]` changed before landing) and for
/// linked tiles without a pool tile (`again` + `emptied`, `later`, `refused`), plus the
/// non-panicking `resolve_query_data_x` check and left-out `buffer_tiles` counter.
#[test]
fn view_write_notices_cover_post_after_move_unmapped_links_and_query_or_buffer_counters() {
    use std::time::{Duration, Instant};

    unsafe {
        let _refresh = super::super::super::title_textures::hold_refresh_for_test();
        let Some(mut v) = Views::new(6) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let _ctrl = v.attach_fake();
        v.commit(0, 5);
        let (w0, w1, w2, w3) = (v.w, v.w + TILE, v.w + 2 * TILE, v.w + 3 * TILE);
        let (c0, c1, c2, c3, c4) = (v.c, v.c + TILE, v.c + 2 * TILE, v.c + 3 * TILE, v.c + 4 * TILE);
        super::super::super::title_textures::forget_known_in(c0, 5 * TILE);

        // 1) Post-after move: Q1 records a note over `w0 -> c0` while gated, then `retarget`
        //    moves `w0` to `c1` before Q1 lands -> landing notifies BOTH `c0` and `c1` and
        //    increments `moved_with_notice_open`.
        let _ = v.insert_live_view(w0, c0);
        let tq = v.title.clone();
        let _ = v.s.before_execute_on(&tq, &[], PAGE);
        let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("move gate");
        let _unblock = SignalOnDrop(gate.clone(), 1);
        tq.Wait(&gate, 1).expect("gate");
        v.s.after_execute(&tq, &[(w0 + 0x100, 0x80)], &[]);
        v.s.retarget(w0, c0, c1, true);
        gate.Signal(1).expect("sig");
        let t0 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(super::super::super::title_textures::known_in(c0, TILE), vec![(c0 + 0x100, 0x80)]);
        assert_eq!(super::super::super::title_textures::known_in(c1, TILE), vec![(c1 + 0x100, 0x80)]);
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.moved_with_notice_open, 1);
        super::super::super::title_textures::forget_known_in(c0, 2 * TILE);

        // 2) After stage for linked tiles with no pool tile:
        //    - `w1` in `again` + `emptied` whose unmap `U <= ran_behind`
        //    - `w2` linked in `later` (never mapped yet)
        //    - `w3` linked in `refused`
        let _ = v.insert_live_view(w1, c2);
        v.s.retarget(w1, c2, c3, true);
        assert_eq!(v.s.flush_views_including_again(), 2);
        let u_val = v.s.value;
        assert!(v.s.wait_for(u_val));
        assert!(v.s.page_views.as_ref().unwrap().emptied.contains(&w1));

        v.s.link_mirror(w2, c4);
        v.s.later.push_back((w2, c4));
        v.s.link_mirror(w3, c2);
        v.s.refused.insert(w3);

        let notes = v.s.collect_view_write_notes(&[(w1 + 0x40, 0x40), (w2 + 0x80, 0x40), (w3 + 0xC0, 0x40)], u_val);
        assert_eq!(
            notes,
            vec![
                (w1 + 0x40, c3 + 0x40, 0x40),
                (w2 + 0x80, c4 + 0x80, 0x40),
                (w3 + 0xC0, c2 + 0xC0, 0x40),
            ],
            "every linked tile without a pool tile must get a mirror_src write notice"
        );

        // 3) `buffer_tiles` with `NO_TILES` over a live view leaves the tile out and counts
        //    `buffer_tiles_left_out`; `check_resolve_query_not_view_in` counts the hit without
        //    panicking or poisoning the state lock.
        let _ = v.insert_live_view(w2, c4);
        {
            let _no = NoTilesGuard::on();
            let got = v.s.buffer_tiles(w2, TILE);
            assert!(got.is_empty());
        }
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.buffer_tiles_left_out, 1);

        let hits0 = RESOLVE_QUERY_VIEW_HITS.load(Ordering::Relaxed);
        let md = std::mem::ManuallyDrop::new(v);
        let (s, dev, buf, title, w_base, c_base) = (
            std::ptr::read(&md.s),
            std::ptr::read(&md.dev),
            std::ptr::read(&md.buf),
            std::ptr::read(&md.title),
            md.w,
            md.c,
        );
        let state_lock = Mutex::new(Some(s));
        let hit_n = check_resolve_query_not_view_in(&state_lock, w2 + 0x20, 16);
        assert_eq!(hit_n, 1);
        assert!(RESOLVE_QUERY_VIEW_HITS.load(Ordering::Relaxed) >= hits0 + 1);
        assert!(state_lock.lock().is_ok(), "resolve_query check must never poison STATE");
        drop(state_lock.lock().unwrap().take());
        super::super::super::queue_submit::release(title.as_raw() as usize, || 0);
        drop((dev, buf, title));
        crate::hle::kernelx::mirrors::released(c_base);
        crate::hle::kernelx::mirrors::released(w_base);
        VirtualFree(c_base as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
        VirtualFree(w_base as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
    }
}

/// `ViewBatch` coarse VA bounds (`overlaps`, `recompute_bounds` after partial drain), adaptive
/// `collect_view_write_notes` iteration for small vs large `merged` ranges, and exact parity
/// between `window_tiles_for_sorted` and `window_tiles_for`.
#[test]
fn collect_view_write_notes_batch_bounds_adaptive_walk_and_sorted_window_tiles() {
    unsafe {
        let Some(mut v) = Views::new(6) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let _ctrl = v.attach_fake();
        v.commit(0, 4);
        let (w0, c0) = (v.w, v.c);
        let (w1, c1) = (v.w + TILE, v.c + TILE);
        let (w2, c2) = (v.w + 2 * TILE, v.c + 2 * TILE);
        let (w3, c3) = (v.w + 3 * TILE, v.c + 3 * TILE);

        // Live view on w0, leaving view on w1, and a gone batch holding both w2 and w3.
        let _ = v.insert_live_view(w0, c0);
        let _ = v.insert_live_view(w1, c1);
        let _ = v.insert_live_view(w2, c2);
        let _ = v.insert_live_view(w3, c3);
        v.s.drop_mirror(w2);
        v.s.drop_mirror(w3);
        assert_eq!(v.s.flush_views(), 2);
        let u_gone = v.s.value;
        assert!(v.s.wait_for(u_gone));
        v.s.drop_mirror(w1);

        {
            let pv = v.s.page_views.as_ref().unwrap();
            assert_eq!(pv.gone.len(), 1);
            let b = &pv.gone[0];
            assert_eq!(b.min_w, w2);
            assert_eq!(b.max_w_end, w3 + TILE);
            assert!(b.overlaps(w2, w2 + 64));
            assert!(b.overlaps(w3 + 64, w3 + 128));
            assert!(!b.overlaps(w0, w2));
            assert!(!b.overlaps(w3 + TILE, w3 + 2 * TILE));
        }

        // Disjoint write range outside all active views and gone batches emits zero notes.
        let disjoint_w = v.w + 5 * TILE;
        assert!(v.s.collect_view_write_notes(&[(disjoint_w + 0x40, 0x80)], 0).is_empty());

        // Small range (tile-walk branch: merged_tiles <= active_len).
        let mut small = v.s.collect_view_write_notes(&[(w0 + 0x100, 0x80), (w2 + 0x200, 0x40)], u_gone - 1);
        small.sort_unstable();
        assert_eq!(small, vec![(w0 + 0x100, c0 + 0x100, 0x80), (w2 + 0x200, c2 + 0x200, 0x40)]);

        // Large range spanning 16 tiles (adaptive map-walk branch: merged_tiles > active_len).
        let large_range = [(w0 + 0x80, 16 * TILE)];
        let mut large = v.s.collect_view_write_notes(&large_range, u_gone - 1);
        large.sort_unstable();
        let mut expected = vec![
            (w0 + 0x80, c0 + 0x80, TILE - 0x80),
            (w1, c1, TILE),
            (w2, c2, TILE),
            (w3, c3, TILE),
        ];
        expected.sort_unstable();
        assert_eq!(large, expected, "large-range adaptive map walk must match exact overlapping views");

        // Partial batch drain updates bounds cleanly via `recompute_bounds`.
        {
            let pv = v.s.page_views.as_mut().unwrap();
            let b = &mut pv.gone[0];
            b.views.retain(|&(w, _)| w != w3);
            b.recompute_bounds();
            assert_eq!(b.min_w, w2);
            assert_eq!(b.max_w_end, w2 + TILE);
            assert!(!b.overlaps(w3, w3 + TILE));
        }
        assert!(v.s.collect_view_write_notes(&[(w3 + 0x40, 0x40)], u_gone - 1).is_empty());

        // `window_tiles_for_sorted` matches `window_tiles_for` including multiple ranges in one tile.
        let sorted_ranges = [
            (w0 + 0x10, 0x40),
            (w0 + 0x200, 0x80),
            (w1 + 0xF000, 0x2000),
            (w3 + 0x100, 0x40),
        ];
        assert_eq!(v.s.window_tiles_for_sorted(&sorted_ranges), v.s.window_tiles_for(&sorted_ranges));
    }
}

#[test]
fn land_shader_copies_env_and_range_subtraction() {
    assert!(!parse_land_shader_copies_enabled(None));
    assert!(!parse_land_shader_copies_enabled(Some("")));
    assert!(!parse_land_shader_copies_enabled(Some("0")));
    assert!(!parse_land_shader_copies_enabled(Some("false")));
    assert!(parse_land_shader_copies_enabled(Some("1")));
    assert!(parse_land_shader_copies_enabled(Some("true")));
    assert!(parse_land_shader_copies_enabled(Some("ON")));

    assert_eq!(
        subtract_sorted_ranges(&[(0x100, 0x300)], &[]),
        vec![(0x100, 0x300)]
    );
    assert_eq!(
        subtract_sorted_ranges(&[(0x100, 0x400)], &[(0x200, 0x100)]),
        vec![(0x100, 0x100), (0x300, 0x200)]
    );
    assert_eq!(
        subtract_sorted_ranges(&[(0x100, 0x200), (0x500, 0x200)], &[(0x000, 0x180), (0x280, 0x300)]),
        vec![(0x180, 0x100), (0x580, 0x180)]
    );

    let prev = TEST_LAND_SHADER_COPIES_OVERRIDE.with(|c| c.replace(Some(false)));
    {
        let due = super::super::owed_uses::wait_for_memory([]);
        assert!(due.is_some());
        keep_shader_writes(&[(TILE, 64, true)]);
        assert!(!has_shader_copy_readbacks(), "override=false must disable shader copy readbacks");
        TEST_LAND_SHADER_COPIES_OVERRIDE.with(|c| c.set(Some(true)));
        assert!(has_shader_copy_readbacks(), "override=true with shader writes must enable readbacks");
    }
    assert!(!has_shader_copy_readbacks(), "dropping Due clears shader write asks");
    TEST_LAND_SHADER_COPIES_OVERRIDE.with(|c| c.set(prev));
}

#[test]
fn shader_written_copy_lands_preserving_cpu_chunks_and_skipping_page_views() {
    use std::time::{Duration, Instant};
    unsafe {
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let _ctrl = v.attach_fake_gpu();
        v.commit(0, 2);
        let (w0, c0) = (v.w, v.c);
        let (w1, c1) = (v.w + TILE, v.c + TILE);

        // Tile w0: pool copy with 0x11 in chunk 0 [0..64) and 0x22 in chunk 1 [64..128).
        std::ptr::write_bytes(c0 as *mut u8, 0, TILE);
        std::ptr::write_bytes(c0 as *mut u8, 0x11, CHUNK);
        std::ptr::write_bytes((c0 + CHUNK) as *mut u8, 0x22, CHUNK);
        v.s.link_mirror(w0, c0);
        assert!(v.s.new_mirror(w0, c0, 0, MirrorForce::Asked), "new_mirror w0");

        // Tile w1: live page view with 0x33 in chunk 0.
        std::ptr::write_bytes(c1 as *mut u8, 0, TILE);
        std::ptr::write_bytes(c1 as *mut u8, 0x33, CHUNK);
        let _ = v.insert_live_view(w1, c1);

        let q = v.title.clone();
        let _ = v.s.before_execute_on(&q, &[], PAGE);
        let _ = v.s.wait_for(v.s.value);

        // Simulate a shader writing 0xAA to chunk 0 and 0xBB to chunk 1 of the pool copy w0.
        let mut gpu_bytes = vec![0u8; 2 * CHUNK];
        gpu_bytes[..CHUNK].fill(0xAA);
        gpu_bytes[CHUNK..].fill(0xBB);
        v.gpu_fill(&q, 0, &gpu_bytes);

        // Simulate a concurrent CPU write of 0xCC to chunk 1 after upload.
        std::ptr::write_bytes((c0 + CHUNK) as *mut u8, 0xCC, CHUNK);

        // Submit readback covering both pool copy w0 and live page view w1.
        v.s.after_execute_with_shader_copies(&q, &[], &[], &[(w0, 256), (w1, 256)]);
        {
            let rq = v.s.readbacks.lock().unwrap();
            assert_eq!(rq.rb_jobs.len(), 1, "expected exactly one async readback job");
            assert!(rq.imm_jobs.is_empty(), "shader-only copy must not enqueue ImmJob");
            let copies = &rq.rb_jobs[0].copies;
            assert!(!copies.is_empty(), "pool copy w0 must be scheduled");
            assert!(
                copies.iter().all(|&(va, _, len, _, gpu_written)| va >= w0 && va + len <= w0 + TILE && !gpu_written),
                "only pool copy w0 with gpu_written=false may be read back, got {copies:x?}"
            );
        }

        let t0 = Instant::now();
        while !v.s.readbacks.lock().unwrap().rb_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < Duration::from_secs(5), "the copy did not land");
            std::thread::sleep(Duration::from_millis(1));
        }
        let c0_chunk0 = std::slice::from_raw_parts(c0 as *const u8, CHUNK);
        let c0_chunk1 = std::slice::from_raw_parts((c0 + CHUNK) as *const u8, CHUNK);
        let c1_chunk0 = std::slice::from_raw_parts(c1 as *const u8, CHUNK);
        assert_eq!(c0_chunk0, &[0xAA; CHUNK], "shader-written chunk 0 must land in CPU page");
        assert_eq!(c0_chunk1, &[0xCC; CHUNK], "CPU-modified chunk 1 must stay the CPU's");
        assert_eq!(c1_chunk0, &[0x33; CHUNK], "page-view tile must remain untouched");
        let expected_h0 = chunk_hash(&[0xAA; CHUNK]);
        let landed_h0 = v.s.mapped[&w0].sent[0].as_deref().map(|h| h[0]);
        assert_eq!(landed_h0, Some(expected_h0), "sent hash of landed chunk 0 must update");

        // Page-view tile w1 alone must produce zero readback jobs and zero imm jobs.
        v.s.after_execute_with_shader_copies(&q, &[], &[], &[(w1, 256)]);
        {
            let rq = v.s.readbacks.lock().unwrap();
            assert!(rq.rb_jobs.is_empty(), "page view tile w1 must not be read back");
            assert!(rq.imm_jobs.is_empty(), "page view tile w1 must not enqueue ImmJob");
        }
    }
}
