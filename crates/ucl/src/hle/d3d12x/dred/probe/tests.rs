#![cfg(feature = "t-d3d12x-misc")]
use super::*;

fn poke_u32(buf: &mut [u8; SLOT_BYTES], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn poke_u64(buf: &mut [u8; SLOT_BYTES], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn probe_slot_layout_is_disjoint_and_fits() {
    assert_eq!(COUNT_AT, 16, "header must be 16 B");
    let mut prev_end = 0usize;
    let mut prev_name = "";
    for &(name, off, len) in FIELDS {
        assert_eq!(off % 4, 0, "{name} offset {off:#x} is not 4-aligned");
        assert!(len > 0 && len % 4 == 0, "{name} len {len} must be a positive multiple of 4");
        assert!(
            off >= prev_end,
            "{name} at {off:#x} overlaps previous field {prev_name} ending at {prev_end:#x}"
        );
        prev_end = off + len;
        prev_name = name;
    }
    assert!(prev_end <= SLOT_BYTES, "fields end at {prev_end:#x}, past SLOT_BYTES {SLOT_BYTES:#x}");
    assert_eq!(
        FIELDS.iter().find(|&&(n, _, _)| n == "mesh").map(|&(_, _, len)| len),
        Some(16 * CMDS)
    );
}

#[test]
fn slot_of_wraps_at_ring_slots() {
    assert_eq!(slot_of(1), 1);
    assert_eq!(slot_of(RING_SLOTS as u64), 0);
    assert_eq!(slot_of(RING_SLOTS as u64 + 5), 5);
}

#[test]
fn slot_image_marks_every_gpu_word_not_written() {
    let mut buf = slot_image();
    assert_eq!(word(&buf, 0), MAGIC);
    assert_eq!(word(&buf, RECORDED_AT), 0);
    for off in (COUNT_AT..SLOT_BYTES).step_by(4) {
        assert_eq!(word(&buf, off), NOT_WRITTEN, "word at {off:#x} not sentinel");
    }
    let p = Probe { max_primitives: 4, ..Default::default() };
    let d0 = decode(&buf, &p);
    assert_eq!(d0.count, Field::NotRecorded);
    assert_eq!(d0.args_stamp, Field::NotRecorded);
    assert_eq!(d0.recs_stamp, Field::NotRecorded);
    assert_eq!(d0.mesh_stamp, Field::NotRecorded);
    assert_eq!(d0.title, [Field::NotRecorded; CMDS]);
    assert_eq!(d0.compute, [Field::NotRecorded; CMDS]);
    assert_eq!(d0.mesh, [Field::NotRecorded; CMDS]);
    assert_eq!(d0.rec0, Field::NotRecorded);
    assert_eq!(d0.prims, Field::NotRecorded);
    assert_eq!(d0.recl, Field::NotRecorded);
    assert_eq!(d0.reccap, Field::NotRecorded);

    poke_u32(&mut buf, RECORDED_AT, R_COUNT | R_COMPUTE);
    let d1 = decode(&buf, &p);
    assert_eq!(d1.count, Field::NotWritten);
    assert_eq!(d1.compute[0], Field::NotWritten);
    assert_eq!(d1.compute[1], Field::NotRecorded);

    poke_u32(&mut buf, COMPUTE_AT, 7);
    let d2 = decode(&buf, &p);
    assert_eq!(d2.compute[0], Field::Partly([7, NOT_WRITTEN, NOT_WRITTEN]));
}

#[test]
fn decode_judges_only_the_copied_words() {
    let mut buf = slot_image();
    poke_u32(&mut buf, RECORDED_AT, R_MESH | R_PRIMS);
    poke_u32(&mut buf, MESH_AT, 10);
    poke_u32(&mut buf, MESH_AT + 4, 1);
    poke_u32(&mut buf, MESH_AT + 8, 1);
    // word 3 at MESH_AT + 12 stays NOT_WRITTEN
    poke_u32(&mut buf, PRIMS_AT, 0x0010_0401);
    poke_u32(&mut buf, PRIMS_AT + 4, 0x0020_0802);
    // words 2..4 of PRIMS_AT stay NOT_WRITTEN

    let mesh_probe = Probe { vertices: 0, max_primitives: 2, ..Default::default() };
    let dm = decode(&buf, &mesh_probe);
    assert_eq!(dm.mesh[0], Field::Value([10, 1, 1, NOT_WRITTEN]));
    assert_eq!(dm.prims, Field::Value([0x0010_0401, 0x0020_0802, NOT_WRITTEN, NOT_WRITTEN]));

    let vert_probe = Probe { vertices: 128, max_primitives: 2, ..Default::default() };
    let dv = decode(&buf, &vert_probe);
    assert_eq!(dv.mesh[0], Field::Partly([10, 1, 1, NOT_WRITTEN]));
}

#[test]
fn seq_check_needs_both_reads() {
    assert_eq!(check_seq(7, 7, 7), Ok(()));
    assert_eq!(check_seq(7, 9, 7), Err(9));
    assert_eq!(check_seq(9, 9, 7), Err(9));
    assert_eq!(check_seq(7, 0, 7), Err(0));
}

#[test]
fn read_slot_at_classifies_the_slot() {
    let mut slot = slot_image();
    poke_u64(&mut slot, SEQ_AT, 42);
    let addr = slot.as_ptr() as usize;

    assert_eq!(read_slot_at(addr, 42), SlotRead::Bytes(Box::new(slot)));
    assert_eq!(read_slot_at(addr, 7), SlotRead::Reused { seq_now: 42 });

    poke_u64(&mut slot, SEQ_AT, 0);
    assert_eq!(read_slot_at(addr, 42), SlotRead::Rewriting);

    poke_u64(&mut slot, SEQ_AT, 42);
    poke_u32(&mut slot, 0, 0);
    assert_eq!(read_slot_at(addr, 42), SlotRead::Lost { magic: 0 });

    assert_eq!(read_slot_at(0, 42), SlotRead::Unreadable);
}

#[test]
fn read_slot_at_survives_unreadable_nonzero_address() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS,
    };
    let p = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(!p.is_null(), "VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS) failed");
    let got = read_slot_at(p as usize, 7);
    unsafe {
        VirtualFree(p, 0, MEM_RELEASE);
    }
    assert_eq!(got, SlotRead::Unreadable);
}

#[repr(C, align(256))]
struct TestSlot([u8; SLOT_BYTES]);

impl TestSlot {
    fn new() -> Self {
        Self(slot_image())
    }
}

#[test]
fn stale_mark_and_stale_take_cannot_corrupt_wrapped_slot() {
    // Tiny 2-slot ring where seq 1 and seq 3 collide on slot 0.
    let mut slots = [TestSlot::new(), TestSlot::new()];
    let metas = [AtomicU64::new(0), AtomicU64::new(0)];
    let addr0 = slots[0].0.as_mut_ptr() as usize;
    let addr1 = slots[1].0.as_mut_ptr() as usize;
    assert_eq!(addr0 % 256, 0);
    assert_eq!(addr1 % 256, 0);

    assert!(unsafe { take_into(addr0, &metas[0], 1) });

    // Pause the old writer (seq 1) right after it observes ownership, then wrap the ring to
    // seq 3 on the same slot and record R_TITLE for seq 3 before seq 1 attempts its update.
    let mut wrapped = false;
    let old_ok = mark_in_slot_hook(&metas[0], 1, R_COUNT | R_COMPUTE, || {
        if !wrapped {
            wrapped = true;
            assert!(unsafe { take_into(addr1, &metas[1], 2) });
            assert!(unsafe { take_into(addr0, &metas[0], 3) });
            assert!(mark_in_slot(&metas[0], 3, R_TITLE));
        }
    });
    assert!(!old_ok, "stale writer must drop its bits after wrap");

    // A delayed older take (seq 1) must be rejected without touching seq 3's slot or mask.
    assert!(!unsafe { take_into(addr0, &metas[0], 1) });

    // Two concurrent marks for the current owner (seq 3) must both survive the CAS loop.
    let mut raced = false;
    let cur_ok = mark_in_slot_hook(&metas[0], 3, R_MESH, || {
        if !raced {
            raced = true;
            assert!(mark_in_slot(&metas[0], 3, R_COMPUTE));
        }
    });
    assert!(cur_ok);

    // Report reads the atomic metadata word and sees only seq 3's bits (never seq 1's R_COUNT).
    let read = read_slot_with_meta(addr0, &metas[0], 3);
    let SlotRead::Bytes(bytes) = read else {
        panic!("expected Bytes for seq 3, got {read:?}");
    };
    let d = decode(&bytes, &Probe::default());
    assert_eq!(d.recorded, R_TITLE | R_COMPUTE | R_MESH);
    assert_eq!(d.count, Field::NotRecorded);
    assert_eq!(read_slot_with_meta(addr0, &metas[0], 1), SlotRead::Reused { seq_now: 3 });
}

#[test]
fn take_into_cas_fails_without_touching_slot_when_newer_generation_wins() {
    let mut slot = TestSlot::new();
    let meta = AtomicU64::new(0);
    let addr = slot.0.as_mut_ptr() as usize;
    assert_eq!(addr % 256, 0);

    // Seed slot with generation 1.
    assert!(unsafe { take_into(addr, &meta, 1) });

    // Older take (seq 2) passes meta_seq(cur) < 2 and pauses before its CAS while a newer
    // generation (seq 3) claims, populates, and marks the same slot.
    let mut raced = false;
    let old_ok = unsafe {
        take_into_hook(addr, &meta, 2, || {
            if !raced {
                raced = true;
                assert!(take_into(addr, &meta, 3));
                assert!(mark_in_slot(&meta, 3, R_COUNT | R_TITLE));
                std::ptr::copy_nonoverlapping(
                    0x1234_5678u32.to_le_bytes().as_ptr(),
                    (addr + COUNT_AT) as *mut u8,
                    4,
                );
            }
        })
    };
    assert!(raced, "take_into_hook must run after load and before CAS");
    assert!(!old_ok, "raced older take must fail CAS without claiming the slot");

    // Seq 3's metadata, recorded mask, and payload bytes must remain untouched.
    assert_eq!(meta.load(Ordering::Acquire), pack_meta(3, false, R_COUNT | R_TITLE));
    let SlotRead::Bytes(bytes) = read_slot_with_meta(addr, &meta, 3) else {
        panic!("expected intact seq 3 bytes after failed stale take");
    };
    let d = decode(&bytes, &Probe::default());
    assert_eq!(d.recorded, R_COUNT | R_TITLE);
    assert_eq!(d.count, Field::Value(0x1234_5678));
    assert_eq!(read_slot_with_meta(addr, &meta, 2), SlotRead::Reused { seq_now: 3 });

    // If only a concurrent mark updates seq 3's mask before seq 4's CAS, seq 4 retries and wins.
    let mut marked = false;
    let new_ok = unsafe {
        take_into_hook(addr, &meta, 4, || {
            if !marked {
                marked = true;
                assert!(mark_in_slot(&meta, 3, R_COMPUTE));
            }
        })
    };
    assert!(marked);
    assert!(new_ok, "newer take must retry CAS after concurrent mark on older generation");
    assert_eq!(meta.load(Ordering::Acquire), pack_meta(4, false, 0));
}

#[test]
fn writing_bit_blocks_mark_read_and_bounded_second_take() {
    let mut slot = TestSlot::new();
    poke_u64(&mut slot.0, SEQ_AT, 5);
    poke_u32(&mut slot.0, COUNT_AT, 0xCAFE_BABE);
    let addr = slot.0.as_mut_ptr() as usize;
    assert_eq!(addr % 256, 0);

    // Hold the slot with META_WRITING_BIT set for seq 5.
    let meta = AtomicU64::new(pack_meta(5, true, 0));

    // A mark for the held generation must fail.
    assert!(!mark_in_slot(&meta, 5, R_COUNT));
    assert_eq!(meta.load(Ordering::Acquire), pack_meta(5, true, 0));

    // A read must report Rewriting even though SEQ_AT already reads 5.
    assert_eq!(read_slot_with_meta(addr, &meta, 5), SlotRead::Rewriting);

    // A second taker must hit the bounded spin limit and give up without touching meta or bytes.
    assert!(!unsafe { take_into(addr, &meta, 6) });
    assert_eq!(meta.load(Ordering::Acquire), pack_meta(5, true, 0));
    let SlotRead::Bytes(raw) = read_slot_at(addr, 5) else {
        panic!("expected untouched slot bytes while writing bit is held");
    };
    assert_eq!(word(&raw, COUNT_AT), 0xCAFE_BABE);

    // read_slot_with_meta also rejects mismatched meta generations even when SEQ_AT still matches.
    meta.store(pack_meta(9, false, 0), Ordering::Release);
    assert_eq!(read_slot_with_meta(addr, &meta, 5), SlotRead::Reused { seq_now: 9 });
    meta.store(0, Ordering::Release);
    assert_eq!(read_slot_with_meta(addr, &meta, 5), SlotRead::Rewriting);

    // Once the holder publishes seq 5 (clearing the writing bit), mark, read, and seq 6 take succeed.
    meta.store(pack_meta(5, false, 0), Ordering::Release);
    assert!(mark_in_slot(&meta, 5, R_COUNT));
    let SlotRead::Bytes(bytes) = read_slot_with_meta(addr, &meta, 5) else {
        panic!("expected Bytes after writing bit is cleared");
    };
    assert_eq!(decode(&bytes, &Probe::default()).count, Field::Value(0xCAFE_BABE));
    assert!(unsafe { take_into(addr, &meta, 6) });
    assert_eq!(meta.load(Ordering::Acquire), pack_meta(6, false, 0));
}

#[test]
fn expected_groups_mirrors_scale_args_hlsl() {
    assert_eq!(expected_groups([2, 3, 4], 100, true), 24);
    assert_eq!(expected_groups([0x10000, 0x10000, 1], 4000, true), 4000);
    assert_eq!(expected_groups([0xFFFF_FFFF, 2, 2], u32::MAX, true), 0xFFFF_FFFD);
    // Boundary values where y == lim / raw and z == lim / raw (catches `>=` for `>`).
    assert_eq!(expected_groups([2, 0x7FFF_FFFE, 1], u32::MAX, true), 0xFFFF_FFFC);
    assert_eq!(expected_groups([2, 1, 0x7FFF_FFFE], u32::MAX, true), 0xFFFF_FFFC);
    assert_eq!(expected_groups([5, 0, 1], 100, true), 0);
    assert_eq!(expected_groups([2, 2, 2], 100, false), 0);
    let hlsl = crate::hle::d3d12x::bind::SCALE_ARGS_HLSL;
    assert!(hlsl.contains("0xFFFFFFFDu"));
    assert!(hlsl.contains("n0 = min(raw_n, cap)"));
    assert!(hlsl.contains("min(raw_n - start, cap)"));
}
