#![cfg(feature = "t-d3d12x-real")]
use super::*;

fn via(p: FootprintPlan) -> (u32, u64, Vec<RowCopy>) {
    match p {
        FootprintPlan::ViaScratch { row_pitch, scratch_bytes, copies } => (row_pitch, scratch_bytes, copies),
        FootprintPlan::PassThrough => panic!("expected a scratch copy"),
    }
}

/// buffer -> texture with no box (the planner clamps the ranges to the footprint)
fn src(buffer_bytes: u64) -> FootprintSide {
    FootprintSide::Source { buffer_bytes, rows: 0..u32::MAX, slices: 0..u32::MAX }
}

#[test]
fn unrestricted_copy_pitch_takes_unit_aligned_footprints() {
    // R8G8B8A8 (4-byte texels): pitch 64 and offset 0x104 are whole texels
    assert_eq!(footprint_plan(0x104, 64, 28, 4, 1, Some(4), &src(0x400)), FootprintPlan::PassThrough);
    // without the capability the same footprint needs the scratch
    assert!(matches!(footprint_plan(0x104, 64, 28, 4, 1, None, &src(0x400)), FootprintPlan::ViaScratch { .. }));
    // with it, an offset that is not a whole texel still does
    assert!(matches!(footprint_plan(0x102, 64, 28, 4, 1, Some(4), &src(0x400)), FootprintPlan::ViaScratch { .. }));
    // BC1 (8-byte blocks): pitch 36 is not whole blocks
    assert!(matches!(footprint_plan(0, 36, 71, 8, 1, Some(8), &src(0x400)), FootprintPlan::ViaScratch { .. }));
}

#[test]
fn a_source_box_copies_only_its_rows_and_slices() {
    // pitch 64, 4 rows x 3 slices; the box covers rows 1..3 of slices 1..2
    let side = FootprintSide::Source { buffer_bytes: 12 * 64, rows: 1..3, slices: 1..2 };
    let (_, bytes, copies) = via(footprint_plan(0, 64, 28, 4, 3, None, &side));
    assert_eq!(bytes, 12 * 256);
    assert_eq!(copies, vec![
        RowCopy { buffer: 5 * 64, scratch: 5 * 256, bytes: 64 },
        RowCopy { buffer: 6 * 64, scratch: 6 * 256, bytes: 64 },
    ]);
    // aligned pitch, odd offset: one copy from the first row of the box to its last
    let side = FootprintSide::Source { buffer_bytes: 1 << 16, rows: 1..3, slices: 0..2 };
    let (_, _, copies) = via(footprint_plan(0x40, 256, 28, 4, 2, None, &side));
    assert_eq!(copies, vec![RowCopy { buffer: 0x40 + 256, scratch: 256, bytes: 6 * 256 }]);
}

#[test]
fn an_aligned_footprint_goes_as_it_is() {
    let side = src(1 << 20);
    assert_eq!(footprint_plan(0x400, 256, 28, 16, 1, None, &side), FootprintPlan::PassThrough);
    assert_eq!(footprint_plan(0, 512, 71, 64, 1, None, &side), FootprintPlan::PassThrough);
}

#[test]
fn an_odd_pitch_copies_each_row_to_a_256_byte_pitch() {
    // R8G8B8A8 16x4, rows of 64 bytes packed
    let (pitch, bytes, copies) = via(footprint_plan(0x200, 64, 28, 4, 1, None, &src(0x300)));
    assert_eq!((pitch, bytes), (256, 4 * 256));
    assert_eq!(copies, (0..4).map(|r| RowCopy { buffer: 0x200 + r * 64, scratch: r * 256, bytes: 64 }).collect::<Vec<_>>());
}

#[test]
fn an_odd_offset_with_an_aligned_pitch_is_one_copy() {
    let (pitch, bytes, copies) = via(footprint_plan(0x100, 256, 28, 8, 1, None, &src(0x100 + 8 * 256)));
    assert_eq!((pitch, bytes), (256, 8 * 256));
    assert_eq!(copies, vec![RowCopy { buffer: 0x100, scratch: 0, bytes: 8 * 256 }]);
}

#[test]
fn an_odd_offset_and_pitch_stop_at_the_end_of_the_buffer() {
    // the last row is only as long as the buffer has bytes
    let (pitch, _, copies) = via(footprint_plan(0x10, 100, 28, 3, 1, None, &src(0x10 + 2 * 100 + 40)));
    assert_eq!(pitch, 256);
    assert_eq!(copies[2], RowCopy { buffer: 0x10 + 200, scratch: 512, bytes: 40 });
    assert_eq!(copies.len(), 3);
}

#[test]
fn block_compressed_rows_are_rows_of_blocks() {
    // BC1 (71) 16x16: 4 rows of 4 blocks x 8 bytes, pitch 32
    let (pitch, bytes, copies) = via(footprint_plan(0, 32, 71, 16, 1, None, &src(128)));
    assert_eq!((pitch, bytes, copies.len()), (256, 4 * 256, 4));
    assert_eq!(copies[3], RowCopy { buffer: 96, scratch: 768, bytes: 32 });
}

#[test]
fn depth_slices_follow_one_another() {
    // 3D, 2 rows per slice, 3 slices, pitch 64
    let (_, bytes, copies) = via(footprint_plan(0, 64, 28, 2, 3, None, &src(6 * 64)));
    assert_eq!((bytes, copies.len()), (6 * 256, 6));
    assert_eq!(copies[5], RowCopy { buffer: 5 * 64, scratch: 5 * 256, bytes: 64 });
}

#[test]
fn texture_to_buffer_writes_back_only_the_copied_bytes() {
    // into a packed 2-slice footprint (pitch 64, 4 rows/slice): rows 1..3, slice 1, bytes 8..24
    let side = FootprintSide::Destination { rows: 1..3, slices: 1..2, bytes: 8..24 };
    let (pitch, bytes, copies) = via(footprint_plan(0x40, 64, 28, 4, 2, None, &side));
    assert_eq!((pitch, bytes), (256, 8 * 256));
    assert_eq!(copies, vec![
        RowCopy { buffer: 0x40 + 5 * 64 + 8, scratch: 5 * 256 + 8, bytes: 16 },
        RowCopy { buffer: 0x40 + 6 * 64 + 8, scratch: 6 * 256 + 8, bytes: 16 },
    ]);
    assert_eq!(footprint_plan(0x200, 256, 28, 4, 2, None, &side), FootprintPlan::PassThrough);
}
