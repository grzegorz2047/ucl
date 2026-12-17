#![cfg(feature = "t-d3d12x-real")]
use super::*;
const GIB: u64 = 1 << 30;

#[test]
fn piece_builds_follow_the_commit_left_over_the_reserve() {
    let each = piece_headroom(0);
    // room for three over the reserve, of nine pieces on sixteen threads
    assert_eq!(pieces_at_once(9, 16, Some(6 * GIB + 3 * each), 6 * GIB, each), 3);
    // plenty of commit: the pieces, then the threads
    assert_eq!(pieces_at_once(9, 16, Some(64 * GIB), 2 * GIB, each), 9);
    assert_eq!(pieces_at_once(40, 16, Some(64 * GIB), 2 * GIB, each), 16);
    // under the reserve, or not known: one at a time, never none
    assert_eq!(pieces_at_once(9, 16, Some(GIB), 6 * GIB, each), 1);
    assert_eq!(pieces_at_once(9, 16, None, 6 * GIB, each), 1);
    assert_eq!(pieces_at_once(0, 16, Some(64 * GIB), 0, each), 1);
    // a bigger piece needs more of it
    assert!(piece_headroom(4 << 20) > piece_headroom(0));
}

#[test]
fn piece_builds_respect_physical_ram_cap_on_16gb_hosts() {
    let each = piece_headroom(0);
    // 16 GiB RAM + huge pagefile: legacy launches all 9 pieces; ram_cap=true drops to 1 when
    // avail phys is below reserve, and caps at 2 even when cold-boot avail phys is plentiful.
    assert_eq!(pieces_at_once_with_ram(9, 16, Some(30 * GIB), Some((16 * GIB, 2 * GIB)), 6 * GIB, each, false), 9);
    assert_eq!(pieces_at_once_with_ram(9, 16, Some(30 * GIB), Some((16 * GIB, 2 * GIB)), 6 * GIB, each, true), 1);
    assert_eq!(pieces_at_once_with_ram(9, 16, Some(30 * GIB), Some((16 * GIB, 10 * GIB)), 6 * GIB, each, true), 2);
    // 32 GiB RAM with ample free physical RAM keeps full piece parallelism.
    assert_eq!(pieces_at_once_with_ram(9, 16, Some(30 * GIB), Some((32 * GIB, 18 * GIB)), 6 * GIB, each, true), 9);
}
