#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn low_ram_machines_get_an_eighth_of_their_ram() {
    assert_eq!(auto_coherent_cap(Some(16 << 30)), Some(2 << 30));
    assert_eq!(auto_coherent_cap(Some(6 << 30)), Some(1 << 30));
    assert_eq!(auto_coherent_cap(Some(32 << 30)), None);
    assert_eq!(auto_coherent_cap(None), None);
}

#[test]
fn wine_unified_memory_hosts_allow_up_to_one_third_ram_coherent_window() {
    assert_eq!(auto_coherent_cap_for(Some(12 << 30), true), Some(MAX_SIZE));
    assert_eq!(auto_coherent_cap_for(Some(6 << 30), true), Some(2 << 30));
    assert_eq!(auto_coherent_cap_for(Some(32 << 30), true), None);
    assert_eq!(auto_coherent_cap_for(Some(12 << 30), false), Some((12usize << 30) / 8));
}

#[test]
fn coherent_floor_never_caps_stored_title_need() {
    let cap = MAX_SIZE;
    let floor_1g = 1024usize << 20;
    let need = 2896usize << 20;
    let ok_commit = 12usize << 30;
    let commit_need = need + (2usize << 30);
    // Without a stored title need, the floor raises the 512 MiB default to 1024 MiB.
    assert_eq!(resolve_coherent_hint(cap, 0, floor_1g, ok_commit, commit_need), (floor_1g, false));
    // With a larger stored title need, the window grows above the floor up to cap.
    assert_eq!(
        resolve_coherent_hint(cap, need, floor_1g, ok_commit, commit_need),
        (need + RUNTIME_COMMITTED_CAP, false),
    );
    // Very large title needs stay clamped to cap.
    assert_eq!(
        resolve_coherent_hint(cap, 4000usize << 20, floor_1g, ok_commit, commit_need),
        (cap, false),
    );
    // Low commit falls back to the floor (clamped to cap) and flags the warning.
    assert_eq!(resolve_coherent_hint(cap, need, floor_1g, 1usize << 30, commit_need), (floor_1g, true));
    // Under Wine with a recorded title need, headroom tightens to 256 MiB while keeping the floor when title == 0.
    assert_eq!(resolve_coherent_hint_for(cap, 0, floor_1g, ok_commit, commit_need, true), (floor_1g, false));
    assert_eq!(
        resolve_coherent_hint_for(cap, need, floor_1g, ok_commit, commit_need, true),
        (need + WINE_COHERENT_HEADROOM, false),
    );
}

#[test]
fn sparse_and_view_window_caps_default_to_4g_native_and_shrunk_under_wine() {
    // Native Windows: 4 GiB unchanged unless explicitly overridden.
    assert_eq!(sparse_window_cap_for(0, None, None, false), WINDOW);
    assert_eq!(sparse_window_cap_for(1, None, None, false), WINDOW);
    assert_eq!(view_window_caps_for(None, false), [WINDOW; VIEW_WINDOWS]);

    // Under Wine: w0=1280 MiB (-1408 CPU PTs), w1/w2=3584 MiB (-256 CPU PTs), view windows
    // stay full 4 GiB by default so contiguous multi-window GPU views never have holes.
    assert_eq!(sparse_window_cap_for(0, None, None, true), WINE_SPARSE_WINDOW0_CAP);
    assert_eq!(sparse_window_cap_for(1, None, None, true), WINE_SPARSE_WINDOW_CAP);
    assert_eq!(sparse_window_cap_for(2, None, None, true), WINE_SPARSE_WINDOW_CAP);
    assert_eq!(WINE_SPARSE_WINDOW_CAP, 3584 << 20);
    assert_eq!(view_window_caps_for(None, true), [WINDOW; VIEW_WINDOWS]);

    // Env overrides, clamping, and 2 MiB rounding.
    assert_eq!(sparse_window_cap_for(0, Some("1536"), None, true), 1536 << 20);
    assert_eq!(sparse_window_cap_for(0, Some("100"), None, true), DESC_HEADROOM + (128 << 20));
    assert_eq!(sparse_window_cap_for(1, None, Some("2049"), false), 2050 << 20);
    assert_eq!(sparse_window_cap_for(1, None, Some("99999"), true), WINDOW);
    assert_eq!(view_window_caps_for(Some("2560"), true), [2560 << 20; VIEW_WINDOWS]);
    assert_eq!(view_window_caps_for(Some("64"), true), [256 << 20; VIEW_WINDOWS]);
    // An absurd size is refused, not wrapped into a small one (2^44 MiB << 20 is 0).
    assert_eq!(view_window_caps_for(Some("17592186044416"), true), [WINDOW; VIEW_WINDOWS]);
}

#[test]
fn a_list_of_view_window_caps_leaves_unnamed_and_unreadable_windows_full() {
    let caps = |s| view_window_caps_for(Some(s), true);
    let m = |mb: usize| mb << 20;
    assert_eq!(caps("3072,2048"), [m(3072), m(2048), WINDOW, WINDOW, WINDOW, WINDOW]);
    assert_eq!(caps(" 3072 , 2049 "), [m(3072), m(2050), WINDOW, WINDOW, WINDOW, WINDOW]);
    assert_eq!(caps("3072,"), [m(3072), WINDOW, WINDOW, WINDOW, WINDOW, WINDOW]);
    assert_eq!(caps(",x,2048"), [WINDOW, WINDOW, m(2048), WINDOW, WINDOW, WINDOW]);
    assert_eq!(caps("512,512,512,512,512,512,512"), [m(512); VIEW_WINDOWS]);
    assert_eq!(caps(""), [WINDOW; VIEW_WINDOWS]);

    // The buffers take their own caps; the title's addresses do not move.
    let u = Uma::reserve_runtime_with_caps(16 << 20, 512 << 20, MAX_HEAP_WINDOWS, &[WINDOW; 3], &caps("3072,2048"))
        .expect("16-window aperture");
    let first = (0..u.shader_windows()).find(|&k| u.is_view_window(k)).unwrap();
    let sizes: Vec<usize> = (first..first + VIEW_WINDOWS).map(|k| u.buffer_size(k)).collect();
    assert_eq!(sizes, [m(3072), m(2048), WINDOW, WINDOW, WINDOW, WINDOW]);
    let g = u.view_reserve(4 * WINDOW).expect("16 GiB contiguous GPU view");
    for k in 0..4 {
        assert_eq!(u.window(first + k), (g + k * WINDOW, WINDOW));
        assert!(u.is_view(g + k * WINDOW + WINDOW - 1));
    }
    assert_eq!(u.view_release(g), Some(4 * WINDOW));
}

#[test]
fn capped_sparse_and_view_windows_stay_disjoint_and_keep_contiguous_views() {
    let caps = [WINE_SPARSE_WINDOW0_CAP, WINE_SPARSE_WINDOW_CAP, WINE_SPARSE_WINDOW_CAP];
    let explicit_view_cap = 3072usize << 20;
    let u = Uma::reserve_runtime_with_caps(
        16 << 20,
        512 << 20,
        MAX_HEAP_WINDOWS,
        &caps,
        &[explicit_view_cap; VIEW_WINDOWS],
    )
    .expect("16-window capped aperture");

    // Sparse windows expose their capped usable size; view windows keep full 4 GiB virtual
    // span while capping buffer_size() when explicitly configured.
    assert_eq!(u.window(0).1, WINE_SPARSE_WINDOW0_CAP);
    assert_eq!(u.buffer_size(0), WINE_SPARSE_WINDOW0_CAP);
    assert_eq!(u.window(1).1, WINE_SPARSE_WINDOW_CAP);
    assert_eq!(u.buffer_size(1), WINE_SPARSE_WINDOW_CAP);
    let first_view = (0..u.shader_windows()).find(|&k| u.is_view_window(k)).unwrap();
    assert_eq!(u.window(first_view).1, WINDOW);
    assert_eq!(u.buffer_size(first_view), explicit_view_cap);

    // Watch regions match the individual shrunk VirtualAlloc allocations (never coalesced across gaps).
    let regions = u.watch_regions();
    assert!(regions.contains(&(u.window(0).0, WINE_SPARSE_WINDOW0_CAP)));
    assert!(regions.contains(&(u.window(1).0, WINE_SPARSE_WINDOW_CAP)));
    assert!(regions.contains(&(u.window(2).0, WINE_SPARSE_WINDOW_CAP)));

    // General sparse_alloc fills w0 up to cap and overflows cleanly into w1 without touching
    // desc_range or landing in the PAGE_NOACCESS tail gap.
    let fill_w0 = u.sparse_free_in(0).1;
    assert_eq!(fill_w0, WINE_SPARSE_WINDOW0_CAP - (GRAIN + DESC_HEADROOM));
    let (a0, _) = u.sparse_alloc(fill_w0, GRAIN).expect("fill w0");
    assert_eq!(u.window_of(a0), Some(0));
    assert!(a0 + fill_w0 <= u.window(0).0 + WINE_SPARSE_WINDOW0_CAP);
    let (a1, _) = u.sparse_alloc(GRAIN, GRAIN).expect("overflow into w1");
    assert_eq!(u.window_of(a1), Some(1));
    // Descriptor headroom in w0 remains intact.
    let (desc, _) = u.sparse_alloc_in(0, GRAIN, GRAIN).expect("w0 desc_range");
    assert_eq!(u.window_of(desc), Some(0));

    // Cross-window sparse_reserve exceeding any single capped window refuses cleanly instead
    // of straddling a PAGE_NOACCESS tail gap.
    assert!(u.sparse_reserve(WINE_SPARSE_WINDOW_CAP + GRAIN).is_none());

    // Multi-window contiguous view_reserve (e.g. 16 GiB across 4 view slots) still succeeds.
    let g = u.view_reserve(4 * WINDOW).expect("16 GiB contiguous GPU view");
    assert_eq!(g, u.window(first_view).0);
    assert!(u.is_view(g + explicit_view_cap + GRAIN));
    assert_eq!(u.view_release(g), Some(4 * WINDOW));
    assert_eq!(u.sparse_release(desc), Some(GRAIN));
    assert_eq!(u.sparse_release(a1), Some(GRAIN));
    assert_eq!(u.sparse_release(a0), Some(fill_w0));
}

#[test]
fn wine_coherent_base_floor_and_low_commit_fallback_use_256m_headroom() {
    let cap = MAX_SIZE;
    let small_need = 105usize << 20;
    let ok_commit = 12usize << 30;
    let commit_need = small_need + (2usize << 30);

    // Native Windows keeps the 512 MiB headroom and floor.
    assert_eq!(
        resolve_coherent_hint_for(cap, 0, 0, ok_commit, commit_need, false),
        (RUNTIME_COMMITTED_CAP, false),
    );
    assert_eq!(
        resolve_coherent_hint_for(cap, small_need, 0, ok_commit, commit_need, false),
        (small_need + RUNTIME_COMMITTED_CAP, false),
    );
    assert_eq!(
        resolve_coherent_hint_for(cap, small_need, 0, 1usize << 30, commit_need, false),
        (RUNTIME_COMMITTED_CAP, true),
    );

    // Wine uses the tighter 256 MiB headroom for empty, recorded, and low-commit paths,
    // while still honoring an explicit larger `min_floor`.
    assert_eq!(
        resolve_coherent_hint_for(cap, 0, 0, ok_commit, commit_need, true),
        (WINE_COHERENT_HEADROOM, false),
    );
    assert_eq!(
        resolve_coherent_hint_for(cap, small_need, 0, ok_commit, commit_need, true),
        (small_need + WINE_COHERENT_HEADROOM, false),
    );
    assert_eq!(
        resolve_coherent_hint_for(cap, small_need, 0, 1usize << 30, commit_need, true),
        (WINE_COHERENT_HEADROOM, true),
    );
    assert_eq!(
        resolve_coherent_hint_for(cap, 0, 1024usize << 20, ok_commit, commit_need, true),
        (1024usize << 20, false),
    );
}

#[test]
fn coherent_window_sizes_and_runtime_honor_explicit_sub_512m_cap() {
    assert_eq!(coherent_window_sizes(2048 << 20, 256 << 20, MAX_WINDOWS), vec![256 << 20]);
    assert_eq!(coherent_window_sizes(2048 << 20, 128 << 20, MAX_HEAP_WINDOWS), vec![128 << 20]);
    assert_eq!(coherent_window_sizes(2048 << 20, 0, MAX_WINDOWS), vec![GRAIN]);

    let u = Uma::for_runtime_with(64 << 20, 16 << 20).expect("16 MiB coherent runtime layout");
    assert_eq!(u.size(), 16 << 20);
    assert_eq!(u.committed_state().3, (16 << 20) / 4 / ARENA_BLOCK);
}
