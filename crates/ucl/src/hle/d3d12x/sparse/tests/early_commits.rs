use super::*;

/// The pages in `early`, checking that its ranges are page-aligned, not empty, disjoint and
/// merged (no two touch).
fn early_pages(early: &BTreeMap<usize, usize>) -> std::collections::BTreeSet<usize> {
    let mut last_end = None;
    let mut pages = std::collections::BTreeSet::new();
    for (&a, &b) in early {
        assert!(a % PAGE == 0 && b % PAGE == 0 && a < b, "range {a:#x}..{b:#x}");
        assert!(last_end.is_none_or(|e| e < a), "range {a:#x}..{b:#x} touches the one before");
        last_end = Some(b);
        pages.extend((a..b).step_by(PAGE));
    }
    pages
}

/// Before the device exists, commits and decommits leave the pages a plain page set would
/// hold, with the live path's rule (a range counts every page it touches): random ranges,
/// unaligned too, over 300 pages.
#[test]
fn early_commits_are_the_pages_a_page_set_holds() {
    let base = 0x4_2000_0000usize;
    for seed in 1..=8u64 {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let (mut early, mut model) = (BTreeMap::new(), std::collections::BTreeSet::new());
        for _ in 0..4000 {
            let a = base + (next(&mut x) % (300 * PAGE as u64)) as usize;
            let n = match next(&mut x) % 4 {
                0 => PAGE,
                1 => 1 + (next(&mut x) % 64) as usize,
                _ => 1 + (next(&mut x) % (24 * PAGE as u64)) as usize,
            };
            let (start, end) = page_span(a, n);
            let pages = (start..end).step_by(PAGE);
            if next(&mut x) % 3 == 0 {
                early_remove(&mut early, start, end);
                pages.for_each(|p| {
                    model.remove(&p);
                });
            } else {
                early_add(&mut early, start, end);
                model.extend(pages);
            }
            assert_eq!(early_pages(&early), model, "seed {seed}");
        }
    }
}

/// The same pages as the list this replaced, for what that list handled exactly: one
/// entry per committed page (`XMemMapPhysicalPagesScatter`, `home_again`) and page-aligned
/// decommits of any length.
#[test]
fn early_commits_match_the_old_list_for_page_entries() {
    let base = 0x4_2000_0000usize;
    let mut x = 0x1234_5678_9ABC_DEF1u64;
    let (mut early, mut old): (BTreeMap<usize, usize>, Vec<(usize, usize)>) = (BTreeMap::new(), Vec::new());
    for _ in 0..20000 {
        let a = base + (next(&mut x) % 512) as usize * PAGE;
        if next(&mut x) % 2 == 0 {
            old.push((a, PAGE));
            early_add(&mut early, a, a + PAGE);
        } else {
            let n = (1 + next(&mut x) % 8) as usize * PAGE;
            old.retain(|&(y, m)| y + m <= a || y >= a + n);
            early_remove(&mut early, a, a + n);
        }
    }
    let old_pages: std::collections::BTreeSet<usize> = old.iter().map(|&(y, _)| y).collect();
    assert_eq!(early_pages(&early), old_pages);
}

/// A range committed in one call keeps its other pages when one page of it is decommitted
/// (`commit_homes` commits several pages, `move_home_away` gives one back). The list this
/// replaced dropped the whole entry, so `init` left those still-committed pages as holes.
#[test]
fn early_decommit_of_one_page_keeps_the_rest() {
    let a = 0x4_2000_0000usize;
    let mut early = BTreeMap::new();
    early_add(&mut early, a, a + 4 * TILE);
    early_remove(&mut early, a + TILE, a + 2 * TILE);
    assert_eq!(early.into_iter().collect::<Vec<_>>(), vec![(a, a + TILE), (a + 2 * TILE, a + 4 * TILE)]);
}

/// Time for n 64 KiB pages committed one at a time and decommitted one at a time in
/// reverse, before the device exists (`cargo test --release -p ucl --lib --
/// --ignored --exact hle::d3d12x::sparse::tests::early_commits::early_commit_timing --nocapture`,
/// `UCL_EARLY_PAGES=16384,32768`). Run it alone: a test that made the device keeps a state.
#[test]
#[ignore]
fn early_commit_timing() {
    if STATE.lock().unwrap().is_some() {
        return eprintln!("early_commit_timing: a sparse state exists – run it alone");
    }
    let sizes: Vec<usize> = std::env::var("UCL_EARLY_PAGES").ok().map_or(vec![4096, 8192, 16384, 32768], |v| v.split(',').map(|s| s.trim().parse().unwrap()).collect());
    let base = 0x4_2000_0000usize;
    for n in sizes {
        let t = std::time::Instant::now();
        for i in 0..n {
            unsafe { committed(base + i * TILE, TILE) };
        }
        let commit = t.elapsed();
        let t = std::time::Instant::now();
        for i in (0..n).rev() {
            unsafe { decommitted(base + i * TILE, TILE) };
        }
        let decommit = t.elapsed();
        println!("early: {n} pages: commit {:.1} ms, decommit {:.1} ms", commit.as_secs_f64() * 1e3, decommit.as_secs_f64() * 1e3);
    }
}
