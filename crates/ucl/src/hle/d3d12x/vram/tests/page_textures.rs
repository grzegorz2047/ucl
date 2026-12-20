use super::*;

#[test]
fn demote_lookup_matches_full_resolution_and_counts_queries() {
    const VA: usize = 0x10000;
    const SRC: usize = 0x30000;
    for (direct, source) in [(false, false), (true, false), (false, true), (true, true)] {
        for mirror in [None, Some(SRC)] {
            for (physical, committed) in [(false, false), (false, true), (true, false), (true, true)] {
                let eligible = |address| if address == VA { direct } else { source };
                let (mut mirrors, mut pages, mut regions) = (0, 0, 0);
                let result = resolve_placement_va(
                    VA,
                    eligible,
                    || { mirrors += 1; mirror },
                    || { pages += 1; physical },
                    || { regions += 1; committed },
                );
                // Original canonical address, then the unchanged sparse guard. An
                // unmapped view also covers VirtualQuery returning zero.
                let canonical = if physical || committed { VA } else { mirror.unwrap_or(VA) };
                assert_eq!(result, eligible(canonical).then_some(canonical));
                let resolve = mirror.is_some() && (direct || source);
                assert_eq!((mirrors, pages, regions), (1, resolve as i32, (resolve && !physical) as i32));
            }
        }
    }
}

#[test]
fn demote_lookup_rechecks_override_and_mirror_on_every_call() {
    // Both prior decisions and a prior no-op must be forgotten at the next placement.
    let va = 0x10000;
    let sparse = 0x30000;
    let plain = 0x50000;
    let lookup = |src, physical, committed| {
        resolve_placement_va(va, |a| a == sparse, || src, || physical, || committed)
    };
    assert_eq!(lookup(Some(plain), false, false), None);
    assert_eq!(lookup(Some(sparse), false, false), Some(sparse));
    assert_eq!(lookup(Some(sparse), true, false), None);
    assert_eq!(lookup(Some(sparse), false, true), None);
    assert_eq!(lookup(Some(sparse), false, false), Some(sparse));
    assert_eq!(lookup(None, false, false), None);
}

#[test]
fn canonical_va_aliases_unmapped_gpu_view_but_preserves_committed_override() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const PAGES_64K: u32 = 0x2040_0000;
    const GRAPHICS_NOACCESS: u32 = 0x800;
    unsafe {
        let cpu = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        let gpu_unmapped = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(cpu != 0 && gpu_unmapped != 0);
        crate::hle::kernelx::mirrors::reserved(cpu, PAGE, PAGES_64K, 0x04);
        crate::hle::kernelx::mirrors::reserved(gpu_unmapped, PAGE, PAGES_64K, GRAPHICS_NOACCESS | 0x01);

        // Unmapped GPU view aliases to its CPU view, and reverse lookup finds the GPU view.
        assert_eq!(canonical_va(gpu_unmapped), cpu);
        assert!(crate::hle::kernelx::mirrors::gpu_views_of(cpu).contains(&gpu_unmapped));

        // Once distinct committed memory is mapped directly at the GPU view, canonical_va must
        // NOT alias it back to the CPU view.
        assert!(!VirtualAlloc(gpu_unmapped as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        assert_eq!(canonical_va(gpu_unmapped), gpu_unmapped);

        crate::hle::kernelx::mirrors::released(gpu_unmapped);
        crate::hle::kernelx::mirrors::released(cpu);
        VirtualFree(gpu_unmapped as *mut c_void, 0, MEM_RELEASE);
        VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Idle pages go back after `IDLE`, and a sweep looks at the queue of idle pages alone: one
/// used again stays, one idle again later goes when that is `IDLE` ago, and the sweeps of
/// 20 000 placements beside 200 000 pages in use take no time to speak of (a look at every
/// page at each of them: 4 000 000 000 looks).
#[test]
fn idle_pages_are_swept_from_their_queue() {
    use std::collections::{HashMap, VecDeque};
    let t0 = Instant::now();
    let at = |ms: u64| t0 + Duration::from_millis(ms);
    let mut idle: VecDeque<(PageKey, Instant)> = VecDeque::new();
    let mut pages: HashMap<usize, Page> = (0..200_000usize).map(|i| (i * PAGE, Page { tile: (0, i as u32), users: 1, idle_since: None })).collect();
    let mut extra: HashMap<(usize, usize), Page> = HashMap::from([((7 * PAGE, 3), Page { tile: (1, 0), users: 1, idle_since: None })]);
    let mut cooling: VecDeque<CoolingEntry> = VecDeque::new();
    // what `release_tiles` and `bind` do to a page
    fn release(p: &mut Page, idle: &mut VecDeque<(PageKey, Instant)>, key: PageKey, when: Instant) {
        (p.users, p.idle_since) = (0, Some(when));
        idle.push_back((key, when));
    }
    fn use_again(p: &mut Page) {
        (p.users, p.idle_since) = (1, None);
    }
    // pages 1, 2, 3 idle at 0 ms and an extra page at 100 ms; page 2 is used again at
    // 500 ms; page 3 too, and is idle again at 1500 ms
    for a in [PAGE, 2 * PAGE, 3 * PAGE] {
        release(pages.get_mut(&a).unwrap(), &mut idle, PageKey::Own(a), at(0));
    }
    release(extra.get_mut(&(7 * PAGE, 3)).unwrap(), &mut idle, PageKey::Extra(7 * PAGE, 3), at(100));
    use_again(pages.get_mut(&(2 * PAGE)).unwrap());
    use_again(pages.get_mut(&(3 * PAGE)).unwrap());
    release(pages.get_mut(&(3 * PAGE)).unwrap(), &mut idle, PageKey::Own(3 * PAGE), at(1500));

    sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(1900));
    assert!(cooling.is_empty() && pages.len() == 200_000 && idle.len() == 5, "nothing is idle for IDLE yet");
    sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(2050));
    assert_eq!(cooling.iter().map(|c| c.0).collect::<Vec<_>>(), [(0, 1)], "page 1 alone: 2 is in use, 3 idle since 1500 ms");
    assert!(!pages.contains_key(&PAGE) && pages.contains_key(&(2 * PAGE)) && pages.contains_key(&(3 * PAGE)) && extra.len() == 1);
    sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(2150));
    assert_eq!(cooling.iter().map(|c| c.0).collect::<Vec<_>>(), [(0, 1), (1, 0)], "the extra page, idle since 100 ms");
    assert!(extra.is_empty() && pages.len() == 199_999);
    sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(3499));
    assert!(pages.contains_key(&(3 * PAGE)));
    sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(3500));
    assert_eq!(cooling.iter().map(|c| c.0).collect::<Vec<_>>(), [(0, 1), (1, 0), (0, 3)]);
    assert!(idle.is_empty() && pages.len() == 199_998 && pages[&(2 * PAGE)].users == 1);

    // every placement sweeps: with nothing idle that is nothing, whatever is in use
    let t = Instant::now();
    for k in 0..20_000u64 {
        sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(4000 + k));
    }
    assert!(t.elapsed() < Duration::from_secs(2), "{:?} for 20 000 sweeps", t.elapsed());
    assert_eq!(pages.len(), 199_998);
}

/// Any 64 KiB page boundary inside `[va, va + bytes)` belongs to that range alone, so
/// non-overlapping ranges never share an owned page even when only 4 KiB aligned.
#[test]
fn owned_pages_never_alias_disjoint_ranges() {
    assert_eq!(owned_pages(0x1_0000, Some(0x1_0000), 4), Some((0x1_0000, 1)));
    assert_eq!(owned_pages(0x1_0000, Some(0x1_4000), 4), Some((0x1_0000, 2)));
    assert_eq!(owned_pages(0x1_4000, Some(0x4000), 4), Some((0x2_0000, 0)));
    assert_eq!(owned_pages(0x1_4000, Some(0x1_0000), 4), Some((0x2_0000, 1)));
    assert_eq!(owned_pages(0x1_4000, Some(0x4_0000), 4), Some((0x2_0000, 4)));
    assert_eq!(owned_pages(0x1_4000, None, 4), None);
    // Exhaustively check 4 KiB-aligned disjoint pairs over 256 KiB.
    const K4: usize = 0x1000;
    for a in (0..16).map(|i| 0x10_0000 + i * K4) {
        for sa in [K4, 4 * K4, 16 * K4, 20 * K4] {
            let (fa, na) = owned_pages(a, Some(sa as u64), 8).unwrap();
            let pa: Vec<usize> = (0..na).map(|i| fa + i * PAGE).collect();
            for b in (0..16).map(|i| 0x10_0000 + i * K4) {
                for sb in [K4, 4 * K4, 16 * K4, 20 * K4] {
                    if a + sa <= b || b + sb <= a {
                        let (fb, nb) = owned_pages(b, Some(sb as u64), 8).unwrap();
                        for j in 0..nb {
                            assert!(!pa.contains(&(fb + j * PAGE)), "disjoint [{a:#x}..{:#x}) and [{b:#x}..{:#x}) shared page", a + sa, b + sb);
                        }
                    }
                }
            }
        }
    }
}

/// Title textures placed one behind the other, 512 KiB apart: 3D render targets of 33 texels
/// a side with 8-byte texels, whose size on the console UCL does not model. Each has the pages
/// of its own texels and no page of the next one, however many tiles the PC's texture has
/// (18 here: with all of them on the title's pages, the tenth to the eighteenth were the
/// next texture's first pages, and two such textures wrote over each other).
#[test]
fn a_3d_texture_of_unknown_console_size_keeps_off_the_next_textures_pages() {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        Width: 33,
        Height: 33,
        DepthOrArraySize: 33,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT,
        ..Default::default()
    };
    let bytes = least_texture_bytes(&desc);
    assert_eq!(bytes, Some(33 * 33 * 33 * 8));
    let (a, b, pc_tiles) = (0x12_31f1_0000usize, 0x12_31f9_0000usize, 18);
    let (first_a, n_a) = owned_pages(a, bytes, pc_tiles).unwrap();
    let (first_b, _) = owned_pages(b, bytes, pc_tiles).unwrap();
    assert_eq!((first_a, n_a), (a, 5));
    assert!(first_a + n_a * PAGE <= first_b, "the first texture's pages end before the second's");
    // as it was: every tile on the title's pages
    let (_, all) = owned_pages(a, None, pc_tiles).unwrap();
    assert!(a + all * PAGE > b);
    // a 2D target of unknown size the same way; a block-compressed texture by its blocks
    let d2 = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 2560, Height: 1440, DepthOrArraySize: 1, ..desc };
    assert_eq!(least_texture_bytes(&d2), Some(2560 * 1440 * 8));
    let bc1 = D3D12_RESOURCE_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM, Width: 1024, Height: 1024, ..d2 };
    assert_eq!(least_texture_bytes(&bc1), Some(256 * 256 * 8));
    assert_eq!(least_texture_bytes(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, ..desc }), None);
}

/// Reserved only with TILED support, and for MSAA a tiled sample count (#940: the driver
/// refused R32G8X24_TYPELESS reserved, at 1 and 4 samples, and the debug layer said so).
#[test]
fn reserved_needs_tiled_format_and_tiled_msaa() {
    let tiled = D3D12_FORMAT_SUPPORT2_TILED.0;
    assert!(can_reserve(tiled, 1, 0));
    assert!(!can_reserve(0, 1, 0), "format without TILED");
    assert!(can_reserve(tiled, 4, 1));
    assert!(!can_reserve(tiled, 4, 0), "no tiled quality level at 4 samples");
    assert!(!can_reserve(0, 4, 1));
}

/// The device's answer agrees with CreateReservedResource: what `reservable` turns away the
/// driver refuses, what it lets through the driver makes (WARP or a hardware adapter).
#[test]
fn reservable_agrees_with_the_driver() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::*;
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let factory: windows::Win32::Graphics::Dxgi::IDXGIFactory4 = windows::Win32::Graphics::Dxgi::CreateDXGIFactory1().expect("DXGI factory");
            let Ok(warp) = factory.EnumWarpAdapter::<windows::Win32::Graphics::Dxgi::IDXGIAdapter>() else { return };
            let _ = D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev);
        }
        let Some(dev) = dev else { return };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).is_err() || o.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
            return;
        }
        for (format, samples) in [(DXGI_FORMAT_R32G8X24_TYPELESS, 1), (DXGI_FORMAT_R32G8X24_TYPELESS, 4), (DXGI_FORMAT_R32_TYPELESS, 1), (DXGI_FORMAT_R8G8B8A8_UNORM, 1)] {
            let flags = if format == DXGI_FORMAT_R8G8B8A8_UNORM { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET } else { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 128, Height: 128, DepthOrArraySize: 1, MipLevels: 1, Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, Flags: flags, ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            let made = dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).is_ok() && r.is_some();
            assert_eq!(reservable(&dev, &desc), made, "format {} x{samples}: reservable vs CreateReservedResource", format.0);
        }
    }
}

#[test]
fn tier1_pages_policy_and_pool_sizing_follow_env_and_platform() {
    assert!(parse_tier1_pages(None));
    assert!(parse_tier1_pages(Some("1")));
    assert!(!parse_tier1_pages(Some("0")));
    assert!(!parse_tier1_pages(Some("false")));
    assert!(!parse_tier1_pages(Some("OFF")));

    assert_eq!(pool_pages_for(None, false), POOL_PAGES);
    assert_eq!(pool_pages_for(None, true), WINE_POOL_PAGES);
    assert_eq!(pool_pages_for(Some("32"), true), 512);
    assert_eq!(pool_pages_for(Some("1"), false), 64); // clamped to 4 MiB
    assert_eq!(pool_pages_for(Some("999"), false), 4096); // clamped to 256 MiB
    assert_eq!(reserved_pool_cap_for(false), RESERVED_POOL_MAX);
    assert_eq!(reserved_pool_cap_for(true), RESERVED_POOL_MAX_WINE);
}

#[test]
fn pool_sizing_adapts_to_dxgi_local_budget_and_honors_env_override() {
    const GIB: u64 = 1 << 30;
    // Unknown or >= 9 GiB budget keeps 64 MiB pools on native Windows.
    assert_eq!(pool_pages_for_budget(None, false, None), POOL_PAGES);
    assert_eq!(pool_pages_for_budget(None, false, Some(0)), POOL_PAGES);
    assert_eq!(pool_pages_for_budget(None, false, Some(LOW_VRAM_BUDGET_BYTES)), POOL_PAGES);
    assert_eq!(pool_pages_for_budget(None, false, Some(12 * GIB)), POOL_PAGES);
    // 6.5 GiB .. 9 GiB (e.g. 8 GiB GPU with ~7.1 GiB DXGI local budget) uses 32 MiB pools.
    assert_eq!(pool_pages_for_budget(None, false, Some(LOW_VRAM_BUDGET_BYTES - 1)), LOW_VRAM_POOL_PAGES);
    assert_eq!(pool_pages_for_budget(None, false, Some(7 * GIB)), LOW_VRAM_POOL_PAGES);
    assert_eq!(pool_pages_for_budget(None, false, Some(TIGHT_VRAM_BUDGET_BYTES)), LOW_VRAM_POOL_PAGES);
    // < 6.5 GiB tight budget uses 4 MiB pools for finer reclamation.
    assert_eq!(pool_pages_for_budget(None, false, Some(TIGHT_VRAM_BUDGET_BYTES - 1)), TIGHT_VRAM_POOL_PAGES);
    assert_eq!(pool_pages_for_budget(None, false, Some(5 * GIB)), TIGHT_VRAM_POOL_PAGES);
    // Wine always defaults to 16 MiB regardless of reported budget.
    assert_eq!(pool_pages_for_budget(None, true, Some(16 * GIB)), WINE_POOL_PAGES);
    // Explicit UCL_VRAM_POOL_MB overrides low and tight budgets cleanly.
    assert_eq!(pool_pages_for_budget(Some("64"), false, Some(5 * GIB)), 1024);
    assert_eq!(pool_pages_for_budget(Some("16"), false, Some(16 * GIB)), 256);
}

#[test]
fn pool_pages_cache_pre_device_query_does_not_lock_out_low_vram_adaptation() {
    const GIB: u64 = 1 << 30;
    let cache = PoolPagesCache::new();

    // Calling without a device (as pages_pool_heap_bytes() may before Pages::new) returns the
    // default fallback without querying DXGI and WITHOUT latching the cache.
    assert_eq!(
        cache.resolve(None, false, false, || unreachable!("must not query budget when dev is None")),
        POOL_PAGES
    );
    // Explicit env and Wine still work on pre-device queries without latching.
    assert_eq!(
        cache.resolve(Some("32"), false, false, || unreachable!("explicit env must skip query")),
        512
    );
    assert_eq!(
        cache.resolve(None, true, false, || unreachable!("Wine must skip query")),
        WINE_POOL_PAGES
    );

    // Once Pages::new(dev) resolves with a real low-VRAM device (7 GiB budget), the adapted
    // 32 MiB pool size latches and is returned to all later dev=None and dev=Some callers.
    assert_eq!(
        cache.resolve(None, false, true, || Some(7 * GIB)),
        LOW_VRAM_POOL_PAGES
    );
    assert_eq!(
        cache.resolve(None, false, false, || unreachable!("latched value must be reused for dev=None")),
        LOW_VRAM_POOL_PAGES
    );
    assert_eq!(
        cache.resolve(None, false, true, || unreachable!("latched value must be reused for dev=Some")),
        LOW_VRAM_POOL_PAGES
    );

    // Also verify tight-VRAM (< 6.5 GiB) adaptation is not locked out by an earlier dev=None call.
    let tight_cache = PoolPagesCache::new();
    assert_eq!(
        tight_cache.resolve(None, false, false, || unreachable!()),
        POOL_PAGES
    );
    assert_eq!(
        tight_cache.resolve(None, false, true, || Some(5 * GIB)),
        TIGHT_VRAM_POOL_PAGES
    );
    assert_eq!(
        tight_cache.resolve(None, false, false, || unreachable!()),
        TIGHT_VRAM_POOL_PAGES
    );
}

#[test]
fn pages_eligible_enforces_tier1_depth_3d_and_lazy_guards() {
    let base_2d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let depth_2d = D3D12_RESOURCE_DESC {
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..base_2d
    };
    let tex_3d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..base_2d
    };
    let tex_1d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        ..base_2d
    };

    // Tier 1 without zero heap: 2D color RT/UAV/sampled allowed with lazy off; depth-stencil and 3D go to arenas.
    assert_eq!(pages_eligible(&base_2d, D3D12_TILED_RESOURCES_TIER_1.0).0, true);
    assert_eq!(pages_eligible(&base_2d, D3D12_TILED_RESOURCES_TIER_1.0).1, false);
    assert_eq!(pages_eligible(&depth_2d, D3D12_TILED_RESOURCES_TIER_1.0).0, false);
    assert_eq!(pages_eligible(&tex_3d, D3D12_TILED_RESOURCES_TIER_1.0).0, false);
    assert_eq!(pages_eligible(&tex_1d, D3D12_TILED_RESOURCES_TIER_1.0).0, false);

    // Tier 1 with shared 64 KiB zero heap: read-only sampled 2D permits lazy mip levels (even
    // carrying ALLOW_SIMULTANEOUS_ACCESS / ALLOW_CROSS_ADAPTER), while writable RT/UAV/DS
    // textures keep lazy off so the shared zero tile stays read-only.
    let sampled_2d = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..base_2d };
    let sim_2d = D3D12_RESOURCE_DESC {
        Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
        ..base_2d
    };
    assert_eq!(pages_eligible_with_zero(&sampled_2d, D3D12_TILED_RESOURCES_TIER_1.0, true), (true, true, ""));
    assert_eq!(pages_eligible_with_zero(&sim_2d, D3D12_TILED_RESOURCES_TIER_1.0, true), (true, true, ""));
    assert_eq!(sampled_reserved_flags(sim_2d.Flags), D3D12_RESOURCE_FLAG_NONE);
    assert_eq!(sampled_reserved_flags(base_2d.Flags), D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    assert_eq!(sampled_reserved_flags(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE), D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
    assert_eq!(pages_eligible_with_zero(&sampled_2d, D3D12_TILED_RESOURCES_TIER_1.0, false), (true, false, ""));
    assert_eq!(pages_eligible_with_zero(&base_2d, D3D12_TILED_RESOURCES_TIER_1.0, true).1, false);
    assert_eq!(pages_eligible_with_zero(&depth_2d, D3D12_TILED_RESOURCES_TIER_1.0, true).0, false);

    // Tier 1 Wine lazy threshold uses a two-tier cap: >=512 KiB below 7/8 cap,
    // >=1 MiB up to cap, and aliasing-only (`u64::MAX`) at/above cap; explicit env override wins.
    assert_eq!(WINE_TIER1_LAZY_SAMPLED_MIN_BYTES, 512 * 1024);
    assert_eq!(WINE_TIER1_LAZY_HIGH_MIN_BYTES, 1024 * 1024);
    assert_eq!(sampled_pages_min_bytes_effective(u64::MAX, true, true, 0, 8192), WINE_TIER1_LAZY_SAMPLED_MIN_BYTES);
    assert_eq!(sampled_pages_min_bytes_effective(u64::MAX, true, true, 7167, 8192), WINE_TIER1_LAZY_SAMPLED_MIN_BYTES);
    assert_eq!(sampled_pages_min_bytes_effective(u64::MAX, true, true, 7168, 8192), WINE_TIER1_LAZY_HIGH_MIN_BYTES);
    assert_eq!(sampled_pages_min_bytes_effective(u64::MAX, true, true, 8191, 8192), WINE_TIER1_LAZY_HIGH_MIN_BYTES);
    assert_eq!(sampled_pages_min_bytes_effective(u64::MAX, true, true, 8192, 8192), u64::MAX);
    assert_eq!(sampled_pages_min_bytes_effective(u64::MAX, true, true, 9000, 0), WINE_TIER1_LAZY_SAMPLED_MIN_BYTES);
    assert_eq!(sampled_pages_min_bytes_effective(u64::MAX, false, true, 0, 8192), u64::MAX);
    assert_eq!(sampled_pages_min_bytes_effective(u64::MAX, true, false, 0, 8192), u64::MAX);
    assert_eq!(sampled_pages_min_bytes_effective(256 * 1024, true, true, 9000, 8192), 256 * 1024);
    // UCL_VRAM_TIER1_LAZY_MIN_KB overrides only the lazy threshold while preserving cap, 7/8 high tier,
    // and the effective_lazy && has_zero_heap guard.
    assert_eq!(tier1_lazy_min_bytes_for(None), (512 * 1024, 1024 * 1024));
    assert_eq!(tier1_lazy_min_bytes_for(Some("256")), (256 * 1024, 512 * 1024));
    assert_eq!(tier1_lazy_min_bytes_for(Some("128")), (128 * 1024, 256 * 1024));
    assert_eq!(tier1_lazy_min_bytes_for(Some("64")), (64 * 1024, 256 * 1024));
    assert_eq!(sampled_pages_min_bytes_effective_with(u64::MAX, true, true, 0, 8192, 256 * 1024, 512 * 1024), 256 * 1024);
    assert_eq!(sampled_pages_min_bytes_effective_with(u64::MAX, true, true, 7168, 8192, 256 * 1024, 512 * 1024), 512 * 1024);
    assert_eq!(sampled_pages_min_bytes_effective_with(u64::MAX, true, true, 8192, 8192, 256 * 1024, 512 * 1024), u64::MAX);
    assert_eq!(sampled_pages_min_bytes_effective_with(u64::MAX, false, true, 0, 8192, 256 * 1024, 512 * 1024), u64::MAX);
    assert_eq!(sampled_pages_min_bytes_effective_with(u64::MAX, true, false, 0, 8192, 256 * 1024, 512 * 1024), u64::MAX);
    assert_eq!(tier1_lazy_max_textures_for(None, true), WINE_TIER1_LAZY_MAX_TEXTURES);
    assert_eq!(tier1_lazy_max_textures_for(None, false), 0);
    assert_eq!(tier1_lazy_max_textures_for(Some("0"), true), 0);
    assert_eq!(tier1_lazy_max_textures_for(Some("900"), false), 900);

    // Contiguous zero-heap range builder emits FLAG_NONE chunks when zero_tiles > 1 and
    // falls back to REUSE_SINGLE_TILE only for a 1-tile zero heap.
    let (mut flags, mut offsets, mut counts) = (Vec::new(), Vec::new(), Vec::new());
    fill_zero_tile_ranges(0, 64, &mut flags, &mut offsets, &mut counts);
    assert!(flags.is_empty() && offsets.is_empty() && counts.is_empty());

    fill_zero_tile_ranges(22, 64, &mut flags, &mut offsets, &mut counts);
    assert_eq!(flags, vec![D3D12_TILE_RANGE_FLAG_NONE]);
    assert_eq!(offsets, vec![0]);
    assert_eq!(counts, vec![22]);

    fill_zero_tile_ranges(86, 64, &mut flags, &mut offsets, &mut counts);
    assert_eq!(flags, vec![D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NONE]);
    assert_eq!(offsets, vec![0, 0]);
    assert_eq!(counts, vec![64, 22]);

    fill_zero_tile_ranges(128, 64, &mut flags, &mut offsets, &mut counts);
    assert_eq!(flags, vec![D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NONE]);
    assert_eq!(offsets, vec![0, 0]);
    assert_eq!(counts, vec![64, 64]);

    fill_zero_tile_ranges(22, 1, &mut flags, &mut offsets, &mut counts);
    assert_eq!(flags, vec![D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE]);
    assert_eq!(offsets, vec![0]);
    assert_eq!(counts, vec![22]);

    // Tier-1 NULL/zero-block superpage mode defaults on for the PS5 only, and honors
    // UCL_VRAM_TIER1_BIND_ZERO overrides.
    assert!(tier1_null_tiles_safe_for(None, true));
    assert!(!tier1_null_tiles_safe_for(None, false));
    assert!(!tier1_null_tiles_safe_for(Some("1"), true));
    assert!(!tier1_null_tiles_safe_for(Some("true"), true));
    assert!(tier1_null_tiles_safe_for(Some("0"), false));
    assert!(tier1_null_tiles_safe_for(Some("off"), false));
    // the PS5's adapter, as the device names it; other Wine Tier-1 GPUs are not it
    assert!(adapter_is_ps5("PS5 (8160 MiB VRAM), feature level 11_0"));
    assert!(adapter_is_ps5("PS5"));
    assert!(!adapter_is_ps5(""));
    assert!(!adapter_is_ps5("AMD Radeon RX 6800 (16368 MiB VRAM)"));
    assert!(!adapter_is_ps5("PS50 (0 MiB VRAM)"));

    // Whole-resource lazy group for 2D arrays covers all tiles and 0..mips in one group.
    let whole = Levels::whole(64, 10).unwrap();
    assert_eq!(whole.groups, vec![(0, 0, 64, false)]);
    assert_eq!(whole.levels_of(0), 0..10);
    assert_eq!(whole.group_of(0), 0);
    assert_eq!(whole.group_of(9), 0);
    assert!(Levels::whole(0, 10).is_none());
    assert!(Levels::whole(64, 0).is_none());

    // level_pages default: on under Wine, off on native Windows; explicit env overrides both.
    assert!(level_pages_for(None, true));
    assert!(!level_pages_for(None, false));
    assert!(!level_pages_for(Some("0"), true));
    assert!(level_pages_for(Some("1"), false));

    // Tier 2: 2D color and depth-stencil allowed with lazy permitted; 3D still requires Tier 3.
    assert_eq!(pages_eligible(&base_2d, D3D12_TILED_RESOURCES_TIER_2.0).0, true);
    assert_eq!(pages_eligible(&base_2d, D3D12_TILED_RESOURCES_TIER_2.0).1, true);
    assert_eq!(pages_eligible(&depth_2d, D3D12_TILED_RESOURCES_TIER_2.0).0, true);
    assert_eq!(pages_eligible(&tex_3d, D3D12_TILED_RESOURCES_TIER_2.0).0, false);

    // Tier 3: 3D allowed with lazy permitted.
    assert_eq!(pages_eligible(&tex_3d, D3D12_TILED_RESOURCES_TIER_3.0).0, true);
    assert_eq!(pages_eligible(&tex_3d, D3D12_TILED_RESOURCES_TIER_3.0).1, true);
}

#[test]
fn sampled_pages_eligible_skips_small_non_aliasing_textures_on_tier1_wine() {
    assert_eq!(sampled_pages_min_bytes_for(None, D3D12_TILED_RESOURCES_TIER_1.0, true), WINE_TIER1_SAMPLED_PAGES_MIN_BYTES);
    assert_eq!(sampled_pages_min_bytes_for(None, D3D12_TILED_RESOURCES_TIER_2.0, true), 0);
    assert_eq!(sampled_pages_min_bytes_for(None, D3D12_TILED_RESOURCES_TIER_1.0, false), 0);
    assert_eq!(sampled_pages_min_bytes_for(Some("128"), D3D12_TILED_RESOURCES_TIER_1.0, true), 128 * 1024);

    let mut pages = std::collections::HashMap::new();
    pages.insert(0x2000_0000usize, Page { tile: (0, 0), users: 1, idle_since: None });

    // Default Tier-1 Wine (`u64::MAX`): non-aliasing sampled textures of any size stay on
    // buddy-allocated committed resources to conserve kernel VM map entries.
    assert!(!sampled_pages_eligible(0x3000_0000, Some(64 * 1024), WINE_TIER1_SAMPLED_PAGES_MIN_BYTES, &pages));
    assert!(!sampled_pages_eligible(0x3000_0000, Some(1024 * 1024), WINE_TIER1_SAMPLED_PAGES_MIN_BYTES, &pages));
    assert!(!sampled_pages_eligible(0x3000_0000, None, WINE_TIER1_SAMPLED_PAGES_MIN_BYTES, &pages));
    // Overlapping an active page (e.g. SRV aliasing a UAV/RT) still uses shared Pages.
    assert!(sampled_pages_eligible(0x2000_7400, Some(230 * 1024), WINE_TIER1_SAMPLED_PAGES_MIN_BYTES, &pages));
    // Explicit numeric threshold allows textures >= threshold while skipping smaller non-aliasing ones.
    assert!(!sampled_pages_eligible(0x3000_0000, Some(64 * 1024), 512 * 1024, &pages));
    assert!(sampled_pages_eligible(0x3000_0000, Some(512 * 1024), 512 * 1024, &pages));
    // min_bytes == 0 -> all sizes eligible.
    assert!(sampled_pages_eligible(0x3000_0000, Some(4096), 0, &pages));
}

#[test]
fn force_reclaim_before_respects_gpu_cutoff_timestamp() {
    let t0 = std::time::Instant::now();
    let cutoff = t0 + std::time::Duration::from_millis(50);
    let after = t0 + std::time::Duration::from_millis(100);

    let mut pool = TilePool::new();
    pool.add_heap_at(0, 2, false);
    let tiles = pool.take_batch(2, None, false, t0, 2, || None).unwrap();
    assert_eq!(tiles.len(), 2);

    let mut pages = std::collections::HashMap::new();
    let mut extra = std::collections::HashMap::new();
    let mut idle = std::collections::VecDeque::new();
    pages.insert(0x1000_0000, Page { tile: tiles[0], users: 0, idle_since: Some(t0) });
    idle.push_back((PageKey::Own(0x1000_0000), t0));
    pages.insert(0x2000_0000, Page { tile: tiles[1], users: 0, idle_since: Some(after) });
    idle.push_back((PageKey::Own(0x2000_0000), after));

    // Only entries stamped <= cutoff move from idle -> cooling -> free.
    sweep_idle_before(&mut idle, &mut pages, &mut extra, &mut pool.cooling, cutoff);
    assert!(!pages.contains_key(&0x1000_0000));
    assert!(pages.contains_key(&0x2000_0000), "newer idle entry after cutoff must stay untouched");
    pool.drain_cooling_before(cutoff);
    assert_eq!(pool.free_total, 1, "only pre-cutoff tile becomes free");
    assert!(pool.reclaim_empty_heaps(0, 2).is_empty(), "heap still has 1 post-cutoff tile");

    // Once cutoff advances past `after`, the second tile drains and the heap becomes reclaimable.
    sweep_idle_before(&mut idle, &mut pages, &mut extra, &mut pool.cooling, after);
    pool.drain_cooling_before(after);
    assert_eq!(pool.reclaim_empty_heaps(0, 2), vec![0]);
}

#[test]
fn lazy_breakdown_classifies_live_and_destroyed_touch_states() {
    let mut b = LazyBreakdown {
        destroyed_total: 10,
        destroyed_zero_pages: 7,
        destroyed_zero_blocks_2m: 9,
        destroyed_untouched: 4,
        destroyed_srv_only: 2,
        ..Default::default()
    };
    // 4 tiles (256 KiB): 0-page, completely untouched -> 1 x 2 MiB block, <512K
    b.record_live(4, 0, 0);
    // 8 tiles (512 KiB): 0-page, SRV-only -> 1 x 2 MiB block, 512K-1M
    b.record_live(8, 0, TOUCH_SRV);
    // 16 tiles (1 MiB): 0-page, SRV + barrier + copy + write -> 1 x 2 MiB block, 1-2M
    b.record_live(16, 0, TOUCH_SRV | TOUCH_BARRIER | TOUCH_COPY | TOUCH_WRITE);
    // 64 tiles (4 MiB): paged (4 tiles resident) -> 2 x 2 MiB blocks, >=2M
    b.record_live(64, 4, TOUCH_SRV | TOUCH_BARRIER);

    assert_eq!(b.live_total, 4);
    assert_eq!(b.live_zero_pages, 3);
    assert_eq!(b.live_zero_blocks_2m, 3);
    assert_eq!(b.live_paged, 1);
    assert_eq!(b.live_paged_blocks_2m, 2);
    assert_eq!(b.zero_untouched, 1);
    assert_eq!(b.zero_srv_only, 1);
    assert_eq!(b.zero_barrier, 1);
    assert_eq!(b.zero_copy, 1);
    assert_eq!(b.zero_write, 1);
    assert_eq!((b.size_lt_512k, b.size_512k_1m, b.size_1m_2m, b.size_ge_2m), (1, 1, 1, 1));
    let line = b.format_line();
    assert!(line.contains("live 4 (0-page 3 ~3x2M, paged 1 ~2x2M)"), "{line}");
    assert!(line.contains("untouched 1, srv-only 1, barrier 1, copy 1, write 1"), "{line}");
    assert!(line.contains("destroyed 10 (0-page 7 ~9x2M, untouched 4, srv-only 2)"), "{line}");
}

#[test]
fn classify_skipped_pages_reason_distinguishes_threshold_shape_flags_and_cap() {
    use super::super::super::title_textures::CommittedReason;
    let tex2d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    assert_eq!(classify_skipped_pages_reason(&tex2d, true, true, 100, 8192, u64::MAX), CommittedReason::BelowThreshold);
    assert_eq!(classify_skipped_pages_reason(&tex2d, true, true, 8192, 8192, u64::MAX), CommittedReason::LazyCap);
    assert_eq!(classify_skipped_pages_reason(&tex2d, false, true, 100, 8192, u64::MAX), CommittedReason::LazyNotAllowed);
    assert_eq!(classify_skipped_pages_reason(&tex2d, false, false, 100, 8192, u64::MAX), CommittedReason::NoZeroHeap);
    assert_eq!(classify_skipped_pages_reason(&tex2d, true, false, 100, 8192, u64::MAX), CommittedReason::NoZeroHeap);
    // Explicit finite configured_min skips only on size threshold even if lazy/zero_heap are off.
    assert_eq!(classify_skipped_pages_reason(&tex2d, false, false, 9000, 8192, 256 * 1024), CommittedReason::BelowThreshold);

    let tex3d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..tex2d };
    assert_eq!(classify_skipped_pages_reason(&tex3d, false, true, 100, 8192, u64::MAX), CommittedReason::Non2dArray);

    let msaa = D3D12_RESOURCE_DESC {
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 4, Quality: 0 },
        ..tex2d
    };
    assert_eq!(classify_skipped_pages_reason(&msaa, false, true, 100, 8192, u64::MAX), CommittedReason::Non2dArray);

    let target = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..tex2d };
    assert_eq!(classify_skipped_pages_reason(&target, false, true, 100, 8192, u64::MAX), CommittedReason::TargetFlags);
}
