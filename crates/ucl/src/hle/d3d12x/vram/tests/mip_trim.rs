use super::*;

#[test]
fn mip_trim_env_parsers_and_kill_switch_guards() {
    assert!(parse_mip_trim_pressure(None));
    assert!(parse_mip_trim_pressure(Some("")));
    assert!(parse_mip_trim_pressure(Some("1")));
    assert!(parse_mip_trim_pressure(Some("true")));
    assert!(!parse_mip_trim_pressure(Some("0")));
    assert!(!parse_mip_trim_pressure(Some("false")));
    assert!(!parse_mip_trim_pressure(Some(" OFF ")));

    assert_eq!(parse_pressure_mip_clamp(None), DEFAULT_PRESSURE_MIP_CLAMP);
    assert_eq!(parse_pressure_mip_clamp(Some("")), DEFAULT_PRESSURE_MIP_CLAMP);
    assert_eq!(parse_pressure_mip_clamp(Some("0")), 0);
    assert_eq!(parse_pressure_mip_clamp(Some("false")), 0);
    assert_eq!(parse_pressure_mip_clamp(Some("off")), 0);
    assert_eq!(parse_pressure_mip_clamp(Some("2")), 2);
    assert_eq!(parse_pressure_mip_clamp(Some("99")), MAX_PRESSURE_MIP_CLAMP);
    assert_eq!(parse_pressure_mip_clamp(Some("bogus")), DEFAULT_PRESSURE_MIP_CLAMP);

    let default_on = mip_trim_pressure_enabled();
    let default_clamp = pressure_mip_clamp();
    {
        let _off = set_test_mip_trim_pressure_enabled(false);
        let _c = set_test_pressure_mip_clamp(3);
        assert!(!mip_trim_pressure_enabled());
        assert_eq!(pressure_mip_clamp(), 3);
    }
    assert_eq!(mip_trim_pressure_enabled(), default_on);
    assert_eq!(pressure_mip_clamp(), default_clamp);
}

#[test]
fn effective_and_deferred_pressure_clamp_boundaries() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    assert_eq!(effective_pressure_clamp(8, 4, false, 3, 0), 0);
    assert_eq!(effective_pressure_clamp(8, 4, true, 3, 1), 0);
    assert_eq!(effective_pressure_clamp(3, 2, false, 1, 1), 0);
    assert_eq!(effective_pressure_clamp(8, 1, false, 3, 1), 0);
    assert_eq!(effective_pressure_clamp(8, 2, false, 0, 1), 0);
    assert_eq!(effective_pressure_clamp(4, 2, false, 1, 2), 1);
    assert_eq!(effective_pressure_clamp(5, 4, false, 3, 4), 2);
    assert_eq!(effective_pressure_clamp(10, 3, false, 2, 4), 2);

    let base = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512,
        Height: 512,
        DepthOrArraySize: 1,
        MipLevels: 6,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    assert_eq!(deferred_pressure_clamp(&base, false, 1), 1);
    assert_eq!(deferred_pressure_clamp(&base, false, 4), 3);
    assert_eq!(deferred_pressure_clamp(&base, false, 0), 0);
    assert_eq!(deferred_pressure_clamp(&base, true, 1), 0);
    assert_eq!(deferred_pressure_clamp(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..base }, false, 1), 0);
    assert_eq!(deferred_pressure_clamp(&D3D12_RESOURCE_DESC { DepthOrArraySize: 6, ..base }, false, 1), 0);
    assert_eq!(deferred_pressure_clamp(&D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }, ..base }, false, 1), 0);
    assert_eq!(deferred_pressure_clamp(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..base }, false, 1), 0);
    assert_eq!(deferred_pressure_clamp(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..base }, false, 1), 0);
    assert_eq!(deferred_pressure_clamp(&D3D12_RESOURCE_DESC { MipLevels: 3, ..base }, false, 1), 0);
}

#[test]
fn trim_cutoff_and_upload_skip_enforce_zero_black_tile_invariants() {
    // 6-mip texture: standard groups [0..1, 1..2, 2..3], packed tail [3..6] (`last_first = 3`).
    let make = || Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();

    // Baseline: no SRV and no hard pressure -> neither trim nor upload skip.
    let lv = make();
    assert_eq!(trim_cutoff_mip(&lv, false, 1), 0);
    assert_eq!(upload_skip_below_mip(&lv, true, false, 1), 0);

    // Pass 1 lossless: SRVs start at mip 2 -> trim_cutoff_mip == 2 even without hard pressure;
    // capped strictly at `last_first` so packed tail is never trimmed.
    let mut lv = make();
    lv.min_srv_mip = Some(2);
    assert_eq!(trim_cutoff_mip(&lv, false, 1), 2);
    assert_eq!(upload_skip_below_mip(&lv, true, false, 1), 0);
    assert_eq!(upload_skip_below_mip(&lv, true, true, 1), 2);
    lv.min_srv_mip = Some(5);
    assert_eq!(trim_cutoff_mip(&lv, false, 1), 3);

    // Pass 2 hard pressure without an observed SRV (`min_srv_mip == None`) trims and skips below
    // `pclamp` (future SRV creation/rewrite clamps `ResourceMinLODClamp`/`MostDetailedMip` to
    // `>= trimmed_min_mip`, preventing zero-tile reads).
    let lv = make();
    assert_eq!(trim_cutoff_mip(&lv, true, 1), 1);
    assert_eq!(upload_skip_below_mip(&lv, true, true, 1), 1);
    assert_eq!(trim_cutoff_mip(&lv, true, 2), 2);
    assert_eq!(upload_skip_below_mip(&lv, true, true, 2), 2);
    assert_eq!(upload_skip_below_mip(&lv, false, true, 2), 0);

    // Live unclamped SRV (`min_srv_mip == Some(0)`) MUST block Pass 2 trim & upload skip!
    let mut lv = make();
    lv.min_srv_mip = Some(0);
    assert_eq!(trim_cutoff_mip(&lv, true, 2), 0);
    assert_eq!(upload_skip_below_mip(&lv, true, true, 2), 0);

    // Already-clamped SRV (`min_srv_mip == Some(1)`) allows clamp=1 trim & skip, and preserves
    // `trimmed_min_mip` even after hard pressure clears.
    let mut lv = make();
    lv.min_srv_mip = Some(1);
    assert_eq!(trim_cutoff_mip(&lv, true, 1), 1);
    assert_eq!(upload_skip_below_mip(&lv, true, true, 1), 1);
    lv.trimmed_min_mip = 1;
    assert_eq!(trim_cutoff_mip(&lv, false, 1), 1);
    assert_eq!(upload_skip_below_mip(&lv, true, false, 1), 1);

    // Immunity: `gpu_written`, `owed != 0`, single-group (`Levels::whole`), `< 4` mips.
    let mut lv = make();
    lv.min_srv_mip = Some(2);
    lv.gpu_written = true;
    assert_eq!(trim_cutoff_mip(&lv, true, 2), 0);
    assert_eq!(upload_skip_below_mip(&lv, true, true, 2), 0);

    let mut lv = make();
    lv.min_srv_mip = Some(2);
    lv.owed = 1;
    assert_eq!(trim_cutoff_mip(&lv, true, 2), 0);

    let mut whole = Levels::whole(16, 6).unwrap();
    whole.min_srv_mip = Some(2);
    assert_eq!(trim_cutoff_mip(&whole, true, 1), 0);
    assert_eq!(upload_skip_below_mip(&whole, true, true, 1), 0);

    let mut short = Levels::new(&[(0, 4)], Some((4, 1)), 5, 3).unwrap();
    short.min_srv_mip = Some(1);
    assert_eq!(trim_cutoff_mip(&short, true, 1), 0);
    assert_eq!(upload_skip_below_mip(&short, true, true, 1), 0);
}

#[test]
fn clamp_srv_desc_min_lod_handles_all_dimensions_and_d3d12_rules() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

    // TEXTURE2D with MostDetailedMip == 0 raises ResourceMinLODClamp and leaves MostDetailedMip == 0.
    let mut srv2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 6, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
        },
    };
    assert!(!clamp_srv_desc_min_lod(&mut srv2d, 6, 0));
    assert!(!clamp_srv_desc_min_lod(&mut srv2d, 1, 1));
    assert!(clamp_srv_desc_min_lod(&mut srv2d, 6, 2));
    unsafe {
        assert_eq!(srv2d.Anonymous.Texture2D.MostDetailedMip, 0);
        assert_eq!(srv2d.Anonymous.Texture2D.MipLevels, 6);
        assert_eq!(srv2d.Anonymous.Texture2D.ResourceMinLODClamp, 2.0);
    }
    // Idempotent when already clamped >= target.
    assert!(!clamp_srv_desc_min_lod(&mut srv2d, 6, 2));
    assert!(!clamp_srv_desc_min_lod(&mut srv2d, 6, 1));
    // Clamps strictly below view end (`end - 1`).
    assert!(clamp_srv_desc_min_lod(&mut srv2d, 6, 9));
    unsafe {
        assert_eq!(srv2d.Anonymous.Texture2D.ResourceMinLODClamp, 5.0);
    }

    // MostDetailedMip > 0 && < target advances MostDetailedMip and leaves ResourceMinLODClamp == 0.0
    // (respecting D3D12 mutual exclusion between MostDetailedMip and ResourceMinLODClamp).
    let mut shifted = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 1, MipLevels: 4, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
        },
    };
    assert!(!clamp_srv_desc_min_lod(&mut shifted, 6, 1));
    assert!(clamp_srv_desc_min_lod(&mut shifted, 6, 3));
    unsafe {
        assert_eq!(shifted.Anonymous.Texture2D.MostDetailedMip, 3);
        assert_eq!(shifted.Anonymous.Texture2D.MipLevels, 2);
        assert_eq!(shifted.Anonymous.Texture2D.ResourceMinLODClamp, 0.0);
    }
    assert_eq!(srv_mip_range(6, Some(&shifted)), 3..5);

    // Single-mip view of mip 0 stays valid and untouched (`end == 1`).
    let mut one_mip = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
        },
        ..Default::default()
    };
    assert!(!clamp_srv_desc_min_lod(&mut one_mip, 6, 2));

    // All remaining mipmapped dimensions work; buffers and MSAA are ignored.
    for dim in [
        D3D12_SRV_DIMENSION_TEXTURE1D,
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        D3D12_SRV_DIMENSION_TEXTURE3D,
        D3D12_SRV_DIMENSION_TEXTURECUBE,
        D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
    ] {
        let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: dim, ..Default::default() };
        assert!(clamp_srv_desc_min_lod(&mut d, 6, 1), "dim {dim:?} should clamp");
        assert_eq!(srv_mip_range(6, Some(&d)), 1..6);
    }
    for dim in [D3D12_SRV_DIMENSION_BUFFER, D3D12_SRV_DIMENSION_TEXTURE2DMS, D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY] {
        let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: dim, ..Default::default() };
        assert!(!clamp_srv_desc_min_lod(&mut d, 6, 1), "dim {dim:?} must not clamp");
    }

    // Default TEXTURE2D SRV synthesis for NULL-desc SRVs.
    let tex2d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 6,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let synth = default_tex2d_srv_desc(&tex2d).expect("single-slice 2D default SRV");
    unsafe {
        assert_eq!(synth.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        assert_eq!(synth.Format, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(synth.Anonymous.Texture2D.MipLevels, 6);
    }
    let synth_all = default_tex2d_srv_desc(&D3D12_RESOURCE_DESC { MipLevels: 0, ..tex2d }).expect("0 mips -> u32::MAX");
    unsafe {
        assert_eq!(synth_all.Anonymous.Texture2D.MipLevels, u32::MAX);
    }
    assert!(default_tex2d_srv_desc(&D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..tex2d }).is_none());
    assert!(default_tex2d_srv_desc(&D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }, ..tex2d }).is_none());
    assert!(default_tex2d_srv_desc(&D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_UNKNOWN, ..tex2d }).is_none());
    assert!(default_tex2d_srv_desc(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..tex2d }).is_none());
}

#[test]
fn gpu_mip_trim_lossless_hard_pressure_srv_clamp_and_deferred_transfer() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        return;
    }
    let dev = dev.unwrap();
    if !tier2(&dev) {
        return;
    }
    unsafe {
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
    }

    let _trim_on = set_test_mip_trim_pressure_enabled(true);
    let _clamp_1 = set_test_pressure_mip_clamp(1);
    let _hard_on = set_test_hard_reclaim_enabled(true);
    let prev_lazy = LEVEL_PAGES_FOR_TEST.swap(true, std::sync::atomic::Ordering::SeqCst);
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(false, std::sync::atomic::Ordering::SeqCst);
    struct RestoreFlags(bool, bool);
    impl Drop for RestoreFlags {
        fn drop(&mut self) {
            LEVEL_PAGES_FOR_TEST.store(self.0, std::sync::atomic::Ordering::SeqCst);
            DEFERRED_LAZY_FOR_TEST.store(self.1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let _restore = RestoreFlags(prev_lazy, prev_deferred);

    let dev_raw = dev.as_raw();
    let dev_key = dev_raw as usize;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512,
        Height: 512,
        DepthOrArraySize: 1,
        MipLevels: 6,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let srv_desc = |most_detailed: u32, clamp: f32| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: most_detailed,
                MipLevels: 6 - most_detailed,
                PlaneSlice: 0,
                ResourceMinLODClamp: clamp,
            },
        },
    };
    let place_tex = |va: usize| -> ID3D12Resource {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            place_pages(
                dev_raw,
                va,
                &desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                std::ptr::null(),
                Some(2 << 20),
                &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID,
                &mut raw,
            )
        }
        .expect("place_pages must succeed for 512x512 6-mip RGBA8");
        assert!(hr >= 0 && !raw.is_null());
        unsafe { ID3D12Resource::from_raw(raw) }
    };

    let base_trimmed = trimmed_texture_count_for_test();
    let srv_heap: ID3D12DescriptorHeap = unsafe {
        dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 4,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })
    }
    .expect("create SRV descriptor heap");
    let cpu_handle = unsafe { srv_heap.GetCPUDescriptorHandleForHeapStart() }.ptr as u64;

    // --- Scenario A: Pass 1 lossless trim of unread top mips + SRV clamp + GPU-write clear ---
    let tex_a = place_tex(0x6100_0000);
    let key_a = tex_a.as_raw() as usize;
    unsafe {
        let fresh = map_levels(&tex_a, Some(&[0, 1, 2, 3, 4, 5]));
        assert_eq!(fresh, vec![0, 1, 2, 3, 4, 5]);
    }
    let full_tiles_a = mapped_level_tiles(key_a).expect("lazy levels");
    assert!(full_tiles_a >= 16, "512x512 RGBA8 6-mip texture must span >= 16 tiles, got {full_tiles_a}");

    // Title only ever samples from mip >= 2.
    let v2 = srv_desc(2, 0.0);
    assert!(prepare_and_note_srv_for_mip_trim(key_a, Some(&v2), || Some(desc)).is_none());
    assert_eq!(level_mip_trim_state(key_a), Some((Some(2), 0)));

    // Verify `lock_page_target_lifetime` stays active for adopted lazy targets when
    // `UCL_VRAM_ALIAS_INVALIDATE=0` as long as `UCL_MIP_TRIM_PRESSURE=1`, and skips when both are off.
    {
        let _alias_off = set_alias_invalidate_for_test(false);
        assert!(lock_page_target_lifetime(key_a).is_some(), "mip trim must keep page target lifetime gate active");
        let _trim_off = set_test_mip_trim_pressure_enabled(false);
        assert!(lock_page_target_lifetime(key_a).is_none(), "both kill switches off must bypass lifetime gate");
    }

    let (trimmed_n, trimmed_t) = unsafe { trim_levels_under_pressure(&dev, dev_key) };
    assert_eq!(trimmed_n, 1);
    assert!(trimmed_t >= 16, "mips 0 and 1 must release >= 16 tiles, got {trimmed_t}");
    let after_tiles_a = mapped_level_tiles(key_a).unwrap();
    assert_eq!(after_tiles_a, full_tiles_a - trimmed_t);
    assert_eq!(mapped_level_mask(key_a).unwrap() & 0b11, 0, "mips 0 and 1 must be unmapped");
    assert_ne!(mapped_level_mask(key_a).unwrap() & 0b100, 0, "mip 2 must remain mapped");
    assert_eq!(level_mip_trim_state(key_a), Some((Some(2), 2)));
    assert_eq!(trimmed_texture_count_for_test(), base_trimmed + 1);

    // Subsequent CPU upload must NOT remap trimmed mips 0 and 1.
    let remapped = unsafe { map_levels(&tex_a, Some(&[0, 1, 2, 3, 4, 5])) };
    assert!(remapped.is_empty(), "trimmed mips 0..2 must not be remapped by CPU upload");
    assert_eq!(mapped_level_tiles(key_a), Some(after_tiles_a));

    // New full-chain SRV (explicit and NULL desc) must be clamped to >= 2.0 and accepted by D3D12.
    let full_srv = srv_desc(0, 0.0);
    let clamped_a = prepare_and_note_srv_for_mip_trim(key_a, Some(&full_srv), || Some(desc))
        .expect("trimmed texture must clamp new full SRV");
    unsafe {
        assert_eq!(clamped_a.Anonymous.Texture2D.MostDetailedMip, 0);
        assert_eq!(clamped_a.Anonymous.Texture2D.ResourceMinLODClamp, 2.0);
        super::super::super::real::native_create_srv(&dev, tex_a.as_raw(), Some(&clamped_a), cpu_handle);
    }
    let clamped_null = prepare_and_note_srv_for_mip_trim(key_a, None, || Some(desc))
        .expect("trimmed texture must clamp NULL SRV");
    unsafe {
        assert_eq!(clamped_null.Anonymous.Texture2D.ResourceMinLODClamp, 2.0);
        super::super::super::real::native_create_srv(&dev, tex_a.as_raw(), Some(&clamped_null), cpu_handle);
    }
    // Atomic recording must have kept `min_srv_mip == Some(2)` (from clamped views, NOT 0).
    assert_eq!(level_mip_trim_state(key_a), Some((Some(2), 2)));
    let rewrite_clamped = clamp_srv_for_trimmed_target(key_a, Some(&full_srv), || Some(desc))
        .expect("deferred SRV rewrite clamp must honor trimmed_min_mip");
    unsafe {
        assert_eq!(rewrite_clamped.Anonymous.Texture2D.ResourceMinLODClamp, 2.0);
    }

    // GPU write (`map_levels(None)`) clears `trimmed_min_mip`, restores full mips, and makes the
    // texture immune to further trimming.
    let gpu_fresh = unsafe { map_levels(&tex_a, None) };
    assert!(gpu_fresh.contains(&0) && gpu_fresh.contains(&1));
    assert_eq!(mapped_level_tiles(key_a), Some(full_tiles_a));
    assert_eq!(level_mip_trim_state(key_a), Some((Some(2), 0)));
    assert_eq!(trimmed_texture_count_for_test(), base_trimmed);
    assert_eq!(unsafe { trim_levels_under_pressure(&dev, dev_key) }, (0, 0));

    // --- Scenario B: Pass 2 hard-pressure upload skip, unclamped-SRV protection, and kill switches ---
    let tex_b = place_tex(0x6140_0000);
    let key_b = tex_b.as_raw() as usize;
    let tex_c = place_tex(0x6180_0000);
    let key_c = tex_c.as_raw() as usize;
    // Texture C already has a live unclamped SRV reading mip 0.
    let unclamped_srv = srv_desc(0, 0.0);
    assert!(prepare_and_note_srv_for_mip_trim(key_c, Some(&unclamped_srv), || Some(desc)).is_none());
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::LocalOverOsBudget);
        // Texture B (no SRV yet): under hard pressure, upload skips mip 0 and records
        // `trimmed_min_mip = 1`; any SRV created later is clamped to `>= 1.0`.
        let fresh_b = unsafe { map_levels(&tex_b, Some(&[0, 1, 2, 3, 4, 5])) };
        assert!(!fresh_b.contains(&0) && fresh_b.contains(&1), "hard pressure must skip mip 0 when no SRV exists, got {fresh_b:?}");
        assert_eq!(mapped_level_mask(key_b).unwrap() & 1, 0);
        assert_ne!(mapped_level_mask(key_b).unwrap() & 2, 0);
        assert_eq!(level_mip_trim_state(key_b), Some((None, 1)));
        let clamped_b = prepare_and_note_srv_for_mip_trim(key_b, Some(&unclamped_srv), || Some(desc))
            .expect("new SRV created for trimmed texture under hard pressure must clamp to 1");
        assert_eq!(unsafe { clamped_b.Anonymous.Texture2D.ResourceMinLODClamp }, 1.0);
        assert_eq!(level_mip_trim_state(key_b), Some((Some(1), 1)));

        // Texture C (live unclamped SRV at mip 0): MUST still map mip 0 and MUST NOT be trimmed.
        let fresh_c = unsafe { map_levels(&tex_c, Some(&[0, 1, 2, 3, 4, 5])) };
        assert!(fresh_c.contains(&0), "live unclamped SRV must keep mip 0 mapped");
        assert_eq!(level_mip_trim_state(key_c), Some((Some(0), 0)));
        assert_eq!(unsafe { trim_levels_under_pressure(&dev, dev_key) }, (0, 0), "tex_b already skipped mip 0 and tex_c has unclamped SRV");
        assert_eq!(level_mip_trim_state(key_c), Some((Some(0), 0)), "tex_c (unclamped SRV) must never be trimmed");

        // Kill switch `UCL_PRESSURE_MIP_CLAMP=0` disables hard-pressure skip & clamp.
        let tex_d = place_tex(0x61C0_0000);
        let key_d = tex_d.as_raw() as usize;
        {
            let _clamp0 = set_test_pressure_mip_clamp(0);
            assert!(prepare_and_note_srv_for_mip_trim(key_d, Some(&unclamped_srv), || Some(desc)).is_none());
            let fresh_d = unsafe { map_levels(&tex_d, Some(&[0, 1, 2, 3, 4, 5])) };
            assert!(fresh_d.contains(&0), "UCL_PRESSURE_MIP_CLAMP=0 must map mip 0");
        }
        forget(key_d);
        drop(tex_d);

        // Kill switch `UCL_MIP_TRIM_PRESSURE=0` disables everything.
        let tex_e = place_tex(0x6200_0000);
        let key_e = tex_e.as_raw() as usize;
        {
            let _off = set_test_mip_trim_pressure_enabled(false);
            assert!(prepare_and_note_srv_for_mip_trim(key_e, Some(&unclamped_srv), || Some(desc)).is_none());
            let fresh_e = unsafe { map_levels(&tex_e, Some(&[0, 1, 2, 3, 4, 5])) };
            assert!(fresh_e.contains(&0), "UCL_MIP_TRIM_PRESSURE=0 must map mip 0");
        }
        forget(key_e);
        drop(tex_e);

        // Scenario C: Deferred placeholder SRV clamp under hard pressure + atomic `min_srv_mip`
        // recording + pre-seeded transfer into `Target::levels` upon materialization.
        DEFERRED_LAZY_FOR_TEST.store(true, std::sync::atomic::Ordering::SeqCst);
        let tex_def = place_tex(0x6240_0000);
        let key_def = tex_def.as_raw() as usize;
        assert!(is_deferred(key_def), "texture must start deferred");
        let clamped_def = prepare_and_note_srv_for_mip_trim(key_def, Some(&unclamped_srv), || Some(desc))
            .expect("deferred texture under hard pressure must clamp SRV");
        unsafe {
            assert_eq!(clamped_def.Anonymous.Texture2D.ResourceMinLODClamp, 1.0);
        }
        let real_def = unsafe { materialize_deferred(key_def, false, MaterializeWhy::Upload) }
            .expect("deferred texture must materialize");
        assert_eq!(level_mip_trim_state(key_def), Some((Some(1), 0)));
        // Now uploading mips 0..5 skips mip 0 cleanly because `min_srv_mip == Some(1)`.
        let fresh_def = unsafe { map_levels(&real_def, Some(&[0, 1, 2, 3, 4, 5])) };
        assert!(!fresh_def.contains(&0) && fresh_def.contains(&1));
        assert_eq!(level_mip_trim_state(key_def), Some((Some(1), 1)));
        drop(real_def);
        forget(key_def);
        drop(tex_def);
        DEFERRED_LAZY_FOR_TEST.store(false, std::sync::atomic::Ordering::SeqCst);

        // Scenario D: End-to-end `reclaim_under_pressure` runs `trim_levels_under_pressure`
        // before `barrier_cutoff` and unmaps unused top mips on live textures.
        let tex_r = place_tex(0x6280_0000);
        let key_r = tex_r.as_raw() as usize;
        {
            let _off_clamp = set_test_pressure_mip_clamp(0);
            let fresh_r = unsafe { map_levels(&tex_r, Some(&[0, 1, 2, 3, 4, 5])) };
            assert!(fresh_r.contains(&0));
        }
        let before_r = mapped_level_tiles(key_r).unwrap();
        let v1 = srv_desc(1, 0.0);
        assert!(prepare_and_note_srv_for_mip_trim(key_r, Some(&v1), || Some(desc)).is_none());
        unsafe { reclaim_under_pressure(&dev, dev_key); }
        let after_r = mapped_level_tiles(key_r).unwrap();
        assert!(after_r < before_r, "reclaim_under_pressure must trim mip 0 ({before_r} -> {after_r})");
        assert_eq!(mapped_level_mask(key_r).unwrap() & 1, 0);
        forget(key_r);
        drop(tex_r);
        // Scenario E: `note_copy_source_read` protects copy/resolve sources (direct + deferred)
        // from Pass 2 upload skipping and trimming, and lowers `trimmed_min_mip` when needed.
        let tex_cp = place_tex(0x62C0_0000);
        let key_cp = tex_cp.as_raw() as usize;
        note_copy_source_read(key_cp, Some(6)); // 6 % 6 == mip 0
        assert_eq!(level_mip_trim_state(key_cp), Some((Some(0), 0)));
        let fresh_cp = unsafe { map_levels(&tex_cp, Some(&[0, 1, 2, 3, 4, 5])) };
        assert!(fresh_cp.contains(&0), "copy source at mip 0 must not be skipped under hard pressure");
        assert_eq!(unsafe { trim_levels_under_pressure(&dev, dev_key) }, (0, 0));
        forget(key_cp);
        drop(tex_cp);

        // If a texture was already trimmed (`trimmed_min_mip == 1` via an observed clamped SRV)
        // before a copy reads mip 0, `note_copy_source_read(..., None)` clears `trimmed_min_mip`
        // and decrements `TRIMMED_TEXTURE_COUNT`.
        let before_trim_cnt = trimmed_texture_count_for_test();
        let tex_cp2 = place_tex(0x6300_0000);
        let key_cp2 = tex_cp2.as_raw() as usize;
        let v1_cp2 = srv_desc(1, 0.0);
        assert!(prepare_and_note_srv_for_mip_trim(key_cp2, Some(&v1_cp2), || Some(desc)).is_none());
        let fresh_cp2 = unsafe { map_levels(&tex_cp2, Some(&[0, 1, 2, 3, 4, 5])) };
        assert!(!fresh_cp2.contains(&0));
        assert_eq!(level_mip_trim_state(key_cp2), Some((Some(1), 1)));
        assert_eq!(trimmed_texture_count_for_test(), before_trim_cnt + 1);
        note_copy_source_read(key_cp2, None);
        assert_eq!(level_mip_trim_state(key_cp2), Some((Some(0), 0)));
        assert_eq!(trimmed_texture_count_for_test(), before_trim_cnt);
        forget(key_cp2);
        drop(tex_cp2);

        // Unmaterialized deferred copy source preserves `min_srv_mip = Some(0)` across materialization.
        DEFERRED_LAZY_FOR_TEST.store(true, std::sync::atomic::Ordering::SeqCst);
        let tex_cp_def = place_tex(0x6340_0000);
        let key_cp_def = tex_cp_def.as_raw() as usize;
        assert!(is_deferred(key_cp_def));
        note_copy_source_read(key_cp_def, None);
        let real_cp_def = unsafe { materialize_deferred(key_cp_def, false, MaterializeWhy::Copy) }
            .expect("deferred copy source must materialize");
        assert_eq!(level_mip_trim_state(key_cp_def), Some((Some(0), 0)));
        let fresh_cp_def = unsafe { map_levels(&real_cp_def, Some(&[0, 1, 2, 3, 4, 5])) };
        assert!(fresh_cp_def.contains(&0));
        drop(real_cp_def);
        forget(key_cp_def);
        drop(tex_cp_def);
        DEFERRED_LAZY_FOR_TEST.store(false, std::sync::atomic::Ordering::SeqCst);
    }

    // Cleanup verifies `TRIMMED_TEXTURE_COUNT` returns to baseline on `forget`.
    forget(key_a);
    forget(key_b);
    forget(key_c);
    drop((tex_a, tex_b, tex_c, srv_heap));
    assert_eq!(trimmed_texture_count_for_test(), base_trimmed);
}

#[test]
fn refused_min_mip_and_finest_mapped_mip_balance_global_count() {
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let mut lv = Levels::new(&[(0, 4), (4, 1)], Some((5, 1)), 6, 6).expect("levels");
    assert_eq!(lv.finest_mapped_mip(), None);
    // Only coarse packed tail (group 2 -> mip 2..6) mapped while mip 0..1 refused:
    lv.groups[2].3 = true;
    assert_eq!(lv.finest_mapped_mip(), Some(2));
    assert!(lv.set_refused_min_mip(2));
    assert!(!lv.set_refused_min_mip(2), "idempotent set must return false");
    assert_eq!(REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed), base + 1);
    // Repeated non-zero update lowers clamp without double-incrementing global count.
    lv.groups[1].3 = true;
    assert_eq!(lv.finest_mapped_mip(), Some(1));
    assert!(lv.set_refused_min_mip(1));
    assert_eq!(REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed), base + 1);
    // Mapping mip 0 clears refused_min_mip and restores global count.
    lv.groups[0].3 = true;
    assert_eq!(lv.finest_mapped_mip(), Some(0));
    assert!(lv.set_refused_min_mip(0));
    assert!(!lv.set_refused_min_mip(0));
    assert_eq!(REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed), base);
}

#[test]
fn pressure_clamp_hard_guard_protects_small_luts_and_non_2d_and_proactively_clamps_large_2d() {
    use crate::hle::d3d12x::governor::Level;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let base_2d = |w: u64, h: u32, mips: u16| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w,
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: mips,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };

    // HARD safety guard: < 512x512, thin LUT strips, 1D/3D, cube/array, RT/DS/UAV, and < 4 mips
    // ALWAYS return 0 even under max pressure clamp, over OS budget, and adaptive mip pressure.
    for (w, h) in [(64, 64), (256, 256), (511, 511), (1024, 32), (4096, 16), (2048, 1)] {
        let d = base_2d(w, h, 8);
        assert_eq!(deferred_pressure_clamp(&d, false, 4), 0, "must never clamp {w}x{h}");
        assert_eq!(effective_pressure_clamp_guarded(w, h, true, 8, 4, false, 3, 4), 0);
        assert_eq!(
            pressure_clamp_for_dims(w, h, None, Level::Critical, true, false, true),
            0,
            "hard guard must return 0 for {w}x{h} even at max pressure"
        );
        let lv = Levels::new(&[(0, 4), (4, 1)], Some((5, 1)), 6, 8).unwrap().with_desc(&d);
        assert_eq!(trim_cutoff_mip(&lv, true, 4), 0);
        assert_eq!(upload_skip_below_mip(&lv, true, true, 4), 0);
    }

    for blocked in [
        D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D, Width: 2048, Height: 1, ..base_2d(2048, 2048, 8) },
        D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, DepthOrArraySize: 64, ..base_2d(1024, 1024, 8) },
        D3D12_RESOURCE_DESC { DepthOrArraySize: 6, ..base_2d(1024, 1024, 8) },
        D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..base_2d(1024, 1024, 8) },
        D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..base_2d(1024, 1024, 8) },
        D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..base_2d(1024, 1024, 8) },
        D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..base_2d(1024, 1024, 8) },
        base_2d(1024, 1024, 3),
    ] {
        assert_eq!(deferred_pressure_clamp(&blocked, false, 4), 0);
        let lv = Levels::new(&[(0, 4), (4, 1)], Some((5, 1)), 6, blocked.MipLevels as u32)
            .unwrap()
            .with_desc(&blocked);
        assert_eq!(trim_cutoff_mip(&lv, true, 4), 0);
        assert_eq!(upload_skip_below_mip(&lv, true, true, 4), 0);
    }

    // Proactive local_pressure_only: clamps 1 mip on >= 1024x1024 2D textures, 0 on 512x512.
    assert_eq!(pressure_clamp_for_dims(512, 512, None, Level::Green, false, true, false), 0);
    assert_eq!(pressure_clamp_for_dims(1024, 1024, None, Level::Green, false, true, false), 1);
    assert_eq!(pressure_clamp_for_dims(2048, 2048, None, Level::Green, false, true, false), 1);
    assert_eq!(pressure_clamp_for_dims(4096, 4096, None, Level::Green, false, true, false), 1);

    // Over OS budget: escalates >= 4096 textures to 2 mips while keeping 1024x1024 at 1 mip.
    assert_eq!(pressure_clamp_for_dims(1024, 1024, None, Level::Green, false, false, true), 1);
    assert_eq!(pressure_clamp_for_dims(4096, 4096, None, Level::Green, false, false, true), 2);
    assert_eq!(pressure_clamp_for_dims(4096, 2048, None, Level::Green, false, false, true), 2);

    // Adaptive mip pressure (Codex Slice D): escalates >= 512 textures to 2 mips.
    assert_eq!(pressure_clamp_for_dims(1024, 1024, None, Level::Green, true, false, false), 2);
    assert_eq!(pressure_clamp_for_dims(512, 512, None, Level::Green, true, false, false), 2);

    // Explicit env clamp (including 0) ALWAYS wins.
    assert_eq!(pressure_clamp_for_dims(4096, 4096, Some(0), Level::Critical, true, false, true), 0);
    assert_eq!(pressure_clamp_for_dims(4096, 4096, Some(1), Level::Critical, true, false, true), 1);
}
