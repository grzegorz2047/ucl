#![cfg(feature = "t-core-host")]
use super::{first_device, select_indices, Selector, LEVELS};

#[test]
fn selector_parsing() {
    assert_eq!(Selector::parse(""), Selector::Auto);
    assert_eq!(Selector::parse(" Auto "), Selector::Auto);
    assert_eq!(Selector::parse("WARP"), Selector::Warp);
    assert_eq!(Selector::parse("0"), Selector::Index(0));
    assert_eq!(Selector::parse("1"), Selector::Index(1));
    assert_eq!(Selector::parse("007"), Selector::Name("007".into()));
    assert_eq!(Selector::parse("+1"), Selector::Name("+1".into()));
    assert_eq!(Selector::parse("Radeon"), Selector::Name("radeon".into()));
    assert_eq!(Selector::parse(" RTX 3080 "), Selector::Name("rtx 3080".into()));
}

#[test]
fn selector_matching() {
    let nv = "NVIDIA GeForce RTX 3080";
    let amd = "AMD Radeon(TM) Graphics";
    assert!(Selector::Auto.allows(0, nv) && Selector::Auto.allows(1, amd));
    assert!(!Selector::Warp.allows(0, nv));
    assert!(Selector::Index(1).allows(1, amd) && !Selector::Index(1).allows(0, nv));
    let radeon = Selector::parse("radeon");
    assert!(radeon.allows(1, amd) && !radeon.allows(0, nv));
    assert!(Selector::parse("geforce rtx").allows(0, nv));
}

#[test]
fn numeric_selector_falls_back_to_model_token_when_out_of_range() {
    let gpus = [
        "NVIDIA GeForce RTX 5070",
        "AMD Radeon™ RX 7900XTX",
        "Intel® Arc™ A770 Graphics",
    ];
    // In-range numbers still pick by index.
    assert_eq!(select_indices(&gpus, &Selector::parse("0")), vec![0]);
    assert_eq!(select_indices(&gpus, &Selector::parse("1")), vec![1]);
    assert_eq!(select_indices(&gpus, &Selector::parse("2")), vec![2]);

    // Out-of-range numbers match standalone numeric model tokens (bounded by non-digits).
    assert_eq!(select_indices(&gpus, &Selector::parse("5070")), vec![0]);
    assert_eq!(select_indices(&gpus, &Selector::parse("7900")), vec![1]);
    assert_eq!(select_indices(&gpus, &Selector::parse("770")), vec![2]);

    // Empty adapter list produces no match.
    let empty: [&str; 0] = [];
    assert!(select_indices(&empty, &Selector::parse("0")).is_empty());

    // Partial digit substrings inside a larger model number must NOT match.
    let two = ["NVIDIA GeForce RTX 2080", "AMD Radeon(TM) Graphics"];
    assert!(select_indices(&two, &Selector::parse("2")).is_empty());
    assert!(select_indices(&two, &Selector::parse("208")).is_empty());
    assert!(select_indices(&two, &Selector::parse("80")).is_empty());
    assert_eq!(select_indices(&two, &Selector::parse("2080")), vec![0]);
}

/// The PS5 under prospero-win: vkd3d-proton on its RADV refuses 12_0 and gives 11_0. That GPU is
/// taken at 11_0 instead of nothing (WARP), and a GPU that gives 12_0 still wins over one
/// listed before it that gives only 11_0.
#[test]
fn a_gpu_without_12_0_is_used_at_11_0_and_12_0_wins() {
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_0};
    assert_eq!(LEVELS, [D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_11_0]);
    // "ps5" gives only 11_0, "rtx" any level, "none" nothing
    fn create(a: &&'static str, l: D3D_FEATURE_LEVEL) -> Option<&'static str> {
        (*a == "rtx" || (*a == "ps5" && l == D3D_FEATURE_LEVEL_11_0)).then_some(*a)
    }
    let mut asked = Vec::new();
    let got = first_device(&["ps5"], &LEVELS, |a, l| {
        asked.push((*a, l));
        create(a, l)
    });
    assert_eq!(got, Some((0, D3D_FEATURE_LEVEL_11_0, "ps5")));
    assert_eq!(asked, vec![("ps5", D3D_FEATURE_LEVEL_12_0), ("ps5", D3D_FEATURE_LEVEL_11_0)]);
    assert_eq!(first_device(&["ps5", "rtx"], &LEVELS, create), Some((1, D3D_FEATURE_LEVEL_12_0, "rtx")));
    assert_eq!(first_device(&["none"], &LEVELS, create), None);
    assert_eq!(first_device(&[] as &[&'static str], &LEVELS, create), None);
}
