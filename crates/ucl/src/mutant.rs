//! Compile-time gated mutant schemata switch (`--features mutants`, `UCL_MUTANT=<id>`).
//!
//! Lets a branch compile all of its targeted mutants into a single test binary and execute each
//! mutant via `UCL_MUTANT=<id>` without paying an incremental `rustc` + link cycle per mutant.
//! When the `mutants` Cargo feature is disabled (default dev and all release builds), [`on`]
//! folds to constant `false` so release binaries never emit mutant branches.

#[cfg(feature = "mutants")]
use std::sync::OnceLock;

#[cfg(feature = "mutants")]
static ACTIVE: OnceLock<u32> = OnceLock::new();

#[cfg(any(feature = "mutants", test))]
fn parse_mutant_id(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0)
}

#[cfg(feature = "mutants")]
fn active_id() -> u32 {
    *ACTIVE.get_or_init(|| parse_mutant_id(std::env::var("UCL_MUTANT").ok().as_deref()))
}

/// Returns `true` iff compiled with `--features mutants` and `UCL_MUTANT` equals `id` (`id > 0`).
/// Always constant `false` when the `mutants` feature is disabled.
#[inline(always)]
pub fn on(id: u32) -> bool {
    #[cfg(feature = "mutants")]
    {
        id != 0 && active_id() == id
    }
    #[cfg(not(feature = "mutants"))]
    {
        let _ = id;
        false
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn parse_mutant_id_handles_valid_zero_and_invalid_values() {
        assert_eq!(parse_mutant_id(None), 0);
        assert_eq!(parse_mutant_id(Some("")), 0);
        assert_eq!(parse_mutant_id(Some("0")), 0);
        assert_eq!(parse_mutant_id(Some(" 17 ")), 17);
        assert_eq!(parse_mutant_id(Some("abc")), 0);
        assert_eq!(parse_mutant_id(Some("-1")), 0);
    }

    #[test]
    fn mutant_zero_is_never_active() {
        assert!(!on(0));
    }

    #[cfg(not(feature = "mutants"))]
    #[test]
    fn without_mutants_feature_every_id_is_false() {
        assert!(!on(1));
        assert!(!on(17));
        assert!(!on(u32::MAX));
    }

    #[cfg(feature = "mutants")]
    #[test]
    fn with_mutants_feature_matches_only_active_id() {
        let active = active_id();
        assert!(!on(0));
        if active != 0 {
            assert!(on(active));
            assert!(!on(active.wrapping_add(1).max(1)));
        } else {
            assert!(!on(1));
            assert!(!on(17));
        }
    }
}
