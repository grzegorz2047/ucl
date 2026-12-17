#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn default_data_folders_are_stable_per_process_and_separate_between_processes() {
    let temp = std::path::Path::new("temp");
    assert_eq!(default_data_dir(temp, 17, 42), temp.join("ucl_unit_data_17_42"));
    assert_eq!(default_data_dir(temp, 17, 42), default_data_dir(temp, 17, 42));
    assert_ne!(default_data_dir(temp, 17, 42), default_data_dir(temp, 18, 42));
    assert_ne!(default_data_dir(temp, 17, 42), default_data_dir(temp, 17, 43));
    assert_eq!(default_data_dir_process("ucl_unit_data_17_42"), Some(17));
    assert_eq!(default_data_dir_process("ucl_unit_data_17"), None);
    assert_eq!(default_data_dir_process("ucl_unit_data_17_42_extra"), None);
    assert_eq!(default_data_dir_process("ucl_unit_data_bad_42"), None);
}

#[test]
fn stale_default_data_folders_are_removed_only_after_their_process_ends() {
    let old = std::time::Duration::from_secs(25 * 60 * 60);
    let young = std::time::Duration::from_secs(23 * 60 * 60);
    assert!(stale_default_data_dir("ucl_unit_data_17_42", old, |pid| {
        assert_eq!(pid, 17);
        false
    }));
    assert!(!stale_default_data_dir("ucl_unit_data_17_42", old, |_| true));
    assert!(!stale_default_data_dir("ucl_unit_data_17_42", young, |_| false));
    assert!(!stale_default_data_dir("other_17_42", old, |_| false));
}

#[test]
fn current_process_default_data_folder_is_not_stale() {
    assert!(process_is_running(std::process::id()));
}
