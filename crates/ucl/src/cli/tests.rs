#![cfg(feature = "t-core-host")]
use super::*;

fn vecs(s: &[&str]) -> Vec<String> {
    s.iter().map(|x| (*x).to_string()).collect()
}

#[test]
fn value_and_numeric_helpers_reject_missing_and_malformed_inputs() {
    let a = vecs(&["--top"]);
    let mut p = Parser::new(&a);
    assert_eq!(p.next_arg(), Some("--top"));
    assert_eq!(p.parse_usize("--top").unwrap_err(), "--top needs a value");

    let a = vecs(&["--top", "--full"]);
    let mut p = Parser::new(&a);
    assert_eq!(p.next_arg(), Some("--top"));
    assert_eq!(p.parse_usize("--top").unwrap_err(), "--top needs a value");

    let a = vecs(&["--top", "abc"]);
    let mut p = Parser::new(&a);
    assert_eq!(p.next_arg(), Some("--top"));
    assert_eq!(p.parse_usize("--top").unwrap_err(), "invalid value for --top: abc");

    let a = vecs(&["--top", "-5"]);
    let mut p = Parser::new(&a);
    assert_eq!(p.next_arg(), Some("--top"));
    assert_eq!(p.parse_usize("--top").unwrap_err(), "invalid value for --top: -5");

    let a = vecs(&["--split", "2"]);
    let mut p = Parser::new(&a);
    assert_eq!(p.next_arg(), Some("--split"));
    assert!(p.parse_bool_01("--split").unwrap_err().contains("invalid value for --split: 2"));

    let a = vecs(&["--hash", "0xZZ"]);
    let mut p = Parser::new(&a);
    assert_eq!(p.next_arg(), Some("--hash"));
    assert!(p.parse_hex_u64("--hash").unwrap_err().contains("--hash:"));

    let a = vecs(&["--hash", "0xDeadBeef"]);
    let mut p = Parser::new(&a);
    assert_eq!(p.next_arg(), Some("--hash"));
    assert_eq!(p.parse_hex_u64("--hash").unwrap(), 0xDEAD_BEEF);

    assert_eq!(Parser::unexpected("--fnid"), "unknown option: --fnid; see `ucl --help`");
    assert_eq!(Parser::unexpected("extra"), "unexpected argument: extra; see `ucl --help`");
}
