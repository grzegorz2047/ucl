//! The hash `build.rs` gives the translators' sources (`UCL_TRANSLATOR_SOURCE_ID`,
//! `UCL_PER_LANE_SOURCE_ID`, `UCL_DIRECT_DXIL_SOURCE_ID`), part of the translated cache's identity
//! (`recomp::pso`), and the lists of those sources. `build.rs` includes this file (`#[path]`), so
//! its tests run with the crate's and check the very files it hashes.

use std::path::{Path, PathBuf};

/// The HLSL translator's sources (`UCL_TRANSLATOR_SOURCE_ID`), relative to the crate.
pub const TRANSLATOR_SOURCES: &[&str] = &[
    "src/gpu/dxbc.rs",
    "src/gpu/rdna2.rs",
    "src/gpu/rdna2_scan.rs",
    "src/gpu/rdna2_spec.rs",
    "src/gpu/rdna2_xbox.rs",
    "src/gpu/recomp/emit.rs",
    "src/gpu/recomp/emit/gfx.rs",
    "src/gpu/recomp/emit/image.rs",
    "src/gpu/recomp/emit/mem.rs",
    "src/gpu/recomp/emit/prelude.rs",
    "src/gpu/recomp/emit/salu.rs",
    "src/gpu/recomp/emit/shader.rs",
    "src/gpu/recomp/emit/valu.rs",
    "src/gpu/recomp/mesh_wave.rs",
    "src/gpu/recomp/mod.rs",
    "src/gpu/recomp/upper_lanes.rs",
    "src/gpu/recomp/x64_masks.rs",
    "src/gpu/shader.rs",
    "src/gpu/xbox.rs",
];

/// The per-lane form's sources (`UCL_PER_LANE`): part of only its own cache entries' identity,
/// so editing them does not invalidate the HLSL path's.
pub const PER_LANE_SOURCES: &[&str] = &[
    "src/gpu/recomp/lane_masks.rs",
    "src/gpu/recomp/lanes_on.rs",
    "src/gpu/recomp/lower.rs",
    "src/gpu/recomp/lower/analysis.rs",
    "src/gpu/recomp/lower/bridge.rs",
    "src/gpu/recomp/lower/driver.rs",
    "src/gpu/recomp/lower/mem.rs",
    "src/gpu/recomp/lower/salu.rs",
    "src/gpu/recomp/lower/valu.rs",
    "src/gpu/recomp/lower/wave.rs",
    "src/gpu/recomp/lower_dxil.rs",
    "src/gpu/recomp/ssa.rs",
];

/// The native pipeline layout's sources (`UCL_PIPELINE_LAYOUT_ID`).
pub const PREPARATION_LAYOUT_SOURCES: &[&str] = &[
    "src/hle/d3d12x/real/abi_roots.rs", // ABI root signatures and static-sampler visibility
    "src/hle/d3d12x/real/compute_pso.rs", // compute PSO build and pipeline-library store/load
    "src/hle/d3d12x/real/driver_blobs.rs", // graphics/compute driver-blob keys
    "src/hle/d3d12x/real/driver_cache.rs", // driver-blob generation and cache scope
    "src/hle/d3d12x/real/graphics_pso.rs", // legacy graphics PSO build and pipeline-library store/load
    "src/hle/d3d12x/real/graphics_stream.rs", // extended graphics stream build and pipeline-library store/load
    "src/hle/d3d12x/real/mesh_stream.rs", // console mesh stream translation and replay
    "src/hle/d3d12x/real/owned_desc.rs", // owned graphics/compute descriptors and shader keys
    "src/hle/d3d12x/real/preparation.rs", // offline pipeline preparation replay hooks
    "src/hle/d3d12x/real/pso_fixups.rs", // console-to-PC blend/format/topology sanitization
    "src/hle/d3d12x/real/streams.rs", // D3D12 pipeline-state subobject stream rewriting
    "src/hle/d3d12x/real/two_pass.rs", // two-pass mesh/GS pipeline build and registration
    "src/hle/d3d12x/real/two_pass_identity.rs", // driver-blob identities for stream pipelines
    "src/hle/d3d12x/gfx_records.rs", // normalized recipe fields and reconstruction
    "src/shaders/local_pipeline_library.rs", // local .plib consolidation and activation
    "src/shaders/pipeline_builds.rs", // compute/graphics preparation worker builds
    "src/shaders/pipeline_library.rs", // native ID3D12PipelineLibrary wrapper
];

/// The direct DXIL translator's sources (`UCL_DIRECT_DXIL`, `src/gpu/dxil`), part of only its own
/// cache entries' identity: every `.rs` file under `dir` but the test files (`*tests.rs`; a
/// `#[cfg(test)]` module inside the other files is left out by `add_code`), so a new one cannot be
/// forgotten.
pub fn direct_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("list direct DXIL sources") {
        let path = entry.expect("list direct DXIL sources").path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if path.is_dir() {
            direct_sources(&path, out);
        } else if name.ends_with(".rs") && !name.ends_with("tests.rs") {
            out.push(path);
        }
    }
}

/// The switches a source names: `UCL_` and capitals, digits or `_`, alone between quotes.
pub fn quoted_switches(source: &str) -> Vec<String> {
    let mut out: Vec<String> = source
        .split('"')
        .filter(|s| s.len() > 4 && s.starts_with("UCL_"))
        .filter(|s| s.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'))
        .map(str::to_owned)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// FNV-1a 64 of `bytes`, continuing `h`.
pub fn add(h: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *h ^= byte as u64;
        *h = h.wrapping_mul(0x100_0000_01b3);
    }
}

/// `add` of a text with each CRLF taken as LF. rustc reads both the same, but a checkout with
/// `core.autocrlf` has CRLF and one without has LF: hashed as bytes, the same commit got two
/// identities, and a build from a tree where one file was rewritten with LF a third, so none of
/// them found the others' translations.
pub fn add_source(h: &mut u64, text: &[u8]) {
    add(h, &lf(text));
}

/// `add` of a Rust source's code alone (`code_of`): a change to a comment, a doc comment, the
/// layout or an inline test module keeps the identity, so it no longer makes every translation
/// cold (about a minute at the first world frame of a run, and a run that looked warm and was not).
pub fn add_code(h: &mut u64, text: &[u8]) {
    add(h, &code_of(text));
}

fn lf(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.windows(2).position(|w| w == b"\r\n") {
        out.extend_from_slice(&rest[..at]);
        rest = &rest[at + 1..];
    }
    out.extend_from_slice(rest);
    out
}

/// A Rust source's code, CRLF taken as LF: comments (line, block, nested block, doc) and
/// whitespace between tokens become one space where they separate tokens and nothing at the
/// ends; literals keep every byte; a module under exactly `#[cfg(test)]` (`mod name;` or
/// `mod name { … }`, any visibility) goes, unless another attribute comes right before it (that
/// attribute would then belong to the next item). Anything else under `#[cfg(test)]` stays, as a
/// change there may still be one to what the translator makes in a test build only, and
/// dropping too much would let a real change keep a stale translation.
pub fn code_of(text: &[u8]) -> Vec<u8> {
    let t = lf(text);
    let mut out = Vec::with_capacity(t.len());
    let (mut i, mut gap, mut after_attribute) = (0, false, false);
    while i < t.len() {
        if !after_attribute {
            if let Some(end) = test_module_end(&t, i) {
                (i, gap) = (end, true);
                continue;
            }
        }
        let (kind, end) = token(&t, i);
        if kind == Tok::Trivia {
            (i, gap) = (end, true);
            continue;
        }
        // an attribute goes in whole, so a test module right after it is seen as such
        let attribute = attribute_end(&t, i);
        let stop = attribute.unwrap_or(end);
        while i < stop {
            let (kind, end) = token(&t, i);
            if kind == Tok::Trivia {
                gap = true;
            } else {
                if gap && !out.is_empty() {
                    out.push(b' ');
                }
                gap = false;
                out.extend_from_slice(&t[i..end]);
            }
            i = end;
        }
        after_attribute = attribute.is_some();
    }
    out
}

/// Where an attribute (`#[…]`, `#![…]`) that starts at `i` ends, if one does.
fn attribute_end(t: &[u8], i: usize) -> Option<usize> {
    if t.get(i) != Some(&b'#') {
        return None;
    }
    let mut j = skip_trivia(t, i + 1);
    if t.get(j) == Some(&b'!') {
        j = skip_trivia(t, j + 1);
    }
    if t.get(j) != Some(&b'[') {
        return None;
    }
    group_end(t, j)
}

#[derive(PartialEq)]
enum Tok {
    /// whitespace or a comment
    Trivia,
    /// an identifier or keyword
    Word,
    /// a literal, a lifetime, a digit or a punctuation byte
    Other,
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

/// The bytes of the UTF-8 character that starts with `b` (1 for a byte that starts none).
fn utf8_len(b: u8) -> usize {
    match b {
        0xF0..=0xF7 => 4,
        0xE0..=0xEF => 3,
        0xC0..=0xDF => 2,
        _ => 1,
    }
}

/// The end of a literal that starts at `i` with `q` and ends with an unescaped `q`.
fn quoted(t: &[u8], i: usize, q: u8) -> usize {
    let mut j = i + 1;
    while j < t.len() {
        match t[j] {
            b'\\' => j += 2,
            b if b == q => return j + 1,
            _ => j += 1,
        }
    }
    t.len()
}

/// The token at `i` (`i < t.len()`): its kind and where it ends.
fn token(t: &[u8], i: usize) -> (Tok, usize) {
    let n = t.len();
    let at = |k: usize| t.get(k).copied();
    let c = t[i];
    if c.is_ascii_whitespace() {
        return (Tok::Trivia, i + 1);
    }
    if c == b'/' && at(i + 1) == Some(b'/') {
        return (Tok::Trivia, t[i..].iter().position(|&b| b == b'\n').map_or(n, |p| i + p));
    }
    if c == b'/' && at(i + 1) == Some(b'*') {
        let (mut j, mut depth) = (i + 2, 1);
        while j < n && depth > 0 {
            match (t[j], at(j + 1)) {
                (b'/', Some(b'*')) => (j, depth) = (j + 2, depth + 1),
                (b'*', Some(b'/')) => (j, depth) = (j + 2, depth - 1),
                _ => j += 1,
            }
        }
        return (Tok::Trivia, j.min(n));
    }
    if c == b'"' {
        return (Tok::Other, quoted(t, i, b'"'));
    }
    if c == b'\'' {
        // a character literal ('x', '\n', 'é') or a lifetime ('a, 'static)
        match at(i + 1) {
            Some(b'\\') => return (Tok::Other, quoted(t, i, b'\'')),
            Some(b) if at(i + 1 + utf8_len(b)) == Some(b'\'') => return (Tok::Other, i + 2 + utf8_len(b)),
            _ => return (Tok::Other, i + 1),
        }
    }
    if is_ident(c) && !c.is_ascii_digit() {
        let mut j = i + 1;
        while j < n && is_ident(t[j]) {
            j += 1;
        }
        if matches!(&t[i..j], b"r" | b"br" | b"cr") {
            // a raw string: r"…", r#"…"#, … ends at a quote and as many hashes as it began with
            let hashes = t[j..].iter().take_while(|&&b| b == b'#').count();
            if at(j + hashes) == Some(b'"') {
                let mut k = j + hashes + 1;
                while k < n {
                    if t[k] == b'"' && t[k + 1..].iter().take(hashes).filter(|&&b| b == b'#').count() == hashes {
                        return (Tok::Other, k + 1 + hashes);
                    }
                    k += 1;
                }
                return (Tok::Other, n);
            }
        }
        return (Tok::Word, j);
    }
    (Tok::Other, i + 1)
}

fn skip_trivia(t: &[u8], mut i: usize) -> usize {
    while i < t.len() {
        let (kind, end) = token(t, i);
        if kind != Tok::Trivia {
            break;
        }
        i = end;
    }
    i
}

fn word_at(t: &[u8], i: usize) -> Option<&[u8]> {
    if i >= t.len() {
        return None;
    }
    match token(t, i) {
        (Tok::Word, end) => Some(&t[i..end]),
        _ => None,
    }
}

/// The end of the bracketed group that opens at `open`, literals and comments skipped.
fn group_end(t: &[u8], open: usize) -> Option<usize> {
    let (mut i, mut depth) = (open, 0usize);
    while i < t.len() {
        let (kind, end) = token(t, i);
        if kind == Tok::Other && end == i + 1 {
            match t[i] {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        return Some(end);
                    }
                }
                _ => {}
            }
        }
        i = end;
    }
    None
}

/// Where a module under exactly `#[cfg(test)]` that starts at `i` ends, if one does.
fn test_module_end(t: &[u8], i: usize) -> Option<usize> {
    const ATTR: &[u8] = b"#[cfg(test)]";
    if !t[i..].starts_with(ATTR) {
        return None;
    }
    let mut j = skip_trivia(t, i + ATTR.len());
    if word_at(t, j) == Some(b"pub") {
        j = skip_trivia(t, j + 3);
        if t.get(j) == Some(&b'(') {
            j = skip_trivia(t, group_end(t, j)?);
        }
    }
    if word_at(t, j) != Some(b"mod") {
        return None;
    }
    j = skip_trivia(t, j + 3);
    word_at(t, j)?;
    j = skip_trivia(t, token(t, j).1);
    match t.get(j) {
        Some(b';') => Some(j + 1),
        Some(b'{') => group_end(t, j),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
