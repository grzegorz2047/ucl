//! Xbox 360 executables (`XEX2`, big-endian): the plain header in front of the image. The image
//! itself is usually encrypted; nothing here reads it.
//!
//! The layout follows Xenia (BSD-3-Clause, <https://github.com/xenia-canary/xenia-canary>,
//! `src/xenia/kernel/util/xex2_info.h`). No code was taken.

use crate::bytes::{be16, be32};

pub const MAGIC: &[u8; 4] = b"XEX2";
/// A header that says it is longer is read only this far.
pub const MAX_HEADERS: usize = 0x1_0000;

const HEADER_SIZE: usize = 0x08;
const OPTIONAL_COUNT: usize = 0x14;
const OPTIONAL: usize = 0x18;

const FILE_FORMAT_INFO: u32 = 0x0000_03FF;
const ORIGINAL_PE_NAME: u32 = 0x0001_83FF;
const EXECUTION_INFO: u32 = 0x0004_0006;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xex {
    pub title_id: u32,
    pub media_id: u32,
    pub version: u32,
    pub disc: u8,
    pub discs: u8,
    /// The image is encrypted with the console's retail or development key.
    pub encrypted: bool,
    /// The linker's name of the executable (`default.exe`), not a name for people.
    pub pe_name: Option<String>,
}

/// `major.minor.build.fix` of a packed version.
pub fn version_text(v: u32) -> String {
    format!("{}.{}.{}.{}", v >> 28, v >> 24 & 0xF, v >> 8 & 0xFFFF, v & 0xFF)
}

/// Reads the start of an XEX. `None`: not one, or its execution info is missing or outside `head`
/// (a system library has no title).
pub fn parse(head: &[u8]) -> Option<Xex> {
    if !head.starts_with(MAGIC) {
        return None;
    }
    let head = &head[..head.len().min(be32(head, HEADER_SIZE)? as usize)];
    // each optional header: its key, then its value or the offset of its data
    let optional = |key: u32| {
        let count = be32(head, OPTIONAL_COUNT)? as usize;
        (0..count.min(head.len() / 8))
            .map(|i| OPTIONAL + 8 * i)
            .find(|&at| be32(head, at) == Some(key))
            .and_then(|at| be32(head, at + 4))
            .map(|at| at as usize)
    };
    let info = optional(EXECUTION_INFO)?;
    Some(Xex {
        media_id: be32(head, info)?,
        version: be32(head, info.checked_add(4)?)?,
        title_id: be32(head, info.checked_add(0xC)?)?,
        disc: *head.get(info.checked_add(0x12)?)?,
        discs: *head.get(info.checked_add(0x13)?)?,
        encrypted: optional(FILE_FORMAT_INFO).and_then(|at| be16(head, at.checked_add(4)?)) == Some(1),
        pe_name: optional(ORIGINAL_PE_NAME).and_then(|at| {
            let len = be32(head, at)? as usize;
            let name = head.get(at.checked_add(4)?..at.checked_add(len)?)?;
            let name = name.split(|&c| c == 0).next()?;
            (!name.is_empty()).then(|| String::from_utf8_lossy(name).into_owned())
        }),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A header with the three optional headers `parse` reads.
    pub(crate) fn sample(title_id: u32, encrypted: bool) -> Vec<u8> {
        let (info, format, name) = (0x40usize, 0x60usize, 0x70usize);
        let mut b = vec![0; 0x90];
        let mut put = |at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_be_bytes());
        put(HEADER_SIZE, 0x90);
        put(OPTIONAL_COUNT, 3);
        for (i, (key, at)) in
            [(FILE_FORMAT_INFO, format), (ORIGINAL_PE_NAME, name), (EXECUTION_INFO, info)].into_iter().enumerate()
        {
            put(OPTIONAL + 8 * i, key);
            put(OPTIONAL + 8 * i + 4, at as u32);
        }
        put(info, 0x1234_5678);
        put(info + 4, 0x2000_0100);
        put(info + 0xC, title_id);
        put(info + 0x10, 0x0000_0102);
        put(format, 8);
        put(format + 4, u32::from(encrypted) << 16);
        put(name, 4 + 12);
        b[name + 4..name + 15].copy_from_slice(b"default.exe");
        b[..4].copy_from_slice(MAGIC);
        b
    }

    pub(crate) fn sample_disc(title_id: u32, disc: u8, discs: u8) -> Vec<u8> {
        let mut b = sample(title_id, true);
        b[0x40 + 0x12..0x40 + 0x14].copy_from_slice(&[disc, discs]);
        b
    }

    #[test]
    fn reads_the_execution_info() {
        let x = parse(&sample(0x4D53_0000, true)).unwrap();
        assert_eq!((x.title_id, x.media_id, x.version), (0x4D53_0000, 0x1234_5678, 0x2000_0100));
        assert_eq!((x.disc, x.discs, x.encrypted), (1, 2, true));
        assert_eq!(x.pe_name.as_deref(), Some("default.exe"));
        assert_eq!(version_text(x.version), "2.0.1.0");
        assert!(!parse(&sample(1, false)).unwrap().encrypted);
    }

    #[test]
    fn refuses_what_is_cut_or_points_outside() {
        let good = sample(1, true);
        for n in 0..good.len() {
            let _ = parse(&good[..n]); // must not panic
        }
        assert_eq!(parse(&good[..0x40]), None);
        let mut bad = good.clone();
        bad[OPTIONAL + 20..OPTIONAL + 24].copy_from_slice(&[0xFF; 4]);
        assert_eq!(parse(&bad), None);
        let mut none = good;
        none[OPTIONAL_COUNT..OPTIONAL_COUNT + 4].fill(0);
        assert_eq!(parse(&none), None);
    }

    #[test]
    fn a_huge_count_of_optional_headers_ends_with_the_file() {
        let mut b = sample(1, true);
        b[OPTIONAL_COUNT..OPTIONAL_COUNT + 4].fill(0xFF);
        assert_eq!(parse(&b).unwrap().title_id, 1);
    }
}
