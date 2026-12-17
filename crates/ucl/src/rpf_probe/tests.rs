#![cfg(feature = "t-core-host")]
use super::*;
use std::collections::BTreeMap;

struct SyntheticArchive {
    len: u64,
    position: u64,
    bytes: BTreeMap<u64, u8>,
    max_read: usize,
}

impl SyntheticArchive {
    fn new(len: u64) -> Self {
        Self {
            len,
            position: 0,
            bytes: BTreeMap::new(),
            max_read: 0,
        }
    }

    fn header(&mut self, offset: u64, toc: [u8; 32]) {
        let mut header = [0u8; 0x60];
        header[..4].copy_from_slice(pack::RPF9_MAGIC);
        header[4..8].copy_from_slice(&0x120u32.to_le_bytes());
        header[8..12].copy_from_slice(&0x100u32.to_le_bytes());
        header[12..16].copy_from_slice(&0x20u32.to_le_bytes());
        header[0x40..0x60].copy_from_slice(&toc);
        for (index, byte) in header.into_iter().enumerate() {
            self.bytes.insert(offset + index as u64, byte);
        }
    }

    fn magic_only(&mut self, offset: u64) {
        for (index, byte) in pack::RPF9_MAGIC.iter().copied().enumerate() {
            self.bytes.insert(offset + index as u64, byte);
        }
    }
}

impl Read for SyntheticArchive {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.max_read = self.max_read.max(buffer.len());
        let count =
            usize::try_from((self.len - self.position).min(buffer.len() as u64)).unwrap();
        buffer[..count].fill(0);
        let end = self.position + count as u64;
        for (&offset, &byte) in self.bytes.range(self.position..end) {
            buffer[(offset - self.position) as usize] = byte;
        }
        self.position = end;
        Ok(count)
    }
}

#[test]
fn bounds_reads_and_detects_repeated_nonzero_tocs() {
    let logical_len = CHUNK_SIZE as u64 * 3 + 0x1000;
    let mut archive = SyntheticArchive::new(logical_len);
    archive.header(0, [0x5a; 32]);
    archive.header(CHUNK_SIZE as u64 * 2 + 0x800, [0x5a; 32]);

    let probe = inspect(&mut archive, logical_len, 1).unwrap();
    assert!(probe.root_magic);
    assert_eq!(probe.headers, 2);
    assert_eq!(probe.shown.len(), 1);
    assert_eq!(probe.toc_evidence, TocEvidence::Encrypted);
    assert!(archive.max_read <= CHUNK_SIZE);
}

#[test]
fn does_not_guess_from_one_header_or_unbounded_top() {
    let mut archive = SyntheticArchive::new(0x1000);
    archive.header(0, [0x33; 32]);

    let probe = inspect(&mut archive, 0x1000, usize::MAX).unwrap();
    assert!(probe.root_magic);
    assert!(probe.shown.capacity() <= MAX_SHOWN_HEADERS);
    assert_eq!(probe.toc_evidence, TocEvidence::Unknown);
}

#[test]
fn keeps_different_or_zero_tocs_unclassified() {
    let mut different = SyntheticArchive::new(0x1800);
    different.header(0, [0x11; 32]);
    different.header(0x800, [0x22; 32]);
    assert_eq!(
        inspect(&mut different, 0x1800, 2).unwrap().toc_evidence,
        TocEvidence::Different
    );

    let mut zero = SyntheticArchive::new(0x1800);
    zero.header(0, [0; 32]);
    zero.header(0x800, [0; 32]);
    assert_eq!(
        inspect(&mut zero, 0x1800, 2).unwrap().toc_evidence,
        TocEvidence::Unknown
    );
}

#[test]
fn treats_truncated_headers_as_unknown() {
    let mut archive = SyntheticArchive::new(0x804);
    archive.header(0, [0x44; 32]);
    archive.magic_only(0x800);

    let probe = inspect(&mut archive, 0x804, 2).unwrap();
    assert_eq!(probe.headers, 2);
    assert_eq!(probe.truncated_headers, 1);
    assert_eq!(probe.toc_evidence, TocEvidence::Unknown);
}
