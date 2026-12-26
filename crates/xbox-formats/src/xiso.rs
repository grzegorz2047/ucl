//! Disc images of both consoles (XDVDFS, also called GDFX or XISO; little-endian): finds a file in
//! the root folder without reading the rest.
//!
//! The layout follows hakuX (GPL-3.0-or-later, <https://github.com/rfandango/hakuX>,
//! `native/core/xdvdfs.c`) and Xenia (BSD-3-Clause,
//! <https://github.com/xenia-canary/xenia-canary>, `src/xenia/vfs/devices/disc_image_device.cc`).
//! No code was taken.

use std::io::{self, Read, Seek, SeekFrom};

use crate::bytes::{le16, le32};

const SECTOR: u64 = 0x800;
const MAGIC: &[u8; 20] = b"MICROSOFT*XBOX*MEDIA";
/// Where the game partition starts: an image of only that partition, two old rips' headers, then
/// full dumps of discs (Xbox 360 third and second layout, original Xbox).
const PARTITIONS: [u64; 6] = [0, 0xFB20, 0x2_0600, 0x208_0000, 0xFD9_0000, 0x1830_0000];
/// Root folders are a few KiB; anything over this is damage.
const MAX_FOLDER: u32 = 1 << 20;
/// A child offset of an entry that has none.
const PADDING: u16 = 0xFFFF;
const ENTRY_LEN: usize = 14;

/// A file of an image: where its bytes start and how many there are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    pub offset: u64,
    pub len: u32,
}

/// The root folder of an image.
#[derive(Debug)]
pub struct Root {
    partition: u64,
    table: Vec<u8>,
}

/// Fills `out` from `at`. `false`: the file ends before.
pub(crate) fn read_at(f: &mut (impl Read + Seek), at: u64, out: &mut [u8]) -> io::Result<bool> {
    f.seek(SeekFrom::Start(at))?;
    match f.read_exact(out) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

/// `None`: not an image of either console, or its root folder is damaged.
pub fn open(f: &mut (impl Read + Seek)) -> io::Result<Option<Root>> {
    for partition in PARTITIONS {
        let mut volume = [0; 28];
        if !read_at(f, partition + 32 * SECTOR, &mut volume)? || !volume.starts_with(MAGIC) {
            continue;
        }
        let (Some(sector), Some(len)) = (le32(&volume, 20), le32(&volume, 24)) else { continue };
        if !(ENTRY_LEN as u32..=MAX_FOLDER).contains(&len) {
            return Ok(None);
        }
        let mut table = vec![0; len as usize];
        let read = read_at(f, partition + u64::from(sector) * SECTOR, &mut table)?;
        return Ok(read.then_some(Root { partition, table }));
    }
    Ok(None)
}

impl Root {
    /// The file `name` (any case) of the root folder.
    pub fn find(&self, name: &str) -> Option<Extent> {
        // The folder is a binary tree ordered by name. Every entry is visited instead of searched
        // for: the tables are small, and images made by tools are not always ordered.
        let mut open = vec![0u16];
        // (a damaged table can point back: no more steps than entries fit)
        for _ in 0..self.table.len() / ENTRY_LEN + 1 {
            let at = usize::from(open.pop()?) * 4;
            let Some(entry) = self.table.get(at..).filter(|e| e.len() >= ENTRY_LEN) else { continue };
            let (left, right) = (le16(entry, 0)?, le16(entry, 2)?);
            if left == PADDING {
                continue; // the rest of a sector, not an entry
            }
            let folder = entry[12] & 0x10 != 0;
            let its_name = entry.get(ENTRY_LEN..ENTRY_LEN + usize::from(entry[13]));
            if !folder && its_name.is_some_and(|n| n.eq_ignore_ascii_case(name.as_bytes())) {
                return Some(Extent {
                    offset: self.partition + u64::from(le32(entry, 4)?) * SECTOR,
                    len: le32(entry, 8)?,
                });
            }
            open.extend([left, right].into_iter().filter(|&child| child != 0 && child != PADDING));
        }
        None
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Cursor;

    /// An image whose root folder holds `files`, each entry the right child of the one before.
    pub(crate) fn sample(partition: u64, files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut table = Vec::new();
        let mut data = Vec::new();
        for (i, (name, bytes)) in files.iter().enumerate() {
            let len = (ENTRY_LEN + name.len()).next_multiple_of(4);
            let next = if i + 1 < files.len() { (table.len() + len) / 4 } else { 0 };
            let sector = 34 + data.len() / SECTOR as usize;
            table.extend(0u16.to_le_bytes());
            table.extend((next as u16).to_le_bytes());
            table.extend((sector as u32).to_le_bytes());
            table.extend((bytes.len() as u32).to_le_bytes());
            table.extend([0x80, name.len() as u8]);
            table.extend(name.as_bytes());
            table.resize(table.len().next_multiple_of(4), 0xFF);
            data.extend(*bytes);
            data.resize(data.len().next_multiple_of(SECTOR as usize), 0);
        }
        let mut b = vec![0; partition as usize + 32 * SECTOR as usize];
        b.extend(MAGIC);
        b.extend(33u32.to_le_bytes());
        b.extend((table.len() as u32).to_le_bytes());
        b.resize(partition as usize + 33 * SECTOR as usize, 0);
        b.extend(&table);
        b.resize(partition as usize + 34 * SECTOR as usize, 0);
        b.extend(data);
        b
    }

    #[test]
    fn finds_files_in_every_kind_of_image() {
        for partition in [0, 0xFB20, 0x2_0600, 0x208_0000] {
            let image = sample(partition, &[("a.txt", b"one"), ("Default.XBE", b"two!"), ("z", b"3")]);
            let root = open(&mut Cursor::new(&image)).unwrap().expect("an image");
            let file = root.find("default.xbe").expect("the file");
            assert_eq!(&image[file.offset as usize..][..file.len as usize], b"two!", "{partition:#x}");
            assert!(root.find("z").is_some());
            assert_eq!(root.find("default.xex"), None);
        }
    }

    #[test]
    fn a_folder_that_points_at_itself_ends() {
        let mut image = sample(0, &[("a", b"1")]);
        let table = 33 * SECTOR as usize;
        for child in [1u16, 0xFFFE] {
            image[table..table + 2].copy_from_slice(&child.to_le_bytes());
            image[table + 2..table + 4].copy_from_slice(&child.to_le_bytes());
            assert_eq!(open(&mut Cursor::new(&image)).unwrap().unwrap().find("b"), None);
        }
    }

    #[test]
    fn other_files_and_cut_images_are_refused() {
        assert!(open(&mut Cursor::new(vec![0; 0x2_0000])).unwrap().is_none());
        let image = sample(0, &[("a", b"1")]);
        assert!(open(&mut Cursor::new(&image[..33 * SECTOR as usize + 4])).unwrap().is_none());
        let mut huge = image;
        huge[32 * SECTOR as usize + 24..][..4].fill(0xFF);
        assert!(open(&mut Cursor::new(&huge)).unwrap().is_none());
    }
}
