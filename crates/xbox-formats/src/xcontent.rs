//! Xbox 360 content packages (`CON `, `LIVE`, `PIRS`; big-endian): the plain metadata in front of an
//! STFS volume or of an SVOD one (Games on Demand, whose data lies in a folder `<file>.data`).
//!
//! The layout follows Xenia (BSD-3-Clause, <https://github.com/xenia-canary/xenia-canary>,
//! `src/xenia/kernel/xam/xcontent/xcontent.h`). No code was taken.

use crate::bytes::{be16, be32, text};

pub const MAGICS: [&[u8; 4]; 3] = [b"CON ", b"LIVE", b"PIRS"];
/// The header and the metadata, both pictures included.
pub const HEAD_LEN: usize = THUMBNAIL + 2 * THUMBNAIL_MAX;

const CONTENT_TYPE: usize = 0x344;
const MEDIA_ID: usize = 0x354;
const VERSION: usize = 0x358;
const TITLE_ID: usize = 0x360;
const DISC: usize = 0x366;
const DISCS: usize = 0x367;
const VOLUME_TYPE: usize = 0x3A9;
/// One name for each of nine languages, English first.
const DISPLAY_NAMES: usize = 0x411;
const DISPLAY_NAME_UNITS: usize = 128;
const LANGUAGES: usize = 9;
const TITLE_NAME: usize = 0x1691;
const TITLE_NAME_UNITS: usize = 64;
const THUMBNAIL_LEN: usize = 0x1712;
const TITLE_THUMBNAIL_LEN: usize = 0x1716;
const THUMBNAIL: usize = 0x171A;
const THUMBNAIL_MAX: usize = 0x4000;

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Package {
    pub title_id: u32,
    pub media_id: u32,
    pub version: u32,
    pub disc: u8,
    pub discs: u8,
    pub content_type: u32,
    /// Games on Demand: the package is only the header of the files beside it.
    pub svod: bool,
    pub name: Option<String>,
    /// The title's picture (PNG), else the package's.
    pub picture: Option<Vec<u8>>,
}

impl Package {
    /// The package is a game, not a save, an add-on, an update or a theme. An original Xbox game
    /// packed for the Xbox 360 (0x5000) is not one here: it needs that console's own emulator.
    pub fn is_game(&self) -> bool {
        const INSTALLED: u32 = 0x4000;
        const ON_DEMAND: u32 = 0x7000;
        const DEMO: u32 = 0x8_0000;
        const TITLE: u32 = 0xA_0000;
        const ARCADE: u32 = 0xD_0000;
        const COMMUNITY: u32 = 0x200_0000;
        matches!(self.content_type, INSTALLED | ON_DEMAND | DEMO | TITLE | ARCADE | COMMUNITY)
    }
}

pub fn is_package(head: &[u8]) -> bool {
    MAGICS.iter().any(|m| head.starts_with(*m))
}

/// Reads the start of a package (`HEAD_LEN` bytes, or all of a shorter file). `None`: not one.
pub fn parse(head: &[u8]) -> Option<Package> {
    if !is_package(head) {
        return None;
    }
    let string = |at: usize, units: usize| text((0..units).filter_map(|i| be16(head, at + 2 * i)));
    let name = string(TITLE_NAME, TITLE_NAME_UNITS).or_else(|| {
        (0..LANGUAGES).find_map(|i| string(DISPLAY_NAMES + 2 * DISPLAY_NAME_UNITS * i, DISPLAY_NAME_UNITS))
    });
    let picture = |len_at: usize, at: usize| {
        let len = be32(head, len_at)? as usize;
        let bytes = head.get(at..at + len.min(THUMBNAIL_MAX))?;
        (len <= THUMBNAIL_MAX && bytes.starts_with(PNG)).then(|| bytes.to_vec())
    };
    Some(Package {
        content_type: be32(head, CONTENT_TYPE)?,
        media_id: be32(head, MEDIA_ID)?,
        version: be32(head, VERSION)?,
        title_id: be32(head, TITLE_ID)?,
        disc: *head.get(DISC)?,
        discs: *head.get(DISCS)?,
        svod: be32(head, VOLUME_TYPE)? == 1,
        name,
        picture: picture(TITLE_THUMBNAIL_LEN, THUMBNAIL + THUMBNAIL_MAX)
            .or_else(|| picture(THUMBNAIL_LEN, THUMBNAIL)),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn sample(title_id: u32, content_type: u32, name: &str) -> Vec<u8> {
        let mut b = vec![0; HEAD_LEN];
        let mut put = |at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_be_bytes());
        put(CONTENT_TYPE, content_type);
        put(TITLE_ID, title_id);
        put(VOLUME_TYPE, 1);
        put(THUMBNAIL_LEN, PNG.len() as u32 + 1);
        b[..4].copy_from_slice(b"LIVE");
        b[DISCS] = 1;
        b[THUMBNAIL..THUMBNAIL + PNG.len()].copy_from_slice(PNG);
        for (i, u) in name.encode_utf16().enumerate() {
            b[TITLE_NAME + 2 * i..][..2].copy_from_slice(&u.to_be_bytes());
        }
        b
    }

    #[test]
    fn reads_the_metadata() {
        let p = parse(&sample(0x4D53_0001, 0x7000, "Żółty Test")).unwrap();
        assert_eq!((p.title_id, p.svod, p.discs), (0x4D53_0001, true, 1));
        assert_eq!(p.name.as_deref(), Some("Żółty Test"));
        assert_eq!(p.picture.map(|b| b.len()), Some(PNG.len() + 1));
    }

    #[test]
    fn the_name_of_any_language_stands_in_for_the_title() {
        let mut b = sample(1, 0xD_0000, "");
        assert_eq!(parse(&b).unwrap().name, None);
        b[DISPLAY_NAMES + 2 * DISPLAY_NAME_UNITS * 3 + 1] = b'D';
        assert_eq!(parse(&b).unwrap().name.as_deref(), Some("D"));
    }

    #[test]
    fn only_games_are_games() {
        let game = |t| parse(&sample(1, t, "a")).unwrap().is_game();
        assert!([0x4000, 0x7000, 0x8_0000, 0xD_0000].into_iter().all(game));
        assert!(![1, 2, 0x5000, 0x1_0000, 0xB_0000].into_iter().any(game));
    }

    #[test]
    fn cut_files_and_wrong_pictures_do_not_panic() {
        let good = sample(1, 0x7000, "a");
        for n in (0..good.len()).step_by(61) {
            let _ = parse(&good[..n]);
        }
        let mut bad = good;
        bad[THUMBNAIL_LEN..THUMBNAIL_LEN + 4].fill(0xFF);
        assert_eq!(parse(&bad).unwrap().picture, None);
    }
}
