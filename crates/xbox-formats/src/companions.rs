//! The files that belong to an Xbox 360 title: its other discs, and the add-ons and updates the user
//! put into folders beside it.
//!
//! Which folders are looked into, and that an update must be for the same edition, follows TrinityX360
//! v1.0.10 (`docs/GAME-CONTENT.md`, <https://github.com/grzegorz2047/TrinityX360>). No code was taken.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

use crate::xcontent::{self, Package};
use crate::{identify, titles_in, Container, Generation, Title};

/// The folders for packages, by name.
const INBOXES: [&str; 2] = ["dlc", "updates"];
const ADD_ON: u32 = 2;
const UPDATE: u32 = 0xB_0000;
/// Packages keep their folders of the console (`Content/<profile>/<title ID>/<type>/<file>`).
const DEPTH: u32 = 7;
/// Entries looked at in all, against a folder that is not what its name says.
const MOST_ENTRIES: usize = 20_000;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Packages {
    pub add_ons: Vec<PathBuf>,
    /// The newest for this edition of the title.
    pub update: Option<PathBuf>,
    /// Updates for another edition: they cannot be applied.
    pub other_updates: Vec<PathBuf>,
}

/// The packages for `title` in the folders `dlc` and `updates` of its own folder, of the folder above
/// an unpacked title's, and of `more`.
pub fn packages_for(title: &Title, more: &[PathBuf]) -> Packages {
    if title.generation != Generation::Xbox360 {
        return Packages::default();
    }
    let own = title.path.parent();
    let above = own.filter(|_| title.container == Container::Executable).and_then(Path::parent);
    let mut left = MOST_ENTRIES;
    let mut files = Vec::new();
    for folder in own.into_iter().chain(above).chain(more.iter().map(PathBuf::as_path)) {
        for inbox in INBOXES {
            files_under(&folder.join(inbox), DEPTH, &mut left, &mut files);
        }
    }
    files.sort();
    files.dedup();
    let found = files.into_iter().filter_map(|p| Some((read(&p).ok()??, p)));
    choose(title, found)
}

fn read(path: &Path) -> io::Result<Option<Package>> {
    let mut f = File::open(path)?;
    let head = crate::read_up_to(&mut f, 4)?;
    if !xcontent::is_package(&head) {
        return Ok(None);
    }
    Ok(xcontent::parse(&[head, crate::read_up_to(&mut f, xcontent::HEAD_LEN - 4)?].concat()))
}

fn files_under(folder: &Path, depth: u32, left: &mut usize, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        if *left == 0 {
            return;
        }
        *left -= 1;
        let path = entry.path();
        if path.is_file() {
            files.push(path);
        } else if depth > 0 && path.extension().is_none_or(|e| e != "data") {
            files_under(&path, depth - 1, left, files);
        }
    }
}

fn choose(title: &Title, found: impl Iterator<Item = (Package, PathBuf)>) -> Packages {
    let mut chosen = Packages::default();
    let mut newest = None;
    for (package, path) in found.filter(|(p, _)| p.title_id == title.title_id) {
        match package.content_type {
            // the same one can lie in two of the folders
            ADD_ON if !chosen.add_ons.iter().any(|p| p.file_name() == path.file_name()) => {
                chosen.add_ons.push(path)
            }
            UPDATE if package.media_id != title.media_id => chosen.other_updates.push(path),
            UPDATE if newest.is_none_or(|v| package.version > v) => {
                newest = Some(package.version);
                chosen.update = Some(path);
            }
            _ => {}
        }
    }
    chosen
}

/// The discs of `title` by their number less one, itself included; `None`: not found. Empty when it has
/// only one. The others are images or unpacked folders beside it, or in folders beside its own
/// (`<title>/Disc 1/…`), or what `discs.m3u` in its folder names.
pub fn discs_of(title: &Title) -> Vec<Option<PathBuf>> {
    if title.discs < 2 || !(1..=title.discs).contains(&title.disc) {
        return Vec::new();
    }
    let mut discs = vec![None; title.discs as usize];
    discs[title.disc as usize - 1] = Some(title.path.clone());
    let mut add = |other: Title| {
        let same = (other.generation, other.title_id, other.discs) == (title.generation, title.title_id, title.discs);
        if let Some(place @ None) = (other.disc as usize).checked_sub(1).filter(|_| same).and_then(|n| discs.get_mut(n)) {
            *place = Some(other.path);
        }
    };
    let Some(own) = title.path.parent() else { return discs };
    if let Ok(list) = std::fs::read_to_string(own.join("discs.m3u")) {
        for line in list.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            if let Some(other) = identify(&own.join(line)).ok().flatten() {
                add(other);
            }
        }
    }
    if title.container != Container::Executable {
        titles_in(own).into_iter().for_each(&mut add);
    }
    // In a library's folder this reads the start of every title there, but only for one of several discs.
    let mut beside: Vec<PathBuf> =
        own.parent().and_then(|p| std::fs::read_dir(p).ok()).into_iter().flatten().flatten().map(|e| e.path()).collect();
    beside.sort();
    for folder in beside.iter().filter(|p| p.as_path() != own && p.is_dir()) {
        titles_in(folder).into_iter().for_each(&mut add);
    }
    discs
}

#[cfg(test)]
mod tests {
    use super::*;

    const TITLE: u32 = 0x4D53_0001;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let path = std::env::temp_dir().join(format!("ucl-companions-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Folder(path)
        }

        fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, bytes).unwrap();
            path
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn package(title_id: u32, content_type: u32, media_id: u32, version: u32) -> Vec<u8> {
        let mut bytes = xcontent::tests::sample(title_id, content_type, "");
        bytes[0x354..0x358].copy_from_slice(&media_id.to_be_bytes());
        bytes[0x358..0x35C].copy_from_slice(&version.to_be_bytes());
        bytes
    }

    fn disc(number: u8, of: u8) -> Vec<u8> {
        crate::xex::tests::sample_disc(TITLE, number, of)
    }

    #[test]
    fn finds_add_ons_and_the_newest_update_for_the_edition() {
        let folder = Folder::new("packages");
        let game = folder.write("Game/default.xex", &disc(1, 1));
        let title = identify(&game).unwrap().unwrap();
        let media = title.media_id;
        let first = folder.write("Game/dlc/Content/0000000000000000/4D530001/00000002/A1", &package(TITLE, 2, 0, 0));
        let second = folder.write("dlc/B2", &package(TITLE, 2, 0, 0));
        folder.write("dlc/A1", &package(TITLE, 2, 0, 0));
        folder.write("dlc/other title", &package(TITLE + 1, 2, 0, 0));
        folder.write("dlc/save", &package(TITLE, 1, 0, 0));
        folder.write("dlc/readme.txt", b"no package");
        folder.write("dlc/short", b"LIVE");
        folder.write("dlc/B2.data/Data0000", &package(TITLE, 2, 0, 0));
        folder.write("updates/tu1", &package(TITLE, 0xB_0000, media, 0x105));
        let newest = folder.write("inbox/updates/tu3", &package(TITLE, 0xB_0000, media, 0x305));
        folder.write("updates/tu2", &package(TITLE, 0xB_0000, media, 0x205));
        let foreign = folder.write("updates/tu9", &package(TITLE, 0xB_0000, media + 1, 0x905));

        let found = packages_for(&title, &[folder.0.join("inbox"), folder.0.join("missing")]);
        assert_eq!(found.add_ons.len(), 2, "{found:?}");
        assert!(found.add_ons.contains(&first) && found.add_ons.contains(&second), "{found:?}");
        assert_eq!(found.update, Some(newest));
        assert_eq!(found.other_updates, [foreign]);
    }

    #[test]
    fn finds_the_other_discs() {
        let folder = Folder::new("discs");
        let first = folder.write("Set/Disc 1/default.xex", &disc(1, 3));
        let third = folder.write("Set/Disc 3/default.xex", &disc(3, 3));
        folder.write("Set/Other/default.xex", &disc(2, 2));
        let title = identify(&first).unwrap().unwrap();
        assert_eq!((title.disc, title.discs), (1, 3));
        assert_eq!(discs_of(&title), [Some(first.clone()), None, Some(third.clone())]);

        // a list wins, and names what lies elsewhere
        folder.write("Elsewhere/two/default.xex", &disc(2, 3));
        let second = folder.0.join("Set/Disc 1").join("../../Elsewhere/two/default.xex");
        folder.write("Set/Disc 1/discs.m3u", b"# mine\r\n../../Elsewhere/two/default.xex\r\nmissing.iso\r\n");
        assert_eq!(discs_of(&title), [Some(first), Some(second), Some(third)]);
    }

    #[test]
    fn finds_images_beside_it() {
        let folder = Folder::new("images");
        let image = |n| crate::xiso::tests::sample(0, &[("default.xex", &disc(n, 2))]);
        let one = folder.write("Game (Disc 1).iso", &image(1));
        let two = folder.write("Game (Disc 2).iso", &image(2));
        let title = identify(&two).unwrap().unwrap();
        assert_eq!(discs_of(&title), [Some(one), Some(two)]);
    }

    #[test]
    fn a_title_of_one_disc_has_no_others() {
        let folder = Folder::new("single");
        let game = folder.write("default.xex", &disc(1, 1));
        assert!(discs_of(&identify(&game).unwrap().unwrap()).is_empty());
    }
}
