//! Recognises titles of the original Xbox and the Xbox 360 and says what they are: title ID, name,
//! version. Only the plain headers are read. Nothing is decrypted, and no key is here.
//!
//! No dependency on Windows or on the rest of UCL, so the tests run on any system.

use std::fs::File;
use std::io::{self, Read, Seek};
use std::path::{Path, PathBuf};

mod bytes;
pub mod xbe;
pub mod xcontent;
pub mod xex;
pub mod xiso;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Generation {
    Xbox,
    Xbox360,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Container {
    /// `default.xbe` or `default.xex`, usually in an unpacked folder.
    Executable,
    DiscImage,
    /// An Xbox 360 content package.
    Package,
}

/// A title of one of the two consoles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Title {
    pub generation: Generation,
    pub container: Container,
    /// The file to give the emulator: the image, the package or the executable.
    pub path: PathBuf,
    pub title_id: u32,
    /// The name the file gives. An XEX has none outside its encrypted image.
    pub name: Option<String>,
    /// PNG
    pub picture: Option<Vec<u8>>,
    /// From 1; 0: the file does not say.
    pub disc: u32,
}

impl Title {
    fn from_executable(head: &[u8], container: Container, path: &Path) -> Option<Title> {
        let (generation, title_id, name, disc) = if let Some(x) = xbe::parse(head) {
            (Generation::Xbox, x.title_id, x.name, x.disc)
        } else {
            let x = xex::parse(head)?;
            (Generation::Xbox360, x.title_id, None, u32::from(x.disc))
        };
        Some(Title { generation, container, path: path.to_owned(), title_id, name, picture: None, disc })
    }

    /// The name for people: the title's own, else the file's or, for `default.xex`, its folder's.
    pub fn display_name(&self) -> String {
        let from_path = || {
            let named = match self.container {
                Container::Executable => self.path.parent().and_then(Path::file_name),
                _ => self.path.file_stem(),
            };
            named.map(|n| n.to_string_lossy().into_owned())
        };
        self.name.clone().or_else(from_path).unwrap_or_else(|| format!("{:08X}", self.title_id))
    }
}

/// Up to `max` bytes from the current position.
fn read_up_to(f: &mut impl Read, max: usize) -> io::Result<Vec<u8>> {
    let mut b = Vec::new();
    f.take(max as u64).read_to_end(&mut b)?;
    Ok(b)
}

/// What `path`, a file, is. `None`: nothing of these two consoles that can be played (another file,
/// a save, an add-on).
pub fn identify(path: &Path) -> io::Result<Option<Title>> {
    identify_in(&mut File::open(path)?, path)
}

fn identify_in(f: &mut (impl Read + Seek), path: &Path) -> io::Result<Option<Title>> {
    let magic = read_up_to(f, 4)?;
    f.rewind()?;
    if magic == xbe::MAGIC || magic == xex::MAGIC {
        let head = read_up_to(f, xbe::MAX_HEADERS.max(xex::MAX_HEADERS))?;
        return Ok(Title::from_executable(&head, Container::Executable, path));
    }
    if xcontent::is_package(&magic) {
        let package = xcontent::parse(&read_up_to(f, xcontent::HEAD_LEN)?).filter(|p| p.is_game());
        return Ok(package.map(|p| Title {
            generation: Generation::Xbox360,
            container: Container::Package,
            path: path.to_owned(),
            title_id: p.title_id,
            name: p.name,
            picture: p.picture,
            disc: u32::from(p.disc),
        }));
    }
    let Some(root) = xiso::open(f)? else { return Ok(None) };
    let Some(file) = EXECUTABLES.iter().find_map(|name| root.find(name)) else { return Ok(None) };
    f.seek(io::SeekFrom::Start(file.offset))?;
    let head = read_up_to(f, xbe::MAX_HEADERS.max(xex::MAX_HEADERS).min(file.len as usize))?;
    Ok(Title::from_executable(&head, Container::DiscImage, path))
}

/// What the consoles start. With both, it is an Xbox 360 title: only that console reads an XEX.
const EXECUTABLES: [&str; 2] = ["default.xex", "default.xbe"];

/// The executable of an unpacked title's folder.
pub fn executable_in(folder: &Path) -> Option<PathBuf> {
    let files: Vec<_> = std::fs::read_dir(folder).ok()?.flatten().collect();
    EXECUTABLES.iter().find_map(|wanted| {
        files.iter().find(|f| f.file_name().eq_ignore_ascii_case(wanted)).map(|f| f.path()).filter(|p| p.is_file())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn of(bytes: Vec<u8>, path: &str) -> Option<Title> {
        identify_in(&mut Cursor::new(bytes), Path::new(path)).unwrap()
    }

    #[test]
    fn recognises_each_container() {
        let xbe = xbe::tests::sample(0x5543_0001, "Old Game");
        let xex = xex::tests::sample(0x4D53_0002, true);
        let t = of(xbe.clone(), "games/Old/default.xbe").unwrap();
        assert_eq!((t.generation, t.container, t.title_id), (Generation::Xbox, Container::Executable, 0x5543_0001));
        assert_eq!(t.display_name(), "Old Game");

        let t = of(xex.clone(), "games/New Game/default.xex").unwrap();
        assert_eq!((t.generation, t.title_id, t.disc), (Generation::Xbox360, 0x4D53_0002, 1));
        assert_eq!(t.display_name(), "New Game");

        let t = of(xiso::tests::sample(0, &[("default.xbe", &xbe)]), "x/image.iso").unwrap();
        assert_eq!((t.generation, t.container), (Generation::Xbox, Container::DiscImage));

        let t = of(xcontent::tests::sample(7, 0x7000, "On Demand"), "x/0123").unwrap();
        assert_eq!((t.container, t.display_name().as_str()), (Container::Package, "On Demand"));
    }

    #[test]
    fn the_xex_wins_over_an_xbe() {
        let (xbe, xex) = (xbe::tests::sample(1, "Wrong console"), xex::tests::sample(2, false));
        let t = of(xiso::tests::sample(0, &[("default.xbe", &xbe), ("default.xex", &xex)]), "x/My Disc.iso").unwrap();
        assert_eq!((t.generation, t.title_id), (Generation::Xbox360, 2));
        assert_eq!(t.display_name(), "My Disc");
    }

    #[test]
    fn everything_else_is_nothing() {
        assert_eq!(of(Vec::new(), "a"), None);
        assert_eq!(of(vec![0; 0x4_0000], "a.iso"), None);
        assert_eq!(of(b"MZ rest".to_vec(), "a.exe"), None);
        assert_eq!(of(xcontent::tests::sample(1, 1, "a save"), "a"), None);
        assert_eq!(of(xiso::tests::sample(0, &[("other.xbe", b"XBEH")]), "a.iso"), None);
    }

    #[test]
    fn finds_the_executable_of_a_folder_in_any_case() {
        let dir = std::env::temp_dir().join(format!("xbox-formats-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(executable_in(&dir), None);
        std::fs::write(dir.join("Default.XBE"), xbe::tests::sample(3, "n")).unwrap();
        let found = executable_in(&dir).unwrap();
        assert_eq!(identify(&found).unwrap().unwrap().title_id, 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
