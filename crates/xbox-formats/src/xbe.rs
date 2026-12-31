//! Original Xbox executables (`XBEH`, little-endian): the image header and the certificate, both
//! plain.
//!
//! The layout is the one hakuX's loader reads (GPL-3.0-or-later,
//! <https://github.com/rfandango/hakuX>, `native/core/xbe_load.c`). No code was taken.

use crate::bytes::{le16, le32, text};

pub const MAGIC: &[u8; 4] = b"XBEH";
/// The header, its certificate and the section table fit in this many bytes of every title; a
/// header that says it is longer is read only this far.
pub const MAX_HEADERS: usize = 0x1_0000;

const BASE: usize = 0x104;
const HEADERS_SIZE: usize = 0x108;
const CERTIFICATE: usize = 0x118;

const CERT_TITLE_ID: usize = 0x08;
const CERT_NAME: usize = 0x0C;
const CERT_NAME_UNITS: usize = 40;
const CERT_REGION: usize = 0xA0;
const CERT_DISC: usize = 0xA8;
const CERT_VERSION: usize = 0xAC;
const CERT_LEN: usize = 0xB0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xbe {
    pub title_id: u32,
    pub name: Option<String>,
    /// Bits: 1 North America, 2 Japan, 4 the rest of the world, `0x8000_0000` manufacturing.
    pub region: u32,
    pub disc: u32,
    pub version: u32,
}

/// Reads the start of an XBE. `None`: not one, or its certificate is outside `head`.
pub fn parse(head: &[u8]) -> Option<Xbe> {
    if !head.starts_with(MAGIC) {
        return None;
    }
    let headers = le32(head, HEADERS_SIZE)? as usize;
    let at = le32(head, CERTIFICATE)?.checked_sub(le32(head, BASE)?)? as usize;
    if at.checked_add(CERT_LEN)? > headers {
        return None;
    }
    let cert = head.get(at..at + CERT_LEN)?;
    Some(Xbe {
        title_id: le32(cert, CERT_TITLE_ID)?,
        name: text((0..CERT_NAME_UNITS).filter_map(|i| le16(cert, CERT_NAME + 2 * i))),
        region: le32(cert, CERT_REGION)?,
        disc: le32(cert, CERT_DISC)?,
        version: le32(cert, CERT_VERSION)?,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A header with nothing but what `parse` reads.
    pub(crate) fn sample(title_id: u32, name: &str) -> Vec<u8> {
        let (base, cert) = (0x1_0000u32, 0x180usize);
        let mut b = vec![0; cert + CERT_LEN];
        let mut put = |at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        put(BASE, base);
        put(HEADERS_SIZE, (cert + CERT_LEN) as u32);
        put(CERTIFICATE, base + cert as u32);
        put(cert + CERT_TITLE_ID, title_id);
        put(cert + CERT_REGION, 5);
        put(cert + CERT_DISC, 1);
        put(cert + CERT_VERSION, 3);
        b[..4].copy_from_slice(MAGIC);
        for (i, u) in name.encode_utf16().take(CERT_NAME_UNITS).enumerate() {
            b[cert + CERT_NAME + 2 * i..][..2].copy_from_slice(&u.to_le_bytes());
        }
        b
    }

    #[test]
    fn reads_the_certificate() {
        let x = parse(&sample(0x5543_0001, "Test Title")).unwrap();
        assert_eq!(x, Xbe { title_id: 0x5543_0001, name: Some("Test Title".into()), region: 5, disc: 1, version: 3 });
    }

    #[test]
    fn a_name_may_fill_its_field_or_be_missing() {
        let long = "x".repeat(CERT_NAME_UNITS);
        assert_eq!(parse(&sample(1, &long)).unwrap().name, Some(long));
        assert_eq!(parse(&sample(1, "")).unwrap().name, None);
    }

    #[test]
    fn refuses_what_is_cut_or_points_outside() {
        let good = sample(1, "a");
        for n in 0..good.len() {
            assert_eq!(parse(&good[..n]), None, "{n} bytes");
        }
        for certificate in [0u32, 0xFFFF, 0xFFFF_FFFF, 0x1_0000 + good.len() as u32] {
            let mut bad = good.clone();
            bad[CERTIFICATE..CERTIFICATE + 4].copy_from_slice(&certificate.to_le_bytes());
            assert_eq!(parse(&bad), None, "certificate at {certificate:#x}");
        }
        assert_eq!(parse(b"MZ"), None);
    }
}
