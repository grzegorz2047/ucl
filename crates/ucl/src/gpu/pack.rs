//! Extracting shader blobs from packed archives without a table of contents.
//!
//! RPF9 packs ("9FPR" magic) encrypt their TOC, but the shader packs inside store every
//! shader as a plain record (found empirically, 26 503 records in a 411 MB pack):
//!
//! ```text
//! u8 len | name[len-1] | 0x00 | u8 flag | u32 csize | u32 unk | u32 csize | u32 usize | deflate-raw[csize]
//! ```
//!
//! The record payload inflates to a DXBC container. A name is an identifier, optionally
//! qualified by its effect: `alphaResolve:CS_AlphaTransmissionDenoise_2871f2e9_Wrapped`
//! (2 689 of the records, all compute shaders; the longest name is 125 bytes).
//!
//! A name byte can happen to equal the distance to the terminator, so a suffix of a name
//! also looks like a record with the same header and payload. Resuming after the payload of
//! an accepted record skips those aliases; rejecting the real record (as the scanner once
//! did for qualified names) lets the alias through under a truncated name.

pub const RPF9_MAGIC: &[u8; 4] = b"9FPR";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub name: String,
    /// offset of the record (its length byte)
    pub offset: usize,
    pub flag: u8,
    /// offset and size of the raw deflate stream
    pub data: usize,
    pub csize: usize,
    pub usize: usize,
}

/// A name byte after the first: identifier characters and the `:` of a qualified name.
fn name_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b':'
}

fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Find shader records in `d`, starting at `from`.
pub fn scan(d: &[u8], from: usize) -> Vec<Record> {
    let mut out = Vec::new();
    let mut i = from;
    while i < d.len().saturating_sub(32) {
        let len = d[i] as usize;
        let Some(p) = i.checked_add(len) else { break };
        let Some(header_end) = p.checked_add(18) else { break };
        if len >= 4
            && header_end <= d.len()
            && d[p] == 0
            && (d[i + 1].is_ascii_alphabetic() || d[i + 1] == b'_')
            && d[i + 2..p].iter().all(|&c| name_char(c))
        {
            let (c1, c2, u) = (rd32(d, p + 2) as usize, rd32(d, p + 10) as usize, rd32(d, p + 14) as usize);
            let Some(data_end) = header_end.checked_add(c1) else {
                i += 1;
                continue;
            };
            if c1 == c2
                && c1 > 0
                && c1 < 16 << 20
                && u > 0
                && u < 64 << 20
                && data_end <= d.len()
            {
                out.push(Record {
                    name: String::from_utf8_lossy(&d[i + 1..p]).into_owned(),
                    offset: i,
                    flag: d[p + 1],
                    data: header_end,
                    csize: c1,
                    usize: u,
                });
                i = data_end;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Inflate a record. `None` when the stream is not valid deflate.
pub fn inflate(d: &[u8], r: &Record) -> Option<Vec<u8>> {
    let end = r.data.checked_add(r.csize)?;
    let compressed = d.get(r.data..end)?;
    let unpacked = miniz_oxide::inflate::decompress_to_vec_with_limit(compressed, r.usize).ok()?;
    (unpacked.len() == r.usize).then_some(unpacked)
}

/// Stage prefix of a shader name (`PS_Foo` → `PS`, `effect:CS_Foo` → `CS`).
pub fn name_stage(name: &str) -> Option<&'static str> {
    let base = name.rsplit(':').next()?;
    let up = base.get(..2)?.to_ascii_uppercase();
    ["PS", "VS", "MS", "GS", "CS", "HS", "DS", "AS"].into_iter().find(|s| *s == up)
}

#[cfg(test)]
mod tests;
