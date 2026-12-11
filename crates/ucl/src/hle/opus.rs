//! RFC 6716 Opus packet framing and real decoding via Windows' `MSOpusDecoder.dll`
//! (Media Foundation `IMFTransform`).
//!
//! `mfplat.dll` and `MSOpusDecoder.dll` are loaded dynamically at run time (like DXC and
//! `xaudio2_9.dll`), so UCL has no static dependency on Media Foundation and falls back
//! cleanly if a Windows installation lacks the Media Feature Pack.
//!
//! Windows' `MSOpusDecoder.dll` decodes single-stream Opus (1 or 2 channels). Multistream
//! Opus (3–8 channels, RFC 7845 mapping family 1 / 255) is decoded by splitting each
//! packet's RFC 6716 Appendix B self-delimited sub-packets across `stream_count` MFT
//! instances (`coupled_count` stereo + uncoupled mono) and interleaving via the channel map.

use std::borrow::Cow;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::OnceLock;

use windows::core::{GUID, HRESULT, Interface};
use windows::Win32::Media::MediaFoundation::{
    IMFMediaBuffer, IMFMediaType, IMFSample, IMFTransform, MFAudioFormat_Float, MFAudioFormat_Opus,
    MFAudioFormat_PCM, MFMediaType_Audio, MFT_MESSAGE_COMMAND_FLUSH,
    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_MESSAGE_NOTIFY_START_OF_STREAM,
    MFT_OUTPUT_DATA_BUFFER, MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES,
    MFT_OUTPUT_STREAM_PROVIDES_SAMPLES, MF_E_NOTACCEPTING, MF_E_TRANSFORM_NEED_MORE_INPUT,
    MF_E_TRANSFORM_STREAM_CHANGE, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_MT_USER_DATA,
    MFSTARTUP_LITE, MF_VERSION,
};
use windows::Win32::System::Com::IClassFactory;

/// CLSID of Windows' built-in Microsoft Opus Audio Decoder MFT (`MSOpusDecoder.dll`).
const CLSID_MS_OPUS_DECODER: GUID = GUID::from_u128(0x63e17c10_2d43_4c42_8fe3_8d8b63e46a6a);

/// The game's AWC containers hold Opus as `[u16 LE len][packet]…` in blocks of this size.
pub const AWC_BLOCK: usize = 2048;

/// Opus maximum packet duration (RFC 6716 §3.2.5): 120 ms = 5760 samples at 48 kHz.
pub const MAX_PACKET_SAMPLES_48K: u32 = 5760;

// ---------------------------------------------------------------------------------------
// RFC 6716 TOC & packet parser (pure Rust)
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Silk,
    Hybrid,
    Celt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bandwidth {
    Narrow,
    Medium,
    Wide,
    SuperWide,
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketInfo {
    pub config: u8,
    pub mode: Mode,
    pub bandwidth: Bandwidth,
    pub stereo: bool,
    pub code: u8,
    pub frames: u8,
    /// Duration of one frame in samples at 48 kHz (120, 240, 480, 960, 1920, or 2880).
    pub frame_samples_48k: u32,
    /// Total duration of the packet in samples at 48 kHz (`frames * frame_samples_48k`, <= 5760).
    pub total_samples_48k: u32,
}

/// RFC 6716 §3.1 Table 2: TOC configuration number (0..=31) -> (mode, bandwidth, frame samples @ 48 kHz).
pub const fn config_info(config: u8) -> (Mode, Bandwidth, u32) {
    match config & 0x1F {
        0 => (Mode::Silk, Bandwidth::Narrow, 480),       // 10 ms
        1 => (Mode::Silk, Bandwidth::Narrow, 960),       // 20 ms
        2 => (Mode::Silk, Bandwidth::Narrow, 1920),      // 40 ms
        3 => (Mode::Silk, Bandwidth::Narrow, 2880),      // 60 ms
        4 => (Mode::Silk, Bandwidth::Medium, 480),       // 10 ms
        5 => (Mode::Silk, Bandwidth::Medium, 960),       // 20 ms
        6 => (Mode::Silk, Bandwidth::Medium, 1920),      // 40 ms
        7 => (Mode::Silk, Bandwidth::Medium, 2880),      // 60 ms
        8 => (Mode::Silk, Bandwidth::Wide, 480),         // 10 ms
        9 => (Mode::Silk, Bandwidth::Wide, 960),         // 20 ms
        10 => (Mode::Silk, Bandwidth::Wide, 1920),       // 40 ms
        11 => (Mode::Silk, Bandwidth::Wide, 2880),       // 60 ms
        12 => (Mode::Hybrid, Bandwidth::SuperWide, 480), // 10 ms
        13 => (Mode::Hybrid, Bandwidth::SuperWide, 960), // 20 ms
        14 => (Mode::Hybrid, Bandwidth::Full, 480),      // 10 ms
        15 => (Mode::Hybrid, Bandwidth::Full, 960),      // 20 ms
        16 => (Mode::Celt, Bandwidth::Narrow, 120),      // 2.5 ms
        17 => (Mode::Celt, Bandwidth::Narrow, 240),      // 5 ms
        18 => (Mode::Celt, Bandwidth::Narrow, 480),      // 10 ms
        19 => (Mode::Celt, Bandwidth::Narrow, 960),      // 20 ms
        20 => (Mode::Celt, Bandwidth::Wide, 120),        // 2.5 ms
        21 => (Mode::Celt, Bandwidth::Wide, 240),        // 5 ms
        22 => (Mode::Celt, Bandwidth::Wide, 480),        // 10 ms
        23 => (Mode::Celt, Bandwidth::Wide, 960),        // 20 ms
        24 => (Mode::Celt, Bandwidth::SuperWide, 120),   // 2.5 ms
        25 => (Mode::Celt, Bandwidth::SuperWide, 240),   // 5 ms
        26 => (Mode::Celt, Bandwidth::SuperWide, 480),   // 10 ms
        27 => (Mode::Celt, Bandwidth::SuperWide, 960),   // 20 ms
        28 => (Mode::Celt, Bandwidth::Full, 120),        // 2.5 ms
        29 => (Mode::Celt, Bandwidth::Full, 240),        // 5 ms
        30 => (Mode::Celt, Bandwidth::Full, 480),        // 10 ms
        31 => (Mode::Celt, Bandwidth::Full, 960),        // 20 ms
        _ => unreachable!(),
    }
}

/// Convert samples at 48 kHz to 100-nanosecond Media Foundation duration units.
/// Exact for every valid Opus frame size (120 samples = 2.5 ms = 25,000 * 100 ns).
pub const fn duration_100ns(samples_48k: u32) -> i64 {
    (samples_48k as i64 * 10_000_000) / 48_000
}

/// Convert samples at 48 kHz to samples at `rate` Hz (Opus supports 8/12/16/24/48 kHz).
pub const fn samples_at_rate(samples_48k: u32, rate: u32) -> u32 {
    ((samples_48k as u64 * rate as u64) / 48_000) as u32
}

/// Read an RFC 6716 §3.2.1 frame length field (1 or 2 bytes).
fn read_frame_len(data: &[u8], pos: &mut usize) -> Option<usize> {
    let b0 = *data.get(*pos)? as usize;
    *pos += 1;
    if b0 < 252 {
        Some(b0)
    } else {
        let b1 = *data.get(*pos)? as usize;
        *pos += 1;
        Some(b0 + 4 * b1)
    }
}

/// Write an RFC 6716 §3.2.1 frame length field (1 or 2 bytes, max 1275).
fn write_frame_len(len: usize, out: &mut Vec<u8>) -> Option<()> {
    if len > 1275 {
        return None;
    }
    if len < 252 {
        out.push(len as u8);
    } else {
        let b1 = (len - 252) / 4;
        let b0 = len - 4 * b1; // 252..=255
        out.push(b0 as u8);
        out.push(b1 as u8);
    }
    Some(())
}

/// Parse and validate an RFC 6716 Opus packet.
///
/// When `multistream` is false (mono/stereo, mapping family 0), validates the exact single-stream
/// byte-length rules in RFC 6716 §3.2.2–§3.2.5. When `multistream` is true (3..=8 channels,
/// mapping family 1/255), streams `0..N-2` use self-delimited framing (Appendix B) so only the
/// leading TOC / frame-count / 120 ms rules are enforced here.
pub fn parse_packet(packet: &[u8], multistream: bool) -> Option<PacketInfo> {
    let toc = *packet.first()?;
    let config = toc >> 3;
    let stereo = (toc & 0x04) != 0;
    let code = toc & 0x03;
    let (mode, bandwidth, frame_samples_48k) = config_info(config);

    let frames: u8 = match code {
        0 => {
            if !multistream && packet.len() - 1 > 1275 {
                return None;
            }
            1
        }
        1 => {
            if !multistream {
                let payload = packet.len() - 1;
                if payload % 2 != 0 || payload / 2 > 1275 {
                    return None;
                }
            }
            2
        }
        2 => {
            if !multistream {
                let mut pos = 1;
                let len1 = read_frame_len(packet, &mut pos)?;
                if pos + len1 > packet.len() {
                    return None;
                }
                let len2 = packet.len() - pos - len1;
                if len2 > 1275 {
                    return None;
                }
            } else if packet.len() < 2 {
                return None;
            }
            2
        }
        3 => {
            let fcb = *packet.get(1)?;
            let vbr = (fcb & 0x80) != 0;
            let padded = (fcb & 0x40) != 0;
            let count = fcb & 0x3F;
            if count == 0 || count > 48 {
                return None;
            }
            if !multistream {
                let mut pos = 2usize;
                let mut pad_len = 0usize;
                if padded {
                    loop {
                        let b = *packet.get(pos)? as usize;
                        pos += 1;
                        if b == 255 {
                            pad_len = pad_len.checked_add(254)?;
                        } else {
                            pad_len = pad_len.checked_add(b)?;
                            break;
                        }
                    }
                }
                if pos + pad_len > packet.len() {
                    return None;
                }
                let end = packet.len() - pad_len;
                if vbr {
                    let mut sum = 0usize;
                    for _ in 0..(count - 1) {
                        let flen = read_frame_len(packet, &mut pos)?;
                        sum = sum.checked_add(flen)?;
                    }
                    if pos + sum > end {
                        return None;
                    }
                    let last = end - pos - sum;
                    if last > 1275 {
                        return None;
                    }
                } else {
                    let rem = end - pos;
                    let m = count as usize;
                    if rem % m != 0 || rem / m > 1275 {
                        return None;
                    }
                }
            }
            count
        }
        _ => unreachable!(),
    };

    let total_samples_48k = frame_samples_48k.checked_mul(frames as u32)?;
    if total_samples_48k > MAX_PACKET_SAMPLES_48K {
        return None;
    }

    Some(PacketInfo {
        config,
        mode,
        bandwidth,
        stereo,
        code,
        frames,
        frame_samples_48k,
        total_samples_48k,
    })
}

/// Parse one RFC 6716 Appendix B self-delimited Opus packet starting at `data[*pos..]` and
/// convert it into a standard (non-self-delimited) RFC 6716 Opus packet, reusing `out`.
fn split_self_delimited_into(data: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<()> {
    out.clear();
    let toc = *data.get(*pos)?;
    *pos += 1;
    let code = toc & 0x03;
    let (_, _, frame_samples) = config_info(toc >> 3);

    match code {
        0 => {
            let len = read_frame_len(data, pos)?;
            let end = pos.checked_add(len)?;
            let payload = data.get(*pos..end)?;
            *pos = end;
            out.reserve(1 + len);
            out.push(toc);
            out.extend_from_slice(payload);
            Some(())
        }
        1 => {
            let len = read_frame_len(data, pos)?;
            let total = len.checked_mul(2)?;
            let end = pos.checked_add(total)?;
            let payload = data.get(*pos..end)?;
            *pos = end;
            out.reserve(1 + total);
            out.push(toc);
            out.extend_from_slice(payload);
            Some(())
        }
        2 => {
            let len1 = read_frame_len(data, pos)?;
            let len2 = read_frame_len(data, pos)?;
            let total = len1.checked_add(len2)?;
            let end = pos.checked_add(total)?;
            let payload = data.get(*pos..end)?;
            *pos = end;
            out.reserve(3 + total);
            out.push(toc);
            write_frame_len(len1, out)?;
            out.extend_from_slice(payload);
            Some(())
        }
        3 => {
            let fcb = *data.get(*pos)?;
            *pos += 1;
            let vbr = (fcb & 0x80) != 0;
            let padded = (fcb & 0x40) != 0;
            let count = (fcb & 0x3F) as usize;
            if count == 0 || count > 48 || frame_samples.checked_mul(count as u32)? > MAX_PACKET_SAMPLES_48K {
                return None;
            }
            let pad_hdr_start = *pos;
            let mut pad_len = 0usize;
            if padded {
                loop {
                    let b = *data.get(*pos)? as usize;
                    *pos += 1;
                    if b == 255 {
                        pad_len = pad_len.checked_add(254)?;
                    } else {
                        pad_len = pad_len.checked_add(b)?;
                        break;
                    }
                }
            }
            let pad_hdr = &data[pad_hdr_start..*pos];
            out.push(toc);
            out.push(fcb);
            out.extend_from_slice(pad_hdr);

            let total_payload = if vbr {
                let mut sum = 0usize;
                for i in 0..count {
                    let flen = read_frame_len(data, pos)?;
                    if i + 1 < count {
                        write_frame_len(flen, out)?;
                    }
                    sum = sum.checked_add(flen)?;
                }
                sum
            } else {
                let flen = read_frame_len(data, pos)?;
                flen.checked_mul(count)?
            };
            let end = pos.checked_add(total_payload)?.checked_add(pad_len)?;
            let body = data.get(*pos..end)?;
            *pos = end;
            out.extend_from_slice(body);
            Some(())
        }
        _ => unreachable!(),
    }
}

/// Parse one RFC 6716 Appendix B self-delimited Opus packet starting at `data[*pos..]` and
/// convert it into a standard (non-self-delimited) RFC 6716 Opus packet.
fn split_self_delimited(data: &[u8], pos: &mut usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    split_self_delimited_into(data, pos, &mut out)?;
    Some(out)
}

/// Split an RFC 7845 multistream packet into `sub_pkts` (length `stream_count - 1`, reused in place)
/// and return the trailing standard sub-packet slice. Validates all `stream_count` sub-packets
/// before returning `Some` so decoders never consume a partially valid packet.
fn split_multistream_into<'a>(
    packet: &'a [u8],
    stream_count: usize,
    sub_pkts: &mut [Vec<u8>],
) -> Option<&'a [u8]> {
    if stream_count == 0 || sub_pkts.len() != stream_count - 1 {
        return None;
    }
    if packet.len() < stream_count.checked_mul(2)? - 1 {
        return None;
    }
    let mut pos = 0usize;
    let mut duration_48k = None;
    for sub in sub_pkts.iter_mut() {
        split_self_delimited_into(packet, &mut pos, sub)?;
        let info = parse_packet(sub, false)?;
        if duration_48k.is_some_and(|duration| duration != info.total_samples_48k) {
            return None;
        }
        duration_48k = Some(info.total_samples_48k);
    }
    let last = packet.get(pos..)?;
    let info = parse_packet(last, false)?;
    if duration_48k.is_some_and(|duration| duration != info.total_samples_48k) {
        return None;
    }
    Some(last)
}

/// Split an RFC 7845 multistream packet into `stream_count` standard single-stream packets.
pub fn split_multistream_packet<'a>(packet: &'a [u8], stream_count: usize) -> Option<Vec<Cow<'a, [u8]>>> {
    if stream_count == 0 {
        return None;
    }
    if stream_count == 1 {
        parse_packet(packet, false)?;
        return Some(vec![Cow::Borrowed(packet)]);
    }
    let mut out = Vec::with_capacity(stream_count);
    let mut pos = 0usize;
    for _ in 0..(stream_count - 1) {
        let sub = split_self_delimited(packet, &mut pos)?;
        parse_packet(&sub, false)?;
        out.push(Cow::Owned(sub));
    }
    let last = packet.get(pos..)?;
    parse_packet(last, false)?;
    out.push(Cow::Borrowed(last));
    Some(out)
}

// ---------------------------------------------------------------------------------------
// RFC 7845 OpusHead builder & parser
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusHead {
    pub channels: u8,
    pub pre_skip: u16,
    pub input_rate: u32,
    pub output_gain: i16,
    pub mapping_family: u8,
    pub stream_count: u8,
    pub coupled_count: u8,
    pub mapping: Vec<u8>,
    pub raw: Vec<u8>,
}

/// Standard Vorbis surround channel mappings for RFC 7845 mapping family 1 (3..=8 channels).
fn vorbis_mapping(channels: u8) -> Option<(u8, u8, &'static [u8])> {
    match channels {
        3 => Some((2, 1, &[0, 2, 1])),
        4 => Some((2, 2, &[0, 1, 2, 3])),
        5 => Some((3, 2, &[0, 4, 1, 2, 3])),
        6 => Some((4, 2, &[0, 4, 1, 2, 3, 5])),
        7 => Some((4, 3, &[0, 4, 1, 2, 3, 5, 6])),
        8 => Some((5, 3, &[0, 6, 1, 2, 3, 4, 5, 7])),
        _ => None,
    }
}

/// Build a canonical RFC 7845 `OpusHead` identification header.
pub fn build_opus_head(channels: u8, input_rate: u32, pre_skip: u16, output_gain: i16) -> Vec<u8> {
    let ch = channels.clamp(1, 8);
    let mut h = Vec::with_capacity(if ch <= 2 { 19 } else { 21 + ch as usize });
    h.extend_from_slice(b"OpusHead");
    h.push(1); // version
    h.push(ch);
    h.extend_from_slice(&pre_skip.to_le_bytes());
    h.extend_from_slice(&input_rate.to_le_bytes());
    h.extend_from_slice(&output_gain.to_le_bytes());
    if let Some((streams, coupled, map)) = vorbis_mapping(ch) {
        h.push(1); // mapping family 1 (Vorbis order)
        h.push(streams);
        h.push(coupled);
        h.extend_from_slice(map);
    } else {
        h.push(0); // mapping family 0 (mono / stereo)
    }
    h
}

/// Parse an RFC 7845 `OpusHead` header if `data` starts with `"OpusHead"`.
pub fn parse_opus_head(data: &[u8]) -> Option<OpusHead> {
    if data.len() < 19 || &data[..8] != b"OpusHead" {
        return None;
    }
    if data[8] != 1 {
        return None;
    }
    let channels = data[9];
    if channels == 0 || channels > 8 {
        return None;
    }
    let pre_skip = u16::from_le_bytes([data[10], data[11]]);
    let input_rate = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
    let output_gain = i16::from_le_bytes([data[16], data[17]]);
    let mapping_family = data[18];
    let (stream_count, coupled_count, mapping, expected_len) = if mapping_family == 0 {
        if channels > 2 {
            return None;
        }
        let coupled = if channels == 2 { 1 } else { 0 };
        let map = if channels == 2 { vec![0, 1] } else { vec![0] };
        (1u8, coupled, map, 19usize)
    } else {
        let len = 21 + channels as usize;
        if data.len() < len {
            return None;
        }
        let sc = data[19];
        let cc = data[20];
        if sc == 0 || cc > sc {
            return None;
        }
        let decoded_ch = sc as usize + cc as usize;
        let map = data[21..len].to_vec();
        if map.iter().any(|&idx| idx != 255 && idx as usize >= decoded_ch) {
            return None;
        }
        (sc, cc, map, len)
    };
    Some(OpusHead {
        channels,
        pre_skip,
        input_rate,
        output_gain,
        mapping_family,
        stream_count,
        coupled_count,
        mapping,
        raw: data[..expected_len].to_vec(),
    })
}

// ---------------------------------------------------------------------------------------
// Packet extraction: Ogg Opus, length-prefixed [u16 LE len][pkt]... (+ zero padding), raw
// ---------------------------------------------------------------------------------------

/// Try parsing one contiguous block of `[u16 LE len][opus_packet]...` with optional trailing zeros.
/// Returns `(packets, had_zero_padding)` on success.
fn try_length_prefixed_block<'a>(block: &'a [u8], multistream: bool) -> Option<(Vec<&'a [u8]>, bool)> {
    if block.len() < 3 {
        return None;
    }
    let mut packets = Vec::new();
    let mut pos = 0usize;
    let mut zero_padded = false;
    while pos < block.len() {
        if pos + 2 > block.len() {
            if block[pos..].iter().all(|&b| b == 0) && !packets.is_empty() {
                zero_padded = true;
                break;
            }
            return None;
        }
        let len = u16::from_le_bytes([block[pos], block[pos + 1]]) as usize;
        if len == 0 {
            if !packets.is_empty() && block[pos..].iter().all(|&b| b == 0) {
                zero_padded = true;
                break;
            }
            return None;
        }
        let start = pos + 2;
        let end = start.checked_add(len)?;
        if end > block.len() {
            return None;
        }
        let pkt = &block[start..end];
        parse_packet(pkt, multistream)?;
        packets.push(pkt);
        pos = end;
    }
    if packets.is_empty() {
        return None;
    }
    Some((packets, zero_padded))
}

struct OggTiming {
    head: OpusHead,
    decoded_48k: u64,
    end_48k: u64,
}

impl OggTiming {
    fn pcm_range(&self, rate: u32) -> std::ops::Range<u64> {
        let start_48k = u64::from(self.head.pre_skip).min(self.end_48k);
        frames_at_rate(start_48k, rate)..frames_at_rate(self.end_48k, rate)
    }

    fn trim_pcm(&self, pcm: &mut Vec<i16>, rate: u32, channels: usize) -> bool {
        // The MFT can defer output. Only slice PCM when the complete decoded timeline
        // is present, so a short result is never mistaken for tail padding.
        if pcm.len() % channels != 0
            || (pcm.len() / channels) as u64 != frames_at_rate(self.decoded_48k, rate)
        {
            return false;
        }
        let range = self.pcm_range(rate);
        pcm.truncate(range.end as usize * channels);
        pcm.drain(..range.start as usize * channels);
        true
    }
}

struct ExtractedPackets<'a> {
    packets: Vec<Cow<'a, [u8]>>,
    timing: Option<OggTiming>,
}

/// Extract packets with the existing lacing rules. Use timing only when the submitted
/// pages describe one complete Opus logical stream with an unbroken packet sequence.
fn extract_ogg_opus(data: &[u8], multistream: bool) -> Option<ExtractedPackets<'_>> {
    if data.len() < 27 || &data[..4] != b"OggS" {
        return None;
    }
    let serial = &data[14..18];
    let mut packets = Vec::new();
    let mut cur = Vec::new();
    let mut pos = 0usize;
    let mut sequence = 0u32;
    let mut contiguous = true;
    let mut head = None;
    let mut have_tags = false;
    let mut previous_granule = None::<u64>;
    let mut decoded_48k = 0u64;
    let mut timing = None;
    while pos < data.len() {
        let page = data.get(pos..pos + 27)?;
        if &page[..4] != b"OggS" {
            return None;
        }
        let flags = page[5];
        let bos = flags & 0x02 != 0;
        let eos = flags & 0x04 != 0;
        let granule = u64::from_le_bytes(page[6..14].try_into().unwrap());
        let laces = data.get(pos + 27..pos + 27 + page[26] as usize)?;
        let mut body = pos + 27 + laces.len();
        let mut page_samples = 0u64;
        contiguous &= page[4] == 0
            && flags & !0x07 == 0
            && bos == (pos == 0)
            && (flags & 0x01 != 0) == !cur.is_empty()
            && &page[14..18] == serial
            && &page[18..22] == sequence.to_le_bytes().as_slice();
        sequence = sequence.wrapping_add(1);

        for (i, &lace) in laces.iter().enumerate() {
            let next = body.checked_add(lace as usize)?;
            let slice = data.get(body..next)?;
            body = next;
            if lace == 255 {
                cur.extend_from_slice(slice);
                continue;
            }
            let packet = if cur.is_empty() {
                Cow::Borrowed(slice)
            } else {
                cur.extend_from_slice(slice);
                Cow::Owned(std::mem::take(&mut cur))
            };
            if packet.starts_with(b"OpusHead") {
                if pos == 0 && laces.len() == 1 && granule == 0 {
                    head = parse_opus_head(&packet);
                } else {
                    contiguous = false;
                }
            } else if packet.starts_with(b"OpusTags") {
                contiguous &= head.is_some()
                    && !have_tags
                    && packet.len() >= 16
                    && i + 1 == laces.len()
                    && granule == 0;
                have_tags = true;
            } else if packet.is_empty() {
                contiguous = false;
            } else {
                let info = parse_packet(&packet, multistream)?;
                contiguous &= have_tags;
                page_samples += u64::from(info.total_samples_48k);
                packets.push(packet);
            }
        }

        if contiguous
            && eos
            && body == data.len()
            && cur.is_empty()
            && page_samples > 0
            && granule != u64::MAX
        {
            // RFC 7845 section 4.4 counts only packets completed on the EOS page.
            // If this is also the first audio page, section 4.5 uses a zero origin for
            // a short granule, or infers an initial offset when the granule is larger.
            let keep = match previous_granule {
                Some(previous) => granule.checked_sub(previous).filter(|&n| n <= page_samples),
                None => Some(granule.min(page_samples)),
            };
            if let (Some(head), Some(keep)) = (head.take(), keep) {
                timing = Some(OggTiming {
                    head,
                    decoded_48k: decoded_48k + page_samples,
                    end_48k: decoded_48k + keep,
                });
            }
        }
        if !eos && page_samples > 0 {
            contiguous &= granule != u64::MAX
                && match previous_granule {
                    Some(previous) => previous.checked_add(page_samples) == Some(granule),
                    None => granule >= page_samples,
                };
            previous_granule = Some(granule);
            decoded_48k += page_samples;
        }
        contiguous &= !eos;
        pos = body;
    }
    Some(ExtractedPackets { packets, timing })
}

/// Extract RFC 6716 Opus packets from a submitted audio buffer.
///
/// Supports:
/// 1. Ogg Opus container (`"OggS"`), skipping `OpusHead`/`OpusTags`,
/// 2. Multi-block length-prefixed `[u16 LE len][packet]...` (+ zero padding) when `block_align >= 64`,
/// 3. Single-block length-prefixed `[u16 LE len][packet]...` (2+ packets or zero-padded block,
///    such as 2048 B console AWC blocks),
/// 4. A single raw RFC 6716 Opus packet,
/// 5. A single unpadded `[u16 LE len][packet]` if raw parsing rejected the buffer.
pub fn extract_packets<'a>(data: &'a [u8], block_align: u16, multistream: bool) -> Vec<Cow<'a, [u8]>> {
    extract_buffer(data, block_align, multistream).packets
}

fn extract_buffer(data: &[u8], block_align: u16, multistream: bool) -> ExtractedPackets<'_> {
    if data.starts_with(b"OggS") {
        if let Some(ogg) = extract_ogg_opus(data, multistream) {
            return ogg;
        }
    }
    ExtractedPackets {
        packets: extract_raw_packets(data, block_align, multistream),
        timing: None,
    }
}

fn extract_raw_packets(data: &[u8], block_align: u16, multistream: bool) -> Vec<Cow<'_, [u8]>> {
    if data.is_empty() {
        return Vec::new();
    }
    // Multiple fixed-size blocks (e.g. N * 2048 B AWC blocks); a format without a usable
    // nBlockAlign gets the AWC block size
    let ba = if block_align >= 64 { block_align as usize } else { AWC_BLOCK };
    if ba >= 64 && data.len() >= ba && data.len() % ba == 0 {
        let mut all = Vec::new();
        let mut ok = true;
        for chunk in data.chunks_exact(ba) {
            if chunk.iter().all(|&b| b == 0) {
                continue;
            }
            match try_length_prefixed_block(chunk, multistream) {
                Some((pkts, _)) => all.extend(pkts.into_iter().map(Cow::Borrowed)),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !all.is_empty() {
            return all;
        }
    }
    // Single length-prefixed buffer with >= 2 packets or zero-padding tail
    if let Some((pkts, zero_padded)) = try_length_prefixed_block(data, multistream) {
        if pkts.len() >= 2 || zero_padded {
            return pkts.into_iter().map(Cow::Borrowed).collect();
        }
        // Single length-prefixed packet with no zero tail: prefer raw RFC 6716 packet unless raw is invalid.
        if parse_packet(data, multistream).is_some() {
            return vec![Cow::Borrowed(data)];
        }
        return pkts.into_iter().map(Cow::Borrowed).collect();
    }
    if parse_packet(data, multistream).is_some() {
        return vec![Cow::Borrowed(data)];
    }
    Vec::new()
}

/// Expected PCM frames (samples per channel at `rate` Hz), using Ogg timing when available.
/// Used as a fallback estimate if Media Foundation is unavailable.
pub fn estimate_buffer_frames(data: &[u8], block_align: u16, rate: u32, multistream: bool) -> Option<u64> {
    let extracted = extract_buffer(data, block_align, multistream);
    if let Some(timing) = extracted.timing {
        let range = timing.pcm_range(rate);
        return Some(range.end - range.start);
    }
    if extracted.packets.is_empty() {
        return None;
    }
    let mut samples_48k = 0u64;
    for p in &extracted.packets {
        let info = parse_packet(p, multistream)?;
        samples_48k += u64::from(info.total_samples_48k);
    }
    Some(frames_at_rate(samples_48k, rate))
}

fn frames_at_rate(samples_48k: u64, rate: u32) -> u64 {
    ((u128::from(samples_48k) * u128::from(rate)) / 48_000) as u64
}

// ---------------------------------------------------------------------------------------
// Dynamic loader for mfplat.dll + MSOpusDecoder.dll
// ---------------------------------------------------------------------------------------

type MfStartupFn = unsafe extern "system" fn(u32, u32) -> HRESULT;
type MfCreateMediaTypeFn = unsafe extern "system" fn(*mut *mut c_void) -> HRESULT;
type MfCreateSampleFn = unsafe extern "system" fn(*mut *mut c_void) -> HRESULT;
type MfCreateMemoryBufferFn = unsafe extern "system" fn(u32, *mut *mut c_void) -> HRESULT;
type DllGetClassObjectFn = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;

struct MfRuntime {
    create_media_type: MfCreateMediaTypeFn,
    create_sample: MfCreateSampleFn,
    create_memory_buffer: MfCreateMemoryBufferFn,
    opus_get_class_object: DllGetClassObjectFn,
}

static MF: OnceLock<Result<MfRuntime, String>> = OnceLock::new();

fn mf_runtime() -> Result<&'static MfRuntime, String> {
    MF.get_or_init(|| unsafe {
        let load_fn = |module: usize, name: &str| -> Result<usize, String> {
            crate::resolver::system_proc_in(
                module,
                &crate::pe::ImportName::Name { hint: 0, name: name.into() },
            )
            .ok_or_else(|| format!("missing export {name}"))
        };

        let mfplat = crate::resolver::system_module("mfplat.dll")
            .ok_or_else(|| "mfplat.dll not available".to_string())?;
        let startup: MfStartupFn = std::mem::transmute(load_fn(mfplat, "MFStartup")?);
        let create_media_type: MfCreateMediaTypeFn =
            std::mem::transmute(load_fn(mfplat, "MFCreateMediaType")?);
        let create_sample: MfCreateSampleFn =
            std::mem::transmute(load_fn(mfplat, "MFCreateSample")?);
        let create_memory_buffer: MfCreateMemoryBufferFn =
            std::mem::transmute(load_fn(mfplat, "MFCreateMemoryBuffer")?);

        let opus_dll = crate::resolver::system_module("MSOpusDecoder.dll")
            .ok_or_else(|| "MSOpusDecoder.dll not available".to_string())?;
        let opus_get_class_object: DllGetClassObjectFn =
            std::mem::transmute(load_fn(opus_dll, "DllGetClassObject")?);

        let hr = startup(MF_VERSION, MFSTARTUP_LITE);
        if hr.is_err() {
            return Err(format!("MFStartup failed: {:#x}", hr.0 as u32));
        }

        Ok(MfRuntime {
            create_media_type,
            create_sample,
            create_memory_buffer,
            opus_get_class_object,
        })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// Whether an Opus decoder is available: Windows' built-in `MSOpusDecoder.dll` + Media Foundation
/// runtime, or libopus loaded from `opus.dll` (see [`libopus`]).
pub fn is_available() -> bool {
    mf_runtime().is_ok() || libopus().is_ok()
}

/// The decoder in use ("Windows MSOpusDecoder", "libopus (path)"), or why there is none. Logged once.
pub fn backend() -> String {
    match (mf_runtime(), libopus()) {
        (Ok(_), _) => "Windows' MSOpusDecoder (Media Foundation)".to_string(),
        (_, Ok(l)) => format!("libopus ({})", l.path),
        (Err(a), Err(b)) => format!("none ({a}; {b})"),
    }
}

// ---------------------------------------------------------------------------------------
// libopus from `opus.dll`, loaded at run time (where Windows' decoder does not exist: Wine)
// ---------------------------------------------------------------------------------------
//
// Not distributed with UCL (like DXC): `opus.dll` – libopus (BSD-3-Clause), built for Windows – is
// looked for in `%UCL_OPUS_DIR%`, then next to ucl.exe (`opus.dll`, `libopus.dll`, `libopus-0.dll`).
// Windows' own decoder is used first when the system has it. Only the decoder is used.

type OpusDecoderCreateFn = unsafe extern "C" fn(i32, i32, *mut i32) -> *mut c_void;
type OpusDecodeFn = unsafe extern "C" fn(*mut c_void, *const u8, i32, *mut i16, i32, i32) -> i32;
type OpusDecoderDestroyFn = unsafe extern "C" fn(*mut c_void);
type OpusDecoderCtlFn = unsafe extern "C" fn(*mut c_void, i32, ...) -> i32;

/// `OPUS_RESET_STATE`: the decoder starts again
const OPUS_RESET_STATE: i32 = 4028;

struct LibOpus {
    path: String,
    create: OpusDecoderCreateFn,
    decode: OpusDecodeFn,
    destroy: OpusDecoderDestroyFn,
    ctl: OpusDecoderCtlFn,
}

static LIBOPUS: OnceLock<Result<LibOpus, String>> = OnceLock::new();

fn libopus() -> Result<&'static LibOpus, String> {
    LIBOPUS
        .get_or_init(|| unsafe {
            use std::os::windows::ffi::OsStrExt;
            use windows_sys::Win32::Foundation::FreeLibrary;
            use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
            let mut dirs: Vec<std::path::PathBuf> = Vec::new();
            if let Some(d) = std::env::var_os("UCL_OPUS_DIR") {
                dirs.push(d.into());
            }
            if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
                dirs.push(d);
            }
            for dir in &dirs {
                for name in ["opus.dll", "libopus.dll", "libopus-0.dll"] {
                    let path = dir.join(name);
                    if !path.is_file() {
                        continue;
                    }
                    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
                    let h = LoadLibraryW(wide.as_ptr()) as usize;
                    if h == 0 {
                        continue;
                    }
                    let f = |n: &str| crate::resolver::system_proc_in(h, &crate::pe::ImportName::Name { hint: 0, name: n.into() });
                    let (Some(create), Some(decode), Some(destroy), Some(ctl)) =
                        (f("opus_decoder_create"), f("opus_decode"), f("opus_decoder_destroy"), f("opus_decoder_ctl"))
                    else {
                        // a DLL that is not libopus (one of the four symbols is missing): not kept loaded
                        FreeLibrary(h as _);
                        continue;
                    };
                    return Ok(LibOpus {
                        path: path.display().to_string(),
                        create: std::mem::transmute::<usize, OpusDecoderCreateFn>(create),
                        decode: std::mem::transmute::<usize, OpusDecodeFn>(decode),
                        destroy: std::mem::transmute::<usize, OpusDecoderDestroyFn>(destroy),
                        ctl: std::mem::transmute::<usize, OpusDecoderCtlFn>(ctl),
                    });
                }
            }
            Err("no opus.dll (libopus) in %UCL_OPUS_DIR% or next to ucl.exe".to_string())
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// One libopus decoder (1 or 2 channels), the same job as [`MftDecoder`].
struct LibDecoder {
    lib: &'static LibOpus,
    state: *mut c_void,
    channels: u16,
    output_rate: u32,
    /// stream time of the next packet, as [`MftDecoder`] keeps it (0: nothing decoded since the start / the last flush)
    timestamp_100ns: i64,
}

impl LibDecoder {
    fn new(channels: u16, sample_rate: u32) -> Result<Self, String> {
        let lib = libopus()?;
        let ch = channels.clamp(1, 2);
        // libopus decodes to 8, 12, 16, 24 or 48 kHz
        let rate = if matches!(sample_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000) { sample_rate } else { 48_000 };
        let mut err = 0i32;
        let state = unsafe { (lib.create)(rate as i32, ch as i32, &mut err) };
        if state.is_null() || err != 0 {
            return Err(format!("opus_decoder_create: {err}"));
        }
        Ok(Self { lib, state, channels: ch, output_rate: rate, timestamp_100ns: 0 })
    }

    fn flush(&mut self) {
        unsafe {
            (self.lib.ctl)(self.state, OPUS_RESET_STATE);
        }
        self.timestamp_100ns = 0;
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<usize, String> {
        // as MftDecoder: an empty or malformed packet is an error (libopus would conceal a lost one)
        parse_packet(packet, false).ok_or_else(|| "invalid RFC 6716 Opus packet".to_string())?;
        let max_frames = (MAX_PACKET_SAMPLES_48K as usize * self.output_rate as usize) / 48_000;
        let ch = self.channels as usize;
        let start = out.len();
        out.resize(start + max_frames * ch, 0);
        let n = unsafe { (self.lib.decode)(self.state, packet.as_ptr(), packet.len() as i32, out[start..].as_mut_ptr(), max_frames as i32, 0) };
        if n < 0 {
            out.truncate(start);
            return Err(format!("opus_decode: {n}"));
        }
        out.truncate(start + n as usize * ch);
        // the time the packet covers: its frames at the output rate
        self.timestamp_100ns = self.timestamp_100ns.saturating_add(n as i64 * 10_000_000 / self.output_rate as i64);
        Ok(n as usize)
    }
}

impl Drop for LibDecoder {
    fn drop(&mut self) {
        unsafe { (self.lib.destroy)(self.state) }
    }
}

// SAFETY: a libopus decoder state is used by one thread at a time (`&mut self`).
unsafe impl Send for LibDecoder {}

/// One single-stream decoder: Windows' MFT where there is one, else libopus.
enum SingleStreamDecoder {
    Mft(MftDecoder),
    Lib(LibDecoder),
}

impl SingleStreamDecoder {
    fn new(channels: u16, sample_rate: u32, head_bytes: Option<&[u8]>) -> Result<Self, String> {
        // the decoder actually made, logged once (Media Foundation can load and still fail to make one)
        static CHOICE: std::sync::Once = std::sync::Once::new();
        let d = match MftDecoder::new(channels, sample_rate, head_bytes) {
            Ok(d) => Ok(Self::Mft(d)),
            Err(mft) => LibDecoder::new(channels, sample_rate).map(Self::Lib).map_err(|lib| format!("{mft}; {lib}")),
        };
        CHOICE.call_once(|| match &d {
            Ok(Self::Mft(_)) => crate::xlog_info!("Opus: decoder = Windows' MSOpusDecoder (Media Foundation)"),
            Ok(Self::Lib(l)) => crate::xlog_info!("Opus: decoder = libopus ({})", l.lib.path),
            Err(e) => crate::xlog_info!("Opus: decoder = none ({e})"),
        });
        d
    }

    fn output_rate(&self) -> u32 {
        match self {
            Self::Mft(d) => d.output_rate,
            Self::Lib(d) => d.output_rate,
        }
    }

    /// stream time of the next packet (0: nothing decoded since the start / the last flush)
    fn timestamp_100ns(&self) -> i64 {
        match self {
            Self::Mft(d) => d.timestamp_100ns,
            Self::Lib(d) => d.timestamp_100ns,
        }
    }

    fn flush(&mut self) {
        match self {
            Self::Mft(d) => d.flush(),
            Self::Lib(d) => d.flush(),
        }
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<usize, String> {
        match self {
            Self::Mft(d) => d.decode_packet(packet, out),
            Self::Lib(d) => d.decode_packet(packet, out),
        }
    }
}

fn mf_create_media_type(rt: &MfRuntime) -> Result<IMFMediaType, String> {
    let mut p = std::ptr::null_mut();
    let hr = unsafe { (rt.create_media_type)(&mut p) };
    if hr.is_err() || p.is_null() {
        return Err(format!("MFCreateMediaType: {:#x}", hr.0 as u32));
    }
    Ok(unsafe { IMFMediaType::from_raw(p) })
}

fn mf_create_sample(rt: &MfRuntime) -> Result<IMFSample, String> {
    let mut p = std::ptr::null_mut();
    let hr = unsafe { (rt.create_sample)(&mut p) };
    if hr.is_err() || p.is_null() {
        return Err(format!("MFCreateSample: {:#x}", hr.0 as u32));
    }
    Ok(unsafe { IMFSample::from_raw(p) })
}

fn mf_create_memory_buffer(rt: &MfRuntime, bytes: u32) -> Result<IMFMediaBuffer, String> {
    let mut p = std::ptr::null_mut();
    let hr = unsafe { (rt.create_memory_buffer)(bytes, &mut p) };
    if hr.is_err() || p.is_null() {
        return Err(format!("MFCreateMemoryBuffer({bytes}): {:#x}", hr.0 as u32));
    }
    Ok(unsafe { IMFMediaBuffer::from_raw(p) })
}

fn create_opus_mft(rt: &MfRuntime) -> Result<IMFTransform, String> {
    unsafe {
        let mut cf_raw = std::ptr::null_mut();
        let hr = (rt.opus_get_class_object)(&CLSID_MS_OPUS_DECODER, &IClassFactory::IID, &mut cf_raw);
        if hr.is_err() || cf_raw.is_null() {
            return Err(format!("MSOpusDecoder DllGetClassObject: {:#x}", hr.0 as u32));
        }
        let factory = IClassFactory::from_raw(cf_raw);
        factory
            .CreateInstance::<_, IMFTransform>(None)
            .map_err(|e| format!("MSOpusDecoder CreateInstance: {:#x}", e.code().0 as u32))
    }
}

// ---------------------------------------------------------------------------------------
// Single-stream MSOpusDecoder MFT (1 or 2 channels) + Multistream Decoder (1..=8 channels)
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputSampleFormat {
    Pcm16,
    Float32,
}

struct MftDecoder {
    mft: IMFTransform,
    channels: u16,
    output_rate: u32,
    output_fmt: OutputSampleFormat,
    mft_provides_samples: bool,
    min_output_bytes: u32,
    timestamp_100ns: i64,
}

impl MftDecoder {
    fn new(channels: u16, sample_rate: u32, head_bytes: Option<&[u8]>) -> Result<Self, String> {
        let rt = mf_runtime()?;
        let mft = create_opus_mft(rt)?;
        let ch = channels.clamp(1, 2);
        let rate = if sample_rate == 0 { 48_000 } else { sample_rate };

        unsafe {
            let in_type = mf_create_media_type(rt)?;
            in_type
                .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
                .map_err(|e| format!("SetGUID(MAJOR): {e}"))?;
            in_type
                .SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_Opus)
                .map_err(|e| format!("SetGUID(Opus): {e}"))?;
            in_type
                .SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, ch as u32)
                .map_err(|e| format!("SetUINT32(CH): {e}"))?;
            in_type
                .SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, rate)
                .map_err(|e| format!("SetUINT32(RATE): {e}"))?;
            if let Some(ud) = head_bytes {
                in_type
                    .SetBlob(&MF_MT_USER_DATA, ud)
                    .map_err(|e| format!("SetBlob(USER_DATA): {e}"))?;
            }

            if let Err(e) = mft.SetInputType(0, &in_type, 0) {
                if rate != 48_000 {
                    in_type
                        .SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000)
                        .map_err(|e2| format!("SetUINT32(48k): {e2}"))?;
                    mft.SetInputType(0, &in_type, 0)
                        .map_err(|e2| format!("SetInputType(Opus 48k): {e2}"))?;
                } else {
                    return Err(format!("SetInputType(Opus): {e}"));
                }
            }

            let mut dec = Self {
                mft,
                channels: ch,
                output_rate: rate,
                output_fmt: OutputSampleFormat::Pcm16,
                mft_provides_samples: false,
                min_output_bytes: 0,
                timestamp_100ns: 0,
            };
            dec.configure_output()?;
            let _ = dec.mft.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
            let _ = dec.mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
            Ok(dec)
        }
    }

    unsafe fn configure_output(&mut self) -> Result<(), String> {
        let mut chosen: Option<(IMFMediaType, OutputSampleFormat, u32, u16)> = None;
        for idx in 0..32u32 {
            let Ok(mt) = self.mft.GetOutputAvailableType(0, idx) else {
                break;
            };
            let Ok(sub) = mt.GetGUID(&MF_MT_SUBTYPE) else {
                continue;
            };
            let bits = mt.GetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE).unwrap_or(0);
            let rate = mt.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND).unwrap_or(48_000);
            let ch = mt.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).unwrap_or(self.channels as u32) as u16;
            if sub == MFAudioFormat_PCM && bits == 16 {
                chosen = Some((mt, OutputSampleFormat::Pcm16, rate, ch));
                break;
            }
            if sub == MFAudioFormat_Float && bits == 32 && chosen.is_none() {
                chosen = Some((mt, OutputSampleFormat::Float32, rate, ch));
            }
        }
        let (mt, fmt, rate, ch) =
            chosen.ok_or_else(|| "MSOpusDecoder offered no PCM16 or Float32 output type".to_string())?;
        self.mft
            .SetOutputType(0, &mt, 0)
            .map_err(|e| format!("SetOutputType: {e}"))?;
        let info = self
            .mft
            .GetOutputStreamInfo(0)
            .map_err(|e| format!("GetOutputStreamInfo: {e}"))?;
        let provides = (info.dwFlags
            & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32
                | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0 as u32))
            != 0;
        self.output_fmt = fmt;
        self.output_rate = rate;
        self.channels = ch;
        self.mft_provides_samples = provides;
        let bytes_per_sample = match fmt {
            OutputSampleFormat::Pcm16 => 2u32,
            OutputSampleFormat::Float32 => 4u32,
        };
        let max_pkt_bytes = MAX_PACKET_SAMPLES_48K * ch as u32 * bytes_per_sample;
        self.min_output_bytes = info.cbSize.max(max_pkt_bytes);
        Ok(())
    }

    fn flush(&mut self) {
        unsafe {
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
        }
        self.timestamp_100ns = 0;
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<usize, String> {
        let info = parse_packet(packet, false)
            .ok_or_else(|| "invalid RFC 6716 Opus packet".to_string())?;
        let rt = mf_runtime()?;
        let dur = duration_100ns(info.total_samples_48k);
        let before = out.len();

        unsafe {
            let sample = mf_create_sample(rt)?;
            let buf = mf_create_memory_buffer(rt, packet.len() as u32)?;
            let mut ptr = std::ptr::null_mut();
            buf.Lock(&mut ptr, None, None)
                .map_err(|e| format!("input Lock: {e}"))?;
            std::ptr::copy_nonoverlapping(packet.as_ptr(), ptr, packet.len());
            let _ = buf.Unlock();
            buf.SetCurrentLength(packet.len() as u32)
                .map_err(|e| format!("input SetCurrentLength: {e}"))?;
            sample
                .AddBuffer(&buf)
                .map_err(|e| format!("input AddBuffer: {e}"))?;
            let _ = sample.SetSampleTime(self.timestamp_100ns);
            let _ = sample.SetSampleDuration(dur);
            self.timestamp_100ns = self.timestamp_100ns.saturating_add(dur);

            match self.mft.ProcessInput(0, &sample, 0) {
                Ok(()) => {}
                Err(e) if e.code() == MF_E_NOTACCEPTING => {
                    self.drain_output(rt, out)?;
                    self.mft
                        .ProcessInput(0, &sample, 0)
                        .map_err(|e2| format!("ProcessInput retry: {e2}"))?;
                }
                Err(e) => return Err(format!("ProcessInput: {e}")),
            }

            self.drain_output(rt, out)?;
        }

        let added = out.len() - before;
        Ok(added / self.channels.max(1) as usize)
    }

    unsafe fn drain_output(&mut self, rt: &MfRuntime, out: &mut Vec<i16>) -> Result<(), String> {
        loop {
            let alloc_sample = if self.mft_provides_samples {
                None
            } else {
                let s = mf_create_sample(rt)?;
                let b = mf_create_memory_buffer(rt, self.min_output_bytes)?;
                s.AddBuffer(&b).map_err(|e| format!("output AddBuffer: {e}"))?;
                Some(s)
            };

            let mut out_buf = [MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: 0,
                pSample: ManuallyDrop::new(alloc_sample),
                dwStatus: 0,
                pEvents: ManuallyDrop::new(None),
            }];
            let mut status = 0u32;
            let res = self.mft.ProcessOutput(0, &mut out_buf, &mut status);

            // Always take ownership back out of ManuallyDrop so COM refcounts never leak.
            let sample = ManuallyDrop::into_inner(std::ptr::read(&out_buf[0].pSample));
            let _events = ManuallyDrop::into_inner(std::ptr::read(&out_buf[0].pEvents));

            match res {
                Ok(()) => {
                    if let Some(s) = sample {
                        self.append_sample_pcm16(&s, out)?;
                    }
                }
                Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => break,
                Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    self.configure_output()?;
                    continue;
                }
                Err(e) => return Err(format!("ProcessOutput: {e}")),
            }
        }
        Ok(())
    }

    unsafe fn append_sample_pcm16(&self, sample: &IMFSample, out: &mut Vec<i16>) -> Result<(), String> {
        let buf = sample
            .ConvertToContiguousBuffer()
            .map_err(|e| format!("ConvertToContiguousBuffer: {e}"))?;
        let mut ptr = std::ptr::null_mut();
        let mut cur_len = 0u32;
        buf.Lock(&mut ptr, None, Some(&mut cur_len))
            .map_err(|e| format!("output Lock: {e}"))?;
        if cur_len > 0 && !ptr.is_null() {
            let bytes = std::slice::from_raw_parts(ptr, cur_len as usize);
            match self.output_fmt {
                OutputSampleFormat::Pcm16 => append_pcm16_le(bytes, out),
                OutputSampleFormat::Float32 => append_f32_le(bytes, out),
            }
        }
        let _ = buf.Unlock();
        Ok(())
    }
}

const _: () = assert!(cfg!(target_endian = "little"));

/// Bulk-append little-endian signed 16-bit PCM bytes, ignoring a trailing odd byte.
fn append_pcm16_le(bytes: &[u8], out: &mut Vec<i16>) {
    let n = bytes.len() / 2;
    if n == 0 {
        return;
    }
    let old = out.len();
    out.reserve(n);
    // SAFETY: UCL targets little-endian x64, `reserve` provides `n` writable elements, the byte
    // copy needs no source alignment, and safe borrowing keeps the input separate from `out`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().add(old).cast::<u8>(), n * 2);
        out.set_len(old + n);
    }
}

/// Append little-endian float PCM as clamped i16, ignoring a trailing partial sample.
fn append_f32_le(bytes: &[u8], out: &mut Vec<i16>) {
    let chunks = bytes.as_chunks::<4>().0;
    out.reserve(chunks.len());
    for &chunk in chunks {
        out.push(f32_to_i16(f32::from_le_bytes(chunk)));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChannelSrc {
    Silence,
    Mono(usize),
    Coupled { stream: usize, chan: usize },
}

/// Precompute RFC 7845 channel sources defensively; `255` and out-of-range entries map to silence.
fn build_channel_map(mapping: &[u8], stream_count: usize, coupled_count: usize) -> Vec<ChannelSrc> {
    let coupled = coupled_count.min(stream_count);
    let coupled_channels = coupled.saturating_mul(2);
    mapping
        .iter()
        .map(|&idx| {
            if idx == 255 {
                return ChannelSrc::Silence;
            }
            let idx = usize::from(idx);
            if idx < coupled_channels {
                ChannelSrc::Coupled { stream: idx / 2, chan: idx % 2 }
            } else {
                let stream = coupled + (idx - coupled_channels);
                if stream < stream_count {
                    ChannelSrc::Mono(stream)
                } else {
                    ChannelSrc::Silence
                }
            }
        })
        .collect()
}

/// Interleave per-stream decoded PCM into `out`, clamping `max_frames` to the shortest referenced stream.
fn interleave_streams(
    sub_pcm: &[Vec<i16>],
    channel_map: &[ChannelSrc],
    max_frames: usize,
    out: &mut Vec<i16>,
) -> usize {
    if channel_map.is_empty() || max_frames == 0 {
        return 0;
    }
    let mut frames = max_frames;
    for &src in channel_map {
        match src {
            ChannelSrc::Silence => {}
            ChannelSrc::Mono(s) => {
                frames = frames.min(sub_pcm.get(s).map_or(0, Vec::len));
            }
            ChannelSrc::Coupled { stream, chan } => {
                let avail = if chan < 2 { sub_pcm.get(stream).map_or(0, |b| b.len() / 2) } else { 0 };
                frames = frames.min(avail);
            }
        }
    }
    if frames == 0 {
        return 0;
    }
    out.reserve(frames.saturating_mul(channel_map.len()));
    for f in 0..frames {
        for &src in channel_map {
            let sample = match src {
                ChannelSrc::Silence => 0i16,
                ChannelSrc::Mono(s) => sub_pcm[s][f],
                ChannelSrc::Coupled { stream, chan } => sub_pcm[stream][f * 2 + chan],
            };
            out.push(sample);
        }
    }
    frames
}

/// Stateful RFC 6716 / RFC 7845 Opus decoder (1–8 channels) backed by `MSOpusDecoder.dll`.
///
/// `MSOpusDecoder.dll` registers `ThreadingModel = Both` (free-threaded); access is serialized
/// via `&mut self` (or an external `Mutex`).
pub struct Decoder {
    streams: Vec<SingleStreamDecoder>,
    channels: u16,
    coupled_count: u8,
    mapping: Vec<u8>,
    output_rate: u32,
    multistream: bool,
    pre_skip: u16,
    pre_skip_left: usize,
    output_gain_scale: f32,
    channel_map: Vec<ChannelSrc>,
    sub_pkts: Vec<Vec<u8>>,
    sub_pcm: Vec<Vec<i16>>,
}

// SAFETY: MSOpusDecoder.dll is ThreadingModel=Both (MTA-safe) and Decoder requires &mut self.
unsafe impl Send for Decoder {}

impl Decoder {
    /// Create a new Opus decoder for `channels` (1..=8), `sample_rate` Hz, and optional
    /// codec-private `extra_data` (e.g. RFC 7845 `OpusHead` from `WAVEFORMATEX` extra bytes).
    pub fn new(channels: u16, sample_rate: u32, extra_data: &[u8]) -> Result<Self, String> {
        let rate = if sample_rate == 0 { 48_000 } else { sample_rate };
        let parsed = parse_opus_head(extra_data);
        let head = match parsed {
            Some(h) => h,
            None => {
                let raw = build_opus_head(channels.clamp(1, 8) as u8, rate, 0, 0);
                parse_opus_head(&raw).unwrap()
            }
        };

        let ch = head.channels as u16;
        let multistream = head.stream_count > 1 || ch > 2;
        let mut streams = Vec::with_capacity(head.stream_count as usize);
        if !multistream {
            let ud = build_opus_head(ch as u8, rate, 0, 0);
            streams.push(SingleStreamDecoder::new(ch, rate, Some(&ud))?);
        } else {
            for s in 0..head.stream_count {
                let sch = if s < head.coupled_count { 2 } else { 1 };
                let ud = build_opus_head(sch as u8, rate, 0, 0);
                streams.push(SingleStreamDecoder::new(sch, rate, Some(&ud))?);
            }
        }
        let output_rate = streams[0].output_rate();
        let pre_skip_scaled = ((head.pre_skip as u64 * output_rate as u64) / 48_000) as usize;
        let output_gain_scale = gain_scale(head.output_gain);
        let (channel_map, sub_pkts, sub_pcm) = if multistream {
            let sc = streams.len();
            (
                build_channel_map(&head.mapping, sc, usize::from(head.coupled_count)),
                vec![Vec::new(); sc.saturating_sub(1)],
                vec![Vec::new(); sc],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            streams,
            channels: ch,
            coupled_count: head.coupled_count,
            mapping: head.mapping,
            output_rate,
            multistream,
            pre_skip: head.pre_skip,
            pre_skip_left: pre_skip_scaled,
            output_gain_scale,
            channel_map,
            sub_pkts,
            sub_pcm,
        })
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    pub fn is_multistream(&self) -> bool {
        self.multistream
    }

    /// Reset internal decoder state (e.g. on `FlushSourceBuffers` or stream boundary).
    pub fn flush(&mut self) {
        for s in &mut self.streams {
            s.flush();
        }
        self.pre_skip_left = ((self.pre_skip as u64 * self.output_rate as u64) / 48_000) as usize;
    }

    /// Decode one RFC 6716 (single-stream or multistream) Opus packet and append interleaved
    /// PCM16 samples to `out`. Returns the number of PCM frames (samples per channel) appended.
    pub fn decode_packet(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<usize, String> {
        let start = out.len();
        self.decode_packet_pcm(packet, out)?;
        self.trim_pre_skip(out, start);
        Ok((out.len() - start) / self.channels as usize)
    }

    fn decode_packet_pcm(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
        let start = out.len();

        if !self.multistream {
            self.streams[0].decode_packet(packet, out)?;
        } else {
            let stream_count = self.streams.len();
            let last = split_multistream_into(packet, stream_count, &mut self.sub_pkts)
                .ok_or_else(|| "invalid RFC 7845 multistream Opus packet".to_string())?;
            let coupled = usize::from(self.coupled_count);
            let mut frames = usize::MAX;
            for i in 0..stream_count {
                let sub: &[u8] = if i + 1 < stream_count { &self.sub_pkts[i] } else { last };
                let pcm = &mut self.sub_pcm[i];
                pcm.clear();
                let n = self.streams[i].decode_packet(sub, pcm)?;
                let expected_ch = if i < coupled { 2 } else { 1 };
                frames = frames.min(n).min(pcm.len() / expected_ch);
            }
            if frames == usize::MAX {
                frames = 0;
            }
            interleave_streams(&self.sub_pcm, &self.channel_map, frames, out);
        }

        // Apply RFC 7845 output gain if non-zero.
        if (self.output_gain_scale - 1.0).abs() > 1e-6 {
            for s in &mut out[start..] {
                let v = (*s as f32 * self.output_gain_scale).round();
                *s = v.clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            }
        }

        Ok(())
    }

    fn trim_pre_skip(&mut self, out: &mut Vec<i16>, start: usize) {
        // Trim any remaining pre-skip configured on the voice.
        if self.pre_skip_left > 0 {
            let ch = self.channels as usize;
            let produced_frames = (out.len() - start) / ch;
            let drop_frames = produced_frames.min(self.pre_skip_left);
            if drop_frames > 0 {
                out.drain(start..start + drop_frames * ch);
                self.pre_skip_left -= drop_frames;
            }
        }
    }

    /// Extract and decode all Opus packets from `data` into interleaved PCM16.
    pub fn decode_buffer(&mut self, data: &[u8], block_align: u16) -> Result<Vec<i16>, String> {
        let ExtractedPackets { packets, timing } = extract_buffer(data, block_align, self.multistream);
        if packets.is_empty() {
            return Err("buffer contains no valid RFC 6716 Opus packets".to_string());
        }
        // An MFT can defer output from an earlier call. Size only at a fresh decoder boundary;
        // otherwise old output could make this buffer's packet-duration estimate an undercount.
        let stream_boundary = self.streams.iter().all(|stream| stream.timestamp_100ns() == 0);
        let timing = timing.filter(|t| {
            // Reuse the voice's configured MFTs only at a decoder stream boundary
            // and when the Ogg headers describe the same channel layout and gain.
            u16::from(t.head.channels) == self.channels
                && usize::from(t.head.stream_count) == self.streams.len()
                && t.head.coupled_count == self.coupled_count
                && t.head.mapping == self.mapping
                && gain_scale(t.head.output_gain) == self.output_gain_scale
                && stream_boundary
        });
        let capacity = stream_boundary
            .then(|| expected_buffer_samples(&packets, timing.as_ref(), self.output_rate, self.channels, self.multistream))
            .flatten()
            .unwrap_or(0);
        let mut out = Vec::with_capacity(capacity);
        if let Some(timing) = timing {
            for pkt in &packets {
                let start = out.len();
                if let Err(err) = self.decode_packet_pcm(pkt, &mut out) {
                    out.truncate(start);
                    self.trim_pre_skip(&mut out, 0);
                    return Err(err);
                }
            }
            if timing.trim_pcm(&mut out, self.output_rate, self.channels as usize) {
                self.pre_skip_left = 0;
            } else {
                self.trim_pre_skip(&mut out, 0);
            }
        } else {
            for pkt in &packets {
                self.decode_packet(pkt, &mut out)?;
            }
        }
        Ok(out)
    }
}

/// Bound speculative allocation even when a caller presents an enormous packet sequence.
const MAX_PREALLOC_SAMPLES: usize = 16 << 20;

/// Exact decoded sample count for valid packets at the supported output rates. Multistream
/// decoding validates that every substream has this leading stream's duration before producing
/// output; Ogg timing already accumulated the same per-packet durations while parsing pages.
fn expected_buffer_samples(
    packets: &[Cow<'_, [u8]>],
    timing: Option<&OggTiming>,
    output_rate: u32,
    channels: u16,
    multistream: bool,
) -> Option<usize> {
    let samples_48k = match timing {
        Some(timing) => timing.decoded_48k,
        None => packets.iter().try_fold(0u64, |total, packet| {
            let packet = parse_packet(packet, multistream)?;
            Some(total.saturating_add(u64::from(packet.total_samples_48k)))
        })?,
    };
    let frames = u128::from(samples_48k).saturating_mul(u128::from(output_rate)) / 48_000;
    Some(frames.saturating_mul(u128::from(channels)).min(MAX_PREALLOC_SAMPLES as u128) as usize)
}

fn gain_scale(gain: i16) -> f32 {
    10.0f32.powf(f32::from(gain) / (20.0 * 256.0))
}

#[inline]
fn f32_to_i16(x: f32) -> i16 {
    if !x.is_finite() {
        return 0;
    }
    let scaled = (x * 32768.0).round();
    scaled.clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

#[cfg(test)]
pub(crate) mod tests;
