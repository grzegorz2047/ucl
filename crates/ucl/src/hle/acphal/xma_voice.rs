//! One XMA decoder context, served the way the hardware serves a kick from its register page.
//!
//! An ERA title that mixes its own voices submits SHAPE graphs (`shape`). Microsoft's Xbox 360
//! emulator does not: it allocates decoder contexts only and passes the console's register
//! writes on. Each kick then means: read frames at the context's input cursor, write PCM16
//! into its output ring until the ring is full or the input ends, and publish the cursors.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::hle::xma2::{FrameDecoder, SAMPLES_PER_FRAME};

const PACKET: usize = 2048;
const PACKET_BITS: usize = PACKET * 8;
const HEADER_BITS: usize = 32;
const PAYLOAD: usize = PACKET - 4;
const LENGTH_BITS: usize = 15;
const NO_FRAME: usize = 0x7fff;
/// The output ring is counted in these.
const BLOCK: usize = 256;
const SUBFRAMES: usize = 4;
const CURSOR: u32 = (1 << 26) - 1;
/// Steps in a row that may produce no PCM: skipped packets, damaged frames.
const MAX_IDLE_STEPS: usize = 4096;

/// Memory the audio processor addresses. Both refuse a span outside one allocation.
pub(super) trait Bus {
    fn read(&self, apu: u32, out: &mut [u8]) -> bool;
    fn write(&self, apu: u32, data: &[u8]) -> bool;
}

/// What one kick did.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Served {
    pub frames: u32,
    pub damaged: u32,
    pub blocks: u32,
}

/// The words of a context this decoder reads; `store` writes back only those it owns.
struct Context([u32; 16]);

impl Context {
    fn bits(&self, word: usize, shift: u32, count: u32) -> u32 {
        (self.0[word] >> shift) & ((1 << count) - 1)
    }

    fn set(&mut self, word: usize, shift: u32, count: u32, value: u32) {
        let mask = ((1 << count) - 1) << shift;
        self.0[word] = (self.0[word] & !mask) | ((value << shift) & mask);
    }

    fn buffer(&self) -> usize { (self.0[4] >> 31) as usize }
    fn valid(&self, buffer: usize) -> bool { self.0[0] & (1 << (20 + buffer)) != 0 }
    fn packets(&self, buffer: usize) -> usize { (self.0[buffer] & 0xfff) as usize }
    fn cursor(&self) -> usize { (self.0[2] & CURSOR) as usize }
    fn set_cursor(&mut self, bit: usize) { self.set(2, 0, 26, bit as u32) }
    fn channels(&self) -> usize { 1 + self.bits(1, 29, 1) as usize }
    fn rate(&self) -> u32 { [24_000, 32_000, 44_100, 48_000][self.bits(1, 27, 2) as usize] }

    /// The current input buffer is used up: hand it back and go to the start of the other.
    fn finish_buffer(&mut self) {
        self.0[0] &= !(1 << (20 + self.buffer()));
        self.0[4] ^= 1 << 31;
        self.set_cursor(HEADER_BITS);
    }
}

#[derive(Clone, Copy)]
struct Packet {
    buffer: usize,
    index: usize,
    header: u32,
}

impl Packet {
    /// Bit where the first new frame starts; the bits before it continue the previous one.
    fn first_frame(&self) -> usize { ((self.header >> 11) & 0x7fff) as usize + HEADER_BITS }
    /// Packets of other streams up to the next one of this stream (0xff: padding).
    fn skip(&self) -> usize { match self.header & 0xff { 0xff => 0, n => n as usize } }
}

/// A frame whose rest is in an input buffer the title has not handed over yet.
struct Split {
    data: Vec<u8>,
    start: usize,
}

enum Step { Frame, Moved, Wait }

enum Gathered {
    /// Its length in bits.
    Frame(usize),
    NoFrame,
    /// The rest comes in a buffer that is not valid yet, after this many packets of other streams.
    NeedInput(usize),
}

#[derive(Default)]
pub(super) struct Voice {
    decoder: Option<(FrameDecoder, usize, u32)>,
    /// Decoded PCM that did not fit into the ring yet.
    pcm: Vec<u8>,
    split: Option<Split>,
    /// Input buffer and cursor as published last. Another value is a seek or a new sound.
    place: Option<(usize, usize)>,
    /// Packets of other streams at the start of the next input buffer.
    skip: usize,
    /// Subframes to leave out after a jump to the loop start.
    loop_skip: usize,
    /// Marks the context's overlap buffer as belonging to this voice's history. The title
    /// clears or replaces that buffer for a new sound.
    token: u64,
    token_published: bool,
}

impl Voice {
    pub(super) fn kick(&mut self, words: &[AtomicU32; 16], big_endian: bool, bus: &impl Bus) -> Served {
        let mut served = Served::default();
        let mut c = Context(std::array::from_fn(|i| words[i].load(Ordering::Acquire)));
        let capacity = c.bits(0, 22, 5) as usize;
        if c.0[1] >> 31 == 0 || capacity == 0 {
            return served;
        }
        self.resume(&c, bus);
        let read = c.bits(9, 0, 5) as usize % capacity;
        let mut write = c.bits(0, 27, 5) as usize % capacity;
        // Equal cursors with a valid output buffer mean an empty ring.
        let mut space = capacity - (write + capacity - read) % capacity;
        let wanted = (c.bits(1, 20, 4) as usize).clamp(1, capacity);
        let mut idle = 0;
        while space != 0 {
            if self.pcm.is_empty() {
                if space < wanted || idle > MAX_IDLE_STEPS {
                    break;
                }
                match self.step(&mut c, big_endian, bus, &mut served) {
                    Step::Frame | Step::Moved => idle += 1,
                    Step::Wait => break,
                }
                continue;
            }
            idle = 0;
            let n = (self.pcm.len() / BLOCK).min(space).min(capacity - write);
            if !bus.write(c.0[7].wrapping_add((write * BLOCK) as u32), &self.pcm[..n * BLOCK]) {
                self.pcm.clear();
                break;
            }
            self.pcm.drain(..n * BLOCK);
            write = (write + n) % capacity;
            space -= n;
            served.blocks += n as u32;
        }
        if served.blocks != 0 {
            c.set(0, 27, 5, write as u32);
            if space == 0 {
                // Full: the cursors are equal again, so only this bit tells it from empty.
                c.0[1] &= !(1 << 31);
            }
            self.token_published |= bus.write(c.0[8], &self.token.to_le_bytes());
        }
        self.place = Some((c.buffer(), c.cursor()));
        for i in [2, 4, 1, 0] {
            words[i].store(c.0[i], Ordering::Release);
        }
        served
    }

    /// The register page's clear: keep the buffers and the format, drop validity and cursors.
    pub(super) fn clear(&mut self, words: &[AtomicU32; 16]) {
        *self = Self::default();
        for (i, keep, set) in [(0, !(3 << 20 | 31 << 27), 0), (1, !(1 << 31), 0), (2, !CURSOR, HEADER_BITS as u32), (9, !31, 0)] {
            let _ = words[i].try_update(Ordering::AcqRel, Ordering::Acquire, |v| Some(v & keep | set));
        }
    }

    /// Keep the decoder's history only for the sound it belongs to.
    fn resume(&mut self, c: &Context, bus: &impl Bus) {
        static NEXT: AtomicU64 = AtomicU64::new(0x584d_4100_0000_0001);
        let moved = self.place != Some((c.buffer(), c.cursor()));
        let mut token = [0; 8];
        let known = !bus.read(c.0[8], &mut token) || u64::from_le_bytes(token) == self.token;
        let format = (c.channels(), c.rate());
        let new_format = self.decoder.as_ref().is_none_or(|d| (d.1, d.2) != format);
        if new_format || !known && (moved || self.token_published) {
            *self = Self { token: NEXT.fetch_add(1, Ordering::Relaxed), ..Self::default() };
            self.decoder = Some((FrameDecoder::new(format.0, format.1), format.0, format.1));
        } else if moved {
            self.pcm.clear();
            self.split = None;
            (self.skip, self.loop_skip) = (0, 0);
        }
    }

    fn packet(&self, c: &Context, buffer: usize, index: usize, bus: &impl Bus) -> Option<Packet> {
        if !c.valid(buffer) || index >= c.packets(buffer) {
            return None;
        }
        let mut header = [0; 4];
        bus.read(c.0[5 + buffer].wrapping_add((index * PACKET) as u32), &mut header)
            .then_some(Packet { buffer, index, header: u32::from_be_bytes(header) })
    }

    /// The next packet of this stream, or how many packets to pass over in the next buffer.
    fn following(&self, c: &Context, p: Packet, bus: &impl Bus) -> Result<Packet, usize> {
        let index = p.index + 1 + p.skip();
        let count = c.packets(p.buffer);
        if index < count {
            return self.packet(c, p.buffer, index, bus).ok_or(0);
        }
        let index = index - count;
        if p.buffer != c.buffer() {
            return Err(index);
        }
        self.packet(c, p.buffer ^ 1, index, bus).ok_or(index)
    }

    fn append(&self, c: &Context, p: Packet, data: &mut Vec<u8>, bus: &impl Bus) -> bool {
        let at = data.len();
        data.resize(at + PAYLOAD, 0);
        bus.read(c.0[5 + p.buffer].wrapping_add((p.index * PACKET + 4) as u32), &mut data[at..])
    }

    /// Move the cursor to the first frame that starts in `p` or in a packet after it.
    fn settle(&mut self, c: &mut Context, mut p: Packet, bus: &impl Bus) {
        while p.first_frame() >= PACKET_BITS {
            match self.following(c, p, bus) {
                Ok(next) => {
                    if next.buffer != c.buffer() {
                        c.finish_buffer();
                    }
                    p = next;
                }
                Err(skip) => return self.leave(c, p, skip),
            }
        }
        if p.buffer != c.buffer() {
            c.finish_buffer();
        }
        c.set_cursor(p.index * PACKET_BITS + p.first_frame());
    }

    /// No packet of this stream is left after `p`.
    fn leave(&mut self, c: &mut Context, p: Packet, skip: usize) {
        if p.buffer != c.buffer() {
            c.finish_buffer();
        }
        c.finish_buffer();
        self.skip = skip;
    }

    fn step(&mut self, c: &mut Context, big_endian: bool, bus: &impl Bus, served: &mut Served) -> Step {
        if !c.valid(c.buffer()) {
            if !c.valid(c.buffer() ^ 1) {
                return Step::Wait;
            }
            c.finish_buffer();
        }
        let buffer = c.buffer();
        let cursor = c.cursor().max(HEADER_BITS);
        let skip = if cursor == HEADER_BITS { std::mem::take(&mut self.skip) } else { 0 };
        let index = cursor / PACKET_BITS + skip;
        let Some(first) = self.packet(c, buffer, index, bus) else {
            // An empty buffer, a cursor past its end or memory that is not the processor's.
            self.split = None;
            c.finish_buffer();
            return Step::Moved;
        };
        let bit = (cursor % PACKET_BITS).max(HEADER_BITS);

        let mut at = first;
        let (mut data, start) = match self.split.take() {
            Some(s) if bit == HEADER_BITS => {
                let mut data = s.data;
                if !self.append(c, first, &mut data, bus) {
                    c.finish_buffer();
                    return Step::Moved;
                }
                (data, s.start)
            }
            _ if bit < first.first_frame() => {
                // Inside the rest of a frame whose start was never seen.
                self.settle(c, first, bus);
                return Step::Moved;
            }
            _ => {
                let mut data = Vec::with_capacity(PAYLOAD * 2);
                if !self.append(c, first, &mut data, bus) {
                    c.finish_buffer();
                    return Step::Moved;
                }
                (data, bit - HEADER_BITS)
            }
        };

        let length = match self.gather(c, &mut at, &mut data, start, bus) {
            Gathered::Frame(length) => length,
            Gathered::NoFrame => {
                if data.len() > PAYLOAD {
                    self.settle(c, at, bus);
                } else {
                    self.next_packet(c, at, bus);
                }
                return Step::Moved;
            }
            Gathered::NeedInput(skip) => {
                self.leave(c, at, skip);
                self.split = Some(Split { data, start });
                return Step::Moved;
            }
        };
        let end = start + length - (data.len() - PAYLOAD) * 8 + HEADER_BITS;
        let crossed = data.len() > PAYLOAD;
        if crossed && end > at.first_frame() {
            // The packet does not continue this frame: a new sound or a damaged stream.
            served.damaged += 1;
            self.settle(c, at, bus);
            return Step::Moved;
        }

        let at_loop_end = c.bits(0, 12, 8) != 0 && cursor == ((c.0[4] & CURSOR) as usize).max(HEADER_BITS);
        let mut pcm = [[0.0; SAMPLES_PER_FRAME]; 2];
        let Some((decoder, channels, _)) = self.decoder.as_mut() else { return Step::Wait };
        let channels = *channels;
        let more = decoder.decode(&data, start, length, &mut pcm);
        if more.is_some() {
            served.frames += 1;
            let from = std::mem::take(&mut self.loop_skip);
            let to = if at_loop_end { (c.bits(1, 14, 3) as usize + 1).min(SUBFRAMES) } else { SUBFRAMES };
            const SAMPLES: usize = SAMPLES_PER_FRAME / SUBFRAMES;
            for i in from.min(to) * SAMPLES..to * SAMPLES {
                for plane in &pcm[..channels] {
                    let s = (plane[i] * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                    self.pcm.extend(if big_endian { s.to_be_bytes() } else { s.to_le_bytes() });
                }
            }
        } else {
            served.damaged += 1;
        }

        if at_loop_end && !crossed {
            let left = c.bits(0, 12, 8);
            if left != 255 {
                c.set(0, 12, 8, left - 1);
            }
            self.loop_skip = c.bits(1, 17, 3) as usize;
            c.set_cursor(((c.0[3] & CURSOR) as usize).max(HEADER_BITS));
        } else if crossed {
            self.settle(c, at, bus);
        } else if more == Some(true) && end < PACKET_BITS {
            c.set_cursor(at.index * PACKET_BITS + end);
        } else {
            self.next_packet(c, at, bus);
        }
        Step::Frame
    }

    fn next_packet(&mut self, c: &mut Context, p: Packet, bus: &impl Bus) {
        match self.following(c, p, bus) {
            Ok(next) => {
                if p.buffer != c.buffer() || next.buffer != c.buffer() {
                    c.finish_buffer();
                }
                self.settle(c, next, bus);
            }
            Err(skip) => self.leave(c, p, skip),
        }
    }

    /// Collect the packets of the frame at bit `start`.
    fn gather(&self, c: &Context, at: &mut Packet, data: &mut Vec<u8>, start: usize, bus: &impl Bus) -> Gathered {
        loop {
            let have = data.len() * 8 - start;
            if have >= LENGTH_BITS {
                let length = peek(data, start, LENGTH_BITS);
                if length <= LENGTH_BITS || length == NO_FRAME {
                    return Gathered::NoFrame;
                }
                if have >= length {
                    return Gathered::Frame(length);
                }
            }
            match self.following(c, *at, bus) {
                Ok(next) if self.append(c, next, data, bus) => *at = next,
                Ok(_) => return Gathered::NoFrame,
                Err(skip) => return Gathered::NeedInput(skip),
            }
        }
    }
}

fn peek(data: &[u8], at: usize, count: usize) -> usize {
    (at..at + count).fold(0, |v, i| v << 1 | (data[i / 8] >> (7 - i % 8) & 1) as usize)
}

#[cfg(test)]
mod tests;
