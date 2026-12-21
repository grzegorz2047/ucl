//! ERA's SHAPE subset for a title mixing its own voices. One graph submission makes 128
//! samples per channel. Recognize only the observed clear → XMA/SRC → planar float DMA
//! chains. No standalone output voice: the title consumes the four-frame rings itself.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{trace_command, Apu, Region, ShapeTables, XmaRegisters, APU, CONTEXT_BYTES, SHAPE};
use crate::hle::xma2::{Decoder, StreamConfig};

const SAMPLES: usize = 128;
const PACKET: usize = 2048;
const UNITY: usize = 1 << 18;
const FULL: u32 = 1 << 16;
const VALID_A: u32 = 1 << 20;
const VALID_B: u32 = 1 << 21;
const STATUS: usize = 0x18 / 4;
const BUSY: u32 = 1 << 9;
const KICK: usize = 0x140 / 4;
const LOCK: usize = 0x240 / 4;
const CLEAR: usize = 0x280 / 4;
const MASK_WORDS: usize = 10;

fn replace_bits(word: &AtomicU32, mask: u32, bits: u32) {
    let _ = word.try_update(Ordering::AcqRel, Ordering::Acquire, |v| Some((v & !mask) | bits));
}

#[derive(Default)]
pub(super) struct Engine {
    generation: u64,
    voices: HashMap<usize, Voice>,
    // A client may query the register page and run SHAPE without issuing a kick.
    locked: [u32; MASK_WORDS],
}

struct Voice {
    decoder: Decoder,
    input: [u32; 2],
    first_bit: u32,
    packet: usize,
    pcm: VecDeque<f32>,
    phase: usize,
}

// A SubmitCommand argument may be on the caller's stack. The ERA ABI uses size=0 even
// for commands with a fixed payload. Copy only their defined words and fail closed.
fn copy_words(from: usize, words: &mut [u32]) -> Option<()> {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    let size = std::mem::size_of_val(words);
    let mut read = 0;
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), from as *const _, words.as_mut_ptr().cast(), size, &mut read) };
    (ok != 0 && read == size).then_some(())
}

// Borrows the allocation record under the APU lock. ApuFree must acquire that lock
// before removing a record and can only release the backing store afterwards.
#[derive(Clone, Copy)]
struct Block<'a> {
    region: &'a Region,
    offset: usize,
    bytes: usize,
}

impl<'a> Block<'a> {
    fn new(region: &'a Region, offset: usize, bytes: usize) -> Option<Self> {
        (region.owned && offset.checked_add(bytes)? <= region.size as usize).then_some(Self { region, offset, bytes })
    }

    fn address(&self) -> usize {
        self.region.va + self.offset
    }

    fn words<const N: usize>(&self) -> Option<[u32; N]> {
        if N * 4 > self.bytes { return None; }
        let mut words = [0; N];
        copy_words(self.address(), &mut words)?;
        Some(words)
    }

    fn publish(&self, index: usize, word: u32) {
        if index < self.bytes / 4 {
            // Context words are naturally aligned and live for the duration of this call.
            unsafe { AtomicU32::from_ptr((self.address() as *mut u32).add(index)).store(word, Ordering::Release) };
        }
    }

    fn clear_xma(&self) {
        // Keep the buffer descriptors and format, resetting only validity and cursors.
        if self.bytes != 64 { return; }
        let words = unsafe { &*(self.address() as *const [AtomicU32; 16]) };
        replace_bits(&words[0], VALID_A | VALID_B | (31 << 27), 0);
        replace_bits(&words[1], 1 << 31, 0);
        replace_bits(&words[2], (1 << 26) - 1, 32);
        replace_bits(&words[9], 31, 0);
    }
}

struct Memory<'a> {
    apu: &'a Apu,
    tables: &'a ShapeTables,
}

impl<'a> Memory<'a> {
    fn pool(&self, addr: u32, alignment: u32, bytes: usize) -> Option<Block<'a>> {
        if addr % alignment != 0 { return None; }
        self.apu.regions.iter().find_map(|r| {
            if r.alignment != alignment || self.tables.arrays.contains(&r.va) { return None; }
            Block::new(r, addr.checked_sub(r.apu)? as usize, bytes)
        })
    }

    fn context(&self, table: usize, slot: usize) -> Option<Block<'a>> {
        let stride = match table { 0 => 32, 3 => 16, 4 => 64, _ => return None };
        let r = self.apu.regions.iter().find(|r| r.va == self.tables.arrays[table] && r.alignment == 256)?;
        // The allocator reserves CONTEXT_BYTES per slot even for the shorter SRC and DMA entries.
        if slot >= (r.size / CONTEXT_BYTES) as usize { return None; }
        Block::new(r, slot * stride, stride)
    }
}

impl Engine {
    /// True only when a recognized graph finished a frame. Control commands
    /// and malformed submissions never advance the producer's frame count.
    pub(super) fn submit(&mut self, kind: u32, data: *const c_void) -> bool {
        self.submit_with_registers(kind, data, None)
    }

    pub(super) fn submit_with_registers(&mut self, kind: u32, data: *const c_void, regs: Option<&XmaRegisters>) -> bool {
        let mut args = [0; 2];
        let count = match kind { 7 => 1, 1 | 0x10 | 0x13 => 2, _ => return false };
        if data.is_null() || copy_words(data as usize, &mut args[..count]).is_none() { return false; }
        let tables = SHAPE.lock().unwrap();
        let apu = APU.lock().unwrap();
        let mem = Memory { apu: &apu, tables: &tables };
        let accepted = self.command(&mem, kind, args, regs).is_some();
        if !accepted && trace_command("shape-unsupported", kind) {
            crate::xlog_info!("apu-trace: unsupported SHAPE command {kind:#x}, args {args:x?}");
        }
        accepted && kind == 1
    }

    fn sample_registers(&mut self, mem: &Memory, regs: &XmaRegisters) {
        for i in 0..MASK_WORDS {
            // A lock, reset and restart can all arrive between two graphs.
            self.locked[i] |= regs.0[LOCK + i].swap(0, Ordering::AcqRel);
            let mut clear = regs.0[CLEAR + i].swap(0, Ordering::AcqRel);
            while clear != 0 {
                let slot = i * 32 + clear.trailing_zeros() as usize;
                clear &= clear - 1;
                self.voices.remove(&slot);
                if let Some(context) = mem.context(4, slot) {
                    context.clear_xma();
                }
            }
            self.locked[i] &= !regs.0[KICK + i].swap(0, Ordering::AcqRel);
        }
    }

    fn command(&mut self, mem: &Memory, kind: u32, [a, b]: [u32; 2], regs: Option<&XmaRegisters>) -> Option<()> {
        // Slot numbers and decoder state are valid only for the tables that created them.
        if self.generation != mem.tables.generation {
            self.voices.clear();
            self.locked.fill(0);
            self.generation = mem.tables.generation;
        }
        let index = a as usize;
        match kind {
            1 if (3..=1536).contains(&index) => {
                if let Some(regs) = regs {
                    self.sample_registers(mem, regs);
                }
                let graph = mem.pool(b, 4, index * 8)?;
                let mut words = vec![0; index * 2];
                copy_words(graph.address(), &mut words)?;
                let ops: Vec<_> = words.chunks_exact(2).map(|p| p[0] as u64 | (p[1] as u64) << 32).collect();
                let mut remaining = ops.as_slice();
                let mut chains = Vec::new();
                while !remaining.is_empty() {
                    let chain = Chain::parse(remaining)?;
                    remaining = &remaining[2 * chain.channels + 1..];
                    chains.push(chain);
                }
                let mut rendered = false;
                for chain in chains {
                    if self.run_voice(mem, &chain, regs).is_some() {
                        rendered = true;
                    } else if trace_command("shape-voice-skip", kind) {
                        crate::xlog_info!("apu-trace: skipped SHAPE voice {} DMA {:?}", chain.slot, chain.dma);
                    }
                }
                if !rendered { return None; }
            }
            7 => { self.voices.remove(&index); }
            // The consumer has read all four frames of this DMA ring.
            0x10 if b == 4 => {
                let dma = mem.context(3, index)?;
                let [_, state, _, format] = dma.words()?;
                if format != 0x103 || state & FULL == 0 { return None; }
                dma.publish(1, state & !FULL);
            }
            // The producer has refilled one of the two XMA input buffers.
            0x13 if b < 2 && self.voices.contains_key(&index) => {
                let xma = mem.context(4, index)?;
                let [flags] = xma.words()?;
                xma.publish(0, flags | (VALID_A << b));
            }
            _ => return None,
        }
        Some(())
    }

    fn run_voice(&mut self, mem: &Memory, chain: &Chain, regs: Option<&XmaRegisters>) -> Option<()> {
        let Some(regs) = regs else { return self.run(mem, chain) };
        if self.locked.get(chain.slot / 32)? & (1 << (chain.slot % 32)) != 0 {
            return None;
        }
        let status = &regs.0[STATUS];
        replace_bits(status, 0x3ff, BUSY | chain.slot as u32);
        let result = self.run(mem, chain);
        status.fetch_and(!BUSY, Ordering::Release);
        result
    }

    fn run(&mut self, mem: &Memory, chain: &Chain) -> Option<()> {
        let xma = mem.context(4, chain.slot)?;
        let x = xma.words::<9>()?;
        let src = mem.context(0, chain.slot)?.words::<5>()?;
        let step = (src[1] & 0x1fffff) as usize;
        let channels = chain.channels;
        // Two 2-packet buffers, first packet header skipped by the decoder itself.
        if x[0] & !(VALID_A | VALID_B) != 0x07c00002 || x[1] & !0x38000000 != 0x83400002 ||
            !(32..PACKET as u32 * 8).contains(&x[2]) || ((x[1] >> 29) & 1) as usize + 1 != channels ||
            step == 0 || src[4] & 0x1fffff != step as u32 || src[1] >> 21 != 2 {
            return None;
        }
        let rate = [24_000, 32_000, 44_100, 48_000][((x[1] >> 27) & 3) as usize];
        let input = [x[5], x[6]];
        if x[5].checked_add(2 * PACKET as u32)? != x[6] { return None; }
        let packets = mem.pool(x[5], PACKET as u32, PACKET * 4)?;
        let mut outputs = Vec::with_capacity(channels);
        for &slot in &chain.dma[..channels] {
            let dma = mem.context(3, slot)?;
            let [_, state, address, format] = dma.words()?;
            if format != 0x103 || state & !0x303 != 0 { return None; }
            let ring = mem.pool(address, 512, SAMPLES * 4 * 4)?;
            if let Some(&(_, prior, first)) = outputs.first() {
                if state != prior || address.checked_sub(2048)? != first { return None; }
            }
            outputs.push(((dma, ring), state, address));
        }
        if self.voices.get(&chain.slot).is_none_or(|v| v.input != input ||
            v.decoder.channels() as usize != channels || v.decoder.sample_rate() != rate) {
            let cfg = StreamConfig::from_xma2_wfx(channels as u16, rate, &[]).ok()?;
            self.voices.insert(chain.slot, Voice { decoder: Decoder::new(cfg).ok()?, input, first_bit: x[2], packet: 0,
                pcm: VecDeque::new(), phase: 0 });
        }
        let voice = self.voices.get_mut(&chain.slot)?;
        let mut flags = x[0];
        let last = voice.phase + (SAMPLES - 1) * step;
        let needed = (last.div_ceil(UNITY) + 1).max((last + step) / UNITY);
        while voice.pcm.len() / channels < needed {
            let valid = VALID_A << (voice.packet / 2);
            if flags & valid == 0 { break; }
            let mut packet = [0u32; PACKET / 4];
            copy_words(packets.address() + voice.packet * PACKET, &mut packet)?;
            // On seek the first frame can start part-way into the packet. XMA2's
            // big-endian header counts those bits after its own 32 bits. A fresh
            // decoder skips the continuation, leaving the title's packet untouched.
            if voice.first_bit > 32 && packet[0] != u32::MAX {
                let header = u32::from_be(packet[0]) & !(0x7fff << 11);
                packet[0] = (header | (voice.first_bit - 32) << 11).to_be();
            }
            voice.first_bit = 32;
            // A local packet copy avoids borrowing the producer's memory across a decode.
            let bytes = unsafe { std::slice::from_raw_parts(packet.as_ptr().cast::<u8>(), PACKET) };
            let decoded = voice.decoder.decode_packets_f32(bytes, false);
            if trace_command("shape-xma", 1) {
                crate::xlog_info!("apu-trace: SHAPE XMA slot {} channels {channels} rate {rate} packet {} samples {:?}",
                    chain.slot, voice.packet, decoded.as_ref().map(Vec::len));
            }
            if let Ok(samples) = decoded { voice.pcm.extend(samples); }
            voice.packet = (voice.packet + 1) % 4;
            if voice.packet % 2 == 0 {
                flags &= !valid;
                xma.publish(0, flags);
            }
        }
        let planes = voice.render(channels, step);
        for (c, &((dma, ring), state, _)) in outputs.iter().enumerate() {
            let write = (state >> 8) as usize;
            // Each validated 2048-byte ring has four 512-byte planar float frames. The
            // producer owns the free frame until it publishes the new write position.
            let dest = ring.address() as *mut f32;
            unsafe { std::ptr::copy_nonoverlapping(planes[c].as_ptr(), dest.add(write * SAMPLES), SAMPLES) };
            let next = (write as u32 + 1) % 4;
            let read = state & 3;
            dma.publish(1, read | next << 8 | if next == read { FULL } else { 0 });
        }
        Some(())
    }
}

impl Voice {
    fn render(&mut self, channels: usize, step: usize) -> [[f32; SAMPLES]; 2] {
        let mut out = [[0.0; SAMPLES]; 2];
        for i in 0..SAMPLES {
            let pos = self.phase / UNITY * channels;
            let frac = (self.phase % UNITY) as f32 / UNITY as f32;
            for c in 0..channels {
                let a = self.pcm.get(pos + c).copied().unwrap_or(0.0);
                let b = self.pcm.get(pos + c + channels).copied().unwrap_or(a);
                let value = a + frac * (b - a);
                if value.is_finite() { out[c][i] = value.clamp(-1.0, 1.0); }
            }
            self.phase += step;
        }
        self.pcm.drain(..(self.phase / UNITY * channels).min(self.pcm.len()));
        self.phase %= UNITY;
        out
    }
}

struct Chain {
    slot: usize,
    channels: usize,
    dma: [usize; 2],
}

impl Chain {
    fn parse(ops: &[u64]) -> Option<Self> {
        // Clear one intermediate buffer per channel, decode to those buffers,
        // then transfer them in order to distinct DMA contexts.
        let channels = if ops.get(1)? & 0x1fff == 1 { 2 } else { 1 };
        let decode = *ops.get(channels)?;
        let left = (decode >> 25) & 0x1fff;
        let right = (decode >> 38) & 0x1fff;
        if decode & 0x1fff != 2 || decode >> 51 != 0 || (left == right) != (channels == 1) { return None; }
        let mut dma = [0; 2];
        for (i, bus) in [left, right].into_iter().take(channels).enumerate() {
            let transfer = *ops.get(channels + 1 + i)?;
            if ops[i] != (0x802001 | bus << 33) || transfer >> 39 != 0 ||
                transfer & ((1 << 27) - 1) != (0x10 | bus << 14) { return None; }
            dma[i] = (transfer >> 27) as usize;
        }
        if channels == 2 && dma[0] == dma[1] { return None; }
        Some(Self { slot: ((decode >> 13) & 0xfff) as usize, channels, dma })
    }
}

#[cfg(test)]
mod tests;
