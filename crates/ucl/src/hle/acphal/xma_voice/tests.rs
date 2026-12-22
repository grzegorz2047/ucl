#![cfg(feature = "t-core-host")]

use std::cell::RefCell;

use super::*;
use crate::hle::xma2::tests::{expand_sparse, pad_packet, CROSS_PACKET_SPARSE, MONO_48K_PREFIX, STEREO_MS_PREFIX, SURROUND_5_1_SPARSE};
use crate::hle::xma2::{Decoder, StreamConfig};

const INPUT: [u32; 2] = [0x1000, 0x9000];
const RING: u32 = 0x1_1000;
const WORK: u32 = 0x1_4000;

/// The processor's memory from address 0x1000 up.
struct Ram(RefCell<Vec<u8>>);

impl Ram {
    fn new() -> Self { Self(RefCell::new(vec![0; 0x1_4000])) }
}

impl Bus for Ram {
    fn read(&self, apu: u32, out: &mut [u8]) -> bool {
        let ram = self.0.borrow();
        let Some(from) = (apu as usize).checked_sub(0x1000).and_then(|a| ram.get(a..a + out.len())) else { return false };
        out.copy_from_slice(from);
        true
    }

    fn write(&self, apu: u32, data: &[u8]) -> bool {
        let mut ram = self.0.borrow_mut();
        let Some(to) = (apu as usize).checked_sub(0x1000).and_then(|a| ram.get_mut(a..a + data.len())) else { return false };
        to.copy_from_slice(data);
        true
    }
}

struct Title {
    ram: Ram,
    words: [AtomicU32; 16],
    voice: Voice,
    pcm: Vec<i16>,
}

impl Title {
    /// A context as the emulator fills it: 48 kHz, four subframes per pass, both cursors at 0.
    fn new(stereo: bool, blocks: u32) -> Self {
        let mut w = [0u32; 16];
        w[0] = blocks << 22;
        w[1] = 1 << 31 | (stereo as u32) << 29 | 3 << 27 | 4 << 20;
        w[2] = HEADER_BITS as u32;
        (w[5], w[6], w[7], w[8]) = (INPUT[0], INPUT[1], RING, WORK);
        Self { ram: Ram::new(), words: w.map(AtomicU32::new), voice: Voice::default(), pcm: Vec::new() }
    }

    fn get(&self, word: usize) -> u32 { self.words[word].load(Ordering::Relaxed) }
    fn put(&self, word: usize, value: u32) { self.words[word].store(value, Ordering::Relaxed) }
    fn valid(&self, buffer: usize) -> bool { self.get(0) >> (20 + buffer) & 1 != 0 }

    fn supply(&self, buffer: usize, packets: &[u8]) {
        assert!(!self.valid(buffer) && self.ram.write(INPUT[buffer], packets));
        self.put(buffer, self.get(buffer) & !0xfff | (packets.len() / PACKET) as u32);
        self.put(0, self.get(0) | 1 << (20 + buffer));
    }

    /// One kick, then read all the ring holds and hand it back empty.
    fn pass(&mut self) -> Served {
        let before = self.get(0) >> 27;
        let served = self.voice.kick(&self.words, true, &self.ram);
        let capacity = self.get(0) >> 22 & 31;
        let write = self.get(0) >> 27;
        assert_eq!((before + served.blocks) % capacity, write);
        assert_eq!(self.get(1) >> 31 == 0, served.blocks == capacity, "only a full ring is taken back");
        for i in 0..served.blocks {
            let mut block = [0; BLOCK];
            assert!(self.ram.read(RING + (before + i) % capacity * BLOCK as u32, &mut block));
            self.pcm.extend(block.chunks_exact(2).map(|b| i16::from_be_bytes([b[0], b[1]])));
        }
        self.put(9, write);
        self.put(1, self.get(1) | 1 << 31);
        served
    }

    fn play(&mut self) {
        while self.pass().blocks != 0 {}
    }
}

/// What UCL's packet decoder makes of the same stream. It leaves out the first frame and 64 samples.
fn reference(data: &[u8], channels: u16) -> Vec<i16> {
    let config = StreamConfig::from_xma2_wfx(channels, 48_000, &[]).unwrap();
    Decoder::new(config).unwrap().decode_buffer_i16(data, false).unwrap()
}

fn assert_plays(pcm: &[i16], expected: &[i16], channels: usize) {
    let skipped = (SAMPLES_PER_FRAME + 64) * channels;
    assert!(!expected.is_empty() && expected.iter().any(|&s| s != 0));
    assert_eq!(pcm.len(), expected.len() + skipped);
    assert!(pcm[skipped..] == *expected, "the samples differ");
}

#[test]
fn kicks_fill_the_ring_and_release_the_input() {
    for (stereo, prefix) in [(false, MONO_48K_PREFIX), (true, STEREO_MS_PREFIX)] {
        for blocks in [8, 16, 31] {
            let data = pad_packet(prefix);
            let mut t = Title::new(stereo, blocks);
            t.supply(0, &data);
            t.put(10, 0x1234);
            t.play();
            assert_plays(&t.pcm, &reference(&data, 1 + stereo as u16), 1 + stereo as usize);
            assert!(!t.valid(0) && !t.valid(1));
            assert_eq!((t.get(4) >> 31, t.get(2)), (1, HEADER_BITS as u32), "the other buffer is next");
            assert_eq!((t.get(5), t.get(7), t.get(10)), (INPUT[0], RING, 0x1234));
        }
    }
}

#[test]
fn a_full_ring_keeps_the_rest_for_the_next_kick() {
    let data = pad_packet(STEREO_MS_PREFIX);
    let mut t = Title::new(true, 12);
    t.put(9, 5);
    t.put(0, t.get(0) | 5 << 27);
    t.supply(0, &data);
    // The title has read nothing: a second kick must not touch what it has not taken yet.
    assert_eq!(t.voice.kick(&t.words, true, &t.ram), Served { frames: 2, damaged: 0, blocks: 12 });
    assert_eq!((t.get(0) >> 27, t.get(1) >> 31), (5, 0));
    assert_eq!(t.voice.kick(&t.words, true, &t.ram), Served::default());
    for i in 0..12 {
        let mut block = [0; BLOCK];
        t.ram.read(RING + (5 + i) % 12 * BLOCK as u32, &mut block);
        t.pcm.extend(block.chunks_exact(2).map(|b| i16::from_be_bytes([b[0], b[1]])));
    }
    t.put(1, t.get(1) | 1 << 31);
    t.play();
    assert_plays(&t.pcm, &reference(&data, 2), 2);
}

#[test]
fn a_frame_may_continue_in_a_buffer_that_comes_later() {
    let data = expand_sparse(CROSS_PACKET_SPARSE);
    let expected = reference(&data, 1);
    let mut whole = Title::new(false, 8);
    whole.supply(0, &data);
    whole.play();
    assert_plays(&whole.pcm, &expected, 1);

    let packets: Vec<_> = data.chunks(PACKET).collect();
    assert!(packets.len() > 1);
    for late in [false, true] {
        let mut t = Title::new(false, 8);
        for (i, packet) in packets.iter().enumerate() {
            t.supply(i % 2, packet);
            // Both buffers filled ahead, or each one only after the title has seen the last one taken.
            if late || i > 0 {
                t.play();
                assert!(!t.valid(i % 2), "a used up buffer must go back to the title");
            }
        }
        t.play();
        assert!(t.pcm == whole.pcm, "late {late}");
    }
}

#[test]
fn contexts_of_one_interleaved_stream_follow_their_own_packets() {
    let data = expand_sparse(SURROUND_5_1_SPARSE);
    let all = reference(&data, 6);
    for stream in 0..3 {
        let mut t = Title::new(true, 16);
        t.supply(0, &data);
        t.put(2, (stream * PACKET_BITS + HEADER_BITS) as u32);
        t.play();
        let expected: Vec<i16> = all.chunks_exact(6).flat_map(|f| [f[stream * 2], f[stream * 2 + 1]]).collect();
        assert_plays(&t.pcm, &expected, 2);
        assert!(!t.valid(0));
    }
}

#[test]
fn an_interleaved_stream_goes_on_at_its_own_packet_of_the_next_buffer() {
    let data = expand_sparse(SURROUND_5_1_SPARSE);
    let all = reference(&[&data[..], &data[..]].concat(), 6);
    for late in [false, true] {
        for stream in 0..3 {
            let mut t = Title::new(true, 16);
            t.supply(0, &data);
            t.put(2, (stream * PACKET_BITS + HEADER_BITS) as u32);
            if late {
                t.play();
                assert!(!t.valid(0));
            }
            t.supply(1, &data);
            t.play();
            let expected: Vec<i16> = all.chunks_exact(6).flat_map(|f| [f[stream * 2], f[stream * 2 + 1]]).collect();
            assert_plays(&t.pcm, &expected, 2);
            assert!(!t.valid(0) && !t.valid(1));
        }
    }
}

#[test]
fn a_loop_ends_and_starts_at_the_given_subframes() {
    let data = pad_packet(MONO_48K_PREFIX);
    let mut plain = Title::new(false, 4);
    plain.supply(0, &data);
    let mut starts = Vec::new();
    while { starts.push(plain.get(2)); plain.pass().blocks != 0 } {}
    let mut t = Title::new(false, 4);
    t.supply(0, &data);
    // Frames 0..=5, of frame 5 two subframes. Then twice 3..=5 without the first subframe of 3.
    t.put(0, t.get(0) | 2 << 12);
    t.put(1, t.get(1) | 1 << 14 | 1 << 17);
    t.put(3, starts[3]);
    t.put(4, starts[5]);
    t.play();
    let subframe = SAMPLES_PER_FRAME / SUBFRAMES;
    let first = 5 * SAMPLES_PER_FRAME + 2 * subframe;
    assert_eq!(t.pcm.len(), 12 * SAMPLES_PER_FRAME + 2 * (3 * SAMPLES_PER_FRAME - 3 * subframe));
    assert!(t.pcm[..first] == plain.pcm[..first]);
    // After the jump the overlap of the frame before the loop start is missing for half a frame.
    let again = first + SAMPLES_PER_FRAME - subframe;
    assert!(t.pcm[again..again + SAMPLES_PER_FRAME] == plain.pcm[4 * SAMPLES_PER_FRAME..5 * SAMPLES_PER_FRAME]);
    assert_eq!(t.get(0) >> 12 & 0xff, 0);
}

#[test]
fn a_new_sound_does_not_inherit_the_last_one() {
    let data = pad_packet(MONO_48K_PREFIX);
    let mut fresh = Title::new(false, 8);
    fresh.supply(0, &data);
    fresh.play();
    for clear in [false, true] {
        let mut t = Title::new(false, 8);
        t.supply(0, &data);
        t.pass();
        if clear {
            t.voice.clear(&t.words);
            assert_eq!((t.get(0) & !(31 << 22), t.get(1) >> 31, t.get(2), t.get(9)), (1, 0, HEADER_BITS as u32, 0));
            t.put(1, t.get(1) | 1 << 31);
        } else {
            t.put(0, 8 << 22);
            t.put(2, HEADER_BITS as u32);
            t.put(9, 0);
        }
        t.ram.write(WORK, &[0; 256]);
        t.pcm.clear();
        t.supply(0, &data);
        t.play();
        assert!(t.pcm == fresh.pcm, "clear {clear}");
    }
}

#[test]
fn nothing_moves_without_an_output_buffer_or_input() {
    let data = pad_packet(MONO_48K_PREFIX);
    let mut t = Title::new(false, 8);
    let before: Vec<u32> = (0..16).map(|i| t.get(i)).collect();
    assert_eq!(t.pass(), Served::default());
    assert_eq!(before, (0..16).map(|i| t.get(i)).collect::<Vec<_>>());
    t.supply(0, &data);
    t.put(1, t.get(1) & !(1 << 31));
    assert_eq!(t.voice.kick(&t.words, true, &t.ram), Served::default());
    assert!(t.valid(0));
    // Input that is not the processor's memory goes back instead of blocking the title.
    let mut t = Title::new(false, 8);
    t.supply(0, &data);
    t.put(5, 0xdead_0000);
    assert_eq!(t.pass().frames, 0);
    assert!(!t.valid(0));
}

#[test]
fn damaged_contexts_and_packets_always_come_to_an_end() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u32
    };
    let good = [pad_packet(STEREO_MS_PREFIX), expand_sparse(CROSS_PACKET_SPARSE)];
    for round in 0..3000 {
        let mut t = Title::new(random() & 1 != 0, 1 + random() % 31);
        for buffer in 0..2 {
            let mut data = if round % 3 == 0 { vec![0; PACKET * 2] } else { good[random() as usize % 2].clone() };
            let flips = if round % 3 == 0 { data.len() } else { random() as usize % 24 };
            for _ in 0..flips {
                let at = random() as usize % if random() & 1 != 0 { 64 } else { data.len() };
                data[at] ^= random() as u8;
            }
            t.supply(buffer, &data);
        }
        if round % 2 == 0 {
            for word in [2, 3, 4] {
                t.put(word, random() & (0x8000_0000 | 0xffff));
            }
            t.put(0, t.get(0) & !(0xff << 12) | (random() & 0xff) << 12);
            t.put(1, t.get(1) & !(0x3f << 14) | (random() & 0x3f) << 14);
        }
        for _ in 0..40 {
            t.pass();
        }
    }
}
