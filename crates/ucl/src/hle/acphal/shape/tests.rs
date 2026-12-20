#![cfg(feature = "t-core-host")]

use super::*;

#[test]
fn graph_requires_matching_intermediate_buffers_and_dma_channels() {
    let clear = 0x802001 | 3 << 33;
    let decode = 2 | 9 << 13 | 3 << 25 | 3 << 38;
    let dma = 0x10 | 3 << 14 | 5 << 27;
    let voice = Chain::parse(&[clear, decode, dma]).unwrap();
    assert_eq!((voice.channels, voice.slot, voice.dma[0]), (1, 9, 5));
    assert!(Chain::parse(&[clear, decode]).is_none());
    assert!(Chain::parse(&[clear, decode, dma ^ (1 << 14)]).is_none());
    assert!(Chain::parse(&[clear, decode, dma | (1 << 39)]).is_none());
}

#[test]
fn dma_rejects_an_unowned_region_or_a_span_crossing_allocations() {
    let mut apu = Apu { regions: Vec::new(), next: 0x1000_0000 };
    let borrowed = apu.address(0x410000, 2048, false).unwrap();
    let owned = apu.allocate(0x420000, 2048, 512).unwrap();
    let tables = ShapeTables { arrays: [0; 5], generation: 0 };
    let mem = Memory { apu: &apu, tables: &tables };
    assert!(mem.pool(borrowed, 512, 2048).is_none());
    assert!(mem.pool(owned, 512, 2048).is_some());
    assert!(mem.pool(owned + 1, 512, 512).is_none());
    assert!(mem.pool(owned + 512, 512, 2048).is_none());
    assert!(mem.pool(owned, 2048, 2048).is_none());
}

#[test]
fn stereo_graph_publishes_four_frames_then_waits_for_the_consumer() {
    let mut apu = Apu { regions: Vec::new(), next: 0x1000_0000 };
    let mut src = [0u32; 16];
    let mut dma = [0u32; 32];
    let mut xma = [0u32; 16];
    let arrays = [src.as_mut_ptr() as usize, 0, 0, dma.as_mut_ptr() as usize, xma.as_mut_ptr() as usize];
    apu.allocate(arrays[0], 64, 256).unwrap();
    apu.allocate(arrays[3], 128, 256).unwrap();
    apu.allocate(arrays[4], 64, 256).unwrap();
    let mut packets = [u32::MAX; 2048]; // Padding packets
    let mut rings = [0f32; 1024];
    let mut graph: [u64; 5] = [0x802001, 0x802001 | 1 << 33, 2 | 1 << 38, 0x10, 0x10 | 1 << 14 | 1 << 27];
    let input = apu.allocate(packets.as_mut_ptr() as usize, 8192, 2048).unwrap();
    let output = apu.allocate(rings.as_mut_ptr() as usize, 4096, 512).unwrap();
    let list = apu.allocate(graph.as_mut_ptr() as usize, 40, 4).unwrap();
    src[1] = 0x440000;
    src[4] = UNITY as u32;
    xma[..7].copy_from_slice(&[0x07f00002, 0xbb400002, 32, 0, 0, input, input + 4096]);
    dma[..8].copy_from_slice(&[0, 0, output, 0x103, 0, 0, output + 2048, 0x103]);
    let mut tables = ShapeTables { arrays, generation: 0 };
    let mem = Memory { apu: &apu, tables: &tables };
    let mut engine = Engine::default();
    let cfg = StreamConfig::from_xma2_wfx(2, 48000, &[]).unwrap();
    let pcm = [0.25, -0.5].repeat(512).into();
    engine.voices.insert(0, Voice { decoder: Decoder::new(cfg).unwrap(), input: [input, input + 4096], first_bit: 32, packet: 0, pcm, phase: 0 });
    for state in [0x100, 0x200, 0x300, FULL] {
        engine.command(&mem, 1, [5, list]).unwrap();
        assert_eq!([dma[1], dma[5]], [state, state]);
    }
    assert!(engine.command(&mem, 1, [5, list]).is_none(), "full rings cannot consume another frame");
    assert_eq!(rings[..512], [0.25; 512]);
    assert_eq!(rings[512..], [-0.5; 512]);
    for index in 0..2 {
        engine.command(&mem, 0x10, [index, 4]).unwrap();
    }
    assert_eq!([dma[1], dma[5]], [0, 0]);

    // The title can replace its contexts without disconnecting the HAL or resetting
    // the voice. Reuse every address and keep a full frame queued in the old slot.
    engine.voices.get_mut(&0).unwrap().pcm.extend([0.75; 256]);
    let released = tables.replace([0; 5]);
    tables.replace(released);
    let mem = Memory { apu: &apu, tables: &tables };
    engine.command(&mem, 1, [5, list]).unwrap();
    assert_eq!(rings[..128], [0.0; 128], "old left channel leaked into the new context");
    assert_eq!(rings[512..640], [0.0; 128], "old right channel leaked into the new context");
    assert_eq!(xma[0] & (VALID_A | VALID_B), 0);
    engine.command(&mem, 0x13, [0, 1]).unwrap();
    assert_eq!(xma[0] & (VALID_A | VALID_B), VALID_B);
    engine.command(&mem, 7, [0, 0]).unwrap();
    assert!(engine.voices.is_empty());
}
