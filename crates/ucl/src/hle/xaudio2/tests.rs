#![cfg(feature = "t-core-host")]
use super::*;

fn xma2(channels: u16, rate: u32, samples: u32, bpb: u32, blocks: u16) -> Xma2WaveFormatEx {
    Xma2WaveFormatEx {
        wfx: WaveFormatEx { tag: WAVE_FORMAT_XMA2, channels, rate, avg_bytes: 0, block_align: 1, bits: 16, cb_size: 34 },
        samples_encoded: samples,
        bytes_per_block: bpb,
        block_count: blocks,
        ..Default::default()
    }
}

fn buffer(bytes: u32, pb: u32, pl: u32, lb: u32, ll: u32, lc: u32) -> XAudio2Buffer {
    XAudio2Buffer {
        flags: 0x40,
        audio_bytes: bytes,
        audio_data: 0x1000 as *const u8,
        play_begin: pb,
        play_length: pl,
        loop_begin: lb,
        loop_length: ll,
        loop_count: lc,
        context: 0x1234 as *mut c_void,
    }
}

#[test]
fn xma2_format_to_pcm16() {
    let f = xma2(2, 44_100, 441_000, 0x8000, 4);
    let i = unsafe { xma_info(&f as *const Xma2WaveFormatEx as *const WaveFormatEx) };
    assert_eq!(
        i,
        XmaInfo {
            channels: 2,
            rate: 44_100,
            avg_bytes: 0,
            block_align: 1,
            samples_encoded: 441_000,
            bytes_per_block: 0x8000,
            block_count: 4,
            is_opus: false,
        }
    );
    let p = pcm16_for(&i);
    assert_eq!((p.tag, p.channels, p.rate, p.block_align, p.bits, p.avg_bytes), (1, 2, 44_100, 4, 16, 176_400));
    // plain XMA (or a short cbSize): no XMA2 fields are read
    let mut w = f.wfx;
    w.cb_size = 0;
    assert_eq!(unsafe { xma_info(&w) }.samples_encoded, 0);
    assert!(is_xma(0x166) && is_xma(0x165) && !is_xma(1));
}

#[test]
fn pcm16_keeps_up_to_64_channels() {
    // XMA2 decodes up to 16 channels; Windows XAudio2 takes plain PCM16 voices of up to
    // XAUDIO2_MAX_AUDIO_CHANNELS (64).
    let p = pcm16_for_rate(10, 48_000);
    assert_eq!((p.channels, p.block_align, p.avg_bytes), (10, 20, 960_000));
    assert_eq!((pcm16_for_rate(16, 48_000).channels, pcm16_for_rate(16, 48_000).block_align), (16, 32));
    assert_eq!({ pcm16_for_rate(65, 48_000).channels }, 64);
    assert_eq!({ pcm16_for_rate(0, 48_000).channels }, 1);
}

#[test]
fn xma_voice_keeps_the_decoders_ten_channels() {
    unsafe {
        let mut eng: *mut c_void = std::ptr::null_mut();
        assert_eq!(XAudio2Create(&mut eng, 0, 1), S_OK);
        let vt_eng = vtable(eng);
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vt_eng.add(2).read());
        let create_master: CreateMasteringVoiceFn = std::mem::transmute(vt_eng.add(ENGINE_CREATE_MASTERING_VOICE).read());
        let mut master: *mut c_void = std::ptr::null_mut();
        if create_master(eng, &mut master, 0, 0, 0, std::ptr::null(), std::ptr::null(), AUDIO_CATEGORY_GAME_EFFECTS) < 0 {
            release(eng);
            eprintln!("skipping: no audio device");
            return;
        }
        let create_src: CreateSourceVoiceFn = std::mem::transmute(vt_eng.add(ENGINE_CREATE_SOURCE_VOICE).read());
        let mut xma_fmt = xma2(10, 48_000, 6080, 2048, 1);
        xma_fmt.num_streams = 5;
        let mut voice: *mut c_void = std::ptr::null_mut();
        let fmt = &xma_fmt as *const Xma2WaveFormatEx as *const WaveFormatEx;
        assert_eq!(create_src(eng, &mut voice, fmt, 0, 2.0, std::ptr::null_mut(), std::ptr::null(), std::ptr::null()), S_OK);
        let vt_v = vtable(voice);

        // IXAudio2Voice::GetVoiceDetails (slot 0): InputChannels is the PCM16 voice's channel count
        let details: unsafe extern "system" fn(*mut c_void, *mut [u32; 4]) = std::mem::transmute(vt_v.read());
        let mut d = [0u32; 4];
        details(voice, &mut d);
        assert_eq!(d[2], 10, "PCM16 voice channels of a 10-channel XMA2 voice");

        // a buffer that does not decode becomes silence in 10-channel frames
        let bad_pkt = vec![0x5Au8; xma2::PACKET_SIZE];
        let b = XAudio2Buffer {
            flags: XAUDIO2_END_OF_STREAM,
            audio_bytes: bad_pkt.len() as u32,
            audio_data: bad_pkt.as_ptr(),
            play_begin: 0,
            play_length: 480,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            context: std::ptr::null_mut(),
        };
        let submit: SubmitSourceBufferFn = std::mem::transmute(vt_v.add(VOICE_SUBMIT_SOURCE_BUFFER).read());
        let hr = submit(voice, &b, std::ptr::null());
        assert_eq!(hr, S_OK, "SubmitSourceBuffer(undecodable XMA2) → {:#x}", hr as u32);

        let destroy: DestroyVoiceFn = std::mem::transmute(vt_v.add(VOICE_DESTROY).read());
        destroy(voice);
        let destroy_master: DestroyVoiceFn = std::mem::transmute(vtable(master).add(VOICE_DESTROY).read());
        destroy_master(master);
        release(eng);
    }
}

#[test]
fn opus_format_detection_and_region_clamping() {
    // Plain WAVE_FORMAT_OPUS (0x704F) with OpusHead extra data
    let head = opus::build_opus_head(2, 48_000, 312, 0);
    let mut raw = Vec::with_capacity(18 + head.len());
    let wfx = WaveFormatEx { tag: WAVE_FORMAT_OPUS, channels: 2, rate: 48_000, avg_bytes: 16_000, block_align: 2048, bits: 0, cb_size: head.len() as u16 };
    raw.extend_from_slice(unsafe { std::slice::from_raw_parts(&wfx as *const _ as *const u8, 18) });
    raw.extend_from_slice(&head);
    let of = unsafe { opus_format(raw.as_ptr() as *const WaveFormatEx) }.unwrap();
    assert_eq!((of.channels, of.rate, of.block_align, of.extra), (2, 48_000, 2048, head.as_slice()));

    // WAVE_FORMAT_EXTENSIBLE with MFAudioFormat_Opus subformat
    let ext = WaveFormatExtensible {
        wfx: WaveFormatEx { tag: WAVE_FORMAT_EXTENSIBLE, channels: 6, rate: 48_000, avg_bytes: 0, block_align: 0, bits: 0, cb_size: 22 },
        samples: 0,
        channel_mask: 0x3F,
        sub_format: SUBFORMAT_OPUS,
    };
    let of2 = unsafe { opus_format(&ext as *const _ as *const WaveFormatEx) }.unwrap();
    assert_eq!((of2.channels, of2.rate, of2.extra.len()), (6, 48_000, 0));

    // Region clamping
    let mut b = buffer(100, 200, 5000, 100, 4000, 1);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.play_begin }, { b.play_length }, { b.loop_begin }, { b.loop_length }), (200, 760, 100, 860));
    let mut b2 = buffer(100, 1000, 100, 1000, 100, 1);
    clamp_regions(&mut b2, 960);
    assert_eq!(({ b2.play_begin }, { b2.play_length }, { b2.loop_count }), (0, 0, 0));
}

#[test]
fn silence_has_the_length_of_the_xma_buffer() {
    let i = XmaInfo { channels: 2, rate: 48_000, avg_bytes: 0, samples_encoded: 480_000, bytes_per_block: 0x10000, block_count: 2, ..Default::default() };
    let z = 0x5000 as *const u8;
    // explicit play region: PlayBegin + PlayLength frames
    let b = silent_buffer(&i, &buffer(4096, 128, 4800, 0, 0, 0), z, 1 << 20);
    assert_eq!({ b.audio_bytes }, (128 + 4800) * 4);
    assert_eq!(({ b.play_begin }, { b.play_length }, { b.flags }, b.audio_data), (128, 4800, 0x40, z));
    assert_eq!({ b.context } as usize, 0x1234);
    // whole buffer: in proportion to SamplesEncoded (1/32 of the stream here)
    let b = silent_buffer(&i, &buffer(0x1000, 0, 0, 0, 0, 0), z, 1 << 20);
    assert_eq!({ b.audio_bytes } / 4, 480_000 / 32);
    // the loop region must fit
    let b = silent_buffer(&i, &buffer(0x1000, 0, 100, 0, 9000, 255), z, 1 << 20);
    assert_eq!({ b.audio_bytes } / 4, 9000);
    // too long for the silence buffer → clamped, regions reset
    let b = silent_buffer(&i, &buffer(0x1000, 1000, 1_000_000, 0, 0, 0), z, 4000);
    assert_eq!(({ b.audio_bytes }, { b.play_begin }, { b.play_length }), (4000, 0, 0));
    // no XMA2 metadata: rough ratio, never empty
    let j = XmaInfo { channels: 1, rate: 48_000, ..Default::default() };
    assert_eq!(estimate_frames(&j, 2048), 8192);
    assert_eq!(estimate_frames(&j, 0), 128);
    // other compressed formats: from the average byte rate (Opus at 64 kbit/s: 8000 B/s)
    let o = XmaInfo { channels: 1, rate: 48_000, avg_bytes: 8000, ..Default::default() };
    assert_eq!(estimate_frames(&o, 8000), 48_000);
    assert!(is_plain_pcm(1) && is_plain_pcm(3) && is_plain_pcm(0xFFFE) && !is_plain_pcm(0x704F));
}

#[test]
fn engine_from_the_system_dll() {
    // the genuine Windows engine is created and patched; console flags are dropped
    unsafe {
        let mut eng: *mut c_void = std::ptr::null_mut();
        let hr = XAudio2Create(&mut eng, 0x1 | 0x8000, 0xff);
        assert_eq!(hr, S_OK, "{:#x}", hr as u32);
        assert!(!eng.is_null());
        let vt = vtable(eng);
        assert_eq!(vt.add(ENGINE_CREATE_SOURCE_VOICE).read(), create_source_voice as usize);
        assert!(original(eng, ENGINE_CREATE_SOURCE_VOICE).is_some());
        // a second engine shares the vtable: no double patch, originals kept
        let mut eng2: *mut c_void = std::ptr::null_mut();
        assert_eq!(XAudio2CreateWithVersionInfo(&mut eng2, 0, 1, 0), S_OK);
        assert_eq!(ORIGINALS.lock().unwrap().iter().filter(|o| o.1 == ENGINE_CREATE_SOURCE_VOICE).count(), 1);
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vtable(eng2).add(2).read());
        release(eng2);
        release(eng);
        assert!(stats().dropped_flags.iter().any(|f| f == "XAudio2Create:0x1"));
    }
}

#[test]
fn opus_source_voice_decodes_and_manages_lifetime() {
    if !opus::is_available() {
        eprintln!("skipping: MSOpusDecoder.dll not available");
        return;
    }
    use std::sync::atomic::AtomicUsize;

    static ENDED: AtomicUsize = AtomicUsize::new(0);
    static STARTED: AtomicUsize = AtomicUsize::new(0);
    static STREAM_END: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn on_pass_start(_: *mut c_void, _: u32) {}
    unsafe extern "system" fn on_nothing(_: *mut c_void) {}
    unsafe extern "system" fn on_stream_end(_: *mut c_void) {
        STREAM_END.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "system" fn on_buf_start(_: *mut c_void, ctx: *mut c_void) {
        STARTED.fetch_add(ctx as usize, Ordering::SeqCst);
    }
    unsafe extern "system" fn on_buf_end(_: *mut c_void, ctx: *mut c_void) {
        ENDED.fetch_add(ctx as usize, Ordering::SeqCst);
    }
    unsafe extern "system" fn on_loop(_: *mut c_void, _: *mut c_void) {}
    unsafe extern "system" fn on_err(_: *mut c_void, _: *mut c_void, _: HRESULT) {}

    static TEST_VTBL: VoiceCallbackVtbl = VoiceCallbackVtbl {
        pass_start: on_pass_start,
        pass_end: on_nothing,
        stream_end: on_stream_end,
        buffer_start: on_buf_start,
        buffer_end: on_buf_end,
        loop_end: on_loop,
        voice_error: on_err,
    };
    #[repr(C)]
    struct TestCb {
        vtbl: &'static VoiceCallbackVtbl,
    }
    static TEST_CB: TestCb = TestCb { vtbl: &TEST_VTBL };

    unsafe {
        let mut eng: *mut c_void = std::ptr::null_mut();
        assert_eq!(XAudio2Create(&mut eng, 0, 1), S_OK);
        let vt_eng = vtable(eng);
        let create_master: CreateMasteringVoiceFn = std::mem::transmute(vt_eng.add(ENGINE_CREATE_MASTERING_VOICE).read());
        let mut master: *mut c_void = std::ptr::null_mut();
        if create_master(eng, &mut master, 0, 0, 0, std::ptr::null(), std::ptr::null(), AUDIO_CATEGORY_GAME_EFFECTS) < 0 {
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vt_eng.add(2).read());
            release(eng);
            eprintln!("skipping: no audio device");
            return;
        }

        let create_src: CreateSourceVoiceFn = std::mem::transmute(vt_eng.add(ENGINE_CREATE_SOURCE_VOICE).read());
        let opus_wfx = WaveFormatEx { tag: WAVE_FORMAT_OPUS, channels: 1, rate: 48_000, avg_bytes: 4000, block_align: 2048, bits: 0, cb_size: 0 };
        let mut voice: *mut c_void = std::ptr::null_mut();
        let hr = create_src(eng, &mut voice, &opus_wfx, 0, 2.0, &TEST_CB as *const _ as *mut c_void, std::ptr::null(), std::ptr::null());
        assert_eq!(hr, S_OK, "CreateSourceVoice(Opus) → {:#x}", hr as u32);
        assert!(!voice.is_null());

        // Pack 2 packets into a 2048 B AWC block + 1 raw packet
        let mut block = vec![0u8; 2048];
        let mut pos = 0;
        for &pkt in &opus::tests::MONO_HYBRID_20MS[..2] {
            block[pos..pos + 2].copy_from_slice(&(pkt.len() as u16).to_le_bytes());
            block[pos + 2..pos + 2 + pkt.len()].copy_from_slice(pkt);
            pos += 2 + pkt.len();
        }

        let vt_v = vtable(voice);
        let submit: SubmitSourceBufferFn = std::mem::transmute(vt_v.add(VOICE_SUBMIT_SOURCE_BUFFER).read());
        let get_st: GetStateFn = std::mem::transmute(vt_v.add(VOICE_GET_STATE).read());
        let start: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT = std::mem::transmute(vt_v.add(19).read());
        let flush: FlushSourceBuffersFn = std::mem::transmute(vt_v.add(VOICE_FLUSH_SOURCE_BUFFERS).read());
        let destroy: DestroyVoiceFn = std::mem::transmute(vt_v.add(VOICE_DESTROY).read());

        const CTX1: usize = 0x1001;
        const CTX2: usize = 0x2002;
        let b1 = XAudio2Buffer {
            flags: 0,
            audio_bytes: block.len() as u32,
            audio_data: block.as_ptr(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            context: CTX1 as *mut c_void,
        };
        let raw = opus::tests::MONO_HYBRID_20MS[2];
        let b2 = XAudio2Buffer {
            flags: XAUDIO2_END_OF_STREAM,
            audio_bytes: raw.len() as u32,
            audio_data: raw.as_ptr(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            context: CTX2 as *mut c_void,
        };

        let before_decoded = stats().opus_buffers_decoded;
        assert_eq!(submit(voice, &b1, std::ptr::null()), S_OK);
        assert_eq!(submit(voice, &b2, std::ptr::null()), S_OK);
        assert_eq!(stats().opus_buffers_decoded, before_decoded + 2);

        // GetState must return the title's original CTX1, not our internal token!
        let mut st = XAudio2VoiceState { current_buffer_context: std::ptr::null_mut(), buffers_queued: 0, samples_played: 0 };
        get_st(voice, &mut st, 0);
        assert_eq!({ st.buffers_queued }, 2);
        assert_eq!({ st.current_buffer_context } as usize, CTX1);

        // Mute voice so the test runs silently on developer machines, then play to completion
        let set_vol: unsafe extern "system" fn(*mut c_void, f32, u32) -> HRESULT = std::mem::transmute(vt_v.add(12).read());
        let _ = set_vol(voice, 0.0, 0);
        assert_eq!(start(voice, 0, 0), S_OK);

        let t0 = std::time::Instant::now();
        while (ENDED.load(Ordering::SeqCst) != CTX1 + CTX2 || STREAM_END.load(Ordering::SeqCst) == 0)
            && t0.elapsed() < std::time::Duration::from_secs(3)
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(STARTED.load(Ordering::SeqCst), CTX1 + CTX2);
        assert_eq!(ENDED.load(Ordering::SeqCst), CTX1 + CTX2);
        assert!(STREAM_END.load(Ordering::SeqCst) >= 1);

        // All decoded buffers must have been freed on OnBufferEnd!
        let remaining = DECODED_VOICES
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|m| m.get(&(voice as usize)).map(|h| h.state.live_buffers.lock().unwrap().len()))
            .unwrap_or(999);
        assert_eq!(remaining, 0, "decoded PCM buffers leaked after OnBufferEnd");

        // Test FlushSourceBuffers while stopped + DestroyVoice cleanup
        let stop: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT = std::mem::transmute(vt_v.add(20).read());
        let _ = stop(voice, 0, 0);
        assert_eq!(submit(voice, &b2, std::ptr::null()), S_OK);
        assert_eq!(flush(voice), S_OK);

        destroy(voice);
        destroy(master);
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vt_eng.add(2).read());
        release(eng);
    }
}

#[test]
fn xma2_source_voice_decodes_and_manages_lifetime() {
    use std::sync::atomic::AtomicUsize;

    static ENDED: AtomicUsize = AtomicUsize::new(0);
    static STARTED: AtomicUsize = AtomicUsize::new(0);
    static STREAM_END: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn on_pass_start(_: *mut c_void, _: u32) {}
    unsafe extern "system" fn on_nothing(_: *mut c_void) {}
    unsafe extern "system" fn on_stream_end(_: *mut c_void) {
        STREAM_END.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "system" fn on_buf_start(_: *mut c_void, ctx: *mut c_void) {
        STARTED.fetch_add(ctx as usize, Ordering::SeqCst);
    }
    unsafe extern "system" fn on_buf_end(_: *mut c_void, ctx: *mut c_void) {
        ENDED.fetch_add(ctx as usize, Ordering::SeqCst);
    }
    unsafe extern "system" fn on_loop(_: *mut c_void, _: *mut c_void) {}
    unsafe extern "system" fn on_err(_: *mut c_void, _: *mut c_void, _: HRESULT) {}

    static TEST_VTBL: VoiceCallbackVtbl = VoiceCallbackVtbl {
        pass_start: on_pass_start,
        pass_end: on_nothing,
        stream_end: on_stream_end,
        buffer_start: on_buf_start,
        buffer_end: on_buf_end,
        loop_end: on_loop,
        voice_error: on_err,
    };
    #[repr(C)]
    struct TestCb {
        vtbl: &'static VoiceCallbackVtbl,
    }
    static TEST_CB: TestCb = TestCb { vtbl: &TEST_VTBL };

    unsafe {
        let mut eng: *mut c_void = std::ptr::null_mut();
        assert_eq!(XAudio2Create(&mut eng, 0, 1), S_OK);
        let vt_eng = vtable(eng);
        let create_master: CreateMasteringVoiceFn = std::mem::transmute(vt_eng.add(ENGINE_CREATE_MASTERING_VOICE).read());
        let mut master: *mut c_void = std::ptr::null_mut();
        if create_master(eng, &mut master, 0, 0, 0, std::ptr::null(), std::ptr::null(), AUDIO_CATEGORY_GAME_EFFECTS) < 0 {
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vt_eng.add(2).read());
            release(eng);
            eprintln!("skipping: no audio device");
            return;
        }

        let create_src: CreateSourceVoiceFn = std::mem::transmute(vt_eng.add(ENGINE_CREATE_SOURCE_VOICE).read());
        let mut xma_fmt = xma2(1, 48_000, 6080, 2048, 1);
        xma_fmt.num_streams = 1;
        let mut voice: *mut c_void = std::ptr::null_mut();
        let hr = create_src(
            eng,
            &mut voice,
            &xma_fmt as *const Xma2WaveFormatEx as *const WaveFormatEx,
            0,
            2.0,
            &TEST_CB as *const _ as *mut c_void,
            std::ptr::null(),
            std::ptr::null(),
        );
        assert_eq!(hr, S_OK, "CreateSourceVoice(XMA2) → {:#x}", hr as u32);
        assert!(!voice.is_null());

        let pkt = xma2::tests::pad_packet(xma2::tests::MONO_48K_PREFIX);
        let bad_pkt = vec![0x5Au8; xma2::PACKET_SIZE];

        let vt_v = vtable(voice);
        let submit: SubmitSourceBufferFn = std::mem::transmute(vt_v.add(VOICE_SUBMIT_SOURCE_BUFFER).read());
        let get_st: GetStateFn = std::mem::transmute(vt_v.add(VOICE_GET_STATE).read());
        let start: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT = std::mem::transmute(vt_v.add(19).read());
        let stop: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT = std::mem::transmute(vt_v.add(20).read());
        let flush: FlushSourceBuffersFn = std::mem::transmute(vt_v.add(VOICE_FLUSH_SOURCE_BUFFERS).read());
        let destroy: DestroyVoiceFn = std::mem::transmute(vt_v.add(VOICE_DESTROY).read());

        const CTX_VALID: usize = 0x3003;
        const CTX_BAD: usize = 0x4004;
        let b_valid = XAudio2Buffer {
            flags: XAUDIO2_END_OF_STREAM,
            audio_bytes: pkt.len() as u32,
            audio_data: pkt.as_ptr(),
            play_begin: 0,
            play_length: 2400, // 50 ms slice of the 6080 decoded samples
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            context: CTX_VALID as *mut c_void,
        };
        // Corrupt buffer must gracefully fall back to silence and increment xma_decode_errors.
        let b_bad = XAudio2Buffer {
            flags: XAUDIO2_END_OF_STREAM,
            audio_bytes: bad_pkt.len() as u32,
            audio_data: bad_pkt.as_ptr(),
            play_begin: 0,
            play_length: 480,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            context: CTX_BAD as *mut c_void,
        };

        let before_decoded = stats().xma_buffers_decoded;
        let before_errors = stats().xma_decode_errors;
        assert_eq!(submit(voice, &b_valid, std::ptr::null()), S_OK);
        assert_eq!(submit(voice, &b_bad, std::ptr::null()), S_OK);
        assert_eq!(stats().xma_buffers_decoded, before_decoded + 1);
        assert_eq!(stats().xma_decode_errors, before_errors + 1);

        let mut st = XAudio2VoiceState { current_buffer_context: std::ptr::null_mut(), buffers_queued: 0, samples_played: 0 };
        get_st(voice, &mut st, 0);
        assert_eq!({ st.buffers_queued }, 2);
        assert_eq!({ st.current_buffer_context } as usize, CTX_VALID);

        let set_vol: unsafe extern "system" fn(*mut c_void, f32, u32) -> HRESULT = std::mem::transmute(vt_v.add(12).read());
        let _ = set_vol(voice, 0.0, 0);
        assert_eq!(start(voice, 0, 0), S_OK);

        let t0 = std::time::Instant::now();
        while (ENDED.load(Ordering::SeqCst) != CTX_VALID + CTX_BAD || STREAM_END.load(Ordering::SeqCst) < 2)
            && t0.elapsed() < std::time::Duration::from_secs(3)
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(STARTED.load(Ordering::SeqCst), CTX_VALID + CTX_BAD);
        assert_eq!(ENDED.load(Ordering::SeqCst), CTX_VALID + CTX_BAD);
        assert!(STREAM_END.load(Ordering::SeqCst) >= 2);

        let remaining = DECODED_VOICES
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|m| m.get(&(voice as usize)).map(|h| h.state.live_buffers.lock().unwrap().len()))
            .unwrap_or(999);
        assert_eq!(remaining, 0, "decoded XMA2 PCM buffers leaked after OnBufferEnd");

        let _ = stop(voice, 0, 0);
        assert_eq!(submit(voice, &b_valid, std::ptr::null()), S_OK);
        assert_eq!(flush(voice), S_OK);

        destroy(voice);
        destroy(master);
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vt_eng.add(2).read());
        release(eng);
    }
}

#[test]
fn decoded_voice_reports_no_bytes_required_to_the_title() {
    static SEEN: AtomicUsize = AtomicUsize::new(usize::MAX);

    unsafe extern "system" fn on_pass_start(_: *mut c_void, bytes: u32) {
        SEEN.store(bytes as usize, Ordering::SeqCst);
    }
    unsafe extern "system" fn on_nothing(_: *mut c_void) {}
    unsafe extern "system" fn on_ctx(_: *mut c_void, _: *mut c_void) {}
    unsafe extern "system" fn on_err(_: *mut c_void, _: *mut c_void, _: HRESULT) {}

    static TEST_VTBL: VoiceCallbackVtbl = VoiceCallbackVtbl {
        pass_start: on_pass_start,
        pass_end: on_nothing,
        stream_end: on_nothing,
        buffer_start: on_ctx,
        buffer_end: on_ctx,
        loop_end: on_ctx,
        voice_error: on_err,
    };
    #[repr(C)]
    struct TestCb {
        vtbl: &'static VoiceCallbackVtbl,
    }
    static TEST_CB: TestCb = TestCb { vtbl: &TEST_VTBL };

    let f = xma2(2, 48_000, 0, 0x8000, 1);
    let fmt = &f as *const Xma2WaveFormatEx as *const WaveFormatEx;
    let (cfg, info) = unsafe { (xma_stream_config(fmt).unwrap().unwrap(), xma_info(fmt)) };
    let decoder = VoiceDecoder::Xma { decoder: xma2::Decoder::new(cfg).unwrap(), info };
    let state = Arc::new(DecodedVoiceState {
        decoder: Mutex::new(decoder),
        block_align: 1,
        channels: 2,
        rate: 48_000,
        avg_bytes: 0,
        title_cb: &TEST_CB as *const TestCb as usize,
        xma: true,
        live_buffers: Mutex::new(HashMap::new()),
    });
    let mut wrapped = DecodedCallback { vtbl: &DECODED_CALLBACK_VTBL, state };
    // The Windows PCM16 voice asks for 1920 bytes (10 ms of 48 kHz stereo).
    unsafe { (wrapped.vtbl.pass_start)(&mut wrapped as *mut DecodedCallback as *mut c_void, 1920) };
    assert_eq!(SEEN.load(Ordering::SeqCst), 0);
    // a voice that is not XMA (Opus) keeps the count
    let mut opus = DecodedCallback { vtbl: &DECODED_CALLBACK_VTBL, state: Arc::new(DecodedVoiceState { xma: false, ..Arc::try_unwrap(wrapped.state).ok().unwrap() }) };
    unsafe { (opus.vtbl.pass_start)(&mut opus as *mut DecodedCallback as *mut c_void, 1920) };
    assert_eq!(SEEN.load(Ordering::SeqCst), 1920);
}

#[test]
fn clamp_regions_enforces_play_end_and_loop_invariants() {
    // Loop extending past PlayBegin + PlayLength is clamped to play_end (300).
    let mut b = buffer(100, 100, 200, 50, 400, 1);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.play_begin }, { b.play_length }, { b.loop_begin }, { b.loop_length }, { b.loop_count }), (100, 200, 50, 250, 1));

    // Loop starting at or past play_end is disabled.
    let mut b = buffer(100, 100, 200, 350, 50, 1);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.loop_begin }, { b.loop_length }, { b.loop_count }), (0, 0, 0));

    // Loop ending at or before PlayBegin (including exact loop_end == play_begin) is disabled.
    let mut b = buffer(100, 200, 400, 50, 100, 1);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.loop_begin }, { b.loop_length }, { b.loop_count }), (0, 0, 0));
    let mut b = buffer(100, 200, 400, 50, 150, 1);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.loop_begin }, { b.loop_length }, { b.loop_count }), (0, 0, 0));

    // PlayBegin > 0 with PlayLength == 0 gets explicit PlayLength = total_frames - PlayBegin.
    let mut b = buffer(100, 100, 0, 0, 0, 0);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.play_begin }, { b.play_length }), (100, 860));

    // Non-zero LoopBegin with LoopLength == 0 gets explicit LoopLength = play_end - loop_begin.
    let mut b = buffer(100, 0, 0, 100, 0, 1);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.loop_begin }, { b.loop_length }, { b.loop_count }), (100, 860, 1));

    // LoopBegin == 0, LoopLength == 0 with restricted PlayLength gets explicit LoopLength = play_end.
    let mut b = buffer(100, 100, 200, 0, 0, 1);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.loop_begin }, { b.loop_length }, { b.loop_count }), (0, 300, 1));

    // LoopCount == 0 clears stale LoopBegin/LoopLength.
    let mut b = buffer(100, 0, 0, 100, 200, 0);
    clamp_regions(&mut b, 960);
    assert_eq!(({ b.loop_begin }, { b.loop_length }, { b.loop_count }), (0, 0, 0));

    // total_frames == u32::MAX with play_begin + play_length overflowing u32 does not panic or wrap.
    let mut b = buffer(100, 1, u32::MAX, 0, u32::MAX, 1);
    clamp_regions(&mut b, u32::MAX);
    assert_eq!(({ b.play_begin }, { b.play_length }, { b.loop_begin }, { b.loop_length }, { b.loop_count }), (1, u32::MAX - 1, 0, u32::MAX, 1));
}

#[test]
fn silent_buffer_clamps_regions_and_zero_max_bytes() {
    let i = XmaInfo { channels: 2, rate: 48_000, ..Default::default() };
    let z = 0x5000 as *const u8;

    // Loop longer than play_length keeps the buffer big enough, while clamping loop_length to play_end.
    let b = silent_buffer(&i, &buffer(0x1000, 0, 100, 0, 9000, 255), z, 1 << 20);
    assert_eq!({ b.audio_bytes } / 4, 9000);
    assert_eq!(({ b.play_begin }, { b.play_length }, { b.loop_begin }, { b.loop_length }, { b.loop_count }), (0, 100, 0, 100, 255));

    // Non-zero LoopBegin with LoopLength == 0 allocates at least LoopBegin + 1 frames and sets explicit LoopLength.
    let b = silent_buffer(&i, &buffer(0x100, 0, 0, 5000, 0, 1), z, 1 << 20);
    assert!({ b.audio_bytes } / 4 >= 5001);
    assert_eq!({ b.loop_begin }, 5000);
    assert!({ b.loop_length } >= 1);
    assert_eq!({ b.loop_count }, 1);

    // Zero max_bytes clears loop_count as well as all regions.
    let b = silent_buffer(&i, &buffer(0x1000, 0, 100, 0, 100, 255), z, 0);
    assert_eq!(({ b.audio_bytes }, { b.play_begin }, { b.play_length }, { b.loop_begin }, { b.loop_length }, { b.loop_count }), (0, 0, 0, 0, 0, 0));

    // Truncated looping buffer with non-zero max_bytes loops the full silence buffer cleanly.
    let b = silent_buffer(&i, &buffer(0x1000, 1000, 1_000_000, 1000, 500_000, 255), z, 4000);
    assert_eq!(({ b.audio_bytes }, { b.play_begin }, { b.play_length }, { b.loop_begin }, { b.loop_length }, { b.loop_count }), (4000, 0, 0, 0, 0, 255));
}

#[test]
fn clamped_and_silenced_buffers_accepted_by_windows_xaudio2() {
    struct AudioGuard {
        eng: *mut c_void,
        master: *mut c_void,
        voice: *mut c_void,
    }
    impl Drop for AudioGuard {
        fn drop(&mut self) {
            unsafe {
                if !self.voice.is_null() {
                    let destroy: DestroyVoiceFn = std::mem::transmute(vtable(self.voice).add(VOICE_DESTROY).read());
                    destroy(self.voice);
                }
                if !self.master.is_null() {
                    let destroy: DestroyVoiceFn = std::mem::transmute(vtable(self.master).add(VOICE_DESTROY).read());
                    destroy(self.master);
                }
                if !self.eng.is_null() {
                    let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vtable(self.eng).add(2).read());
                    release(self.eng);
                }
            }
        }
    }

    // Buffers declared before the guard so the guard drops first (destroying voices before backing memory frees).
    let pcm = vec![0u8; 960 * 4];
    let sil = vec![0u8; 64 * 1024];

    unsafe {
        let mut guard = AudioGuard { eng: std::ptr::null_mut(), master: std::ptr::null_mut(), voice: std::ptr::null_mut() };
        assert_eq!(XAudio2Create(&mut guard.eng, 0, 1), S_OK);
        let vt_eng = vtable(guard.eng);
        let create_master: CreateMasteringVoiceFn = std::mem::transmute(vt_eng.add(ENGINE_CREATE_MASTERING_VOICE).read());
        if create_master(guard.eng, &mut guard.master, 0, 0, 0, std::ptr::null(), std::ptr::null(), AUDIO_CATEGORY_GAME_EFFECTS) < 0 {
            eprintln!("skipping: no audio device");
            return;
        }
        let create_src: CreateSourceVoiceFn = std::mem::transmute(vt_eng.add(ENGINE_CREATE_SOURCE_VOICE).read());
        let wfx = pcm16_for_rate(2, 48_000);
        assert_eq!(create_src(guard.eng, &mut guard.voice, &wfx, 0, 2.0, std::ptr::null_mut(), std::ptr::null(), std::ptr::null()), S_OK);
        let vt_v = vtable(guard.voice);
        let submit: SubmitSourceBufferFn = std::mem::transmute(vt_v.add(VOICE_SUBMIT_SOURCE_BUFFER).read());
        let flush: FlushSourceBuffersFn = std::mem::transmute(vt_v.add(VOICE_FLUSH_SOURCE_BUFFERS).read());

        let cases = [
            (100, 200, 50, 400, 1),  // loop_end > play_end
            (100, 200, 350, 50, 1),  // loop_begin >= play_end
            (200, 400, 50, 100, 1),  // loop_end <= play_begin
            (200, 400, 50, 150, 1),  // loop_end == play_begin
            (0, 0, 100, 0, 1),       // loop_begin > 0 with loop_length == 0
            (100, 200, 0, 0, 1),     // loop_length == 0 with restricted play_length
            (100, 0, 0, 0, 1),       // play_begin > 0, play_length == 0, whole-buffer loop
            (0, 0, 100, 200, 0),     // loop_count == 0 with stale loop fields
        ];
        for (pb, pl, lb, ll, lc) in cases {
            let mut b = XAudio2Buffer {
                flags: 0,
                audio_bytes: pcm.len() as u32,
                audio_data: pcm.as_ptr(),
                play_begin: pb,
                play_length: pl,
                loop_begin: lb,
                loop_length: ll,
                loop_count: lc,
                context: std::ptr::null_mut(),
            };
            clamp_regions(&mut b, 960);
            let hr = submit(guard.voice, &b, std::ptr::null());
            assert_eq!(hr, S_OK, "SubmitSourceBuffer failed ({hr:#x}) for case ({pb},{pl},{lb},{ll},{lc}) -> ({},{},{},{},{})", { b.play_begin }, { b.play_length }, { b.loop_begin }, { b.loop_length }, { b.loop_count });
            assert_eq!(flush(guard.voice), S_OK);
        }

        let info = XmaInfo { channels: 2, rate: 48_000, ..Default::default() };
        let sb1 = silent_buffer(&info, &buffer(0x1000, 0, 100, 0, 9000, 255), sil.as_ptr(), sil.len());
        assert_eq!(submit(guard.voice, &sb1, std::ptr::null()), S_OK);
        assert_eq!(flush(guard.voice), S_OK);
        let sb2 = silent_buffer(&info, &buffer(0x100, 0, 0, 5000, 0, 1), sil.as_ptr(), sil.len());
        assert_eq!(submit(guard.voice, &sb2, std::ptr::null()), S_OK);
        assert_eq!(flush(guard.voice), S_OK);
    }
}

#[test]
fn prepare_decoded_pcm_is_zero_copy_and_whole_frame_clamped() {
    let orig = buffer(16, 0, 10, 0, 0, 0);
    // Empty and < 1 full frame return None so caller falls back to shared silence.
    assert!(prepare_decoded_pcm(Vec::new(), 2, &orig).is_none());
    assert!(prepare_decoded_pcm(vec![0x1234i16], 2, &orig).is_none());

    // 5 samples for 2 channels -> 2 complete frames (4 samples, 8 bytes), zero copy.
    let samples = vec![0x1234i16, -1i16, 0x0055i16, 0x7FFFi16, 0x1111i16];
    let orig_ptr = samples.as_ptr();
    let (nb, out) = prepare_decoded_pcm(samples, 2, &orig).expect("2 whole frames");
    assert_eq!(out.as_ptr(), orig_ptr, "PCM Vec<i16> must not reallocate or copy");
    assert_eq!((out.len(), { nb.audio_bytes }, { nb.play_length }), (4, 8, 2));
    let bytes = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 2) };
    assert_eq!(&bytes[..4], &[0x34, 0x12, 0xFF, 0xFF]);
}

#[test]
fn fast_originals_serves_entries_lock_free_and_respects_overflow() {
    let fast = FastOriginals::new();
    let slow = Mutex::new(Vec::new());
    assert_eq!(fast.lookup(0x1000, 1), Ok(None));
    for i in 0..FAST_ORIG_CAP {
        let entry = (0x1000 + i * 8, i % 4, 0x9000 + i);
        slow.lock().unwrap().push(entry);
        fast.push(i, entry.0, entry.1, entry.2);
    }
    assert_eq!(fast.lookup(0x1000, 0), Ok(Some(0x9000)));
    assert_eq!(fast.lookup(0x1000 + (FAST_ORIG_CAP - 1) * 8, (FAST_ORIG_CAP - 1) % 4), Ok(Some(0x9000 + FAST_ORIG_CAP - 1)));
    assert_eq!(fast.lookup(0xDEAD, 0), Err(()));

    // The 33rd entry cannot be mirrored. Exercise the exact production helper and
    // verify it consults the isolated slow registry only after fast-table saturation.
    let overflow = (0xDEAD, 7, 0xBEEF);
    slow.lock().unwrap().push(overflow);
    assert_eq!(lookup_original(&fast, &slow, overflow.0, overflow.1), Some(overflow.2));
    assert_eq!(lookup_original(&fast, &slow, 0xBAD, 7), None);
}

#[test]
fn decode_fallback_uses_shared_or_bounded_owned_silence() {
    let info = XmaInfo { channels: 2, rate: 48_000, samples_encoded: 48_000, bytes_per_block: 0x1000, block_count: 1, ..Default::default() };
    let orig = buffer(0x1000, 0, 480, 0, 0, 0);
    let shared = 0x4000 as *const u8;
    let (nb, pcm) = prepare_fallback_silence(&info, &orig, shared).expect("shared silence");
    assert!(pcm.is_empty() && pcm.capacity() == 0);
    assert_eq!(({ nb.audio_data }, { nb.audio_bytes }), (shared, 480 * 4));

    let huge = buffer(0x1000, 0, u32::MAX, 0, 0, 0);
    let (nb, pcm) = prepare_fallback_silence(&info, &huge, std::ptr::null()).expect("owned silence");
    assert_eq!(nb.audio_bytes as usize, OWNED_SILENCE_BYTES);
    assert_eq!(pcm.len() * std::mem::size_of::<i16>(), OWNED_SILENCE_BYTES);
    assert_eq!({ nb.audio_data }, pcm.as_ptr() as *const u8);
    assert!(pcm.iter().all(|&sample| sample == 0));
}

#[test]
fn xaudio2_exports_include_era_create_object_entry() {
    let names: Vec<&str> = exports().into_iter().map(|(name, _)| name).collect();
    assert!(names.contains(&"XAudio2Create"));
    assert!(names.contains(&"XAudio2CreateWithVersionInfo"));
    assert!(names.contains(&"CreateXAudio2Object"));
}
