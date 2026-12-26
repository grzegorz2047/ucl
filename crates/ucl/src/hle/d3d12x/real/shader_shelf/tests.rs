#![cfg(feature = "t-d3d12x-real")]
use super::*;

fn shelf(name: &str) -> (&'static Shelf, std::path::PathBuf) {
    let path = std::env::temp_dir().join(format!("ucl-shelf-{}-{name}.tmp", std::process::id()));
    (Box::leak(Box::new(Shelf::create(&path).unwrap())), path)
}

fn shader(n: usize, len: usize) -> Vec<u8> {
    (0..len).map(|i| (i.wrapping_mul(n * 2 + 7) >> 3) as u8 ^ n as u8).collect()
}

#[test]
fn shaders_come_back_from_the_tail_and_from_the_file_and_are_written_once() {
    let (s, _) = shelf("bytes");
    // (one larger than a piece, and enough others to fill several)
    let all: Vec<Vec<u8>> = (0..90).map(|n| shader(n, if n == 40 { CHUNK * 2 + 5 } else { 40_001 + n })).collect();
    let refs: Vec<ShelfRef> = all.iter().map(|b| s.put(b).unwrap()).collect();
    assert!(s.pages.lock().unwrap().tail_at > CHUNK as u64);
    for (b, r) in all.iter().zip(&refs) {
        assert_eq!(s.get(r).unwrap().as_ref(), &b[..]);
        assert_eq!(s.put(b), Some(*r));
    }
    assert_eq!(s.kept.load(Ordering::Relaxed), 90);
    assert_eq!(s.put(&[]), None);
}

#[test]
fn changed_bytes_are_refused() {
    let (s, _) = shelf("changed");
    let b = shader(3, CHUNK);
    let r = s.put(&b).unwrap();
    s.put(&shader(4, CHUNK)).unwrap(); // sends the first to the file
    assert!(s.get(&r).is_some());
    write_all_at(&s.file, &[!b[100]], r.at + 100).unwrap();
    assert!(s.get(&r).is_none());
}

#[test]
fn the_file_goes_with_its_owner_and_has_one() {
    let path = std::env::temp_dir().join(format!("ucl-shelf-{}-owner.tmp", std::process::id()));
    let s = Shelf::create(&path).unwrap();
    assert!(Shelf::create(&path).is_err());
    drop(s);
    assert!(!path.exists());
}

#[test]
fn a_compute_description_is_whole_again_and_does_not_keep_its_shader() {
    let (s, _) = shelf("compute");
    let code = shader(11, 5000);
    let mut d = D3D12_COMPUTE_PIPELINE_STATE_DESC::default();
    d.NodeMask = 1;
    d.CS = bytecode(&code);
    let owned = unsafe { own_compute((&d as *const D3D12_COMPUTE_PIPELINE_STATE_DESC).cast()) }.unwrap();
    let blob = Arc::downgrade(&owned.shader_blobs()[0]);
    let key = owned.shaders_key();
    let kept = KeptDesc::new(owned, Some(s));
    assert!(blob.upgrade().is_none(), "the heap copy goes");
    assert!(kept.only_shader().is_some());
    let whole = kept.whole().unwrap();
    assert!(Arc::ptr_eq(&whole, &kept.whole().unwrap()), "one copy while it is used");
    let OwnedDesc::Compute(back, ..) = &*whole else { panic!() };
    assert_eq!(back.NodeMask, 1);
    assert_eq!(unsafe { shader_bytes(&back.CS) }.unwrap(), &code[..]);
    assert_eq!(whole.shaders_key(), key);
}

#[test]
fn a_graphics_description_gets_each_stage_and_its_layout_back() {
    let (s, _) = shelf("graphics");
    let (vs, ps, gs) = (shader(21, 900), shader(22, 1700), shader(23, 300));
    let elems = [D3D12_INPUT_ELEMENT_DESC { SemanticName: PCSTR(c"POSITION".as_ptr().cast()), InputSlot: 3, ..Default::default() }];
    let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    (d.VS, d.PS, d.GS) = (bytecode(&vs), bytecode(&ps), bytecode(&gs));
    d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elems.as_ptr(), NumElements: 1 };
    let kept = KeptDesc::new(unsafe { own_graphics((&d as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC).cast()) }.unwrap(), Some(s));
    let whole = kept.whole().unwrap();
    drop(kept); // the copy owns all it points to
    let OwnedDesc::Graphics(back, _, layout, _) = &*whole else { panic!() };
    unsafe {
        assert_eq!(shader_bytes(&back.VS).unwrap(), &vs[..]);
        assert_eq!(shader_bytes(&back.PS).unwrap(), &ps[..]);
        assert_eq!(shader_bytes(&back.GS).unwrap(), &gs[..]);
        assert!(shader_bytes(&back.HS).is_none() && shader_bytes(&back.DS).is_none());
    }
    assert_eq!(back.InputLayout.pInputElementDescs, layout.as_ptr());
    assert_eq!(layout[0].InputSlot, 3);
}

#[test]
fn a_stream_gets_its_shaders_back_whatever_their_order() {
    let (s, _) = shelf("stream");
    let (vs, ps) = (shader(31, 640), shader(32, 2048));
    // (PS before VS, then an empty GS)
    let mut words: Vec<u64> = Vec::new();
    for (ty, b) in [(2u64, &ps[..]), (1, &vs[..]), (5, &[][..])] {
        words.extend([ty, if b.is_empty() { 0 } else { b.as_ptr() as u64 }, b.len() as u64]);
    }
    let d = [words.len() * 8, words.as_ptr() as usize];
    let owned = unsafe { own_stream(d.as_ptr().cast()) }.unwrap();
    let key = owned.shaders_key();
    let kept = KeptDesc::new(owned, Some(s));
    assert!(matches!(kept, KeptDesc::Shelved { .. }));
    let whole = kept.whole().unwrap();
    drop(kept);
    assert_eq!(whole.shaders_key(), key);
    let OwnedDesc::Stream([len, base], buf, ..) = &*whole else { panic!() };
    assert_eq!((*len, *base), (buf.len(), buf.as_ptr() as usize));
    let word = |i: usize| u64::from_le_bytes(buf[i * 8..i * 8 + 8].try_into().unwrap()) as usize;
    let bytes = |i: usize| unsafe { std::slice::from_raw_parts(word(i) as *const u8, word(i + 1)) };
    assert_eq!(bytes(1), &ps[..]);
    assert_eq!(bytes(4), &vs[..]);
    assert_eq!((word(7), word(8)), (0, 0));
}
