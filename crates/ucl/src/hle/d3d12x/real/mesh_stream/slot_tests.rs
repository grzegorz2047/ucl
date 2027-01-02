#![cfg(feature = "t-d3d12x-real")]
use super::{console_ms_in_as_slot, fallback_stream, mesh_shader_slots};
use crate::gpu::xbox::tests::{sample, fssm, CODE};

/// A stream subobject: its type, then the payload at 4 (align 4) or 8 (align 8).
fn sub(ty: u32, payload: &[u8]) -> Vec<u8> {
    let (_, palign) = super::super::super::null::subobject_payload(ty).unwrap();
    let poff = if palign == 8 { 8 } else { 4 };
    let mut b = vec![0u8; (poff + payload.len() + 7) & !7];
    b[..4].copy_from_slice(&ty.to_le_bytes());
    b[poff..poff + payload.len()].copy_from_slice(payload);
    b
}

fn bytecode(s: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&(s.as_ptr() as u64).to_le_bytes());
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b
}

/// The stream the retail title's AS-slot MS pipelines have: a console MS container in the
/// AS subobject, no MS subobject, a PS and the graphics state (`mesh_shader_slots` moves it).
fn as_slot_ms_stream(ms: &[u8], ps: &[u8]) -> Vec<u8> {
    let mut s = sub(0, &0u64.to_le_bytes()); // ROOT_SIGNATURE: null
    s.extend_from_slice(&sub(24, &bytecode(ms)));
    s.extend_from_slice(&sub(2, &bytecode(ps)));
    s.extend_from_slice(&sub(8, &vec![0u8; 328])); // BLEND
    s.extend_from_slice(&sub(9, &u32::MAX.to_le_bytes())); // SAMPLE_MASK
    s.extend_from_slice(&sub(10, &vec![0u8; 44])); // RASTERIZER
    s.extend_from_slice(&sub(11, &vec![0u8; 52])); // DEPTH_STENCIL
    s.extend_from_slice(&sub(15, &vec![0u8; 36])); // RENDER_TARGET_FORMATS
    s.extend_from_slice(&sub(17, &[1, 0, 0, 0, 0, 0, 0, 0])); // SAMPLE_DESC
    s
}

#[test]
fn quad_mask_owned_route_is_strict_only_for_specializations() {
    use super::{MeshPath::*, try_direct_for};
    for supported in [true, false] {
        assert_eq!(try_direct_for(Base, supported), Ok(supported));
        assert_eq!(try_direct_for(TwoPassMask, supported), Ok(false));
    }
    assert_eq!(try_direct_for(DirectMask, true), Ok(true));
    assert!(try_direct_for(DirectMask, false).is_err());
}

#[test]
fn quad_mask_owned_stream_survives_source_drop_and_names_exact_manifest_recipes() {
    use super::super::super::{gfx_records, pso_manifest};
    use gfx_records::MeshPath;

    let mut ids = std::collections::HashSet::new();
    for slot in [24, 25] {
        let (owned, set, shaders) = {
            let ms = sample(13, &[fssm(&CODE, &[(8, 13)])]);
            let ps = sample(0, &[fssm(&CODE, &[(5, 1)])]);
            // Deliberately put PS first. The shader-set key is always MS then PS.
            let mut source = sub(0, &0u64.to_le_bytes());
            source.extend(sub(2, &bytecode(&ps)));
            source.extend(sub(slot, &bytecode(&ms)));
            source.extend(sub(9, &u32::MAX.to_le_bytes()));
            let desc = [source.len(), source.as_ptr() as usize];
            let owned = unsafe { super::own_stream(desc.as_ptr().cast()) }.unwrap();
            let super::OwnedDesc::Stream(_, stream, blobs, ..) = &owned else { panic!("stream expected") };
            // Verify the pointers before freeing the originals, even if ownership regresses.
            let subs = super::stream_subobjects(stream).unwrap();
            for (index, original) in [ms.as_slice(), ps.as_slice()].into_iter().enumerate() {
                let bytes = unsafe { super::payload_shader(subs[2 - index].1) }.unwrap();
                assert_eq!(bytes, original);
                assert_ne!(bytes.as_ptr(), original.as_ptr());
                assert!(std::ptr::eq(bytes, blobs[index].as_ref()));
            }
            let set = super::shader_set_key([ms.as_slice(), ps.as_slice()]);
            (owned, set, [super::shader_key(&ms), super::shader_key(&ps)])
        };
        let super::OwnedDesc::Stream(_, stream, ..) = &owned else { panic!("stream expected") };
        let base = unsafe { super::record_mesh_stream(stream) }.unwrap();
        drop(owned);
        assert!(ids.insert(gfx_records::payload_key(&base)));
        assert!(gfx_records::masked_use(&base).is_none());
        for path in [MeshPath::DirectMask, MeshPath::TwoPassMask] {
            let payload = gfx_records::masked_mesh(base.clone(), path).unwrap();
            let gfx_records::Entry::MeshPipeline(record) = gfx_records::decode(&payload).unwrap() else {
                panic!("mesh expected")
            };
            assert_eq!(record.path, path);
            assert_eq!(record.layout, [0, 2, slot, 9]);
            assert_eq!((record.key, record.shaders), (set, shaders));
            let recipe = crate::gpu::shader::fnv64(&payload);
            assert!(ids.insert(recipe), "the base, both routes and both slots must stay distinct");
            let event = gfx_records::masked_use(&payload).unwrap();
            assert_eq!(
                pso_manifest::line(1, 2, &event),
                format!("1\t2\tuse\t{set:016x}\tgraphics\tcold\t{recipe:016x}")
            );
        }
    }
}

/// `UCL_DUMP_TARGETS` notes a mesh pipeline's console MS (also from the AS slot) and its PS,
/// render target 0's blend and the formats; a stream with a PC mesh shader is not noted.
#[test]
fn a_dumped_target_knows_the_shaders_of_a_console_mesh_pipeline() {
    let ms = sample(13, &[fssm(&CODE, &[(8, 13)])]);
    let ps = b"DXBC-a-pixel-shader".to_vec();
    // D3D12_RT_FORMAT_ARRAY: RTFormats[8], then NumRenderTargets; two targets,
    // R8G8B8A8_UNORM_SRGB (29) and R10G10B10A2_UNORM (24)
    let mut formats = vec![0u8; 36];
    formats[..4].copy_from_slice(&29u32.to_le_bytes());
    formats[4..8].copy_from_slice(&24u32.to_le_bytes());
    formats[32..36].copy_from_slice(&2u32.to_le_bytes());
    let mut stream = sub(0, &0u64.to_le_bytes()); // ROOT_SIGNATURE: null
    stream.extend_from_slice(&sub(24, &bytecode(&ms))); // the MS in the AS slot
    stream.extend_from_slice(&sub(2, &bytecode(&ps)));
    stream.extend_from_slice(&sub(8, &vec![0u8; 328])); // BLEND
    stream.extend_from_slice(&sub(15, &formats));
    let subs = super::stream_subobjects(&stream).unwrap();
    let m = unsafe { super::mesh_stream_for_dump(&subs) }.expect("a console mesh pipeline is noted");
    assert_eq!(m.stages.iter().map(|s| s.0).collect::<Vec<_>>(), ["ms", "ps"]);
    assert_eq!(m.stages[0].1, ms.as_slice(), "the MS, moved out of the AS slot");
    assert_eq!(m.stages[1].1, ps.as_slice());
    assert_eq!(m.formats.iter().map(|f| f.0).collect::<Vec<_>>(), [29, 24]);
    // a PC mesh shader (not a console container) is left to the PC paths
    let pc = b"DXBC-a-pc-mesh-shader".to_vec();
    let stream = as_slot_ms_stream(&pc, &ps);
    assert!(unsafe { super::mesh_stream_for_dump(&super::stream_subobjects(&stream).unwrap()) }.is_none());
}

/// The stand-in for a console MS alone in the AS slot is a mesh pipeline: the subobject is
/// retyped to MS with the dummy MS (as `translated_mesh_stream` reads the title's stream),
/// the PS is the dummy PS. Left an empty AS and a PS, the stream had neither an MS nor a VS
/// and the driver refused it (E_INVALIDARG, NishantParajuli's and Chrysana's runs).
#[test]
fn the_stand_in_of_a_moved_ms_is_a_mesh_pipeline() {
    let ms = sample(13, &[fssm(&CODE, &[(8, 13)])]);
    let ps = b"DXBC-a-pixel-shader".to_vec();
    let stream = as_slot_ms_stream(&ms, &ps);
    let desc = [stream.len(), stream.as_ptr() as usize];
    let subs = super::stream_subobjects(&stream).unwrap();
    assert!(unsafe { console_ms_in_as_slot(&subs) });
    let (buf, _) = unsafe { fallback_stream(desc.as_ptr() as *const u8) }.expect("a stand-in stream");
    let out = super::stream_subobjects(&buf).unwrap();
    assert!(!out.iter().any(|s| s.0 == 24), "no AS subobject left");
    let m = out.iter().find(|s| s.0 == 25).expect("an MS subobject");
    let dm = super::dummy_mesh().expect("DXC for the stand-in shaders");
    let got = unsafe { super::payload_shader(m.1) }.unwrap();
    assert_eq!(got, dm.0.as_slice(), "the dummy MS");
    let p = out.iter().find(|s| s.0 == 2).unwrap();
    assert_eq!(unsafe { super::payload_shader(p.1) }.unwrap(), dm.1.as_slice(), "the dummy PS");
    // a real AS with no MS is not moved, and its stand-in keeps the AS slot empty
    let as_ = sample(14, &[fssm(&CODE, &[(8, 14)])]);
    let stream = as_slot_ms_stream(&as_, &ps);
    let desc = [stream.len(), stream.as_ptr() as usize];
    assert!(!unsafe { console_ms_in_as_slot(&super::stream_subobjects(&stream).unwrap()) });
    let (buf, _) = unsafe { fallback_stream(desc.as_ptr() as *const u8) }.unwrap();
    let out = super::stream_subobjects(&buf).unwrap();
    assert!(out.iter().any(|s| s.0 == 24) && !out.iter().any(|s| s.0 == 25));
}

/// The stand-in's target formats are the PC's, as the real pipeline's: the console's
/// D16_UNORM_S8_UINT (118) is D24_UNORM_S8_UINT (45) and a B4G4R4A4 target (115) is
/// R8G8B8A8 (28). With the console's the driver refuses the stand-in (the title's depth-only
/// mesh pipelines; NishantParajuli's follow-up, reproduced natively by thehollowedone).
#[test]
fn the_stand_in_of_a_stream_has_the_pcs_target_formats() {
    let mut s = sub(15, &{
        let mut p = Vec::new();
        for f in [115u32, 28, 0, 0, 0, 0, 0, 0, 2] {
            p.extend_from_slice(&f.to_le_bytes());
        }
        p
    });
    s.extend_from_slice(&sub(16, &118u32.to_le_bytes()));
    let desc = [s.len(), s.as_ptr() as usize];
    let (out, _) = unsafe { fallback_stream(desc.as_ptr() as *const u8) }.expect("a stand-in stream");
    let subs = super::stream_subobjects(&out).unwrap();
    let word = |p: &[u8], k: usize| u32::from_le_bytes(p[4 * k..4 * k + 4].try_into().unwrap());
    assert_eq!((subs[0].0, word(subs[0].1, 0), word(subs[0].1, 1), word(subs[0].1, 8)), (15, 28, 28, 2));
    assert_eq!((subs[1].0, word(subs[1].1, 0)), (16, 45));
}

/// A console MS container alone in the AS slot becomes the MS; a real AS (console or PC),
/// an MS already present, or a PC shader in the AS slot are left as they are.
#[test]
fn a_console_ms_in_the_as_slot_is_the_mesh_shader() {
    let ms = sample(13, &[fssm(&CODE, &[(8, 13)])]);
    let as_ = sample(14, &[fssm(&CODE, &[(8, 14)])]);
    let pc = b"DXBC-not-a-console-container".to_vec();
    // MS in the AS slot, no MS: moved, and not an AS any more
    let (m, a) = mesh_shader_slots(None, Some(&ms));
    assert!(m.is_some_and(|m| std::ptr::eq(m, ms.as_slice())) && a.is_none());
    // an MS present: both slots untouched, whatever the AS holds
    let (m, a) = mesh_shader_slots(Some(&ms), Some(&as_));
    assert!(m.is_some_and(|m| std::ptr::eq(m, ms.as_slice())) && a.is_some_and(|a| std::ptr::eq(a, as_.as_slice())));
    // a console AS (not an MS) stays in the AS slot
    let (m, a) = mesh_shader_slots(None, Some(&as_));
    assert!(m.is_none() && a.is_some_and(|a| std::ptr::eq(a, as_.as_slice())));
    // a PC shader in the AS slot stays too
    let (m, a) = mesh_shader_slots(None, Some(&pc));
    assert!(m.is_none() && a.is_some());
    // nothing: nothing
    assert!(mesh_shader_slots(None, None) == (None, None));
}

/// The cached-only attempt defers a moved MS like a console compute pipeline: `defer`
/// marks the attempt missed, so `dev_create_pipeline_state` takes the background path
/// (stand-in now, translation on the worker / first bind) instead of translating on the
/// title's thread – tens of thousands of these pipelines during boot delayed the intro
/// by seconds on NVIDIA and past a minute on AMD wave64. Outside the attempt (the
/// worker's build) nothing is deferred.
#[test]
fn a_moved_ms_defers_in_the_attempt_only() {
    let (_, missed) = crate::gpu::recomp::dxc::cached_only(|| {
        assert!(crate::gpu::recomp::dxc::defer(), "inside the attempt: deferred");
    });
    assert!(missed, "the attempt is missed: the caller takes the background path");
    assert!(!crate::gpu::recomp::dxc::defer(), "outside: the build translates");
}
