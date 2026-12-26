//! Virtual Xbox One Kinect v2 (`Windows.Kinect.*`) fed by the `TrinityX360` `XMP1` camera pose
//! bridge (`tools/kinect-phone/server.py` -> `POST /api/motion/frame`, 336-byte `XMP1` packet).
//!
//! Only starts the local loopback HTTP receiver when a title actually activates
//! `Windows.Kinect.KinectSensor`, so non-Kinect titles (XSX and GDK) have zero overhead and open
//! zero sockets.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::ffi::c_void;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use crate::hle::era_winrt::{
    make_hstring, Guid, HString, IID_IACTIVATION_FACTORY, IID_IAGILE_OBJECT, IID_IINSPECTABLE,
    IID_IUNKNOWN,
};
use crate::util::{HRESULT, S_OK};

pub mod picture;

const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_BOUNDS: HRESULT = 0x8000_000B_u32 as i32;
const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
const REGDB_E_CLASSNOTREG: HRESULT = 0x8004_0154_u32 as i32;

// Windows.Kinect interface GUIDs (from WinDurango Windows.Kinect.idl)
pub const IID_IKINECT_SENSOR_STATICS: Guid = Guid::new(0xC421D46B, 0x5084, 0x45D6, [0xBD, 0xF0, 0x57, 0x15, 0x1F, 0x81, 0xD0, 0xD9]);
pub const IID_IKINECT_SENSOR: Guid = Guid::new(0xE3FADC66, 0x723F, 0x48A5, [0x93, 0x3E, 0xBF, 0xD7, 0x25, 0x29, 0xAB, 0x16]);
pub const IID_IBODY_FRAME_SOURCE: Guid = Guid::new(0xF518D955, 0x4BBC, 0x4B95, [0xAB, 0xC1, 0x0D, 0x11, 0xC8, 0x37, 0xFC, 0x0B]);
pub const IID_IBODY_FRAME_READER: Guid = Guid::new(0x04D449DD, 0x6BCD, 0x4AD0, [0x96, 0xC4, 0x35, 0x98, 0xC0, 0xBA, 0x15, 0xB8]);
pub const IID_IBODY_FRAME: Guid = Guid::new(0xD9D74F03, 0x7CA5, 0x4816, [0xA3, 0xE3, 0x86, 0x89, 0x9C, 0xE2, 0x6B, 0xA5]);
pub const IID_IBODY: Guid = Guid::new(0x47DF53E7, 0x3AAF, 0x44A3, [0x92, 0xCC, 0x73, 0x16, 0x7A, 0x77, 0x1D, 0x91]);
pub const IID_ICOORDINATE_MAPPER: Guid = Guid::new(0xC8BAD093, 0xC6BD, 0x4708, [0x99, 0x49, 0xA0, 0xD7, 0x18, 0x8D, 0xD2, 0xB2]);
pub const IID_ICOORDINATE_MAPPER2: Guid = Guid::new(0x5A4DDD5C, 0x3DE3, 0x44EB, [0xB1, 0xDC, 0x80, 0x67, 0x3A, 0x38, 0xC6, 0x96]);
pub const IID_IFRAME_DESCRIPTION: Guid = Guid::new(0xD5E2A26D, 0xC1C3, 0x429E, [0x8D, 0xD4, 0x33, 0x08, 0xCF, 0x12, 0xDA, 0xF5]);
pub const IID_ICOLOR_FRAME_SOURCE: Guid = Guid::new(0x6DE5831C, 0xE863, 0x4321, [0xB2, 0x45, 0xED, 0x21, 0xA4, 0x3C, 0x1F, 0x36]);
pub const IID_ICOLOR_FRAME_READER: Guid = Guid::new(0xCB7A5CD7, 0x3061, 0x4DC9, [0xA8, 0x03, 0x29, 0xA6, 0x51, 0x5E, 0x57, 0xBB]);
pub const IID_IDEPTH_FRAME_SOURCE: Guid = Guid::new(0xEDA79878, 0xC3D5, 0x41B3, [0xB4, 0x56, 0xF0, 0x8A, 0xA0, 0xB5, 0x7A, 0xB6]);
pub const IID_IDEPTH_FRAME_READER: Guid = Guid::new(0xDB5E576C, 0x887A, 0x4C21, [0x9E, 0x5D, 0xA1, 0x63, 0x74, 0x7A, 0xFA, 0x7C]);
pub const IID_IBODY_INDEX_FRAME_SOURCE: Guid = Guid::new(0x1A141C6B, 0x3ABB, 0x4F97, [0xAE, 0x23, 0x31, 0x55, 0xDC, 0x69, 0x27, 0x53]);
pub const IID_IBODY_INDEX_FRAME_READER: Guid = Guid::new(0xA5B4268A, 0xF30C, 0x4B1C, [0x97, 0x7E, 0x05, 0x1C, 0x3E, 0x28, 0x14, 0x48]);
pub const IID_ICLOSABLE: Guid = Guid::new(0x30D5A829, 0x7FA4, 0x4026, [0x83, 0xBB, 0xD7, 0x5B, 0xAE, 0x4E, 0xA9, 0x9E]);

// ---------------------------------------------------------------------------------------
// TrinityX360 XMP1 motion protocol & 20 -> 25 joint converter
// ---------------------------------------------------------------------------------------

pub const XMP1_MAGIC: &[u8; 4] = b"XMP1";
pub const XMP1_BYTES: usize = 336;
pub const XMP1_JOINTS: usize = 20;
pub const KINECT_V2_JOINTS: usize = 25;
pub const KINECT_MAX_BODIES: usize = 6;

const SENSOR_HEIGHT_M: f32 = 0.8;
const HIP_HEIGHT_M: f32 = 0.9;
const BODY_DISTANCE_M: f32 = 2.5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CameraSpacePoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Vector4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KinectJoint {
    pub joint_type: i32,
    pub position: CameraSpacePoint,
    pub tracking_state: i32, // 0=NotTracked, 1=Inferred, 2=Tracked
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KinectJointOrientation {
    pub joint_type: i32,
    pub orientation: Vector4,
}

#[derive(Clone, Copy, Debug)]
pub struct Xmp1Joint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub confidence: f32,
}

#[derive(Clone, Debug)]
pub struct Xmp1Pose {
    pub sequence: u32,
    pub session: u32,
    pub tracked: bool,
    pub joints: [Xmp1Joint; XMP1_JOINTS],
    pub received_at: Option<Instant>,
}

impl Default for Xmp1Pose {
    fn default() -> Self {
        Self {
            sequence: 0,
            session: 0,
            tracked: false,
            joints: [Xmp1Joint { x: 0.0, y: 0.0, z: 0.0, confidence: 0.0 }; XMP1_JOINTS],
            received_at: None,
        }
    }
}

/// Parse a 336-byte `XMP1` packet from TrinityX360 `tools/kinect-phone/server.py`.
pub fn parse_xmp1(buf: &[u8]) -> Option<Xmp1Pose> {
    if buf.len() != XMP1_BYTES || &buf[0..4] != XMP1_MAGIC {
        return None;
    }
    let sequence = u32::from_le_bytes(buf[4..8].try_into().ok()?);
    let session = u32::from_le_bytes(buf[8..12].try_into().ok()?);
    let tracked = u32::from_le_bytes(buf[12..16].try_into().ok()?) != 0;
    let mut joints = [Xmp1Joint { x: 0.0, y: 0.0, z: 0.0, confidence: 0.0 }; XMP1_JOINTS];
    for i in 0..XMP1_JOINTS {
        let base = 16 + i * 16;
        let x = f32::from_le_bytes(buf[base..base + 4].try_into().ok()?);
        let y = f32::from_le_bytes(buf[base + 4..base + 8].try_into().ok()?);
        let z = f32::from_le_bytes(buf[base + 8..base + 12].try_into().ok()?);
        let confidence = f32::from_le_bytes(buf[base + 12..base + 16].try_into().ok()?);
        if !(x.is_finite() && y.is_finite() && z.is_finite() && confidence.is_finite()) {
            return None;
        }
        joints[i] = Xmp1Joint { x, y, z, confidence };
    }
    Some(Xmp1Pose {
        sequence,
        session,
        tracked,
        joints,
        received_at: Some(Instant::now()),
    })
}

/// Convert TrinityX360 hip-relative camera coordinates to Kinect v2 sensor-space metres
/// (matching `TrinityX360/include/xbox360ps5/virtual_skeleton.hpp::SkeletonSpace`).
fn to_sensor_space(j: Xmp1Joint) -> CameraSpacePoint {
    CameraSpacePoint {
        x: -j.x,
        y: j.y + HIP_HEIGHT_M - SENSOR_HEIGHT_M,
        z: (BODY_DISTANCE_M - j.z).clamp(0.8, 4.0),
    }
}

/// Expand 20 Kinect v1 joints (XMP1) into all 25 Kinect v2 joints (`Windows.Kinect.JointType`).
pub fn xmp1_to_kinect_v2_joints(pose: &Xmp1Pose) -> [KinectJoint; KINECT_V2_JOINTS] {
    let mut out = [KinectJoint {
        joint_type: 0,
        position: CameraSpacePoint::default(),
        tracking_state: 0,
    }; KINECT_V2_JOINTS];

    for i in 0..XMP1_JOINTS {
        let j = pose.joints[i];
        let state = if !pose.tracked {
            0
        } else if j.confidence >= 0.5 {
            2 // Tracked
        } else {
            1 // Inferred
        };
        out[i] = KinectJoint {
            joint_type: i as i32,
            position: to_sensor_space(j),
            tracking_state: state,
        };
    }

    let lerp = |a: CameraSpacePoint, b: CameraSpacePoint, t: f32| CameraSpacePoint {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
        z: a.z + (b.z - a.z) * t,
    };
    let extrapolate = |wrist: CameraSpacePoint, hand: CameraSpacePoint, k: f32| CameraSpacePoint {
        x: hand.x + (hand.x - wrist.x) * k,
        y: hand.y + (hand.y - wrist.y) * k,
        z: hand.z + (hand.z - wrist.z) * k,
    };

    // 20: SpineShoulder = midpoint(ShoulderLeft[4], ShoulderRight[8])
    out[20] = KinectJoint {
        joint_type: 20,
        position: lerp(out[4].position, out[8].position, 0.5),
        tracking_state: out[4].tracking_state.min(out[8].tracking_state),
    };
    // 21: HandTipLeft = extrapolate(WristLeft[6], HandLeft[7])
    out[21] = KinectJoint {
        joint_type: 21,
        position: extrapolate(out[6].position, out[7].position, 0.5),
        tracking_state: out[7].tracking_state,
    };
    // 22: ThumbLeft = slightly offset from HandLeft[7]
    out[22] = KinectJoint {
        joint_type: 22,
        position: lerp(out[6].position, out[7].position, 0.85),
        tracking_state: out[7].tracking_state,
    };
    // 23: HandTipRight = extrapolate(WristRight[10], HandRight[11])
    out[23] = KinectJoint {
        joint_type: 23,
        position: extrapolate(out[10].position, out[11].position, 0.5),
        tracking_state: out[11].tracking_state,
    };
    // 24: ThumbRight
    out[24] = KinectJoint {
        joint_type: 24,
        position: lerp(out[10].position, out[11].position, 0.85),
        tracking_state: out[11].tracking_state,
    };

    out
}

struct MotionState {
    latest: Xmp1Pose,
    pictures: picture::Pictures,
    packets: u64,
    guest_frames: u64,
    guest_bodies: u64,
    started_at: Instant,
}

static MOTION: std::sync::OnceLock<Mutex<MotionState>> = std::sync::OnceLock::new();
static BRIDGE_ONCE: Once = Once::new();

fn motion_state() -> &'static Mutex<MotionState> {
    MOTION.get_or_init(|| {
        Mutex::new(MotionState {
            latest: Xmp1Pose::default(),
            pictures: picture::Pictures::default(),
            packets: 0,
            guest_frames: 0,
            guest_bodies: 0,
            started_at: Instant::now(),
        })
    })
}

/// The last pose the receiver took; without `received_at` none came yet.
pub fn latest_pose() -> Xmp1Pose {
    motion_state().lock().unwrap().latest.clone()
}

/// The next picture of the phone's camera, a JPEG. The phone sends them only while this is asked for.
pub fn next_picture() -> Option<Vec<u8>> {
    motion_state().lock().unwrap().pictures.next(Instant::now())
}

/// Start the HTTP `XMP1` receiver (default `127.0.0.1:8360`, override with `UCL_KINECT_BIND`
/// or `UCL_KINECT_PORT`) compatible with `TrinityX360/tools/kinect-phone/server.py`.
pub fn ensure_xmp1_receiver() {
    BRIDGE_ONCE.call_once(|| {
        let addr = if let Ok(bind) = std::env::var("UCL_KINECT_BIND") {
            bind
        } else {
            let port: u16 = std::env::var("UCL_KINECT_PORT")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8360);
            format!("127.0.0.1:{port}")
        };
        match TcpListener::bind(&addr) {
            Ok(listener) => {
                crate::xlog_info!(
                    "kinect: TrinityX360 XMP1 motion receiver listening on http://{addr} (key: 000000)"
                );
                let _ = std::thread::Builder::new()
                    .name("ucl-kinect-xmp1".into())
                    .spawn(move || xmp1_http_loop(listener));
            }
            Err(e) => {
                crate::xlog_warn!("kinect: could not bind XMP1 receiver on {addr}: {e}");
            }
        }
    });
}

fn xmp1_http_loop(listener: TcpListener) {
    for stream in listener.incoming().flatten() {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = handle_xmp1_connection(stream);
    }
}

fn handle_xmp1_connection(mut stream: std::net::TcpStream) -> std::io::Result<()> {
    let mut buf = [0u8; 4096];
    let mut total = 0usize;
    let header_end = loop {
        let n = stream.read(&mut buf[total..])?;
        if n == 0 {
            return Ok(());
        }
        total += n;
        if let Some(pos) = buf[..total].windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if total >= buf.len() {
            return Ok(());
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]);
    let first_line = head.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let content_len: usize = head
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok())?
        })
        .unwrap_or(0)
        .min(if path == "/api/motion/picture" { picture::MAX_BODY } else { 2048 });

    if head.lines().any(|l| {
        l.split_once(':')
            .is_some_and(|(k, v)| k.eq_ignore_ascii_case("expect") && v.trim().eq_ignore_ascii_case("100-continue"))
    }) {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let mut body = Vec::with_capacity(content_len);
    body.extend_from_slice(&buf[header_end..total]);
    while body.len() < content_len {
        let mut tmp = [0u8; 4096];
        let want = (content_len - body.len()).min(tmp.len());
        let n = stream.read(&mut tmp[..want])?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }

    let (status, json) = match (method, path) {
        ("POST", "/api/motion/frame") => {
            if let Some(pose) = parse_xmp1(&body) {
                let mut st = motion_state().lock().unwrap();
                st.latest = pose;
                st.packets += 1;
                (
                    "200 OK",
                    format!(
                        "{{\"ok\":true,\"packets\":{},\"guest_skeleton_bound\":true,\"guest_skeleton_frames\":{},\"guest_skeleton_bodies\":{},\"picture\":{}}}",
                        st.packets, st.guest_frames, st.guest_bodies, u8::from(st.pictures.wanted(Instant::now()))
                    ),
                )
            } else {
                ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid XMP1 frame\"}".to_string())
            }
        }
        ("POST", "/api/motion/picture") => {
            if motion_state().lock().unwrap().pictures.add(&body, Instant::now()) {
                ("200 OK", "{\"ok\":true,\"picture\":1}".to_string())
            } else {
                ("409 Conflict", "{\"ok\":false,\"picture\":0,\"error\":\"no picture, or none is wanted\"}".to_string())
            }
        }
        ("GET", "/api/motion/status") => {
            let st = motion_state().lock().unwrap();
            let age_ms = st
                .latest
                .received_at
                .map(|t| t.elapsed().as_millis() as u64)
                .unwrap_or(u64::MAX);
            let tracked = st.latest.tracked && age_ms < 500;
            (
                "200 OK",
                format!(
                    "{{\"enabled\":true,\"paired\":true,\"tracked\":{},\"packets\":{},\"sequence\":{},\"age_ms\":{},\"guest_sensor_ready\":true,\"guest_skeleton_bound\":true,\"guest_skeleton_frames\":{},\"guest_skeleton_bodies\":{},\"picture\":{}}}",
                    tracked, st.packets, st.latest.sequence, age_ms.min(999999), st.guest_frames, st.guest_bodies,
                    u8::from(st.pictures.wanted(Instant::now()))
                ),
            )
        }
        _ => ("404 Not Found", "{\"error\":\"unknown route\"}".to_string()),
    };

    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        json.len(),
        json
    );
    stream.write_all(resp.as_bytes())
}

// ---------------------------------------------------------------------------------------
// WinRT COM objects: KinectSensor, BodyFrameSource, BodyFrameReader, BodyFrame, Body
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct KinectStaticsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_default: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_sensors: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct KinectStaticsObj {
    vtbl: *const KinectStaticsVtbl,
}
unsafe impl Sync for KinectStaticsObj {}

static KINECT_STATICS_VTBL: KinectStaticsVtbl = KinectStaticsVtbl {
    qi: ks_statics_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: ks_class_name,
    get_trust_level: stub_get_trust,
    get_default: ks_get_default,
    get_sensors: ks_get_sensors,
};

static KINECT_STATICS: KinectStaticsObj = KinectStaticsObj { vtbl: &KINECT_STATICS_VTBL };

#[repr(C)]
struct KinectSensorVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    add_is_available_changed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_is_available_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    open: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    close: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    get_is_open: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_is_available: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_color_frame_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_depth_frame_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_body_frame_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_body_index_frame_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_infrared_frame_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_long_exposure_ir_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_audio_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    open_multi_source_reader: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT,
    get_coordinate_mapper: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_unique_kinect_id: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_kinect_capabilities: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
}

#[repr(C)]
struct KinectSensorObj {
    vtbl: *const KinectSensorVtbl,
    is_open: AtomicBool,
}
unsafe impl Sync for KinectSensorObj {}

static KINECT_SENSOR_VTBL: KinectSensorVtbl = KinectSensorVtbl {
    qi: ks_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: ks_class_name,
    get_trust_level: stub_get_trust,
    add_is_available_changed: ks_add_event,
    remove_is_available_changed: ks_remove_event,
    open: ks_open,
    close: ks_close,
    get_is_open: ks_is_open,
    get_is_available: ks_is_available,
    get_color_frame_source: ks_get_color_source,
    get_depth_frame_source: ks_get_depth_source,
    get_body_frame_source: ks_get_body_source,
    get_body_index_frame_source: ks_get_body_index_source,
    get_infrared_frame_source: ks_get_ir_source,
    get_long_exposure_ir_source: ks_get_le_ir_source,
    get_audio_source: ks_get_audio_source,
    open_multi_source_reader: ks_open_multi_reader,
    get_coordinate_mapper: ks_get_coord_mapper,
    get_unique_kinect_id: ks_unique_id,
    get_kinect_capabilities: ks_capabilities,
};

static KINECT_SENSOR: KinectSensorObj = KinectSensorObj {
    vtbl: &KINECT_SENSOR_VTBL,
    is_open: AtomicBool::new(false),
};

// BodyFrameSource
#[repr(C)]
struct BodySourceVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    add_frame_captured: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_frame_captured: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    get_is_active: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_body_count: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    open_reader: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_kinect_sensor: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    override_hand_tracking: unsafe extern "system" fn(*mut c_void, u64) -> HRESULT,
    override_and_replace_hand_tracking: unsafe extern "system" fn(*mut c_void, u64, u64) -> HRESULT,
}

#[repr(C)]
struct BodySourceObj {
    vtbl: *const BodySourceVtbl,
}
unsafe impl Sync for BodySourceObj {}

static BODY_SOURCE_VTBL: BodySourceVtbl = BodySourceVtbl {
    qi: bs_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: bs_class_name,
    get_trust_level: stub_get_trust,
    add_frame_captured: ks_add_event,
    remove_frame_captured: ks_remove_event,
    get_is_active: bs_is_active,
    get_body_count: bs_body_count,
    open_reader: bs_open_reader,
    get_kinect_sensor: bs_get_sensor,
    override_hand_tracking: bs_override_hand,
    override_and_replace_hand_tracking: bs_override_replace_hand,
};

static BODY_SOURCE: BodySourceObj = BodySourceObj { vtbl: &BODY_SOURCE_VTBL };

// BodyFrameReader
#[repr(C)]
struct BodyReaderVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    add_frame_arrived: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_frame_arrived: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    acquire_latest_frame: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_is_paused: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    set_is_paused: unsafe extern "system" fn(*mut c_void, u8) -> HRESULT,
    get_body_frame_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct BodyReaderObj {
    vtbl: *const BodyReaderVtbl,
    refs: AtomicU32,
    paused: AtomicBool,
    last_seq: AtomicU64,
}

static BODY_READER_VTBL: BodyReaderVtbl = BodyReaderVtbl {
    qi: br_qi,
    add_ref: br_add_ref,
    release: br_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: br_class_name,
    get_trust_level: stub_get_trust,
    add_frame_arrived: ks_add_event,
    remove_frame_arrived: ks_remove_event,
    acquire_latest_frame: br_acquire_latest,
    get_is_paused: br_get_paused,
    set_is_paused: br_set_paused,
    get_body_frame_source: br_get_source,
};

// BodyFrame (also supports IClosable)
#[repr(C)]
struct BodyFrameVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_and_refresh_body_data: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
    get_body_count: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_floor_clip_plane: unsafe extern "system" fn(*mut c_void, *mut Vector4) -> HRESULT,
    get_relative_time: unsafe extern "system" fn(*mut c_void, *mut i64) -> HRESULT,
    get_body_frame_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct ClosableVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    close: unsafe extern "system" fn(*mut c_void) -> HRESULT,
}

#[repr(C)]
struct BodyFrameObj {
    vtbl: *const BodyFrameVtbl,
    closable_vtbl: *const ClosableVtbl,
    refs: AtomicU32,
    rel_time_100ns: i64,
    tracked: bool,
    tracking_id: u64,
    joints: [KinectJoint; KINECT_V2_JOINTS],
}

static BODY_FRAME_VTBL: BodyFrameVtbl = BodyFrameVtbl {
    qi: bf_qi,
    add_ref: bf_add_ref,
    release: bf_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: bf_class_name,
    get_trust_level: stub_get_trust,
    get_and_refresh_body_data: bf_get_and_refresh,
    get_body_count: bf_body_count,
    get_floor_clip_plane: bf_floor_clip_plane,
    get_relative_time: bf_relative_time,
    get_body_frame_source: bf_get_source,
};

static BODY_FRAME_CLOSABLE_VTBL: ClosableVtbl = ClosableVtbl {
    qi: bf_close_qi,
    add_ref: bf_close_add_ref,
    release: bf_close_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: bf_class_name,
    get_trust_level: stub_get_trust,
    close: bf_close,
};

// JointMapView: IMapView<JointType, Joint>
#[repr(C)]
struct JointMapViewVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    lookup: unsafe extern "system" fn(*mut c_void, i32, *mut KinectJoint) -> HRESULT,
    get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    has_key: unsafe extern "system" fn(*mut c_void, i32, *mut u8) -> HRESULT,
    split: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct JointMapViewObj {
    vtbl: *const JointMapViewVtbl,
    refs: AtomicU32,
    joints: [KinectJoint; KINECT_V2_JOINTS],
}

static JOINT_MAP_VIEW_VTBL: JointMapViewVtbl = JointMapViewVtbl {
    qi: jmv_qi,
    add_ref: jmv_add_ref,
    release: jmv_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: jmv_class_name,
    get_trust_level: stub_get_trust,
    lookup: jmv_lookup,
    get_size: jmv_size,
    has_key: jmv_has_key,
    split: jmv_split,
};

// Body (IBody)
#[repr(C)]
struct BodyVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_joints: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_joint_orientations: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_engaged: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_expressions: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_activities: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_appearance: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_hand_left_state: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_hand_left_confidence: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_hand_right_state: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_hand_right_confidence: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_clipped_edges: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_tracking_id: unsafe extern "system" fn(*mut c_void, *mut u64) -> HRESULT,
    get_is_tracked: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_is_restricted: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_lean: unsafe extern "system" fn(*mut c_void, *mut [f32; 2]) -> HRESULT,
    get_lean_tracking_state: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
}

#[repr(C)]
struct BodyObj {
    vtbl: *const BodyVtbl,
    refs: AtomicU32,
    tracked: bool,
    tracking_id: u64,
    joints: [KinectJoint; KINECT_V2_JOINTS],
}

static BODY_VTBL: BodyVtbl = BodyVtbl {
    qi: body_qi,
    add_ref: body_add_ref,
    release: body_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: body_class_name,
    get_trust_level: stub_get_trust,
    get_joints: body_get_joints,
    get_joint_orientations: body_get_null_map,
    get_engaged: body_get_engaged,
    get_expressions: body_get_null_map,
    get_activities: body_get_null_map,
    get_appearance: body_get_null_map,
    get_hand_left_state: body_get_hand_state,
    get_hand_left_confidence: body_get_hand_conf,
    get_hand_right_state: body_get_hand_state,
    get_hand_right_confidence: body_get_hand_conf,
    get_clipped_edges: body_get_clipped,
    get_tracking_id: body_get_tracking_id,
    get_is_tracked: body_get_is_tracked,
    get_is_restricted: body_get_is_restricted,
    get_lean: body_get_lean,
    get_lean_tracking_state: body_get_lean_state,
};

// Shared stub helpers
unsafe extern "system" fn static_add_ref(_: *mut c_void) -> u32 { 2 }
unsafe extern "system" fn static_release(_: *mut c_void) -> u32 { 1 }
unsafe extern "system" fn stub_get_iids(_: *mut c_void, c: *mut u32, p: *mut *mut Guid) -> HRESULT {
    if !c.is_null() { *c = 0; }
    if !p.is_null() { *p = ptr::null_mut(); }
    S_OK
}
unsafe extern "system" fn stub_get_trust(_: *mut c_void, t: *mut i32) -> HRESULT {
    if !t.is_null() { *t = 0; }
    S_OK
}
unsafe extern "system" fn ks_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Kinect.KinectSensor"); }
    S_OK
}
unsafe extern "system" fn bs_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Kinect.BodyFrameSource"); }
    S_OK
}
unsafe extern "system" fn br_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Kinect.BodyFrameReader"); }
    S_OK
}
unsafe extern "system" fn bf_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Kinect.BodyFrame"); }
    S_OK
}
unsafe extern "system" fn body_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Kinect.Body"); }
    S_OK
}
unsafe extern "system" fn jmv_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Foundation.Collections.IMapView`2<Windows.Kinect.JointType, Windows.Kinect.Joint>"); }
    S_OK
}

// KinectStatics methods
unsafe extern "system" fn ks_statics_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IACTIVATION_FACTORY || g == IID_IKINECT_SENSOR_STATICS || g == IID_IAGILE_OBJECT {
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn ks_get_default(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    ensure_xmp1_receiver();
    *out = &KINECT_SENSOR as *const KinectSensorObj as *mut c_void;
    S_OK
}

unsafe extern "system" fn ks_get_sensors(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    S_OK
}

// KinectSensor methods
unsafe extern "system" fn ks_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IKINECT_SENSOR || g == IID_IAGILE_OBJECT {
        *ppv = this;
        return S_OK;
    }
    crate::xlog_info!("kinect: KinectSensor::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn ks_add_event(_: *mut c_void, _: *mut c_void, tok: *mut i64) -> HRESULT {
    if !tok.is_null() { *tok = 1; }
    S_OK
}
unsafe extern "system" fn ks_remove_event(_: *mut c_void, _: i64) -> HRESULT { S_OK }
unsafe extern "system" fn ks_open(_: *mut c_void) -> HRESULT {
    ensure_xmp1_receiver();
    KINECT_SENSOR.is_open.store(true, Ordering::Release);
    crate::xlog_info!("kinect: KinectSensor::Open()");
    S_OK
}
unsafe extern "system" fn ks_close(_: *mut c_void) -> HRESULT {
    KINECT_SENSOR.is_open.store(false, Ordering::Release);
    S_OK
}
unsafe extern "system" fn ks_is_open(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = KINECT_SENSOR.is_open.load(Ordering::Acquire) as u8; }
    S_OK
}
unsafe extern "system" fn ks_is_available(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}
unsafe extern "system" fn ks_null_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    S_OK
}
unsafe extern "system" fn ks_get_color_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &COLOR_SOURCE as *const ColorSourceObj as *mut c_void;
    S_OK
}
unsafe extern "system" fn ks_get_depth_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &DEPTH_SOURCE as *const DepthSourceObj as *mut c_void;
    S_OK
}
unsafe extern "system" fn ks_get_body_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &BODY_SOURCE as *const BodySourceObj as *mut c_void;
    S_OK
}
unsafe extern "system" fn ks_get_body_index_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &BODY_INDEX_SOURCE as *const SimpleSourceObj as *mut c_void;
    S_OK
}
unsafe extern "system" fn ks_get_ir_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &IR_SOURCE as *const SimpleSourceObj as *mut c_void;
    S_OK
}
unsafe extern "system" fn ks_get_le_ir_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &LE_IR_SOURCE as *const SimpleSourceObj as *mut c_void;
    S_OK
}
unsafe extern "system" fn ks_get_audio_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(GenericKinectObj { vtbl: generic_kinect_vtbl() })) as usize);
    *out = p as *mut c_void;
    S_OK
}
unsafe extern "system" fn ks_open_multi_reader(_: *mut c_void, _: u32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(GenericKinectObj { vtbl: generic_kinect_vtbl() })) as usize);
    *out = p as *mut c_void;
    S_OK
}
unsafe extern "system" fn ks_get_coord_mapper(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(CoordMapperObj { vtbl: coord_mapper_vtbl() })) as usize);
    *out = p as *mut c_void;
    S_OK
}

// ---------------------------------------------------------------------------------------
// FrameDescription + Color / Depth / BodyIndex / Infrared / Audio / CoordinateMapper
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct FrameDescVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_width: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_height: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_hfov: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
    get_vfov: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
    get_dfov: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
    get_length: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_bpp: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
}

#[repr(C)]
struct FrameDescObj {
    vtbl: *const FrameDescVtbl,
    width: i32,
    height: i32,
    hfov: f32,
    vfov: f32,
    dfov: f32,
    bpp: u32,
}
unsafe impl Sync for FrameDescObj {}

unsafe extern "system" fn fd_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IFRAME_DESCRIPTION || g == IID_IAGILE_OBJECT {
        *ppv = this;
        return S_OK;
    }
    *ppv = this;
    S_OK
}
unsafe extern "system" fn fd_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Kinect.FrameDescription"); }
    S_OK
}
unsafe extern "system" fn fd_w(this: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const FrameDescObj)).width; }
    S_OK
}
unsafe extern "system" fn fd_h(this: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const FrameDescObj)).height; }
    S_OK
}
unsafe extern "system" fn fd_hfov(this: *mut c_void, out: *mut f32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const FrameDescObj)).hfov; }
    S_OK
}
unsafe extern "system" fn fd_vfov(this: *mut c_void, out: *mut f32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const FrameDescObj)).vfov; }
    S_OK
}
unsafe extern "system" fn fd_dfov(this: *mut c_void, out: *mut f32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const FrameDescObj)).dfov; }
    S_OK
}
unsafe extern "system" fn fd_len(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() {
        let o = &*(this as *const FrameDescObj);
        *out = (o.width * o.height) as u32;
    }
    S_OK
}
unsafe extern "system" fn fd_bpp(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const FrameDescObj)).bpp; }
    S_OK
}

static FRAME_DESC_VTBL: FrameDescVtbl = FrameDescVtbl {
    qi: fd_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: fd_class_name,
    get_trust_level: stub_get_trust,
    get_width: fd_w,
    get_height: fd_h,
    get_hfov: fd_hfov,
    get_vfov: fd_vfov,
    get_dfov: fd_dfov,
    get_length: fd_len,
    get_bpp: fd_bpp,
};

static FD_COLOR: FrameDescObj = FrameDescObj { vtbl: &FRAME_DESC_VTBL, width: 1920, height: 1080, hfov: 84.1, vfov: 53.8, dfov: 94.0, bpp: 4 };
static FD_DEPTH: FrameDescObj = FrameDescObj { vtbl: &FRAME_DESC_VTBL, width: 512, height: 424, hfov: 70.6, vfov: 60.0, dfov: 84.0, bpp: 2 };
static FD_BODY_IDX: FrameDescObj = FrameDescObj { vtbl: &FRAME_DESC_VTBL, width: 512, height: 424, hfov: 70.6, vfov: 60.0, dfov: 84.0, bpp: 1 };

// Generic pixel-stream reader (Color / Depth / BodyIndex / Infrared / LongExposureIR)
#[repr(C)]
struct SimpleReaderVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    add_frame_arrived: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_frame_arrived: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    acquire_latest_frame: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_is_paused: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    set_is_paused: unsafe extern "system" fn(*mut c_void, u8) -> HRESULT,
    get_source: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct SimpleReaderObj {
    vtbl: *const SimpleReaderVtbl,
    closable_vtbl: *const ClosableVtbl,
    refs: AtomicU32,
    paused: AtomicBool,
    source_ptr: *mut c_void,
}

unsafe extern "system" fn sr_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut SimpleReaderObj;
    if *riid == IID_ICLOSABLE {
        sr_add_ref(this);
        *ppv = &mut (*obj).closable_vtbl as *mut *const ClosableVtbl as *mut c_void;
        return S_OK;
    }
    sr_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn sr_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut SimpleReaderObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn sr_release(this: *mut c_void) -> u32 {
    let obj = this as *mut SimpleReaderObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe fn sr_from_closable(this: *mut c_void) -> *mut SimpleReaderObj {
    (this as *mut u8).sub(std::mem::offset_of!(SimpleReaderObj, closable_vtbl)) as *mut SimpleReaderObj
}
unsafe extern "system" fn sr_close_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    sr_qi(sr_from_closable(this) as *mut c_void, riid, ppv)
}
unsafe extern "system" fn sr_close_add_ref(this: *mut c_void) -> u32 {
    sr_add_ref(sr_from_closable(this) as *mut c_void)
}
unsafe extern "system" fn sr_close_release(this: *mut c_void) -> u32 {
    sr_release(sr_from_closable(this) as *mut c_void)
}
unsafe extern "system" fn sr_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Kinect.FrameReader"); }
    S_OK
}
unsafe extern "system" fn sr_acquire_latest(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    S_OK // no new pixel frame this tick (standard Kinect v2 non-blocking return)
}
unsafe extern "system" fn sr_get_paused(this: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = (*(this as *mut SimpleReaderObj)).paused.load(Ordering::Acquire) as u8; }
    S_OK
}
unsafe extern "system" fn sr_set_paused(this: *mut c_void, v: u8) -> HRESULT {
    (*(this as *mut SimpleReaderObj)).paused.store(v != 0, Ordering::Release);
    S_OK
}
unsafe extern "system" fn sr_get_source(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = (*(this as *mut SimpleReaderObj)).source_ptr; }
    S_OK
}

static SIMPLE_READER_VTBL: SimpleReaderVtbl = SimpleReaderVtbl {
    qi: sr_qi,
    add_ref: sr_add_ref,
    release: sr_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: sr_class_name,
    get_trust_level: stub_get_trust,
    add_frame_arrived: ks_add_event,
    remove_frame_arrived: ks_remove_event,
    acquire_latest_frame: sr_acquire_latest,
    get_is_paused: sr_get_paused,
    set_is_paused: sr_set_paused,
    get_source: sr_get_source,
};

static SIMPLE_READER_CLOSABLE_VTBL: ClosableVtbl = ClosableVtbl {
    qi: sr_close_qi,
    add_ref: sr_close_add_ref,
    release: sr_close_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: sr_class_name,
    get_trust_level: stub_get_trust,
    close: bf_close,
};

unsafe fn new_simple_reader(source_ptr: *mut c_void) -> *mut c_void {
    Box::into_raw(Box::new(SimpleReaderObj {
        vtbl: &SIMPLE_READER_VTBL,
        closable_vtbl: &SIMPLE_READER_CLOSABLE_VTBL,
        refs: AtomicU32::new(1),
        paused: AtomicBool::new(false),
        source_ptr,
    })) as *mut c_void
}

// ColorFrameSource (slot 9 = OpenReader, 10 = CreateFrameDescription, 11 = get_FrameDescription, 12 = get_KinectSensor)
#[repr(C)]
struct ColorSourceVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    add_frame_captured: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_frame_captured: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    get_is_active: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    open_reader: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    create_frame_desc: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> HRESULT,
    get_frame_desc: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_kinect_sensor: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}
#[repr(C)]
struct ColorSourceObj { vtbl: *const ColorSourceVtbl }
unsafe impl Sync for ColorSourceObj {}
unsafe extern "system" fn any_src_qi(this: *mut c_void, _riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    *ppv = this;
    S_OK
}
unsafe extern "system" fn src_open_reader(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = new_simple_reader(this);
    S_OK
}
unsafe extern "system" fn color_create_fd(_: *mut c_void, _fmt: i32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &FD_COLOR as *const FrameDescObj as *mut c_void;
    S_OK
}
unsafe extern "system" fn color_get_fd(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &FD_COLOR as *const FrameDescObj as *mut c_void;
    S_OK
}
static COLOR_SOURCE_VTBL: ColorSourceVtbl = ColorSourceVtbl {
    qi: any_src_qi, add_ref: static_add_ref, release: static_release,
    get_iids: stub_get_iids, get_runtime_class_name: ks_class_name, get_trust_level: stub_get_trust,
    add_frame_captured: ks_add_event, remove_frame_captured: ks_remove_event,
    get_is_active: bs_is_active, open_reader: src_open_reader,
    create_frame_desc: color_create_fd, get_frame_desc: color_get_fd, get_kinect_sensor: bs_get_sensor,
};
static COLOR_SOURCE: ColorSourceObj = ColorSourceObj { vtbl: &COLOR_SOURCE_VTBL };

// DepthFrameSource (slot 9 = OpenReader, 10 = MinDist, 11 = MaxDist, 12 = FrameDesc, 13 = KinectSensor)
#[repr(C)]
struct DepthSourceVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    add_frame_captured: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_frame_captured: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    get_is_active: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    open_reader: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_min_dist: unsafe extern "system" fn(*mut c_void, *mut u16) -> HRESULT,
    get_max_dist: unsafe extern "system" fn(*mut c_void, *mut u16) -> HRESULT,
    get_frame_desc: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_kinect_sensor: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}
#[repr(C)]
struct DepthSourceObj { vtbl: *const DepthSourceVtbl }
unsafe impl Sync for DepthSourceObj {}
unsafe extern "system" fn depth_min(_: *mut c_void, out: *mut u16) -> HRESULT { if !out.is_null() { *out = 500; } S_OK }
unsafe extern "system" fn depth_max(_: *mut c_void, out: *mut u16) -> HRESULT { if !out.is_null() { *out = 4500; } S_OK }
unsafe extern "system" fn depth_get_fd(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = &FD_DEPTH as *const FrameDescObj as *mut c_void;
    S_OK
}
static DEPTH_SOURCE_VTBL: DepthSourceVtbl = DepthSourceVtbl {
    qi: any_src_qi, add_ref: static_add_ref, release: static_release,
    get_iids: stub_get_iids, get_runtime_class_name: ks_class_name, get_trust_level: stub_get_trust,
    add_frame_captured: ks_add_event, remove_frame_captured: ks_remove_event,
    get_is_active: bs_is_active, open_reader: src_open_reader,
    get_min_dist: depth_min, get_max_dist: depth_max, get_frame_desc: depth_get_fd, get_kinect_sensor: bs_get_sensor,
};
static DEPTH_SOURCE: DepthSourceObj = DepthSourceObj { vtbl: &DEPTH_SOURCE_VTBL };

// SimpleSource (BodyIndex, Infrared, LongExposureInfrared: slot 9 = OpenReader, 10 = FrameDesc, 11 = KinectSensor)
#[repr(C)]
struct SimpleSourceVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    add_frame_captured: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_frame_captured: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    get_is_active: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    open_reader: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_frame_desc: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_kinect_sensor: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}
#[repr(C)]
struct SimpleSourceObj { vtbl: *const SimpleSourceVtbl, fd: *const FrameDescObj }
unsafe impl Sync for SimpleSourceObj {}
unsafe extern "system" fn simple_src_fd(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = (*(this as *const SimpleSourceObj)).fd as *mut c_void;
    S_OK
}
static SIMPLE_SOURCE_VTBL: SimpleSourceVtbl = SimpleSourceVtbl {
    qi: any_src_qi, add_ref: static_add_ref, release: static_release,
    get_iids: stub_get_iids, get_runtime_class_name: ks_class_name, get_trust_level: stub_get_trust,
    add_frame_captured: ks_add_event, remove_frame_captured: ks_remove_event,
    get_is_active: bs_is_active, open_reader: src_open_reader,
    get_frame_desc: simple_src_fd, get_kinect_sensor: bs_get_sensor,
};
static BODY_INDEX_SOURCE: SimpleSourceObj = SimpleSourceObj { vtbl: &SIMPLE_SOURCE_VTBL, fd: &FD_BODY_IDX };
static IR_SOURCE: SimpleSourceObj = SimpleSourceObj { vtbl: &SIMPLE_SOURCE_VTBL, fd: &FD_DEPTH };
static LE_IR_SOURCE: SimpleSourceObj = SimpleSourceObj { vtbl: &SIMPLE_SOURCE_VTBL, fd: &FD_DEPTH };

// CoordinateMapper (pinhole projections matching Kinect v2 depth 512x424 and color 1920x1080)
#[repr(C)]
struct Point2F { x: f32, y: f32 }
#[repr(C)]
struct CoordMapperObj { vtbl: *const [usize; 32] }
unsafe extern "system" fn cm_noop(_: *mut c_void, _: usize, _: usize, _: usize, _: usize, _: usize) -> HRESULT { S_OK }
// Win64 ABI: CameraSpacePoint is 12 bytes (non-power-of-two) -> passed by hidden pointer!
unsafe extern "system" fn cm_cam_to_depth(_: *mut c_void, p: *const CameraSpacePoint, out: *mut Point2F) -> HRESULT {
    if !p.is_null() && !out.is_null() {
        let pt = *p;
        let z = pt.z.max(0.1);
        *out = Point2F { x: 254.878 + (pt.x * 365.456 / z), y: 205.395 - (pt.y * 365.456 / z) };
    }
    S_OK
}
unsafe extern "system" fn cm_cam_to_color(_: *mut c_void, p: *const CameraSpacePoint, out: *mut Point2F) -> HRESULT {
    if !p.is_null() && !out.is_null() {
        let pt = *p;
        let z = pt.z.max(0.1);
        *out = Point2F { x: 959.5 + (pt.x * 1081.37 / z), y: 539.5 - (pt.y * 1081.37 / z) };
    }
    S_OK
}
unsafe extern "system" fn cm_depth_to_cam(_: *mut c_void, dp: Point2F, depth_mm: u16, out: *mut CameraSpacePoint) -> HRESULT {
    if !out.is_null() {
        let z = (depth_mm as f32) * 0.001;
        *out = CameraSpacePoint { x: (dp.x - 254.878) * z / 365.456, y: (205.395 - dp.y) * z / 365.456, z };
    }
    S_OK
}
unsafe extern "system" fn cm_depth_to_color(_: *mut c_void, dp: Point2F, _depth_mm: u16, out: *mut Point2F) -> HRESULT {
    if !out.is_null() {
        *out = Point2F { x: dp.x * (1920.0 / 512.0), y: dp.y * (1080.0 / 424.0) };
    }
    S_OK
}
fn coord_mapper_vtbl() -> &'static [usize; 32] {
    static V: std::sync::OnceLock<[usize; 32]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [cm_noop as usize; 32];
        s[0] = any_src_qi as usize;
        s[1] = static_add_ref as usize;
        s[2] = static_release as usize;
        s[3] = stub_get_iids as usize;
        s[4] = ks_class_name as usize;
        s[5] = stub_get_trust as usize;
        s[6] = ks_add_event as usize;
        s[7] = ks_remove_event as usize;
        s[8] = cm_cam_to_depth as usize;
        s[9] = cm_cam_to_color as usize;
        s[10] = cm_depth_to_cam as usize;
        s[11] = cm_depth_to_color as usize;
        s
    })
}

// Generic fallback stub for AudioSource / MultiSourceFrameReader
#[repr(C)]
struct GenericKinectObj { vtbl: *const [usize; 32] }
fn generic_kinect_vtbl() -> &'static [usize; 32] {
    static V: std::sync::OnceLock<[usize; 32]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [cm_noop as usize; 32];
        s[0] = any_src_qi as usize;
        s[1] = static_add_ref as usize;
        s[2] = static_release as usize;
        s[3] = stub_get_iids as usize;
        s[4] = ks_class_name as usize;
        s[5] = stub_get_trust as usize;
        s
    })
}
unsafe extern "system" fn ks_unique_id(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("UCL-TRINITYX360-XMP1"); }
    S_OK
}
unsafe extern "system" fn ks_capabilities(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 1; } // Vision
    S_OK
}

// BodyFrameSource methods
unsafe extern "system" fn bs_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IBODY_FRAME_SOURCE || g == IID_IAGILE_OBJECT {
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn bs_is_active(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}
unsafe extern "system" fn bs_body_count(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = KINECT_MAX_BODIES as i32; }
    S_OK
}
unsafe extern "system" fn bs_open_reader(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let r = Box::into_raw(Box::new(BodyReaderObj {
        vtbl: &BODY_READER_VTBL,
        refs: AtomicU32::new(1),
        paused: AtomicBool::new(false),
        last_seq: AtomicU64::new(0),
    }));
    *out = r as *mut c_void;
    S_OK
}
unsafe extern "system" fn bs_get_sensor(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    ks_get_default(ptr::null_mut(), out)
}
unsafe extern "system" fn bs_override_hand(_: *mut c_void, _: u64) -> HRESULT { S_OK }
unsafe extern "system" fn bs_override_replace_hand(_: *mut c_void, _: u64, _: u64) -> HRESULT { S_OK }

// BodyFrameReader methods
unsafe extern "system" fn br_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IBODY_FRAME_READER || g == IID_IAGILE_OBJECT {
        br_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn br_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut BodyReaderObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn br_release(this: *mut c_void) -> u32 {
    let obj = this as *mut BodyReaderObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn br_get_paused(this: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() {
        *out = (*(this as *mut BodyReaderObj)).paused.load(Ordering::Acquire) as u8;
    }
    S_OK
}
unsafe extern "system" fn br_set_paused(this: *mut c_void, val: u8) -> HRESULT {
    (*(this as *mut BodyReaderObj)).paused.store(val != 0, Ordering::Release);
    S_OK
}
unsafe extern "system" fn br_get_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    ks_get_body_source(ptr::null_mut(), out)
}
unsafe extern "system" fn br_acquire_latest(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let reader = &*(this as *mut BodyReaderObj);
    if reader.paused.load(Ordering::Acquire) {
        *out = ptr::null_mut();
        return E_PENDING;
    }
    let mut st = motion_state().lock().unwrap();
    let fresh = st
        .latest
        .received_at
        .is_some_and(|t| t.elapsed() < Duration::from_millis(500));
    let tracked = fresh && st.latest.tracked;
    let joints = xmp1_to_kinect_v2_joints(&st.latest);
    let rel_time = (st.started_at.elapsed().as_nanos() / 100) as i64;
    let tid = if tracked { (st.latest.session as u64).max(1) } else { 0 };
    st.guest_frames += 1;
    if tracked {
        st.guest_bodies += 1;
    }
    drop(st);

    let frame = Box::into_raw(Box::new(BodyFrameObj {
        vtbl: &BODY_FRAME_VTBL,
        closable_vtbl: &BODY_FRAME_CLOSABLE_VTBL,
        refs: AtomicU32::new(1),
        rel_time_100ns: rel_time,
        tracked,
        tracking_id: tid,
        joints,
    }));
    *out = frame as *mut c_void;
    S_OK
}

// BodyFrame methods
unsafe extern "system" fn bf_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut BodyFrameObj;
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IBODY_FRAME || g == IID_IAGILE_OBJECT {
        bf_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    if g == IID_ICLOSABLE {
        bf_add_ref(this);
        *ppv = &mut (*obj).closable_vtbl as *mut *const ClosableVtbl as *mut c_void;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn bf_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut BodyFrameObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn bf_release(this: *mut c_void) -> u32 {
    let obj = this as *mut BodyFrameObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe fn bf_from_closable(this: *mut c_void) -> *mut BodyFrameObj {
    (this as *mut u8).sub(std::mem::offset_of!(BodyFrameObj, closable_vtbl)) as *mut BodyFrameObj
}
unsafe extern "system" fn bf_close_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    bf_qi(bf_from_closable(this) as *mut c_void, riid, ppv)
}
unsafe extern "system" fn bf_close_add_ref(this: *mut c_void) -> u32 {
    bf_add_ref(bf_from_closable(this) as *mut c_void)
}
unsafe extern "system" fn bf_close_release(this: *mut c_void) -> u32 {
    bf_release(bf_from_closable(this) as *mut c_void)
}
unsafe extern "system" fn bf_close(_: *mut c_void) -> HRESULT { S_OK }

/// Populates an `IVector<Body>` (standard WinRT `IVector<T>` vtable:
/// 6=GetAt, 7=get_Size, 8=GetView, 9=IndexOf, 10=SetAt, 11=InsertAt, 12=RemoveAt, 13=Append, 14=RemoveAtEnd, 15=Clear)
unsafe extern "system" fn bf_get_and_refresh(this: *mut c_void, bodies_vec: *mut c_void) -> HRESULT {
    if bodies_vec.is_null() {
        return E_POINTER;
    }
    let frame = &*(this as *mut BodyFrameObj);
    let vtbl = *(bodies_vec as *const *const usize);
    let get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
        std::mem::transmute(*vtbl.add(7));
    let set_at: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> HRESULT =
        std::mem::transmute(*vtbl.add(10));
    let append: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT =
        std::mem::transmute(*vtbl.add(13));
    let mut size: u32 = 0;
    let _ = get_size(bodies_vec, &mut size);
    for i in 0..KINECT_MAX_BODIES {
        let b = Box::into_raw(Box::new(BodyObj {
            vtbl: &BODY_VTBL,
            refs: AtomicU32::new(1),
            tracked: i == 0 && frame.tracked,
            tracking_id: if i == 0 { frame.tracking_id } else { 0 },
            joints: frame.joints,
        }));
        if (i as u32) < size {
            let _ = set_at(bodies_vec, i as u32, b as *mut c_void);
        } else {
            let _ = append(bodies_vec, b as *mut c_void);
        }
        body_release(b as *mut c_void);
    }
    S_OK
}
unsafe extern "system" fn bf_body_count(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = KINECT_MAX_BODIES as i32; }
    S_OK
}
unsafe extern "system" fn bf_floor_clip_plane(_: *mut c_void, out: *mut Vector4) -> HRESULT {
    if !out.is_null() {
        *out = Vector4 { x: 0.0, y: 1.0, z: 0.0, w: SENSOR_HEIGHT_M };
    }
    S_OK
}
unsafe extern "system" fn bf_relative_time(this: *mut c_void, out: *mut i64) -> HRESULT {
    if !out.is_null() { *out = (*(this as *mut BodyFrameObj)).rel_time_100ns; }
    S_OK
}
unsafe extern "system" fn bf_get_source(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    ks_get_body_source(ptr::null_mut(), out)
}

// JointMapView methods
unsafe extern "system" fn jmv_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IAGILE_OBJECT {
        jmv_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    // Accept parameterized IMapView<JointType, Joint> QI directly
    jmv_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn jmv_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut JointMapViewObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn jmv_release(this: *mut c_void) -> u32 {
    let obj = this as *mut JointMapViewObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn jmv_lookup(this: *mut c_void, key: i32, out: *mut KinectJoint) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let idx = key as usize;
    if idx >= KINECT_V2_JOINTS {
        return E_BOUNDS;
    }
    *out = (*(this as *mut JointMapViewObj)).joints[idx];
    S_OK
}
unsafe extern "system" fn jmv_size(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = KINECT_V2_JOINTS as u32; }
    S_OK
}
unsafe extern "system" fn jmv_has_key(_: *mut c_void, key: i32, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = ((key as usize) < KINECT_V2_JOINTS) as u8; }
    S_OK
}
unsafe extern "system" fn jmv_split(_: *mut c_void, a: *mut *mut c_void, b: *mut *mut c_void) -> HRESULT {
    if !a.is_null() { *a = ptr::null_mut(); }
    if !b.is_null() { *b = ptr::null_mut(); }
    S_OK
}

// Body methods
unsafe extern "system" fn body_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IBODY || g == IID_IAGILE_OBJECT {
        body_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn body_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut BodyObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn body_release(this: *mut c_void) -> u32 {
    let obj = this as *mut BodyObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn body_get_joints(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *mut BodyObj);
    let view = Box::into_raw(Box::new(JointMapViewObj {
        vtbl: &JOINT_MAP_VIEW_VTBL,
        refs: AtomicU32::new(1),
        joints: obj.joints,
    }));
    *out = view as *mut c_void;
    S_OK
}
unsafe extern "system" fn body_get_null_map(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    S_OK
}
unsafe extern "system" fn body_get_engaged(this: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = if (*(this as *mut BodyObj)).tracked { 3 } else { 0 }; }
    S_OK
}
unsafe extern "system" fn body_get_hand_state(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 2; } // Open
    S_OK
}
unsafe extern "system" fn body_get_hand_conf(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 1; } // High
    S_OK
}
unsafe extern "system" fn body_get_clipped(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}
unsafe extern "system" fn body_get_tracking_id(this: *mut c_void, out: *mut u64) -> HRESULT {
    if !out.is_null() { *out = (*(this as *mut BodyObj)).tracking_id; }
    S_OK
}
unsafe extern "system" fn body_get_is_tracked(this: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = (*(this as *mut BodyObj)).tracked as u8; }
    S_OK
}
unsafe extern "system" fn body_get_is_restricted(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}
unsafe extern "system" fn body_get_lean(_: *mut c_void, out: *mut [f32; 2]) -> HRESULT {
    if !out.is_null() { *out = [0.0, 0.0]; }
    S_OK
}
unsafe extern "system" fn body_get_lean_state(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}

// ---------------------------------------------------------------------------------------
// Entry point called by era_winrt
// ---------------------------------------------------------------------------------------

pub unsafe fn get_activation_factory(
    class_name: &str,
    riid: &Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    match class_name {
        "Windows.Kinect.KinectSensor" => {
            ensure_xmp1_receiver();
            ks_statics_qi(&KINECT_STATICS as *const _ as *mut c_void, riid, ppv)
        }
        _ => {
            crate::xlog_warn!("kinect: unhandled WinRT class '{class_name}' ({riid})");
            *ppv = ptr::null_mut();
            REGDB_E_CLASSNOTREG
        }
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;

    #[test]
    fn xmp1_packet_roundtrip_and_25_joint_expansion() {
        let mut pkt = [0u8; XMP1_BYTES];
        pkt[0..4].copy_from_slice(XMP1_MAGIC);
        pkt[4..8].copy_from_slice(&42u32.to_le_bytes());
        pkt[8..12].copy_from_slice(&7u32.to_le_bytes());
        pkt[12..16].copy_from_slice(&1u32.to_le_bytes());
        // ShoulderLeft = idx 4: (-0.2, 0.4, 0.0, 0.9)
        let write_j = |buf: &mut [u8], idx: usize, x: f32, y: f32, z: f32, c: f32| {
            let b = 16 + idx * 16;
            buf[b..b + 4].copy_from_slice(&x.to_le_bytes());
            buf[b + 4..b + 8].copy_from_slice(&y.to_le_bytes());
            buf[b + 8..b + 12].copy_from_slice(&z.to_le_bytes());
            buf[b + 12..b + 16].copy_from_slice(&c.to_le_bytes());
        };
        write_j(&mut pkt, 4, -0.2, 0.4, 0.0, 0.9);
        write_j(&mut pkt, 8, 0.2, 0.4, 0.0, 0.9);
        write_j(&mut pkt, 6, -0.3, 0.1, 0.0, 0.8);
        write_j(&mut pkt, 7, -0.4, 0.0, 0.0, 0.8);

        let pose = parse_xmp1(&pkt).expect("valid XMP1 packet");
        assert_eq!(pose.sequence, 42);
        assert_eq!(pose.session, 7);
        assert!(pose.tracked);

        let j25 = xmp1_to_kinect_v2_joints(&pose);
        // SpineShoulder (20) should be centered at x=0.0, y=0.4 + 0.1 = 0.5, z=2.5
        assert!((j25[20].position.x - 0.0).abs() < 1e-5);
        assert!((j25[20].position.y - 0.5).abs() < 1e-5);
        assert!((j25[20].position.z - 2.5).abs() < 1e-5);
        assert_eq!(j25[20].tracking_state, 2);
        // HandTipLeft (21) extrapolated past HandLeft (7)
        assert!(j25[21].position.x > j25[7].position.x);
    }
}
