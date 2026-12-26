//! Diagnostic recorder for BVH builder/rehydration compute dispatches (`UCL_BVH_DISPATCH_LOG=1`).
//!
//! Disabled by default. When enabled:
//! 1. Recognizes five compute shader containers by their 16-byte DXBC header digest when pipelines
//!    are created (both stand-ins and resolved/translated pipelines).
//! 2. At each compute dispatch (direct or indirect), snapshots user SGPRs and root arguments under
//!    the command-list lock, then records `ms`, `frame`, `shader`, `groups`, SGPRs/root args, and
//!    (for the rehydration pair) a guarded CPU read of the source header's first 16 dwords into a
//!    fixed 65,536-entry ring buffer without holding command-list locks or waiting on the GPU.
//! 3. Writes the ring buffer to `bvh-dispatches.txt` during crash reporting.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

use super::sharded::Sharded;

/// Number of most recent BVH dispatches retained in the ring buffer.
pub const RING_CAP: usize = 65_536;

/// Maximum user SGPR dwords captured per dispatch.
pub const MAX_SGPRS: usize = 16;

/// Maximum root-argument dwords captured per dispatch (covers all 25 dwords of rehydration).
pub const MAX_ROOT_ARGS: usize = 28;

const BOX32_REHYDRATION_DIGEST: [u8; 16] = [
    0xba, 0x30, 0x55, 0x38, 0xe2, 0x8d, 0x41, 0x4c, 0xaf, 0x39, 0xa5, 0x1a, 0x4b, 0xc2, 0xf3, 0x08,
];
const BOX16_REHYDRATION_DIGEST: [u8; 16] = [
    0xd6, 0x35, 0x3b, 0xf6, 0xdf, 0x15, 0xff, 0x8e, 0xc4, 0xaa, 0xae, 0xc1, 0x0d, 0xbf, 0x39, 0x74,
];
const PT_CONSTRUCT_BVH4_DIGEST: [u8; 16] = [
    0xa2, 0x77, 0x2e, 0xb4, 0xa7, 0x0a, 0x67, 0x75, 0x72, 0xaf, 0xcf, 0x08, 0x3e, 0x79, 0x51, 0x49,
];
const CONSTRUCT_BVH4_DIGEST: [u8; 16] = [
    0x2b, 0x08, 0x29, 0x33, 0x94, 0x44, 0xbe, 0x30, 0xd9, 0x0a, 0xb6, 0x25, 0x03, 0x83, 0x12, 0x67,
];
const PT_WRITE_OFFLINE_PARTITION_DIGEST: [u8; 16] = [
    0xe8, 0xb6, 0xee, 0x93, 0x50, 0x73, 0x1c, 0x63, 0x40, 0xb3, 0xf6, 0x7b, 0x7b, 0xf9, 0x43, 0x9f,
];

/// Identified BVH parent-pointer compute shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BvhShader {
    Box32Rehydration,
    Box16Rehydration,
    PtConstructBvh4,
    ConstructBvh4,
    PtWriteOfflinePartition,
}

impl BvhShader {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Box32Rehydration => "Box32Rehydration",
            Self::Box16Rehydration => "Box16Rehydration",
            Self::PtConstructBvh4 => "PT_ConstructBVH4",
            Self::ConstructBvh4 => "ConstructBVH4",
            Self::PtWriteOfflinePartition => "PT_WriteOfflinePartition",
        }
    }

    pub const fn is_rehydration(self) -> bool {
        matches!(self, Self::Box32Rehydration | Self::Box16Rehydration)
    }
}

/// Match a DXBC container's 16-byte header digest (`bytes[4..20]`) against the five BVH shaders.
pub fn recognize_container(bytes: &[u8]) -> Option<BvhShader> {
    if bytes.len() < 20 || &bytes[0..4] != b"DXBC" {
        return None;
    }
    let digest: [u8; 16] = bytes[4..20].try_into().ok()?;
    match digest {
        BOX32_REHYDRATION_DIGEST => Some(BvhShader::Box32Rehydration),
        BOX16_REHYDRATION_DIGEST => Some(BvhShader::Box16Rehydration),
        PT_CONSTRUCT_BVH4_DIGEST => Some(BvhShader::PtConstructBvh4),
        CONSTRUCT_BVH4_DIGEST => Some(BvhShader::ConstructBvh4),
        PT_WRITE_OFFLINE_PARTITION_DIGEST => Some(BvhShader::PtWriteOfflinePartition),
        _ => None,
    }
}

/// Whether `UCL_BVH_DISPATCH_LOG=1` is set (default off).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_BVH_DISPATCH_LOG").is_ok_and(|v| v.trim() == "1"))
}

static PSO_SHADERS: Sharded<BvhShader> = Sharded::new();

/// Associate a pipeline handle (stand-in or resolved) with a recognized BVH shader.
pub(in crate::hle::d3d12x) fn note_pso(pso: usize, cs: &[u8]) {
    if pso == 0 || !enabled() {
        return;
    }
    if let Some(shader) = recognize_container(cs) {
        PSO_SHADERS.insert(pso, shader);
    }
}

/// Remove a destroyed pipeline handle so reused addresses do not inherit stale tags.
pub(in crate::hle::d3d12x) fn forget_pso(pso: usize) {
    if pso == 0 || !enabled() {
        return;
    }
    PSO_SHADERS.remove(pso);
}

/// Look up whether the resolved or original pipeline handle matches a tracked BVH shader.
pub(in crate::hle::d3d12x) fn lookup_pso(original: usize, resolved: usize) -> Option<BvhShader> {
    if resolved != 0 {
        if let Some(shader) = PSO_SHADERS.get(resolved) {
            return Some(shader);
        }
    }
    if original != 0 && original != resolved {
        return PSO_SHADERS.get(original);
    }
    None
}

/// Stack-copied dispatch register snapshot taken while holding the command-list bind lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct DispatchSnapshot {
    pub sgprs: [u32; MAX_SGPRS],
    pub sgpr_count: u8,
    pub root_args: [u32; MAX_ROOT_ARGS],
    pub root_arg_count: u8,
    /// `IO_THREAD_LIMIT` along x as the program gets it (0: none)
    pub thread_limit: u32,
}

impl DispatchSnapshot {
    pub(in crate::hle::d3d12x) fn capture(io: &[u32], user_sgprs: Option<u32>, args: &[u8]) -> Self {
        let mut sgprs = [0u32; MAX_SGPRS];
        let want_sgprs = user_sgprs.unwrap_or(MAX_SGPRS as u32).clamp(4, MAX_SGPRS as u32) as usize;
        let sgpr_count = want_sgprs.min(io.len());
        sgprs[..sgpr_count].copy_from_slice(&io[..sgpr_count]);

        let mut root_args = [0u32; MAX_ROOT_ARGS];
        let arg_words = (args.len() / 4).min(MAX_ROOT_ARGS);
        for (i, slot) in root_args[..arg_words].iter_mut().enumerate() {
            let off = i * 4;
            *slot = u32::from_le_bytes([args[off], args[off + 1], args[off + 2], args[off + 3]]);
        }

        Self {
            sgprs,
            sgpr_count: sgpr_count as u8,
            root_args,
            root_arg_count: arg_words as u8,
            thread_limit: io.get(crate::gpu::recomp::IO_THREAD_LIMIT[0]).copied().unwrap_or(0),
        }
    }

    /// Rehydration root slot 1 (`u0`, source buffer) at byte offset `0x4c` (dwords 19..20).
    pub(in crate::hle::d3d12x) fn rehydration_src_va(&self) -> u64 {
        pair_u64(&self.root_args, self.root_arg_count, 19)
    }
}

fn pair_u64(args: &[u32], count: u8, idx: usize) -> u64 {
    if count as usize >= idx + 2 {
        (args[idx] as u64) | ((args[idx + 1] as u64) << 32)
    } else {
        0
    }
}

/// CPU-visible first 16 dwords of a rehydration source header captured without GPU waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SrcHeader {
    NotApplicable,
    Readable {
        src_va: u64,
        cpu_va: u64,
        words: [u32; 16],
    },
    Unmapped {
        src_va: u64,
        cpu_va: u64,
        reason: &'static str,
    },
}

const SRC_HEADER_BYTES: usize = 16 * std::mem::size_of::<u32>();

/// Guarded read of 16 dwords at `src_va` (resolving GPU view windows without committing lazy pages).
pub fn read_rehydration_src_header(src_va: u64) -> SrcHeader {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS,
    };

    if src_va == 0 {
        return SrcHeader::Unmapped { src_va: 0, cpu_va: 0, reason: "zero" };
    }
    let cpu_va = if super::gpu_view_demand::is_view(src_va) {
        match super::gpu_view_demand::cpu_run(src_va, SRC_HEADER_BYTES as u64) {
            Some(c) if c != 0 => c,
            _ => return SrcHeader::Unmapped { src_va, cpu_va: 0, reason: "view_unmapped" },
        }
    } else {
        src_va
    };
    let Some(end) = (cpu_va as usize).checked_add(SRC_HEADER_BYTES) else {
        return SrcHeader::Unmapped { src_va, cpu_va, reason: "overflow" };
    };
    if crate::hle::kernelx::lazy::sparse_any(cpu_va as usize, SRC_HEADER_BYTES) {
        return SrcHeader::Unmapped { src_va, cpu_va, reason: "lazy_uncommitted" };
    }

    let mut cur = cpu_va as usize;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe {
            VirtualQuery(
                cur as *const core::ffi::c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0
            || mbi.State != MEM_COMMIT
            || mbi.Protect == 0
            || mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
            || mbi.RegionSize == 0
        {
            return SrcHeader::Unmapped { src_va, cpu_va, reason: "not_committed" };
        }
        let Some(region_end) = (mbi.BaseAddress as usize).checked_add(mbi.RegionSize) else {
            return SrcHeader::Unmapped { src_va, cpu_va, reason: "not_committed" };
        };
        if region_end <= cur {
            return SrcHeader::Unmapped { src_va, cpu_va, reason: "not_committed" };
        }
        cur = region_end;
    }

    let mut words = [0u32; 16];
    for (i, slot) in words.iter_mut().enumerate() {
        *slot = unsafe { std::ptr::read_unaligned((cpu_va as *const u32).add(i)) };
    }
    SrcHeader::Readable { src_va, cpu_va, words }
}

/// One recorded BVH compute dispatch entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub ms: u64,
    pub frame: u64,
    pub shader: BvhShader,
    pub groups: Option<[u32; 3]>,
    pub sgprs: [u32; MAX_SGPRS],
    pub sgpr_count: u8,
    pub root_args: [u32; MAX_ROOT_ARGS],
    pub root_arg_count: u8,
    pub src_header: SrcHeader,
}

/// Fixed-capacity ring buffer of recent BVH compute dispatches.
pub struct DispatchRing {
    cap: usize,
    entries: VecDeque<Record>,
    dropped: u64,
}

impl DispatchRing {
    pub fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), entries: VecDeque::new(), dropped: 0 }
    }

    pub fn push(&mut self, rec: Record) {
        if self.entries.len() >= self.cap {
            self.entries.pop_front();
            self.dropped = self.dropped.saturating_add(1);
        }
        self.entries.push_back(rec);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    pub fn format_text(&self, now_ms: u64) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "{} dispatches ({} dropped, cap {})", self.entries.len(), self.dropped, self.cap);
        for rec in &self.entries {
            let ago = now_ms.saturating_sub(rec.ms);
            let _ = write!(out, "t={}ms ({ago}ms ago) frame={} shader={} ", rec.ms, rec.frame, rec.shader.name());
            match rec.groups {
                Some([x, y, z]) => {
                    let _ = write!(out, "groups={x}x{y}x{z} ");
                }
                None => {
                    let _ = write!(out, "groups=indirect ");
                }
            }
            write_hex_list(&mut out, "sgprs", &rec.sgprs[..rec.sgpr_count as usize]);
            out.push(' ');
            write_hex_list(&mut out, "args", &rec.root_args[..rec.root_arg_count as usize]);
            if rec.shader.is_rehydration() {
                let s8 = if rec.root_arg_count >= 1 { rec.root_args[0] } else { 0 };
                let s9 = if rec.root_arg_count >= 2 { rec.root_args[1] } else { 0 };
                let s10 = if rec.root_arg_count >= 3 { rec.root_args[2] } else { 0 };
                let s11 = if rec.root_arg_count >= 4 { rec.root_args[3] } else { 0 };
                let src = pair_u64(&rec.root_args, rec.root_arg_count, 19);
                let dst = pair_u64(&rec.root_args, rec.root_arg_count, 21);
                let _ = write!(
                    out,
                    " s8={s8:#x} s9={s9:#x} s10={s10:#x} s11={s11:#x} src={src:#x} dst={dst:#x}"
                );
                match rec.src_header {
                    SrcHeader::Readable { cpu_va, words, .. } => {
                        let _ = write!(
                            out,
                            " hdr(cpu={cpu_va:#x} magic={:#x} h52={:#x} h56={:#x} ",
                            words[0], words[13], words[14]
                        );
                        write_hex_list(&mut out, "w", &words);
                        out.push(')');
                    }
                    SrcHeader::Unmapped { src_va, cpu_va, reason } => {
                        let _ = write!(out, " hdr(unmapped src={src_va:#x} cpu={cpu_va:#x} reason={reason})");
                    }
                    SrcHeader::NotApplicable => {}
                }
            }
            out.push('\n');
        }
        out
    }
}

fn write_hex_list(out: &mut String, label: &str, vals: &[u32]) {
    let _ = write!(out, "{label}=[");
    for (i, v) in vals.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        let _ = write!(out, "{v:#x}");
    }
    out.push(']');
}

mod check;

static RING: Mutex<Option<DispatchRing>> = Mutex::new(None);

/// Record a BVH compute dispatch outside command-list locks.
pub(in crate::hle::d3d12x) fn record_dispatch(
    shader: BvhShader,
    groups: Option<[u32; 3]>,
    snap: DispatchSnapshot,
) {
    let ms = crate::hle::kernelx::page_log::now_ms();
    let frame = super::present::activity().0;
    let src_header = if shader.is_rehydration() {
        read_rehydration_src_header(snap.rehydration_src_va())
    } else {
        SrcHeader::NotApplicable
    };
    let rec = Record {
        ms,
        frame,
        shader,
        groups,
        sgprs: snap.sgprs,
        sgpr_count: snap.sgpr_count,
        root_args: snap.root_args,
        root_arg_count: snap.root_arg_count,
        src_header,
    };
    check::note(&rec, snap.thread_limit);
    RING.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(|| DispatchRing::new(RING_CAP))
        .push(rec);
}

/// For a crash report: write the ring buffer as text to `file`, returning the record count.
/// Returns `Some(Ok(0))` without creating a file when no dispatches were recorded, and `None`
/// when the ring lock is busy.
pub(crate) fn write_to(file: &std::path::Path) -> Option<Result<usize, std::io::ErrorKind>> {
    let g = RING.try_lock().ok()?;
    let Some(ring) = g.as_ref() else { return Some(Ok(0)) };
    if ring.is_empty() {
        return Some(Ok(0));
    }
    let text = ring.format_text(crate::hle::kernelx::page_log::now_ms());
    let count = ring.len();
    drop(g);
    Some(std::fs::write(file, &text).map(|_| count).map_err(|e| e.kind()))
}

#[cfg(all(test, feature = "t-d3d12x-bind-pso"))]
mod tests {
    use super::*;

    fn make_dxbc(digest: [u8; 16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(24);
        bytes.extend_from_slice(b"DXBC");
        bytes.extend_from_slice(&digest);
        bytes.extend_from_slice(&[0u8; 4]);
        bytes
    }

    #[test]
    fn recognizes_all_five_bvh_containers_and_rejects_others() {
        assert_eq!(recognize_container(&make_dxbc(BOX32_REHYDRATION_DIGEST)), Some(BvhShader::Box32Rehydration));
        assert_eq!(recognize_container(&make_dxbc(BOX16_REHYDRATION_DIGEST)), Some(BvhShader::Box16Rehydration));
        assert_eq!(recognize_container(&make_dxbc(PT_CONSTRUCT_BVH4_DIGEST)), Some(BvhShader::PtConstructBvh4));
        assert_eq!(recognize_container(&make_dxbc(CONSTRUCT_BVH4_DIGEST)), Some(BvhShader::ConstructBvh4));
        assert_eq!(
            recognize_container(&make_dxbc(PT_WRITE_OFFLINE_PARTITION_DIGEST)),
            Some(BvhShader::PtWriteOfflinePartition)
        );

        let mut bad_magic = make_dxbc(BOX32_REHYDRATION_DIGEST);
        bad_magic[0] = b'X';
        assert_eq!(recognize_container(&bad_magic), None);
        assert_eq!(recognize_container(&make_dxbc(BOX32_REHYDRATION_DIGEST)[..19]), None);
        assert_eq!(recognize_container(&make_dxbc([0xaa; 16])), None);
    }

    #[test]
    fn ring_wraps_at_capacity_and_formats_text() {
        let mut ring = DispatchRing::new(2);
        assert!(ring.is_empty());

        let mut args1 = [0u32; MAX_ROOT_ARGS];
        args1[0] = 0x10;
        args1[1] = 0x400;
        args1[2] = 0x80;
        args1[3] = 1;
        args1[19] = 0x1000;
        args1[20] = 0x20;
        args1[21] = 0x2000;
        args1[22] = 0x20;
        let mut hdr = [0u32; 16];
        hdr[0] = 0x8102_0006;
        hdr[13] = 0x100;
        hdr[14] = 0xffff_ff40;

        let mut sgprs = [0u32; MAX_SGPRS];
        sgprs[0] = 0xaa;
        sgprs[1] = 0xbb;
        sgprs[2] = 0xcc;
        sgprs[3] = 0xdd;

        // First record will be evicted when the third is pushed.
        ring.push(Record {
            ms: 100,
            frame: 1,
            shader: BvhShader::PtConstructBvh4,
            groups: Some([1, 1, 1]),
            sgprs,
            sgpr_count: 4,
            root_args: [0u32; MAX_ROOT_ARGS],
            root_arg_count: 4,
            src_header: SrcHeader::NotApplicable,
        });
        ring.push(Record {
            ms: 200,
            frame: 2,
            shader: BvhShader::Box32Rehydration,
            groups: Some([4, 2, 1]),
            sgprs,
            sgpr_count: 4,
            root_args: args1,
            root_arg_count: 25,
            src_header: SrcHeader::Readable {
                src_va: 0x20_0000_1000,
                cpu_va: 0x10_0000_1000,
                words: hdr,
            },
        });
        ring.push(Record {
            ms: 250,
            frame: 3,
            shader: BvhShader::Box16Rehydration,
            groups: None,
            sgprs,
            sgpr_count: 4,
            root_args: [0u32; MAX_ROOT_ARGS],
            root_arg_count: 25,
            src_header: SrcHeader::Unmapped {
                src_va: 0x3000,
                cpu_va: 0x3000,
                reason: "not_committed",
            },
        });

        assert_eq!(ring.len(), 2);
        assert_eq!(ring.dropped(), 1);
        let text = ring.format_text(300);
        assert!(text.starts_with("2 dispatches (1 dropped, cap 2)\n"), "{text}");
        assert!(!text.contains("PT_ConstructBVH4"), "oldest entry must be evicted: {text}");
        assert!(text.contains("t=200ms (100ms ago) frame=2 shader=Box32Rehydration groups=4x2x1 "), "{text}");
        assert!(text.contains("s8=0x10 s9=0x400 s10=0x80 s11=0x1 src=0x2000001000 dst=0x2000002000"), "{text}");
        assert!(text.contains("hdr(cpu=0x1000001000 magic=0x81020006 h52=0x100 h56=0xffffff40 w=["), "{text}");
        assert!(text.contains("t=250ms (50ms ago) frame=3 shader=Box16Rehydration groups=indirect "), "{text}");
        assert!(text.contains("hdr(unmapped src=0x3000 cpu=0x3000 reason=not_committed)"), "{text}");
    }

    #[test]
    fn guarded_header_read_handles_zero_unmapped_and_readable_memory() {
        assert_eq!(
            read_rehydration_src_header(0),
            SrcHeader::Unmapped { src_va: 0, cpu_va: 0, reason: "zero" }
        );
        assert!(matches!(
            read_rehydration_src_header(0x1000),
            SrcHeader::Unmapped { src_va: 0x1000, cpu_va: 0x1000, .. }
        ));
        let sample: [u32; 16] = std::array::from_fn(|i| 0x1000_0000 + i as u32);
        let addr = sample.as_ptr() as u64;
        assert_eq!(
            read_rehydration_src_header(addr),
            SrcHeader::Readable { src_va: addr, cpu_va: addr, words: sample }
        );
    }
}
