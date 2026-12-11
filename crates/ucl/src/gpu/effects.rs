//! What a console compute program can change outside itself, read from its code alone.
//!
//! A dispatch UCL does not run (its pipeline is still being built) leaves undone what the
//! program would have written. For memory that is dangerous: a culling pass writes the
//! counts and the arguments an `ExecuteIndirect` reads next, and without them the GPU is
//! given unbounded work. A program that writes nothing but images leaves a stale picture
//! and nothing else, so its dispatches can go on without it while the driver compiles it
//! (`hle::d3d12x::pso_async`).

use super::{rdna2, recomp, xbox};

/// The writes a program can make.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Effects {
    /// memory other programs, the CPU or indirect arguments may read: buffer / flat / global /
    /// scratch stores and atomics, and the global data share (append / consume counters, GWS)
    pub memory: bool,
    /// image stores and image atomics
    pub images: bool,
    /// instructions in the program
    pub instructions: usize,
}

fn update_writes(e: &mut Effects, d: &rdna2::Decoded) {
    let n = d.inst.name;
    let writes = n.contains("_STORE") || n.contains("_ATOMIC");
    match d.enc.name {
        "ENC_MIMG" => e.images |= writes,
        "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH" | "ENC_SMEM" => e.memory |= writes,
        // LDS is the group's own and gone after it; the global data share is not
        "ENC_DS" => {
            let gds = rdna2::field_value(d.enc, &d.words, "GDS").is_some_and(|v| v != 0);
            e.memory |= gds || n == "DS_APPEND" || n == "DS_CONSUME" || n == "DS_ORDERED_COUNT" || n.starts_with("DS_GWS_");
        }
        _ => {}
    }
}

fn analyze(code: &[u8], stop_on_memory: bool) -> Option<Effects> {
    let cap = if stop_on_memory { (code.len() / 6).min(256) } else { code.len() / 6 };
    let mut pcs = Vec::with_capacity(cap);
    let mut targets = Vec::new();
    let mut off = 0;
    // the whole program: code can follow an early terminator (a branch to it, or past it); what
    // does not decode (or S_CODE_END padding) after one is taken for trailing data, unless a
    // decoded branch still targets past it or the tail falls through into it
    let mut ended = false;
    let mut last_ok_end = false;
    let mut e = Effects::default();
    while off + 4 <= code.len() {
        let Ok(d) = rdna2::decode(&code[off..], off as u64) else {
            if ended {
                break;
            }
            return None;
        };
        if ended && d.inst.name == "S_CODE_END" {
            break;
        }
        if d.inst.name == "S_SETPC_B64" {
            return analyze_with_far_jumps(code, stop_on_memory);
        }
        if d.inst.flags & (rdna2::F_BRANCH | rdna2::F_INDIRECT) != 0 {
            targets.push(rdna2::branch_target(&d)?);
        }
        off += d.len;
        let term = d.inst.flags & rdna2::F_TERMINATOR != 0;
        ended |= term;
        last_ok_end = term || d.inst.name == "S_BRANCH";
        e.instructions += 1;
        update_writes(&mut e, &d);
        if stop_on_memory && e.memory {
            return None;
        }
        pcs.push(d.pc);
    }
    if !ended || !last_ok_end || !targets.iter().all(|t| pcs.binary_search(t).is_ok()) {
        return None;
    }
    Some(e)
}

fn analyze_with_far_jumps(code: &[u8], stop_on_memory: bool) -> Option<Effects> {
    // Keep early memory-writer rejection cheap even when an initial SETPC selects this slower
    // path; grow only if analysis actually has to retain the rest of a large shader.
    let cap = if stop_on_memory { (code.len() / 6).min(256) } else { code.len() / 6 };
    let mut insts = Vec::with_capacity(cap);
    let mut off = 0;
    let mut ended = false;
    let mut e = Effects::default();
    while off + 4 <= code.len() {
        let Ok(d) = rdna2::decode(&code[off..], off as u64) else {
            if ended {
                break;
            }
            return None;
        };
        if ended && d.inst.name == "S_CODE_END" {
            break;
        }
        off += d.len;
        ended |= d.inst.flags & rdna2::F_TERMINATOR != 0;
        e.instructions += 1;
        update_writes(&mut e, &d);
        if stop_on_memory && e.memory {
            return None;
        }
        insts.push(d);
    }
    if !ended {
        return None;
    }
    rdna2::resolve_far_jumps(&mut insts);
    let last = insts.last()?;
    if last.inst.flags & rdna2::F_TERMINATOR == 0 && last.inst.name != "S_BRANCH" && last.far_target.is_none() {
        return None;
    }
    for d in &insts {
        if d.inst.flags & (rdna2::F_BRANCH | rdna2::F_INDIRECT) != 0
            && rdna2::branch_target(d).is_none_or(|t| insts.binary_search_by_key(&t, |x| x.pc).is_err())
        {
            return None;
        }
    }
    Some(e)
}

/// The writes of the RDNA2 program `code` (one program, as `xbox::Fssm::programs` cuts it).
/// None when the program cannot be decoded through a terminator, falls through past decoded
/// code, contains an unresolved indirect transfer, or branches outside the decoded instructions.
pub fn of(code: &[u8]) -> Option<Effects> {
    analyze(code, false)
}

fn is_big_image_only_code(code: &[u8]) -> bool {
    code.len() >= BIG_CODE && analyze(code, true).is_some()
}

/// Console code a compute program needs to be `big`: 16 KiB, about 4 000 instructions. The
/// programs a retail title's world start waits on longest are 73 – 118 KiB each (22 – 172 s
/// apiece in an RDNA2 driver); what it runs every frame from its first one is far smaller.
pub const BIG_CODE: usize = 16 << 10;

/// Whether the compute shader `blob` is a big program whose only writes are to images: one a
/// title can do without for the frames its pipeline takes to build. False for anything that
/// cannot be read.
pub fn big_and_image_only(blob: &[u8]) -> bool {
    if let Some(f) = recomp::pso::fspx(blob) {
        return is_big_image_only_code(f.code);
    }
    let Some(sh) = xbox::parse(blob) else { return false };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6)) else { return false };
    if f.error.is_some() {
        return false;
    }
    let Some(p) = f.programs.first() else { return false };
    let Some(end) = p.offset.checked_add(p.len) else { return false };
    f.data.get(p.offset..end).is_some_and(is_big_image_only_code)
}

#[cfg(test)]
mod tests;
