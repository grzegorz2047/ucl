//! Which of the PC's processors stands for which console core, for the 32-bit emulator titles.
//!
//! The console's cores are all alike. The emulator pins its threads by number, and its
//! drawing thread and guest threads have fixed numbers. On a PC with fast and slow cores the
//! numbers alone decide who gets a fast one: with four fast cores first, the drawing thread
//! sits on a slow core while threads that mostly wait in a loop keep the fast ones.
//!
//! The order is a permutation, so cores that differ stay different: the emulator's scheduler
//! relies on which threads share a core. `UCL_CORE_ORDER=0` keeps the plain numbers.

use super::*;
use std::ffi::OsString;
use std::sync::OnceLock;
use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};

/// Console cores, those that need a fast one most first: the drawing thread's, the guest
/// threads', and last the ones whose threads mostly wait in a loop.
const NEED: [usize; 7] = [5, 4, 0, 2, 6, 3, 1];

/// `order[n]` is the processor for console core `n`. `class[p]` is the speed class of the PC's
/// processor `p` (higher is faster), or None if the process may not use it.
/// None: the plain numbers are as good, or do not all exist.
pub(super) fn order_for(class: &[Option<u8>]) -> Option<Vec<usize>> {
    let fastest = class.iter().flatten().max()?;
    let fast = |p: usize| class[p].as_ref() == Some(fastest);
    if NEED.iter().any(|&n| class.get(n).copied().flatten().is_none()) {
        return None;
    }
    let mut order: Vec<usize> = (0..class.len()).collect();
    for (i, &n) in NEED.iter().enumerate() {
        if fast(order[n]) {
            continue;
        }
        // A fast processor no console core stands for, or that of the core that needs it least.
        let free = (NEED.len()..class.len()).find(|&m| fast(order[m]));
        let Some(m) = free.or_else(|| NEED[i + 1..].iter().rev().copied().find(|&m| fast(order[m]))) else { break };
        order.swap(n, m);
    }
    order.iter().enumerate().any(|(n, &p)| n != p).then_some(order)
}

/// The mask of processors for a mask of console cores, or the way `back`.
pub(super) fn reorder(mask: usize, order: &[usize], back: bool) -> usize {
    (0..usize::BITS as usize).filter(|n| mask >> n & 1 != 0).fold(0, |m, n| {
        let to = if back { order.iter().position(|&p| p == n) } else { order.get(n).copied() };
        m | 1 << to.unwrap_or(n)
    })
}

/// The speed class of each processor the process may use.
fn classes() -> Vec<Option<u8>> {
    let allowed = system::process_affinity();
    let mut len = 0u32;
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut len, thr::GetCurrentProcess(), 0) };
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    let ok = unsafe {
        GetSystemCpuSetInformation(buf.as_mut_ptr().cast(), len, &mut len, thr::GetCurrentProcess(), 0) != 0
    };
    let mut class = Vec::new();
    let (base, mut at) = (buf.as_ptr().cast::<u8>(), 0usize);
    while ok && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= len as usize {
        let info = unsafe { base.add(at).cast::<SYSTEM_CPU_SET_INFORMATION>().read_unaligned() };
        if info.Size == 0 {
            break;
        }
        let set = unsafe { info.Anonymous.CpuSet };
        let p = set.LogicalProcessorIndex as usize;
        if info.Type == 0 && set.Group == 0 && p < usize::BITS as usize {
            if class.len() <= p {
                class.resize(p + 1, None);
            }
            class[p] = (allowed >> p & 1 != 0).then_some(set.EfficiencyClass);
        }
        at += info.Size as usize;
    }
    class
}

/// The order in use: the emulator's own, or in a helper process the one it was started with.
static ORDER: OnceLock<Option<Vec<usize>>> = OnceLock::new();
const CHILD_ORDER: &str = "UCL_ERA_CORE_ORDER";

fn order() -> Option<&'static [usize]> {
    if ORDER.get().is_none() && !era32::active() {
        return None;
    }
    ORDER.get_or_init(|| {
        if std::env::var("UCL_CORE_ORDER").ok().as_deref() == Some("0") {
            return None;
        }
        let class = classes();
        let order = order_for(&class);
        crate::xlog_info!("ERA: processor speed classes {class:?}, console cores on {order:?}");
        order
    }).as_deref()
}

/// The emulator tells its shader compiler which console core is idle, and that process pins
/// itself there: it has to mean the same processor.
pub(super) fn child_setting() -> Option<(OsString, OsString)> {
    let list: Vec<String> = order()?.iter().map(usize::to_string).collect();
    Some((CHILD_ORDER.into(), list.join(",").into()))
}

pub(super) fn init_child() {
    let Some(list) = std::env::var_os(CHILD_ORDER) else { return };
    std::env::remove_var(CHILD_ORDER);
    let order: Option<Vec<usize>> = list.to_str().and_then(|l| l.split(',').map(|n| n.parse().ok()).collect());
    let _ = ORDER.set(order);
}

/// `mask` as the emulator title gives it, for Windows. `allowed` are the processors the
/// process may use now (0: not known).
pub(super) fn for_windows(mask: usize, allowed: usize) -> usize {
    let moved = order().map_or(mask, |o| reorder(mask, o, false));
    // The process was limited to fewer processors since the order was made.
    if allowed != 0 && moved & !allowed != 0 { mask } else { moved }
}

/// A mask Windows returns, as the emulator title knows it.
pub(super) fn for_title(mask: usize) -> usize {
    order().map_or(mask, |o| reorder(mask, o, true))
}

/// A video decoder of the emulator titles pins its thread to the processor its caller runs on.
pub unsafe extern "system" fn GetCurrentProcessorNumber() -> u32 {
    let p = thr::GetCurrentProcessorNumber();
    order().and_then(|o| o.iter().position(|&n| n == p as usize)).map_or(p, |n| n as u32)
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;
    use crate::gpu::recomp::runner::{child_skip, run_child_test};

    /// Runs in its own process: the order is chosen once per process.
    #[test]
    fn a_helper_process_uses_the_order_it_was_started_with() {
        const NAME: &str = "hle::kernelx::core_order::tests::a_helper_process_uses_the_order_it_was_started_with";
        const CHILD: &str = "UCL_TEST_CORE_ORDER";
        if std::env::var_os(CHILD).is_none() {
            return run_child_test(NAME, CHILD, "the emulator's core order");
        }
        assert_eq!(child_setting(), None, "other titles keep the PC's numbers");
        assert_eq!(for_windows(0b1, 0), 0b1);
        let allowed = system::process_affinity();
        if allowed & 0b11 != 0b11 {
            child_skip("the process may not use processors 0 and 1");
        }
        std::env::set_var(CHILD_ORDER, "1,0");
        init_child();
        assert!(std::env::var_os(CHILD_ORDER).is_none());
        assert_eq!(child_setting(), Some((CHILD_ORDER.into(), "1,0".into())));
        unsafe {
            let me = thr::GetCurrentThread();
            assert_eq!(SetThreadAffinityMask(me, 0b01), for_title(allowed));
            assert_eq!(thr::GetCurrentProcessorNumber(), 1);
            assert_eq!(GetCurrentProcessorNumber(), 0);
            assert_eq!(SetThreadAffinityMask(me, 0b10), 0b01, "the title gets its own mask back");
            assert_eq!(thr::GetCurrentProcessorNumber(), 0);
            let (mut group, mut before): (GROUP_AFFINITY, GROUP_AFFINITY) = (std::mem::zeroed(), std::mem::zeroed());
            group.Mask = 0b01;
            assert_eq!(SetThreadGroupAffinity(me, &group, &mut before), 1);
            assert_eq!((before.Mask, thr::GetCurrentProcessorNumber()), (0b10, 1));
        }
        // limited to processor 0 since: the mask stays one Windows takes
        assert_eq!(for_windows(0b01, 0b01), 0b01);
    }
}
