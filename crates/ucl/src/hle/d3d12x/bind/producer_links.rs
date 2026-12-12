//! Optional evidence of direct root UAVs feeding later indirect commands.
//! Never skip work or relax a barrier on the strength of an address match.
use super::*;

pub(in crate::hle::d3d12x) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_INDIRECT_DEPENDENCIES").is_ok_and(|s| s.trim() == "1"))
}

fn word_address(range: Option<(usize, usize)>, off: u64) -> Option<u64> {
    let (base, bytes) = range?;
    let start = usize::try_from(off).ok()?;
    if start.checked_add(4)? > bytes { return None; }
    let va = base.checked_add(start)?;
    va.checked_add(3)?;
    (va != 0).then_some(va as u64)
}

pub(super) fn read_addresses(args: usize, off: u64, count: usize, count_off: u64) -> [Option<(u64, u8)>; 2] {
    let address = |raw, off| word_address(super::super::real::console_buffer(raw), off);
    [address(args, off).map(|p| (p, 1)), address(count, count_off).map(|p| (p, 2))]
}

#[derive(Default)]
pub(in crate::hle::d3d12x) struct Reads(Vec<(usize, u64, u8)>);

fn matching_roles(reads: &[(usize, u64, u8)], index: usize, va: u64) -> u8 {
    reads.iter().filter(|&&(before, p, _)| before > index && va != 0 && p == va)
        .fold(0, |bits, &(_, _, role)| bits | role)
}

impl Reads {
    pub(in crate::hle::d3d12x) fn report(&self, seg: *mut c_void, index: usize, ready: bool) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static TOTAL: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        let roles = self.roles(seg, index);
        let n = TOTAL[roles as usize + usize::from(ready) * 4].fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            let evidence = ["unknown", "args", "count", "both"][roles as usize];
            crate::xlog_info!("D3D12.X: deferred compute before indirect root_uav_match={evidence} pso_ready_after_record={ready} samples={n}");
        }
    }

    pub(in crate::hle::d3d12x) fn collect(&mut self, seg: *mut c_void, before: usize) {
        with_if_present(seg, |s| self.0.extend(s.indirect_inputs.iter().map(|&(p, k)| (before, p, k))));
    }

    pub(in crate::hle::d3d12x) fn roles(&self, seg: *mut c_void, index: usize) -> u8 {
        if self.0.is_empty() { return 0; }
        with_if_present(seg, |s| {
            let Some(layout) = s.layout.as_ref() else { return 0 };
            let mut roles = 0;
            for (i, param) in layout.params.iter().take(64).enumerate() {
                if s.root_uavs & (1u64 << i) == 0 { continue; }
                let Param::Descriptor { at } = *param else { continue };
                let start = at as usize;
                let Some(bytes) = s.args.get(start..start + 8) else { continue };
                roles |= matching_roles(&self.0, index, u64::from_le_bytes(bytes.try_into().unwrap()));
            }
            roles
        }).unwrap_or(0)
    }
}

#[test]
fn dependency_trace_uses_only_later_reads_and_checked_word_addresses() {
    let range = Some((0x1000, 64));
    assert_eq!(word_address(range, 60), Some(0x103c));
    assert_eq!(word_address(range, 61), None);
    assert_eq!(word_address(range, u64::MAX), None);
    assert_eq!(word_address(Some((usize::MAX-2, 4)), 0), None);
    let reads = [(1, 0x103c, 1), (2, 0x103c, 2), (3, 0x2000, 1)];
    assert_eq!(matching_roles(&reads, 0, 0x103c), 3);
    assert_eq!(matching_roles(&reads, 1, 0x103c), 2);
    assert_eq!(matching_roles(&reads, 2, 0x103c), 0);
    assert_eq!(matching_roles(&reads, 0, 0x1038), 0);
    assert_eq!(matching_roles(&[], 0, 0x103c), 0);
}
