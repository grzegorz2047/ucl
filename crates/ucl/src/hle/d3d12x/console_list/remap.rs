//! Remapping scans are separate from the short prefix used by sparse demand.
//! A sampler table cannot name targets. For a finite view table only visit
//! declared slots, in address order, without re-reading overlapping ranges.
use super::{Layout, Param};

pub(in crate::hle::d3d12x) const LIMIT: usize = 256;
const SLOT: usize = 32;

#[derive(Debug, PartialEq, Eq)]
pub struct Table {
    at: u32,
    first: u16,
    end: u16,
    // Empty for the common single span. Otherwise indices are relative to first.
    runs: Box<[(u16, u16)]>,
}

impl Table {
    pub(super) fn full_span(&self) -> bool {
        self.first == 0 && self.end as usize == LIMIT && self.runs.is_empty()
    }

    fn full(at: u32) -> Self {
        Self { at, first: 0, end: LIMIT as u16, runs: Box::default() }
    }

    fn from_ranges(at: u32, rts: &[u8], version: u32, pay: usize) -> Option<Self> {
        let stride = match version {
            1 => 20,
            2 => 24,
            _ => return None,
        };
        let word = |i: usize| Some(u32::from_le_bytes(rts.get(i..i.checked_add(4)?)?.try_into().ok()?));
        let n = word(pay)? as usize;
        let off = word(pay.checked_add(4)?)? as usize;
        if !(1..=64).contains(&n) || off < 24 || off % 4 != 0 || pay < 24 || pay % 4 != 0 {
            return None;
        }
        // Never reinterpret a parameter header or the table payload as a range.
        // Unusual placements retain the conservative scan as well.
        let params = word(8)? as usize;
        let last = params.checked_add((word(4)? as usize).checked_mul(12)?)?;
        if pay < last || off < pay.checked_add(8)? {
            return None;
        }
        let bytes = rts.get(off..off.checked_add(n * stride)?)?;
        let mut used = [false; LIMIT];
        let mut cursor = 0usize;
        let mut sampler = None;
        for range in bytes.chunks_exact(stride) {
            let kind = u32::from_le_bytes(range[..4].try_into().ok()?);
            if kind > 3 || sampler.is_some_and(|s| s != (kind == 3)) {
                return None;
            }
            sampler = Some(kind == 3);
            let count = u32::from_le_bytes(range[4..8].try_into().ok()?);
            let offset = u32::from_le_bytes(range[stride - 4..].try_into().ok()?);
            let start = if offset == u32::MAX { cursor } else { offset as usize };
            cursor = start.checked_add(count as usize)?;
            if count == 0 || cursor > LIMIT {
                return None;
            }
            used[start..cursor].fill(true);
        }
        if sampler == Some(true) {
            return Some(Self { at, first: 0, end: 0, runs: Box::default() });
        }
        let first = used.iter().position(|&x| x)?;
        let end = used.iter().rposition(|&x| x)? + 1;
        let mut runs = Vec::new();
        if used[first..end].contains(&false) {
            let mut k = first;
            while k < end {
                if !used[k] {
                    k += 1;
                    continue;
                }
                let start = k;
                while k < end && used[k] {
                    k += 1;
                }
                runs.push(((start - first) as u16, (k - first) as u16));
            }
        }
        Some(Self { at, first: first as u16, end: end as u16, runs: runs.into_boxed_slice() })
    }

    fn from_uav_ranges(at: u32, rts: &[u8], version: u32, pay: usize) -> Option<Self> {
        let stride = match version {
            1 => 20,
            2 => 24,
            _ => return None,
        };
        let word = |i: usize| Some(u32::from_le_bytes(rts.get(i..i.checked_add(4)?)?.try_into().ok()?));
        let n = word(pay)? as usize;
        let off = word(pay.checked_add(4)?)? as usize;
        if !(1..=64).contains(&n) || off < 24 || off % 4 != 0 || pay < 24 || pay % 4 != 0 {
            return None;
        }
        let params = word(8)? as usize;
        let last = params.checked_add((word(4)? as usize).checked_mul(12)?)?;
        if pay < last || off < pay.checked_add(8)? {
            return None;
        }
        let bytes = rts.get(off..off.checked_add(n * stride)?)?;
        let mut used = [false; LIMIT];
        let mut cursor = 0usize;
        for range in bytes.chunks_exact(stride) {
            let kind = u32::from_le_bytes(range[..4].try_into().ok()?);
            if kind > 3 {
                return None;
            }
            let count = u32::from_le_bytes(range[4..8].try_into().ok()?);
            let offset = u32::from_le_bytes(range[stride - 4..].try_into().ok()?);
            let start = if offset == u32::MAX { cursor } else { offset as usize };
            if count == 0 {
                return None;
            }
            if count == u32::MAX {
                if kind == 1 && start < LIMIT {
                    used[start..LIMIT].fill(true);
                }
                cursor = start.saturating_add(1);
                continue;
            }
            let end = start.checked_add(count as usize)?;
            if kind == 1 && start < LIMIT {
                used[start..end.min(LIMIT)].fill(true);
            }
            cursor = end;
        }
        let first = used.iter().position(|&x| x)?;
        let end = used.iter().rposition(|&x| x)? + 1;
        let mut runs = Vec::new();
        if used[first..end].contains(&false) {
            let mut k = first;
            while k < end {
                if !used[k] {
                    k += 1;
                    continue;
                }
                let start = k;
                while k < end && used[k] {
                    k += 1;
                }
                runs.push(((start - first) as u16, (k - first) as u16));
            }
        }
        Some(Self { at, first: first as u16, end: end as u16, runs: runs.into_boxed_slice() })
    }

    pub(super) fn plan(at: u32, kind: u32, rts: &[u8], version: u32, pay: usize) -> Option<Self> {
        let table = if kind == 0 {
            Self::from_ranges(at, rts, version, pay).unwrap_or_else(|| Self::full(at))
        } else {
            Self::full(at)
        };
        (table.end != 0).then_some(table)
    }

    pub(super) fn plan_uav(at: u32, kind: u32, rts: &[u8], version: u32, pay: usize) -> Option<Self> {
        if kind == 0 {
            Self::from_uav_ranges(at, rts, version, pay)
        } else {
            None
        }
    }

    #[inline]
    fn scan(&self, args: &[u8], scratch: &mut [u8], read: &mut impl FnMut(usize, &mut [u8]), visit: &mut impl FnMut(&[u8])) {
        self.scan_with_base(args, scratch, read, &mut |_, slice| visit(slice));
    }

    #[inline]
    fn scan_with_base(&self, args: &[u8], scratch: &mut [u8], read: &mut impl FnMut(usize, &mut [u8]), visit: &mut impl FnMut(u32, &[u8])) {
        let at = self.at as usize;
        let Some(word) = args.get(at..at + 4) else { return };
        let offset = u32::from_le_bytes(word.try_into().unwrap()) as usize;
        if offset == 0 {
            return;
        }
        let data = &mut scratch[..(self.end - self.first) as usize * SLOT];
        read(offset + self.first as usize * SLOT, data);
        if self.runs.is_empty() {
            visit(self.first as u32, data);
        } else {
            for &(a, b) in &self.runs {
                visit((self.first + a) as u32, &data[a as usize * SLOT..b as usize * SLOT]);
            }
        }
    }
}

impl Layout {
    #[inline]
    pub(in crate::hle::d3d12x) fn scan_remap_tables(
        &self,
        args: &[u8],
        mut read: impl FnMut(usize, &mut [u8]),
        mut visit: impl FnMut(&[u8]),
    ) {
        if let Some(tables) = &self.remap_tables {
            if tables.is_empty() {
                return;
            }
            let mut scratch = [0u8; LIMIT * SLOT];
            for table in tables {
                table.scan(args, &mut scratch, &mut read, &mut visit);
            }
        } else {
            self.scan_full_tables(args, read, visit);
        }
    }

    #[inline]
    pub(in crate::hle::d3d12x) fn scan_uav_tables(
        &self,
        args: &[u8],
        mut read: impl FnMut(usize, &mut [u8]),
        mut visit: impl FnMut(u32, &[u8]),
    ) {
        let Some(tables) = &self.uav_tables else { return };
        if tables.is_empty() {
            return;
        }
        let mut scratch = [0u8; LIMIT * SLOT];
        for table in tables {
            table.scan_with_base(args, &mut scratch, &mut read, &mut visit);
        }
    }

    // Keep a constant-size read for unbounded and directly indexed heaps.
    #[inline(never)]
    fn scan_full_tables(
        &self,
        args: &[u8],
        mut read: impl FnMut(usize, &mut [u8]),
        mut visit: impl FnMut(&[u8]),
    ) {
        let mut table = [0u8; LIMIT * SLOT];
        for param in &self.params {
            let Param::Table { at } = *param else { continue };
            let at = at as usize;
            let Some(word) = args.get(at..at + 4) else { continue };
            let offset = u32::from_le_bytes(word.try_into().unwrap()) as usize;
            if offset != 0 {
                read(offset, &mut table);
                visit(&table);
            }
        }
    }
}
