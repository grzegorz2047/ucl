//! Stage immutable capture spans without building a replacement vector.
use super::super::super::worker_pool;
use super::{CapturedCopySpan, CHUNK};

/// A half-open byte range on the immutable staging plan. The span indices are
/// inclusive. Only the first and last spans can have a partial byte range.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct CapturedSlice {
    first: usize,
    start: usize,
    last: usize,
    end: usize,
}

const MAX_CAPTURE_SLICES: usize = 8;

fn partition_captured_spans(
    spans: &[CapturedCopySpan],
    total: usize,
    out: &mut [CapturedSlice; MAX_CAPTURE_SLICES],
) -> usize {
    let want = (total / (64 << 10)).min(out.len());
    if spans.is_empty() || want < 2 {
        return 0;
    }
    let target = total.div_ceil(want).next_multiple_of(CHUNK);
    let (mut index, mut offset, mut remaining) = (0, 0, total);
    for (k, slot) in out[..want].iter_mut().enumerate() {
        // Canonicalize a boundary at the end of one span to the next nonempty span.
        while offset == spans[index].len {
            index += 1;
            offset = 0;
        }
        let (first, start) = (index, offset);
        let mut bytes = remaining.min(target);
        remaining -= bytes;
        while bytes > spans[index].len - offset {
            bytes -= spans[index].len - offset;
            index += 1;
            offset = 0;
        }
        offset += bytes;
        *slot = CapturedSlice {
            first,
            start,
            last: index,
            end: offset,
        };
        if remaining == 0 {
            return k + 1;
        }
    }
    unreachable!("target rounded up to cover all captured bytes")
}

fn parse_stage_slices_kib(raw: Option<&str>) -> Option<usize> {
    match raw.map(str::trim) {
        Some("512") => Some(512 << 10),
        Some("1024") => Some(1 << 20),
        Some("2048") => Some(2 << 20),
        _ => None,
    }
}

pub(super) fn threshold() -> Option<usize> {
    static THRESHOLD: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let threshold = THRESHOLD.get_or_init(|| {
        parse_stage_slices_kib(std::env::var("UCL_STAGE_SLICES_KIB").ok().as_deref())
    });
    *threshold
}

/// Copy the immutable capture plan using at most eight disjoint ranges.
///
/// # Safety
/// Every nonempty source must remain readable through the join. Destinations
/// must be disjoint, writable within staging and must not alias the sources.
#[inline]
pub(super) unsafe fn stage_capture_spans(
    staging: *mut u8,
    spans: &[CapturedCopySpan],
    share_from: usize,
) -> worker_pool::Shares {
    let total = spans.iter().map(|sp| sp.len).sum::<usize>();
    let mut ranges = [CapturedSlice::default(); MAX_CAPTURE_SLICES];
    let count = if total >= share_from {
        partition_captured_spans(spans, total, &mut ranges)
    } else {
        0
    };
    if count <= 1 {
        for &sp in spans {
            if sp.len != 0 {
                std::ptr::copy_nonoverlapping(sp.src_ptr, staging.add(sp.dst_off), sp.len);
            }
        }
        return worker_pool::Shares {
            by_caller: usize::from(total != 0),
            ..Default::default()
        };
    }
    struct CopyWork<'a>(&'a [CapturedCopySpan], *mut u8);
    // SAFETY: immutable capture snapshots outlive worker_pool::run. Each worker
    // receives a distinct slice of disjoint staging intervals, even when two
    // slices meet inside a single span. Never join separate piece allocations.
    unsafe impl Sync for CopyWork<'_> {}
    let work = CopyWork(spans, staging);
    worker_pool::run(count, &|k| {
        let work = &work;
        let range = ranges[k];
        for i in range.first..=range.last {
            let sp = work.0[i];
            let start = if i == range.first { range.start } else { 0 };
            let end = if i == range.last { range.end } else { sp.len };
            if end > start {
                std::ptr::copy_nonoverlapping(
                    sp.src_ptr.add(start),
                    work.1.add(sp.dst_off + start),
                    end - start,
                );
            }
        }
    })
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod tests;
