//! Why a texture became a committed one, and the histogram of their sizes.

/// Why a tracked sampled texture used a committed D3D12 resource instead of shared/lazy `vram::Pages`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::hle::d3d12x) enum CommittedReason {
    #[default]
    None = 0,
    BelowThreshold = 1,
    Non2dArray = 2,
    TargetFlags = 3,
    LazyNotAllowed = 4,
    NoZeroHeap = 5,
    LazyCap = 6,
    NotReservable = 7,
    CreateReservedFailed = 8,
    BindFailed = 9,
    Packed3dMips = 10,
    Misaligned = 11,
    NoTier2OrArenas = 12,
}

impl CommittedReason {
    pub(in crate::hle::d3d12x) fn as_str(self) -> &'static str {
        match self {
            CommittedReason::None => "other",
            CommittedReason::BelowThreshold => "below-threshold",
            CommittedReason::Non2dArray => "non-2d-array",
            CommittedReason::TargetFlags => "target-flags",
            CommittedReason::LazyNotAllowed => "lazy-not-allowed",
            CommittedReason::NoZeroHeap => "no-zero-heap",
            CommittedReason::LazyCap => "lazy-cap",
            CommittedReason::NotReservable => "not-reservable",
            CommittedReason::CreateReservedFailed => "create-reserved-failed",
            CommittedReason::BindFailed => "bind-failed",
            CommittedReason::Packed3dMips => "packed-3d-mips",
            CommittedReason::Misaligned => "misaligned",
            CommittedReason::NoTier2OrArenas => "no-tier2",
        }
    }

    /// Per-subreason index (`0..6`) for fallback diagnostic logging; `None` for non-fallback reasons.
    pub(in crate::hle::d3d12x) fn fallback_log_slot(self) -> Option<usize> {
        match self {
            CommittedReason::NotReservable => Some(0),
            CommittedReason::CreateReservedFailed => Some(1),
            CommittedReason::BindFailed => Some(2),
            CommittedReason::Packed3dMips => Some(3),
            CommittedReason::Misaligned => Some(4),
            CommittedReason::NoTier2OrArenas => Some(5),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct FallbackUploadStats {
    pub generation: u64,
    /// True for 2D array textures with multiple mip levels (or an explicit mip tail).
    pub array_mip_tail: bool,
    /// True once at least one GPU upload succeeded for this resource.
    pub uploaded: bool,
    /// True once at least one upload found non-zero source texel bytes.
    pub uploaded_nonzero: bool,
    /// Total source bytes submitted across successful uploads of this resource.
    pub uploaded_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct CommittedHistogram {
    pub live_count: usize,
    /// Total PC D3D12 allocation bytes across live committed sampled textures.
    pub live_bytes: u64,
    /// Total console layout bytes across live committed sampled textures (`xg::Texture::size()`).
    pub live_console_bytes: u64,
    /// Console-size buckets: [<64K, 64-128K, 128-256K, 256-512K, >=512K] as (count, pc_bytes).
    /// Bucketed by console size because PC committed textures are always >=64 KiB aligned, while
    /// lazy-page threshold checks compare console bytes; summed bytes reflect actual PC VRAM cost.
    pub sizes: [(usize, u64); 5],
    /// Reason buckets: [below-threshold, non-2d-array, target-flags, lazy-not-allowed, no-zero-heap,
    /// lazy-cap, not-reservable, create-reserved-failed, bind-failed, packed-3d-mips, misaligned,
    /// no-tier2, other] as (count, pc_bytes).
    pub reasons: [(usize, u64); 13],
    /// Fallback breakdown: 2D arrays with mip tail/multiple mips vs other fallback textures (count, pc_bytes).
    pub fallback_array_mip: (usize, u64),
    pub fallback_other: (usize, u64),
    /// Fallback entries with >=1 upload: (count, pc_bytes, total_uploaded_bytes).
    pub fallback_uploaded: (usize, u64, u64),
    /// Fallback entries with >=1 upload containing non-zero source bytes: (count, pc_bytes).
    pub fallback_nonzero: (usize, u64),
}

impl CommittedHistogram {
    pub(super) fn record(
        &mut self,
        pc_bytes: u64,
        console_bytes: u64,
        reason: CommittedReason,
        fallback: Option<FallbackUploadStats>,
    ) {
        let bucket_bytes = if console_bytes == 0 || console_bytes == u64::MAX {
            pc_bytes
        } else {
            console_bytes
        };
        self.live_count = self.live_count.saturating_add(1);
        self.live_bytes = self.live_bytes.saturating_add(pc_bytes);
        self.live_console_bytes = self.live_console_bytes.saturating_add(bucket_bytes);
        let size_idx = if bucket_bytes < 64 << 10 {
            0
        } else if bucket_bytes < 128 << 10 {
            1
        } else if bucket_bytes < 256 << 10 {
            2
        } else if bucket_bytes < 512 << 10 {
            3
        } else {
            4
        };
        self.sizes[size_idx].0 = self.sizes[size_idx].0.saturating_add(1);
        self.sizes[size_idx].1 = self.sizes[size_idx].1.saturating_add(pc_bytes);
        let reason_idx = match reason {
            CommittedReason::BelowThreshold => 0,
            CommittedReason::Non2dArray => 1,
            CommittedReason::TargetFlags => 2,
            CommittedReason::LazyNotAllowed => 3,
            CommittedReason::NoZeroHeap => 4,
            CommittedReason::LazyCap => 5,
            CommittedReason::NotReservable => 6,
            CommittedReason::CreateReservedFailed => 7,
            CommittedReason::BindFailed => 8,
            CommittedReason::Packed3dMips => 9,
            CommittedReason::Misaligned => 10,
            CommittedReason::NoTier2OrArenas => 11,
            CommittedReason::None => 12,
        };
        self.reasons[reason_idx].0 = self.reasons[reason_idx].0.saturating_add(1);
        self.reasons[reason_idx].1 = self.reasons[reason_idx].1.saturating_add(pc_bytes);
        if reason.fallback_log_slot().is_some() {
            let st = fallback.unwrap_or_default();
            if st.array_mip_tail {
                self.fallback_array_mip.0 = self.fallback_array_mip.0.saturating_add(1);
                self.fallback_array_mip.1 = self.fallback_array_mip.1.saturating_add(pc_bytes);
            } else {
                self.fallback_other.0 = self.fallback_other.0.saturating_add(1);
                self.fallback_other.1 = self.fallback_other.1.saturating_add(pc_bytes);
            }
            if st.uploaded {
                self.fallback_uploaded.0 = self.fallback_uploaded.0.saturating_add(1);
                self.fallback_uploaded.1 = self.fallback_uploaded.1.saturating_add(pc_bytes);
                self.fallback_uploaded.2 = self.fallback_uploaded.2.saturating_add(st.uploaded_bytes);
            }
            if st.uploaded_nonzero {
                self.fallback_nonzero.0 = self.fallback_nonzero.0.saturating_add(1);
                self.fallback_nonzero.1 = self.fallback_nonzero.1.saturating_add(pc_bytes);
            }
        }
    }

    pub(super) fn format_line(&self) -> String {
        let mb = |b: u64| b >> 20;
        let s = self.sizes;
        let r = self.reasons;
        let mut line = format!(
            "committed sampled histogram: live {} (pc {} MB, console {} MB); console-sizes (pc MB): <64K {} ({} MB), 64-128K {} ({} MB), 128-256K {} ({} MB), 256-512K {} ({} MB), >=512K {} ({} MB); reasons (pc MB): below-threshold {} ({} MB), non-2d-array {} ({} MB), target-flags {} ({} MB), lazy-not-allowed {} ({} MB), no-zero-heap {} ({} MB), lazy-cap {} ({} MB), not-reservable {} ({} MB), create-reserved-failed {} ({} MB), bind-failed {} ({} MB), packed-3d-mips {} ({} MB), misaligned {} ({} MB), no-tier2 {} ({} MB), other {} ({} MB)",
            self.live_count,
            mb(self.live_bytes),
            mb(self.live_console_bytes),
            s[0].0, mb(s[0].1),
            s[1].0, mb(s[1].1),
            s[2].0, mb(s[2].1),
            s[3].0, mb(s[3].1),
            s[4].0, mb(s[4].1),
            r[0].0, mb(r[0].1),
            r[1].0, mb(r[1].1),
            r[2].0, mb(r[2].1),
            r[3].0, mb(r[3].1),
            r[4].0, mb(r[4].1),
            r[5].0, mb(r[5].1),
            r[6].0, mb(r[6].1),
            r[7].0, mb(r[7].1),
            r[8].0, mb(r[8].1),
            r[9].0, mb(r[9].1),
            r[10].0, mb(r[10].1),
            r[11].0, mb(r[11].1),
            r[12].0, mb(r[12].1),
        );
        let fb_total = self.fallback_array_mip.0 + self.fallback_other.0;
        if fb_total > 0 {
            use std::fmt::Write;
            let _ = write!(
                line,
                "; fallback-detail: array+mips {} ({} MB), other {} ({} MB); uploaded {}/{} (pc {} MB, sent {} MB), nonzero {}/{} (pc {} MB)",
                self.fallback_array_mip.0,
                mb(self.fallback_array_mip.1),
                self.fallback_other.0,
                mb(self.fallback_other.1),
                self.fallback_uploaded.0,
                fb_total,
                mb(self.fallback_uploaded.1),
                mb(self.fallback_uploaded.2),
                self.fallback_nonzero.0,
                fb_total,
                mb(self.fallback_nonzero.1),
            );
        }
        line
    }
}
