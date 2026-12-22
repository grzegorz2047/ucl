//! Exact snapshots of small CPU-written placement constant buffers.
//!
//! An Xbox title can bind one buffer thousands of times through nested
//! command lists. Binding doesn't imply that it wrote anything. Compare
//! all bytes on every bind, including when the virtual address is unchanged.
//! Keep two snapshots per slot so alternating buffers don't evict each
//! other on every bind. Entries are bounded and do not own COM objects.

use std::ffi::c_void;
use std::sync::Mutex;

const SLOTS: usize = 4096;
const MAX_SIZE: usize = 4096;

struct Snapshot {
    resource: usize,
    bytes: Vec<u8>,
}

impl Snapshot {
    const fn new() -> Self {
        Self { resource: 0, bytes: Vec::new() }
    }

    fn unchanged(&mut self, resource: usize, bytes: &[u8]) -> bool {
        if self.resource == resource && self.bytes == bytes {
            return true;
        }
        self.resource = resource;
        self.bytes.clear();
        self.bytes.extend_from_slice(bytes);
        false
    }
}

struct Slot {
    recent: Snapshot,
    other: Snapshot,
}

impl Slot {
    const fn new() -> Self {
        Self { recent: Snapshot::new(), other: Snapshot::new() }
    }

    fn unchanged(&mut self, resource: usize, bytes: &[u8]) -> bool {
        // Find an existing key before comparing bytes, even after an
        // invalidation. A changed buffer must replace its own snapshot.
        if self.recent.resource != resource
            && (self.recent.resource != 0 || self.other.resource == resource)
        {
            std::mem::swap(&mut self.recent, &mut self.other);
        }
        self.recent.unchanged(resource, bytes)
    }

    fn invalidate(&mut self, resource: usize) {
        if self.recent.resource == resource {
            self.recent.resource = 0;
        }
        if self.other.resource == resource {
            self.other.resource = 0;
        }
    }

    fn clear(&mut self) {
        self.recent.resource = 0;
        self.other.resource = 0;
    }
}

static CACHE: [Mutex<Slot>; SLOTS] = [const { Mutex::new(Slot::new()) }; SLOTS];

fn slot(resource: *mut c_void) -> &'static Mutex<Slot> {
    let addr = resource as usize;
    &CACHE[((addr >> 5) ^ (addr >> 16)) & (SLOTS - 1)]
}

pub(super) fn invalidate(resource: *mut c_void) {
    slot(resource).lock().unwrap().invalidate(resource as usize);
    super::memexport::overwritten(resource);
}

pub(super) fn invalidate_all() {
    for entry in &CACHE {
        entry.lock().unwrap().clear();
    }
    super::memexport::overwritten_all();
}

// Only called on the serialized immediate context. The source must have
// the same lifetime and readable extent as for a full UpdateSubresource.
pub(super) unsafe fn unchanged(
    inner: *mut c_void, child: &super::D3D11ChildObj, va: *const c_void,
) -> bool {
    let size = child.placement_size as usize;
    if size > MAX_SIZE || child.placement_bind != 4 || child.placement_context.is_null() {
        return false;
    }
    if child.placement_context != inner {
        invalidate(child.inner);
        return false;
    }
    let bytes = std::slice::from_raw_parts(va.cast::<u8>(), size);
    slot(child.inner).lock().unwrap().unchanged(child.inner as usize, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_all_bytes_and_rejects_replaced_resources() {
        let mut entry = Snapshot::new();
        let mut data = [1; 256];
        assert!(!entry.unchanged(1, &data));
        assert!(entry.unchanged(1, &data));
        data[127] = 4;
        assert!(!entry.unchanged(1, &data));
        assert!(!entry.unchanged(2, &data));
        assert!(!entry.unchanged(1, &data));
        assert!(!entry.unchanged(1, &data[..128]));
    }

    #[test]
    fn colliding_buffers_compare_all_bytes_and_evict_the_older_snapshot() {
        let mut slot = Slot::new();
        let data = [1; MAX_SIZE];
        assert!(!slot.unchanged(1, &data));
        assert!(!slot.unchanged(2, &data));
        assert!(slot.unchanged(1, &data));
        let mut changed = data;
        changed[MAX_SIZE - 1] = 2;
        assert!(!slot.unchanged(2, &changed));
        assert!(slot.unchanged(1, &data));
        assert!(slot.unchanged(2, &changed));
        assert!(!slot.unchanged(3, &data));
        assert!(slot.unchanged(2, &changed));
        assert!(!slot.unchanged(1, &data));
    }

    #[test]
    fn a_reverted_write_must_upload_the_previous_contents_again() {
        let mut slot = Slot::new();
        assert!(!slot.unchanged(1, &[1, 2]));
        assert!(!slot.unchanged(2, &[3]));
        assert!(!slot.unchanged(1, &[1]));
        assert!(!slot.unchanged(1, &[1, 2]));
        assert!(slot.unchanged(2, &[3]));
        slot.invalidate(2);
        assert!(slot.unchanged(1, &[1, 2]));
        assert!(!slot.unchanged(2, &[3]));
    }

    #[test]
    fn writes_invalidate_either_snapshot_and_clear_invalidates_both() {
        for target in [1, 2] {
            let mut slot = Slot::new();
            assert!(!slot.unchanged(1, &[7]));
            assert!(!slot.unchanged(2, &[7]));
            slot.invalidate(target);
            assert!(slot.unchanged(3 - target, &[7]));
            assert!(!slot.unchanged(target, &[7]));
            slot.clear();
            assert!(!slot.unchanged(1, &[7]));
            assert!(!slot.unchanged(2, &[7]));
        }
    }

    #[test]
    fn a_copy_or_reused_pointer_requires_a_new_upload() {
        let mut byte = 0u8;
        let pc = std::ptr::addr_of_mut!(byte).cast::<c_void>();
        slot(pc).lock().unwrap().unchanged(pc as usize, &[2; 16]);
        invalidate(pc);
        assert!(!slot(pc).lock().unwrap().unchanged(pc as usize, &[2; 16]));
    }
}
