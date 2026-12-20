//! Exact snapshots of small CPU-written placement constant buffers.
//!
//! An Xbox title can bind one buffer thousands of times through nested
//! command lists. Binding doesn't imply that it wrote anything. Compare
//! all bytes on every bind, including when the virtual address is unchanged.
//! Slots are bounded, do not own COM objects and treat collisions as misses.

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

static CACHE: [Mutex<Snapshot>; SLOTS] = [const { Mutex::new(Snapshot::new()) }; SLOTS];

fn slot(resource: *mut c_void) -> &'static Mutex<Snapshot> {
    let addr = resource as usize;
    &CACHE[((addr >> 5) ^ (addr >> 16)) & (SLOTS - 1)]
}

pub(super) fn invalidate(resource: *mut c_void) {
    let mut entry = slot(resource).lock().unwrap();
    if entry.resource == resource as usize {
        entry.resource = 0;
    }
}

pub(super) fn invalidate_all() {
    for entry in &CACHE {
        entry.lock().unwrap().resource = 0;
    }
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
    fn a_copy_or_reused_pointer_requires_a_new_upload() {
        let mut byte = 0u8;
        let pc = std::ptr::addr_of_mut!(byte).cast::<c_void>();
        slot(pc).lock().unwrap().unchanged(pc as usize, &[2; 16]);
        invalidate(pc);
        assert!(!slot(pc).lock().unwrap().unchanged(pc as usize, &[2; 16]));
    }
}
