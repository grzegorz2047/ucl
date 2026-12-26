//! What is kept of the title's command signatures for DispatchMesh and ExecuteIndirect.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DispatchMeshSig {
    pub(super) companion_dispatch: usize,
    pub(super) byte_stride: u32,
    pub(super) mesh_offset: u32,
}

pub(super) static DISPATCH_MESH_SIGS: Mutex<Option<HashMap<usize, DispatchMeshSig>>> = Mutex::new(None);

/// Immutable classification of one successfully created command signature. Replacing this value
/// in one map operation prevents address reuse or concurrent execution from mixing generations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::hle::d3d12x) struct IndirectSignatureInfo {
    record_stride: u32,
    arg_types: u16,
    flags: u8,
}

impl IndirectSignatureInfo {
    const DISPATCHES: u8 = 1;
    const ROOT_CHANGES: u8 = 2;
    const RAW_RECORDS: u8 = 4;
    const DISPATCH_ONLY: u8 = 8;
    const ADDRESS_MASK: u16 = (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9);

    #[cfg(test)]
    pub(in crate::hle::d3d12x) fn new(dispatches: bool, root_changes: bool, dispatch_only_stride: Option<u32>) -> Self {
        let stride = dispatch_only_stride.unwrap_or(0);
        Self::from_layout(dispatches, root_changes, stride, stride != 0)
    }

    /// Keep every stride with its signature generation, including for draws
    /// and root-changing commands. Only plain dispatches use the fast path.
    pub(in crate::hle::d3d12x) fn from_layout(dispatches: bool, root_changes: bool, stride: u32, dispatch_only: bool) -> Self {
        Self {
            record_stride: stride,
            arg_types: 0,
            flags: (dispatches as u8) * Self::DISPATCHES | (root_changes as u8) * Self::ROOT_CHANGES
                | (dispatch_only as u8) * Self::DISPATCH_ONLY,
        }
    }

    pub(in crate::hle::d3d12x) fn with_raw_records(mut self, raw_records: bool) -> Self {
        if raw_records {
            self.flags |= Self::RAW_RECORDS;
        }
        self
    }

    pub(in crate::hle::d3d12x) fn with_arg_types(mut self, mask: u16) -> Self {
        self.arg_types = mask;
        self
    }

    pub(super) fn dispatches(self) -> bool { self.flags & Self::DISPATCHES != 0 }
    pub(super) fn root_changes(self) -> bool { self.flags & Self::ROOT_CHANGES != 0 }
    pub(in crate::hle::d3d12x) fn raw_records(self) -> bool { self.flags & Self::RAW_RECORDS != 0 }
    pub(in crate::hle::d3d12x) fn arg_types(self) -> u16 { self.arg_types }
    pub(in crate::hle::d3d12x) fn address_args(self) -> bool { self.arg_types & Self::ADDRESS_MASK != 0 }
    /// Whether the records are known to hold no GPU address: draws, dispatches (also of meshes) and
    /// root constants only. Not a signature never noted, nor a type nobody knows (bit 15).
    pub(super) fn free_of_addresses(self) -> bool {
        const PLAIN: u16 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 5) | (1 << 10);
        self.arg_types != 0 && self.arg_types & !PLAIN == 0 && !self.raw_records()
    }
    /// Whether an ExecuteIndirect may go to the GPU. With view windows mapped in `parts` it reads
    /// addresses in the records where nobody can look whether the memory is mapped. `internal`:
    /// the commands and the signature are UCL's own.
    pub(super) fn allowed(self, parts: bool, internal: bool) -> bool { !parts || internal || self.free_of_addresses() }
    pub(super) fn record_stride(self) -> u32 { self.record_stride }
    pub(super) fn dispatch_only(self) -> Option<u32> { (self.flags & Self::DISPATCH_ONLY != 0).then_some(self.record_stride) }
}

static INDIRECT_SIGNATURES: Mutex<Option<HashMap<usize, IndirectSignatureInfo>>> = Mutex::new(None);

#[derive(Clone, Debug, Default)]
pub(in crate::hle::d3d12x) struct IndirectSigLayout {
    pub(in crate::hle::d3d12x) byte_stride: u32,
    pub(in crate::hle::d3d12x) address_offsets: Vec<u32>,
}

static INDIRECT_SIG_LAYOUTS: Mutex<Option<HashMap<usize, IndirectSigLayout>>> = Mutex::new(None);

pub(in crate::hle::d3d12x) fn note_indirect_signature(sig: usize, classification: IndirectSignatureInfo) {
    INDIRECT_SIGNATURES.lock().unwrap().get_or_insert_with(HashMap::new).insert(sig, classification);
}

pub(in crate::hle::d3d12x) fn note_indirect_sig_layout(sig: usize, byte_stride: u32, address_offsets: Vec<u32>) {
    INDIRECT_SIG_LAYOUTS
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(sig, IndirectSigLayout { byte_stride, address_offsets });
}

pub(in crate::hle::d3d12x) fn indirect_signature(sig: usize) -> IndirectSignatureInfo {
    INDIRECT_SIGNATURES.lock().unwrap().as_ref()
        .and_then(|signatures| signatures.get(&sig).copied()).unwrap_or_default()
}

pub(in crate::hle::d3d12x) fn indirect_sig_layout(sig: usize) -> Option<IndirectSigLayout> {
    INDIRECT_SIG_LAYOUTS.lock().unwrap().as_ref()?.get(&sig).cloned()
}

pub(in crate::hle::d3d12x) fn note_dispatch_mesh_signature(sig: usize, companion_dispatch: usize, byte_stride: u32, mesh_offset: u32) {
    DISPATCH_MESH_SIGS
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(sig, DispatchMeshSig { companion_dispatch, byte_stride, mesh_offset });
}

/// A command signature was made at `sig`: what a freed one there was noted as goes (a mesh
/// dispatch signature is noted again after this).
pub(in crate::hle::d3d12x) fn forget_dispatch_mesh_signature(sig: usize) {
    if let Some(m) = DISPATCH_MESH_SIGS.lock().unwrap().as_mut() {
        m.remove(&sig);
    }
}

pub(super) fn dispatch_mesh_sig_of(sig: usize) -> Option<DispatchMeshSig> {
    DISPATCH_MESH_SIGS.lock().unwrap().as_ref()?.get(&sig).copied()
}
