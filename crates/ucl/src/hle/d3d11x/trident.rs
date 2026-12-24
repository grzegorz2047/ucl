//! Private device and context interfaces queried by the ERA virtual GPU.
//! Their slot numbers are independent of the public D3D11.X tables.
use super::*;

pub(super) const DEVICE: Guid = Guid::new(0xb06224b6, 0x940a, 0x4a12, [0x99, 0x3b, 0xa5, 0xf1, 0xc7, 0x5e, 0x99, 0x68]);
pub(super) const CONTEXT: Guid = Guid::new(0x77dd9fb0, 0xbdcc, 0x4885, [0xa4, 0xda, 0xe6, 0x99, 0xac, 0xeb, 0x69, 0xdf]);
pub(super) const CONTEXT_AUX: Guid = Guid::new(0xc9225b7a, 0x4d50, 0x4ee0, [0x8e, 0x02, 0x28, 0x4d, 0x18, 0xf8, 0x39, 0x5d]);

#[repr(C)]
struct Extension {
    vtbl: *const [usize; 64],
    refs: AtomicU32,
    iid: Guid,
    owner: *mut c_void,
}

pub(super) unsafe fn create(owner: *mut c_void, iid: Guid, out: *mut *mut c_void) -> HRESULT {
    static DEVICE_TABLE: OnceLock<[usize; 64]> = OnceLock::new();
    static CONTEXT_TABLE: OnceLock<[usize; 64]> = OnceLock::new();
    static AUX_TABLE: OnceLock<[usize; 64]> = OnceLock::new();
    let table = if iid == DEVICE {
        dev_add_ref(owner);
        &DEVICE_TABLE
    } else {
        ctx_add_ref(owner);
        if iid == CONTEXT { &CONTEXT_TABLE } else { &AUX_TABLE }
    };
    let vtbl = table.get_or_init(|| {
        macro_rules! fallback_table {
            ($($i:literal),*) => { [$(unsupported::<$i> as usize),*] };
        }
        let mut slots = fallback_table!(
            0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
            16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
            32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,
            48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        );
        slots[0] = query as usize;
        slots[1] = add_ref as usize;
        slots[2] = release as usize;
        if iid == DEVICE {
            slots[6] = device_level as usize;
        } else if iid == CONTEXT {
            slots[4] = indices as usize;
            slots[5] = write_register as usize;
            slots[6] = rasterizer as usize;
        } else {
            slots[9] = get_data as usize;
            slots[10] = set_data as usize;
        }
        slots
    });
    *out = Box::into_raw(Box::new(Extension { vtbl, refs: AtomicU32::new(1), iid, owner })).cast();
    crate::xlog_info!("d3d11x: virtual GPU interface {iid} available");
    S_OK
}

unsafe extern "system" fn query(this: *mut Extension, iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    if iid.is_null() { *out = ptr::null_mut(); return E_POINTER; }
    if *iid == (*this).iid {
        add_ref(this);
        *out = this.cast();
        return S_OK;
    }
    // Preserve the controlling IUnknown and allow queries across sibling interfaces.
    if (*this).iid == DEVICE {
        dev_qi((*this).owner, iid, out)
    } else {
        ctx_qi((*this).owner, iid, out)
    }
}

unsafe extern "system" fn add_ref(this: *mut Extension) -> u32 {
    (*this).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn release(this: *mut Extension) -> u32 {
    let count = (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if count == 0 {
        let ext = Box::from_raw(this);
        if ext.iid == DEVICE { dev_release(ext.owner); } else { ctx_release(ext.owner); }
    }
    count
}

// The signed level check selects a 64-byte stride below 2. Advertise the
// baseline layout until the extended 128-byte path is supported.
unsafe extern "system" fn device_level(_: *mut Extension) -> i32 {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: virtual GPU device[6] level"));
    1
}

// Shadow the GCN context register bank per context. CPU-side writes never
// target host GPU registers. The desktop driver owns rasterization state.
unsafe extern "system" fn write_register(this: *mut Extension, reg: u32, value: u32) -> HRESULT {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: virtual GPU context[5] register {reg:#x}"));
    let ctx = &*(*this).owner.cast::<D3D11ContextXV2Obj>();
    let index = reg.wrapping_sub(0xa000) as usize;
    if index >= 1024 { return E_INVALIDARG; }
    let regs = ctx.trident_registers.get_or_init(|| Box::new([const { AtomicU32::new(0) }; 1024]));
    regs[index].store(value, Ordering::Release);
    S_OK
}

unsafe extern "system" fn rasterizer(this: *mut Extension, state: *mut c_void, _bias: i32,
    _slope: f32, _flags: u32) -> HRESULT
{
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: virtual GPU context[6] rasterizer bias={_bias} slope={_slope} flags={_flags:#x}"));
    // Bind the immutable host state. Dynamic console overrides are not yet translated.
    ctx_rs_set_state((*this).owner, state);
    S_OK
}

fn swap_indices(bytes: &mut [u8], mode: u32) -> bool {
    let width = match mode { 0 => return true, 1 => 2, 2 | 3 => 4, _ => return false };
    if !bytes.len().is_multiple_of(width) { return false; }
    for word in bytes.chunks_exact_mut(width) {
        if mode == 3 { word.rotate_left(2); } else { word.reverse(); }
    }
    true
}

const IB_RING_CAP: u32 = 8 * 1024 * 1024;
const IB_RING_ALIGN: u32 = 16;
const MAP_WRITE_DISCARD: u32 = 4;
const MAP_WRITE_NO_OVERWRITE: u32 = 5;

/// Per-context dynamic index buffer ring avoiding per-draw immutable buffer creation.
pub(super) struct IbRing {
    buf: RetainedPc,
    cap: u32,
    pos: u32,
}

impl Default for IbRing {
    fn default() -> Self {
        Self { buf: RetainedPc(ptr::null_mut()), cap: IB_RING_CAP, pos: 0 }
    }
}

/// Returns `(offset, discard)` for writing `bytes` into a ring of `cap` bytes, or `None` if it cannot fit.
fn plan_write(pos: u32, cap: u32, bytes: u32) -> Option<(u32, bool)> {
    if bytes == 0 || bytes > cap {
        return None;
    }
    let aligned = pos.checked_add(IB_RING_ALIGN - 1).map(|v| v & !(IB_RING_ALIGN - 1));
    if pos != 0 {
        if let Some(off) = aligned {
            if off.checked_add(bytes).is_some_and(|end| end <= cap) {
                return Some((off, false));
            }
        }
    }
    Some((0, true))
}

unsafe fn try_bind_ring_ib(ctx: *mut c_void, format: u32, data: &[u8]) -> bool {
    if ctx_recorder(ctx).is_some() {
        return false;
    }
    let v2 = &*(ctx as *const D3D11ContextXV2Obj);
    let inner = v2.inner;
    let pc_dev = if !v2.dev_wrapper.is_null() { unwrap_pc_device(v2.dev_wrapper) } else { ptr::null_mut() };
    if inner.is_null() || pc_dev.is_null() {
        return false;
    }
    let Ok(bytes) = u32::try_from(data.len()) else { return false };
    let (pc_buf, offset) = {
        let mut ring = v2.trident_ib_ring.lock().unwrap_or_else(|e| e.into_inner());
        let Some((off, discard)) = plan_write(ring.pos, ring.cap, bytes) else { return false };
        if ring.buf.as_ptr().is_null() {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: ring.cap,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: 2, // D3D11_BIND_INDEX_BUFFER
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                ..Default::default()
            };
            let create: unsafe extern "system" fn(
                *mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void,
            ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
            let mut made: *mut c_void = ptr::null_mut();
            if create(pc_dev, &desc, ptr::null(), &mut made) < 0 || made.is_null() {
                return false;
            }
            ring.buf = RetainedPc(made);
            ring.pos = 0;
        }
        let map: unsafe extern "system" fn(
            *mut c_void, *mut c_void, u32, u32, u32, *mut D3D11_MAPPED_SUBRESOURCE,
        ) -> HRESULT = std::mem::transmute(pc_slot(inner, 14));
        let unmap: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
            std::mem::transmute(pc_slot(inner, 15));
        let map_type = if discard { MAP_WRITE_DISCARD } else { MAP_WRITE_NO_OVERWRITE };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        if map(inner, ring.buf.as_ptr(), 0, map_type, 0, &mut mapped) < 0 || mapped.pData.is_null() {
            return false;
        }
        ptr::copy_nonoverlapping(data.as_ptr(), mapped.pData.cast::<u8>().add(off as usize), data.len());
        unmap(inner, ring.buf.as_ptr(), 0);
        ring.pos = off + bytes;
        (RetainedPc::from_raw(ring.buf.as_ptr()), off)
    };
    let width = 2usize << format;
    track_bound_ib(ctx, ptr::null_mut(), ptr::null(), 0, width as u32, false);
    (*ctx.cast::<D3D11ContextXV2Obj>()).index_copy.set(data, width);
    let pc_fmt = if format == 0 { 57 } else { 42 };
    let set_ib: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) =
        std::mem::transmute(pc_slot(inner, 19));
    set_ib(inner, pc_buf.as_ptr(), pc_fmt, offset);
    true
}

unsafe extern "system" fn indices(this: *mut Extension, format: u32, swap: u32, bytes: u32,
    src: *const c_void) -> HRESULT
{
    let ctx = (*this).owner;
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: virtual GPU context[4] indices"));
    if format > 1 || bytes == 0 || !bytes.is_multiple_of(2 << format) || readable_cpu_prefix(src, bytes as usize) < bytes as usize {
        return E_INVALIDARG;
    }
    let len = bytes as usize;
    let src_bytes = std::slice::from_raw_parts(src.cast::<u8>(), len);
    let mut stack = [0u8; 4096];
    let mut heap = Vec::new();
    let data: &[u8] = if swap == 0 {
        src_bytes
    } else {
        let buf = if len <= stack.len() {
            stack[..len].copy_from_slice(src_bytes);
            &mut stack[..len]
        } else {
            heap.extend_from_slice(src_bytes);
            &mut heap[..]
        };
        if !swap_indices(buf, swap) { return E_INVALIDARG; }
        buf
    };
    if try_bind_ring_ib(ctx, format, data) {
        return S_OK;
    }
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: bytes, Usage: D3D11_USAGE_IMMUTABLE, BindFlags: 2, ..Default::default()
    };
    let init = D3D11_SUBRESOURCE_DATA { pSysMem: data.as_ptr().cast(), ..Default::default() };
    let dev = (*ctx.cast::<D3D11ContextXV2Obj>()).dev_wrapper;
    let mut buf = ptr::null_mut();
    let hr = dev_create_buffer(dev, &desc, ptr::addr_of!(init).cast(), &mut buf);
    if hr >= 0 && !buf.is_null() {
        ctx_ia_set_index_buffer(ctx, buf, format, 0);
        (*ctx.cast::<D3D11ContextXV2Obj>()).index_copy.set(data, 2 << format);
        child_release(buf);
    }
    hr
}

// Auxiliary state follows each resource across queries and dies with it.
#[derive(Clone, Copy, Default)]
pub(super) struct ResourceData {
    words: [u32; 4],
    values: [u64; 4],
}

unsafe extern "system" fn get_data(_: *mut Extension, resource: *mut c_void,
    a: *mut u32, b: *mut u32, c: *mut u32, d: *mut u32,
    e: *mut u64, f: *mut u64, g: *mut u64, h: *mut u64) -> HRESULT
{
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: virtual GPU auxiliary context[9] read metadata"));
    let valid = child_kind_of(resource) == Some(ChildKind::Resource);
    let data = if valid {
        *(*resource.cast::<D3D11ChildObj>()).trident_data.lock().unwrap()
    } else { ResourceData::default() };
    for (out, value) in [a, b, c, d].into_iter().zip(data.words) {
        if !out.is_null() { out.write_unaligned(value); }
    }
    for (out, value) in [e, f, g, h].into_iter().zip(data.values) {
        if !out.is_null() { out.write_unaligned(value); }
    }
    if valid { S_OK } else { E_INVALIDARG }
}

unsafe extern "system" fn set_data(_: *mut Extension, resource: *mut c_void,
    a: u32, b: u32, c: u32, d: u32, e: u64, f: u64, g: u64, h: u64) -> HRESULT
{
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: virtual GPU auxiliary context[10] write metadata"));
    if child_kind_of(resource) != Some(ChildKind::Resource) { return E_INVALIDARG; }
    *(*resource.cast::<D3D11ChildObj>()).trident_data.lock().unwrap() =
        ResourceData { words: [a, b, c, d], values: [e, f, g, h] };
    S_OK
}

// Slot numbers overlap across interfaces. Report the first use per (IID, slot).
fn first_unsupported(logged: &[AtomicU64; 3], iid: Guid, slot: u32) -> Option<&'static str> {
    let (index, name) = if iid == DEVICE {
        (0, "TRIDENT_DEV")
    } else if iid == CONTEXT {
        (1, "TRIDENT_CTX")
    } else {
        (2, "TRIDENT_AUX")
    };
    let bit = 1u64 << slot;
    (logged[index].fetch_or(bit, Ordering::Relaxed) & bit == 0).then_some(name)
}

unsafe extern "system" fn unsupported<const SLOT: u32>(this: *mut Extension) -> HRESULT {
    static LOGGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let iid = (*this).iid;
    if let Some(name) = first_unsupported(&LOGGED, iid, SLOT) {
        let mut caller = String::new();
        if d3d11_diag_enabled() {
            use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
            let mut frame = ptr::null_mut::<c_void>();
            if RtlCaptureStackBackTrace(1, 1, &mut frame, ptr::null_mut()) == 1 {
                caller = format!(" from {}", crate::modules::describe_address(frame as usize));
            }
        }
        crate::xlog_warn!("d3d11x: unsupported virtual GPU method {name}::slot[{SLOT}] ({iid}){caller} -> E_NOTIMPL");
    }
    crate::util::E_NOTIMPL
}

#[cfg(test)]
mod tests {
    use super::*;

    type Query = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT;
    type RefCount = unsafe extern "system" fn(*mut c_void) -> u32;

    #[test]
    fn unsupported_slots_are_identified_once_per_interface() {
        let logged = [const { AtomicU64::new(0) }; 3];
        for (iid, name, method) in [
            (DEVICE, "TRIDENT_DEV", 11), (CONTEXT, "TRIDENT_CTX", 16), (CONTEXT_AUX, "TRIDENT_AUX", 5),
        ] {
            for slot in [method, 63] {
                assert_eq!(first_unsupported(&logged, iid, slot), Some(name));
                assert_eq!(first_unsupported(&logged, iid, slot), None);
            }
        }
    }

    unsafe fn check_extension(parent: *mut c_void, iid: Guid) -> *mut c_void {
        let qi: Query = std::mem::transmute(pc_slot(parent, 0));
        let mut ext = ptr::null_mut();
        assert_eq!(qi(parent, &iid, &mut ext), S_OK);
        assert!(!ext.is_null() && ext != parent);
        let query: Query = std::mem::transmute(pc_slot(ext, 0));
        let add: RefCount = std::mem::transmute(pc_slot(ext, 1));
        let release: RefCount = std::mem::transmute(pc_slot(ext, 2));
        assert_eq!(add(ext), 2);
        assert_eq!(release(ext), 1);
        let mut copy = ptr::null_mut();
        assert_eq!(query(ext, &iid, &mut copy), S_OK);
        assert_eq!(copy, ext);
        assert_eq!(release(copy), 1);
        assert_eq!(query(ext, &IID_IUNKNOWN, &mut copy), S_OK);
        assert_eq!(copy, parent);
        let owner_release: RefCount = std::mem::transmute(pc_slot(copy, 2));
        assert_eq!(owner_release(copy), 2);
        assert_eq!(query(ext, &iid, ptr::null_mut()), E_POINTER);
        assert_eq!(query(ext, ptr::null(), &mut copy), E_POINTER);
        assert!(copy.is_null());
        let unsupported: unsafe extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(pc_slot(ext, 63));
        assert_eq!(unsupported(ext), crate::util::E_NOTIMPL);
        ext
    }

    #[test]
    fn index_swaps_preserve_value_width_and_reject_short_words() {
        for (swap, expected) in [(0, [1,2,3,4]), (1, [2,1,4,3]), (2, [4,3,2,1]), (3, [3,4,1,2])] {
            let mut data = [1,2,3,4];
            assert!(swap_indices(&mut data, swap));
            assert_eq!(data, expected);
        }
        assert!(!swap_indices(&mut [0; 2], 2));
        assert!(!swap_indices(&mut [0; 4], 4));
    }

    #[test]
    fn resource_metadata_round_trips_and_null_sources_clear_outputs() {
        unsafe {
            let mut res: D3D11ChildObj = std::mem::zeroed();
            res.vtbl = child_res_vtbl_v2();
            res.trident_data = Mutex::default();
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.vtbl = context_x_vtbl_v2();
            ctx.refs = AtomicU32::new(1);
            ctx.abi_v2 = 1;
            let ext = check_extension(ptr::addr_of_mut!(ctx).cast(), CONTEXT_AUX);
            let child = ptr::addr_of_mut!(res).cast();
            let set: unsafe extern "system" fn(*mut c_void, *mut c_void, u32,u32,u32,u32,u64,u64,u64,u64) -> HRESULT =
                std::mem::transmute(pc_slot(ext, 10));
            let get: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut u32,*mut u32,*mut u32,*mut u32,
                *mut u64,*mut u64,*mut u64,*mut u64) -> HRESULT = std::mem::transmute(pc_slot(ext, 9));
            assert_eq!(set(ext, child, 1,2,3,4,5,6,7,u64::MAX), S_OK);
            let mut words = [0; 4];
            let mut values = [0; 4];
            let w = words.as_mut_ptr();
            let v = values.as_mut_ptr();
            let read = |p| get(ext, p, w,w.add(1),w.add(2),w.add(3), v,v.add(1),v.add(2),v.add(3));
            assert_eq!(read(child), S_OK);
            assert_eq!(words, [1,2,3,4]);
            assert_eq!(values, [5,6,7,u64::MAX]);
            assert_eq!(read(ptr::null_mut()), E_INVALIDARG);
            assert_eq!(words, [0; 4]);
            assert_eq!(values, [0; 4]);
            assert_eq!(release(ext.cast()), 0);
        }
    }

    #[test]
    fn device_reports_baseline_level_and_retains_its_owner() {
        unsafe {
            let mut dev = D3D11DeviceXObj {
                vtbl: device_x_vtbl(), refs: AtomicU32::new(1), abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC, inner: ptr::null_mut(), ctx_wrapper: ptr::null_mut(),
            };
            let ext = check_extension(ptr::addr_of_mut!(dev).cast(), DEVICE);
            let level: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(pc_slot(ext, 6));
            assert_eq!(level(ext), 1);
            assert_eq!(dev.refs.load(Ordering::Acquire), 2);
            assert_eq!(release(ext.cast()), 0);
            assert_eq!(dev.refs.load(Ordering::Acquire), 1);
        }
    }

    #[test]
    fn context_interfaces_share_identity_without_claiming_device_or_legacy_slots() {
        unsafe {
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.vtbl = context_x_vtbl_v2();
            ctx.refs = AtomicU32::new(1);
            ctx.abi_v2 = 1;
            let owner = ptr::addr_of_mut!(ctx).cast();
            for iid in [CONTEXT, CONTEXT_AUX] {
                let ext = check_extension(owner, iid);
                if iid == CONTEXT {
                    let write: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT =
                        std::mem::transmute(pc_slot(ext, 5));
                    assert_eq!(write(ext, 0xa208, 0x20), S_OK);
                    assert_eq!(write(ext, 0xa400, 0), E_INVALIDARG);
                    assert_eq!(ctx.trident_registers.get().unwrap()[0x208].load(Ordering::Acquire), 0x20);
                }
                let mut other = ptr::null_mut();
                let sibling = if iid == CONTEXT { CONTEXT_AUX } else { CONTEXT };
                assert_eq!(query(ext.cast(), &sibling, &mut other), S_OK);
                assert_eq!(ctx.refs.load(Ordering::Acquire), 3);
                assert_eq!(release(other.cast()), 0);
                assert_eq!(query(ext.cast(), &DEVICE, &mut other), E_NOINTERFACE);
                assert!(other.is_null());
                assert_eq!(release(ext.cast()), 0);
                assert_eq!(ctx.refs.load(Ordering::Acquire), 1);
            }
            ctx.abi_v2 = 0;
            let mut out = owner;
            assert_eq!(ctx_qi(owner, &CONTEXT, &mut out), E_NOINTERFACE);
            assert!(out.is_null());
        }
    }

    #[repr(C)]
    struct MockBuf {
        vtbl: *const [usize; 64],
        refs: AtomicU32,
        drops: *const AtomicU32,
        store: Vec<u8>,
    }

    unsafe extern "system" fn mock_buf_add(this: *mut c_void) -> u32 {
        (*(this as *mut MockBuf)).refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn mock_buf_rel(this: *mut c_void) -> u32 {
        let prev = (*(this as *mut MockBuf)).refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            (*(*(this as *mut MockBuf)).drops).fetch_add(1, Ordering::Relaxed);
            drop(Box::from_raw(this as *mut MockBuf));
        }
        prev - 1
    }

    /// Not a buffer, so that binding it does not look for guest memory behind it.
    unsafe extern "system" fn mock_buf_type(_: *mut c_void, dim: *mut u32) { *dim = 0; }

    #[repr(C)]
    struct MockDev {
        vtbl: *const [usize; 64],
        creates: Vec<(u32, windows::Win32::Graphics::Direct3D11::D3D11_USAGE, bool)>,
        drops: AtomicU32,
    }

    unsafe extern "system" fn mock_dev_create_buf(
        this: *mut c_void, desc: *const D3D11_BUFFER_DESC, init: *const c_void, out: *mut *mut c_void,
    ) -> HRESULT {
        static VTBL: OnceLock<[usize; 64]> = OnceLock::new();
        let vtbl = VTBL.get_or_init(|| {
            let mut v = [0usize; 64];
            v[1] = mock_buf_add as usize;
            v[2] = mock_buf_rel as usize;
            v[7] = mock_buf_type as usize;
            v
        });
        let dev = &mut *(this as *mut MockDev);
        let d = &*desc;
        dev.creates.push((d.ByteWidth, d.Usage, !init.is_null()));
        let mut store = vec![0u8; d.ByteWidth as usize];
        if !init.is_null() {
            let sd = &*(init as *const D3D11_SUBRESOURCE_DATA);
            if !sd.pSysMem.is_null() {
                ptr::copy_nonoverlapping(sd.pSysMem.cast::<u8>(), store.as_mut_ptr(), store.len());
            }
        }
        *out = Box::into_raw(Box::new(MockBuf { vtbl, refs: AtomicU32::new(1), drops: &dev.drops, store })).cast();
        S_OK
    }

    #[repr(C)]
    struct MockCtx {
        vtbl: *const [usize; 64],
        fail_map: bool,
        maps: Vec<u32>,
        binds: Vec<(*mut c_void, u32, u32)>,
        last_bytes: Vec<u8>,
    }

    unsafe extern "system" fn mock_ctx_map(
        this: *mut c_void, res: *mut c_void, _sub: u32, map_type: u32, _flags: u32, out: *mut D3D11_MAPPED_SUBRESOURCE,
    ) -> HRESULT {
        let ctx = &mut *(this as *mut MockCtx);
        ctx.maps.push(map_type);
        if ctx.fail_map {
            return crate::util::E_FAIL;
        }
        (*out).pData = (*(res as *mut MockBuf)).store.as_mut_ptr().cast();
        S_OK
    }

    unsafe extern "system" fn mock_ctx_unmap(_: *mut c_void, _: *mut c_void, _: u32) {}

    unsafe extern "system" fn mock_ctx_set_ib(this: *mut c_void, buf: *mut c_void, fmt: u32, off: u32) {
        let ctx = &mut *(this as *mut MockCtx);
        ctx.binds.push((buf, fmt, off));
        ctx.last_bytes = if buf.is_null() { Vec::new() } else { (*(buf as *mut MockBuf)).store.clone() };
    }

    unsafe fn make_mock_pair() -> (Box<MockDev>, Box<MockCtx>, D3D11DeviceXObj, D3D11ContextXV2Obj) {
        static DEV_V: OnceLock<[usize; 64]> = OnceLock::new();
        static CTX_V: OnceLock<[usize; 64]> = OnceLock::new();
        let dv = DEV_V.get_or_init(|| { let mut v = [0usize; 64]; v[3] = mock_dev_create_buf as usize; v });
        let cv = CTX_V.get_or_init(|| {
            let mut v = [0usize; 64];
            v[14] = mock_ctx_map as usize;
            v[15] = mock_ctx_unmap as usize;
            v[19] = mock_ctx_set_ib as usize;
            v
        });
        let mdev = Box::new(MockDev { vtbl: dv, creates: Vec::new(), drops: AtomicU32::new(0) });
        let mctx = Box::new(MockCtx { vtbl: cv, fail_map: false, maps: Vec::new(), binds: Vec::new(), last_bytes: Vec::new() });
        let dev = D3D11DeviceXObj {
            vtbl: device_x_vtbl(), refs: AtomicU32::new(1), abi_v2: 1,
            magic: DEVICE_WRAPPER_MAGIC, inner: ptr::null_mut(), ctx_wrapper: ptr::null_mut(),
        };
        let mut ctx = D3D11ContextXV2Obj::test_context();
        ctx.vtbl = context_x_vtbl_v2();
        ctx.refs = AtomicU32::new(1);
        ctx.abi_v2 = 1;
        ctx.trident_ib_ring.lock().unwrap().cap = 64;
        (mdev, mctx, dev, ctx)
    }

    #[test]
    fn ring_plan_aligns_offsets_and_discards_on_first_use_and_wrap() {
        assert_eq!(plan_write(0, 64, 6), Some((0, true)));
        assert_eq!(plan_write(6, 64, 16), Some((16, false)));
        assert_eq!(plan_write(16, 64, 48), Some((16, false)));
        assert_eq!(plan_write(32, 64, 40), Some((0, true)));
        assert_eq!(plan_write(0, 64, 0), None);
        assert_eq!(plan_write(0, 64, 65), None);
        assert_eq!(plan_write(u32::MAX - 2, u32::MAX, 4), Some((0, true)));
    }

    #[test]
    fn ring_indices_reuses_one_dynamic_buffer_swaps_and_wraps() {
        unsafe {
            let (mut mdev, mut mctx, mut dev, mut ctx) = make_mock_pair();
            dev.inner = mdev.as_mut() as *mut MockDev as *mut c_void;
            ctx.dev_wrapper = ptr::addr_of_mut!(dev).cast();
            ctx.inner = mctx.as_mut() as *mut MockCtx as *mut c_void;
            let mut ext = Extension { vtbl: ptr::null(), refs: AtomicU32::new(1), iid: CONTEXT, owner: ptr::addr_of_mut!(ctx).cast() };
            let i16_in = [1u8, 2, 3, 4, 5, 6];
            assert_eq!(indices(&mut ext, 0, 1, 6, i16_in.as_ptr().cast()), S_OK);
            assert_eq!(mdev.creates, vec![(64, D3D11_USAGE_DYNAMIC, false)]);
            assert_eq!(mctx.maps, vec![MAP_WRITE_DISCARD]);
            assert_eq!(mctx.binds.last().map(|b| (b.1, b.2)), Some((57, 0)));
            assert_eq!(&mctx.last_bytes[..6], &[2, 1, 4, 3, 6, 5]);
            let i32_in: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            assert_eq!(indices(&mut ext, 1, 2, 16, i32_in.as_ptr().cast()), S_OK);
            assert_eq!(mdev.creates.len(), 1);
            assert_eq!(mctx.maps, vec![MAP_WRITE_DISCARD, MAP_WRITE_NO_OVERWRITE]);
            assert_eq!(mctx.binds.last().map(|b| (b.1, b.2)), Some((42, 16)));
            assert_eq!(&mctx.last_bytes[16..20], &[4, 3, 2, 1]);
            let wrap_in = [0xAAu8; 40];
            assert_eq!(indices(&mut ext, 0, 0, 40, wrap_in.as_ptr().cast()), S_OK);
            assert_eq!(mdev.creates.len(), 1);
            assert_eq!(mctx.maps, vec![MAP_WRITE_DISCARD, MAP_WRITE_NO_OVERWRITE, MAP_WRITE_DISCARD]);
            assert_eq!(mctx.binds.last().map(|b| (b.1, b.2)), Some((57, 0)));
            assert_eq!(&mctx.last_bytes[..40], &wrap_in[..]);
            drop(ctx);
            assert_eq!(mdev.drops.load(Ordering::Acquire), 1);
        }
    }

    #[test]
    fn ring_indices_falls_back_on_map_failure_oversize_and_deferred_and_rejects_bad_swap() {
        unsafe {
            let (mut mdev, mut mctx, mut dev, mut ctx) = make_mock_pair();
            dev.inner = mdev.as_mut() as *mut MockDev as *mut c_void;
            ctx.dev_wrapper = ptr::addr_of_mut!(dev).cast();
            ctx.inner = mctx.as_mut() as *mut MockCtx as *mut c_void;
            let mut ext = Extension { vtbl: ptr::null(), refs: AtomicU32::new(1), iid: CONTEXT, owner: ptr::addr_of_mut!(ctx).cast() };
            let tiny = [1u8, 2];
            assert_eq!(indices(&mut ext, 0, 4, 2, tiny.as_ptr().cast()), E_INVALIDARG);
            assert_eq!(indices(&mut ext, 0, 2, 2, tiny.as_ptr().cast()), E_INVALIDARG);
            assert!(mdev.creates.is_empty() && mctx.maps.is_empty());
            let big = [0x33u8; 80];
            assert_eq!(indices(&mut ext, 0, 0, 80, big.as_ptr().cast()), S_OK);
            assert_eq!(mdev.creates, vec![(80, D3D11_USAGE_IMMUTABLE, true)]);
            assert_eq!(ctx.trident_ib_ring.lock().unwrap().pos, 0);
            mctx.fail_map = true;
            let small = [1u8, 2, 3, 4];
            assert_eq!(indices(&mut ext, 0, 0, 4, small.as_ptr().cast()), S_OK);
            assert_eq!(mdev.creates.last(), Some(&(4, D3D11_USAGE_IMMUTABLE, true)));
            assert_eq!(ctx.trident_ib_ring.lock().unwrap().pos, 0);
            mctx.fail_map = false;
            ctx.recorder = Box::into_raw(Box::new(DeferredRecorder::new()));
            let before_maps = mctx.maps.len();
            assert_eq!(indices(&mut ext, 1, 0, 4, small.as_ptr().cast()), S_OK);
            assert_eq!(mctx.maps.len(), before_maps);
            assert_eq!(mdev.creates.last(), Some(&(4, D3D11_USAGE_IMMUTABLE, true)));
            let rec = Box::from_raw(ctx.recorder);
            ctx.recorder = ptr::null_mut();
            assert!(matches!(rec.cmds.as_slice(), [RecCmd::IASetIndexBuffer { pc_fmt: 42, offset: 0, .. }]));
            drop(rec);
            if !ctx.bound_ib.child.is_null() {
                child_release(ctx.bound_ib.child);
                ctx.bound_ib.child = ptr::null_mut();
            }
        }
    }
}
