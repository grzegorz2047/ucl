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

unsafe extern "system" fn indices(this: *mut Extension, format: u32, swap: u32, bytes: u32,
    src: *const c_void) -> HRESULT
{
    let ctx = (*this).owner;
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| crate::xlog_info!("d3d11x: virtual GPU context[4] indices"));
    if format > 1 || bytes == 0 || !bytes.is_multiple_of(2 << format) || readable_cpu_prefix(src, bytes as usize) < bytes as usize {
        return E_INVALIDARG;
    }
    let mut copy;
    let data = if swap == 0 {
        src
    } else {
        copy = std::slice::from_raw_parts(src.cast::<u8>(), bytes as usize).to_vec();
        if !swap_indices(&mut copy, swap) { return E_INVALIDARG; }
        copy.as_ptr().cast()
    };
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: bytes, Usage: D3D11_USAGE_IMMUTABLE, BindFlags: 2, ..Default::default()
    };
    let init = D3D11_SUBRESOURCE_DATA { pSysMem: data, ..Default::default() };
    let dev = (*ctx.cast::<D3D11ContextXV2Obj>()).dev_wrapper;
    let mut buf = ptr::null_mut();
    let hr = dev_create_buffer(dev, &desc, ptr::addr_of!(init).cast(), &mut buf);
    if hr >= 0 && !buf.is_null() {
        ctx_ia_set_index_buffer(ctx, buf, format, 0);
        (*ctx.cast::<D3D11ContextXV2Obj>()).index_copy
            .set(std::slice::from_raw_parts(data.cast(), bytes as usize), 2 << format);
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
}
