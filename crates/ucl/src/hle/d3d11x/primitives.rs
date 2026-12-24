//! Indexed quad lists and triangle fans, which desktop D3D11 cannot draw.
//! Their indices are rewritten as a triangle list for the draw.
use super::*;

const TRIFAN: u32 = 5;
const QUADLIST: u32 = 19;

/// The indices last given through the virtual GPU interface. Their host buffer
/// is immutable and has no guest address, so a draw could not read them back.
#[derive(Default)]
pub(super) struct IndexCopy {
    bytes: Vec<u8>,
    width: usize,
}

impl IndexCopy {
    pub(super) fn set(&mut self, bytes: &[u8], width: usize) {
        self.bytes.clear();
        self.bytes.extend_from_slice(bytes);
        self.width = width;
    }

    pub(super) fn clear(&mut self) {
        self.bytes.clear();
    }
}

/// The index buffer to put back after an expanded draw.
pub(super) struct Expanded {
    pub(super) count: u32,
    buffer: *mut c_void,
    previous: (*mut c_void, u32, u32),
}

type SetIndexBuffer = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32);
type Release = unsafe extern "system" fn(*mut c_void) -> u32;

impl Expanded {
    pub(super) unsafe fn restore(self, inner: *mut c_void) {
        let set: SetIndexBuffer = std::mem::transmute(pc_slot(inner, 19));
        let (buffer, format, offset) = self.previous;
        set(inner, buffer, format, offset);
        for buffer in [buffer, self.buffer] {
            if !buffer.is_null() {
                let release: Release = std::mem::transmute(pc_slot(buffer, 2));
                release(buffer);
            }
        }
    }
}

/// `count` indices from `start` as a triangle list. An incomplete last quad is dropped.
fn triangles(primitive: u32, bytes: &[u8], width: usize, start: u32, count: u32) -> Option<Vec<u32>> {
    let first = (start as usize).checked_mul(width)?;
    let end = first.checked_add((count as usize).checked_mul(width)?)?;
    let indices: Vec<u32> = bytes.get(first..end)?.chunks_exact(width).map(|i| match *i {
        [a, b] => u16::from_le_bytes([a, b]) as u32,
        [a, b, c, d] => u32::from_le_bytes([a, b, c, d]),
        _ => 0,
    }).collect();
    let list: Vec<u32> = match primitive {
        QUADLIST => indices.chunks_exact(4).flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]).collect(),
        TRIFAN => indices.get(1..)?.windows(2).flat_map(|e| [indices[0], e[0], e[1]]).collect(),
        _ => return None,
    };
    (!list.is_empty()).then_some(list)
}

/// Binds the triangle list of an indexed quad or fan draw. `None` leaves the draw as it is.
pub(super) unsafe fn bind_expanded(this: *mut c_void, inner: *mut c_void, count: u32, start: u32) -> Option<Expanded> {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return None;
    }
    let v2 = &*(this as *const D3D11ContextXV2Obj);
    let primitive = if v2.udm_topology > 64 { (v2.udm_topology >> 41) as u32 & 0x3F } else { 0 };
    if !matches!(primitive, TRIFAN | QUADLIST) || v2.dev_wrapper.is_null() {
        return None;
    }
    let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut u32, *mut u32) =
        std::mem::transmute(pc_slot(inner, 80));
    let mut previous = (ptr::null_mut(), 0, 0);
    get(inner, &mut previous.0, &mut previous.1, &mut previous.2);
    let list = if !v2.index_copy.bytes.is_empty() {
        triangles(primitive, &v2.index_copy.bytes, v2.index_copy.width, start, count)
    } else {
        guest_triangles(primitive, &v2.bound_ib, previous.2, start, count)
    };
    let buffer = list.as_ref().map_or(ptr::null_mut(), |list| create(v2.dev_wrapper, list));
    let expanded = Expanded { count: list.map_or(0, |l| l.len() as u32), buffer, previous };
    if buffer.is_null() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::xlog_warn!(
            "d3d11x: indexed primitive {primitive} (count={count}) has no readable indices, drawn as triangles"));
        expanded.restore(inner);
        return None;
    }
    let set: SetIndexBuffer = std::mem::transmute(pc_slot(inner, 19));
    set(inner, buffer, 42 /* DXGI_FORMAT_R32_UINT */, 0);
    Some(expanded)
}

/// Indices of a placement buffer, read from guest memory unless the GPU wrote them.
unsafe fn guest_triangles(primitive: u32, ib: &BoundPlacementBuf, offset: u32, start: u32, count: u32) -> Option<Vec<u32>> {
    if ib.base_va == 0 || !matches!(ib.stride, 2 | 4) || ib.child.is_null()
        || (*ib.child.cast::<D3D11ChildObj>()).dma_written.load(Ordering::Acquire)
    {
        return None;
    }
    let va = (ib.base_va + offset as usize) as *const c_void;
    let len = (start as usize + count as usize) * ib.stride as usize;
    memexport::before_cpu_read(va as usize, len);
    if offset as usize + len > ib.byte_width as usize || readable_cpu_bytes(va) < len {
        return None;
    }
    triangles(primitive, std::slice::from_raw_parts(va.cast(), len), ib.stride as usize, start, count)
}

unsafe fn create(dev_wrapper: *mut c_void, indices: &[u32]) -> *mut c_void {
    let dev = unwrap_pc_device(dev_wrapper);
    if dev.is_null() {
        return ptr::null_mut();
    }
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: std::mem::size_of_val(indices) as u32,
        Usage: D3D11_USAGE_IMMUTABLE,
        BindFlags: 0x2, // D3D11_BIND_INDEX_BUFFER
        ..Default::default()
    };
    let init = D3D11_SUBRESOURCE_DATA { pSysMem: indices.as_ptr().cast(), ..Default::default() };
    let create: unsafe extern "system" fn(
        *mut c_void, *const D3D11_BUFFER_DESC, *const D3D11_SUBRESOURCE_DATA, *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(dev, 3));
    let mut buffer = ptr::null_mut();
    if create(dev, &desc, &init, &mut buffer) < 0 { ptr::null_mut() } else { buffer }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quads_and_fans_become_triangle_lists() {
        let short: Vec<u8> = [9u16, 1, 2, 3, 4, 5, 6, 7, 0xFFFF, 8].iter().flat_map(|i| i.to_le_bytes()).collect();
        assert_eq!(triangles(QUADLIST, &short, 2, 1, 8), Some(vec![1, 2, 3, 1, 3, 4, 5, 6, 7, 5, 7, 0xFFFF]));
        assert_eq!(triangles(QUADLIST, &short, 2, 0, 6), Some(vec![9, 1, 2, 9, 2, 3]));
        assert_eq!(triangles(TRIFAN, &short, 2, 0, 5), Some(vec![9, 1, 2, 9, 2, 3, 9, 3, 4]));
        let wide: Vec<u8> = [70_000u32, 1, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
        assert_eq!(triangles(QUADLIST, &wide, 4, 0, 4), Some(vec![70_000, 1, 2, 70_000, 2, 3]));
        assert_eq!(triangles(QUADLIST, &wide, 4, 1, 4), None);
        assert_eq!(triangles(QUADLIST, &wide, 4, 0, 3), None);
        assert_eq!(triangles(TRIFAN, &wide, 4, 0, 2), None);
        assert_eq!(triangles(4, &wide, 4, 0, 4), None);
    }

    #[repr(C)]
    struct Host {
        vtbl: *const usize,
        refs: u32,
        bound: (*mut c_void, u32, u32),
        created: Vec<u32>,
        draws: Vec<(u32, u32, i32, Vec<u32>)>,
        buffer: *mut Host,
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let host = &mut *(this as *mut Host);
        host.refs -= 1;
        host.refs
    }
    unsafe extern "system" fn create_buffer(this: *mut c_void, desc: *const D3D11_BUFFER_DESC,
        init: *const D3D11_SUBRESOURCE_DATA, out: *mut *mut c_void) -> HRESULT
    {
        let buffer = (*(this as *mut Host)).buffer;
        (*buffer).refs = 1;
        (*buffer).created = std::slice::from_raw_parts((*init).pSysMem.cast::<u32>(), (*desc).ByteWidth as usize / 4).to_vec();
        *out = buffer.cast();
        S_OK
    }
    unsafe extern "system" fn set_ib(this: *mut c_void, buffer: *mut c_void, format: u32, offset: u32) {
        (*(this as *mut Host)).bound = (buffer, format, offset);
    }
    unsafe extern "system" fn get_ib(this: *mut c_void, buffer: *mut *mut c_void, format: *mut u32, offset: *mut u32) {
        (*buffer, *format, *offset) = (*(this as *mut Host)).bound;
        if !(*buffer).is_null() {
            (*(*buffer).cast::<Host>()).refs += 1;
        }
    }
    unsafe extern "system" fn draw_indexed(this: *mut c_void, count: u32, start: u32, base: i32) {
        let host = &mut *(this as *mut Host);
        let indices = (*host.bound.0.cast::<Host>()).created.clone();
        host.draws.push((count, start, base, indices));
    }
    unsafe extern "system" fn topology(_: *mut c_void, _: u32) {}

    #[test]
    fn an_indexed_quad_draw_uses_triangles_and_puts_the_index_buffer_back() {
        unsafe {
            let mut slots = [0usize; 120];
            slots[2] = release as usize;
            slots[3] = create_buffer as usize;
            let host = |slots: &[usize; 120]| Host {
                vtbl: slots.as_ptr(), refs: 1, bound: (ptr::null_mut(), 0, 0),
                created: Vec::new(), draws: Vec::new(), buffer: ptr::null_mut(),
            };
            let mut context_slots = slots;
            context_slots[12] = draw_indexed as usize;
            context_slots[19] = set_ib as usize;
            context_slots[24] = topology as usize;
            context_slots[80] = get_ib as usize;
            let (mut original, mut temporary) = (host(&slots), host(&slots));
            let mut device = host(&slots);
            device.buffer = &mut temporary;
            let mut context = host(&context_slots);
            context.bound = (ptr::addr_of_mut!(original).cast(), 57, 6);
            let mut dev = D3D11DeviceXObj {
                vtbl: device_x_vtbl(), refs: AtomicU32::new(1), abi_v2: 1, magic: DEVICE_WRAPPER_MAGIC,
                inner: ptr::addr_of_mut!(device).cast(), ctx_wrapper: ptr::null_mut(),
            };
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.inner = ptr::addr_of_mut!(context).cast();
            ctx.dev_wrapper = ptr::addr_of_mut!(dev).cast();
            ctx.index_copy.set(&[4, 0, 5, 0, 6, 0, 7, 0], 2);
            let this = ptr::addr_of_mut!(ctx).cast();

            ctx.udm_topology = 19 << 41;
            ctx_draw_indexed(this, 4 << 32, 10);
            assert_eq!(context.draws, [(6, 0, 10, vec![4, 5, 6, 4, 6, 7])]);
            assert_eq!(context.bound, (ptr::addr_of_mut!(original).cast(), 57, 6));
            assert_eq!((original.refs, temporary.refs), (1, 0));

            // A triangle list keeps the title's own index buffer and range.
            ctx.udm_topology = 4 << 41;
            ctx_draw_indexed(this, 3 << 32 | 1, 0);
            assert_eq!(context.draws[1], (3, 1, 0, Vec::new()));
        }
    }
}
