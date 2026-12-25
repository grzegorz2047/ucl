//! Keeps inline vertex data in GPU buffers while guest memory is unchanged. Bytes that stay the
//! same from one frame to a later one get a buffer, which is used until the page watch sees a
//! write. If anything is not known, the data goes through the ring as before.
use super::*;
use std::collections::HashMap;

/// The longest range that `era32::aliases_of_range` takes.
const MAX_LEN: usize = 4 << 20;
const MAX_BYTES: usize = 96 << 20;
const MAX_ENTRIES: usize = 8192;
const MAX_NEW_PER_FRAME: u32 = 32;
/// The last vertex can have an element past the stride: at most the largest element offset and
/// four 32-bit components.
const TAIL: usize = 2048 + 16;

fn buffer_size(len: usize) -> usize {
    (len + TAIL).next_multiple_of(16)
}

struct Entry {
    hash: Option<u64>,
    /// Frame in which `hash` was taken.
    since: u64,
    /// Frame of the last bind.
    used: u64,
    /// The data goes through the ring until this frame.
    retry: u64,
    misses: u32,
    kept: Option<(RetainedPc, tex_watch::WatchToken)>,
}

impl Entry {
    /// Data that changes again and again stays with the ring for longer each time.
    fn changed(&mut self, frame: u64) {
        self.misses = if frame.saturating_sub(self.since) < 16 { (self.misses + 1).min(6) } else { 0 };
        self.retry = frame + (2u64 << self.misses);
        self.hash = None;
    }
}

#[derive(Default)]
pub(super) struct VbCache {
    /// By address, length and byte swap.
    entries: HashMap<(usize, usize, u32), Entry>,
    /// Size of all kept buffers.
    bytes: usize,
    frame: u64,
    /// Buffers made in this frame.
    made: u32,
    swept: u64,
}

impl VbCache {
    fn next_frame(&mut self, frame: u64) {
        (self.frame, self.made) = (frame, 0);
        if frame.saturating_sub(self.swept) < 16 { return; }
        self.swept = frame;
        // Drop what the title no longer binds.
        let bytes = &mut self.bytes;
        self.entries.retain(|key, e| {
            let limit = if e.kept.is_some() { 300 } else { 16 };
            let keep = frame.saturating_sub(e.used) < limit;
            if !keep && e.kept.is_some() { *bytes -= buffer_size(key.1); }
            keep
        });
    }

    /// The buffer of this data, if guest memory has not changed since it was made.
    pub(super) fn get(&mut self, va: usize, len: usize, endian_swap: u32) -> Option<*mut c_void> {
        let frame = tex_watch::frame();
        if frame != self.frame { self.next_frame(frame); }
        let e = self.entries.get_mut(&(va, len, endian_swap))?;
        e.used = frame;
        let (buf, token) = e.kept.as_ref()?;
        // Guest memory is behind the GPU until the export lands.
        if memexport::overlaps_dirty(va, len) { return None; }
        if tex_watch::is_clean(token, guest_bytes_hash) { return Some(buf.as_ptr()); }
        e.kept = None;
        self.bytes -= buffer_size(len);
        e.changed(frame);
        None
    }

    /// Makes a buffer of `data` in guest memory if it is the same as in an earlier frame. Call it
    /// after `get`.
    pub(super) unsafe fn make(&mut self, dev: *mut c_void, data: &[u8], endian_swap: u32) -> Option<*mut c_void> {
        let (va, len, frame) = (data.as_ptr() as usize, data.len(), tex_watch::frame());
        if dev.is_null() || len > MAX_LEN || !tex_watch::enabled() { return None; }
        let key = (va, len, endian_swap);
        if self.entries.len() >= MAX_ENTRIES && !self.entries.contains_key(&key) { return None; }
        let e = self.entries.entry(key).or_insert(Entry {
            hash: None, since: frame, used: frame, retry: frame + 1, misses: 0, kept: None,
        });
        let full = self.made >= MAX_NEW_PER_FRAME || self.bytes + buffer_size(len) > MAX_BYTES;
        if e.kept.is_some() || frame < e.retry || (full && e.hash.is_some()) { return None; }
        let hash = guest_bytes_hash(data);
        if e.hash != Some(hash) {
            if e.hash.is_some() {
                e.changed(frame);
            } else {
                (e.hash, e.since, e.retry) = (Some(hash), frame, frame + 1);
            }
            return None;
        }
        self.made += 1;
        e.retry = frame + 60; // if it fails
        // A page that is not watched could change and change back while it is copied.
        let token = tex_watch::arm_range(va, len, guest_bytes_hash).filter(|t| t.fully_watched())?;
        let mut bytes = Vec::with_capacity(buffer_size(len));
        bytes.extend_from_slice(data);
        apply_gcn_endian_swap(&mut bytes, endian_swap);
        bytes.resize(buffer_size(len), 0);
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: bytes.len() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_VERTEX_BUFFER.0 as u32,
            ..Default::default()
        };
        let init = D3D11_SUBRESOURCE_DATA { pSysMem: bytes.as_ptr().cast(), SysMemPitch: 0, SysMemSlicePitch: 0 };
        let create: unsafe extern "system" fn(
            *mut c_void, *const D3D11_BUFFER_DESC, *const D3D11_SUBRESOURCE_DATA, *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(dev, 3));
        let mut buf = RetainedPc(ptr::null_mut());
        if create(dev, &desc, &init, &mut buf.0) < 0 || buf.0.is_null() { return None; }
        // The watch was on before the copy, so it has seen a write in between.
        if !tex_watch::is_clean(&token, guest_bytes_hash) {
            e.changed(frame);
            return None;
        }
        let made = buf.as_ptr();
        e.kept = Some((buf, token));
        self.bytes += buffer_size(len);
        Some(made)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tex_watch::tests as watch;
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };

    #[repr(C)]
    struct Buffer { vtbl: *const usize, kept: bool, released: u32, bytes: Vec<u8> }

    /// The host device and its context.
    #[repr(C)]
    struct Host { vtbl: *const usize, buffers: Vec<Box<Buffer>>, maps: u32, bound: *const Buffer }

    unsafe extern "system" fn noop() -> u32 { 0 }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*this.cast::<Buffer>()).released += 1;
        0
    }
    unsafe extern "system" fn create(
        this: *mut c_void, desc: *const D3D11_BUFFER_DESC, init: *const D3D11_SUBRESOURCE_DATA, out: *mut *mut c_void,
    ) -> HRESULT {
        let (host, len) = (&mut *this.cast::<Host>(), (*desc).ByteWidth as usize);
        let bytes = if init.is_null() {
            vec![0xcc; len]
        } else {
            std::slice::from_raw_parts((*init).pSysMem.cast::<u8>(), len).to_vec()
        };
        let kept = (*desc).Usage == D3D11_USAGE_DEFAULT;
        let mut buffer = Box::new(Buffer { vtbl: host.vtbl, kept, released: 0, bytes });
        *out = ptr::addr_of_mut!(*buffer).cast();
        host.buffers.push(buffer);
        S_OK
    }
    unsafe extern "system" fn map(
        this: *mut c_void, buffer: *mut c_void, _: u32, _: u32, _: u32, out: *mut D3D11_MAPPED_SUBRESOURCE,
    ) -> HRESULT {
        (*this.cast::<Host>()).maps += 1;
        let buffer = &mut *buffer.cast::<Buffer>();
        (*out).pData = buffer.bytes.as_mut_ptr().cast();
        S_OK
    }
    unsafe extern "system" fn set_vb(
        this: *mut c_void, _: u32, _: u32, buffers: *const *mut c_void, _: *const u32, _: *const u32,
    ) {
        (*this.cast::<Host>()).bound = (*buffers).cast::<Buffer>();
    }

    fn vtbl() -> *const usize {
        static V: OnceLock<[usize; 128]> = OnceLock::new();
        V.get_or_init(|| {
            let mut v = [noop as usize; 128];
            v[2] = release as usize;
            v[3] = create as usize;
            v[14] = map as usize;
            v[18] = set_vb as usize;
            v
        }).as_ptr()
    }

    /// A context with two pages of vertex data. The fields drop in this order.
    struct Title {
        ctx: Box<D3D11ContextXV2Obj>,
        _dev: Box<D3D11DeviceXObj>,
        host: Box<Host>,
        va: usize,
        _watch: std::sync::MutexGuard<'static, ()>,
    }

    impl Title {
        unsafe fn new() -> Self {
            let _watch = watch::lock();
            watch::watch_plain_pages();
            let va = VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(va, 0);
            for (i, b) in std::slice::from_raw_parts_mut(va as *mut u8, 8192).iter_mut().enumerate() { *b = i as u8; }
            let mut host = Box::new(Host { vtbl: vtbl(), buffers: Vec::new(), maps: 0, bound: ptr::null() });
            let inner: *mut c_void = ptr::addr_of_mut!(*host).cast();
            let mut dev = Box::new(D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner,
                ctx_wrapper: ptr::null_mut(),
            });
            let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
            ctx.abi_v2 = 1;
            ctx.dev_wrapper = ptr::addr_of_mut!(*dev).cast();
            ctx.inner = inner;
            Self { ctx, _dev: dev, host, va, _watch }
        }

        fn this(&mut self) -> *mut c_void {
            ptr::addr_of_mut!(*self.ctx).cast()
        }

        /// Binds 64 bytes, checks what the GPU gets, and tells if it is a kept buffer.
        unsafe fn bind(&mut self, at: usize, swap: u32) -> bool {
            let (va, inner) = (self.va + at, self.ctx.inner);
            assert!(upload_and_bind_ce_inline_vb(self.this(), inner, 3, va, 64, 16, swap));
            let mut expected = std::slice::from_raw_parts(va as *const u8, 64).to_vec();
            apply_gcn_endian_swap(&mut expected, swap);
            let bound = &*self.host.bound;
            assert_eq!((&bound.bytes[..64], bound.released), (&expected[..], 0));
            if bound.kept {
                assert!(bound.bytes.len() >= 64 + TAIL && bound.bytes[64..].iter().all(|&b| b == 0));
            }
            bound.kept
        }

        /// Binds once per frame until the data has a buffer.
        unsafe fn keep(&mut self, at: usize, swap: u32) {
            for _ in 0..2000 {
                tex_watch::on_frame();
                if self.bind(at, swap) { return; }
            }
            panic!("the data never got a buffer");
        }

        fn made(&self) -> usize {
            self.host.buffers.iter().filter(|b| b.kept).count()
        }

        fn all_released(&self) -> bool {
            self.host.buffers.iter().all(|b| !b.kept || b.released == 1)
        }
    }

    impl Drop for Title {
        fn drop(&mut self) {
            tex_watch::unprotect_all();
            unsafe { VirtualFree(self.va as *mut c_void, 0, MEM_RELEASE); }
        }
    }

    #[test]
    fn unchanged_data_stays_in_its_buffer_until_a_write() {
        unsafe {
            let mut t = Title::new();
            for swap in [0, 2] {
                loop {
                    let epochs = watch::epochs();
                    t.keep(0, swap);
                    let before = (t.host.maps, t.host.buffers.len());
                    ctx_clear_state(t.this());
                    let kept = t.bind(0, swap);
                    // Another test can end every watch.
                    if watch::epochs() == epochs {
                        assert!(kept);
                        assert_eq!((t.host.maps, t.host.buffers.len()), before);
                        break;
                    }
                }
                let byte = (t.va + 5) as *mut u8;
                byte.write_volatile(!byte.read());
                assert!(!t.bind(0, swap));
                assert!(t.all_released());
            }
            // A buffer that is no longer bound is given back.
            t.keep(4096, 0);
            for _ in 0..400 { tex_watch::on_frame(); }
            assert!(!t.bind(0, 0));
            assert!(t.all_released());
            assert_eq!(t.ctx.inline_vbs.bytes, 0);
        }
    }

    #[test]
    fn data_that_does_not_last_goes_through_the_ring() {
        unsafe {
            let mut t = Title::new();
            // The same bytes in one frame say nothing about the next one.
            for at in (64..4096).step_by(64) {
                let frame = tex_watch::frame();
                let kept = (0..5).any(|_| t.bind(at, 0));
                if tex_watch::frame() == frame {
                    assert!(!kept);
                    break;
                }
            }
            for (every, most) in [(1, 0), (5, 10)] {
                let before = t.made();
                for n in 0..300u32 {
                    if n % every == 0 { (t.va as *mut u32).write_volatile(n); }
                    tex_watch::on_frame();
                    t.bind(0, 0);
                }
                assert!(t.made() - before <= most);
            }
        }
    }
}
