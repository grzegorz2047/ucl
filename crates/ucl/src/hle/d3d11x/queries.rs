//! V2 memory waits and timestamps on the host submission timeline.
use super::{ctx_recorder, d3d11_diag_enabled, memexport, writable_cpu_prefix, D3D11DeviceXObj, RecCmd};
use crate::util::{HRESULT, S_OK};
use std::ffi::c_void;
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

pub(super) const WAIT_TIMEOUT_HR: HRESULT = 0x8007_05b4u32 as i32;

/// The value for a timestamp at `dst`, or the error if it cannot be written there.
/// All timestamps are in the same 99.75 MHz domain. Sampling QPC at submission
/// approximates their interval, not GPU completion time.
unsafe fn sample(dst: *mut u64) -> Result<u64, HRESULT> {
    if !dst.is_aligned() || writable_cpu_prefix(dst.cast(), 8) < 8 {
        return Err(E_POINTER);
    }
    static HZ: OnceLock<i64> = OnceLock::new();
    let hz = *HZ.get_or_init(|| {
        let mut f = 0;
        QueryPerformanceFrequency(&mut f);
        f
    });
    let mut counter = 0;
    if hz <= 0 || QueryPerformanceCounter(&mut counter) == 0 || counter < 0 {
        return Err(E_FAIL);
    }
    Ok((counter as u128 * 99_750_000 / hz as u128) as u64)
}

unsafe fn timestamp(dst: *mut u64) -> HRESULT {
    match sample(dst) {
        Ok(ticks) => {
            dst.write_volatile(ticks);
            S_OK
        }
        Err(hr) => hr,
    }
}

/// Whether `word` ends a wait. `None` if the comparison is not known.
fn satisfies(word: u32, comparison: u32, reference: u32, mask: u32) -> Option<bool> {
    match comparison {
        4 => Some(word & mask <= reference),
        7 => Some(word & mask >= reference),
        _ => None,
    }
}

pub(super) unsafe extern "system" fn device_timestamp(
    this: *mut c_void, dst: *mut u64, other: *mut c_void,
) -> HRESULT {
    if this.is_null() { return E_POINTER; }
    if (*this.cast::<D3D11DeviceXObj>()).abi_v2 != 1 {
        return super::dev_x66(this, dst as usize, other as usize, 0);
    }
    if d3d11_diag_enabled() {
        static FIRST: Once = Once::new();
        FIRST.call_once(|| crate::xlog_info!("d3d11x: DeviceX[66] timestamp dst={dst:p} other={other:p}"));
    }
    // An older timestamp that a context has queued for this address must not land on the new one.
    memexport::before_cpu_read(dst as usize, 8);
    // Only the first output has a confirmed layout.
    timestamp(dst)
}

#[derive(Clone, Copy)]
pub(super) enum Command {
    Timestamp(usize),
    Wait { address: usize, comparison: u32, reference: u32, mask: u32 },
}

impl Command {
    unsafe fn submit(self, ctx: *mut c_void) -> HRESULT {
        if ctx.is_null() { return E_POINTER; }
        if let Some(rec) = ctx_recorder(ctx) {
            rec.cmds.push(RecCmd::Query(self));
            S_OK
        } else {
            match self {
                // Like every end-of-pipe value it lands after the exports before it.
                Self::Timestamp(dst) => match sample(dst as *mut u64) {
                    Ok(ticks) => {
                        memexport::write_eop(ctx, dst, ticks, true);
                        S_OK
                    }
                    Err(hr) => hr,
                },
                Self::Wait { address, comparison, reference, mask } => {
                    // The GPU would write the values that this context has queued before it comes
                    // to the wait, so the CPU need not wait for them to land.
                    let queued = memexport::queued_word(ctx, address);
                    if queued.and_then(|w| satisfies(w, comparison, reference, mask)) == Some(true) {
                        return S_OK;
                    }
                    memexport::before_cpu_read_all();
                    self.execute()
                }
            }
        }
    }

    pub(super) unsafe fn execute(self) -> HRESULT {
        match self {
            Self::Timestamp(dst) => timestamp(dst as *mut u64),
            Self::Wait { address, comparison, reference, mask } => {
                // The producer can run on a different thread. Never change its
                // word or hang submission waiting for a future command.
                let start = Instant::now();
                loop {
                    let mut word = 0u32;
                    if ReadProcessMemory(
                        GetCurrentProcess(), address as _, std::ptr::addr_of_mut!(word).cast(), 4, std::ptr::null_mut(),
                    ) == 0 {
                        return E_POINTER;
                    }
                    let Some(ready) = satisfies(word, comparison, reference, mask) else { return E_NOTIMPL };
                    if ready { return S_OK; }
                    if start.elapsed() >= Duration::from_millis(1) {
                        if d3d11_diag_enabled() {
                            static FIRST: Once = Once::new();
                            FIRST.call_once(|| crate::xlog_warn!("d3d11x: v2 wait timed out, word={word:#x} reference={reference:#x}"));
                        }
                        return WAIT_TIMEOUT_HR;
                    }
                    std::thread::yield_now();
                }
            }
        }
    }
}

pub(super) unsafe extern "system" fn wait_on_address(
    ctx: *mut c_void, word: *const u32, flags: u32, comparison: u32, reference: u32, mask: u32,
) -> HRESULT {
    if d3d11_diag_enabled() {
        static FIRST: Once = Once::new();
        FIRST.call_once(|| crate::xlog_info!(
            "d3d11x: v2 m_Function[254] word={word:p} flags={flags:#x} comparison={comparison} ref={reference:#x} mask={mask:#x}"
        ));
    }
    if flags != 0 || !matches!(comparison, 4 | 7) { return E_NOTIMPL; }
    if word.is_null() || !word.is_aligned() { return E_INVALIDARG; }
    Command::Wait { address: word as usize, comparison, reference, mask }.submit(ctx)
}

pub(super) unsafe extern "system" fn write_timestamp(ctx: *mut c_void, dst: *mut u64) -> HRESULT {
    if d3d11_diag_enabled() {
        static FIRST: Once = Once::new();
        FIRST.call_once(|| crate::xlog_info!("d3d11x: v2 m_Function[255] timestamp dst={dst:p}"));
    }
    if dst.is_null() || !dst.is_aligned() { return E_POINTER; }
    Command::Timestamp(dst as usize).submit(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{context_x_vtbl_v2, device_x_vtbl, D3D11ContextXV2Obj, DeferredRecorder};

    #[test]
    fn bounded_memory_comparisons_leave_the_word_unchanged() {
        unsafe {
            assert_eq!(context_x_vtbl_v2()[254], wait_on_address as usize);
            let mut context = D3D11ContextXV2Obj::test_context();
            context.abi_v2 = 1;
            let ctx = std::ptr::addr_of_mut!(context).cast();
            let word = 0x8000_0004u32;
            assert_eq!(wait_on_address(ctx, &word, 0, 4, 5, 0xff), S_OK);
            assert_eq!(wait_on_address(ctx, &word, 0, 7, word - 1, !0), S_OK);
            assert_eq!(wait_on_address(ctx, &word, 0, 4, word, !0), S_OK);
            assert_eq!(wait_on_address(ctx, &word, 0, 7, word + 1, !0), WAIT_TIMEOUT_HR);
            assert_eq!(wait_on_address(ctx, &word, 0, 3, word, !0), E_NOTIMPL);
            assert_eq!(word, 0x8000_0004);
        }
    }

    #[test]
    fn device_and_recorded_timestamps_use_one_clock() {
        unsafe {
            assert_eq!(device_x_vtbl()[66], device_timestamp as usize);
            assert_eq!(context_x_vtbl_v2()[255], write_timestamp as usize);
            let mut device = std::mem::zeroed::<D3D11DeviceXObj>();
            device.abi_v2 = 1;
            let mut context = D3D11ContextXV2Obj::test_context();
            context.abi_v2 = 1;
            let mut rec = DeferredRecorder::new();
            context.recorder = &mut rec;
            let mut first = 0;
            let mut last = 0;
            let mut other = 123u64;
            let dev = std::ptr::addr_of_mut!(device).cast();
            let ctx = std::ptr::addr_of_mut!(context).cast();
            assert_eq!(device_timestamp(dev, &mut first, std::ptr::addr_of_mut!(other).cast()), S_OK);
            assert_eq!(other, 123);
            assert_eq!(write_timestamp(ctx, &mut last), S_OK);
            assert_eq!(last, 0);
            let [RecCmd::Query(cmd)] = rec.cmds.as_slice() else { panic!() };
            assert_eq!(cmd.execute(), S_OK);
            assert!(first > 0 && last >= first);
            assert_eq!(timestamp(std::ptr::null_mut()), E_POINTER);
        }
    }
}
