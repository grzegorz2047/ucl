//! kernelx.dll – the console flavour of kernel32/kernelbase.
//!
//! Only functions that differ from Windows are implemented here; everything else falls
//! back to the real KERNELBASE/KERNEL32 export of the same name (see resolver).
//! Signatures and constants: public GDK docs + WinDurango (LGPL-3.0) as reference only (no code taken).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows_sys::Win32::Foundation as fnd;
use windows_sys::Win32::System::LibraryLoader as ll;
use windows_sys::Win32::System::Memory as mem;
use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
use windows_sys::Win32::System::Threading as thr;

use crate::modules;
use crate::pe::ImportName;
use crate::resolver;
use crate::util::{dll_key, from_ansi_ptr, from_wide_ptr, write_ansi_out, write_wide_out};

type HANDLE = *mut c_void;
type BOOL = i32;

mod clock;
pub use clock::{QueryPerformanceCounter, QueryPerformanceFrequency};
pub(crate) mod era32;
pub(crate) mod process;
pub use process::CreateProcessW;
mod placeholders;
mod title_pages;
mod coming_back;
pub mod memory_changes;
pub(crate) mod window_use;
pub mod lazy;
pub mod mirrors;
pub mod page_log;

mod virtual_mem;
use virtual_mem::*;
pub use virtual_mem::{
    MEM_GRAPHICS, MEM_TITLE, VirtualAlloc, VirtualAllocEx, VirtualFree, VirtualFreeEx,
    VirtualProtect, VirtualProtectEx, VirtualQuery, VirtualQueryEx, XMemVirtualQuery,
    graphics_reservations, graphics_reservations_gen, in_graphics_reservation,
    sanitize_alloc_type, sanitize_protect,
};
pub(crate) use virtual_mem::{
    TitleMemoryBuckets, coherent_heaps_route, residency_epoch, title_coherent_all_ranges,
    title_memory_buckets,
    title_memory_ranges,
};
#[cfg(test)]
pub use virtual_mem::note_memory_change_for_test;

mod xmem;
#[cfg(test)]
use xmem::*;
pub use xmem::{
    D3D_DESCRIPTOR_HEAP, D3D_DISPLAY_TARGET, GlobalMemStatusEntry, JobTitleMemoryStatus,
    MemQueryEntry, MemoryQuerySnapshot, TitleMemoryStatus, TitleMemoryStatusT,
    ToolingMemoryStatus, XAllocAttrs, XMemAlloc, XMemAllocDefault, XMemFree, XMemFreeDefault,
    XMemGetWorkingSetStatistics, XMemIsToolsMemAvailable, XMemSetAllocationHooks,
    XMemTransferMemory, XMemVirtualAlloc, adopt_title_hooks, memory_query_snapshot,
    runtime_alloc, runtime_free, wrap_global_memory_status_ex,
};

mod phys_pages;
use phys_pages::*;
pub(crate) use phys_pages::{
    PageHomeScratch, log_physical_frees, try_range_has_physical_alias_activity, try_resolve_title_page_homes_for,
};
pub use phys_pages::{
    AllocateTitlePhysicalPages, FreeTitlePhysicalPages, PHYS_PAGE_SIZE,
    XMemAllocatePhysicalPages, XMemFreePhysicalPages, gpu_view_map_changes, gpu_view_map_gen,
    physical_page_at, physical_pages_live, read_physical_pages,
    resolve_contiguous_physical_home, resolve_title_page_homes, resolve_title_page_homes_for,
    write_physical_pages,
};
#[cfg(test)]
pub(crate) use phys_pages::{test_page_home, with_away_held};

mod page_map;
use page_map::*;
pub use page_map::{
    MapTitlePhysicalPages, XMemMapPhysicalPages, XMemMapPhysicalPagesScatter,
};
pub(crate) use page_map::{bring_back, commit_cpu_copy};
pub(crate) use title_pages::times_given_up;
#[cfg(test)]
pub(crate) use page_map::{test_mapped_va_for_page, test_scatter_with_hook, test_take_deferred_sparse_flush_stats};

mod zero_scan;
use zero_scan::*;
pub use zero_scan::{
    CoherentAllocZero, ScanTotals, SparseCpuZeroBreakdown, VaCensus, ZeroScanReport,
    scan_zero_memory_snapshot, verify_zero_scan_read_process_memory,
};

mod core_order;
pub use core_order::GetCurrentProcessorNumber;
mod system;
#[cfg(test)]
use system::*;
pub use system::{
    CloseHandle, DisableThreadLibraryCalls, FreeLibrary, FreeLibraryWhenCallbackReturns, GetCommandLineA,
    GetCommandLineW, GetConsoleType, GetCurrentDirectoryW, GetModuleFileNameA, GetModuleFileNameW, GetModuleHandleA,
    GetModuleHandleExA, GetModuleHandleExW, GetModuleHandleW, GetProcAddress,
    GetSystemOSVersion, GetThreadName, LoadLibraryA, LoadLibraryExA, LoadLibraryExW,
    LoadLibraryW, LoadPackagedLibrary, OutputDebugStringA, OutputDebugStringW,
    QueryProcessorSchedulingStatistics, RegCloseKey, RegOpenKeyExW, RegOpenKeyW,
    RegQueryValueExW, RegisterAppConstrainedChangeNotification,
    RegisterAppStateChangeNotification, SetThreadAffinityMask, SetThreadGroupAffinity,
    SetThreadName, SetThreadPriority, SetThreadpoolAffinityMask, SetUnhandledExceptionFilter, Sleep,
    SystemOsVersionInfo, UnregisterAppConstrainedChangeNotification,
    UnregisterAppStateChangeNotification, append_command_line_args, fine_timer, fit_affinity_mask,
    host_os_version, set_command_line,
};

pub fn exports() -> Vec<(&'static str, usize)> {
    crate::hle_exports![
        // registry: the console mode the GDK thunks read (XSystemGetDeviceType)
        RegOpenKeyW,
        RegOpenKeyExW,
        RegQueryValueExW,
        RegCloseKey,
        // memory
        VirtualAlloc,
        VirtualAllocEx,
        VirtualFree,
        VirtualFreeEx,
        VirtualProtect,
        VirtualProtectEx,
        VirtualQuery,
        VirtualQueryEx,
        XMemAlloc,
        XMemFree,
        XMemAllocDefault,
        XMemFreeDefault,
        XMemSetAllocationHooks,
        XMemVirtualQuery,
        XMemVirtualAlloc,
        XMemAllocatePhysicalPages,
        XMemMapPhysicalPages,
        XMemMapPhysicalPagesScatter,
        XMemFreePhysicalPages,
        XMemTransferMemory,
        XMemGetWorkingSetStatistics,
        XMemIsToolsMemAvailable,
        TitleMemoryStatus,
        JobTitleMemoryStatus,
        ToolingMemoryStatus,
        AllocateTitlePhysicalPages,
        FreeTitlePhysicalPages,
        MapTitlePhysicalPages,
        // app state (minappmodelx): a title is never suspended or constrained here
        RegisterAppStateChangeNotification,
        UnregisterAppStateChangeNotification,
        RegisterAppConstrainedChangeNotification,
        UnregisterAppConstrainedChangeNotification,
        // threads / system
        CloseHandle,
        CreateProcessW,
        SetUnhandledExceptionFilter,
        Sleep,
        SetThreadName,
        GetThreadName,
        SetThreadpoolAffinityMask,
        SetThreadAffinityMask,
        SetThreadGroupAffinity,
        GetCurrentProcessorNumber,
        SetThreadPriority,
        QueryProcessorSchedulingStatistics,
        QueryPerformanceCounter,
        QueryPerformanceFrequency,
        GetConsoleType,
        OutputDebugStringA,
        OutputDebugStringW,
        GetSystemOSVersion,
        // modules
        LoadLibraryW,
        LoadLibraryA,
        LoadLibraryExW,
        LoadLibraryExA,
        LoadPackagedLibrary,
        GetProcAddress,
        GetModuleHandleW,
        GetModuleHandleA,
        GetModuleHandleExW,
        GetModuleHandleExA,
        GetModuleFileNameW,
        GetModuleFileNameA,
        GetCurrentDirectoryW,
        // the title's command line, also when the host runs in the launcher's process
        GetCommandLineW,
        GetCommandLineA,
        FreeLibrary,
        FreeLibraryWhenCallbackReturns,
        DisableThreadLibraryCalls,
    ]
}

#[cfg(test)]
mod tests;
