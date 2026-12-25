//! The UCL PE loader: maps console executables/DLLs into the current process and wires
//! them to HLE modules, game DLLs and real Windows DLLs (design §5.1).

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
};

use crate::modules::{self, MappedModule};
use crate::pe::{self, Layout, OwnedExports, Pe};
use crate::resolver;

static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();
static PATCHES: OnceLock<Vec<crate::config::BytePatch>> = OnceLock::new();
/// Serialises loads so that two threads calling LoadLibrary on the same game DLL do not
/// map it twice. Re-entrant loads (import resolution mapping dependencies) happen on the
/// same thread, so a re-entrant flag is used instead of holding the mutex across them.
static LOAD_LOCK: Mutex<()> = Mutex::new(());
thread_local! {
    static IN_LOAD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// Set once the main image is ready; thread notifications are ignored before that.
static READY: AtomicBool = AtomicBool::new(false);

pub fn set_cache_dir(p: PathBuf) {
    let _ = CACHE_DIR.set(p);
}

/// Register per-title `[[patches]]` to verify and apply as PE modules are mapped.
pub fn set_patches(patches: Vec<crate::config::BytePatch>) {
    let _ = PATCHES.set(patches);
}

/// Verify `expect` and apply matching `BytePatch` entries onto an already-mapped PE image,
/// preserving section memory protection and flushing the instruction cache.
/// Returns `(applied, skipped)`.
pub(crate) unsafe fn apply_patches_to_image(
    base: usize,
    size: usize,
    module_name: &str,
    is_dll: bool,
    patches: &[crate::config::BytePatch],
) -> (usize, usize) {
    let (mut applied, mut skipped) = (0usize, 0usize);
    for p in patches {
        if !p.enabled {
            continue;
        }
        let target_mod = p.module.trim();
        let matches_target = if target_mod.is_empty() {
            !is_dll
        } else {
            crate::util::dll_key(target_mod) == module_name || target_mod.eq_ignore_ascii_case(module_name)
        };
        if !matches_target {
            continue;
        }
        let Some(rva) = crate::config::parse_rva(&p.rva) else {
            crate::xlog_warn!("patch: skipped '{}' @ {} (invalid rva '{}')", p.name, module_name, p.rva);
            skipped += 1;
            continue;
        };
        let (Some(expect), Some(replace)) =
            (crate::config::parse_hex_bytes(&p.expect), crate::config::parse_hex_bytes(&p.replace))
        else {
            crate::xlog_warn!("patch: skipped '{}' @ {}+{:#x} (invalid hex bytes)", p.name, module_name, rva);
            skipped += 1;
            continue;
        };
        if expect.len() != replace.len() {
            crate::xlog_warn!(
                "patch: skipped '{}' @ {}+{:#x} (length mismatch: expect {} B vs replace {} B)",
                p.name,
                module_name,
                rva,
                expect.len(),
                replace.len(),
            );
            skipped += 1;
            continue;
        }
        let len = expect.len();
        if rva.checked_add(len).is_none_or(|end| end > size) {
            crate::xlog_warn!(
                "patch: skipped '{}' @ {}+{:#x} (out of image bounds, len={} B, image={:#x})",
                p.name,
                module_name,
                rva,
                len,
                size,
            );
            skipped += 1;
            continue;
        }
        const PAGE: usize = 0x1000;
        let target = (base + rva) as *mut u8;
        let first_page = (base + rva) & !(PAGE - 1);
        let end_page = (base + rva + len).next_multiple_of(PAGE);
        let mut saved_prots: Vec<(usize, u32)> = Vec::new();
        let mut prot_ok = true;
        let mut page = first_page;
        while page < end_page {
            let mut old = 0u32;
            if VirtualProtect(page as *const c_void, PAGE, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                prot_ok = false;
                break;
            }
            saved_prots.push((page, old));
            page += PAGE;
        }
        if !prot_ok {
            for (pg, old) in saved_prots {
                let mut tmp = 0u32;
                let _ = VirtualProtect(pg as *const c_void, PAGE, old, &mut tmp);
            }
            crate::xlog_warn!(
                "patch: skipped '{}' @ {}+{:#x} (VirtualProtect RWX failed)",
                p.name,
                module_name,
                rva,
            );
            skipped += 1;
            continue;
        }
        let matched = std::slice::from_raw_parts(target as *const u8, len) == expect.as_slice();
        if matched {
            std::ptr::copy_nonoverlapping(replace.as_ptr(), target, len);
        }
        for (pg, old) in saved_prots {
            let mut tmp = 0u32;
            let _ = VirtualProtect(pg as *const c_void, PAGE, old, &mut tmp);
        }
        if !matched {
            crate::xlog_warn!(
                "patch: skipped '{}' @ {}+{:#x} (expect mismatch, len={} B)",
                p.name,
                module_name,
                rva,
                len,
            );
            skipped += 1;
            continue;
        }
        windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            target as *const c_void,
            len,
        );
        crate::xlog_info!("patch: applied '{}' @ {}+{:#x} ({} B)", p.name, module_name, rva, len);
        applied += 1;
    }
    (applied, skipped)
}

fn cache_dir() -> PathBuf {
    CACHE_DIR
        .get()
        .cloned()
        .unwrap_or_else(|| std::env::temp_dir().join("ucl_cache"))
}

const PROT_R: u8 = 1;
const PROT_W: u8 = 2;
const PROT_X: u8 = 4;

/// A section's access as `PROT_*` bits.
fn section_flags(ch: u32) -> u8 {
    let mut f = 0;
    if ch & pe::SCN_MEM_READ != 0 {
        f |= PROT_R;
    }
    if ch & pe::SCN_MEM_WRITE != 0 {
        f |= PROT_W;
    }
    if ch & pe::SCN_MEM_EXECUTE != 0 {
        f |= PROT_X;
    }
    f
}

/// Page size of the host under the process. Windows has 4 KiB pages. Wine on the PS5
/// (prospero-win) runs on the console's 16 KiB pages, where one host page holds the end of a
/// section and the start of the next and can have only one protection: the last VirtualProtect
/// on it wins (`.rdata` made the first 8 KiB of the test title's `.data` read-only). Under Wine
/// the page size of the host cannot be asked, so 16 KiB is assumed there: on a 4 KiB host this
/// only leaves a section's neighbour in the same 16 KiB with the section's access too.
fn host_page() -> usize {
    if crate::util::under_wine() {
        0x4000
    } else {
        0x1000
    }
}

/// The protections to set on an image, as runs of 4 KiB pages `(offset, length, PROT_* bits)` in
/// address order. `regions` are the headers and the sections `(offset, length, bits)`. Pages in
/// one `host_page` get the union of the bits of the regions in it, so code there stays
/// executable and data writable; with 4 KiB host pages each page keeps its region's bits.
/// Pages of no region are left out (not changed).
fn protection_runs(regions: &[(usize, usize, u8)], host_page: usize) -> Vec<(usize, usize, u8)> {
    const PAGE: usize = 0x1000;
    let pages = regions.iter().map(|&(o, l, _)| (o + l).div_ceil(PAGE)).max().unwrap_or(0);
    let mut flags: Vec<Option<u8>> = vec![None; pages];
    for &(o, l, f) in regions {
        for p in flags.iter_mut().take((o + l).div_ceil(PAGE)).skip(o / PAGE) {
            *p = Some(p.unwrap_or(0) | f);
        }
    }
    let per_host = (host_page / PAGE).max(1);
    for block in flags.chunks_mut(per_host) {
        let union = block.iter().flatten().fold(0, |a, &f| a | f);
        for p in block.iter_mut().flatten() {
            *p = union;
        }
    }
    let mut runs: Vec<(usize, usize, u8)> = Vec::new();
    for (i, f) in flags.iter().enumerate() {
        let Some(f) = *f else { continue };
        match runs.last_mut() {
            Some((o, l, g)) if *g == f && *o + *l == i * PAGE => *l += PAGE,
            _ => runs.push((i * PAGE, PAGE, f)),
        }
    }
    runs
}

fn protection(f: u8) -> u32 {
    let x = f & PROT_X != 0;
    let r = f & PROT_R != 0;
    let w = f & PROT_W != 0;
    match (x, r, w) {
        (true, _, true) => PAGE_EXECUTE_READWRITE,
        (true, true, false) => PAGE_EXECUTE_READ,
        (true, false, false) => PAGE_EXECUTE,
        (false, _, true) => PAGE_READWRITE,
        (false, true, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

type TlsCallback = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);
type DllMain = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
type ExeEntry = unsafe extern "system" fn(*mut c_void) -> u32;

/// Map an image, apply relocations, resolve imports, set up TLS / exception data and
/// page protections. Does NOT run any code of the image.
pub fn map_image(path: &Path) -> Result<Arc<MappedModule>, String> {
    map_image_ex(path, false)
}

// A dependency can take the guest's kernel range before GetProcAddress runs.
// Check the main image for the NUL-terminated export name while its imports
// are still unresolved. GetProcAddress alone is common to ordinary ERA titles.
fn needs_era32(era: bool, main: bool, imports: &[pe::ImportDll], image: &[u8]) -> bool {
    if !era { return false; }
    let mut dynamic = false;
    for dll in imports {
        for entry in &dll.entries {
            let pe::ImportName::Name { name, .. } = &entry.what else { continue };
            if matches!(name.as_str(), "NtMapUserPhysicalPages" | "NtEnable32BitProcess")
                && dll.dll.eq_ignore_ascii_case("ntdll.dll")
            {
                return true;
            }
            dynamic |= name == "GetProcAddress";
        }
    }
    const ENABLE: &[u8] = b"NtEnable32BitProcess\0";
    main && dynamic && image.windows(ENABLE.len()).any(|s| s == ENABLE)
}

fn augment_launch_args_for_hlsl_fallback(original: &str) -> Option<String> {
    let trimmed = original.trim().trim_end_matches('\0');
    if !trimmed.starts_with('?') {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("shadercompilernojit") || lower.contains("shadercompilerusejit") {
        return None;
    }
    Some(format!("{trimmed}&shaderCompilerNoJIT"))
}

/// For ERA 32-bit virtual-machine hosts whose embedded virtual GPU defaults to
/// console-only GCN microcode JIT (`shaderCompilerNoJIT` option present in the
/// executable), stage an overlay `LaunchArguments.txt` requesting HLSL->SM5.0
/// compilation so PC D3D11 drivers receive standard shader bytecode.
fn stage_hlsl_shader_compiler_fallback(image: &[u8]) {
    const OPT: &[u8] = b"shaderCompilerNoJIT";
    if !image.windows(OPT.len()).any(|w| w == OPT) {
        return;
    }
    let Some(vfs) = crate::vfs::get() else {
        return;
    };
    const REL: &str = "LaunchArguments.txt";
    // Respect any existing overlay LaunchArguments.txt already customized by the user/caller.
    if vfs.visible_in_overlay(REL) {
        return;
    }
    let orig_path = vfs.original_path(REL);
    let Ok(raw) = std::fs::read_to_string(&orig_path) else {
        return;
    };
    let Some(augmented) = augment_launch_args_for_hlsl_fallback(&raw) else {
        return;
    };
    let ov_path = vfs.overlay_path(REL);
    if let Some(parent) = std::path::Path::new(&ov_path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if std::fs::write(&ov_path, augmented.as_bytes()).is_ok() {
        crate::xlog_info!(
            "ERA: staged overlay {REL} with shaderCompilerNoJIT for PC HLSL shader compilation"
        );
    }
}

fn map_image_ex(path: &Path, is_main: bool) -> Result<Arc<MappedModule>, String> {
    let file = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let pe = Pe::parse(&file, Layout::File).map_err(|e| format!("{}: {e}", path.display()))?;
    let name = crate::util::dll_key(&path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    let size = pe.size_of_image as usize;

    // Parse imports before mapping so an ERA 32-bit host image reserves the
    // 0x1_0000_0000..0x2_0000_0000 guest window before its own preferred
    // ImageBase (typically 0x1_4000_0000) is allocated. Relocating the image
    // out of the guest window prevents guest memory operations at 0x4000_0000
    // from colliding with the executable's own code and data sections.
    let mut all = pe.imports().map_err(|e| format!("{name}: import table: {e}"))?;
    match pe.delay_imports() {
        Ok(v) => all.extend(v),
        Err(e) => crate::xlog_warn!("{name}: delay-imports: {e}"),
    }
    // ERA ntdll imports may precede the import that identifies the runtime.
    if all.iter().any(|d| d.dll.eq_ignore_ascii_case("d3d11_x.dll") || d.dll.eq_ignore_ascii_case("vccorlib110.dll")) {
        crate::hle::era_winrt::set_era_mode(true);
    }
    if needs_era32(crate::hle::era_winrt::is_era_mode(), is_main, &all, &file) {
        crate::hle::kernelx::era32::prepare();
        if is_main {
            stage_hlsl_shader_compiler_fallback(&file);
        }
    }

    // 1. reserve + commit
    let mut base = unsafe {
        VirtualAlloc(pe.image_base as *const c_void, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
    } as usize;
    if base == 0 {
        if !pe.has_relocs() {
            return Err(format!(
                "{name}: preferred address {:#x} is taken and the image has no relocations",
                pe.image_base
            ));
        }
        base = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        if base == 0 {
            return Err(format!("{name}: VirtualAlloc({size:#x}) failed"));
        }
    }
    let delta = base as i64 - pe.image_base as i64;
    let fail = |msg: String| {
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
        Err(msg)
    };

    // 2. headers + sections
    unsafe {
        let hdr = (pe.size_of_headers as usize).min(file.len()).min(size);
        std::ptr::copy_nonoverlapping(file.as_ptr(), base as *mut u8, hdr);
        for s in &pe.sections {
            let raw = (s.raw_size as usize).min(s.mapped_size() as usize);
            if raw == 0 {
                continue;
            }
            let src = s.raw_ptr as usize;
            if src + raw > file.len() || s.va as usize + raw > size {
                return fail(format!("{name}: section {} outside the file/image", s.name));
            }
            std::ptr::copy_nonoverlapping(file.as_ptr().add(src), (base + s.va as usize) as *mut u8, raw);
        }
    }

    // 3. relocations
    if delta != 0 {
        let relocs = match pe.relocations() {
            Ok(r) => r,
            Err(e) => return fail(format!("{name}: relocations: {e}")),
        };
        for r in relocs {
            let p = base + r.rva as usize;
            unsafe {
                match r.kind {
                    pe::IMAGE_REL_BASED_DIR64 => {
                        let v = (p as *mut u64).read_unaligned();
                        (p as *mut u64).write_unaligned((v as i64 + delta) as u64);
                    }
                    pe::IMAGE_REL_BASED_HIGHLOW => {
                        let v = (p as *mut u32).read_unaligned();
                        (p as *mut u32).write_unaligned((v as i64 + delta) as u32);
                    }
                    k => crate::xlog_warn!("{name}: unsupported relocation type {k} @ {:#x}", r.rva),
                }
            }
        }
    }

    let exports = OwnedExports::from_pe(&pe).unwrap_or_default();
    let module = Arc::new(MappedModule {
        name: name.clone(),
        path: path.to_path_buf(),
        base,
        size,
        entry_rva: pe.entry_rva,
        is_dll: pe.is_dll(),
        exports,
        tls_callbacks: Mutex::new(Vec::new()),
        no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(false),
        stack_reserve: pe.stack_reserve,
    });
    // registered before import resolution so cyclic game-DLL imports terminate
    modules::register_mapped(module.clone());
    if is_main {
        // game DLLs initialised during import resolution may already ask for
        // GetModuleHandle(NULL) / GetModuleFileName(NULL)
        modules::set_main(module.clone());
    }
    crate::xlog_info!(
        "loaded {name} @ {base:#x} (size {size:#x}, preferred {:#x}{})",
        pe.image_base,
        if delta != 0 { ", relocated" } else { "" }
    );

    // 4. imports (normal + delay-load, resolved eagerly).
    for dll in &all {
        for e in &dll.entries {
            let addr = resolver::resolve_import(&dll.dll, &e.what, &name, dll.delay);
            unsafe { ((base + e.iat_rva as usize) as *mut u64).write_unaligned(addr as u64) };
        }
        if dll.delay && dll.module_handle_rva != 0 {
            let h = resolver::load_library(&dll.dll).unwrap_or(1);
            unsafe { ((base + dll.module_handle_rva as usize) as *mut u64).write_unaligned(h as u64) };
        }
    }

    // 5. static TLS
    if let Ok(Some(t)) = pe.tls() {
        let adj = |va: u64| (va as i64 + delta) as usize;
        let template = adj(t.start_raw);
        let template_len = t.template_len() as usize;
        let index_ptr = if t.address_of_index == 0 { std::ptr::null_mut() } else { adj(t.address_of_index) as *mut u32 };
        unsafe {
            // game DLLs loaded while its imports were resolved may point into it: its memory stays
            tls_install(&module, template, template_len, t.total_len(), index_ptr).inspect_err(|_| modules::unregister_mapped(base))?;
            if t.address_of_callbacks != 0 {
                let mut cb = adj(t.address_of_callbacks) as *const u64;
                let mut list = module.tls_callbacks.lock().unwrap();
                while *cb != 0 {
                    list.push(*cb as usize);
                    cb = cb.add(1);
                }
            }
        }
    }

    // 6. page protections
    unsafe {
        let mut old = 0u32;
        let mut regions = vec![(0, pe.size_of_headers as usize, PROT_R)];
        for s in &pe.sections {
            let len = ((s.mapped_size() as usize) + 0xFFF) & !0xFFF;
            if len == 0 {
                continue;
            }
            regions.push((s.va as usize, len, section_flags(s.characteristics)));
        }
        for (offset, len, flags) in protection_runs(&regions, host_page()) {
            VirtualProtect((base + offset) as *const c_void, len, protection(flags), &mut old);
        }
        windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            base as *const c_void,
            size,
        );
    }

    // 7. exception data
    let ex = pe.dir(pe::DIR_EXCEPTION);
    if ex.rva != 0 && ex.size != 0 {
        crate::eh::register_function_table(base, ex.rva, ex.size);
    }
    // 8. stack-cookie failures reported before the process ends
    for s in pe.sections.iter().filter(|s| s.characteristics & 0x2000_0000 != 0) {
        let len = (s.mapped_size() as usize).min(size.saturating_sub(s.va as usize));
        unsafe { crate::eh::hook_gs_failure(base + s.va as usize, len, &name) };
        // 9. a title's CLZERO loops on a CPU without CLZERO: native code in their place
        if !crate::eh::cpu_has_clzero() {
            unsafe { crate::eh::patch_clzero_loops(base + s.va as usize, len, &name) };
        }
    }
    // 10. optional user/config byte patches (verified against `expect` before writing)
    if let Some(patches) = PATCHES.get() {
        unsafe { apply_patches_to_image(base, size, &name, module.is_dll, patches) };
    }
    // 11. the Xbox 360 emulator: a profile for titles that ask for a user
    unsafe { crate::hle::x360_profile::on_module(&name, base, size) };
    Ok(module)
}

unsafe fn tls_install(m: &MappedModule, template: usize, len: usize, total: u64, index_ptr: *mut u32) -> Result<(), String> {
    let k = crate::tls::install(&m.name, template, len, total, index_ptr, &cache_dir())?;
    // the title's executable: slot 0, as a process's executable has it
    if !m.is_dll {
        if let Err(e) = crate::tls::take_slot_zero(&m.name, index_ptr, k) {
            crate::xlog_warn!("TLS: {} keeps slot {k} ({e}) – code built with /GA reads slot 0", m.name);
        }
    }
    Ok(())
}

unsafe fn run_tls_callbacks(m: &MappedModule, reason: u32) {
    let cbs = m.tls_callbacks.lock().map(|v| v.clone()).unwrap_or_default();
    for cb in cbs {
        let f: TlsCallback = std::mem::transmute(cb);
        f(m.base as *mut c_void, reason, std::ptr::null_mut());
    }
}

/// Run TLS callbacks (PROCESS_ATTACH) and DllMain of a freshly mapped DLL.
pub fn init_dll(m: &Arc<MappedModule>) -> Result<(), String> {
    unsafe {
        run_tls_callbacks(m, 1);
        // an executable loaded as a library: Windows' loader does not call its entry point
        if m.is_dll && m.entry_rva != 0 {
            let f: DllMain = std::mem::transmute(m.base + m.entry_rva as usize);
            crate::xlog_info!("DllMain({}, PROCESS_ATTACH)", m.name);
            if f(m.base as *mut c_void, 1, std::ptr::null_mut()) == 0 {
                return Err(format!("DllMain({}) returned FALSE", m.name));
            }
        }
    }
    m.initialized.store(true, Ordering::Release);
    Ok(())
}

struct LoadGuard;
impl LoadGuard {
    fn enter() -> (LoadGuard, Option<std::sync::MutexGuard<'static, ()>>) {
        let outer = IN_LOAD.with(|c| {
            let v = c.get();
            c.set(v + 1);
            v == 0
        });
        let g = if outer { Some(LOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner())) } else { None };
        (LoadGuard, g)
    }
}
impl Drop for LoadGuard {
    fn drop(&mut self) {
        IN_LOAD.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

/// Map + initialise a DLL that ships with the game (idempotent).
pub fn load_game_dll(path: &Path) -> Result<Arc<MappedModule>, String> {
    let key = crate::util::dll_key(&path.to_string_lossy());
    let (_g, _lock) = LoadGuard::enter();
    if let Some(m) = modules::find_mapped_by_name(&key) {
        return Ok(m);
    }
    let m = map_image(path)?;
    if !m.is_dll {
        crate::xlog_warn!("{key} is not a DLL but is being loaded as a library");
    }
    if let Err(e) = init_dll(&m) {
        // as Windows' loader: a DLL whose DllMain fails is not loaded, a later load maps it and
        // runs DllMain again (here its memory stays: what DllMain ran may have left threads or
        // callbacks in it)
        modules::unregister_mapped(m.base);
        return Err(e);
    }
    Ok(m)
}

/// Map the title's main executable.
pub fn load_main(path: &Path) -> Result<Arc<MappedModule>, String> {
    let (_g, _lock) = LoadGuard::enter();
    map_image_ex(path, true)
}

#[inline(always)]
unsafe fn peb() -> *mut u8 {
    let p: *mut u8;
    core::arch::asm!("mov {}, gs:[0x60]", out(reg) p, options(nostack, readonly, preserves_flags));
    p
}

struct EntryArgs {
    entry: usize,
}

unsafe extern "system" fn main_thread(param: *mut c_void) -> u32 {
    let args = Box::from_raw(param as *mut EntryArgs);
    let f: ExeEntry = std::mem::transmute(args.entry);
    f(peb() as *mut c_void)
}

/// Make the game the "main image" of the process and run its entry point on a thread
/// with the stack size its PE header asks for. Usually never returns (the game calls
/// ExitProcess); if the entry returns, its value is returned.
pub fn run_main(m: &Arc<MappedModule>) -> u32 {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        CreateThread, GetExitCodeThread, WaitForSingleObject, INFINITE, STACK_SIZE_PARAM_IS_A_RESERVATION,
    };
    unsafe {
        // PEB.ImageBaseAddress → GetModuleHandle(NULL), resources with NULL module, …
        if crate::util::under_wine() {
            crate::xlog_info!("Wine: PEB.ImageBaseAddress left alone (its loader needs the real main image there)");
        } else {
            *(peb().add(0x10) as *mut usize) = m.base;
        }
        run_tls_callbacks(m, 1);
    }
    READY.store(true, Ordering::Release);
    let stack = (m.stack_reserve as usize).max(1 << 20);
    let args = Box::into_raw(Box::new(EntryArgs { entry: m.base + m.entry_rva as usize }));
    crate::xlog_info!(
        "start {}: entry point {} , stack {:#x}",
        m.name,
        modules::describe_address(m.base + m.entry_rva as usize),
        stack
    );
    crate::log::flush();
    unsafe {
        let h = CreateThread(
            std::ptr::null(),
            stack,
            Some(main_thread),
            args as *const c_void,
            STACK_SIZE_PARAM_IS_A_RESERVATION,
            std::ptr::null_mut(),
        );
        if h.is_null() {
            crate::xlog_error!("CreateThread for the game thread failed");
            return 0xC000_0001;
        }
        let mut code = 0u32;
        if WaitForSingleObject(h, INFINITE) == WAIT_OBJECT_0 {
            GetExitCodeThread(h, &mut code);
        }
        CloseHandle(h);
        code
    }
}

/// DLL_THREAD_ATTACH (2) / DETACH (3) for the mapped modules: their TLS callbacks and DllMains.
/// Only for modules that are ready – the executable, and DLLs whose PROCESS_ATTACH has run – as
/// Windows' loader does: a DLL that is still being mapped (by a `LoadLibrary` of the title's
/// while another thread starts) may not be executable yet, nor set up for its callbacks.
unsafe fn thread_event(modules: &[Arc<MappedModule>], reason: u32) {
    let ready = |m: &MappedModule| !m.is_dll || m.initialized.load(Ordering::Acquire);
    let dll_main = |m: &MappedModule| {
        if m.is_dll && m.initialized.load(Ordering::Acquire) && !m.no_thread_calls.load(Ordering::Relaxed) && m.entry_rva != 0 {
            let f: DllMain = std::mem::transmute(m.base + m.entry_rva as usize);
            f(m.base as *mut c_void, reason, std::ptr::null_mut());
        }
    };
    if reason == 2 {
        for m in modules.iter().filter(|m| ready(m)) {
            run_tls_callbacks(m, 2);
            dll_main(m);
        }
    } else {
        for m in modules.iter().rev().filter(|m| ready(m)) {
            dll_main(m);
            run_tls_callbacks(m, 3);
        }
    }
}

/// Called from ucl.exe's own TLS callback for every thread event in the process.
pub fn on_tls_event(reason: u32) {
    match reason {
        2 => unsafe {
            // DLL_THREAD_ATTACH: game TLS blocks first, then game callbacks/DllMains.
            crate::tls::on_thread_attach();
            if !READY.load(Ordering::Acquire) {
                return;
            }
            thread_event(&modules::mapped_modules(), 2);
        },
        3 => unsafe {
            crate::hle::kernelx::process::on_thread_exit();
            crate::tls::on_thread_detach();
            if !READY.load(Ordering::Acquire) {
                return;
            }
            thread_event(&modules::mapped_modules(), 3);
            crate::hle::kernelx::process::on_thread_exit();
        },
        0 => {
            // DLL_PROCESS_DETACH: the report is written already if ExitProcess has come here.
            if !crate::eh::other_threads_killed() {
                crate::report::write_final(None);
            }
            crate::log::flush();
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests;
