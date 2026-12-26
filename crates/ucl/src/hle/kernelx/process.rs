//! ERA package workers share the title's mounts and data but run in their own host.
use super::{fnd, thr, BOOL, HANDLE};
use crate::config::Boot;
use crate::util::{from_wide_ptr, wide};
use std::ffi::{c_void, OsString};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;

mod priority;
pub(crate) use priority::{
    enter_no_suspend, maybe_lift_helper_thread, on_thread_exit, NoSuspendGuard,
    NtQueryInformationThread, NtSetInformationThread, WaitForSingleObject,
};

static CHILD: AtomicBool = AtomicBool::new(false);
const CHILD_IMAGE: &str = "UCL_ERA_CHILD";

pub(crate) fn is_child() -> bool {
    CHILD.load(Ordering::Relaxed)
}

pub(crate) fn init_child(boot: &mut Boot) {
    let Some(image) = std::env::var_os(CHILD_IMAGE) else { return };
    std::env::remove_var(CHILD_IMAGE);
    super::clock::init_child();
    super::core_order::init_child();
    boot.exe_path = image.into();
    boot.config.exe = boot.exe_path.to_string_lossy().into_owned();
    boot.config.sw_probes.clear();
    CHILD.store(true, Ordering::Relaxed);
    // A worker can import kernelx without any of the graphics DLLs used
    // to detect the parent's ABI. Set the mode before resolving imports.
    crate::hle::era_winrt::set_era_mode(true);
    crate::hle::xg::set_xbox_one_mode(true);
}

fn package_image(vfs: &crate::vfs::Vfs, name: &str, inspect: impl FnOnce(&Path) -> Option<Vec<String>>) -> Option<PathBuf> {
    if !Path::new(name).extension()?.eq_ignore_ascii_case("exe") {
        return None;
    }
    let crate::vfs::Target::Game { rel } = vfs.classify(name) else { return None };
    let path = PathBuf::from(vfs.read_path_rel(&rel)?);
    let imports = inspect(&path)?;
    (!imports.is_empty()).then_some(path)
}

fn working_dir(vfs: &crate::vfs::Vfs, path: &str) -> Option<Vec<u16>> {
    match vfs.classify(path) {
        crate::vfs::Target::Game { rel } => Some(wide(&vfs.original_path(&rel))),
        crate::vfs::Target::Translated(real) => Some(wide(&real)),
        crate::vfs::Target::Pass => None,
    }
}

// lpApplicationName takes precedence. A worker launched with only a command
// line has the executable as its first token. Pass the original line intact.
fn application_name(app: Option<String>, cmd: Option<String>) -> Option<String> {
    if app.is_some() { return app; }
    let cmd = cmd?;
    let cmd = cmd.trim_start_matches([' ', '\t']);
    let name = match cmd.strip_prefix('"') {
        Some(quoted) => quoted.split_once('"')?.0,
        None => cmd.split([' ', '\t']).next()?,
    };
    (!name.is_empty()).then(|| name.to_owned())
}

// Keep the full UTF-16 line (including quoting and spacing) for the new host.
// The executable token is only used to select the package image. Relaunching
// the same image is valid, since the child starts directly in host mode.
unsafe fn package_launch(
    vfs: &crate::vfs::Vfs, app: *const u16, cmd: *const u16,
    inspect: impl FnOnce(&Path) -> Option<Vec<String>>,
) -> Option<(PathBuf, Vec<u16>)> {
    let name = application_name(from_wide_ptr(app), if app.is_null() { from_wide_ptr(cmd) } else { None })?;
    let image = package_image(vfs, &name, inspect)?;
    let line = if cmd.is_null() || *cmd == 0 {
        wide(&format!("\"{name}\""))
    } else {
        std::slice::from_raw_parts(cmd, crate::util::wcslen(cmd) + 1).to_vec()
    };
    Some((image, line))
}

// Never modify the process environment while other guest threads can be spawning.
fn child_environment(vars: impl Iterator<Item = (OsString, OsString)>, boot: &Path, image: &Path) -> Vec<u16> {
    let mut vars: Vec<_> = vars.filter(|(key, _)| {
        !["UCL_HOST", CHILD_IMAGE, "UCL_PREPARATION_PARENT", "UCL_PREPARATION_MENU"]
            .iter().any(|name| key.eq_ignore_ascii_case(name))
    }).collect();
    vars.push(("UCL_HOST".into(), boot.into()));
    vars.push((CHILD_IMAGE.into(), image.into()));
    vars.sort_by_cached_key(|(name, _)| name.to_ascii_uppercase());
    let mut env = Vec::new();
    for (name, value) in vars {
        env.extend(name.encode_wide());
        env.push(b'=' as u16);
        env.extend(value.encode_wide());
        env.push(0);
    }
    env.push(0);
    env
}

pub unsafe extern "system" fn CreateProcessW(
    app: *const u16, cmd: *mut u16, process_attrs: *const SECURITY_ATTRIBUTES,
    thread_attrs: *const SECURITY_ATTRIBUTES, inherit: BOOL, flags: u32,
    env: *const c_void, cwd: *const u16, startup: *const thr::STARTUPINFOW, info: *mut thr::PROCESS_INFORMATION,
) -> BOOL {
    let target = (crate::hle::era_winrt::is_era_mode() && env.is_null())
        .then(|| {
            let vfs = crate::vfs::get()?;
            let (path, line) = package_launch(vfs, app, cmd, crate::inspect::console_imports)?;
            let boot = crate::state::boot()?;
            Some((boot, vfs, line, path))
        }).flatten();
    let Some((boot, vfs, mut line, image)) = target else {
        return thr::CreateProcessW(app, cmd, process_attrs, thread_attrs, inherit, flags, env, cwd, startup, info);
    };
    let Ok(host) = std::env::current_exe() else {
        fnd::SetLastError(fnd::ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let host: Vec<_> = host.as_os_str().encode_wide().chain([0]).collect();
    let translated = from_wide_ptr(cwd).and_then(|path| working_dir(vfs, &path));
    let cwd = translated.as_ref().map_or(cwd, |dir| dir.as_ptr());
    let settings = super::clock::child_setting().into_iter().chain(super::core_order::child_setting());
    let block = child_environment(std::env::vars_os().chain(settings), &boot.cache_dir().join("boot.json"), &image);
    let result = thr::CreateProcessW(
        host.as_ptr(), line.as_mut_ptr(), process_attrs, thread_attrs, inherit, flags | thr::CREATE_UNICODE_ENVIRONMENT,
        block.as_ptr().cast(), cwd, startup, info,
    );
    let error = fnd::GetLastError();
    if result != 0 {
        crate::xlog_info!("ERA: package worker {} started (pid {})", image.display(), (*info).dwProcessId);
    } else {
        crate::xlog_warn!("ERA: could not start package worker {} (error {error})", image.display());
    }
    fnd::SetLastError(error);
    result
}

#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    #[link_name = "NtSetInformationProcess"]
    fn native_set_process_info(process: HANDLE, class: u32, data: *const c_void, len: u32) -> i32;
}

// ERA uses class 60 for a process scheduling hint. Desktop class 60
// queries the command line. The closest local option disables priority
// boosts for the calling process, leaving the host priority class alone.
pub(crate) unsafe extern "system" fn NtSetInformationProcess(
    process: HANDLE, class: u32, data: *const c_void, len: u32,
) -> i32 {
    if class != 60 || process != thr::GetCurrentProcess() {
        return native_set_process_info(process, class, data, len);
    }
    if len != 4 {
        return fnd::STATUS_INFO_LENGTH_MISMATCH;
    }
    let mut disable = 0u32;
    if windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
        process, data, (&mut disable as *mut u32).cast(), 4, std::ptr::null_mut(),
    ) == 0 {
        return fnd::STATUS_ACCESS_VIOLATION;
    }
    if disable > 1 {
        return fnd::STATUS_INVALID_PARAMETER;
    }
    if thr::SetProcessPriorityBoost(process, disable as BOOL) == 0 {
        return fnd::STATUS_UNSUCCESSFUL;
    }
    crate::xlog_info!("ERA: process scheduling hint applied (disable priority boosts: {disable})");
    fnd::STATUS_SUCCESS
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;

    #[test]
    fn command_only_workers_keep_quoted_paths_and_stop_at_arguments() {
        let parse = |s: &str| application_name(None, Some(s.to_owned()));
        assert_eq!(parse("worker.exe a b c d").as_deref(), Some("worker.exe"));
        assert_eq!(parse(" \"G:\\tools dir\\worker.exe\"\tfile").as_deref(), Some(r"G:\tools dir\worker.exe"));
        assert_eq!(application_name(Some("app.exe".into()), Some("other.exe".into())).as_deref(), Some("app.exe"));
        assert!(parse("\"unterminated").is_none());
        assert!(parse("").is_none());
    }

    #[test]
    fn null_application_selects_the_package_exe_and_keeps_all_arguments() {
        let cwd = std::env::current_dir().unwrap();
        let mounts = vec![("G:".into(), cwd.to_string_lossy().into_owned())];
        let vfs = crate::vfs::Vfs::new(&cwd, &crate::state::data_dir(), mounts);
        let inspect = |_: &Path| Some(vec!["kernelx.dll".into()]);
        let null = std::ptr::null();
        for (command, image) in [
            (r#"worker.exe a b c d"#, "worker.exe"),
            (r#""G:\tools dir\worker.exe"  "a b" c d e"#, r"tools dir\worker.exe"),
            (r#""G:\main.exe" --restart "session 1""#, "main.exe"),
        ] {
            let original = wide(command);
            let (path, line) = unsafe { package_launch(&vfs, null, original.as_ptr(), inspect) }.unwrap();
            assert_eq!(path, cwd.join(image));
            assert_eq!(line, original);
        }
        assert!(unsafe { package_launch(&vfs, null, null, inspect) }.is_none());
    }

    #[test]
    fn only_a_console_executable_in_the_package_uses_the_host() {
        let cwd = std::env::current_dir().unwrap();
        let data = crate::state::data_dir();
        let mounts = vec![("G:".into(), cwd.to_string_lossy().into_owned())];
        let vfs = crate::vfs::Vfs::new(&cwd, &data, mounts);
        let inspect = |_: &Path| Some(vec!["kernelx.dll".into()]);
        for name in ["worker.exe", r"G:\worker.exe"] {
            assert_eq!(package_image(&vfs, name, inspect), Some(cwd.join("worker.exe")));
            assert_eq!(package_image(&vfs, name, |_| Some(vec![])), None);
            assert_eq!(package_image(&vfs, name, |_| None), None);
        }
        for name in [r"..\worker.exe", r"G:\worker.dll", r"\\server\worker.exe"] {
            assert_eq!(package_image(&vfs, name, |_| panic!("unexpected inspection")), None);
        }
        assert_eq!(working_dir(&vfs, r"G:\"), Some(wide(&cwd.to_string_lossy())));
        assert_eq!(working_dir(&vfs, r"G:\bin"), Some(wide(&cwd.join("bin").to_string_lossy())));
    }

    #[test]
    fn worker_inherits_the_profile_but_not_launcher_handles() {
        let parent = [
            ("ucl_host", "old"), ("UCL_PREPARATION_PARENT", "56"), ("ucl_preparation_menu", "1"),
            ("UCL_ERA_CHILD", "parent.exe"), ("UCL_NETWORK", "0"), ("Profile", "Zażółć=1"),
        ];
        let block = child_environment(parent.into_iter().map(|(k, v)| (k.into(), v.into())),
            Path::new("boot.json"), Path::new("path with spaces\\worker.exe"));
        assert_eq!(String::from_utf16(&block).unwrap(),
            "Profile=Zażółć=1\0UCL_ERA_CHILD=path with spaces\\worker.exe\0UCL_HOST=boot.json\0UCL_NETWORK=0\0\0");
    }

    #[test]
    fn process_hint_checks_its_input_and_preserves_the_native_path() {
        unsafe {
            let process = thr::GetCurrentProcess();
            let mut value = 0;
            assert_ne!(thr::GetProcessPriorityBoost(process, &mut value), 0);
            let request = |x: i32, len| NtSetInformationProcess(process, 60, (&x as *const i32).cast(), len);
            assert_eq!(request(value, 4), fnd::STATUS_SUCCESS);
            assert_eq!(request(1, 1), fnd::STATUS_INFO_LENGTH_MISMATCH);
            assert_eq!(request(2, 4), fnd::STATUS_INVALID_PARAMETER);
            assert_eq!(NtSetInformationProcess(process, 60, std::ptr::null(), 4), fnd::STATUS_ACCESS_VIOLATION);
            let other = u32::MAX;
            let expected = native_set_process_info(process, other, std::ptr::null(), 0);
            assert!(expected < 0);
            assert_eq!(NtSetInformationProcess(process, other, std::ptr::null(), 0), expected);
        }
    }
}
