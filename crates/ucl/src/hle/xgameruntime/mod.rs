//! XGameRuntime – offline implementation of the GDK system APIs a title needs to boot.
//! Signatures: public GDK reference (docs.xbox.com).

#![allow(non_snake_case)]

pub mod accessibility;
pub mod api;
pub mod gamesave;
pub mod gameui;
pub mod gdk_table;
pub mod networking;
pub mod taskqueue;
pub mod xasync;
pub mod xsign;

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::util::{write_cstr_out, E_INVALIDARG, E_NOT_FOUND, E_NOT_SUFFICIENT_BUFFER, E_NOT_SUPPORTED, HRESULT, S_OK};
use accessibility::*;
use gamesave::*;
use gameui::*;
use networking::*;
use taskqueue::*;
use api::{InitializeApiImpl, InitializeApiImplEx, InitializeApiImplEx2, QueryApiImpl, UninitializeApiImpl, XErrorReport};
use xasync::*;

pub fn exports() -> Vec<(&'static str, usize)> {
    crate::hle_exports![
        // the GDK thunk protocol (api.rs) – what titles actually call
        InitializeApiImpl,
        InitializeApiImplEx,
        InitializeApiImplEx2,
        UninitializeApiImpl,
        QueryApiImpl,
        XErrorReport,
        // runtime
        XGameRuntimeInitialize,
        XGameRuntimeInitializeWithOptions,
        XGameRuntimeUninitialize,
        XGameRuntimeIsFeatureAvailable,
        // task queue
        XTaskQueueCreate,
        XTaskQueueCreateComposite,
        XTaskQueueGetPort,
        XTaskQueueDuplicateHandle,
        XTaskQueueCloseHandle,
        XTaskQueueSubmitCallback,
        XTaskQueueSubmitDelayedCallback,
        XTaskQueueDispatch,
        XTaskQueueIsEmpty,
        XTaskQueueTerminate,
        XTaskQueueGetCurrentProcessTaskQueue,
        XTaskQueueSetCurrentProcessTaskQueue,
        XTaskQueueRegisterWaiter,
        XTaskQueueUnregisterWaiter,
        XTaskQueueRegisterMonitor,
        XTaskQueueUnregisterMonitor,
        // async
        XAsyncBegin,
        XAsyncSchedule,
        XAsyncComplete,
        XAsyncGetStatus,
        XAsyncGetResultSize,
        XAsyncGetResult,
        XAsyncCancel,
        XAsyncRun,
        // threads
        XThreadSetTimeSensitive,
        XThreadVerifyNotTimeSensitive,
        XThreadAssertNotTimeSensitive,
        XThreadIsTimeSensitive,
        // networking
        XNetworkingQueryPreferredLocalUdpMultiplayerPort,
        XNetworkingQueryPreferredLocalUdpMultiplayerPortAsync,
        XNetworkingQueryPreferredLocalUdpMultiplayerPortAsyncResult,
        XNetworkingRegisterPreferredLocalUdpMultiplayerPortChanged,
        XNetworkingUnregisterPreferredLocalUdpMultiplayerPortChanged,
        XNetworkingQuerySecurityInformationForUrlAsync,
        XNetworkingQuerySecurityInformationForUrlAsyncResultSize,
        XNetworkingQuerySecurityInformationForUrlAsyncResult,
        XNetworkingQuerySecurityInformationForUrlUtf16Async,
        XNetworkingQuerySecurityInformationForUrlUtf16AsyncResultSize,
        XNetworkingQuerySecurityInformationForUrlUtf16AsyncResult,
        XNetworkingVerifyServerCertificate,
        XNetworkingGetConnectivityHint,
        XNetworkingRegisterConnectivityHintChanged,
        XNetworkingUnregisterConnectivityHintChanged,
        // system
        XSystemGetDeviceType,
        XSystemGetConsoleId,
        XSystemGetAnalyticsInfo,
        XSystemGetXboxLiveSandboxId,
        // package
        XPackageIsPackagedProcess,
        XPackageGetCurrentProcessPackageIdentifier,
        XPackageGetIdentifier,
        XPackageMount,
        XPackageGetMountPathSize,
        XPackageGetMountPath,
        XPackageCloseMountHandle,
        XPackageEnumeratePackages,
        // storage
        XPersistentLocalStorageGetPathSize,
        XPersistentLocalStorageGetPath,
        XPersistentLocalStorageGetSpaceInfo,
        XGameSaveFilesGetFolderWithUiAsync,
        XGameSaveFilesGetFolderWithUiResult,
        // game save containers
        XGameSaveInitializeProvider,
        XGameSaveInitializeProviderAsync,
        XGameSaveInitializeProviderResult,
        XGameSaveCloseProvider,
        XGameSaveGetRemainingQuota,
        XGameSaveGetRemainingQuotaAsync,
        XGameSaveGetRemainingQuotaResult,
        XGameSaveDeleteContainer,
        XGameSaveDeleteContainerAsync,
        XGameSaveDeleteContainerResult,
        XGameSaveCreateContainer,
        XGameSaveCloseContainer,
        XGameSaveGetContainerInfo,
        XGameSaveEnumerateContainerInfo,
        XGameSaveEnumerateContainerInfoByName,
        XGameSaveEnumerateBlobInfo,
        XGameSaveEnumerateBlobInfoByName,
        XGameSaveReadBlobData,
        XGameSaveReadBlobDataAsync,
        XGameSaveReadBlobDataResult,
        XGameSaveCreateUpdate,
        XGameSaveCloseUpdate,
        XGameSaveSubmitBlobWrite,
        XGameSaveSubmitBlobDelete,
        XGameSaveSubmitUpdate,
        XGameSaveSubmitUpdateAsync,
        XGameSaveSubmitUpdateResult,
        // users
        XUserAddAsync,
        XUserAddResult,
        XUserDuplicateHandle,
        XUserCloseHandle,
        XUserCompare,
        XUserGetMaxUsers,
        XUserGetId,
        XUserGetLocalId,
        XUserFindUserByLocalId,
        XUserFindUserById,
        XUserGetIsGuest,
        XUserGetState,
        XUserGetGamertag,
        XUserGetAgeGroup,
        XUserRegisterForChangeEvent,
        XUserUnregisterForChangeEvent,
        XUserGetTokenAndSignatureAsync,
        XUserGetTokenAndSignatureResultSize,
        XUserGetTokenAndSignatureResult,
        XUserGetTokenAndSignatureUtf16Async,
        XUserGetTokenAndSignatureUtf16ResultSize,
        XUserGetTokenAndSignatureUtf16Result,
        XUserFindForDevice,
        XUserFindControllerForUserWithUiAsync,
        XUserFindControllerForUserWithUiResult,
        // accessibility
        XClosedCaptionGetProperties,
        XClosedCaptionSetEnabled,
        XHighContrastGetMode,
        // store (offline)
        XStoreCreateContext,
        XStoreCloseContextHandle,
        // game UI (native Win32 offline dialogs)
        XGameUiShowTextEntryAsync,
        XGameUiShowTextEntryResultSize,
        XGameUiShowTextEntryResult,
        XGameUiShowMessageDialogAsync,
        XGameUiShowMessageDialogResult,
        XGameUiShowErrorDialogAsync,
        XGameUiShowErrorDialogResult,
    ]
}

// ---------------------------------------------------------------------------------------
// runtime
// ---------------------------------------------------------------------------------------

static INIT_COUNT: AtomicU32 = AtomicU32::new(0);

pub unsafe extern "system" fn XGameRuntimeInitialize() -> HRESULT {
    if INIT_COUNT.fetch_add(1, Ordering::AcqRel) == 0 {
        crate::xlog_info!("XGameRuntimeInitialize (UCL offline runtime)");
    }
    S_OK
}

pub unsafe extern "system" fn XGameRuntimeInitializeWithOptions(_options: *const c_void) -> HRESULT {
    XGameRuntimeInitialize()
}

pub unsafe extern "system" fn XGameRuntimeUninitialize() {
    INIT_COUNT.fetch_sub(1, Ordering::AcqRel);
}

pub unsafe extern "system" fn XGameRuntimeIsFeatureAvailable(feature: u32) -> bool {
    matches!(feature, 0 | 2..=13 | 15..=21)
}

// ---------------------------------------------------------------------------------------
// XThread
// ---------------------------------------------------------------------------------------

thread_local! {
    static TIME_SENSITIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub unsafe extern "system" fn XThreadSetTimeSensitive(v: bool) -> HRESULT {
    TIME_SENSITIVE.with(|c| c.set(v));
    S_OK
}

pub unsafe extern "system" fn XThreadIsTimeSensitive() -> bool {
    TIME_SENSITIVE.with(|c| c.get())
}

pub unsafe extern "system" fn XThreadVerifyNotTimeSensitive() -> HRESULT {
    if TIME_SENSITIVE.with(|c| c.get()) {
        crate::xlog_warn!("XThreadVerifyNotTimeSensitive called on a time-sensitive thread");
    }
    S_OK
}

pub unsafe extern "system" fn XThreadAssertNotTimeSensitive() {
    if TIME_SENSITIVE.with(|c| c.get()) {
        crate::xlog_warn!("XThreadAssertNotTimeSensitive called on a time-sensitive thread");
    }
}

// ---------------------------------------------------------------------------------------
// XSystem
// ---------------------------------------------------------------------------------------

pub const DEVICE_XBOX_SCARLETT_LOCKHART: u32 = 0x06;
pub const DEVICE_XBOX_SCARLETT_ANACONDA: u32 = 0x07;

pub unsafe extern "system" fn XSystemGetDeviceType() -> u32 {
    if crate::state::config().is_series_s() {
        DEVICE_XBOX_SCARLETT_LOCKHART
    } else {
        DEVICE_XBOX_SCARLETT_ANACONDA
    }
}

pub unsafe extern "system" fn XSystemGetConsoleId(size: usize, buf: *mut u8, used: *mut usize) -> HRESULT {
    write_cstr_out(&crate::state::config().console_id, buf, size, used)
}

pub unsafe extern "system" fn XSystemGetXboxLiveSandboxId(size: usize, buf: *mut u8, used: *mut usize) -> HRESULT {
    write_cstr_out(&crate::state::config().sandbox_id, buf, size, used)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XVersion {
    pub major: u16,
    pub minor: u16,
    pub build: u16,
    pub revision: u16,
}

#[repr(C)]
pub struct XSystemAnalyticsInfo {
    pub os_version: XVersion,
    pub hosting_os_version: XVersion,
    pub family: [u8; 64],
    pub form: [u8; 64],
}

fn fixed64(s: &str) -> [u8; 64] {
    let mut a = [0u8; 64];
    let b = s.as_bytes();
    a[..b.len().min(63)].copy_from_slice(&b[..b.len().min(63)]);
    a
}

/// What a console reports: the Xbox OS build, family "Windows.Xbox".
pub unsafe extern "system" fn XSystemGetAnalyticsInfo() -> XSystemAnalyticsInfo {
    let v = XVersion { major: 10, minor: 0, build: 25398, revision: 0 };
    let form = if crate::state::config().is_series_s() { "Xbox Series S" } else { "Xbox Series X" };
    XSystemAnalyticsInfo { os_version: v, hosting_os_version: v, family: fixed64("Windows.Xbox"), form: fixed64(form) }
}

// ---------------------------------------------------------------------------------------
// XPackage
// ---------------------------------------------------------------------------------------

pub fn package_identifier() -> String {
    let c = crate::state::config();
    if !c.package_identifier.is_empty() {
        return c.package_identifier.clone();
    }
    let title = crate::state::boot().map(|b| b.title.clone()).unwrap_or_else(|| "UCL.Title".into());
    format!("{title}_1.0.0.0_x64__ucl")
}

fn game_root() -> String {
    crate::state::boot()
        .map(|b| b.game_root.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".".into())
}

pub unsafe extern "system" fn XPackageIsPackagedProcess() -> bool {
    true
}

pub unsafe extern "system" fn XPackageGetCurrentProcessPackageIdentifier(size: usize, buf: *mut u8) -> HRESULT {
    write_cstr_out(&package_identifier(), buf, size, std::ptr::null_mut())
}

/// `XPackageGetIdentifier(pathOrName, bufferSize, buffer)` — slot 27 on `XPackage` takes
/// three arguments after `this` (unlike 2-arg `XPackageGetCurrentProcessPackageIdentifier`).
pub unsafe extern "system" fn XPackageGetIdentifier(_path_or_name: *const u8, size: usize, buf: *mut u8) -> HRESULT {
    write_cstr_out(&package_identifier(), buf, size, std::ptr::null_mut())
}

struct Mount {
    path: String,
}

pub unsafe extern "system" fn XPackageMount(id: *const u8, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let id = crate::util::from_cstr_ptr(id).unwrap_or_default();
    if !id.is_empty() && !id.eq_ignore_ascii_case(&package_identifier()) {
        crate::xlog_warn!("XPackageMount({id}) – unknown package (DLC?)");
        return E_NOT_FOUND;
    }
    *out = Box::into_raw(Box::new(Mount { path: game_root() })) as *mut c_void;
    S_OK
}

pub unsafe extern "system" fn XPackageGetMountPathSize(m: *mut c_void, size: *mut usize) -> HRESULT {
    if m.is_null() || size.is_null() {
        return E_INVALIDARG;
    }
    let mount = &*(m as *const Mount);
    *size = mount.path.len() + 1;
    S_OK
}

pub unsafe extern "system" fn XPackageGetMountPath(m: *mut c_void, size: usize, buf: *mut u8) -> HRESULT {
    if m.is_null() {
        return E_INVALIDARG;
    }
    write_cstr_out(&(*(m as *const Mount)).path, buf, size, std::ptr::null_mut())
}

pub unsafe extern "system" fn XPackageCloseMountHandle(m: *mut c_void) {
    if !m.is_null() {
        drop(Box::from_raw(m as *mut Mount));
    }
}

pub unsafe extern "system" fn XPackageEnumeratePackages(_kind: u32, _scope: u32, _ctx: *mut c_void, _cb: usize) -> HRESULT {
    // No DLC/related packages offline.
    S_OK
}

// ---------------------------------------------------------------------------------------
// Persistent local storage + save files
// ---------------------------------------------------------------------------------------

fn data_subdir(name: &str) -> PathBuf {
    let p = crate::state::data_dir().join(name);
    let _ = std::fs::create_dir_all(&p);
    p
}

/// Host folder behind the title's persistent local storage.
fn pls_dir() -> PathBuf {
    data_subdir("pls")
}

/// The PLS path the title is given. On the console PLS is a folder mounted at the root of a
/// drive, and titles rely on it: game A keeps only the drive name and builds
/// "<drive>:/Users/<xuid>/games/…" from it. So the title gets the VFS drive that
/// mounts `{data}\pls` ("S:\"); without such a mount, the host folder itself.
fn pls_path() -> String {
    crate::state::config().pls_drive().unwrap_or_else(|| pls_dir().to_string_lossy().into_owned())
}

pub unsafe extern "system" fn XPersistentLocalStorageGetPathSize(size: *mut usize) -> HRESULT {
    if size.is_null() {
        return E_INVALIDARG;
    }
    *size = pls_path().len() + 1;
    S_OK
}

pub unsafe extern "system" fn XPersistentLocalStorageGetPath(size: usize, buf: *mut u8, used: *mut usize) -> HRESULT {
    write_cstr_out(&pls_path(), buf, size, used)
}

#[repr(C)]
pub struct XPersistentLocalStorageSpaceInfo {
    pub available_free_bytes: u64,
    pub total_free_bytes: u64,
    pub used_bytes: u64,
    pub total_bytes: u64,
}

/// Bytes the title occupies under `root`: the sizes of regular files, recursively.
/// Entries whose metadata can't be read are skipped; the total saturates instead of
/// overflowing. Links and other reparse points are never followed and never counted —
/// a link could point outside `root`, and only in-tree bytes belong to the quota.
/// (`DirEntry::file_type` on Windows reports every name-surrogate reparse point —
/// symlinks, junctions and mount points — as `is_symlink`, without an extra syscall
/// and without dereferencing it.)
pub(crate) fn pls_used_bytes(root: &Path) -> u64 {
    let mut used = 0u64;
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_symlink() {
                continue;
            } else if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                used = used.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
            }
        }
    }
    used
}

/// `total_bytes` is the title's quota; both free figures are the smaller of the host's
/// and the quota still unused (`quota − used`, saturating at zero free once the title
/// sits over quota). `used_bytes` stays truthful even when it exceeds the quota.
fn pls_space_info(quota: u64, used: u64, avail: u64, free: u64) -> XPersistentLocalStorageSpaceInfo {
    let remaining = quota.saturating_sub(used);
    XPersistentLocalStorageSpaceInfo {
        available_free_bytes: avail.min(remaining),
        total_free_bytes: free.min(remaining),
        used_bytes: used,
        total_bytes: quota,
    }
}

pub unsafe extern "system" fn XPersistentLocalStorageGetSpaceInfo(info: *mut XPersistentLocalStorageSpaceInfo) -> HRESULT {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    if info.is_null() {
        return E_INVALIDARG;
    }
    let pls = pls_dir().to_string_lossy().into_owned();
    let (mut avail, mut total, mut free) = (0u64, 0u64, 0u64);
    let ok = GetDiskFreeSpaceExW(crate::util::wide(&pls).as_ptr(), &mut avail, &mut total, &mut free);
    // the title's quota (MicrosoftGame.Config <PersistentLocalStorage><SizeMB>, else 4 GiB)
    let quota = crate::state::config().pls_quota_bytes();
    let used = pls_used_bytes(Path::new(&pls));
    if ok == 0 {
        // host figures unavailable – let the remaining quota bound free space alone
        avail = quota;
        free = quota;
    }
    let out = pls_space_info(quota, used, avail, free);
    // titles judge "storage low/full" from these figures: log each new answer
    static LAST: std::sync::Mutex<Option<(u64, u64, u64, u64)>> = std::sync::Mutex::new(None);
    let now = (out.available_free_bytes, out.total_free_bytes, out.used_bytes, out.total_bytes);
    if let Ok(mut last) = LAST.lock() {
        if *last != Some(now) {
            *last = Some(now);
            crate::xlog_info!(
                "XPersistentLocalStorageGetSpaceInfo: {} MiB available, {} MiB free, {} MiB used of {} MiB (host {})",
                now.0 >> 20,
                now.1 >> 20,
                now.2 >> 20,
                now.3 >> 20,
                if ok == 0 { "unavailable" } else { "ok" }
            );
        }
    }
    *info = out;
    S_OK
}

static SAVE_FILES_IDENTITY: u8 = 0;

pub unsafe extern "system" fn XGameSaveFilesGetFolderWithUiAsync(_user: *mut c_void, scid: *const u8, b: *mut XAsyncBlock) -> HRESULT {
    let scid = crate::util::from_cstr_ptr(scid).unwrap_or_else(|| "default".into());
    let safe: String = scid.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    begin_with(b, &SAVE_FILES_IDENTITY as *const u8 as usize, move || {
        let p = data_subdir("saves").join(if safe.is_empty() { "default".into() } else { safe });
        std::fs::create_dir_all(&p).map_err(|_| crate::util::E_FAIL)?;
        let mut v = p.to_string_lossy().into_owned().into_bytes();
        v.push(0);
        Ok(v)
    })
}

pub unsafe extern "system" fn XGameSaveFilesGetFolderWithUiResult(b: *mut XAsyncBlock, size: usize, buf: *mut u8) -> HRESULT {
    XAsyncGetResult(b, &SAVE_FILES_IDENTITY as *const u8 as *const c_void, size, buf as *mut c_void, std::ptr::null_mut())
}

// ---------------------------------------------------------------------------------------
// XUser – one signed-in offline user
// ---------------------------------------------------------------------------------------

#[repr(C)]
pub struct User {
    magic: u32,
    refs: AtomicU32,
}

static USER: User = User { magic: 0x5553_4552, refs: AtomicU32::new(1) };
const LOCAL_ID: u64 = 1;
static USER_ADD_IDENTITY: u8 = 0;

fn user_ptr() -> *mut c_void {
    &USER as *const User as *mut c_void
}

unsafe fn valid_user(h: *mut c_void) -> bool {
    h == user_ptr()
}

pub unsafe extern "system" fn XUserAddAsync(options: u32, b: *mut XAsyncBlock) -> HRESULT {
    crate::xlog_info!("XUserAddAsync(options={options:#x}) → local offline user '{}'", crate::state::config().gamertag);
    begin_with(b, &USER_ADD_IDENTITY as *const u8 as usize, || {
        USER.refs.fetch_add(1, Ordering::AcqRel);
        Ok((user_ptr() as usize).to_le_bytes().to_vec())
    })
}

pub unsafe extern "system" fn XUserAddResult(b: *mut XAsyncBlock, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let hr = XAsyncGetResult(b, &USER_ADD_IDENTITY as *const u8 as *const c_void, 8, out as *mut c_void, std::ptr::null_mut());
    if hr >= 0 {
        user_signed_in();
    }
    hr
}

pub unsafe extern "system" fn XUserDuplicateHandle(h: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !valid_user(h) || out.is_null() {
        return E_INVALIDARG;
    }
    USER.refs.fetch_add(1, Ordering::AcqRel);
    *out = h;
    S_OK
}

pub unsafe extern "system" fn XUserCloseHandle(h: *mut c_void) {
    if valid_user(h) {
        let _ = USER.refs.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| Some(v.saturating_sub(1).max(1)));
    }
}

pub unsafe extern "system" fn XUserCompare(a: *mut c_void, b: *mut c_void) -> i32 {
    (a as isize - b as isize).signum() as i32
}

pub unsafe extern "system" fn XUserGetMaxUsers(out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = 1;
    S_OK
}

pub unsafe extern "system" fn XUserGetId(h: *mut c_void, out: *mut u64) -> HRESULT {
    if !valid_user(h) || out.is_null() {
        return E_INVALIDARG;
    }
    *out = crate::state::config().user_id;
    S_OK
}

pub unsafe extern "system" fn XUserGetLocalId(h: *mut c_void, out: *mut u64) -> HRESULT {
    if !valid_user(h) || out.is_null() {
        return E_INVALIDARG;
    }
    *out = LOCAL_ID;
    S_OK
}

pub unsafe extern "system" fn XUserFindUserByLocalId(id: u64, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if id != LOCAL_ID {
        return E_NOT_FOUND;
    }
    USER.refs.fetch_add(1, Ordering::AcqRel);
    *out = user_ptr();
    S_OK
}

pub unsafe extern "system" fn XUserFindUserById(id: u64, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if id != crate::state::config().user_id {
        return E_NOT_FOUND;
    }
    USER.refs.fetch_add(1, Ordering::AcqRel);
    *out = user_ptr();
    S_OK
}

pub unsafe extern "system" fn XUserGetIsGuest(h: *mut c_void, out: *mut bool) -> HRESULT {
    if !valid_user(h) || out.is_null() {
        return E_INVALIDARG;
    }
    *out = false;
    S_OK
}

pub unsafe extern "system" fn XUserGetState(h: *mut c_void, out: *mut u32) -> HRESULT {
    if !valid_user(h) || out.is_null() {
        return E_INVALIDARG;
    }
    *out = 0; // SignedIn
    S_OK
}

pub const GAMERTAG_SIZES: [usize; 4] = [16, 97, 15, 101]; // Classic, Modern, ModernSuffix, UniqueModern

/// A gamertag component of the configured gamertag, as XUserGamertagComponent describes it:
/// the user has no modern suffix, so ModernSuffix is empty and UniqueModern is the gamertag
/// without '#'. Each fits the component's buffer size (`GAMERTAG_SIZES`, terminator included),
/// which titles allocate: a longer configured gamertag is cut at a character boundary.
fn gamertag_component(tag: &str, component: u32) -> String {
    if component == 2 {
        return String::new(); // ModernSuffix: none
    }
    let max = match component {
        0 => 15, // Classic: 15 characters
        3 => 16, // UniqueModern: 16 rendered characters
        _ => GAMERTAG_SIZES[1] - 1,
    };
    let mut end = 0;
    for (i, c) in tag.char_indices() {
        if i + c.len_utf8() > GAMERTAG_SIZES[component as usize] - 1 || tag[..i].chars().count() >= max {
            break;
        }
        end = i + c.len_utf8();
    }
    tag[..end].to_string()
}

pub unsafe extern "system" fn XUserGetGamertag(h: *mut c_void, component: u32, size: usize, buf: *mut u8, used: *mut usize) -> HRESULT {
    if !valid_user(h) || component > 3 {
        return E_INVALIDARG;
    }
    let value = gamertag_component(&crate::state::config().gamertag, component);
    if size < value.len() + 1 {
        if !used.is_null() {
            *used = value.len() + 1;
        }
        return E_NOT_SUFFICIENT_BUFFER;
    }
    write_cstr_out(&value, buf, size, used)
}

pub unsafe extern "system" fn XUserGetAgeGroup(h: *mut c_void, out: *mut u32) -> HRESULT {
    if !valid_user(h) || out.is_null() {
        return E_INVALIDARG;
    }
    *out = 3; // Adult
    S_OK
}

pub unsafe extern "system" fn XUserRegisterForChangeEvent(_q: *mut c_void, _ctx: *mut c_void, _cb: usize, token: *mut RegistrationToken) -> HRESULT {
    if token.is_null() {
        return E_INVALIDARG;
    }
    (*token).token = 1; // offline: the user never changes
    S_OK
}

pub unsafe extern "system" fn XUserUnregisterForChangeEvent(_token: RegistrationToken, _wait: bool) -> bool {
    true
}

#[repr(C)]
pub struct XUserGetTokenAndSignatureData {
    pub token_size: usize,
    pub signature_size: usize,
    pub token: *const u8,
    pub signature: *const u8,
}

#[repr(C)]
pub struct XUserGetTokenAndSignatureUtf16Data {
    pub token_count: usize,
    pub signature_count: usize,
    pub token: *const u16,
    pub signature: *const u16,
}

static TOKEN_UTF8_ID: u8 = 0;
static TOKEN_UTF16_ID: u8 = 0;
static FIND_CONTROLLER_ID: u8 = 0;

fn build_token_payload(utf16: bool, method: &str, url: &str, body: &[u8]) -> Result<PayloadBuf, HRESULT> {
    let tok_str = xsign::offline_token();
    let sig_str = xsign::sign_request(method, url, &tok_str, body)?;
    let (tok_bytes, sig_bytes, unit) = if utf16 {
        let tb: Vec<u8> = tok_str.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect();
        let sb: Vec<u8> = sig_str.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect();
        (tb, sb, 2usize)
    } else {
        let mut tb = tok_str.into_bytes();
        tb.push(0);
        let mut sb = sig_str.into_bytes();
        sb.push(0);
        (tb, sb, 1usize)
    };
    let header_len = 4 * std::mem::size_of::<usize>(); // 32 bytes on x64
    let sig_offset = header_len + tok_bytes.len();
    let mut bytes = Vec::with_capacity(sig_offset + sig_bytes.len());
    bytes.extend_from_slice(&(tok_bytes.len() / unit).to_le_bytes());
    bytes.extend_from_slice(&(sig_bytes.len() / unit).to_le_bytes());
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(&sig_offset.to_le_bytes());
    bytes.extend_from_slice(&tok_bytes);
    bytes.extend_from_slice(&sig_bytes);
    Ok(PayloadBuf { bytes, fixups: vec![16, 24] })
}

unsafe fn copy_capped_body(body_size: usize, body: *const c_void) -> Vec<u8> {
    if body.is_null() || body_size == 0 {
        return Vec::new();
    }
    let len = body_size.min(8192);
    std::slice::from_raw_parts(body as *const u8, len).to_vec()
}

thread_local! {
    /// tests: `xbox_live_tokens` for requests made on this thread (None: the configuration's)
    pub(crate) static TOKENS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// WININET_E_CANNOT_CONNECT: what a console that cannot reach Xbox Live gets for a token
const E_CANNOT_CONNECT: HRESULT = 0x8007_2EFD_u32 as i32;

/// The title asks for an Xbox Live token for a request (first 24 and every 64th logged).
/// Without `xbox_live_tokens` there is none: UCL has no Xbox Live.
fn note_token_request(method: &str, url: &str) -> Result<(), HRESULT> {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let tokens = TOKENS_HERE.with(|t| t.get()).unwrap_or_else(|| crate::state::config().xbox_live_tokens);
    if n < 24 || n % 64 == 0 {
        crate::xlog_info!("XUser: token #{n} for {method} {url} – {}", if tokens { "UCL's local placeholder" } else { "none: no Xbox Live (0x80072EFD)" });
    }
    if tokens {
        Ok(())
    } else {
        Err(E_CANNOT_CONNECT)
    }
}

pub unsafe extern "system" fn XUserGetTokenAndSignatureAsync(
    user: *mut c_void,
    _options: u32,
    method: *const u8,
    url: *const u8,
    _header_count: usize,
    _headers: *const c_void,
    body_size: usize,
    body: *const c_void,
    b: *mut XAsyncBlock,
) -> HRESULT {
    if !valid_user(user) || url.is_null() {
        return E_INVALIDARG;
    }
    let method = crate::util::from_cstr_ptr(method).filter(|s| !s.is_empty()).unwrap_or_else(|| "GET".into());
    let url = crate::util::from_cstr_ptr(url).unwrap_or_default();
    let allowed = note_token_request(&method, &url);
    let body = copy_capped_body(body_size, body);
    begin_with_fixups(b, &TOKEN_UTF8_ID as *const u8 as usize, move || {
        allowed?;
        build_token_payload(false, &method, &url, &body)
    })
}

pub unsafe extern "system" fn XUserGetTokenAndSignatureResultSize(b: *mut XAsyncBlock, size: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, size)
}

pub unsafe extern "system" fn XUserGetTokenAndSignatureResult(
    b: *mut XAsyncBlock,
    buffer_size: usize,
    buffer: *mut c_void,
    ptr_to_buffer: *mut *mut XUserGetTokenAndSignatureData,
    buffer_used: *mut usize,
) -> HRESULT {
    let hr = XAsyncGetResult(b, &TOKEN_UTF8_ID as *const u8 as *const c_void, buffer_size, buffer, buffer_used);
    if hr >= 0 && !ptr_to_buffer.is_null() {
        *ptr_to_buffer = buffer as *mut XUserGetTokenAndSignatureData;
    }
    hr
}

pub unsafe extern "system" fn XUserGetTokenAndSignatureUtf16Async(
    user: *mut c_void,
    _options: u32,
    method: *const u16,
    url: *const u16,
    _header_count: usize,
    _headers: *const c_void,
    body_size: usize,
    body: *const c_void,
    b: *mut XAsyncBlock,
) -> HRESULT {
    if !valid_user(user) || url.is_null() {
        return E_INVALIDARG;
    }
    let method = crate::util::from_wide_ptr(method).filter(|s| !s.is_empty()).unwrap_or_else(|| "GET".into());
    let url = crate::util::from_wide_ptr(url).unwrap_or_default();
    let allowed = note_token_request(&method, &url);
    let body = copy_capped_body(body_size, body);
    begin_with_fixups(b, &TOKEN_UTF16_ID as *const u8 as usize, move || {
        allowed?;
        build_token_payload(true, &method, &url, &body)
    })
}

pub unsafe extern "system" fn XUserGetTokenAndSignatureUtf16ResultSize(b: *mut XAsyncBlock, size: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, size)
}

pub unsafe extern "system" fn XUserGetTokenAndSignatureUtf16Result(
    b: *mut XAsyncBlock,
    buffer_size: usize,
    buffer: *mut c_void,
    ptr_to_buffer: *mut *mut XUserGetTokenAndSignatureUtf16Data,
    buffer_used: *mut usize,
) -> HRESULT {
    let hr = XAsyncGetResult(b, &TOKEN_UTF16_ID as *const u8 as *const c_void, buffer_size, buffer, buffer_used);
    if hr >= 0 && !ptr_to_buffer.is_null() {
        *ptr_to_buffer = buffer as *mut XUserGetTokenAndSignatureUtf16Data;
    }
    hr
}

/// XUserDeviceAssociationChange: the device and the users it was / is now associated with
/// (local ids; 0 is XUserNullUserLocalId)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceAssociationChange {
    pub device_id: [u8; 32],
    pub old_user: u64,
    pub new_user: u64,
}

/// device association callbacks the title registered: (token, queue, context, callback, notified)
static ASSOCIATION_CALLBACKS: std::sync::Mutex<Vec<AssociationCallback>> = std::sync::Mutex::new(Vec::new());
/// (token, queue, context, callback, notified)
type AssociationCallback = (u64, usize, usize, usize, bool);
/// the local user was handed to the title (XUserAddResult): the input devices are associated
/// with it from then on
static USER_SIGNED_IN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Signals when at least one `XUserRegisterForDeviceAssociationChanged` callback has finished
/// executing on the title's queue, so async `GameInput::RegisterDeviceCallback` can let device
/// association run first without racing ahead.
fn association_signal() -> &'static (std::sync::Mutex<bool>, std::sync::Condvar) {
    static SIG: std::sync::OnceLock<(std::sync::Mutex<bool>, std::sync::Condvar)> = std::sync::OnceLock::new();
    SIG.get_or_init(|| (std::sync::Mutex::new(false), std::sync::Condvar::new()))
}

fn mark_association_delivered() {
    let (lock, cv) = association_signal();
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    *done = true;
    cv.notify_all();
}

/// Wait up to `max_wait` for a device association callback to finish running, if the local user
/// is already signed in. Returns `true` if a device association callback has been delivered.
/// Titles that never register an association callback simply resume once `max_wait` elapses.
pub fn wait_for_device_association(max_wait: std::time::Duration) -> bool {
    if !USER_SIGNED_IN.load(Ordering::Acquire) {
        return false;
    }
    let (lock, cv) = association_signal();
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    if *done {
        return true;
    }
    let deadline = std::time::Instant::now() + max_wait;
    while !*done {
        let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
            break;
        };
        let (guard, wait_res) = cv.wait_timeout(done, rem).unwrap_or_else(|e| e.into_inner());
        done = guard;
        if wait_res.timed_out() {
            break;
        }
    }
    *done
}

/// Fire every registered device association callback that has not been notified yet once the
/// user is signed in.
fn flush_association_callbacks() {
    if !USER_SIGNED_IN.load(Ordering::Acquire) {
        return;
    }
    let pending: Vec<(u64, usize, usize, usize)> = {
        let mut g = ASSOCIATION_CALLBACKS.lock().unwrap();
        let mut out = Vec::new();
        for entry in g.iter_mut() {
            if !entry.4 {
                entry.4 = true;
                out.push((entry.0, entry.1, entry.2, entry.3));
            }
        }
        out
    };
    for (t, q, ctx, cb) in pending {
        unsafe { notify_association(t, q, ctx, cb) };
    }
}

/// The association a device gets when it becomes the signed-in user's: none → the user.
pub fn gamepad_association() -> DeviceAssociationChange {
    DeviceAssociationChange { device_id: crate::hle::gameinput::gamepad_device_id(), old_user: 0, new_user: LOCAL_ID }
}

/// Where a queued association callback is: `Done` before it starts means it was unregistered
/// while queued (it must not call the title's context), and a `Running` one is what the
/// unregister's `wait` waits for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CallState {
    Queued,
    Running,
    Done,
}

struct AssociationCall {
    token: u64,
    cb: usize,
    ctx: usize,
    change: DeviceAssociationChange,
    state: std::sync::Mutex<CallState>,
    done: std::sync::Condvar,
}

/// The association callbacks handed to a queue that have not finished yet: the unregister finds
/// them by token to cancel the queued ones and wait for a running one.
static ASSOCIATION_CALLS: std::sync::Mutex<Vec<std::sync::Arc<AssociationCall>>> = std::sync::Mutex::new(Vec::new());

unsafe extern "system" fn association_call(rec: *mut c_void, canceled: bool) {
    let call = std::sync::Arc::from_raw(rec as *const AssociationCall);
    let run = {
        let mut st = call.state.lock().unwrap();
        if canceled || *st != CallState::Queued {
            *st = CallState::Done;
            call.done.notify_all();
            false
        } else {
            *st = CallState::Running;
            true
        }
    };
    if run {
        let trace = crate::debug_tools::trace_input();
        if trace {
            crate::xlog_info!(
                "[INPUT] XUser association_call ENTER: cb={} ctx={:#x} canceled={canceled} old_user={} new_user={} dev={:?}",
                crate::modules::describe_address(call.cb),
                call.ctx,
                call.change.old_user,
                call.change.new_user,
                std::str::from_utf8(&call.change.device_id).unwrap_or("?").trim_end()
            );
        }
        let f: unsafe extern "system" fn(*mut c_void, *const DeviceAssociationChange) = std::mem::transmute(call.cb);
        f(call.ctx as *mut c_void, &call.change);
        if trace {
            crate::xlog_info!("[INPUT] XUser association_call RETURNED");
        }
        *call.state.lock().unwrap() = CallState::Done;
        call.done.notify_all();
    }
    ASSOCIATION_CALLS.lock().unwrap().retain(|c| !std::sync::Arc::ptr_eq(c, &call));
    mark_association_delivered();
}

/// The title's association callback gets the gamepad → user association, on its queue's
/// completion port.
unsafe fn notify_association(token: u64, queue: usize, ctx: usize, cb: usize) {
    if crate::debug_tools::trace_input() {
        let modes = taskqueue::queue_modes(queue as *mut c_void);
        crate::xlog_info!(
            "[INPUT] notify_association submitting to queue={queue:#x} (modes={modes:?}) cb={}",
            crate::modules::describe_address(cb)
        );
    }
    let call = std::sync::Arc::new(AssociationCall {
        token,
        cb,
        ctx,
        change: gamepad_association(),
        state: std::sync::Mutex::new(CallState::Queued),
        done: std::sync::Condvar::new(),
    });
    ASSOCIATION_CALLS.lock().unwrap().push(call.clone());
    let rec = std::sync::Arc::into_raw(call.clone());
    let hr = xasync::submit_callback(queue as *mut c_void, PORT_COMPLETION, rec as *mut c_void, association_call as usize);
    if hr < 0 {
        drop(std::sync::Arc::from_raw(rec));
        ASSOCIATION_CALLS.lock().unwrap().retain(|c| !std::sync::Arc::ptr_eq(c, &call));
        crate::xlog_warn!("XUser: the device association callback could not be queued ({:#x})", hr as u32);
        return;
    }
    crate::xlog_info!("XUser: the gamepad is now associated with the local user (device association callback)");
}

/// XUserRegisterForDeviceAssociationChanged(queue, context, callback, &token). On a console a
/// device the title sees comes associated with the signed-in user it belongs to, and the
/// title hears of it here: game A marks its controller "connected" only from this
/// callback (device arrival alone just attaches the device to the user's player), and its
/// UI screens take gamepad input only from a connected controller.
pub unsafe extern "system" fn XUserRegisterForDeviceAssociationChanged(queue: *mut c_void, ctx: *mut c_void, cb: usize, token: *mut u64) -> HRESULT {
    if token.is_null() || cb == 0 {
        return E_INVALIDARG;
    }
    let t = NEXT_ASSOCIATION_TOKEN.fetch_add(1, Ordering::Relaxed);
    *token = t;
    ASSOCIATION_CALLBACKS.lock().unwrap().push((t, queue as usize, ctx as usize, cb, false));
    let signed_in = USER_SIGNED_IN.load(Ordering::Acquire);
    crate::xlog_info!(
        "XUser: device association callback #{t:#x} registered (queue {queue:?}){}",
        if !signed_in {
            " – before the user is signed in"
        } else {
            ""
        }
    );
    flush_association_callbacks();
    S_OK
}

static NEXT_ASSOCIATION_TOKEN: AtomicU64 = AtomicU64::new(0x4153_0001);

/// No callback of `token` runs after this: one still queued is canceled (the title may free its
/// context as soon as the call returns), and with `wait` a running one is waited for.
pub unsafe extern "system" fn XUserUnregisterForDeviceAssociationChanged(token: u64, wait: bool) -> bool {
    ASSOCIATION_CALLBACKS.lock().unwrap().retain(|c| c.0 != token);
    let mut running: Vec<std::sync::Arc<AssociationCall>> = Vec::new();
    {
        let mut calls = ASSOCIATION_CALLS.lock().unwrap();
        let mut i = 0;
        while i < calls.len() {
            if calls[i].token != token {
                i += 1;
                continue;
            }
            let call = calls.remove(i);
            let mut st = call.state.lock().unwrap();
            match *st {
                CallState::Queued => *st = CallState::Done, // the queue's later call skips it
                CallState::Running => running.push(call.clone()),
                CallState::Done => {}
            }
        }
    }
    if wait {
        for call in running {
            let mut st = call.state.lock().unwrap();
            while *st != CallState::Done {
                st = call.done.wait(st).unwrap();
            }
        }
    }
    true
}

/// The local user reached the title: the gamepad becomes its device (each registered
/// association callback hears of it once).
fn user_signed_in() {
    if USER_SIGNED_IN.swap(true, Ordering::AcqRel) {
        return;
    }
    crate::xlog_info!("XUser: the local user reached the title (XUserAddResult); {} device association callback(s)", ASSOCIATION_CALLBACKS.lock().unwrap().len());
    flush_association_callbacks();
}

/// Associate every input device with the local signed-in user.
///
/// # Safety
/// `out` must be null or point to writable storage for one pointer; `device` is only read after
/// `readable` confirms it.
pub unsafe extern "system" fn XUserFindForDevice(device: *const c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if crate::debug_tools::trace_input() {
        let dev = if !device.is_null() && crate::gpu::shader::readable(device as usize, 32) {
            let b = std::slice::from_raw_parts(device as *const u8, 32);
            std::str::from_utf8(b).unwrap_or("<bin>").trim_end().to_string()
        } else {
            "<null>".to_string()
        };
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::xlog_info!("[INPUT] XUserFindForDevice({dev:?}) → local user");
        }
    }
    USER.refs.fetch_add(1, Ordering::AcqRel);
    *out = user_ptr();
    S_OK
}

pub unsafe extern "system" fn XUserFindControllerForUserWithUiAsync(user: *mut c_void, b: *mut XAsyncBlock) -> HRESULT {
    if !valid_user(user) {
        return E_INVALIDARG;
    }
    begin_with(b, &FIND_CONTROLLER_ID as *const u8 as usize, || Ok(crate::hle::gameinput::gamepad_device_id().to_vec()))
}

pub unsafe extern "system" fn XUserFindControllerForUserWithUiResult(b: *mut XAsyncBlock, device_id: *mut [u8; 32]) -> HRESULT {
    if device_id.is_null() {
        return E_INVALIDARG;
    }
    XAsyncGetResult(b, &FIND_CONTROLLER_ID as *const u8 as *const c_void, 32, device_id as *mut c_void, std::ptr::null_mut())
}

// ---------------------------------------------------------------------------------------
// XStore – deliberately unavailable (no fake licences)
// ---------------------------------------------------------------------------------------

pub unsafe extern "system" fn XStoreCreateContext(_user: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    crate::xlog_warn!("XStoreCreateContext → unavailable (offline mode, UCL does not fake licenses)");
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_NOT_SUPPORTED
}

pub unsafe extern "system" fn XStoreCloseContextHandle(_h: *mut c_void) {}

#[cfg(test)]
mod tests;
