//! ERA's SharedStorageHelper hands the caller a mount path as an HSTRING.
//! Keep the guest-visible path stable and share files by package SharedId
//! within this UCL data root. No console storage service is required.
#![allow(non_snake_case)]

use super::era_winrt::{delete_hstring, make_hstring, HString};
use crate::util::{hresult_from_win32, E_FAIL, E_OUTOFMEMORY, E_POINTER, HRESULT, S_OK};
use crate::vfs::{self, SHARED_PATH};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Mutex;

pub(super) fn exports() -> Vec<(&'static str, usize)> {
    crate::hle_exports![GetSharedStorageManager]
}

// This interface has no IUnknown prefix or Release slot. A title can
// unmount on suspend and reuse the same manager when it resumes.
#[repr(C)]
struct Vtable {
    mount: unsafe extern "system" fn(*const Manager, *mut HString) -> HRESULT,
    unmount: unsafe extern "system" fn(*const Manager) -> HRESULT,
}

#[repr(C)]
struct Manager {
    vtbl: &'static Vtable,
    lock: Mutex<()>,
}

static MANAGER: Manager = Manager { vtbl: &Vtable { mount, unmount }, lock: Mutex::new(()) };

unsafe extern "system" fn GetSharedStorageManager(out: *mut *const Manager) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = &MANAGER;
    S_OK
}

fn shared_id(xml: &str) -> Option<String> {
    let tag = xml.split('<').skip(1).filter_map(|s| s.split([' ', '\t', '\r', '\n', '>', '/']).next())
        .find(|name| name.rsplit(':').next() == Some("SharedStorage"))?;
    let ids = crate::launcher::xml_attrs(xml, tag, "SharedId");
    let id = ids.first()?.trim();
    let id = id.strip_prefix('{').and_then(|v| v.strip_suffix('}')).unwrap_or(id);
    // Never use arbitrary manifest text as a path component.
    (id.len() == 36 && id.bytes().enumerate().all(|(i, b)| match i {
        8 | 13 | 18 | 23 => b == b'-',
        _ => b.is_ascii_hexdigit(),
    })).then(|| id.to_ascii_lowercase())
}

fn directory(game: &Path, data: &Path) -> PathBuf {
    let id = std::fs::read(game.join("AppxManifest.xml")).ok()
        .and_then(|raw| crate::launcher::decode_game_config(&raw))
        .and_then(|xml| shared_id(&xml));
    match (data.parent(), id) {
        (Some(profile), Some(id)) => profile.join("SharedStorage").join(id),
        _ => data.join("SharedStorage"),
    }
}

unsafe fn mount_at(vfs: &vfs::Vfs, dir: &Path, out: *mut HString) -> HRESULT {
    let path = make_hstring(SHARED_PATH);
    if path.is_null() {
        return E_OUTOFMEMORY;
    }
    if let Err(e) = vfs.mount_shared_storage(dir) {
        delete_hstring(path);
        crate::xlog_warn!("ERA: shared storage mount failed: {e}");
        return e.raw_os_error().map(|code| hresult_from_win32(code as u32)).unwrap_or(E_FAIL);
    }
    *out = path;
    crate::xlog_info!("ERA: mounted local shared storage at {SHARED_PATH}");
    S_OK
}

unsafe extern "system" fn mount(this: *const Manager, out: *mut HString) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = ptr::null_mut();
    let Some(manager) = this.as_ref() else { return E_POINTER };
    let Some(vfs) = vfs::get() else { return E_FAIL };
    let _guard = manager.lock.lock().unwrap();
    let dir = directory(Path::new(vfs.game_root()), &crate::state::data_dir());
    mount_at(vfs, &dir, out)
}

unsafe extern "system" fn unmount(this: *const Manager) -> HRESULT {
    let Some(manager) = this.as_ref() else { return E_POINTER };
    let _guard = manager.lock.lock().unwrap();
    if let Some(vfs) = vfs::get() {
        vfs.unmount_shared_storage();
    }
    S_OK
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;
    use crate::vfs::{Target, Vfs};

    #[test]
    fn shared_storage_manager_has_two_slots_and_validates_pointers() {
        let module = crate::hle::registry().hle_for("sharedstoragehelper.dll").unwrap();
        assert_eq!(module.exports.get("GetSharedStorageManager"), Some(&(GetSharedStorageManager as usize)));
        unsafe {
            let mut manager = ptr::null();
            assert_eq!(GetSharedStorageManager(ptr::null_mut()), E_POINTER);
            assert_eq!(GetSharedStorageManager(&mut manager), S_OK);
            assert!(!manager.is_null());
            let vt = (*manager).vtbl;
            assert_eq!((vt.mount)(manager, ptr::null_mut()), E_POINTER);
            assert_eq!((vt.unmount)(ptr::null()), E_POINTER);
        }
    }

    #[test]
    fn shared_storage_uses_only_valid_ids_and_isolates_profiles() {
        let id = "01234567-89ab-cdef-0123-456789abcdef";
        assert_eq!(shared_id(r#"<mx:SharedStorage SharedId="{01234567-89AB-CDEF-0123-456789ABCDEF}"/>"#).as_deref(), Some(id));
        assert_eq!(shared_id(r#"<SharedStorage SharedId="..\other"/>"#), None);
        assert_eq!(shared_id(r#"<Storage SharedId="01234567-89ab-cdef-0123-456789abcdef"/>"#), None);
        let root = crate::state::data_dir().join("shared-id-test");
        let game = root.join("package");
        std::fs::create_dir_all(&game).unwrap();
        let data = root.join("profile").join("a");
        std::fs::write(game.join("AppxManifest.xml"), format!(r#"<x:SharedStorage SharedId="{id}"/>"#)).unwrap();
        let path = directory(&game, &data);
        assert_eq!(path, directory(&game, &root.join("profile").join("b")));
        assert_ne!(path, directory(&game, &root.join("different").join("a")));
        std::fs::write(game.join("AppxManifest.xml"), r#"<SharedStorage SharedId="12345678-9876-1234-9999-000000000000"/>"#).unwrap();
        assert_ne!(path, directory(&game, &data));
    }

    #[test]
    fn shared_storage_remount_preserves_files_and_limits_parent_paths() {
        let root = crate::state::data_dir().join("shared-mount-test");
        let game = root.join("package");
        let dir = root.join("storage");
        let temp = root.join("temp");
        let v = Vfs::new(&game, &root, vec![("T:".into(), temp.to_string_lossy().into_owned())]);
        let translated = |path: &str| match v.classify(path) {
            Target::Translated(p) => PathBuf::from(p),
            other => panic!("unexpected target {other:?}"),
        };
        let open = || unsafe {
            let mut path = ptr::null_mut();
            assert_eq!(mount_at(&v, &dir, &mut path), S_OK);
            assert_eq!(crate::hle::era_winrt::hstring_to_string(path), SHARED_PATH);
            delete_hstring(path);
        };
        open();
        open();
        assert!(dir.is_dir());
        assert_eq!(translated(r"t:\SHAREDstorage\..\save"), dir.join("save"));
        assert_eq!(translated(r"T:\SharedStorage2\save"), temp.join("SharedStorage2").join("save"));
        std::fs::write(translated("T:/SharedStorage/save"), b"keep").unwrap();
        v.unmount_shared_storage();
        v.unmount_shared_storage();
        assert_eq!(translated(SHARED_PATH), temp.join("SharedStorage"));
        open();
        assert_eq!(std::fs::read(translated(r"T:\SharedStorage\save")).unwrap(), b"keep");
        let protected = Vfs::new(&game, &root, vec![]);
        assert!(protected.mount_shared_storage(&game.join("readonly")).is_err());
        assert!(!game.join("readonly").exists());
        let custom = Vfs::new(&game, &root, vec![
            ("T:".into(), temp.to_string_lossy().into_owned()),
            (SHARED_PATH.into(), dir.to_string_lossy().into_owned()),
        ]);
        custom.mount_shared_storage(&root.join("unused")).unwrap();
        assert_eq!(custom.classify(SHARED_PATH), Target::Translated(dir.to_string_lossy().into_owned()));
        custom.unmount_shared_storage();
        assert_eq!(custom.classify(SHARED_PATH), Target::Translated(temp.join("SharedStorage").to_string_lossy().into_owned()));
    }
}
