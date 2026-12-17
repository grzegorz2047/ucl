#![cfg(feature = "t-core-host")]
use super::*;
use super::super::taskqueue::{
    XTaskQueueCloseHandle, XTaskQueueCreate, XTaskQueueDispatch, XTaskQueueTerminate,
    MODE_MANUAL, PORT_WORK,
};
use crate::util::{E_ABORT, E_PENDING};

const DELETE_TEST_NAME: &str = "slot/1";

struct DeleteFixture {
    root: PathBuf,
    provider: *mut Provider,
    block: Box<XAsyncBlock>,
}

impl DeleteFixture {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("ucl-gamesave-delete-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let mut fixture = Self {
            provider: Box::into_raw(Box::new(Provider { magic: MAGIC_PROVIDER, root: root.clone() })),
            root,
            block: Box::new(unsafe { std::mem::zeroed() }),
        };
        unsafe {
            assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_MANUAL, &mut fixture.block.queue), S_OK);
        }
        std::fs::create_dir_all(fixture.container_dir().join("b")).unwrap();
        std::fs::write(fixture.blob_path(), b"synthetic save").unwrap();
        fixture
    }

    fn container_dir(&self) -> PathBuf {
        self.root.join(enc(DELETE_TEST_NAME))
    }

    fn blob_path(&self) -> PathBuf {
        self.container_dir().join("b").join("data")
    }
}

impl Drop for DeleteFixture {
    fn drop(&mut self) {
        unsafe {
            let queue = self.block.queue;
            if !queue.is_null() {
                // Drain pending work before freeing the block, including after an assertion fails.
                let _ = XTaskQueueTerminate(queue, true, std::ptr::null_mut(), 0);
                XTaskQueueCloseHandle(queue);
            }
            XGameSaveCloseProvider(self.provider);
        }
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

#[test]
fn delete_container_async_runs_on_work_dispatch_with_owned_inputs() {
    let _g = ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fixture = DeleteFixture::new();
    unsafe {
        let name = CString::new(DELETE_TEST_NAME).unwrap();
        let sibling = fixture.root.join("another-slot");
        std::fs::create_dir(&sibling).unwrap();
        assert_eq!(XGameSaveDeleteContainerAsync(fixture.provider, name.as_ptr().cast(), &mut *fixture.block), S_OK);
        drop(name);
        XGameSaveCloseProvider(fixture.provider);
        fixture.provider = std::ptr::null_mut();

        assert_eq!(XAsyncGetStatus(&mut *fixture.block, false), E_PENDING);
        assert_eq!(XGameSaveDeleteContainerResult(&mut *fixture.block), E_PENDING);
        assert_eq!(std::fs::read(fixture.blob_path()).unwrap().as_slice(), b"synthetic save");
        assert!(XTaskQueueDispatch(fixture.block.queue, PORT_WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut *fixture.block, false), S_OK);
        assert_eq!(XGameSaveDeleteContainerResult(&mut *fixture.block), S_OK);
        assert!(sibling.is_dir());
    }
    assert!(!fixture.container_dir().exists());
    assert!(fixture.root.is_dir());
}

#[test]
fn delete_container_async_terminated_queue_preserves_save() {
    let _g = ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fixture = DeleteFixture::new();
    unsafe {
        let name = CString::new(DELETE_TEST_NAME).unwrap();
        let queue = fixture.block.queue;
        assert_eq!(XGameSaveDeleteContainerAsync(fixture.provider, name.as_ptr().cast(), &mut *fixture.block), S_OK);
        assert_eq!(XAsyncGetStatus(&mut *fixture.block, false), E_PENDING);
        assert_eq!(XTaskQueueTerminate(queue, true, std::ptr::null_mut(), 0), S_OK);
        assert_eq!(XAsyncGetStatus(&mut *fixture.block, false), E_ABORT);
        assert_eq!(XGameSaveDeleteContainerResult(&mut *fixture.block), E_ABORT);
        assert_eq!(std::fs::read(fixture.blob_path()).unwrap().as_slice(), b"synthetic save");

        // A new request on the same queue fails at scheduling.
        assert_eq!(XGameSaveDeleteContainerAsync(fixture.provider, name.as_ptr().cast(), &mut *fixture.block), S_OK);
        assert_eq!(XAsyncGetStatus(&mut *fixture.block, false), E_ABORT);
        assert_eq!(XGameSaveDeleteContainerResult(&mut *fixture.block), E_ABORT);
        assert!(!XTaskQueueDispatch(queue, PORT_WORK, 0));
    }
    assert_eq!(std::fs::read(fixture.blob_path()).unwrap().as_slice(), b"synthetic save");
}

#[test]
fn delete_container_invalid_arguments_preserve_provider_root() {
    let _g = ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fixture = DeleteFixture::new();
    unsafe {
        let name = CString::new(DELETE_TEST_NAME).unwrap();
        let too_long = CString::new("a".repeat(257)).unwrap();
        assert_eq!(XGameSaveDeleteContainerAsync(fixture.provider, name.as_ptr().cast(), std::ptr::null_mut()), E_INVALIDARG);
        for (provider, name, expected) in [
            (std::ptr::null_mut(), name.as_ptr().cast(), E_INVALIDARG),
            (fixture.provider, std::ptr::null(), E_INVALIDARG),
            (fixture.provider, b"\0".as_ptr(), E_GS_INVALID_CONTAINER_NAME),
            (fixture.provider, too_long.as_ptr().cast(), E_GS_INVALID_CONTAINER_NAME),
        ] {
            assert_eq!(XGameSaveDeleteContainer(provider, name), expected);
            assert_eq!(XGameSaveDeleteContainerAsync(provider, name, &mut *fixture.block), S_OK);
            assert_eq!(XAsyncGetStatus(&mut *fixture.block, false), E_PENDING);
            assert!(XTaskQueueDispatch(fixture.block.queue, PORT_WORK, 0));
            assert_eq!(XAsyncGetStatus(&mut *fixture.block, false), expected);
            assert_eq!(XGameSaveDeleteContainerResult(&mut *fixture.block), expected);
            assert_eq!(std::fs::read(fixture.blob_path()).unwrap().as_slice(), b"synthetic save");
        }
    }
    assert!(fixture.root.is_dir());
}

unsafe extern "system" fn count_containers(i: *const ContainerInfo, ctx: *mut c_void) -> bool {
    let v = &mut *(ctx as *mut Vec<(String, String, u32, u64)>);
    let i = &*i;
    v.push((from_cstr_ptr(i.name).unwrap(), from_cstr_ptr(i.display_name).unwrap(), i.blob_count, i.total_size));
    true
}

#[test]
fn read_blob_names_require_a_complete_counted_array() {
    // Another test temporarily routes the process-global XAsync entry points
    // through the system runtime. Keep this invalid-block status check on the
    // local implementation, like every other test that exercises XAsync.
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    unsafe {
        let mut provider = std::ptr::null_mut();
        assert_eq!(
            XGameSaveInitializeProvider(
                std::ptr::null_mut(),
                b"ucl-read-name-validation\0".as_ptr(),
                false,
                &mut provider,
            ),
            S_OK
        );
        let _ = XGameSaveDeleteContainer(provider, b"slot\0".as_ptr());
        let mut container = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateContainer(provider, b"slot\0".as_ptr(), &mut container), S_OK);
        let mut update = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(container, std::ptr::null(), &mut update), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(update, b"data\0".as_ptr(), b"secret".as_ptr(), 6), S_OK);
        assert_eq!(XGameSaveSubmitUpdate(update), S_OK);
        XGameSaveCloseUpdate(update);

        let mut count = 1u32;
        let mut buffer = vec![0u64; 32];
        assert_eq!(
            XGameSaveReadBlobData(container, std::ptr::null(), &mut count, 256, buffer.as_mut_ptr() as *mut Blob),
            E_INVALIDARG
        );
        assert_eq!(count, 1, "invalid filter changed the caller's count");
        let null_name = [std::ptr::null()];
        assert_eq!(
            XGameSaveReadBlobData(container, null_name.as_ptr(), &mut count, 256, buffer.as_mut_ptr() as *mut Blob),
            E_INVALIDARG
        );

        let mut async_block: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XGameSaveReadBlobDataAsync(container, std::ptr::null(), 1, &mut async_block), E_INVALIDARG);
        assert_eq!(XAsyncGetStatus(&mut async_block, false), E_INVALIDARG, "invalid async filter started an operation");
        assert_eq!(XGameSaveReadBlobDataAsync(container, null_name.as_ptr(), 1, &mut async_block), E_INVALIDARG);

        // The documented empty filter remains the read-all form.
        count = 0;
        assert_eq!(
            XGameSaveReadBlobData(container, std::ptr::null(), &mut count, 256, buffer.as_mut_ptr() as *mut Blob),
            S_OK
        );
        assert_eq!(count, 1);

        XGameSaveCloseContainer(container);
        assert_eq!(XGameSaveDeleteContainer(provider, b"slot\0".as_ptr()), S_OK);
        XGameSaveCloseProvider(provider);
    }
}

unsafe extern "system" fn blob_names(i: *const BlobInfo, ctx: *mut c_void) -> bool {
    (*(ctx as *mut Vec<(String, u32)>)).push((from_cstr_ptr((*i).name).unwrap(), (*i).size));
    true
}

/// Names Windows does not keep as file names (device names, a trailing dot or space,
/// "." / "..") come back as they were written.
#[test]
fn names_windows_would_change_round_trip() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cfg = format!("ucl-test-names-{}\0", std::process::id());
        let mut p = std::ptr::null_mut();
        assert_eq!(XGameSaveInitializeProvider(std::ptr::null_mut(), cfg.as_ptr(), false, &mut p), S_OK);
        for container_name in ["aux", "..", "slot."] {
            let cname = format!("{container_name}\0");
            let mut c = std::ptr::null_mut();
            assert_eq!(XGameSaveCreateContainer(p, cname.as_ptr(), &mut c), S_OK);
            let mut u = std::ptr::null_mut();
            assert_eq!(XGameSaveCreateUpdate(c, std::ptr::null(), &mut u), S_OK);
            let blobs: [&[u8]; 5] = [b"aux\0", b"CON.dat\0", b"save.\0", b"save \0", b"nul .txt\0"];
            for (i, name) in blobs.iter().enumerate() {
                assert_eq!(XGameSaveSubmitBlobWrite(u, name.as_ptr(), b"0123".as_ptr(), i + 1), S_OK);
            }
            assert_eq!(XGameSaveSubmitUpdate(u), S_OK, "{container_name}");
            XGameSaveCloseUpdate(u);
            let mut names: Vec<(String, u32)> = Vec::new();
            assert_eq!(XGameSaveEnumerateBlobInfo(c, &mut names as *mut _ as *mut c_void, Some(blob_names)), S_OK);
            names.sort();
            let want: Vec<(String, u32)> = vec![("CON.dat".into(), 2), ("aux".into(), 1), ("nul .txt".into(), 5), ("save ".into(), 4), ("save.".into(), 3)];
            assert_eq!(names, want, "{container_name}");
            XGameSaveCloseContainer(c);
        }
        let mut list: Vec<(String, String, u32, u64)> = Vec::new();
        assert_eq!(XGameSaveEnumerateContainerInfo(p, &mut list as *mut _ as *mut c_void, Some(count_containers)), S_OK);
        let mut got: Vec<String> = list.into_iter().map(|c| c.0).collect();
        got.sort();
        assert_eq!(got, ["..", "aux", "slot."]);
        for name in [&b"aux\0"[..], b"..\0", b"slot.\0", b".\0"] {
            assert_eq!(XGameSaveDeleteContainer(p, name.as_ptr()), S_OK);
        }
        // deleting "." / ".." deleted only those containers, not the provider's folder or its parent
        assert!((*p).root.is_dir());
        XGameSaveCloseProvider(p);
    }
}

#[test]
fn containers_blobs_round_trip() {
let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cfg = format!("ucl-test-{}\0", std::process::id());
        let mut p = std::ptr::null_mut();
        assert_eq!(XGameSaveInitializeProvider(std::ptr::null_mut(), cfg.as_ptr(), false, &mut p), S_OK);
        let mut c = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateContainer(p, b"slot/1\0".as_ptr(), &mut c), S_OK);
        let mut u = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(c, b"Save 1\0".as_ptr(), &mut u), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u, b"data\0".as_ptr(), b"hello".as_ptr(), 5), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u, b"meta\0".as_ptr(), b"xy".as_ptr(), 2), S_OK);
        // async submit
        let mut blk: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XGameSaveSubmitUpdateAsync(u, &mut blk), S_OK);
        assert_eq!(XAsyncGetStatus(&mut blk, true), S_OK);
        assert_eq!(XGameSaveSubmitUpdateResult(&mut blk), S_OK);
        XGameSaveCloseUpdate(u);
        let mut list: Vec<(String, String, u32, u64)> = Vec::new();
        assert_eq!(XGameSaveEnumerateContainerInfo(p, &mut list as *mut _ as *mut c_void, Some(count_containers)), S_OK);
        assert_eq!(list, vec![("slot/1".to_string(), "Save 1".to_string(), 2, 7)]);
        // read everything (sync): too small first
        let mut n = 0u32;
        let mut buf = vec![0u64; 32];
        assert_eq!(XGameSaveReadBlobData(c, std::ptr::null(), &mut n, 8, buf.as_mut_ptr() as *mut Blob), E_GS_PROVIDED_BUFFER_TOO_SMALL);
        n = 0;
        assert_eq!(XGameSaveReadBlobData(c, std::ptr::null(), &mut n, 256, buf.as_mut_ptr() as *mut Blob), S_OK);
        assert_eq!(n, 2);
        let b0 = &*(buf.as_ptr() as *const Blob);
        assert_eq!((from_cstr_ptr(b0.info.name).unwrap(), b0.info.size), ("data".to_string(), 5));
        assert_eq!(std::slice::from_raw_parts(b0.data, 5), b"hello");
        // read one by name (async), then delete it
        let names = [b"meta\0".as_ptr()];
        let mut blk: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XGameSaveReadBlobDataAsync(c, names.as_ptr(), 1, &mut blk), S_OK);
        assert_eq!(XAsyncGetStatus(&mut blk, true), S_OK);
        let mut buf2 = vec![0u64; 16];
        let mut n2 = u32::MAX;
        assert_eq!(
            XGameSaveReadBlobDataResult(&mut blk, 1, buf2.as_mut_ptr() as *mut Blob, &mut n2),
            E_GS_PROVIDED_BUFFER_TOO_SMALL
        );
        assert_eq!(n2, u32::MAX, "failed result changed the output count");
        assert_eq!(XGameSaveReadBlobDataResult(&mut blk, 128, buf2.as_mut_ptr() as *mut Blob, &mut n2), S_OK);
        let b1 = &*(buf2.as_ptr() as *const Blob);
        assert_eq!((n2, std::slice::from_raw_parts(b1.data, 2)), (1, &b"xy"[..]));
        let mut u = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(c, std::ptr::null(), &mut u), S_OK);
        assert_eq!(XGameSaveSubmitBlobDelete(u, b"meta\0".as_ptr()), S_OK);
        assert_eq!(XGameSaveSubmitUpdate(u), S_OK);
        XGameSaveCloseUpdate(u);
        let names = [b"meta\0".as_ptr()];
        let mut n3 = 1u32;
        assert_eq!(XGameSaveReadBlobData(c, names.as_ptr(), &mut n3, 256, buf.as_mut_ptr() as *mut Blob), E_GS_BLOB_NOT_FOUND);
        let mut q = 0i64;
        assert_eq!(XGameSaveGetRemainingQuota(p, &mut q), S_OK);
        assert_eq!(q, QUOTA - 5);
        XGameSaveCloseContainer(c);
        assert_eq!(XGameSaveDeleteContainer(p, b"slot/1\0".as_ptr()), S_OK);
        let mut gone: Vec<(String, String, u32, u64)> = Vec::new();
        assert_eq!(XGameSaveGetContainerInfo(p, b"slot/1\0".as_ptr(), &mut gone as *mut _ as *mut c_void, Some(count_containers)), S_OK);
        assert!(gone.is_empty(), "{gone:?}");
        let root = (*p).root.clone();
        XGameSaveCloseProvider(p);
        let _ = std::fs::remove_dir_all(root);
    }
}

#[test]
fn atomic_writes_preserve_ucltmp_blobs_and_skip_leftover_temps() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cfg = format!("ucl-test-atomic-{}\0", std::process::id());
        let mut p = std::ptr::null_mut();
        assert_eq!(XGameSaveInitializeProvider(std::ptr::null_mut(), cfg.as_ptr(), false, &mut p), S_OK);
        let root = (*p).root.clone();
        let mut c = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateContainer(p, b"slot\0".as_ptr(), &mut c), S_OK);

        // Write a `.ucltmp` blob, a `~ucltmp.*` blob, and a sibling `.dat` blob.
        let mut u = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(c, b"Atomic\0".as_ptr(), &mut u), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u, b"save.ucltmp\0".as_ptr(), b"orig-ucltmp".as_ptr(), 11), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u, b"~ucltmp.1.0\0".as_ptr(), b"orig-tilde".as_ptr(), 10), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u, b"save.dat\0".as_ptr(), b"dat-v1".as_ptr(), 6), S_OK);
        assert_eq!(XGameSaveSubmitUpdate(u), S_OK);
        XGameSaveCloseUpdate(u);

        // Overwriting `save.dat` must never clobber `save.ucltmp`, and overwriting `save.ucltmp` must succeed.
        let mut u = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(c, std::ptr::null(), &mut u), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u, b"save.dat\0".as_ptr(), b"dat-v2".as_ptr(), 6), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u, b"save.ucltmp\0".as_ptr(), b"next-ucltmp".as_ptr(), 11), S_OK);
        assert_eq!(XGameSaveSubmitUpdate(u), S_OK);
        XGameSaveCloseUpdate(u);

        // A simulated crash-leftover temp file in `b/` must never be enumerated as a blob.
        let blobs_dir = (*c).dir.join("b");
        let leftover = blobs_dir.join(format!("{TMP_PREFIX}99999.7"));
        std::fs::write(&leftover, b"partial").unwrap();

        let mut listed: Vec<(String, u32)> = Vec::new();
        assert_eq!(XGameSaveEnumerateBlobInfo(c, &mut listed as *mut _ as *mut c_void, Some(blob_names)), S_OK);
        assert_eq!(
            listed,
            vec![
                ("save.dat".to_string(), 6),
                ("save.ucltmp".to_string(), 11),
                ("~ucltmp.1.0".to_string(), 10),
            ]
        );

        // Verify all three blobs retained their exact contents.
        let names = [b"save.dat\0".as_ptr(), b"save.ucltmp\0".as_ptr(), b"~ucltmp.1.0\0".as_ptr()];
        let mut count = 3u32;
        let mut buf = vec![0u64; 64];
        assert_eq!(XGameSaveReadBlobData(c, names.as_ptr(), &mut count, 512, buf.as_mut_ptr() as *mut Blob), S_OK);
        assert_eq!(count, 3);
        let b0 = &*(buf.as_ptr() as *const Blob);
        let b1 = &*(buf.as_ptr() as *const Blob).add(1);
        let b2 = &*(buf.as_ptr() as *const Blob).add(2);
        assert_eq!(std::slice::from_raw_parts(b0.data, b0.info.size as usize), b"dat-v2");
        assert_eq!(std::slice::from_raw_parts(b1.data, b1.info.size as usize), b"next-ucltmp");
        assert_eq!(std::slice::from_raw_parts(b2.data, b2.info.size as usize), b"orig-tilde");

        // Failed atomic replace (dest is an existing directory) removes its temp file.
        let _ = std::fs::remove_file(&leftover);
        let blocker = blobs_dir.join("dir_blocker");
        std::fs::create_dir_all(&blocker).unwrap();
        assert!(write_atomic(&blocker, b"cannot-replace-dir").is_err());
        let remaining_tmps: Vec<_> = std::fs::read_dir(&blobs_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(TMP_PREFIX))
            .collect();
        assert!(remaining_tmps.is_empty(), "temp file leaked on failed write_atomic: {remaining_tmps:?}");

        XGameSaveCloseContainer(c);
        XGameSaveCloseProvider(p);
        let _ = std::fs::remove_dir_all(root);
    }
}

#[test]
fn case_insensitive_blob_and_container_matching_on_ntfs() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cfg = format!("ucl-test-case-{}\0", std::process::id());
        let mut p = std::ptr::null_mut();
        assert_eq!(XGameSaveInitializeProvider(std::ptr::null_mut(), cfg.as_ptr(), false, &mut p), S_OK);
        let root = (*p).root.clone();

        // Write container "SlotMixed" and blob "Meta"
        let mut c1 = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateContainer(p, b"SlotMixed\0".as_ptr(), &mut c1), S_OK);
        let mut u1 = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(c1, b"Display 1\0".as_ptr(), &mut u1), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u1, b"Meta\0".as_ptr(), b"old".as_ptr(), 3), S_OK);
        assert_eq!(XGameSaveSubmitUpdate(u1), S_OK);
        XGameSaveCloseUpdate(u1);
        XGameSaveCloseContainer(c1);

        // Re-open with lowercase name, overwrite "meta", then query/read using different casings.
        let mut c2 = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateContainer(p, b"slotmixed\0".as_ptr(), &mut c2), S_OK);
        let mut u2 = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(c2, b"Display 2\0".as_ptr(), &mut u2), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u2, b"meta\0".as_ptr(), b"fresh".as_ptr(), 5), S_OK);
        assert_eq!(XGameSaveSubmitUpdate(u2), S_OK);
        XGameSaveCloseUpdate(u2);

        for query_name in [b"meta\0".as_ptr(), b"Meta\0".as_ptr(), b"META\0".as_ptr()] {
            let names = [query_name];
            let mut count = 1u32;
            let mut buf = vec![0u64; 32];
            assert_eq!(XGameSaveReadBlobData(c2, names.as_ptr(), &mut count, 256, buf.as_mut_ptr() as *mut Blob), S_OK);
            assert_eq!(count, 1);
            let b0 = &*(buf.as_ptr() as *const Blob);
            assert_eq!(std::slice::from_raw_parts(b0.data, b0.info.size as usize), b"fresh");
        }

        let mut prefixed_blobs: Vec<(String, u32)> = Vec::new();
        assert_eq!(
            XGameSaveEnumerateBlobInfoByName(c2, b"me\0".as_ptr(), &mut prefixed_blobs as *mut _ as *mut c_void, Some(blob_names)),
            S_OK
        );
        assert_eq!(prefixed_blobs.len(), 1);
        assert!(prefixed_blobs[0].0.eq_ignore_ascii_case("meta"));

        let mut exact_c: Vec<(String, String, u32, u64)> = Vec::new();
        assert_eq!(
            XGameSaveGetContainerInfo(p, b"slotmixed\0".as_ptr(), &mut exact_c as *mut _ as *mut c_void, Some(count_containers)),
            S_OK
        );
        assert_eq!(exact_c.len(), 1);
        assert_eq!(exact_c[0].1, "Display 2");

        let mut prefix_c: Vec<(String, String, u32, u64)> = Vec::new();
        assert_eq!(
            XGameSaveEnumerateContainerInfoByName(p, b"slot\0".as_ptr(), &mut prefix_c as *mut _ as *mut c_void, Some(count_containers)),
            S_OK
        );
        assert_eq!(prefix_c.len(), 1);

        XGameSaveCloseContainer(c2);
        XGameSaveCloseProvider(p);
        let _ = std::fs::remove_dir_all(root);
    }
}

#[test]
fn initialize_provider_result_rejects_null_out_without_consuming_async() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cfg = format!("ucl-test-null-out-{}\0", std::process::id());
        let mut blk: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XGameSaveInitializeProviderAsync(std::ptr::null_mut(), cfg.as_ptr(), false, &mut blk), S_OK);
        assert_eq!(XAsyncGetStatus(&mut blk, true), S_OK);

        // Passing null `out` must fail with E_INVALIDARG and preserve the completed async result.
        assert_eq!(XGameSaveInitializeProviderResult(&mut blk, std::ptr::null_mut()), E_INVALIDARG);

        let mut p = std::ptr::null_mut();
        assert_eq!(XGameSaveInitializeProviderResult(&mut blk, &mut p), S_OK);
        assert!(!p.is_null());
        let root = (*p).root.clone();
        XGameSaveCloseProvider(p);
        let _ = std::fs::remove_dir_all(root);
    }
}

#[test]
fn delete_container_rejects_empty_name_without_wiping_provider_root() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cfg = format!("ucl-test-empty-del-{}\0", std::process::id());
        let mut p = std::ptr::null_mut();
        assert_eq!(XGameSaveInitializeProvider(std::ptr::null_mut(), cfg.as_ptr(), false, &mut p), S_OK);
        let root = (*p).root.clone();
        let mut c = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateContainer(p, b"slot1\0".as_ptr(), &mut c), S_OK);
        let mut u = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateUpdate(c, b"Save 1\0".as_ptr(), &mut u), S_OK);
        assert_eq!(XGameSaveSubmitBlobWrite(u, b"data\0".as_ptr(), b"keepme".as_ptr(), 6), S_OK);
        assert_eq!(XGameSaveSubmitUpdate(u), S_OK);
        XGameSaveCloseUpdate(u);

        // Empty and overlong names must be rejected without touching the provider root or any container.
        assert_eq!(XGameSaveDeleteContainer(p, b"\0".as_ptr()), E_GS_INVALID_CONTAINER_NAME);
        let overlong = format!("{}\0", "a".repeat(257));
        assert_eq!(XGameSaveDeleteContainer(p, overlong.as_ptr()), E_GS_INVALID_CONTAINER_NAME);

        let mut blk: XAsyncBlock = std::mem::zeroed();
        assert_eq!(XGameSaveDeleteContainerAsync(p, b"\0".as_ptr(), &mut blk), S_OK);
        assert_eq!(XAsyncGetStatus(&mut blk, true), E_GS_INVALID_CONTAINER_NAME);
        assert_eq!(XGameSaveDeleteContainerResult(&mut blk), E_GS_INVALID_CONTAINER_NAME);

        assert!(root.is_dir(), "provider root must still exist");
        let mut list: Vec<(String, String, u32, u64)> = Vec::new();
        assert_eq!(XGameSaveEnumerateContainerInfo(p, &mut list as *mut _ as *mut c_void, Some(count_containers)), S_OK);
        assert_eq!(list, vec![("slot1".to_string(), "Save 1".to_string(), 1, 6)]);

        let names = [b"data\0".as_ptr()];
        let mut n = 1u32;
        let mut buf = vec![0u64; 32];
        assert_eq!(XGameSaveReadBlobData(c, names.as_ptr(), &mut n, 256, buf.as_mut_ptr() as *mut Blob), S_OK);
        assert_eq!(n, 1);
        let b0 = &*(buf.as_ptr() as *const Blob);
        assert_eq!(std::slice::from_raw_parts(b0.data, 6), b"keepme");

        XGameSaveCloseContainer(c);
        XGameSaveCloseProvider(p);
        let _ = std::fs::remove_dir_all(root);
    }
}

#[test]
fn blob_enumeration_sees_one_submitted_update() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = Temp(std::env::temp_dir().join(format!("ucl-blob-enum-{}-{nonce}", std::process::id())));
    let dir = root.0.join("slot");
    std::fs::create_dir_all(&dir).unwrap();
    let names: Vec<String> = (0..16).map(|n| format!("blob{n:02}")).collect();
    let ops = |size| names.iter().map(|name| (name.clone(), Some(vec![0u8; size]))).collect::<Vec<_>>();
    assert_eq!(apply(&dir, None, &ops(8)), S_OK);

    let mut container = Container { magic: MAGIC_CONTAINER, name: "slot".into(), dir: dir.clone() };
    let address = &mut container as *mut Container as usize;
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let start = std::sync::Arc::new(std::sync::Barrier::new(2));
    let reader_done = done.clone();
    let reader_start = start.clone();
    let reader = std::thread::spawn(move || {
        reader_start.wait();
        let mut reads = 0usize;
        let mut mixed = 0usize;
        while !reader_done.load(std::sync::atomic::Ordering::Relaxed) {
            let mut rows: Vec<(String, u32)> = Vec::new();
            let hr = unsafe { XGameSaveEnumerateBlobInfo(address as *mut Container, &mut rows as *mut _ as *mut c_void, Some(blob_names)) };
            assert_eq!(hr, S_OK);
            reads += 1;
            if rows.len() != 16 || rows.iter().any(|(_, size)| *size != rows[0].1) {
                mixed += 1;
            }
        }
        (reads, mixed)
    });
    start.wait();
    for round in 0..30 {
        assert_eq!(apply(&dir, None, &ops(if round % 2 == 0 { 16 } else { 8 })), S_OK);
    }
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    let (reads, mixed) = reader.join().unwrap();
    assert!(reads > 0, "the reader never enumerated blobs");
    assert_eq!(mixed, 0, "{mixed} of {reads} enumerations mixed submitted updates");
}

/// A container with no saved data is not an error: the call succeeds and the callback
/// is not called, as on the console (first launch).
#[test]
fn get_container_info_of_a_container_without_saved_data_succeeds_without_a_result() {
    let _g = crate::hle::xgameruntime::xasync::ASYNC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cfg = format!("ucl-test-info-missing-{}\0", std::process::id());
        let mut p = std::ptr::null_mut();
        assert_eq!(XGameSaveInitializeProvider(std::ptr::null_mut(), cfg.as_ptr(), false, &mut p), S_OK);
        let root = (*p).root.clone();
        let mut info: Vec<(String, String, u32, u64)> = Vec::new();
        let ctx = &mut info as *mut _ as *mut c_void;

        // Never created.
        assert_eq!(XGameSaveGetContainerInfo(p, b"missing\0".as_ptr(), ctx, Some(count_containers)), S_OK);
        let longest = format!("{}\0", "a".repeat(256));
        assert_eq!(XGameSaveGetContainerInfo(p, longest.as_ptr(), ctx, Some(count_containers)), S_OK);
        assert!(info.is_empty(), "{info:?}");

        // Created, but no update was ever submitted.
        let mut c = std::ptr::null_mut();
        assert_eq!(XGameSaveCreateContainer(p, b"fresh\0".as_ptr(), &mut c), S_OK);
        assert_eq!(XGameSaveGetContainerInfo(p, b"fresh\0".as_ptr(), ctx, Some(count_containers)), S_OK);
        assert!(info.is_empty(), "{info:?}");
        XGameSaveCloseContainer(c);

        // A name XGameSaveCreateContainer rejects is rejected here with the same error.
        let overlong = format!("{}\0", "a".repeat(257));
        assert_eq!(XGameSaveGetContainerInfo(p, b"\0".as_ptr(), ctx, Some(count_containers)), E_GS_INVALID_CONTAINER_NAME);
        assert_eq!(XGameSaveGetContainerInfo(p, overlong.as_ptr(), ctx, Some(count_containers)), E_GS_INVALID_CONTAINER_NAME);
        assert!(info.is_empty(), "{info:?}");

        XGameSaveCloseProvider(p);
        let _ = std::fs::remove_dir_all(root);
    }
}

#[test]
fn get_container_info_reports_storage_errors() {
    unsafe {
        let mut info: Vec<(String, String, u32, u64)> = Vec::new();
        let ctx = &mut info as *mut _ as *mut c_void;

        // Provider root is a file, not a directory.
        let mut pr = Provider { magic: MAGIC_PROVIDER, root: std::env::current_exe().unwrap() };
        let r = XGameSaveGetContainerInfo(&mut pr, b"slot\0".as_ptr(), ctx, Some(count_containers));
        assert_eq!(r, E_FAIL);
        assert!(info.is_empty(), "{info:?}");

        // Container's `b` entry is a file instead of a directory.
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("ucl-gamesave-err-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(root.join("slot")).unwrap();
        std::fs::write(root.join("slot").join("b"), b"not a directory").unwrap();
        let mut pr = Provider { magic: MAGIC_PROVIDER, root: root.clone() };
        let r = XGameSaveGetContainerInfo(&mut pr, b"slot\0".as_ptr(), ctx, Some(count_containers));
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(r, E_FAIL);
        assert!(info.is_empty(), "{info:?}");
    }
}

#[test]
fn replace_retry_immediate_success_runs_once_without_sleeping() {
    let mut attempts = 0usize;
    let mut sleeps = Vec::new();
    let res = retry_replace_with(
        || {
            attempts += 1;
            Ok(())
        },
        |ms| sleeps.push(ms),
    );
    assert!(res.is_ok());
    assert_eq!(attempts, 1);
    assert!(sleeps.is_empty());
}

#[test]
fn replace_retry_succeeds_after_transient_lock_errors() {
    let transient = [5i32, 32, 33];
    let mut attempts = 0usize;
    let mut sleeps = Vec::new();
    let res = retry_replace_with(
        || {
            let idx = attempts;
            attempts += 1;
            if let Some(&code) = transient.get(idx) {
                Err(std::io::Error::from_raw_os_error(code))
            } else {
                Ok(())
            }
        },
        |ms| sleeps.push(ms),
    );
    assert!(res.is_ok());
    assert_eq!(attempts, 4);
    assert_eq!(sleeps, [10, 20, 30]);

    // Succeeding on the final allowed attempt (after all 8 retries) still succeeds.
    let mut attempts = 0usize;
    let mut sleeps = Vec::new();
    let res = retry_replace_with(
        || {
            attempts += 1;
            if attempts <= 8 {
                Err(std::io::Error::from_raw_os_error(32))
            } else {
                Ok(())
            }
        },
        |ms| sleeps.push(ms),
    );
    assert!(res.is_ok());
    assert_eq!(attempts, 9);
    assert_eq!(sleeps, [10, 20, 30, 40, 50, 50, 50, 50]);
}

#[test]
fn replace_retry_exhaustion_returns_last_error_after_full_schedule() {
    let mut attempts = 0usize;
    let mut sleeps = Vec::new();
    let err = retry_replace_with(
        || {
            attempts += 1;
            let code = if attempts == 9 { 33 } else { 32 };
            Err(std::io::Error::from_raw_os_error(code))
        },
        |ms| sleeps.push(ms),
    )
    .unwrap_err();
    assert_eq!(attempts, 9);
    assert_eq!(sleeps, [10, 20, 30, 40, 50, 50, 50, 50]);
    assert_eq!(sleeps.iter().sum::<u64>(), 300);
    assert_eq!(err.raw_os_error(), Some(33));
}

#[test]
fn replace_retry_aborts_immediately_on_non_retryable_errors() {
    for code in [2i32, 3, 112] {
        let mut attempts = 0usize;
        let mut sleeps = Vec::new();
        let err = retry_replace_with(
            || {
                attempts += 1;
                Err(std::io::Error::from_raw_os_error(code))
            },
            |ms| sleeps.push(ms),
        )
        .unwrap_err();
        assert_eq!(attempts, 1, "code={code}");
        assert!(sleeps.is_empty(), "code={code}");
        assert_eq!(err.raw_os_error(), Some(code));
    }

    // Synthetic io::Error without an OS code must also abort immediately.
    let mut attempts = 0usize;
    let mut sleeps = Vec::new();
    let err = retry_replace_with(
        || {
            attempts += 1;
            Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "synthetic"))
        },
        |ms| sleeps.push(ms),
    )
    .unwrap_err();
    assert_eq!(attempts, 1);
    assert!(sleeps.is_empty());
    assert_eq!(err.raw_os_error(), None);

    // Non-retryable error after an initial transient error aborts without further retries.
    let mut attempts = 0usize;
    let mut sleeps = Vec::new();
    let err = retry_replace_with(
        || {
            attempts += 1;
            let code = if attempts == 1 { 5 } else { 112 };
            Err(std::io::Error::from_raw_os_error(code))
        },
        |ms| sleeps.push(ms),
    )
    .unwrap_err();
    assert_eq!(attempts, 2);
    assert_eq!(sleeps, [10]);
    assert_eq!(err.raw_os_error(), Some(112));
}