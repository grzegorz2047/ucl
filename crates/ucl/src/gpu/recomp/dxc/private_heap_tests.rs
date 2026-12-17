#![cfg(feature = "t-recomp")]
use super::*;

#[test]
fn private_dxc_allocator_obeys_imalloc_contract() {
    let malloc: IMalloc = DxcMalloc::new().unwrap().into();
    unsafe {
        let zero = malloc.Alloc(0);
        assert!(!zero.is_null());
        assert_eq!(malloc.DidAlloc(Some(zero)), 1);
        malloc.Free(Some(zero));

        let p = malloc.Alloc(16);
        assert!(!p.is_null());
        for i in 0..16 {
            p.cast::<u8>().add(i).write(i as u8);
        }
        assert!(malloc.GetSize(Some(p)) >= 16);
        assert_eq!(malloc.DidAlloc(Some(p)), 1);

        let grown = malloc.Realloc(Some(p), 64);
        assert!(!grown.is_null());
        for i in 0..16 {
            assert_eq!(grown.cast::<u8>().add(i).read(), i as u8);
        }
        assert!(malloc.Realloc(Some(grown), 0).is_null());

        let from_null = malloc.Realloc(None, 8);
        assert!(!from_null.is_null());
        malloc.Free(Some(from_null));
        malloc.Free(None);
    }
}

#[test]
fn private_allocators_compile_on_two_threads() {
    if location().is_err() {
        crate::gpu::recomp::runner::skip_test("no DXC");
        return;
    }
    if create2_fn().ok().flatten().is_none() {
        crate::gpu::recomp::runner::skip_test("DXC has no DxcCreateInstance2");
        return;
    }
    let start = Arc::new(std::sync::Barrier::new(3));
    std::thread::scope(|scope| {
        let threads: Vec<_> = [1, 2]
            .into_iter()
            .map(|x| {
                let start = start.clone();
                scope.spawn(move || {
                    start.wait();
                    let src = format!("[numthreads({x}, 1, 1)] void main() {{}}");
                    compile_here(&src, "main", "cs_6_6", &[])
                })
            })
            .collect();
        start.wait();
        for thread in threads {
            let dxil = thread.join().unwrap().unwrap();
            assert!(valid_dxil_container(&dxil));
        }
    });
}

#[test]
fn private_dxc_heap_outlives_its_allocator() {
    // a block DXC keeps after the compiler and its allocator are released (e.g. lazily made
    // global state) is still memory: the heap is not destroyed with the allocator
    let malloc: IMalloc = DxcMalloc::new().unwrap().into();
    let p = unsafe { malloc.Alloc(4096) }.cast::<u8>();
    assert!(!p.is_null());
    unsafe { std::ptr::write_bytes(p, 0x5a, 4096) };
    drop(malloc);
    assert!((0..4096).all(|i| unsafe { p.add(i).read() } == 0x5a));
}

unsafe extern "system" fn no_interface(_: *mut c_void, _: *const GUID, _: *const GUID, p: *mut *mut c_void) -> HRESULT {
    unsafe { *p = std::ptr::null_mut() };
    HRESULT(0x8000_4002u32 as i32) // E_NOINTERFACE
}

unsafe extern "system" fn class_not_registered(_: *mut c_void, _: *const GUID, _: *const GUID, p: *mut *mut c_void) -> HRESULT {
    unsafe { *p = std::ptr::null_mut() };
    HRESULT(0x8004_0154u32 as i32) // REGDB_E_CLASSNOTREG
}

unsafe extern "system" fn ok_without_object(_: *mut c_void, _: *const GUID, _: *const GUID, p: *mut *mut c_void) -> HRESULT {
    unsafe { *p = std::ptr::null_mut() };
    HRESULT(0)
}

#[test]
fn failed_private_heap_compiler_falls_back_to_dxc_create_instance() {
    if location().is_err() {
        crate::gpu::recomp::runner::skip_test("no DXC");
        return;
    }
    let create = create_fn().unwrap();
    for create2 in [no_interface as CreateInstance2, class_not_registered, ok_without_object] {
        let (c, private) = new_compiler(Some(create2), create).unwrap();
        assert!(!private);
        let dxil = compile_with(&c, "[numthreads(4, 1, 1)] void main() {}", "main", "cs_6_6", &[]).unwrap();
        assert!(valid_dxil_container(&dxil));
    }
}

#[test]
fn private_heap_compiler_gives_the_same_dxil_as_the_process_heap() {
    if location().is_err() {
        crate::gpu::recomp::runner::skip_test("no DXC");
        return;
    }
    let Some(create2) = create2_fn().unwrap() else {
        crate::gpu::recomp::runner::skip_test("DXC has no DxcCreateInstance2");
        return;
    };
    let create = create_fn().unwrap();
    let (private, on_private) = new_compiler(Some(create2), create).unwrap();
    let (plain, on_plain) = new_compiler(None, create).unwrap();
    assert!(on_private && !on_plain);
    let src = r#"
            Texture2D<float4> t : register(t0);
            SamplerState s : register(s0);
            cbuffer c : register(b0) { float4 k[8]; uint n; };
            float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
                float4 acc = 0;
                [loop] for (uint i = 0; i < n; i++) {
                    float4 x = t.Sample(s, uv + k[i & 7].xy);
                    acc = x.a > 0.5 ? acc + x * k[i & 7] : max(acc, x.zyxw);
                }
                return acc * rsqrt(dot(acc, acc) + 1e-6);
            }
        "#;
    let a = compile_with(&private, src, "main", "ps_6_6", &[]).unwrap();
    let b = compile_with(&plain, src, "main", "ps_6_6", &[]).unwrap();
    assert!(valid_dxil_container(&a));
    assert_eq!(a, b);
}
