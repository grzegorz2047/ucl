#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[repr(C)]
struct FakeList {
    vtable: usize,
    refs: u32,
}

const ALLOC: usize = 0x7E57_A130;
const PSO: usize = 0x7E57_D002;

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    let l = &mut *(this as *mut FakeList);
    l.refs += 1;
    l.refs
}

// the runtime frees the list, and a list created on another thread gets its address at once
unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    let l = &mut *(this as *mut FakeList);
    l.refs -= 1;
    if l.refs == 0 {
        super::super::bind::reset(this, ALLOC, PSO);
        super::super::alloc_pool::created_on(this as usize, ALLOC, 0);
    }
    l.refs
}

#[test]
fn a_new_list_at_a_released_lists_address_keeps_its_state() {
    let pc = [0, add_ref as usize, release as usize];
    let ext = [pc.as_ptr() as usize, 0];
    let mut list = FakeList { vtable: ext.as_ptr() as usize + 8, refs: 2 };
    let this = &mut list as *mut FakeList as *mut c_void;
    super::super::bind::reset(this, ALLOC + 0x10, PSO + 0x10);
    let (kept, n) = unsafe {
        assert_eq!(cl_release(this), 1);
        (super::super::bind::tracked_pso(this), cl_release(this))
    };
    let pso = super::super::bind::tracked_pso(this);
    let backing = super::super::alloc_pool::recording_backing_for_test(this as usize);
    super::super::bind::forget(this);
    super::super::alloc_pool::forget_list(this as usize);
    assert_eq!(kept, PSO + 0x10, "another reference is left");
    assert_eq!(n, 0);
    assert_eq!(pso, PSO, "the new list's bind state");
    assert_eq!(backing, Some(ALLOC), "the new list's allocator");
}

#[test]
fn pc_forwarded_gpu_write_hooks_mark_uav_dirty_and_forward_args() {
    let cl_ov = overrides(Kind::CommandList);
    assert!(cl_ov.contains(&("CopyTiles", cl_copy_tiles as usize)));
    assert!(cl_ov.contains(&("DiscardResource", cl_discard_resource as usize)));
    assert!(cl_ov.contains(&("AtomicCopyBufferUINT", cl_atomic_copy_buffer_uint as usize)));
    assert!(cl_ov.contains(&("AtomicCopyBufferUINT64", cl_atomic_copy_buffer_uint64 as usize)));
    assert!(overrides(Kind::DmaList).contains(&("CopyTiles", cl_copy_tiles as usize)));

    #[repr(C)]
    struct HookFakeList {
        #[allow(dead_code)] // read through COM vtable pointer
        vtable: usize,
        copy_tiles: Mutex<Vec<(usize, usize, usize, usize, u64, i32)>>,
        discard: Mutex<Vec<(usize, usize)>>,
        atomic32: Mutex<Vec<(usize, u64, usize, u64, u32, usize, usize)>>,
        atomic64: Mutex<Vec<(usize, u64, usize, u64, u32, usize, usize)>>,
    }

    unsafe extern "system" fn stub_copy_tiles(
        this: *mut c_void,
        tiled_resource: *mut c_void,
        coord: *const D3D12_TILED_RESOURCE_COORDINATE,
        size: *const D3D12_TILE_REGION_SIZE,
        buffer: *mut c_void,
        offset: u64,
        flags: D3D12_TILE_COPY_FLAGS,
    ) {
        let l = &*(this as *const HookFakeList);
        l.copy_tiles.lock().unwrap().push((
            tiled_resource as usize,
            coord as usize,
            size as usize,
            buffer as usize,
            offset,
            flags.0,
        ));
    }

    unsafe extern "system" fn stub_discard(
        this: *mut c_void,
        resource: *mut c_void,
        region: *const D3D12_DISCARD_REGION,
    ) {
        let l = &*(this as *const HookFakeList);
        l.discard.lock().unwrap().push((resource as usize, region as usize));
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "system" fn stub_atomic32(
        this: *mut c_void,
        dst: *mut c_void,
        dst_off: u64,
        src: *mut c_void,
        src_off: u64,
        deps: u32,
        dep_res: *const *mut c_void,
        dep_ranges: *const D3D12_SUBRESOURCE_RANGE_UINT64,
    ) {
        let l = &*(this as *const HookFakeList);
        l.atomic32.lock().unwrap().push((
            dst as usize,
            dst_off,
            src as usize,
            src_off,
            deps,
            dep_res as usize,
            dep_ranges as usize,
        ));
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "system" fn stub_atomic64(
        this: *mut c_void,
        dst: *mut c_void,
        dst_off: u64,
        src: *mut c_void,
        src_off: u64,
        deps: u32,
        dep_res: *const *mut c_void,
        dep_ranges: *const D3D12_SUBRESOURCE_RANGE_UINT64,
    ) {
        let l = &*(this as *const HookFakeList);
        l.atomic64.lock().unwrap().push((
            dst as usize,
            dst_off,
            src as usize,
            src_off,
            deps,
            dep_res as usize,
            dep_ranges as usize,
        ));
    }

    let copy_tiles_slot = pc_slot!("ID3D12GraphicsCommandList", "CopyTiles");
    let discard_slot = pc_slot!("ID3D12GraphicsCommandList", "DiscardResource");
    let atomic32_slot = pc_slot!("ID3D12GraphicsCommandList1", "AtomicCopyBufferUINT");
    let atomic64_slot = pc_slot!("ID3D12GraphicsCommandList1", "AtomicCopyBufferUINT64");
    assert_eq!((copy_tiles_slot, discard_slot, atomic32_slot, atomic64_slot), (18, 51, 60, 61));

    let mut pc = [0usize; 64];
    pc[copy_tiles_slot] = stub_copy_tiles as usize;
    pc[discard_slot] = stub_discard as usize;
    pc[atomic32_slot] = stub_atomic32 as usize;
    pc[atomic64_slot] = stub_atomic64 as usize;
    let ext = [pc.as_ptr() as usize, 0];
    let mut list = HookFakeList {
        vtable: ext.as_ptr() as usize + 8,
        copy_tiles: Mutex::new(Vec::new()),
        discard: Mutex::new(Vec::new()),
        atomic32: Mutex::new(Vec::new()),
        atomic64: Mutex::new(Vec::new()),
    };
    let this = &mut list as *mut HookFakeList as *mut c_void;

    let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
    let region_size = D3D12_TILE_REGION_SIZE::default();
    let discard_region = D3D12_DISCARD_REGION::default();
    let dep_res_arr = [0x4444usize as *mut c_void];
    let dep_range_arr = [D3D12_SUBRESOURCE_RANGE_UINT64::default()];

    unsafe {
        super::super::bind::clear_uav_dirty(this);
        assert!(!super::super::bind::is_uav_dirty(this));
        super::super::sparse::NAMED.with(|n| n.take());
        cl_copy_tiles(
            this,
            0x1111usize as *mut c_void,
            &coord,
            &region_size,
            0x2222usize as *mut c_void,
            0x3000,
            D3D12_TILE_COPY_FLAGS(2),
        );
        assert!(super::super::bind::is_uav_dirty(this), "CopyTiles must mark uav_dirty");
        let l = this as usize;
        assert_eq!(super::super::sparse::NAMED.with(|n| n.take()), [(l, 0x2222), (l, 0x1111)], "both may lack memory");
        assert_eq!(
            *list.copy_tiles.lock().unwrap(),
            vec![(
                0x1111,
                &coord as *const _ as usize,
                &region_size as *const _ as usize,
                0x2222,
                0x3000,
                2,
            )]
        );

        super::super::bind::clear_uav_dirty(this);
        assert!(!super::super::bind::is_uav_dirty(this));
        cl_discard_resource(this, 0x3333usize as *mut c_void, &discard_region);
        assert!(super::super::bind::is_uav_dirty(this), "DiscardResource must mark uav_dirty");
        assert_eq!(
            *list.discard.lock().unwrap(),
            vec![(0x3333, &discard_region as *const _ as usize)]
        );

        super::super::bind::clear_uav_dirty(this);
        assert!(!super::super::bind::is_uav_dirty(this));
        cl_atomic_copy_buffer_uint(
            this,
            0x5555usize as *mut c_void,
            0x100,
            0x6666usize as *mut c_void,
            0x200,
            1,
            dep_res_arr.as_ptr(),
            dep_range_arr.as_ptr(),
        );
        assert!(super::super::bind::is_uav_dirty(this), "AtomicCopyBufferUINT must mark uav_dirty");
        assert_eq!(super::super::sparse::NAMED.with(|n| n.take()), [(l, 0x5555), (l, 0x6666)]);
        assert_eq!(
            *list.atomic32.lock().unwrap(),
            vec![(
                0x5555,
                0x100,
                0x6666,
                0x200,
                1,
                dep_res_arr.as_ptr() as usize,
                dep_range_arr.as_ptr() as usize,
            )]
        );

        super::super::bind::clear_uav_dirty(this);
        assert!(!super::super::bind::is_uav_dirty(this));
        cl_atomic_copy_buffer_uint64(
            this,
            0x7777usize as *mut c_void,
            0x300,
            0x8888usize as *mut c_void,
            0x400,
            1,
            dep_res_arr.as_ptr(),
            dep_range_arr.as_ptr(),
        );
        assert!(super::super::bind::is_uav_dirty(this), "AtomicCopyBufferUINT64 must mark uav_dirty");
        assert_eq!(super::super::sparse::NAMED.with(|n| n.take()), [(l, 0x7777), (l, 0x8888)]);
        assert_eq!(
            *list.atomic64.lock().unwrap(),
            vec![(
                0x7777,
                0x300,
                0x8888,
                0x400,
                1,
                dep_res_arr.as_ptr() as usize,
                dep_range_arr.as_ptr() as usize,
            )]
        );
    }

    super::super::bind::forget(this);
}
