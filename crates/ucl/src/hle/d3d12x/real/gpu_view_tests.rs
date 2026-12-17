#![cfg(feature = "t-d3d12x-real")]
use super::*;
use crate::gpu::uma::{Uma, MAX_HEAP_WINDOWS, VIEW_WINDOWS, WINDOW};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN};

/// The 16-window layout of its own (the process's `uma::get()` is whatever the environment
/// chose) and a GPU view of `bytes` in its view windows.
fn sixteen_with_view(bytes: usize) -> (Uma, usize) {
    let u = Uma::for_runtime_windows(16 << 20, 512 << 20, MAX_HEAP_WINDOWS).expect("16-window aperture");
    let g = u.view_reserve(bytes).expect("a GPU view");
    (u, g)
}

/// A buffer view by address (device #70 / #71) covers exactly its elements: from element
/// `first` on, `n` of them – 4-byte words of a raw view, `stride` bytes of a structured one,
/// the format's bytes of a typed one. That range, no more, is what asks for a GPU view's tiles.
#[test]
fn a_view_by_address_covers_its_elements() {
    let va = 0x7_0000_1000u64;
    let (w, at, len) = buffer_words_at(va, DXGI_FORMAT_R32_TYPELESS, 3, 10, 0, true);
    assert_eq!((at, len), (va + 12, 40), "raw: 4-byte words");
    assert_eq!((w[0], w[1] & 0xFFFF, w[2]), ((va + 12) as u32, ((va + 12) >> 32) as u32, 40));
    let (w, at, len) = buffer_words_at(va, DXGI_FORMAT_UNKNOWN, 2, 5, 24, false);
    assert_eq!((at, len), (va + 48, 120), "structured: 24-byte elements");
    assert_eq!((w[0], w[1] >> 16, w[2]), ((va + 48) as u32, 24, 5));
    let (w, at, len) = buffer_words_at(va, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 4, 0, false);
    assert_eq!((at, len), (va + 16, 64), "typed: the format's 16 bytes");
    assert_eq!((w[0], w[1] >> 16, w[2]), ((va + 16) as u32, 16, 4));
    let (_, at, len) = buffer_words_at(va, DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true);
    assert_eq!((at, len), (va, 0), "an empty view asks for nothing");
}

/// A constant buffer view in a GPU view carries its address: shaders read the view window
/// there (its tiles show the CPU view). It was left empty: the address is no CPU memory.
#[test]
fn a_constant_buffer_view_in_a_gpu_view_carries_its_address() {
    let (u, g) = sixteen_with_view(1 << 20);
    let va = (g + 0x2_0100) as u64;
    let w = cbv_at(Some(&u), va, 256).expect("a CBV in a GPU view reaches the shaders");
    assert_eq!(w, crate::gpu::desc::cbv_words(va, 256));
    assert_eq!((w[0], w[1] & 0xFFFF, w[2]), (va as u32, (va >> 32) as u32, 16), "the address and 16 float4 rows");
    // the CPU's unified memory as before; past the view windows, and without unified memory,
    // nothing
    let sparse = (u.base() + 0x10_0000) as u64;
    assert_eq!(cbv_at(Some(&u), sparse, 64), Some(crate::gpu::desc::cbv_words(sparse, 64)));
    let first_view = (0..MAX_HEAP_WINDOWS).find(|&k| u.is_view_window(k)).unwrap();
    let after = (u.base() + (first_view + VIEW_WINDOWS) * WINDOW + 0x100) as u64;
    assert_eq!(cbv_at(Some(&u), after, 64), None, "an empty window");
    assert_eq!(cbv_at(None, va, 256), None);
    // the 4-window layout has no view windows: the same address is nothing there
    let four = Uma::for_runtime(16 << 20).expect("4-window aperture");
    assert_eq!(cbv_at(Some(&four), va, 256), None);
    assert_eq!(u.view_release(g), Some(1 << 20));
}

/// A buffer the title places in a GPU view goes over the view window's tiles, as one in a
/// sparse window does, and may run on into the next view window (the view is one range across
/// them); not into a window that is no view. It became a resource of its own that stayed zero.
#[test]
fn a_buffer_placed_in_a_gpu_view_goes_over_its_tiles() {
    let (u, g) = sixteen_with_view(2 * WINDOW);
    let k = u.window_of(g).unwrap();
    assert!(u.is_view_window(k) && u.is_view_window(k + 1));
    assert_eq!(title_buffer_window(&u, g + 0x3_0000, 0x1000), Some((k, true)));
    assert_eq!(title_buffer_window(&u, g + WINDOW - 0x1_0000, 0x2_0000), Some((k, true)), "across two view windows");
    assert_eq!(title_buffer_window(&u, g + WINDOW + 0x10, 0x100), Some((k + 1, true)));
    assert_eq!(title_buffer_window(&u, g, 0), None, "no bytes");
    // the last view window runs into an empty one
    let last = (0..MAX_HEAP_WINDOWS).rfind(|&j| u.is_view_window(j)).unwrap();
    let end = u.base() + (last + 1) * WINDOW;
    assert!(!u.is_view_window(last + 1));
    assert_eq!(title_buffer_window(&u, end - 0x1_0000, 0x2_0000), None, "past the view windows");
    // sparse and coherent windows as before: whole in their window
    assert_eq!(title_buffer_window(&u, u.base() + 0x1_0000, 0x100), Some((0, true)));
    assert_eq!(title_buffer_window(&u, u.base() + WINDOW - 0x1_0000, 0x2_0000), None, "across a sparse window's end");
    let coh = u.committed_window().unwrap();
    let (c, c_len) = u.window(coh);
    assert_eq!(title_buffer_window(&u, c + 0x1_0000, 0x100), Some((coh, false)));
    assert_eq!(title_buffer_window(&u, c + c_len - 0x100, 0x200), None);
    assert_eq!(title_buffer_window(&u, end + 0x1_0000, 0x100), None, "an empty window");
    assert_eq!(u.view_release(g), Some(2 * WINDOW));
}
