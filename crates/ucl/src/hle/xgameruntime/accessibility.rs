//! XAccessibility – closed caption properties and high-contrast mode queries (`XAccessibility.h`).
//!
//! Exported directly for titles that import these functions by name, and used as the built-in
//! COM fallback for `QueryApiImpl(XACCESSIBILITY, ...)` when `System32\xgameruntime.dll` is not
//! installed (mirroring the `XAsync` fallback in `api.rs`).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::util::{E_INVALIDARG, HRESULT, S_OK};

/// `XColor` (`XGameRuntimeTypes.h`): `union { struct { uint8_t A, R, G, B; }; uint32_t Value; }`.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XColor {
    pub a: u8,
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

/// `XClosedCaptionProperties` (`XAccessibility.h`, 28 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XClosedCaptionProperties {
    pub background_color: XColor,
    pub font_color: XColor,
    pub window_color: XColor,
    /// `XClosedCaptionFontEdgeAttribute` (`0` = Default)
    pub font_edge_attribute: u32,
    /// `XClosedCaptionFontStyle` (`0` = Default)
    pub font_style: u32,
    pub font_scale: f32,
    /// C++ `bool` (`0` = false, `1` = true)
    pub enabled: u8,
    pub _pad: [u8; 3],
}

/// `XHighContrastMode` (`XAccessibility.h`).
pub const XHIGH_CONTRAST_MODE_OFF: u32 = 0;
pub const XHIGH_CONTRAST_MODE_DARK: u32 = 1;
pub const XHIGH_CONTRAST_MODE_LIGHT: u32 = 2;
#[allow(dead_code)]
pub const XHIGH_CONTRAST_MODE_OTHER: u32 = 3;

static CLOSED_CAPTION_ENABLED: AtomicBool = AtomicBool::new(false);

const HCF_HIGHCONTRASTON: u32 = 0x0000_0001;

#[repr(C)]
struct HighContrastW {
    cb_size: u32,
    dw_flags: u32,
    lpsz_default_scheme: *mut u16,
}

fn default_closed_caption_properties(enabled: bool) -> XClosedCaptionProperties {
    XClosedCaptionProperties {
        background_color: XColor { a: 0xFF, r: 0x00, g: 0x00, b: 0x00 },
        font_color: XColor { a: 0xFF, r: 0xFF, g: 0xFF, b: 0xFF },
        window_color: XColor { a: 0x00, r: 0x00, g: 0x00, b: 0x00 },
        font_edge_attribute: 0,
        font_style: 0,
        font_scale: 1.0,
        enabled: u8::from(enabled),
        _pad: [0; 3],
    }
}

fn classify_high_contrast(enabled: bool, window_colorref: u32) -> u32 {
    if !enabled {
        return XHIGH_CONTRAST_MODE_OFF;
    }
    // Win32 COLORREF is 0x00BBGGRR.
    let r = window_colorref & 0xFF;
    let g = (window_colorref >> 8) & 0xFF;
    let b = (window_colorref >> 16) & 0xFF;
    // Rec.601 luma scaled by 1000 (range 0..=255_000; midpoint 127_500).
    if 299 * r + 587 * g + 114 * b < 127_500 {
        XHIGH_CONTRAST_MODE_DARK
    } else {
        XHIGH_CONTRAST_MODE_LIGHT
    }
}

pub unsafe extern "system" fn XClosedCaptionGetProperties(properties: *mut XClosedCaptionProperties) -> HRESULT {
    if properties.is_null() {
        return E_INVALIDARG;
    }
    let enabled = CLOSED_CAPTION_ENABLED.load(Ordering::Acquire);
    std::ptr::write(properties, default_closed_caption_properties(enabled));
    S_OK
}

pub unsafe extern "system" fn XClosedCaptionSetEnabled(enabled: u8) -> HRESULT {
    CLOSED_CAPTION_ENABLED.store(enabled != 0, Ordering::Release);
    S_OK
}

pub unsafe extern "system" fn XHighContrastGetMode(mode: *mut u32) -> HRESULT {
    if mode.is_null() {
        return E_INVALIDARG;
    }
    use windows::Win32::Graphics::Gdi::{GetSysColor, COLOR_WINDOW};
    use windows_sys::Win32::UI::WindowsAndMessaging::{SystemParametersInfoW, SPI_GETHIGHCONTRAST};

    let mut hc = HighContrastW {
        cb_size: std::mem::size_of::<HighContrastW>() as u32,
        dw_flags: 0,
        lpsz_default_scheme: std::ptr::null_mut(),
    };
    let ok = SystemParametersInfoW(
        SPI_GETHIGHCONTRAST,
        hc.cb_size,
        &mut hc as *mut HighContrastW as *mut c_void,
        0,
    );
    if ok == 0 {
        return crate::util::E_FAIL;
    }
    let enabled = (hc.dw_flags & HCF_HIGHCONTRASTON) != 0;
    let color = if enabled { GetSysColor(COLOR_WINDOW) } else { 0 };
    std::ptr::write(mode, classify_high_contrast(enabled, color));
    S_OK
}

#[cfg(test)]
pub(crate) static ACCESSIBILITY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests;
