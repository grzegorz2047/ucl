//! Offline native Win32 implementation of `XGameUi` modal dialogs (`XGameUiShowTextEntry*`,
//! `XGameUiShowMessageDialog*`, `XGameUiShowErrorDialog*`).
//!
//! Forwarding these to PC `xgameruntime.dll` invokes Xbox Gaming Services / Xbox Game Bar,
//! which prompts for a Microsoft / Xbox Live sign-in on Windows. Handling them with native
//! Win32 dialogs works 100% offline for both Xbox One and Xbox Series X|S titles.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::Once;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{GetStockObject, DEFAULT_GUI_FONT};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use super::xasync::{begin_with, XAsyncBlock, XAsyncGetResult, XAsyncGetResultSize};
use crate::util::{E_ABORT, E_INVALIDARG, HRESULT};

#[link(name = "user32")]
extern "system" {
    fn SetFocus(hwnd: HWND) -> HWND;
}

const COLOR_BTNFACE_BRUSH: isize = 15 + 1; // COLOR_BTNFACE + 1

static TEXT_ENTRY_IDENTITY: u8 = 0;
static MESSAGE_DIALOG_IDENTITY: u8 = 0;
static ERROR_DIALOG_IDENTITY: u8 = 0;

const IDC_EDIT: isize = 1001;
const ID_BTN_OK: usize = 1; // IDOK
const ID_BTN_CANCEL: usize = 2; // IDCANCEL
const EM_SETSEL: u32 = 0x00B1;
const EM_SETLIMITTEXT: u32 = 0x00C5;
const VK_RETURN: usize = 0x0D;
const VK_ESCAPE: usize = 0x1B;

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

struct DialogState {
    edit: HWND,
    done: bool,
    accepted: bool,
    text: String,
}

unsafe extern "system" fn text_entry_wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let state_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut DialogState;
    match msg {
        WM_COMMAND => {
            let id = wp & 0xFFFF;
            if !state_ptr.is_null() && (id == ID_BTN_OK || id == ID_BTN_CANCEL) {
                let st = &mut *state_ptr;
                if id == ID_BTN_OK {
                    let len = GetWindowTextLengthW(st.edit);
                    let mut buf = vec![0u16; (len.max(0) as usize) + 1];
                    let got = GetWindowTextW(st.edit, buf.as_mut_ptr(), buf.len() as i32);
                    st.text = String::from_utf16_lossy(&buf[..got.max(0) as usize]);
                    st.accepted = true;
                } else {
                    st.accepted = false;
                }
                st.done = true;
                DestroyWindow(hwnd);
                return 0;
            }
        }
        WM_CLOSE => {
            if !state_ptr.is_null() {
                let st = &mut *state_ptr;
                st.accepted = false;
                st.done = true;
            }
            DestroyWindow(hwnd);
            return 0;
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            return 0;
        }
        _ => {}
    }
    DefWindowProcW(hwnd, msg, wp, lp)
}

fn show_native_text_entry(title: &str, description: &str, default_text: &str, max_chars: u32) -> Option<String> {
    static REG: Once = Once::new();
    let class_name = to_wide("UCLTextEntryDialogClass");
    unsafe {
        let hinst = GetModuleHandleW(std::ptr::null());
        REG.call_once(|| {
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(text_entry_wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut(),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: COLOR_BTNFACE_BRUSH as *mut c_void,
                lpszMenuName: std::ptr::null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
        });

        let has_desc = !description.trim().is_empty();
        let w = 420i32;
        let h = if has_desc { 165i32 } else { 135i32 };
        let sw = GetSystemMetrics(SM_CXSCREEN);
        let sh = GetSystemMetrics(SM_CYSCREEN);
        let x = ((sw - w) / 2).max(0);
        let y = ((sh - h) / 2).max(0);

        let title_w = to_wide(if title.trim().is_empty() { "Enter Text" } else { title });
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_DLGMODALFRAME,
            class_name.as_ptr(),
            title_w.as_ptr(),
            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
            x,
            y,
            w,
            h,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinst,
            std::ptr::null(),
        );
        if hwnd.is_null() {
            return Some(default_text.to_string());
        }

        let font = GetStockObject(DEFAULT_GUI_FONT as i32);
        let mut cur_y = 14i32;
        if has_desc {
            let static_cls = to_wide("STATIC");
            let desc_w = to_wide(description);
            let lbl = CreateWindowExW(
                0,
                static_cls.as_ptr(),
                desc_w.as_ptr(),
                WS_CHILD | WS_VISIBLE,
                16,
                cur_y,
                w - 48,
                22,
                hwnd,
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );
            if !lbl.is_null() {
                SendMessageW(lbl, WM_SETFONT, font as usize, 1);
            }
            cur_y += 26;
        }

        let edit_cls = to_wide("EDIT");
        let def_w = to_wide(default_text);
        let edit = CreateWindowExW(
            WS_EX_CLIENTEDGE,
            edit_cls.as_ptr(),
            def_w.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL as u32,
            16,
            cur_y,
            w - 48,
            26,
            hwnd,
            IDC_EDIT as *mut c_void,
            hinst,
            std::ptr::null(),
        );
        if !edit.is_null() {
            SendMessageW(edit, WM_SETFONT, font as usize, 1);
            if max_chars > 0 {
                SendMessageW(edit, EM_SETLIMITTEXT, max_chars as usize, 0);
            }
            SendMessageW(edit, EM_SETSEL, 0, -1isize);
        }
        cur_y += 38;

        let btn_cls = to_wide("BUTTON");
        let ok_w = to_wide("OK");
        let cancel_w = to_wide("Cancel");
        let ok_btn = CreateWindowExW(
            0,
            btn_cls.as_ptr(),
            ok_w.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON as u32,
            w - 208,
            cur_y,
            88,
            28,
            hwnd,
            ID_BTN_OK as *mut c_void,
            hinst,
            std::ptr::null(),
        );
        let cancel_btn = CreateWindowExW(
            0,
            btn_cls.as_ptr(),
            cancel_w.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
            w - 112,
            cur_y,
            88,
            28,
            hwnd,
            ID_BTN_CANCEL as *mut c_void,
            hinst,
            std::ptr::null(),
        );
        if !ok_btn.is_null() {
            SendMessageW(ok_btn, WM_SETFONT, font as usize, 1);
        }
        if !cancel_btn.is_null() {
            SendMessageW(cancel_btn, WM_SETFONT, font as usize, 1);
        }

        let mut state = DialogState {
            edit,
            done: false,
            accepted: false,
            text: default_text.to_string(),
        };
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, &mut state as *mut DialogState as isize);

        // Make sure the dialog actually shows up above the game window and takes keyboard focus.
        let mut rc = RECT { left: 0, top: 0, right: 0, bottom: 0 };
        let _ = GetWindowRect(hwnd, &mut rc);
        ShowWindow(hwnd, SW_SHOW);
        SetForegroundWindow(hwnd);
        if !edit.is_null() {
            SetFocus(edit);
        }

        let mut msg: MSG = std::mem::zeroed();
        while !state.done && GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            if msg.message == WM_KEYDOWN {
                if msg.wParam == VK_RETURN {
                    SendMessageW(hwnd, WM_COMMAND, ID_BTN_OK, 0);
                    continue;
                }
                if msg.wParam == VK_ESCAPE {
                    SendMessageW(hwnd, WM_COMMAND, ID_BTN_CANCEL, 0);
                    continue;
                }
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        if state.accepted {
            Some(state.text)
        } else {
            None
        }
    }
}

/// `HRESULT XGameUiShowTextEntryAsync(async, titleText, descriptionText, defaultText, inputScope, maxTextLength)`
pub unsafe extern "system" fn XGameUiShowTextEntryAsync(
    b: *mut XAsyncBlock,
    title_text: *const u8,
    description_text: *const u8,
    default_text: *const u8,
    _input_scope: u32,
    max_text_length: u32,
) -> HRESULT {
    if b.is_null() {
        return E_INVALIDARG;
    }
    let title = crate::util::from_cstr_ptr(title_text).unwrap_or_default();
    let desc = crate::util::from_cstr_ptr(description_text).unwrap_or_default();
    let default = crate::util::from_cstr_ptr(default_text).unwrap_or_default();
    crate::xlog_info!(
        "XGameUiShowTextEntryAsync(title={title:?}, desc={desc:?}, default={default:?}, max={max_text_length}) -> native Win32 dialog"
    );
    begin_with(b, &TEXT_ENTRY_IDENTITY as *const u8 as usize, move || {
        match show_native_text_entry(&title, &desc, &default, max_text_length) {
            Some(mut text) => {
                if max_text_length > 0 && text.chars().count() > max_text_length as usize {
                    text = text.chars().take(max_text_length as usize).collect();
                }
                crate::xlog_info!("XGameUiShowTextEntryAsync -> accepted ({:?})", text);
                let mut bytes = text.into_bytes();
                bytes.push(0);
                Ok(bytes)
            }
            None => {
                crate::xlog_info!("XGameUiShowTextEntryAsync -> cancelled (E_ABORT)");
                Err(E_ABORT)
            }
        }
    })
}

/// `HRESULT XGameUiShowTextEntryResultSize(async, resultTextBufferSize)`
pub unsafe extern "system" fn XGameUiShowTextEntryResultSize(b: *mut XAsyncBlock, result_size: *mut u32) -> HRESULT {
    if result_size.is_null() {
        return E_INVALIDARG;
    }
    let mut sz = 0usize;
    let hr = XAsyncGetResultSize(b, &mut sz);
    if hr >= 0 {
        *result_size = sz as u32;
    }
    hr
}

/// `HRESULT XGameUiShowTextEntryResult(async, resultTextBufferSize, resultTextBuffer, resultTextBufferUsed)`
pub unsafe extern "system" fn XGameUiShowTextEntryResult(
    b: *mut XAsyncBlock,
    buf_size: u32,
    buf: *mut u8,
    used: *mut u32,
) -> HRESULT {
    if buf.is_null() {
        return E_INVALIDARG;
    }
    let mut got = 0usize;
    let hr = XAsyncGetResult(
        b,
        &TEXT_ENTRY_IDENTITY as *const u8 as *const c_void,
        buf_size as usize,
        buf as *mut c_void,
        &mut got,
    );
    if hr >= 0 && !used.is_null() {
        *used = got as u32;
    }
    hr
}

/// `HRESULT XGameUiShowMessageDialogAsync(async, titleText, contentText, btn1, btn2, btn3, defaultBtn, cancelBtn)`
pub unsafe extern "system" fn XGameUiShowMessageDialogAsync(
    b: *mut XAsyncBlock,
    title_text: *const u8,
    content_text: *const u8,
    btn1: *const u8,
    btn2: *const u8,
    btn3: *const u8,
    default_button: u32,
    cancel_button: u32,
) -> HRESULT {
    if b.is_null() {
        return E_INVALIDARG;
    }
    let title = crate::util::from_cstr_ptr(title_text).unwrap_or_default();
    let content = crate::util::from_cstr_ptr(content_text).unwrap_or_default();
    let b1 = crate::util::from_cstr_ptr(btn1);
    let b2 = crate::util::from_cstr_ptr(btn2);
    let b3 = crate::util::from_cstr_ptr(btn3);
    crate::xlog_info!(
        "XGameUiShowMessageDialogAsync(title={title:?}, content={content:?}, btns=[{b1:?}, {b2:?}, {b3:?}], default={default_button}) -> native Win32 dialog"
    );
    begin_with(b, &MESSAGE_DIALOG_IDENTITY as *const u8 as usize, move || {
        let title_w = to_wide(if title.is_empty() { "Message" } else { &title });
        let body_w = to_wide(&content);
        let flags = if b3.is_some() {
            MB_YESNOCANCEL
        } else if b2.is_some() {
            MB_OKCANCEL
        } else {
            MB_OK
        } | MB_TOPMOST
            | MB_SETFOREGROUND;
        let clicked = MessageBoxW(std::ptr::null_mut(), body_w.as_ptr(), title_w.as_ptr(), flags);
        let result_btn: u32 = match clicked {
            IDOK | IDYES => 0, // XGameUiMessageDialogButton::First
            IDNO => 1,         // XGameUiMessageDialogButton::Second
            IDCANCEL => {
                if b3.is_some() {
                    2 // Third
                } else if b2.is_some() {
                    1 // Second
                } else {
                    cancel_button.min(2)
                }
            }
            _ => default_button.min(2),
        };
        Ok(result_btn.to_le_bytes().to_vec())
    })
}

/// `HRESULT XGameUiShowMessageDialogResult(async, resultButton)`
pub unsafe extern "system" fn XGameUiShowMessageDialogResult(b: *mut XAsyncBlock, result_button: *mut u32) -> HRESULT {
    if result_button.is_null() {
        return E_INVALIDARG;
    }
    XAsyncGetResult(
        b,
        &MESSAGE_DIALOG_IDENTITY as *const u8 as *const c_void,
        std::mem::size_of::<u32>(),
        result_button as *mut c_void,
        std::ptr::null_mut(),
    )
}

/// `HRESULT XGameUiShowErrorDialogAsync(async, errorCode, context)`
pub unsafe extern "system" fn XGameUiShowErrorDialogAsync(b: *mut XAsyncBlock, error_code: HRESULT, context: *const u8) -> HRESULT {
    if b.is_null() {
        return E_INVALIDARG;
    }
    let ctx = crate::util::from_cstr_ptr(context).unwrap_or_default();
    crate::xlog_info!("XGameUiShowErrorDialogAsync(hr={:#x}, context={ctx:?}) -> S_OK (offline)", error_code as u32);
    begin_with(b, &ERROR_DIALOG_IDENTITY as *const u8 as usize, || Ok(Vec::new()))
}

/// `HRESULT XGameUiShowErrorDialogResult(async)`
pub unsafe extern "system" fn XGameUiShowErrorDialogResult(b: *mut XAsyncBlock) -> HRESULT {
    XAsyncGetResult(b, &ERROR_DIALOG_IDENTITY as *const u8 as *const c_void, 0, std::ptr::null_mut(), std::ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::xgameruntime::xasync::XAsyncGetStatus;
    use crate::util::S_OK;

    #[test]
    fn gameui_rejects_null_async_blocks_and_output_pointers() {
        unsafe {
            assert_eq!(
                XGameUiShowTextEntryAsync(std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, 32),
                E_INVALIDARG
            );
            assert_eq!(XGameUiShowTextEntryResultSize(std::ptr::null_mut(), std::ptr::null_mut()), E_INVALIDARG);
            assert_eq!(XGameUiShowTextEntryResult(std::ptr::null_mut(), 0, std::ptr::null_mut(), std::ptr::null_mut()), E_INVALIDARG);
            assert_eq!(
                XGameUiShowMessageDialogAsync(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0,
                ),
                E_INVALIDARG
            );
            assert_eq!(XGameUiShowMessageDialogResult(std::ptr::null_mut(), std::ptr::null_mut()), E_INVALIDARG);
            assert_eq!(XGameUiShowErrorDialogAsync(std::ptr::null_mut(), 0, std::ptr::null()), E_INVALIDARG);
        }
    }

    #[test]
    fn gameui_show_error_dialog_completes_offline_without_ui_prompt() {
        unsafe {
            let mut block: XAsyncBlock = std::mem::zeroed();
            let ctx = b"offline-test\0";
            assert_eq!(XGameUiShowErrorDialogAsync(&mut block, 0x8007_0005u32 as i32, ctx.as_ptr()), S_OK);
            assert_eq!(XAsyncGetStatus(&mut block, true), S_OK);
            assert_eq!(XGameUiShowErrorDialogResult(&mut block), S_OK);
        }
    }
}
