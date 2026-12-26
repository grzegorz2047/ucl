//! On-frame picture sanity check (`UCL_PICTURE_CHECK=1`).
//!
//! Default-OFF, zero extra GPU readback, zero title-specific logic.
//! Piggybacks directly on the bottom-up 24-bit BGR BMP pixel buffer produced by
//! `present.rs::write_frame` for `tag == "frame"` (`UCL_FRAME_DUMP_SECS`), computing
//! the exact same interior (letterbox-cropped) metrics and thresholds as the host
//! verdict script:
//! - Logs one line per dumped frame (`D3D12.X: PICTURE-CHECK frame=...`).
//! - Once the run's verdict holds for `UCL_PICTURE_CHECK_HOLD` frames (default `3`,
//!   clamped `1..=16`) after world entry, emits a single terminal verdict line:
//!   `D3D12.X: PICTURE-CHECK VERDICT=<wrong|none-found|undecided> ...`
//!   so a live test harness can stop a run as soon as the verdict is locked.
//!   Note: `"none-found"` means no checked corruption signature fired, not proof
//!   that the picture is visually correct.
//!
//! Switches (default OFF):
//! - `UCL_PICTURE_CHECK`: unset/`0`/`off`/`false` = OFF; `1`/`on`/`true` = ON.
//! - `UCL_PICTURE_CHECK_HOLD=<N>`: frames required to lock verdict (default `3`, `1..=16`).

use std::sync::{Mutex, OnceLock};

const DEFAULT_HOLD: usize = 3;
const LOADING_STREAK_MIN: usize = 6;
const WORLD_ENTRY_ZERO_PCT: f64 = 5.0;
const WORLD_ENTRY_BLK_PCT: f64 = 10.0;
const SAT1_WRONG_PCT: f64 = 10.0;
const SAT3_WRONG_PCT: f64 = 5.0;
const CHR_WRONG_PCT: f64 = 0.25;
const ISO_WRONG_PCT: f64 = 0.010;
const SPECKLE60_WRONG_PCT: f64 = 0.80;
const ALL_BLACK_PCT: f64 = 95.0;
const GREEN_VOID_BLK_PCT: f64 = 25.0;
const GREEN_VOID_RATIO: f64 = 1.45;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Config {
    enabled: bool,
    hold: usize,
}

fn parse_enabled(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    matches!(s, "1") || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
}

fn parse_hold(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(DEFAULT_HOLD, |n| n.clamp(1, 16))
}

fn parse_config(en: Option<&str>, hold: Option<&str>) -> Config {
    Config { enabled: parse_enabled(en), hold: parse_hold(hold) }
}

fn config() -> Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    *CFG.get_or_init(|| {
        parse_config(
            std::env::var("UCL_PICTURE_CHECK").ok().as_deref(),
            std::env::var("UCL_PICTURE_CHECK_HOLD").ok().as_deref(),
        )
    })
}

/// True only when `UCL_PICTURE_CHECK` is explicitly enabled.
#[inline]
pub(super) fn enabled() -> bool {
    config().enabled
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Metrics {
    letterbox: bool,
    zero_pct: f64,
    blk_pct: f64,
    mr: f64,
    mg: f64,
    mb: f64,
    sat1_pct: f64,
    sat3_pct: f64,
    chr_pct: f64,
    iso_pct: f64,
    speckle60_pct: f64,
}

fn box_zero_pct(
    width: usize,
    height: usize,
    row_stride: usize,
    bgr24_bottom_up: &[u8],
    y0: usize,
    y1: usize,
) -> f64 {
    let mut zero = 0u64;
    let mut total = 0u64;
    for y in (y0..y1).step_by(2) {
        let ry = height - 1 - y;
        let ro = ry * row_stride;
        for x in (0..width).step_by(2) {
            let p = ro + x * 3;
            if let Some(px) = bgr24_bottom_up.get(p..p + 3) {
                if px[0] == 0 && px[1] == 0 && px[2] == 0 {
                    zero += 1;
                }
                total += 1;
            }
        }
    }
    if total == 0 { 0.0 } else { zero as f64 * 100.0 / total as f64 }
}

fn measure_bgr24_bottom_up(
    width: usize,
    height: usize,
    row_stride: usize,
    bgr24_bottom_up: &[u8],
) -> Option<Metrics> {
    if width == 0 || height == 0 || row_stride < width.checked_mul(3)? {
        return None;
    }
    let need = row_stride.checked_mul(height)?;
    if bgr24_bottom_up.len() < need {
        return None;
    }
    let bar = (height / 10).min(28);
    let lb_top = box_zero_pct(width, height, row_stride, bgr24_bottom_up, 0, bar);
    let lb_bot = box_zero_pct(width, height, row_stride, bgr24_bottom_up, height - bar, height);
    let letterbox = lb_top > 99.0 && lb_bot > 99.0;
    let (mut y0, mut y1) = if letterbox { (bar + 2, height.saturating_sub(bar + 2)) } else { (0, height) };
    if y1 <= y0 {
        y0 = 0;
        y1 = height;
    }

    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
    let (mut zero, mut blk, mut sat1, mut sat3, mut chr_hi, mut iso, mut speckle60, mut total) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for y in (y0..y1).step_by(2) {
        let ry = height - 1 - y;
        let ro = ry * row_stride;
        let can_y = y >= 1 && y + 1 < height;
        let can_y2 = y >= y0 + 2 && y + 2 < y1;
        for x in (0..width).step_by(2) {
            let p = ro + x * 3;
            let b = bgr24_bottom_up[p];
            let g = bgr24_bottom_up[p + 1];
            let r = bgr24_bottom_up[p + 2];
            sr += r as u64;
            sg += g as u64;
            sb += b as u64;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            total += 1;
            if mx == 0 {
                zero += 1;
            }
            if mx <= 4 {
                blk += 1;
            }
            if mx >= 253 {
                sat1 += 1;
            }
            if mn >= 253 {
                sat3 += 1;
            }
            if mx >= 220 && (mx - mn) >= 160 {
                chr_hi += 1;
            }
            if mx >= 120 && can_y && x >= 1 && x + 1 < width {
                let dark = |idx: usize| {
                    bgr24_bottom_up[idx] <= 8
                        && bgr24_bottom_up[idx + 1] <= 8
                        && bgr24_bottom_up[idx + 2] <= 8
                };
                if dark(p - row_stride) && dark(p + row_stride) && dark(p - 3) && dark(p + 3) {
                    iso += 1;
                }
            }
            if can_y2 && x >= 2 && x + 2 < width {
                let n = [
                    p - 6,
                    p + 6,
                    p - 2 * row_stride,
                    p + 2 * row_stride,
                ];
                let (mut nr, mut ng, mut nb) = (0f64, 0f64, 0f64);
                let (mut darker, mut brighter) = (0u8, 0u8);
                let mx_i = mx as i32;
                for &idx in &n {
                    let nb_ = bgr24_bottom_up[idx];
                    let ng_ = bgr24_bottom_up[idx + 1];
                    let nr_ = bgr24_bottom_up[idx + 2];
                    nr += nr_ as f64;
                    ng += ng_ as f64;
                    nb += nb_ as f64;
                    let nmx = nr_.max(ng_).max(nb_) as i32;
                    if nmx + 20 < mx_i {
                        darker += 1;
                    } else if nmx > mx_i + 20 {
                        brighter += 1;
                    }
                }
                if darker >= 3 || brighter >= 3 {
                    let dev = (r as f64 - nr * 0.25)
                        .abs()
                        .max((g as f64 - ng * 0.25).abs())
                        .max((b as f64 - nb * 0.25).abs());
                    if dev >= 60.0 {
                        speckle60 += 1;
                    }
                }
            }
        }
    }
    if total == 0 {
        return None;
    }
    let tf = total as f64;
    Some(Metrics {
        letterbox,
        zero_pct: zero as f64 * 100.0 / tf,
        blk_pct: blk as f64 * 100.0 / tf,
        mr: sr as f64 / tf,
        mg: sg as f64 / tf,
        mb: sb as f64 / tf,
        sat1_pct: sat1 as f64 * 100.0 / tf,
        sat3_pct: sat3 as f64 * 100.0 / tf,
        chr_pct: chr_hi as f64 * 100.0 / tf,
        iso_pct: iso as f64 * 100.0 / tf,
        speckle60_pct: speckle60 as f64 * 100.0 / tf,
    })
}

fn classify(m: &Metrics) -> (&'static str, Vec<String>) {
    let mut reasons = Vec::new();
    if m.zero_pct >= ALL_BLACK_PCT || m.blk_pct >= ALL_BLACK_PCT {
        reasons.push("all_black".into());
    }
    if m.sat1_pct >= SAT1_WRONG_PCT {
        reasons.push(format!("sat1={:.1}%", m.sat1_pct));
    }
    if m.sat3_pct >= SAT3_WRONG_PCT {
        reasons.push(format!("sat3={:.1}%", m.sat3_pct));
    }
    if m.chr_pct >= CHR_WRONG_PCT {
        reasons.push(format!("chr={:.2}%", m.chr_pct));
    }
    if m.iso_pct >= ISO_WRONG_PCT {
        reasons.push(format!("iso={:.3}%", m.iso_pct));
    }
    if m.speckle60_pct >= SPECKLE60_WRONG_PCT {
        reasons.push(format!("speckle60={:.2}%", m.speckle60_pct));
    }
    if m.blk_pct >= GREEN_VOID_BLK_PCT
        && m.mg >= 10.0
        && m.mg >= m.mr * GREEN_VOID_RATIO
        && m.mg >= m.mb * GREEN_VOID_RATIO
    {
        reasons.push(format!("green_void(G/R={:.2})", m.mg / m.mr.max(0.1)));
    }
    (if reasons.is_empty() { "none-found" } else { "wrong" }, reasons)
}

#[derive(Default)]
struct State {
    loading_streak: usize,
    world_frame: Option<u64>,
    first_wrong: Option<u64>,
    first_wrong_reasons: Vec<String>,
    none_found_world: usize,
    wrong_world: usize,
    verdict: Option<&'static str>,
}

struct StepOutput {
    phase: &'static str,
    cls: &'static str,
    reasons: Vec<String>,
    new_verdict: Option<(&'static str, Option<u64>, Option<u64>, usize, usize, Vec<String>)>,
}

impl State {
    #[cfg(test)]
    fn final_verdict(&self) -> &'static str {
        self.verdict.unwrap_or("undecided")
    }

    fn step(&mut self, frame: u64, m: &Metrics, hold: usize) -> StepOutput {
        if self.world_frame.is_none() {
            let full_bright = !m.letterbox && m.zero_pct < 1.0 && m.blk_pct < 1.0;
            if full_bright {
                self.loading_streak += 1;
                return StepOutput { phase: "pre", cls: "pre", reasons: Vec::new(), new_verdict: None };
            }
            if self.loading_streak >= LOADING_STREAK_MIN
                && (m.letterbox || m.zero_pct >= WORLD_ENTRY_ZERO_PCT || m.blk_pct >= WORLD_ENTRY_BLK_PCT)
            {
                self.world_frame = Some(frame);
            } else {
                self.loading_streak = 0;
                return StepOutput { phase: "pre", cls: "pre", reasons: Vec::new(), new_verdict: None };
            }
        }

        let is_cut = m.zero_pct >= ALL_BLACK_PCT || m.blk_pct >= ALL_BLACK_PCT;
        let (cls, reasons) = classify(m);
        if is_cut && self.none_found_world == 0 && self.wrong_world == 0 {
            return StepOutput { phase: "cut", cls: "cut", reasons, new_verdict: None };
        }
        if cls == "none-found" {
            self.none_found_world += 1;
        } else {
            self.wrong_world += 1;
            if self.first_wrong.is_none() {
                self.first_wrong = Some(frame);
                self.first_wrong_reasons = reasons.clone();
            }
        }
        let mut new_verdict = None;
        if self.verdict.is_none() {
            if self.wrong_world >= hold {
                self.verdict = Some("wrong");
                new_verdict = Some((
                    "wrong",
                    self.world_frame,
                    self.first_wrong,
                    self.none_found_world,
                    self.wrong_world,
                    self.first_wrong_reasons.clone(),
                ));
            } else if self.wrong_world == 0 && self.none_found_world >= hold {
                self.verdict = Some("none-found");
                new_verdict = Some((
                    "none-found",
                    self.world_frame,
                    None,
                    self.none_found_world,
                    self.wrong_world,
                    Vec::new(),
                ));
            }
        }
        StepOutput { phase: "world", cls, reasons, new_verdict }
    }
}

static STATE: Mutex<State> = Mutex::new(State {
    loading_streak: 0,
    world_frame: None,
    first_wrong: None,
    first_wrong_reasons: Vec::new(),
    none_found_world: 0,
    wrong_world: 0,
    verdict: None,
});

/// Inspect the 24-bit bottom-up BGR pixel buffer already built by `present.rs::write_frame`.
pub(super) fn observe_bmp_bgr24(
    frame: u64,
    width: usize,
    height: usize,
    row_stride: usize,
    bgr24_bottom_up: &[u8],
) {
    let cfg = config();
    if !cfg.enabled {
        return;
    }
    let Some(m) = measure_bgr24_bottom_up(width, height, row_stride, bgr24_bottom_up) else {
        return;
    };
    let out = STATE.lock().unwrap().step(frame, &m, cfg.hold);
    let r_str = if out.reasons.is_empty() { "-".to_string() } else { out.reasons.join(",") };
    let (srv_wait, srv_oldest_ms, since_drain_s) = super::vram::deferred_srv_rewrite_picture_stats();
    let since_s = since_drain_s.map_or_else(|| "never".to_string(), |s| format!("{s:.1}s"));
    crate::xlog_info!(
        "D3D12.X: PICTURE-CHECK frame={frame} phase={} cls={} lb={} zero={:.1}% blk={:.1}% rgb=({:.1},{:.1},{:.1}) sat1={:.1}% sat3={:.1}% chr={:.2}% iso={:.3}% speckle60={:.2}% reasons=[{r_str}] srv_wait={srv_wait} oldest={srv_oldest_ms}ms since_drain={since_s}",
        out.phase,
        out.cls,
        u8::from(m.letterbox),
        m.zero_pct,
        m.blk_pct,
        m.mr,
        m.mg,
        m.mb,
        m.sat1_pct,
        m.sat3_pct,
        m.chr_pct,
        m.iso_pct,
        m.speckle60_pct,
    );
    if let Some((verdict, wf, fb, rw, ww, vr)) = out.new_verdict {
        let vr_str = if vr.is_empty() { "-".to_string() } else { vr.join(",") };
        let wf_s = wf.map_or_else(|| "none".into(), |v| v.to_string());
        let fb_s = fb.map_or_else(|| "none".into(), |v| v.to_string());
        crate::xlog_info!(
            "D3D12.X: PICTURE-CHECK VERDICT={verdict} frame={frame} world_frame={wf_s} first_wrong={fb_s} none_found={rw} wrong={ww} reasons=[{vr_str}]"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bgr_image(w: usize, h: usize, fill_rgb: [u8; 3], letterbox_bar: usize) -> (usize, Vec<u8>) {
        let stride = (w * 3).div_ceil(4) * 4;
        let mut buf = vec![0u8; stride * h];
        for y in 0..h {
            let in_bar = y < letterbox_bar || y >= h - letterbox_bar;
            let rgb = if in_bar { [0, 0, 0] } else { fill_rgb };
            let ry = h - 1 - y;
            for x in 0..w {
                let p = ry * stride + x * 3;
                buf[p] = rgb[2];
                buf[p + 1] = rgb[1];
                buf[p + 2] = rgb[0];
            }
        }
        (stride, buf)
    }

    fn set_px_rgb(buf: &mut [u8], w: usize, h: usize, stride: usize, x: usize, y: usize, rgb: [u8; 3]) {
        assert!(x < w && y < h);
        let p = (h - 1 - y) * stride + x * 3;
        buf[p] = rgb[2];
        buf[p + 1] = rgb[1];
        buf[p + 2] = rgb[0];
    }

    #[test]
    fn config_defaults_off_and_clamps_hold() {
        assert_eq!(parse_config(None, None), Config { enabled: false, hold: DEFAULT_HOLD });
        assert_eq!(parse_config(Some("0"), Some("5")), Config { enabled: false, hold: 5 });
        assert_eq!(parse_config(Some("off"), None), Config { enabled: false, hold: DEFAULT_HOLD });
        assert_eq!(parse_config(Some("1"), Some("0")), Config { enabled: true, hold: 1 });
        assert_eq!(parse_config(Some("on"), Some("99")), Config { enabled: true, hold: 16 });
        assert_eq!(parse_config(Some("true"), Some("4")), Config { enabled: true, hold: 4 });
    }

    #[test]
    fn letterbox_crop_and_clean_verdict_lock() {
        let (w, h) = (128, 128);
        let (s_load, load_buf) = make_bgr_image(w, h, [110, 90, 100], 0);
        let m_load = measure_bgr24_bottom_up(w, h, s_load, &load_buf).unwrap();
        assert!(!m_load.letterbox);
        assert_eq!(m_load.zero_pct, 0.0);

        let (s_world, world_buf) = make_bgr_image(w, h, [60, 62, 58], 12);
        let m_world = measure_bgr24_bottom_up(w, h, s_world, &world_buf).unwrap();
        assert!(m_world.letterbox);
        assert_eq!(m_world.zero_pct, 0.0);

        let (s_cut, cut_buf) = make_bgr_image(w, h, [0, 0, 0], 0);
        let m_cut = measure_bgr24_bottom_up(w, h, s_cut, &cut_buf).unwrap();

        let mut st = State::default();
        for f in 1..=6 {
            let out = st.step(f, &m_load, 3);
            assert_eq!(out.phase, "pre");
            assert!(out.new_verdict.is_none());
        }
        let cut = st.step(7, &m_cut, 3);
        assert_eq!(cut.phase, "cut");
        assert!(cut.new_verdict.is_none());

        assert!(st.step(8, &m_world, 3).new_verdict.is_none());
        assert_eq!(st.final_verdict(), "undecided");
        assert!(st.step(9, &m_world, 3).new_verdict.is_none());
        let lock = st.step(10, &m_world, 3);
        let v = lock.new_verdict.expect("verdict should lock at 3rd none-found frame");
        assert_eq!(v.0, "none-found");
        assert_eq!(v.1, Some(7));
        assert_eq!(v.3, 3);
        assert_eq!(v.4, 0);
        // Emitted only once.
        assert!(st.step(11, &m_world, 3).new_verdict.is_none());
        assert_eq!(st.final_verdict(), "none-found");
    }

    #[test]
    fn wrong_signatures_and_hold_verdict() {
        let (w, h) = (128, 128);
        let (s, load_buf) = make_bgr_image(w, h, [120, 100, 110], 0);
        let m_load = measure_bgr24_bottom_up(w, h, s, &load_buf).unwrap();

        // Blown-out saturation
        let (_, sat_buf) = make_bgr_image(w, h, [255, 255, 255], 16);
        let m_sat = measure_bgr24_bottom_up(w, h, s, &sat_buf).unwrap();
        assert_eq!(classify(&m_sat).0, "wrong");

        // Extreme chroma
        let (_, chr_buf) = make_bgr_image(w, h, [240, 20, 20], 16);
        let m_chr = measure_bgr24_bottom_up(w, h, s, &chr_buf).unwrap();
        assert_eq!(classify(&m_chr).0, "wrong");

        // Isolated bright speckles on black
        let (_, mut iso_buf) = make_bgr_image(w, h, [0, 0, 0], 0);
        for y in (4..h - 4).step_by(8) {
            for x in (4..w - 4).step_by(8) {
                set_px_rgb(&mut iso_buf, w, h, s, x, y, [0, 255, 0]);
            }
        }
        let m_iso = measure_bgr24_bottom_up(w, h, s, &iso_buf).unwrap();
        assert!(m_iso.iso_pct >= ISO_WRONG_PCT, "iso_pct={}", m_iso.iso_pct);
        assert_eq!(classify(&m_iso).0, "wrong");

        // Green-dominated dark void
        let (_, mut gv_buf) = make_bgr_image(w, h, [0, 0, 0], 0);
        for y in 0..h / 2 {
            for x in 0..w {
                set_px_rgb(&mut gv_buf, w, h, s, x, y, [16, 40, 12]);
            }
        }
        let m_gv = measure_bgr24_bottom_up(w, h, s, &gv_buf).unwrap();
        let (cls_gv, rs_gv) = classify(&m_gv);
        assert_eq!(cls_gv, "wrong");
        assert!(rs_gv.iter().any(|r| r.starts_with("green_void")), "{rs_gv:?}");

        let mut st = State::default();
        for f in 1..=6 {
            st.step(f, &m_load, 3);
        }
        assert!(st.step(7, &m_sat, 3).new_verdict.is_none());
        assert!(st.step(8, &m_chr, 3).new_verdict.is_none());
        let lock = st.step(9, &m_gv, 3);
        let v = lock.new_verdict.expect("wrong verdict should lock at 3rd wrong frame");
        assert_eq!(v.0, "wrong");
        assert_eq!(v.2, Some(7));
        assert_eq!(v.4, 3);

        // Mixed frames before hold locks stay undecided.
        let (_, clean_buf) = make_bgr_image(w, h, [60, 62, 58], 12);
        let m_clean = measure_bgr24_bottom_up(w, h, s, &clean_buf).unwrap();
        let mut mixed = State::default();
        for f in 1..=6 {
            mixed.step(f, &m_load, 3);
        }
        assert!(mixed.step(7, &m_clean, 3).new_verdict.is_none());
        assert!(mixed.step(8, &m_sat, 3).new_verdict.is_none());
        assert!(mixed.step(9, &m_clean, 3).new_verdict.is_none());
        assert_eq!(mixed.final_verdict(), "undecided");
    }

    fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
        let (ai, bi, ci) = (a as i32, b as i32, c as i32);
        let p = ai + bi - ci;
        let pa = (p - ai).abs();
        let pb = (p - bi).abs();
        let pc = (p - ci).abs();
        if pa <= pb && pa <= pc {
            a
        } else if pb <= pc {
            b
        } else {
            c
        }
    }

    fn load_png_rgb(path: &std::path::Path) -> Option<(usize, usize, usize, Vec<u8>)> {
        let data = std::fs::read(path).ok()?;
        if data.len() < 8 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
            return None;
        }
        let mut pos = 8usize;
        let (mut w, mut h, mut bpp) = (0usize, 0usize, 0usize);
        let mut idat = Vec::new();
        while pos + 12 <= data.len() {
            let len = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
            let ty = &data[pos + 4..pos + 8];
            let end = pos + 8 + len;
            if end + 4 > data.len() {
                return None;
            }
            let chunk = &data[pos + 8..end];
            match ty {
                b"IHDR" if chunk.len() >= 13 => {
                    w = u32::from_be_bytes(chunk[0..4].try_into().ok()?) as usize;
                    h = u32::from_be_bytes(chunk[4..8].try_into().ok()?) as usize;
                    let bit_depth = chunk[8];
                    let color_type = chunk[9];
                    let interlace = chunk[12];
                    if bit_depth != 8 || interlace != 0 {
                        return None;
                    }
                    bpp = match color_type {
                        2 => 3,
                        6 => 4,
                        _ => return None,
                    };
                }
                b"IDAT" => idat.extend_from_slice(chunk),
                b"IEND" => break,
                _ => {}
            }
            pos = end + 4;
        }
        if w == 0 || h == 0 || bpp == 0 {
            return None;
        }
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&idat).ok()?;
        let row_bytes = w.checked_mul(bpp)?;
        if raw.len() < h.checked_mul(row_bytes + 1)? {
            return None;
        }
        let mut recon = vec![0u8; h * row_bytes];
        for y in 0..h {
            let ft = raw[y * (row_bytes + 1)];
            let src = &raw[y * (row_bytes + 1) + 1..y * (row_bytes + 1) + 1 + row_bytes];
            let dst_off = y * row_bytes;
            let prev_off = dst_off.saturating_sub(row_bytes);
            for i in 0..row_bytes {
                let x = src[i];
                let a = if i >= bpp { recon[dst_off + i - bpp] } else { 0 };
                let b = if y > 0 { recon[prev_off + i] } else { 0 };
                let c = if y > 0 && i >= bpp { recon[prev_off + i - bpp] } else { 0 };
                recon[dst_off + i] = match ft {
                    0 => x,
                    1 => x.wrapping_add(a),
                    2 => x.wrapping_add(b),
                    3 => x.wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                    4 => x.wrapping_add(paeth_predictor(a, b, c)),
                    _ => return None,
                };
            }
        }
        Some((w, h, bpp, recon))
    }

    #[test]
    fn pc_world_frames_classify_none_found_when_present() {
        let Some(path) = std::env::var_os("UCL_TEST_PC_INTRO_SHEET").map(std::path::PathBuf::from) else {
            return;
        };
        if !path.is_file() {
            return;
        }
        let (w, h, bpp, rgb) = load_png_rgb(&path).expect("decode local PC intro sheet PNG");
        let cw = w / 4;
        let ch = h / 5;
        let row_bytes = w * bpp;
        // Clean 3D world tiles on the 4x5 contact sheet (skipping fades/black cuts/bright flash).
        for (row, col) in [(0usize, 3usize), (2, 0), (2, 1), (3, 1), (3, 2), (4, 1)] {
            let x0 = col * cw + 2;
            let x1 = (col + 1) * cw - 2;
            let y0 = row * ch + 18;
            let y1 = (row + 1) * ch - 2;
            let tw = x1 - x0;
            let th = y1 - y0;
            let stride = (tw * 3).div_ceil(4) * 4;
            let mut bgr = vec![0u8; stride * th];
            for yy in 0..th {
                let src_row = (y0 + yy) * row_bytes;
                let dst_row = (th - 1 - yy) * stride;
                for xx in 0..tw {
                    let s = src_row + (x0 + xx) * bpp;
                    let t = dst_row + xx * 3;
                    bgr[t] = rgb[s + 2];
                    bgr[t + 1] = rgb[s + 1];
                    bgr[t + 2] = rgb[s];
                }
            }
            let m = measure_bgr24_bottom_up(tw, th, stride, &bgr).expect("tile metrics");
            let (cls, reasons) = classify(&m);
            assert_eq!(cls, "none-found", "PC tile ({row},{col}) classified {cls}: {reasons:?} {m:?}");
            assert!(
                m.speckle60_pct < SPECKLE60_WRONG_PCT,
                "PC tile ({row},{col}) speckle60={}",
                m.speckle60_pct
            );
        }
    }

    fn load_bmp_24(path: &std::path::Path) -> Option<(usize, usize, usize, Vec<u8>)> {
        let data = std::fs::read(path).ok()?;
        if data.len() < 54 || &data[0..2] != b"BM" {
            return None;
        }
        let off = u32::from_le_bytes(data[10..14].try_into().ok()?) as usize;
        let w = i32::from_le_bytes(data[18..22].try_into().ok()?) as usize;
        let h_signed = i32::from_le_bytes(data[22..26].try_into().ok()?);
        let bpp = u16::from_le_bytes(data[28..30].try_into().ok()?);
        if bpp != 24 || h_signed <= 0 || w == 0 {
            return None;
        }
        let h = h_signed as usize;
        let stride = (w * 3).div_ceil(4) * 4;
        if data.len() < off.checked_add(stride.checked_mul(h)?)? {
            return None;
        }
        Some((w, h, stride, data[off..].to_vec()))
    }

    #[test]
    fn trap3_wrong_frames_classify_wrong_when_present() {
        let Some(base) = std::env::var_os("UCL_TEST_TRAP3_FRAMES_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        if !base.is_dir() {
            return;
        }
        for name in ["frame_3485.bmp", "frame_3497.bmp", "frame_3507.bmp"] {
            let path = base.join(name);
            let Some((w, h, stride, buf)) = load_bmp_24(&path) else {
                panic!("failed to load local BMP {}", path.display());
            };
            let m = measure_bgr24_bottom_up(w, h, stride, &buf).expect("metrics");
            let (cls, reasons) = classify(&m);
            println!(
                "picture_check {name}: cls={cls} blk={:.1}% iso={:.3}% speckle60={:.2}% reasons={reasons:?}",
                m.blk_pct, m.iso_pct, m.speckle60_pct
            );
            assert_eq!(cls, "wrong", "{name} should classify wrong, got {m:?}");
        }
        let clean = base.join("frame_240.bmp");
        if let Some((w, h, stride, buf)) = load_bmp_24(&clean) {
            let m = measure_bgr24_bottom_up(w, h, stride, &buf).expect("clean metrics");
            assert!(m.speckle60_pct < SPECKLE60_WRONG_PCT, "clean frame speckle60={}", m.speckle60_pct);
        }
    }
}
