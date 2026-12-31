//! What the phone's camera sees, for the colour camera of an Xbox 360 title (Kinect Sports shows it in its
//! replays). In memory only, and only while a title asks for it.
//!
//! The format of the picture and the order they are given in are ported from `TrinityX360` v1.0.10, fixes 119
//! and 214, `include/xbox360ps5/camera_picture.hpp` (MIT, <https://github.com/grzegorz2047/TrinityX360>).

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// `XPJ1`, the width and the height as `u16`, the number and the size of the JPEG as `u32`, then the JPEG.
const HEADER: usize = 16;
/// `UCL_PICTURE_MAX` of `cores/ucl_core.h`.
pub const MAX_JPEG: usize = 64 * 1024;
pub const MAX_BODY: usize = HEADER + MAX_JPEG;

/// A title asks with each picture of its own, 30 a second.
const WANTED_FOR: Duration = Duration::from_secs(2);
/// A lower number after this long is a page that was opened again. Before, it was overtaken on its way.
const NEW_PAGE_AFTER: Duration = Duration::from_secs(1);
const MOST_UNREAD: usize = 3;
/// Pictures come in bursts. One that is this much older than the newest is skipped, or the title would
/// stay behind for good.
const BACKLOG: Duration = Duration::from_millis(50);

/// The number and the JPEG of a picture.
fn parse(body: &[u8]) -> Option<(u32, &[u8])> {
    let (header, jpeg) = body.split_at_checked(HEADER)?;
    let word = |at: usize| u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]]);
    let (width, height) = (word(4) & 0xFFFF, word(4) >> 16);
    let fits = (16..=320).contains(&width) && (16..=240).contains(&height) && jpeg.len() <= MAX_JPEG;
    (header.starts_with(b"XPJ1") && fits && word(12) as usize == jpeg.len() && jpeg.starts_with(&[0xFF, 0xD8]))
        .then(|| (word(8), jpeg))
}

#[derive(Default)]
pub struct Pictures {
    unread: VecDeque<(Instant, Vec<u8>)>,
    asked: Option<Instant>,
    last: Option<(u32, Instant)>,
}

impl Pictures {
    /// Whether a title asks for them.
    pub fn wanted(&self, now: Instant) -> bool {
        self.asked.is_some_and(|at| now.duration_since(at) < WANTED_FOR)
    }

    /// Takes what the phone sent. `false`: that was no picture, or none is wanted.
    pub fn add(&mut self, body: &[u8], now: Instant) -> bool {
        if !self.wanted(now) {
            self.unread.clear();
            return false;
        }
        let Some((number, jpeg)) = parse(body) else { return false };
        if self.last.is_some_and(|(last, at)| number <= last && now.duration_since(at) < NEW_PAGE_AFTER) {
            return true;
        }
        self.last = Some((number, now));
        self.unread.push_back((now, jpeg.to_vec()));
        if self.unread.len() > MOST_UNREAD {
            self.unread.pop_front();
        }
        true
    }

    /// The JPEG to show next, if one came since the last.
    pub fn next(&mut self, now: Instant) -> Option<Vec<u8>> {
        if !self.wanted(now) {
            self.unread.clear(); // left from the last title or before a pause
        }
        self.asked = Some(now);
        while self.unread.len() > 1 && self.unread[self.unread.len() - 1].0 - self.unread[0].0 >= BACKLOG {
            self.unread.pop_front();
        }
        self.unread.pop_front().map(|(_, jpeg)| jpeg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(number: u32) -> Vec<u8> {
        let jpeg = [0xFF, 0xD8, number as u8];
        let mut body = b"XPJ1\xA0\x00\x78\x00".to_vec(); // 160x120
        body.extend(number.to_le_bytes());
        body.extend((jpeg.len() as u32).to_le_bytes());
        body.extend(jpeg);
        body
    }

    #[test]
    fn only_a_whole_picture_of_a_small_size_is_one() {
        assert_eq!(parse(&picture(7)), Some((7, &[0xFF, 0xD8, 7][..])));
        for (at, value) in [(0, b'Y'), (4, 8), (5, 9), (6, 0), (7, 1), (12, 4), (16, 0)] {
            let mut body = picture(7);
            body[at] = value;
            assert_eq!(parse(&body), None, "byte {at}");
        }
        assert_eq!(parse(&picture(7)[..18]), None);
        assert_eq!(parse(b"XPJ1"), None);
    }

    #[test]
    fn pictures_are_taken_only_while_a_title_asks() {
        let start = Instant::now();
        let mut pictures = Pictures::default();
        assert!(!pictures.wanted(start) && !pictures.add(&picture(1), start));
        assert_eq!(pictures.next(start), None);
        assert!(pictures.add(&picture(2), start));
        let later = start + WANTED_FOR;
        assert!(!pictures.wanted(later) && !pictures.add(&picture(3), later));
        assert_eq!(pictures.next(later), None);
    }

    #[test]
    fn a_burst_is_shown_in_order_and_a_backlog_is_skipped() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let shown = |jpeg: Option<Vec<u8>>| jpeg.map(|j| j[2]);
        let mut pictures = Pictures::default();
        pictures.next(start);
        for (number, ms) in [(1, 0), (3, 2), (2, 3), (4, 4)] {
            assert!(pictures.add(&picture(number), at(ms))); // 2 was overtaken
        }
        assert_eq!([(); 4].map(|()| shown(pictures.next(at(5)))), [Some(1), Some(3), Some(4), None]);
        for (number, ms) in [(5, 100), (6, 120), (7, 160), (8, 165)] {
            assert!(pictures.add(&picture(number), at(ms)));
        }
        assert_eq!([(); 3].map(|()| shown(pictures.next(at(166)))), [Some(6), Some(7), Some(8)]);
        for (number, ms) in [(9, 200), (10, 260)] {
            assert!(pictures.add(&picture(number), at(ms)));
        }
        assert_eq!([(); 2].map(|()| shown(pictures.next(at(261)))), [Some(10), None]);
        // a page that was opened again counts from 1
        assert!(pictures.add(&picture(1), at(1300)));
        assert_eq!(shown(pictures.next(at(1301))), Some(1));
    }
}
