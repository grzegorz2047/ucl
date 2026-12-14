//! A map by the address of an object, in parts with a lock each.
//!
//! A title records its command lists on many threads at once, and each recorded call looks up what
//! UCL keeps of the list and of its pipeline. One lock for a whole map has those threads wait for
//! each other: with 8 of them recording, a dispatch took 5.7 µs instead of 0.6 µs.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Mutex, MutexGuard};

const SHARDS: usize = 64;

/// Addresses are spread by `spread` already.
#[derive(Default)]
pub(super) struct Spread(u64);

impl Hasher for Spread {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = spread((self.0 ^ b as u64) as usize);
        }
    }
    fn write_usize(&mut self, i: usize) {
        self.0 = spread(i);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Which of `n` parts an address is in.
pub(super) fn part(address: usize, n: usize) -> usize {
    (spread(address) >> 40) as usize % n
}

fn spread(address: usize) -> u64 {
    let x = (address as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ (x >> 29)
}

type Map<V> = HashMap<usize, V, BuildHasherDefault<Spread>>;

/// (a cache line each: threads at different objects do not write the same one)
#[repr(align(64))]
struct Shard<V>(Mutex<Option<Map<V>>>);

pub(super) struct Sharded<V>([Shard<V>; SHARDS]);

impl<V> Sharded<V> {
    pub const fn new() -> Self {
        Sharded([const { Shard(Mutex::new(None)) }; SHARDS])
    }

    fn shard(&self, key: usize) -> MutexGuard<'_, Option<Map<V>>> {
        self.0[part(key, SHARDS)].0.lock().unwrap()
    }

    pub fn insert(&self, key: usize, value: V) -> Option<V> {
        self.shard(key).get_or_insert_with(Default::default).insert(key, value)
    }

    /// Insert `(key, value)` only if `pred(existing)` returns `true` while holding `key`'s shard
    /// lock. Returns `true` if inserted, `false` if aborted.
    pub fn insert_if(&self, key: usize, value: V, pred: impl FnOnce(Option<&V>) -> bool) -> bool {
        let mut guard = self.shard(key);
        let existing = guard.as_ref().and_then(|m| m.get(&key));
        if !pred(existing) {
            return false;
        }
        guard.get_or_insert_with(Default::default).insert(key, value);
        true
    }

    /// Insert `(key, value)` and invoke `on_locked` while still holding `key`'s shard lock.
    pub fn insert_and(&self, key: usize, value: V, on_locked: impl FnOnce(Option<V>)) {
        let mut guard = self.shard(key);
        let prev = guard.get_or_insert_with(Default::default).insert(key, value);
        on_locked(prev);
    }

    pub fn remove(&self, key: usize) -> Option<V> {
        self.shard(key).as_mut()?.remove(&key)
    }

    /// Remove `key` (if present) and invoke `on_locked` while still holding `key`'s shard lock.
    pub fn remove_and(&self, key: usize, on_locked: impl FnOnce(Option<V>)) {
        let mut guard = self.shard(key);
        let removed = guard.as_mut().and_then(|m| m.remove(&key));
        on_locked(removed);
    }

    /// Remove `key` iff `pred(&existing)` returns `true`, and always invoke `on_locked` while still
    /// holding `key`'s shard lock.
    pub fn remove_if_and(&self, key: usize, pred: impl FnOnce(&V) -> bool, on_locked: impl FnOnce(bool)) {
        let mut guard = self.shard(key);
        let mut removed = false;
        if let Some(map) = guard.as_mut() {
            if map.get(&key).is_some_and(pred) {
                map.remove(&key);
                removed = true;
            }
        }
        on_locked(removed);
    }

    pub fn contains(&self, key: usize) -> bool {
        self.shard(key).as_ref().is_some_and(|m| m.contains_key(&key))
    }

    pub fn get(&self, key: usize) -> Option<V>
    where
        V: Clone,
    {
        self.shard(key).as_ref()?.get(&key).cloned()
    }

    /// Read `key`'s value while holding only its shard lock (`None` if absent).
    pub fn read<R>(&self, key: usize, f: impl FnOnce(&V) -> R) -> Option<R> {
        self.shard(key).as_ref()?.get(&key).map(f)
    }

    /// Read `key`'s presence/value while holding only its shard lock (`None` passed on miss).
    pub fn read_opt<R>(&self, key: usize, f: impl FnOnce(Option<&V>) -> R) -> R {
        let guard = self.shard(key);
        f(guard.as_ref().and_then(|m| m.get(&key)))
    }

    /// Non-blocking read of `key` (`None` on shard contention, `Some(None)` if absent).
    pub fn try_read<R>(&self, key: usize, f: impl FnOnce(&V) -> R) -> Option<Option<R>> {
        let guard = self.0[part(key, SHARDS)].0.try_lock().ok()?;
        Some(guard.as_ref().and_then(|m| m.get(&key).map(f)))
    }

    /// Mutate `key`'s value in place if present; removes `key` when `f` returns `true`.
    pub fn modify_if_present(&self, key: usize, f: impl FnOnce(&mut V) -> bool) -> bool {
        let mut guard = self.shard(key);
        let Some(map) = guard.as_mut() else {
            return false;
        };
        let Some(val) = map.get_mut(&key) else {
            return false;
        };
        if f(val) {
            map.remove(&key);
        }
        true
    }

    /// Mutate `key`'s value in place if present and return `R`; removes `key` when `f` returns `(_, true)`.
    pub fn update_if_present<R>(&self, key: usize, f: impl FnOnce(&mut V) -> (R, bool)) -> Option<R> {
        let mut guard = self.shard(key);
        let map = guard.as_mut()?;
        let val = map.get_mut(&key)?;
        let (out, remove) = f(val);
        if remove {
            map.remove(&key);
        }
        Some(out)
    }

    /// `f` with the value of `key` (made when there is none), with its part's lock held: `f` looks
    /// up nothing else here.
    pub fn with<R>(&self, key: usize, f: impl FnOnce(&mut V) -> R) -> R
    where
        V: Default,
    {
        f(self.shard(key).get_or_insert_with(Default::default).entry(key).or_default())
    }

    /// Every value, one part after another.
    pub fn for_each(&self, mut f: impl FnMut(usize, &V)) {
        for s in &self.0 {
            if let Some(m) = s.0.lock().unwrap().as_ref() {
                m.iter().for_each(|(&k, v)| f(k, v));
            }
        }
    }

    /// Retain only entries matching `keep` across every shard (tests only).
    #[cfg(test)]
    pub fn retain(&self, mut keep: impl FnMut(usize, &mut V) -> bool) {
        for s in &self.0 {
            if let Some(m) = s.0.lock().unwrap().as_mut() {
                m.retain(|&k, v| keep(k, v));
            }
        }
    }
}

#[cfg(test)]
mod tests;
