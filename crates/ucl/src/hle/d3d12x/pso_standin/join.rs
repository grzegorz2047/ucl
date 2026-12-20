//! Optional coalescing for simultaneous misses on exactly the same stand-in.
//! Never join the real pipeline or share the title's shell. No driver, COM,
//! logging or late-release calls under the in-progress table lock.
use super::{Key, Shared};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, ThreadId};
use std::time::Duration;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_SHARED_STANDIN_JOIN").as_deref() == Ok("1"))
}

// A driver callback or another worker might need a lock held by this caller.
// Never wait for our own call. After a short timeout restore the ordinary
// make-and-recheck race, including its loser release and HRESULT semantics.
pub(super) const LIMIT: Duration = Duration::from_millis(2);
static ACTIVE: Mutex<Option<HashMap<Key, Arc<Flight>>>> = Mutex::new(None);

enum State {
    Building,
    Completed(Arc<Shared>),
    Failed,
}

struct Flight {
    owner: ThreadId,
    done: Mutex<State>,
    changed: Condvar,
}

pub(super) struct Ticket {
    key: Key,
    flight: Arc<Flight>,
}

impl Ticket {
    // The short-lived pin covers a waiter even if the original shell dies
    // before that waiter next runs. No strong ref is kept in the normal cache.
    pub(super) fn publish(self, pipeline: &Arc<Shared>) {
        *self.flight.done.lock().unwrap() = State::Completed(Arc::clone(pipeline));
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        // Also runs when the maker fails or unwinds. Other callers must
        // still be free to create independently in those cases.
        if let Some(active) = ACTIVE.lock().unwrap().as_mut() {
            active.remove(&self.key);
        }
        let mut done = self.flight.done.lock().unwrap();
        if matches!(*done, State::Building) {
            *done = State::Failed;
        }
        drop(done);
        self.flight.changed.notify_all();
    }
}

pub(super) enum Claim {
    Owner(Ticket),
    Joined(Arc<Shared>),
    Independent,
}

pub(super) fn claim(key: &Key, limit: Duration) -> Claim {
    let owner = thread::current().id();
    let flight = {
        let mut guard = ACTIVE.lock().unwrap();
        let active = guard.get_or_insert_with(HashMap::new);
        match active.get(key) {
            Some(f) if f.owner == owner => return Claim::Independent,
            Some(f) => Arc::clone(f),
            None => {
                let flight = Arc::new(Flight {
                    owner,
                    done: Mutex::new(State::Building),
                    changed: Condvar::new(),
                });
                active.insert(key.clone(), Arc::clone(&flight));
                return Claim::Owner(Ticket { key: key.clone(), flight });
            }
        }
    };
    let done = flight.done.lock().unwrap();
    let (result, _) = flight.changed.wait_timeout_while(done, limit, |p| matches!(p, State::Building)).unwrap();
    match &*result {
        State::Completed(p) => Claim::Joined(Arc::clone(p)),
        _ => Claim::Independent,
    }
}

pub(super) fn probe(key: &Key, limit: Duration) -> (Option<Arc<Shared>>, Option<Ticket>) {
    let ticket = match claim(key, limit) {
        Claim::Owner(t) => Some(t),
        Claim::Joined(p) => return (Some(p), None),
        Claim::Independent => None,
    };
    // A previous owner may have published after the first lookup but
    // before this claim. A timed-out competitor may also have won.
    let found = super::SHARED.lock().unwrap().as_ref().and_then(|m| m.get(key)).and_then(std::sync::Weak::upgrade);
    (found, ticket)
}

#[cfg(test)]
pub(super) fn users(key: &Key) -> usize {
    ACTIVE.lock().unwrap().as_ref().and_then(|a| a.get(key)).map_or(0, Arc::strong_count)
}
