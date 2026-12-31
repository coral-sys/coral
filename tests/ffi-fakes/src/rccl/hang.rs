//! **A GPU that stands still, and how the collective library lets go of it.** A test plants the
//! first with [`hang_next`] and says with [`set_aborts`] how an abort behaves; [`gone_at_work`]
//! names memory and graphs that went too early.
//!
//! What stands behind an aborted collective then runs, and its event says success: the words are
//! wrong, and nothing at the vendor's side says so.
use super::{issuer, missing, Comm, Need, MADE};
use std::collections::BTreeMap;
use std::ffi::c_int;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The device memory that was freed, and the graphs that were destroyed, while their GPU was at
/// work.
static GONE_AT_WORK: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static ABORTS: Mutex<Aborts> = Mutex::new(Aborts::AtOnce);

/// How `ncclCommAbort` behaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aborts {
    /// It comes back at once, and what waited for the communicator's collectives ends at once.
    AtOnce,
    /// As NCCL 2.30.7 was measured on H100s, all ranks being threads of one process. What waited
    /// ends this long after the call. The call comes back at once while another rank still holds
    /// the communicator. The last rank's comes back once no captured graph has a collective of it
    /// any more and, for each stream that carried one and hung, some rank began to abort each other
    /// communicator on it.
    Nccl(Duration),
}

/// **Set how every later abort behaves.**
pub fn set_aborts(how: Aborts) {
    if let Ok(mut a) = ABORTS.lock() {
        *a = how;
    }
}

/// **The GPU of rank `rank` stands still from its next collective on**, in that collective's group:
/// the call is recorded and gives success, but its half is never done, so no rank's collective
/// completes. Every event behind it reads not ready, and a host wait hangs (for the grace), until
/// its communicator is aborted.
pub fn hang_next(rank: u32) {
    if let Ok(mut m) = MADE.lock() {
        m.stops_next = Some(rank);
    }
}

/// How many ranks' GPUs were made to stand still so far, the aborted ones too.
pub fn hung() -> usize {
    MADE.lock().map_or(0, |m| m.stands.len())
}

/// How many host waits stand now, since a collective before them misses a half.
static WAITS: AtomicUsize = AtomicUsize::new(0);

/// A host wait that found a half missing, as long as it lasts.
pub(super) struct Stands(());

impl Stands {
    pub(super) fn new() -> Stands {
        WAITS.fetch_add(1, Ordering::Relaxed);
        Stands(())
    }
}

impl Drop for Stands {
    fn drop(&mut self) {
        WAITS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Whether a host wait stands now that found a half missing. Once a GPU stands still, that is a
/// wait for it.
pub fn is_waited_for() -> bool {
    WAITS.load(Ordering::Relaxed) > 0
}

/// **The device memory that was freed, and the graphs that were destroyed, while a collective of
/// their GPU was not over**, in order: on a GPU the collective writes on into memory that may be
/// another's by then.
pub fn gone_at_work() -> Vec<u64> {
    GONE_AT_WORK.lock().map(|f| f.clone()).unwrap_or_default()
}

/// The device memory at `at`, or the graph `at`, of GPU `device` goes.
pub(crate) fn on_gone(at: u64, device: c_int) {
    let mut here: Vec<(u64, u32)> = match super::COMMS.lock() {
        Ok(cs) => cs
            .iter()
            .filter(|c| c.device == device)
            .map(|c| (c.group, c.rank))
            .collect(),
        Err(_) => return,
    };
    here.extend(super::fused::on_gpu(device));
    let Ok(m) = MADE.lock() else { return };
    let of_it = |x: &&Need| here.contains(&issuer(x));
    let open: Vec<Need> = m
        .on_stream
        .values()
        .flat_map(BTreeMap::values)
        .filter(of_it)
        .copied()
        .collect();
    if let (Some(why), Ok(mut f)) = (missing(&m, &open), GONE_AT_WORK.lock()) {
        // One line is enough for a session's many buffers.
        if f.is_empty() {
            eprintln!("fake RCCL: {at:#x} of GPU {device} freed or destroyed at work: {why}");
        }
        f.push(at);
    }
}

/// Rank `c`'s abort, up to where the call comes back.
pub(super) fn abort(c: Comm) {
    let how = ABORTS.lock().map_or(Aborts::AtOnce, |a| *a);
    let after = if let Aborts::Nccl(after) = how {
        after
    } else {
        Duration::ZERO
    };
    let last = match MADE.lock() {
        Ok(mut m) => {
            m.aborted
                .entry((c.group, c.rank))
                .or_insert(Instant::now() + after);
            (0..c.nranks).all(|r| m.aborted.contains_key(&(c.group, r)))
        }
        Err(_) => return,
    };
    while how != Aborts::AtOnce && last && is_abort_held(c.group) {
        if let Ok(mut m) = MADE.lock() {
            *m.looks.entry((c.group, c.rank)).or_default() += 1;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Whether something keeps the last abort of `group` from coming back.
fn is_abort_held(group: u64) -> bool {
    if crate::graph::has_group(group) {
        return true;
    }
    let Ok(m) = MADE.lock() else { return false };
    let hung = |g: u64| m.stands.keys().any(|(of, _)| *of == g);
    let begun = |g: u64| m.aborted.keys().any(|(of, _)| *of == g);
    m.on_stream.values().any(|on| {
        let groups: Vec<u64> = on.values().map(|x| issuer(x).0).collect();
        groups.contains(&group)
            && groups.iter().any(|g| hung(*g))
            && !groups.iter().all(|g| begun(*g))
    })
}

#[cfg(test)]
#[path = "hang_tests.rs"]
mod tests;
