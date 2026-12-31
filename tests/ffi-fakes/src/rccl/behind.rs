//! **Work behind a gather waits for it**, once a test asks for it ([`work_waits_for_gathers`]):
//! what a GPU's stream has behind an all-gather that moves its bytes ([`super::move_gathers`]) runs
//! when the last rank has issued its half, as on a GPU, and not when the host queues it. So a plan
//! may use the memory of such a gather later in the same step, whichever GPU's graph is launched
//! first.
//!
//! What waits: a kernel's body, a copy's bytes and a later collective of the same stream. A call is
//! recorded when the host makes it, as before. Work on another stream that waits for this one by an
//! event does not wait here.
use super::{made, Coll};
use crate::test_support::{current_device, set_current_device};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Something that a stream does.
pub(crate) enum Work {
    /// The body of kernel `.0`, with its grid and arguments.
    Body(u64, [u32; 3], Vec<Box<[u8]>>),
    /// A half of a collective.
    Half(Coll),
    /// A copy, which moves its bytes.
    Copy(Box<dyn FnOnce() + Send>),
}

/// The work of one stream that is not done.
#[derive(Default)]
struct Queue {
    /// Whether a gather in front of it misses a half.
    waits: bool,
    /// Whether some thread does a piece of it now.
    runs: bool,
    work: VecDeque<Work>,
}

static ON: AtomicBool = AtomicBool::new(false);
/// By GPU and stream.
static QUEUES: Mutex<BTreeMap<(c_int, u64), Queue>> = Mutex::new(BTreeMap::new());

fn queues() -> MutexGuard<'static, BTreeMap<(c_int, u64), Queue>> {
    QUEUES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// **From now on what stands behind a gather that moves its bytes waits for all of its halves.**
pub fn work_waits_for_gathers() {
    ON.store(true, Ordering::Relaxed);
}

/// Does `work` on `stream` of this thread's GPU, or puts it behind the work that waits there: what
/// it answers, 0 if it waits. A body that refuses later says so on standard error alone.
pub(crate) fn then(stream: u64, work: Work) -> c_int {
    if !ON.load(Ordering::Relaxed) {
        return done(work);
    }
    {
        let mut all = queues();
        let q = all.entry((current_device(), stream)).or_default();
        if q.waits || q.runs || !q.work.is_empty() {
            q.work.push_back(work);
            return 0;
        }
    }
    let status = done(work);
    go_on();
    status
}

fn done(work: Work) -> c_int {
    match work {
        Work::Body(func, grid, args) => crate::bodies::run(func, grid, &args),
        Work::Half(c) => {
            made(&c);
            0
        }
        Work::Copy(moves) => {
            moves();
            0
        }
    }
}

/// The stream of half `c` stands at its gather.
pub(super) fn stands(c: &Coll) {
    if ON.load(Ordering::Relaxed) {
        queues().entry((c.comm.device, c.stream)).or_default().waits = true;
    }
}

/// The gather of half `c` is done.
pub(super) fn is_done(c: &Coll) {
    if let Some(q) = queues().get_mut(&(c.comm.device, c.stream)) {
        q.waits = false;
    }
}

/// Does what no gather holds up any more, on every GPU, a stream's work in its order.
fn go_on() {
    let here = current_device();
    loop {
        let next = queues().iter_mut().find_map(|(at, q)| {
            if q.waits || q.runs {
                return None;
            }
            let work = q.work.pop_front()?;
            q.runs = true;
            Some((*at, work))
        });
        let Some((at, work)) = next else { break };
        set_current_device(at.0);
        done(work);
        if let Some(q) = queues().get_mut(&at) {
            q.runs = false;
        }
    }
    set_current_device(here);
}
