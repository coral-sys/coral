//! **What a server does beside its first requests.** The start is done with the checkpoint's files,
//! and the host still holds them: Linux takes memory back page by page, and a thread that gives
//! back a large checkpoint is busy for half a minute. So one thread does it while the server
//! serves.
use crate::command::{closing_line, kept, GiveBack, KeepInMemory, NotServed, OpenedServer, Say};
use coral_frontend_traits::{Listen, Stopped};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::Duration;

/// The rest between two pieces. A request that comes meanwhile asks Linux for memory several times,
/// and without a rest it would wait for a piece at each.
const REST: Duration = Duration::from_millis(100);

/// Gives back what `spent` holds, piece by piece. `false`: the server was `over` before the end.
/// Whoever asks Linux for memory meanwhile may wait for a piece: some 0.15 s a GB, measured.
fn give_back(mut spent: GiveBack, over: &AtomicBool) -> bool {
    while spent() {
        if over.load(Ordering::Relaxed) {
            // The process ends now, and Linux takes the rest of it at once.
            std::mem::forget(spent);
            return false;
        }
        thread::sleep(REST);
    }
    true
}

/// Serves `ready` at `at` until it is told to stop. Beside it a thread gives back what the start is
/// done with. Then `keep` asks for the process to stay in memory: asked before, it would hold what
/// is about to go. A line says what came of it. Another says that serving ended, as soon as the
/// server tells it.
pub(crate) fn serve(
    mut ready: Box<dyn OpenedServer>,
    at: Listen,
    keep: Option<KeepInMemory>,
    say: &mut Say<'_>,
) -> Result<Stopped, NotServed> {
    let spent = ready.spent();
    let over = AtomicBool::new(false);
    let say = Mutex::new(say);
    let tell = |line: &str| (say.lock().unwrap_or_else(PoisonError::into_inner))(line);
    thread::scope(|beside| {
        beside.spawn(|| {
            let all = give_back(spent, &over);
            if let Some(keep) = keep.filter(|_| all) {
                tell(&kept(keep()));
            }
        });
        let stopped = ready.serve_telling(at, &mut |line| tell(line), &mut |why, say| {
            say(&closing_line(why))
        });
        over.store(true, Ordering::Relaxed);
        stopped
    })
}

#[cfg(test)]
mod tests;
