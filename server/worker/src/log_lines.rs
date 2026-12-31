//! **Lines for an output that may be slow, or that nobody reads.** The caller never waits for the
//! output: a thread of its own writes. Lines that it has not written yet are held up to a number of
//! bytes. Lines past that are dropped, and a line with their count is written in their place, so no
//! gap is silent.
//!
//! [`Reports`] uses this for what goes wrong while the server serves, on standard error.
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Write;
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// How long the last lines have to be written when a server ends.
pub(crate) const LAST_LINES: Duration = Duration::from_secs(1);

/// **Reports on standard error what goes wrong while the server serves**, without waiting for a
/// reader. Its thread starts with the first line. When this is dropped, the last lines get
/// [`LAST_LINES`] to be written.
#[derive(Default)]
pub(crate) struct Reports(Option<LogLines>);

impl Reports {
    /// Says a line.
    pub(crate) fn say(&mut self, line: std::fmt::Arguments<'_>) {
        let start = || {
            LogLines::start(
                1 << 20,
                |n| format!("coral: {n} lines are missing here"),
                std::io::stderr(),
            )
        };
        self.0.get_or_insert_with(start).say(&line.to_string());
    }
}

impl Drop for Reports {
    fn drop(&mut self) {
        // If they were not written, nobody reads standard error, so nobody can be told.
        let _written = self.0.as_ref().map(|lines| lines.flush(LAST_LINES));
    }
}

/// An entry that waits to be written.
enum Held {
    Line(String),
    /// This many lines were dropped at this point.
    Lost(u64),
}

#[derive(Default)]
struct Waiting {
    held: VecDeque<Held>,
    /// The bytes of the lines in `held`, each with its newline.
    bytes: usize,
    /// The thread is writing the entries that it took.
    writing: bool,
    /// No more lines come, or there is no thread to write them.
    over: bool,
}

#[derive(Default)]
struct Shared {
    waiting: Mutex<Waiting>,
    came: Condvar,
    written: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Waiting> {
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Lines that wait, and the thread that writes them. When this is dropped, the thread writes what
/// is left and ends. Nobody waits for that: an output that nobody reads would hold them up.
pub(crate) struct LogLines {
    shared: Arc<Shared>,
    /// The most bytes held. The thread may have as many again in hand.
    most: usize,
}

impl LogLines {
    /// Starts the thread that writes to `to`. `lost` makes the line that stands for a number of
    /// dropped ones. A line that `to` refuses is lost, as with a closed output. If no thread can be
    /// started, `to` gets one line that says so, every other line is dropped, and nothing waits.
    pub(crate) fn start<W: Write + Send + 'static>(
        most: usize,
        lost: fn(u64) -> String,
        to: W,
    ) -> Self {
        Self::start_on(std::thread::Builder::new(), most, lost, to)
    }

    /// [`LogLines::start`], on a thread that `thread` makes.
    fn start_on<W: Write + Send + 'static>(
        thread: std::thread::Builder,
        most: usize,
        lost: fn(u64) -> String,
        mut to: W,
    ) -> Self {
        let shared = Arc::<Shared>::default();
        let of_thread = Arc::clone(&shared);
        // `to` is handed over only once the thread exists: without a thread it is still here to be
        // told.
        let (give, take) = mpsc::sync_channel::<W>(1);
        let write = move || {
            let Ok(mut to) = take.recv() else { return };
            while let Some(text) = next(&of_thread, lost) {
                let _refused = to.write_all(text.as_bytes()).and_then(|()| to.flush());
                of_thread.lock().writing = false;
                of_thread.written.notify_all();
            }
        };
        let _refused = match thread.name("coral-log".into()).spawn(write) {
            Ok(_) => give
                .send(to)
                .map_err(|_| std::io::ErrorKind::BrokenPipe.into()),
            Err(e) => {
                shared.lock().over = true;
                writeln!(to, "no thread writes the lines that belong here: {e}")
            }
        };
        LogLines { shared, most }
    }

    /// Queues a line. It never waits for the output.
    pub(crate) fn say(&self, line: &str) {
        let mut w = self.shared.lock();
        if w.over {
            return;
        }
        let bytes = line.len() + 1;
        if w.bytes.saturating_add(bytes) <= self.most {
            w.bytes += bytes;
            w.held.push_back(Held::Line(line.into()));
        } else if let Some(Held::Lost(n)) = w.held.back_mut() {
            *n += 1;
        } else {
            w.held.push_back(Held::Lost(1));
        }
        drop(w);
        self.shared.came.notify_one();
    }

    /// Waits until everything said is written, for at most `most`. Returns whether nothing is left
    /// to write.
    pub(crate) fn flush(&self, most: Duration) -> bool {
        let busy = |w: &mut Waiting| w.writing || !w.held.is_empty();
        let w = self
            .shared
            .written
            .wait_timeout_while(self.shared.lock(), most, busy);
        !w.unwrap_or_else(PoisonError::into_inner).1.timed_out()
    }
}

impl Drop for LogLines {
    fn drop(&mut self) {
        self.shared.lock().over = true;
        self.shared.came.notify_one();
    }
}

/// Waits for entries and takes all of them, as one text. `None`: there are none, and no more come.
fn next(shared: &Shared, lost: fn(u64) -> String) -> Option<String> {
    let none = |w: &mut Waiting| w.held.is_empty() && !w.over;
    let mut w = shared
        .came
        .wait_while(shared.lock(), none)
        .unwrap_or_else(PoisonError::into_inner);
    if w.held.is_empty() {
        return None;
    }
    let held = std::mem::take(&mut w.held);
    let mut text = String::with_capacity(std::mem::take(&mut w.bytes));
    w.writing = true;
    drop(w);
    for h in held {
        // Writing to a `String` cannot fail.
        let _ok = match h {
            Held::Line(line) => writeln!(text, "{line}"),
            Held::Lost(n) => writeln!(text, "{}", lost(n)),
        };
    }
    Some(text)
}

#[cfg(test)]
#[path = "log_lines_tests.rs"]
mod tests;
