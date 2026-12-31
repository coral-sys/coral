//! **Where the command's lines go.** During startup, whoever says a line waits until it is written,
//! and a line that cannot be written ends the command: so the banner is always out before anything
//! is served. While the server serves, nobody waits: a separate thread writes the lines. If the
//! output is full and nobody reads it, its lines are lost, but neither a request nor the shutdown
//! is held up.
use crate::command::Say;
use std::io::{self, Write};
use std::sync::mpsc;
use std::time::Duration;

/// How long the last lines may take to be written after the server has stopped.
const LAST_LINES: Duration = Duration::from_secs(1);

/// An output for the command's lines.
pub trait Output: Write + Send {
    /// A second handle to the same output, for the thread that writes while the server serves.
    /// `None`: a write never blocks, as with text in memory, so no thread is needed.
    fn own(&self) -> Option<Box<dyn Write + Send>>;
}

impl Output for io::Stdout {
    fn own(&self) -> Option<Box<dyn Write + Send>> {
        Some(Box::new(io::stdout()))
    }
}

impl Output for Vec<u8> {
    fn own(&self) -> Option<Box<dyn Write + Send>> {
        None
    }
}

/// The lines of one command, in the order in which they are said.
pub(crate) struct Lines<'a> {
    out: &'a mut dyn Output,
    apart: Option<Apart>,
}

/// The thread that writes. It ends at the first line that cannot be written, or when no more lines
/// can come.
struct Apart {
    give: mpsc::Sender<String>,
    /// Receives one message, when the thread ends: whether every line was written.
    ended: mpsc::Receiver<io::Result<()>>,
}

impl<'a> Lines<'a> {
    pub(crate) fn to(out: &'a mut dyn Output) -> Self {
        Lines { out, apart: None }
    }

    /// Says a line. The error is that it could not be written. Once a thread writes the lines, this
    /// returns no error, and [`Lines::end`] reports it.
    pub(crate) fn say(&mut self, line: &str) -> io::Result<()> {
        match &self.apart {
            Some(apart) => {
                // The thread ends only after a failed write, and then this line could not be
                // written either.
                let _gone = apart.give.send(line.to_string());
                Ok(())
            }
            None => write_line(&mut *self.out, line),
        }
    }

    /// Runs `step`, says its lines here and returns its result. The error is of the first line that
    /// could not be written.
    pub(crate) fn of<T>(&mut self, step: impl FnOnce(&mut Say<'_>) -> T) -> io::Result<T> {
        let (done, written) = self.during(step);
        written.map(|()| done)
    }

    /// [`Lines::of`], but the result of `step` is returned even when a line could not be written.
    pub(crate) fn during<T>(
        &mut self,
        step: impl FnOnce(&mut Say<'_>) -> T,
    ) -> (T, io::Result<()>) {
        let mut written = Ok(());
        let done = step(&mut |line| {
            if written.is_ok() {
                written = self.say(line);
            }
        });
        (done, written)
    }

    /// From here on a thread writes the lines, and nobody waits for it. If no thread can be started
    /// they are written as before. Call this only after startup: startup sets environment variables
    /// and refuses to do so once there is a second thread.
    pub(crate) fn apart(&mut self) {
        let Some(mut to) = self.out.own() else { return };
        let (give, take) = mpsc::channel::<String>();
        let (tell, ended) = mpsc::channel();
        let write = move || {
            let all = take.iter().try_for_each(|line| write_line(&mut *to, &line));
            // Nobody receives this if the output blocked for longer than `LAST_LINES`.
            let _late = tell.send(all);
        };
        let thread = std::thread::Builder::new()
            .name("coral-lines".into())
            .spawn(write);
        self.apart = thread.ok().map(|_| Apart { give, ended });
    }

    /// Ends the command: the last lines have [`LAST_LINES`] to be written. The error is of a line
    /// that could not be written; lines that are still waiting after that time are not an error.
    pub(crate) fn end(self) -> io::Result<()> {
        let Some(Apart { give, ended }) = self.apart else {
            return Ok(());
        };
        drop(give);
        ended.recv_timeout(LAST_LINES).unwrap_or(Ok(()))
    }
}

/// Writes one line at once.
fn write_line(to: &mut (impl Write + ?Sized), line: &str) -> io::Result<()> {
    writeln!(to, "{line}").and_then(|()| to.flush())
}
