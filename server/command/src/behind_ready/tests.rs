use super::{give_back, serve};
use crate::command::{GiveBack, NotServed, OpenedServer, Say};
use crate::PluginKind;
use coral_frontend_traits::{Listen, StopSignal, Stopped};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

/// A server that serves until its spent memory is gone, or not at all long.
struct Fake {
    spent: Vec<Arc<Vec<u8>>>,
    until: Option<mpsc::Receiver<()>>,
}

impl OpenedServer for Fake {
    fn rules(&self) -> Vec<&str> {
        vec![]
    }
    fn outside_plugins(&self) -> Vec<(PluginKind, &str)> {
        vec![]
    }
    fn refuse(self: Box<Self>, why: String) -> NotServed {
        NotServed::Refused(why)
    }
    fn spent(&mut self) -> GiveBack {
        let mut spent = std::mem::take(&mut self.spent);
        Box::new(move || spent.pop().is_some())
    }
    fn serve(self: Box<Self>, _: Listen, say: &mut Say<'_>) -> Result<Stopped, NotServed> {
        say("listening");
        if let Some(until) = self.until {
            until
                .recv()
                .expect("the thread asks for the process to be kept");
        }
        Ok(Stopped::Signal(StopSignal::Terminate))
    }
}

/// What the command says once serving has ended.
const CLOSING: &str = "coral-server: received SIGTERM, closing";

/// A server that says its counts, tells that it stopped, and then closes, which fails.
struct ClosesLate;

impl OpenedServer for ClosesLate {
    fn rules(&self) -> Vec<&str> {
        vec![]
    }
    fn outside_plugins(&self) -> Vec<(PluginKind, &str)> {
        vec![]
    }
    fn refuse(self: Box<Self>, why: String) -> NotServed {
        NotServed::Refused(why)
    }
    fn serve(self: Box<Self>, at: Listen, say: &mut Say<'_>) -> Result<Stopped, NotServed> {
        self.serve_telling(at, say, &mut |_, _| {})
    }
    fn serve_telling(
        self: Box<Self>,
        _: Listen,
        say: &mut Say<'_>,
        stopped: &mut dyn FnMut(&Stopped, &mut Say<'_>),
    ) -> Result<Stopped, NotServed> {
        say("counts");
        stopped(&Stopped::Signal(StopSignal::Terminate), say);
        say("closes");
        Err(NotServed::NotAtRest("a GPU hangs".to_string()))
    }
}

/// **The closing line is said when a server tells that it stopped, before it has closed**, and a
/// fault of the close is still the result.
#[test]
fn the_closing_line_does_not_wait_for_the_close() {
    let mut lines = vec![];
    let stopped = serve(Box::new(ClosesLate), AT, None, &mut |line| {
        lines.push(line.to_string());
    });
    assert_eq!(
        stopped,
        Err(NotServed::NotAtRest("a GPU hangs".to_string()))
    );
    assert_eq!(lines, ["counts", CLOSING, "closes"]);
}

const AT: Listen = Listen {
    host: [127, 0, 0, 1],
    port: 8000,
};

/// The server listens while the memory goes, and it is asked to stay only once all of it is gone.
#[test]
fn what_is_spent_goes_beside_the_server_and_before_the_lock() {
    static KEPT: AtomicUsize = AtomicUsize::new(0);
    let file = Arc::new(vec![7; 5]);
    let gone = Arc::downgrade(&file);
    let (tell, until) = mpsc::channel();
    let ready = Fake {
        spent: vec![file, Arc::default()],
        until: Some(until),
    };
    let mut lines = vec![];
    let stopped = serve(
        Box::new(ready),
        AT,
        Some(|| {
            KEPT.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }),
        &mut |line| {
            // The line about the lock is said behind it: the server of this test ends then, and
            // the closing line is said.
            if !["listening", CLOSING].contains(&line) {
                assert!(gone.upgrade().is_none(), "the file is there still");
                tell.send(()).expect("the server waits");
            }
            lines.push(line.to_string());
        },
    );
    assert_eq!(stopped, Ok(Stopped::Signal(StopSignal::Terminate)));
    assert_eq!(
        (lines.len(), KEPT.load(Ordering::SeqCst)),
        (3, 1),
        "{lines:?}"
    );
}

/// A server that is over does not wait for the rest, and nothing is locked that the end gives back.
#[test]
fn an_early_end_waits_for_nothing() {
    let over = Arc::new(AtomicBool::new(false));
    let (seen, asked) = (Arc::clone(&over), Arc::new(AtomicUsize::new(0)));
    let count = Arc::clone(&asked);
    // The server ends while the second of many pieces goes.
    let spent = Box::new(move || {
        seen.store(count.fetch_add(1, Ordering::SeqCst) == 1, Ordering::SeqCst);
        true
    });
    assert!(!give_back(spent, &over));
    assert_eq!(asked.load(Ordering::SeqCst), 2);
}
