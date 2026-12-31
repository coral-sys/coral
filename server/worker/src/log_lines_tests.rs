//! Whoever says a line never waits, and missing lines are reported where they are missing.
use super::*;

/// An output that writes only once it is open, and slowly if told so.
struct Out {
    open: Arc<(Mutex<bool>, Condvar)>,
    slow: Duration,
    got: Arc<Mutex<Vec<u8>>>,
}

impl Write for Out {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        drop(
            self.open
                .1
                .wait_while(self.open.0.lock().expect("no panic"), |open| !*open)
                .expect("no panic"),
        );
        std::thread::sleep(self.slow);
        self.got.lock().expect("no panic").extend(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Lines to an [`Out`], a function that opens it, and what it received.
fn lines(
    most: usize,
    open: bool,
    slow: Duration,
) -> (LogLines, impl Fn(), impl Fn() -> Vec<String>) {
    let (open, got) = (
        Arc::new((Mutex::new(open), Condvar::new())),
        Arc::<Mutex<Vec<u8>>>::default(),
    );
    let to = Out {
        open: Arc::clone(&open),
        slow,
        got: Arc::clone(&got),
    };
    let opens = move || {
        *open.0.lock().expect("no panic") = true;
        open.1.notify_all();
    };
    let text = move || String::from_utf8(got.lock().expect("no panic").clone()).expect("text");
    (
        LogLines::start(most, |n| format!("LOST {n}"), to),
        opens,
        move || text().lines().map(str::to_string).collect(),
    )
}

const LONG: Duration = Duration::from_secs(60);

/// **An output that nobody reads holds up nobody**, and the lines that were dropped are counted in
/// their places. If the caller wrote its lines itself, the first one would never return.
#[test]
fn an_output_that_nobody_reads_holds_up_nobody() {
    const SAID: u64 = 10_000;
    let (lines, open, got) = lines(1000, false, Duration::ZERO);
    (0..SAID).for_each(|i| lines.say(&i.to_string()));
    assert!(
        !lines.flush(Duration::from_millis(50)),
        "nothing is written yet"
    );
    open();
    assert!(lines.flush(LONG));
    lines.say("the end");
    assert!(lines.flush(LONG));
    let got = got();
    let (mut next, mut lost, mut kept) = (0, 0, 0);
    for line in &got[..got.len() - 1] {
        match line.strip_prefix("LOST ") {
            Some(n) => {
                let n: u64 = n.parse().expect("a number");
                (next, lost) = (next + n, lost + n);
            }
            None => {
                assert_eq!(*line, next.to_string(), "a gap that nothing names");
                (next, kept) = (next + 1, kept + 1);
            }
        }
    }
    assert_eq!((next, kept + lost), (SAID, SAID));
    assert!(kept >= 200 && lost >= 9_000, "{kept} kept, {lost} lost");
    assert_eq!(
        got.last().map(String::as_str),
        Some("the end"),
        "it goes on after a gap"
    );
}

/// A slow output receives every line, in order, as long as they fit.
#[test]
fn a_slow_output_gets_every_line() {
    let (lines, _, got) = lines(1 << 20, true, Duration::from_millis(5));
    let said: Vec<String> = (0..5_000).map(|i| format!("line {i}")).collect();
    said.iter().for_each(|l| lines.say(l));
    assert!(lines.flush(LONG));
    assert_eq!(got(), said);
}

/// What was said before the end is written after it, and then the thread ends.
#[test]
fn the_rest_is_written_when_nobody_says_more() {
    let (lines, open, got) = lines(1000, false, Duration::ZERO);
    let shared = Arc::downgrade(&lines.shared);
    lines.say("one");
    lines.say("two");
    drop(lines);
    open();
    let from = std::time::Instant::now();
    while shared.strong_count() > 0 && from.elapsed() < LONG {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        (shared.strong_count(), got()),
        (0, vec!["one".to_string(), "two".to_string()])
    );
}

/// **Without a thread nothing is held and nothing waits**: the output says so once, and the end
/// does not wait for lines that nobody writes. If they were held up to the limit, the end would
/// wait for its whole time.
#[test]
fn without_a_thread_nothing_waits() {
    let got = Arc::<Mutex<Vec<u8>>>::default();
    let open = Arc::new((Mutex::new(true), Condvar::new()));
    let to = Out {
        open,
        slow: Duration::ZERO,
        got: Arc::clone(&got),
    };
    // No system gives a stack of this size, so the thread cannot start.
    let thread = std::thread::Builder::new().stack_size(1 << 60);
    let lines = LogLines::start_on(thread, 1 << 20, |n| format!("LOST {n}"), to);
    (0..100).for_each(|i| lines.say(&i.to_string()));
    let w = lines.shared.lock();
    assert_eq!((w.held.len(), w.bytes), (0, 0));
    drop(w);
    // Nothing to wait for, so this holds even with no time at all. If a line were held, it would be
    // false.
    assert!(lines.flush(Duration::ZERO));
    let got = String::from_utf8(got.lock().expect("no panic").clone()).expect("text");
    assert!(
        got.starts_with("no thread writes the lines that belong here: ")
            && got.lines().count() == 1,
        "{got}"
    );
}

/// Set in the child process that this test starts.
const CHILD: &str = "CORAL_TEST_REPORTS";

/// **If nobody reads standard error, reporting still holds up nobody**: these are more lines than
/// any pipe holds, and the process ends by itself. If the caller wrote its reports itself, one of
/// them would never return.
#[test]
fn a_report_that_nobody_reads_holds_up_nobody() {
    if std::env::var(CHILD).is_ok() {
        let mut reports = Reports::default();
        (0..3_000).for_each(|i| {
            reports.say(format_args!(
                "coral: request {i} was ended, {}",
                "for a reason ".repeat(8)
            ))
        });
        drop(reports);
        std::process::exit(7);
    }
    let name = "log_lines::tests::a_report_that_nobody_reads_holds_up_nobody";
    let status = crate::engine::tests::run_unread(name, CHILD, "1")
        .expect("the process hangs at its reports");
    assert_eq!(status.code(), Some(7));
}
