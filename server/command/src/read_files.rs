//! Reads the files that `coral pin` hashes, a few at a time, so that few are whole in memory
//! together. Plain Rust that promises nothing: the checked startup compares every byte with its
//! pin, whatever is returned here.
use std::sync::{Mutex, PoisonError};
use std::thread;

/// The most files read at once, each by its own thread.
const READERS: usize = 8;

/// Calls `read` on every one of `files`, at most `READERS` at once, and returns the results in the
/// order given. Once `read` has refused a file, no further one is begun. The reading threads are
/// joined before this returns.
///
/// # Errors
/// The error of the first refused file in the order given, whichever was refused first in time.
pub fn read_files<T: Sync, R: Send, E: Send>(
    files: &[T],
    read: impl Fn(&T) -> Result<R, E> + Sync,
) -> Result<Vec<R>, E> {
    let mut results: Vec<_> = files.iter().map(|_| None).collect();
    let queue = Mutex::new(files.iter().zip(&mut results));
    // Holds the lock only to take the next file, never while a file is read.
    let next = || queue.lock().unwrap_or_else(PoisonError::into_inner).next();
    thread::scope(|s| {
        let read_queued = || {
            while let Some((file, result)) = next() {
                let got = read(file);
                let refused = got.is_err();
                *result = Some(got);
                if refused {
                    while next().is_some() {}
                }
            }
        };
        let readers: Vec<_> = (0..files.len().min(READERS))
            .map(|_| s.spawn(read_queued))
            .collect();
        // Joined one by one: the scope by itself waits only for the closures, not for the threads.
        for reader in readers {
            reader
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        }
    });
    // Files are taken in order and a taken file is always finished, so one without a result comes
    // after a refused one.
    results.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::{read_files, READERS};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    /// More files than readers.
    const MANY: usize = 3 * READERS;

    /// Records the files begun, by the thread that reads each. A file waits here until `READERS`
    /// are begun, so no count below depends on how fast a file is.
    #[derive(Default)]
    struct Begun {
        threads: Mutex<Vec<PathBuf>>,
        another: Condvar,
    }

    impl Begun {
        /// Notes one file as begun by this thread, and waits for the others.
        fn note(&self) {
            let mut threads = self.threads.lock().unwrap();
            threads.push(std::fs::read_link("/proc/thread-self").unwrap());
            self.another.notify_all();
            let few = |t: &mut Vec<PathBuf>| t.len() < READERS;
            let (threads, waited) = self
                .another
                .wait_timeout_while(threads, Duration::from_secs(20), few)
                .unwrap();
            drop(threads);
            assert!(
                !waited.timed_out(),
                "fewer than {READERS} files are read at once"
            );
        }

        /// How many files were begun, and the threads that read them, without duplicates.
        fn end(self) -> (usize, Vec<PathBuf>) {
            let mut threads = self.threads.into_inner().unwrap();
            let files = threads.len();
            threads.sort();
            threads.dedup();
            (files, threads)
        }
    }

    /// Whether all of `threads` have left the process. The kernel wakes the joining thread a moment
    /// before it removes the ended one from its list, so this waits a little.
    fn gone(threads: &[PathBuf]) -> bool {
        let start = Instant::now();
        while threads.iter().any(|t| Path::new("/proc").join(t).exists()) {
            if start.elapsed() > Duration::from_secs(5) {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    fn files() -> Vec<usize> {
        (0..MANY).collect()
    }

    #[test]
    fn no_files_give_an_empty_list() {
        assert_eq!(read_files(&[], |i: &usize| Ok::<_, usize>(*i)), Ok(vec![]));
    }

    /// The results are in the order given, though the first file finishes after the second.
    #[test]
    fn the_results_are_in_the_order_given() {
        let (done, second) = std::sync::mpsc::channel();
        let (done, second) = (Mutex::new(done), Mutex::new(second));
        let got = read_files(&files(), |&i| {
            match i {
                0 => second
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(20))
                    .map_err(|e| e.to_string())?,
                1 => done.lock().unwrap().send(()).map_err(|e| e.to_string())?,
                _ => {}
            }
            Ok::<_, String>(10 * i)
        });
        assert_eq!(got, Ok(files().iter().map(|i| 10 * i).collect()));
    }

    /// Eight files are read at once and never more, by eight threads, none of which is left in the
    /// process afterwards. Each file takes a moment after eight are begun, so that a ninth beside
    /// them would be seen.
    #[test]
    fn never_more_than_eight_at_once() {
        let (begun, now, most) = (Begun::default(), AtomicUsize::new(0), AtomicUsize::new(0));
        let got = read_files(&files(), |&i| {
            most.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
            begun.note();
            std::thread::sleep(Duration::from_millis(100));
            now.fetch_sub(1, SeqCst);
            Ok::<_, usize>(i)
        });
        assert_eq!(got, Ok(files()));
        assert_eq!(most.into_inner(), 8);
        let (count, threads) = begun.end();
        assert_eq!((count, threads.len()), (MANY, 8));
        assert!(gone(&threads), "a reader is still in the process");
        assert!(
            Path::new("/proc")
                .join(std::fs::read_link("/proc/thread-self").unwrap())
                .exists(),
            "this thread is seen"
        );
    }

    /// When every file is refused, each reader begins one and no other, the first file is reported,
    /// and no reader is left.
    #[test]
    fn no_file_is_begun_after_a_refused_one() {
        let begun = Begun::default();
        let got = read_files(&files(), |&i| {
            begun.note();
            Err::<usize, _>(i)
        });
        assert_eq!(got, Err(0));
        let (count, threads) = begun.end();
        assert_eq!(count, READERS);
        assert!(gone(&threads), "a reader is still in the process");
    }

    /// Of two refused files the first in the order given is reported, though the other is refused
    /// first.
    #[test]
    fn the_first_refused_file_in_the_order_given_is_named() {
        let (refused, later) = std::sync::mpsc::channel();
        let (refused, later) = (Mutex::new(refused), Mutex::new(later));
        let got = read_files(&files(), |&i| match i {
            2 => {
                later
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(20))
                    .expect("file 3 is read beside file 2");
                Err(i)
            }
            3 => {
                refused.lock().unwrap().send(()).expect("file 2 waits");
                Err(i)
            }
            _ => Ok(i),
        });
        assert_eq!(got, Err(2));
        assert_eq!(
            read_files(&files(), |&i| if i == MANY / 2 { Err(i) } else { Ok(i) }),
            Err(MANY / 2)
        );
    }

    /// A reader's panic reaches the caller with its own message, after every reader has ended.
    #[test]
    fn a_panic_comes_to_the_caller_and_leaves_no_reader() {
        let begun = Begun::default();
        let got = catch_unwind(AssertUnwindSafe(|| {
            read_files(&files(), |&i| {
                begun.note();
                assert_ne!(i, 1, "planted");
                Ok::<_, usize>(i)
            })
        }));
        let why = got.expect_err("the panic is not hidden");
        assert!(why
            .downcast_ref::<String>()
            .is_some_and(|w| w.contains("planted")));
        assert!(gone(&begun.end().1), "a reader is still in the process");
    }
}
