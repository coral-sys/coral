//! **Builds plans that do not depend on each other in parallel** ([`on_threads`]): a model of many
//! layers on several GPUs takes seconds a plan, and a server has dozens of plans.
use std::sync::{Mutex, PoisonError};
use std::thread;

/// Runs `make` on every item of `of`, at most as many at once as the machine has processors. The
/// results are in the order of `of`, so they are the same as if the items were done one after
/// another.
///
/// # Errors
/// The error of the first item in that order that `make` refuses.
pub(super) fn on_threads<T: Sync, R: Send, E: Send>(
    of: &[T],
    make: impl Fn(&T) -> Result<R, E> + Sync,
) -> Result<Vec<R>, E> {
    let most = thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(of.len());
    if most < 2 {
        return of.iter().map(make).collect();
    }
    let mut made: Vec<_> = of.iter().map(|_| None).collect();
    let queue = Mutex::new(of.iter().zip(&mut made));
    // Holds the lock only while it takes the next item.
    let next = || queue.lock().unwrap_or_else(PoisonError::into_inner).next();
    thread::scope(|s| {
        let one_by_one = || {
            while let Some((one, place)) = next() {
                *place = Some(make(one));
            }
        };
        let all: Vec<_> = (0..most).map(|_| s.spawn(one_by_one)).collect();
        // Joined one by one, so that a panic keeps its own message.
        for t in all {
            t.join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        }
    });
    made.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::on_threads;

    /// The results are in the order of their items, whichever ends first, and of several refusals
    /// the first in that order is returned.
    #[test]
    fn the_order_is_that_of_one_after_another() {
        let of: Vec<u64> = (0..40).collect();
        let slow_first = |n: &u64| {
            std::thread::sleep(std::time::Duration::from_millis(if *n < 4 {
                20
            } else {
                0
            }));
            Ok::<_, u64>(n * n)
        };
        assert_eq!(
            on_threads(&of, slow_first),
            Ok(of.iter().map(|n| n * n).collect())
        );
        let refuses = |n: &u64| {
            if *n == 7 || *n == 30 {
                Err(*n)
            } else {
                slow_first(n)
            }
        };
        assert_eq!(on_threads(&of, refuses), Err(7));
        assert_eq!(on_threads(&[], slow_first), Ok(vec![]));
    }

    #[test]
    #[should_panic(expected = "the words of the plan")]
    fn a_panic_keeps_its_words() {
        let _never = on_threads(&[1, 2, 3], |n| {
            if *n == 2 {
                panic!("the words of the plan")
            } else {
                Ok::<_, ()>(*n)
            }
        });
    }
}
