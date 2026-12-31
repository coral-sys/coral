//! **What a new page costs the prefix cache does not grow with the text before it**: the server's
//! scheduler over the whole session on one fake GPU, as in `scheduler_faults.rs`, with a heap that
//! counts. Compiled only with `--cfg coral_fake_driver`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use random_runs::{Asked, Faults};
use scheduler_run::{alone, hear_all, Pages, Serves, ONE};
use served_session::PAGE;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[path = "support/fill.rs"]
mod fill;
#[path = "support/random_runs.rs"]
mod random_runs;
#[path = "support/scheduler_run.rs"]
mod scheduler_run;
#[path = "support/served_session.rs"]
mod served_session;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

thread_local! {
    static ASKED: Cell<usize> = const { Cell::new(0) };
    /// The blocks of [`LARGE`] bytes and more that are alive.
    static ALIVE: Cell<isize> = const { Cell::new(0) };
}

/// A block of so many bytes is no list of a test's own notes: what the harness writes down of a
/// request or a step is smaller.
const LARGE: usize = 1024;

fn alive(more: isize, l: Layout) {
    if l.size() >= LARGE {
        let _over = ALIVE.try_with(|n| n.set(n.get() + more));
    }
}

struct Counting;

#[allow(
    unsafe_code,
    reason = "a heap that counts what this thread asks of it, and gives what the system's gives"
)]
// SAFETY: every call goes to `System` as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let _over = ASKED.try_with(|n| n.set(n.get() + l.size()));
        alive(1, l);
        // SAFETY: the caller's own promise.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        alive(-1, l);
        // SAFETY: the caller's own promise.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

/// The bytes of the heap that the cache asked for to take in the first page of a request's own
/// tokens, behind a prompt of `rows` tokens from `from` on: 12 more of them fill it.
fn first_own_page(s: &mut Serves, from: u32, rows: u32) -> usize {
    assert_eq!(rows % PAGE, 4, "so that 12 tokens fill a page");
    let before = s.s.kept.len();
    let asked = [Asked {
        at: 0,
        prompt: (from..from + rows).collect(),
        most: PAGE,
        stop: None,
        leaves: None,
        every: 1,
    }];
    let heard = s.all_served(&asked, &Faults::new(), false);
    hear_all(&asked, &heard, [0], "alone");
    // The prompt's full pages in one call or more, then the page that the answer fills.
    let kept = &s.s.kept[before..];
    let pages: usize = kept.iter().map(|k| k.0).sum();
    let last = kept.last().expect("pages went in");
    assert!(
        kept.len() >= 2 && last.0 == 1 && pages == (rows / PAGE) as usize + 1,
        "{kept:?}"
    );
    last.1
}

/// **A page of a request's own tokens costs the same behind 20 tokens as behind 148.** A cache that
/// copies the text asks the heap for 512 bytes more after the longer one. Half of that is let pass,
/// for a list that grows just then.
#[test]
fn a_page_of_own_tokens_costs_the_same_behind_a_long_text() {
    alone(
        "a_page_of_own_tokens_costs_the_same_behind_a_long_text",
        || {
            let mut s = Serves::open(&ONE, Pages::Cached);
            s.s.heap = || ASKED.with(Cell::get);
            let short = first_own_page(&mut s, 20, 20);
            let long = first_own_page(&mut s, 500, 148);
            println!("bytes of the heap: {short} behind 20 tokens, {long} behind 148");
            assert!(
                long < short + 256,
                "{long} bytes behind 148 tokens, {short} behind 20"
            );
            let _went = s.close();
        },
    );
}

/// **No request leaves memory behind**, whether its client reads to the end, leaves with tokens
/// unread, or leaves before it had one: as many large blocks are alive after 400 requests as
/// after 100. A request has a list with room for all that its client may leave unread, and a lock
/// never drops what it holds: a list that stays there is one block for each request, for as long as
/// the server runs.
#[test]
fn four_hundred_requests_leave_as_much_as_one_hundred() {
    alone("four_hundred_requests_leave_as_much_as_one_hundred", || {
        let mut s = Serves::open_unread(&ONE, Pages::OwnedByRequests, |k| k, 400);
        let mut after = |rounds: u32| {
            for n in 0..rounds {
                let leaves = [None, Some(2), Some(0), None];
                let asked: Vec<Asked> = (0u32..4)
                    .zip(leaves)
                    .map(|(i, leaves)| Asked {
                        at: i as usize,
                        prompt: (20 + n * 4 + i..28 + n * 4 + i).collect(),
                        most: 6,
                        stop: None,
                        leaves,
                        every: 1,
                    })
                    .collect();
                let heard = s.all_served(&asked, &Faults::new(), false);
                assert_eq!(heard.len(), 4);
                // The fake driver keeps every call with a copy of what it was given.
                drop(coral_ffi_fakes::recorder::take_calls());
            }
            ALIVE.with(Cell::get)
        };
        let (few, many) = (after(25), after(75));
        println!("large blocks alive: {few} after 100 requests, {many} after 400");
        // Some list of the harness doubles now and then.
        assert!(
            many - few < 30,
            "{few} blocks after 100 requests, {many} after 400"
        );
        let _went = s.close();
    });
}
