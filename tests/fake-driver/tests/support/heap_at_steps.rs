//! **How often the thread of the steps asks the heap, step by step** ([`Counting`], [`watch`]):
//! each request for memory of the program and of the libraries that it is built with; those that a
//! C library makes by itself are left out. The fake GPU says when a step is launched, on the thread
//! that launches it, so no other thread's requests are in the numbers.
use coral_ffi_fakes::bodies::{give_body, Launched};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, PoisonError};

/// The sampler's symbol in the H100's kernel table: each step launches it once.
const SAMPLER: &str = "coral_sample_bf16";

thread_local! {
    /// The requests of this thread.
    static ASKED: Cell<u64> = const { Cell::new(0) };
}
/// What [`ASKED`] was at each launch of the sampler.
static ASKED_AT_LAUNCH: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The system's allocator, with a count for each thread.
pub struct Counting;

fn count() {
    // A thread that ends may ask after its own values are gone. Such a request is left out.
    let _ended = ASKED.try_with(|n| n.set(n.get() + 1));
}

// SAFETY: each call goes to the system's allocator as it came. The count asks for no memory: the thread's own value needs neither memory nor a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's own promise.
        unsafe { System.alloc(l) }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count();
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        count();
        // SAFETY: as above.
        unsafe { System.realloc(p, l, size) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(p, l) }
    }
}

/// The requests of the thread that asks this.
pub fn asked() -> u64 {
    ASKED.get()
}

/// From now on each step's launch notes how often its thread has asked.
pub fn watch() {
    fn note(_: &Launched<'_>) -> Result<(), String> {
        let asked = ASKED.get();
        ASKED_AT_LAUNCH
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(asked);
        Ok(())
    }
    give_body(SAMPLER, note);
}

/// What stands before the numbers in the line of [`told`].
pub const HEAD: &str = "heap requests at each step: ";

/// The numbers of all steps, on one line.
pub fn told() -> String {
    let at: Vec<String> = ASKED_AT_LAUNCH
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .map(u64::to_string)
        .collect();
    format!("{HEAD}{}", at.join(" "))
}
