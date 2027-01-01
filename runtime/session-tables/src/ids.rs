//! The engine's own number types.
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU64, Ordering};
use vstd::prelude::*;

verus! {

/// One store of the deployment's state: one tensor, or the tensors stored together for each step.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct StoreId(
    /// The store's number in the sealed deployment.
    pub u32,
);

/// A slot of the step table. With the slot's generation it names one live step.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct StepSlot(
    /// The slot's index.
    pub u64,
);

/// **A plan invocation that was submitted**: a submission gives it back, and the calls that ask
/// after one take it. The numbers rise in the order of submission. It is no request's number and
/// no count.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct InvocationId(
    /// The invocation's number in its session.
    pub u64,
);

/// **How far the plan invocations of a session are complete**: each with a number below this one
/// is. Nobody can wait for it: an invocation with this very number may never have been submitted.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct CompletedInvocations(
    /// The number of the first invocation that is not complete.
    pub u64,
);

/// What a store of the session is opened with.
#[derive(Clone, Copy)]
pub struct StoreShape {
    /// Units (pages or slots) of the store.
    pub units: u32,
    /// The first `reserved_pages` units are given to no request, 0 or 1 of them: a kernel loads
    /// them whatever its list says.
    pub reserved_pages: u32,
    /// In how many equal parts, one behind the other, the memory of the units lies: units are given
    /// out from each part in turn. 1: it is one piece.
    pub parts: u32,
    /// Rows of its block table: the most requests of a record.
    pub rows: usize,
    /// Units one row can list.
    pub width: usize,
    /// Cells per unit.
    pub cells: usize,
    /// The block table by which the GPU finds a row's units, by its number among the session's
    /// tables. `None`: the GPU looks none up.
    pub table: Option<usize>,
    /// Whether the passes of plans that only propose keep their positions in this store.
    pub pass_rows: bool,
}

/// **How many units of a store requests can have**: all of its `units` but the `reserved_pages`
/// that it sets aside. Whoever counts what a request may get calls this and does not subtract by
/// itself.
// verus-lint: allow(no-new-open-spec): one difference
pub open spec fn given(units: int, reserved_pages: int) -> int {
    if reserved_pages <= units {
        units - reserved_pages
    } else {
        0
    }
}

/// `given`, worked out.
pub fn count_allocatable_units(units: u64, reserved_pages: u64) -> (n: u64)
    ensures
        n == given(units as int, reserved_pages as int),
{
    units.saturating_sub(reserved_pages)
}

/// The units of each store, and the cells of a unit.
// verus-lint: allow(no-new-open-spec): the session compares it with the stores of its path
pub open spec fn asked_shapes(shapes: Seq<StoreShape>) -> Seq<(nat, nat)> {
    Seq::new(shapes.len(), |t: int| (shapes[t].units as nat, shapes[t].cells as nat))
}

/// A page of the first chain store that the prefix cache has. It is on one mark of the cache alone,
/// so it names the mark.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CachedPageId(
    /// The page's number in the store.
    pub u32,
);

/// The next session's number. `u64::MAX`: all were given. The process has this one counter, and
/// nothing else reads it.
exec static NEXT: AtomicU64 = AtomicU64::new(1);

/// The number of one session. The session's names carry it, so that another session refuses them.
/// The process gives each number once ([`SessionNumber::next`]): nobody can write one down or have
/// it twice, since the field is private and the type has no `Clone`.
///
/// No proof depends on two numbers being different, and none says that they are: proofs compare the
/// ghost names of a session's tables.
///
/// ```compile_fail,E0451
/// use coral_runtime_session_tables::ids::SessionNumber;
/// fn written_down() -> SessionNumber {
///     SessionNumber { number: 7 }
/// }
/// ```
///
/// ```compile_fail,E0308
/// use coral_runtime_session_tables::ids::SessionNumber;
/// fn copied(n: &SessionNumber) -> SessionNumber {
///     n.clone()
/// }
/// ```
pub struct SessionNumber {
    number: u64,
}

impl SessionNumber {
    /// The number.
    pub closed spec fn value(&self) -> u64 {
        self.number
    }

    /// The number, as a session's names carry it.
    pub fn get(&self) -> (n: u64)
        ensures
            n == self.value(),
    {
        self.number
    }

    /// A number that no other session of this process has. `None` for good after the last one,
    /// `u64::MAX - 1`, and `None` too for a call that lost a million races for a number: nothing
    /// panics, and no number comes twice. The serving crate then refuses verified startup by name
    /// (`start`), before a device is asked for anything.
    pub fn next() -> (n: Option<Self>)
        ensures
            n matches Some(n) ==> n.value() < u64::MAX,
    {
        let number = draw(&NEXT)?;
        Some(SessionNumber { number })
    }
}

/// How often one call tries before it gives up: many times more than a process has threads.
const TRIES: u32 = 1_000_000;

/// Takes the next number of `from`, and never starts again at 0: at `u64::MAX` it gives `None` and
/// leaves the counter there.
fn draw(from: &AtomicU64) -> (n: Option<u64>)
    ensures
        n matches Some(n) ==> n < u64::MAX,
{
    // Another thread that takes the number in between sends this one round again. A call that loses
    // every time gets none, as if there were no number left.
    let mut left = TRIES;
    while left > 0
        decreases left,
    {
        let n = from.load(Ordering::Relaxed);
        if n == u64::MAX {
            return None;
        }
        if from.compare_exchange(n, n + 1, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            return Some(n);
        }
        left -= 1;
    }
    None
}

} // verus!
