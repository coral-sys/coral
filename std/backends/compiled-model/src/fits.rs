//! **A program's data and the event that launches it speak of the same bytes** (`fits`). It is
//! checked as a server starts, for each launch of each plan, and is no belief.
//!
//! What stays believed of the data is that it is what the program's text says (`program_right`):
//! two arguments whose arrays are alike may stand under each other's slot, and this statement holds
//! of both.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
use vstd::prelude::*;

verus! {

/// The bytes of port `port` where a launch that received `words` lays it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn port_bytes(port: ProgramPort, words: Seq<SlotWord>) -> ISet<Addr> {
    match words[port.slot] {
        SlotWord::Ptr(Some(a)) => byte_range(a, port.len),
        _ => ISet::empty(),
    }
}

/// Slot `s` is that of argument `i`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn takes_slot(p: ProgramData, s: int, i: int) -> bool {
    0 <= i < p.takes.len() && p.takes[i].slot == s
}

/// Slot `s` is that of the new result `r`: one that comes back in no argument's place.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn gives_slot(p: ProgramData, s: int, r: int) -> bool {
    0 <= r < p.gives.len() && p.in_place[r] is None && p.gives[r].slot == s
}

/// Slot `s` is that of an argument or of a new result.
#[verifier::opaque]
pub open spec fn slot_named(p: ProgramData, s: int) -> bool {
    ||| exists|i: int| #[trigger] takes_slot(p, s, i)
    ||| exists|r: int| #[trigger] gives_slot(p, s, r)
}

/// **Each pointer of the launch is one thing to the program**, an argument or the place of a new
/// result, and the program names no other slot. The launch has pointers alone.
#[verifier::opaque]
pub open spec fn slots_named(p: ProgramData, l: Launch) -> bool {
    &&& forall|s: int| 0 <= s < l.slots.len() ==> #[trigger] l.slots[s] is Ptr
    &&& forall|s: int| 0 <= s < l.slots.len() ==> #[trigger] slot_named(p, s)
    &&& forall|i: int, s: int| #[trigger] takes_slot(p, s, i) ==> 0 <= s < l.slots.len()
    &&& forall|r: int, s: int| #[trigger] gives_slot(p, s, r) ==> 0 <= s < l.slots.len()
    &&& forall|s: int, i: int, i2: int| #[trigger]
        takes_slot(p, s, i) && #[trigger] takes_slot(p, s, i2) ==> i == i2
    &&& forall|s: int, r: int, r2: int| #[trigger]
        gives_slot(p, s, r) && #[trigger] gives_slot(p, s, r2) ==> r == r2
    &&& forall|s: int, i: int, r: int| #[trigger]
        takes_slot(p, s, i) ==> !#[trigger] gives_slot(p, s, r)
}

/// Every byte that the event may read lies in an argument.
#[verifier::opaque]
pub open spec fn reads_taken(p: ProgramData, e: AtomicEvent, args: Args, m: Mem) -> bool {
    let words = received(e.launches[0], args, m);
    forall|x: Addr| #[trigger]
        views_footprint(m, args, e.reads).contains(x) ==> exists|i: int|
            0 <= i < p.takes.len() && port_bytes(#[trigger] p.takes[i], words).contains(x)
}

/// Every byte that the event may write lies in a result.
#[verifier::opaque]
pub open spec fn writes_given(p: ProgramData, e: AtomicEvent, args: Args, m: Mem) -> bool {
    let words = received(e.launches[0], args, m);
    forall|x: Addr| #[trigger]
        views_write_bytes(m, args, e.writes).contains(x) ==> exists|r: int|
            0 <= r < p.gives.len() && port_bytes(#[trigger] p.gives[r], words).contains(x)
}

/// Every byte of a new result is one that the event may write.
#[verifier::opaque]
pub open spec fn new_written(p: ProgramData, e: AtomicEvent, args: Args, m: Mem) -> bool {
    let words = received(e.launches[0], args, m);
    forall|r: int, x: Addr|
        0 <= r < p.gives.len() && p.in_place[r] is None && #[trigger] port_bytes(
            p.gives[r],
            words,
        ).contains(x) ==> views_write_bytes(m, args, e.writes).contains(x)
}

/// **A result shares a byte with nothing else of its launch**: with no other result, and with no
/// argument but the one that it comes back in place of. All that the event may read lies in
/// arguments (`reads_taken`), so it reads nothing where a new result will lie: what stood there
/// before is gone once the program has begun.
#[verifier::opaque]
pub open spec fn results_apart(p: ProgramData, e: AtomicEvent, args: Args, m: Mem) -> bool {
    let words = received(e.launches[0], args, m);
    &&& forall|r: int, i: int|
        #![trigger p.gives[r], p.takes[i]]
        0 <= r < p.gives.len() && 0 <= i < p.takes.len() && p.in_place[r] != Some(i) ==> port_bytes(
            p.gives[r],
            words,
        ).disjoint(port_bytes(p.takes[i], words))
    &&& forall|r: int, s: int|
        #![trigger p.gives[r], p.gives[s]]
        0 <= s < r < p.gives.len() ==> port_bytes(p.gives[r], words).disjoint(
            port_bytes(p.gives[s], words),
        )
}

/// **Program `p` is of the form that event `e` of plan `q` asks**: the event is one launch, of the
/// text of `p`; the launch's pointers are what the program takes and gives; and whatever the
/// invocation's arguments and the memory at the launch are, if the event's facts about whole
/// numbers hold there, the arrays under those pointers have every byte that the event may read, and
/// the results are just the bytes that it may write, but for what comes back in place.
///
/// Without those facts it would be false of attention: a word of the page table says which page is
/// read, and only a fact says that the word is a page.
#[verifier::opaque]
pub open spec fn fits(d: Deployment, q: nat, p: ProgramData, e: AtomicEvent) -> bool {
    &&& e.launches.len() == 1 && e.launches[0].digest == p.text
    &&& slots_named(p, e.launches[0])
    &&& forall|args: Args, m: Mem| #[trigger]
        args_ok(d, q, args) && #[trigger] ints_hold(e.int_pre, m, args) ==> {
            &&& reads_taken(p, e, args, m)
            &&& writes_given(p, e, args, m)
            &&& new_written(p, e, args, m)
            &&& results_apart(p, e, args, m)
        }
}

} // verus!
