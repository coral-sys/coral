//! **What lies on the ranges of a device** ([`RangeContents`]): copies that the host has of its own
//! bytes, and arrays that a program gave. [`coral_backend_compiled_ranges`] says whose each byte
//! is, and the arrays' owner has the arrays.
//!
//! **For bytes that only the host has written, the host's copy is the memory.** An argument whose
//! range lies in one such copy is an array of its own, cut out of the copy, of the type that its
//! program names. That array is a copy and owns nothing: it is not laid over the range, two
//! programs may name the same bytes by two types, and it is kept for later launches until an upload
//! writes a byte of it. It is never taken for good.
//!
//! **An array that a program gave is one array**, laid over just its range, and an argument takes
//! it whole.
//!
//! **A byte that nothing was laid over is zero**, for a program and for a readback alike.
//!
//! **A long copy that a program takes whole does not stay on the host.** Once a call that took it
//! has ended without an error, and every call before it, the chips' array is laid in the copy's
//! place. How long is a matter of memory alone ([`HOST_KEEPS`]). After it a part of the array can
//! only be covered, not changed.
//!
//! **Plans of other sizes share their ranges.** What is laid may cover a part of an array, which
//! nobody reads any more. Whoever asks for that array, or for bytes of two, is refused before
//! anything is sent.
//!
//! **A refusal leaves every byte as it was.** It may leave a chip's copy of the host's bytes
//! behind, or have brought the pieces of several uploads together.
use super::words;
use super::stopped::CallStopped;
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use crate::own::view::OwnerView;
use coral_backend_compiled_model::ranges::ToldRanges;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::RangeView;
use coral_backend_compiled_ranges::{LaidId, LaidOver, RangeMap};
use coral_plan_schema::program::ProgramArrayWire;
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

mod copies;
mod copy_moves;
mod early;
mod launch;
mod moves;
mod cut_moves;
mod given_up;
mod names;
mod settle;
mod table;
mod view;

pub(super) use table::{flats_of, Flat};
#[cfg(verus_keep_ghost)]
pub(super) use table::{flats_right, lemma_flat};
use table::LaidTable;

pub(super) use copies::{ReadPlan, Reading};
#[cfg(verus_keep_ghost)]
pub(super) use copies::{brings as read_brings, read_right, PartAsked};
#[cfg(verus_keep_ghost)]
pub(super) use launch::noted::{is_launch, launch_of, launched, LaunchOf, MemoryAt};
pub use early::{EarlyWeights, EarlyZeros, HearsSent, HostHolds, StayedCopy, HOST_HOLDS, HOST_KEEPS};
use early::Early;
use names::ProgramName;
#[cfg(verus_keep_ghost)]
use view::{begun, has_chip};

verus! {

/// The arrays of a value: one for each chip that has some of it, by the chips.
type ChipValues = Vec<(usize, DeviceValue)>;

/// An array that a program gave, or that took the place of a long copy of the host's.
struct LaidArray {
    /// What its program says that it is.
    wire: ProgramArrayWire,
    values: ChipValues,
    /// The program that wrote it. `None`: the host gave its bytes.
    by: Option<ProgramName>,
}

/// Arrays that were cut out of a copy of the host's.
struct CutArray {
    /// The first byte, counted from the start of the copy.
    from: u64,
    wire: ProgramArrayWire,
    values: ChipValues,
}

/// What lies over one range.
enum Laid {
    /// Bytes of the host.
    Host {
        bytes: Vec<u8>,
        /// The arrays that hold what the copy holds now.
        cuts: Vec<CutArray>,
    },
    /// An array.
    Array(LaidArray),
}

/// An address range.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Span {
    at: u64,
    len: u64,
}

/// **What lies on the ranges of a device.**
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub(super) struct RangeContents {
    map: RangeMap,
    /// Every allocation, in the order in which they were asked for.
    allocations: Vec<Span>,
    /// By the numbers of the map.
    laid: LaidTable,
    next: u64,
    /// The long copies that a launch took whole, each with one of the arrays that were cut for it.
    leaving: Vec<Leaving>,
    /// The weights that go to the chips before the first launch.
    early: Early,
    /// Every array that was laid, in the order in which they were, for proofs.
    told: Ghost<ToldRanges>,
}

/// A long copy of the host's that a launch took whole.
#[derive(Clone, Copy)]
struct Leaving {
    copy: LaidId,
    span: Span,
    sent: DeviceValue,
}

/// A copy of the host's that is out of the table.
struct HostCopy {
    bytes: Vec<u8>,
    cuts: Vec<CutArray>,
}

impl RangeContents {
    /// Nothing but zeros on device `dev`.
    pub(super) fn new(dev: Ghost<DeviceId>) -> (r: Self)
        ensures
            r.told() == begun(dev@),
            forall|o: OwnerView| #[trigger] r.wf(o, dev@),
    {
        let ghost empty = begun(dev@);
        let r = RangeContents {
            map: RangeMap::new(),
            allocations: Vec::new(),
            laid: LaidTable::new(),
            next: 0,
            leaving: Vec::new(),
            early: Early::new(HOST_KEEPS, None),
            told: Ghost(empty),
        };
        proof {
            assert(r.told() == empty);
            assert forall|o: OwnerView| #[trigger] r.wf(o, dev@) by {
                r.lemma_begun(o);
            }
        }
        r
    }
}

impl Span {
    /// Whether the two share a byte. Both lie in an allocation, so their ends fit.
    fn meets(self, other: Span) -> (r: bool)
        requires
            self.at + self.len <= u64::MAX && other.at + other.len <= u64::MAX,
        ensures
            r == (self.at < other.at + other.len && other.at < self.at + self.len),
    {
        self.at < other.at + other.len && other.at < self.at + self.len
    }
}

/// What must be there. If it is not, this backend lost track of an array, and the device ends.
fn lost<T>(it: Option<T>) -> (r: Result<T, CallStopped>)
    ensures
        it matches Some(x) ==> r == Ok::<T, CallStopped>(x),
        it is None ==> (r matches Err(why) && why.lost_it()),
{
    match it {
        Some(x) => Ok(x),
        None => Err(CallStopped::lost(words::LOST_ARRAY)),
    }
}

fn refused<T>(why: &'static str) -> (r: Result<T, CallStopped>)
    ensures
        r matches Err(why) && !why.lost_it(),
{
    Err(CallStopped::Refused(why))
}

impl RangeContents {
    /// The same but for the table.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    spec fn same_but_table(&self, m: &RangeContents) -> bool {
        self.told() == m.told() && self.map@ == m.map@ && self.next == m.next
    }

    /// A number for what is laid next. When none is left the device ends.
    fn number(&mut self) -> (r: Result<LaidId, CallStopped>)
        ensures
            r matches Ok(id) ==> old(self).next < id.0 && final(self).next == id.0,
            r matches Err(why) ==> why.lost_it(),
            final(self).laid@ == old(self).laid@ && final(self).map@ == old(self).map@,
            final(self).told() == old(self).told(),
    {
        let Some(next) = self.next.checked_add(1) else {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        };
        self.next = next;
        Ok(LaidId(next))
    }

    /// The host's copy with this number, for a change of it. [`put_back`](Self::put_back) follows
    /// on every way out.
    fn take_copy(&mut self, id: LaidId) -> (r: Result<HostCopy, CallStopped>)
        ensures
            r matches Ok(copy) ==> old(self).laid@.contains_key(id.0) && old(self).laid@[id.0] == (
            Laid::Host { bytes: copy.bytes, cuts: copy.cuts }) && final(self).laid@ == old(
                self,
            ).laid@.remove(id.0) && final(self).laid.had_copy(id.0),
            r matches Err(why) ==> why.lost_it() && final(self).laid@ == old(self).laid@,
            final(self).same_but_table(old(self)),
    {
        if !matches!(self.laid.get(&id.0), Some(Laid::Host { .. })) {
            return Err(CallStopped::lost(words::LOST_ARRAY));
        }
        match self.laid.remove(&id.0) {
            Some(Laid::Host { bytes, cuts }) => Ok(HostCopy { bytes, cuts }),
            _ => Err(CallStopped::lost(words::LOST_ARRAY)),
        }
    }

    fn put_back(&mut self, id: LaidId, copy: HostCopy)
        requires
            old(self).laid.had_copy(id.0),
        ensures
            final(self).laid@ == old(self).laid@.insert(
                id.0,
                Laid::Host { bytes: copy.bytes, cuts: copy.cuts },
            ),
            final(self).same_but_table(old(self)),
    {
        self.laid.put_copy(id.0, copy.bytes, copy.cuts);
    }
}

/// The same format, lengths and place.
fn copy_of(array: &ProgramArrayWire) -> (r: ProgramArrayWire)
    ensures
        r.element == array.element && r.place == array.place && r.shape@ == array.shape@,
{
    let shape = array.shape.clone();
    proof {
        assert(shape@ =~= array.shape@);
    }
    ProgramArrayWire { element: array.element, shape, place: array.place }
}

/// The array of a value that chip `chip` has.
fn on_chip(values: &ChipValues, chip: usize) -> (r: Option<DeviceValue>)
    ensures
        r matches Some(x) ==> exists|k: int|
            0 <= k < values@.len() && #[trigger] values@[k] == (chip, x),
        r is None ==> !has_chip(values@, chip as int),
{
    let mut i: usize = 0;
    while i < values.len()
        invariant
            i <= values@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] values@[k]).0 != chip,
        decreases values@.len() - i,
    {
        let (on, value) = values[i];
        if on == chip {
            assert(values@[i as int] == (chip, value));
            return Some(value);
        }
        i += 1;
    }
    proof {
        reveal(has_chip);
    }
    None
}

impl RangeContents {
    /// A new range of `len` bytes. The device is not asked: an array has memory once there is one.
    pub(super) fn alloc(&mut self, len: u64) -> (r: Option<u64>)
        ensures
            r matches Some(at) ==> {
                let had = old(self).told();
                &&& at % 256 == 0
                &&& forall|i: int|
                    0 <= i < had.map.allocations.len() ==> (#[trigger] had.map.allocations[i]).0
                        + had.map.allocations[i].1 <= at
                &&& final(self).told() == (ToldRanges {
                    map: RangeView {
                        allocations: had.map.allocations.push((at as int, len as int)),
                        ..had.map
                    },
                    ..had
                })
            },
            r is None ==> final(self).told() == old(self).told(),
            forall|o: OwnerView, dev: DeviceId| #[trigger]
                old(self).wf(o, dev) ==> final(self).wf(o, dev),
    {
        let given = match self.map.alloc(len) {
            Ok(at) => {
                self.allocations.push(Span { at, len });
                Some(at)
            },
            Err(_) => None,
        };
        proof {
            assert forall|o: OwnerView, dev: DeviceId| #[trigger] old(self).wf(o, dev) implies {
                self.wf(o, dev)
            } by {
                old(self).lemma_allocated(self, o, dev);
            }
        }
        given
    }

    /// Whether `id` was laid over just this range, and every byte of it is still its own.
    fn is_whole(&self, span: Span, id: LaidId) -> (r: bool)
        ensures
            r == self.map@.is_whole(span.at as int, span.len as int, id),
    {
        proof {
            // An array with all of the range has its first byte.
            assert forall|x: LaidId| #[trigger]
                self.map@.is_whole(span.at as int, span.len as int, x) implies span.len > 0
                && self.map@.of.contains_key(span.at as int) && self.map@.of[span.at as int].id
                == x by {
                reveal(RangeView::is_whole);
                assert(self.map@.of.contains_key(span.at as int));
            }
        }
        match self.map.whole(span.at, span.len) {
            LaidOver::One(own) => {
                proof {
                    assert(own.0 == id.0 ==> own == id);
                }
                own.0 == id.0
            },
            LaidOver::Nothing => false,
            LaidOver::Short => {
                proof {
                    reveal(RangeView::is_whole);
                }
                false
            },
            LaidOver::Mixed => false,
        }
    }
}

} // verus!
