//! **That a copy has arrived, for proofs.** The driver says two things of a copy to a chip: which
//! array was sent (`CallMade::Sent`), and, by the array's own event, that this very call has ended
//! (`CallMade::Ended`). `arrived` is both together, of one value of the owner. Only this lets the
//! host's bytes of a value go, whatever took the value meanwhile.
//!
//! The owner keeps which copies were begun and how many of them were seen over ([`Brought`]). They
//! are seen over in their order.
#[cfg(verus_keep_ghost)]
use super::held::state::HeldView;
#[cfg(verus_keep_ghost)]
use super::held::Arrival;
#[cfg(verus_keep_ghost)]
use super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::line::{line_right, LineView};
#[cfg(verus_keep_ghost)]
use super::view::{went_on, OwnerView};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_backend_compiled_model::calls::ChipBytes;
use vstd::prelude::*;

verus! {

/// A copy to a chip.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read only by specifications"))]
pub ghost struct SentCopy {
    /// The driver's call.
    pub call: int,
    /// What it brings.
    pub array: ChipBytes,
}

/// Every copy that was begun, in that order, and how many of them were seen over: the first ones.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read only by specifications"))]
pub ghost struct Brought {
    /// All of them.
    pub all: Seq<SentCopy>,
    /// How many were seen over.
    pub seen: int,
}

impl Brought {
    /// None was begun.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn none() -> Brought {
        Brought { all: Seq::empty(), seen: 0 }
    }

    /// One more was begun.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn and(self, one: SentCopy) -> Brought {
        Brought { all: self.all.push(one), ..self }
    }

    /// The next one was seen over.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn one_over(self) -> Brought {
        Brought { seen: self.seen + 1, ..self }
    }
}

/// **The list of copies is right by the calls of the driver**: each is a call that sent that array,
/// no call is there twice, and those that were not seen over are the ones that the line waits for
/// (`copies`).
#[verifier::opaque]
pub open spec fn brought_right(calls: Seq<CallMade>, copies: Seq<int>, b: Brought) -> bool {
    &&& 0 <= b.seen <= b.all.len() && copies.len() == b.all.len() - b.seen
    &&& forall|i: int| 0 <= i < copies.len() ==> #[trigger] copies[i] == b.all[b.seen + i].call
    &&& forall|n: int|
        0 <= n < b.all.len() ==> 0 <= (#[trigger] b.all[n]).call < calls.len()
            && calls[b.all[n].call] == (CallMade::Sent { array: b.all[n].array })
    &&& forall|m: int, n: int|
        0 <= m < n < b.all.len() ==> (#[trigger] b.all[m]).call < (#[trigger] b.all[n]).call
}

/// What a value says of its array's arrival is right by the list: the copy that it names brings
/// that very array.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn way_right(a: Arrival, array: ChipBytes, b: Brought) -> bool {
    a matches Arrival::Sent { nth } ==> nth < b.all.len() && b.all[nth as int].array == array
}

/// **A copy of what value `x` holds was seen over**, by what the owner holds.
#[verifier::opaque]
pub open spec fn has_arrived(h: HeldView, x: DeviceValue) -> bool {
    &&& h.values.contains_key(x) && h.values[x].bytes is Some
    &&& exists|n: int|
        0 <= n < h.line.brought.seen && n < h.line.brought.all.len() && (
        #[trigger] h.line.brought.all[n]).array == held_as(h.values[x])
}

/// A value's array.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn held_as(v: super::view::ValueView) -> ChipBytes {
    ChipBytes { chip: v.chip, kind: v.kind, bytes: v.bytes->0 }
}

/// **What value `x` holds is on its chip, by the driver's own word**: one of its calls sent just
/// this array to that chip, and the array's own event said that this call has ended.
#[verifier::opaque]
pub open spec fn arrived(v: OwnerView, x: DeviceValue) -> bool {
    &&& v.values.contains_key(x) && v.values[x].bytes is Some
    &&& exists|p: int|
        0 <= p < v.calls.len() && (#[trigger] v.calls[p]) == (CallMade::Sent {
            array: held_as(v.values[x]),
        }) && call_ended(v.calls, p)
}

/// **From the owner's list to the driver's word.**
pub proof fn lemma_has_arrived(calls: Seq<CallMade>, h: HeldView, x: DeviceValue)
    requires
        line_right(calls, h.line),
        has_arrived(h, x),
    ensures
        arrived(h.owner(true, calls), x),
{
    reveal(line_right);
    reveal(super::line::none_forgotten);
    reveal(brought_right);
    reveal(has_arrived);
    reveal(arrived);
    let b = h.line.brought;
    let n = choose|n: int|
        0 <= n < b.seen && n < b.all.len() && (#[trigger] b.all[n]).array == held_as(h.values[x]);
    let p = b.all[n].call;
    assert(calls[p] is Sent);
    if h.line.copies.contains(p) {
        let i = choose|i: int| 0 <= i < h.line.copies.len() && h.line.copies[i] == p;
        assert(b.all[b.seen + i].call == p);
        assert(b.all[n].call < b.all[b.seen + i].call);
    }
    assert(call_ended(calls, p));
}

/// What has arrived has arrived, whatever the driver is asked afterwards.
pub proof fn lemma_arrived_stays(
    v: OwnerView,
    v2: OwnerView,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        went_on(v, v2, file_did),
    ensures
        forall|x: DeviceValue| #[trigger] arrived(v, x) ==> arrived(v2, x),
{
    reveal(arrived);
    reveal(quiet);
    let more = v2.calls.skip(v.calls.len() as int);
    assert(v2.calls =~= v.calls + more);
    lemma_calls_grew(v.calls, more);
    assert forall|x: DeviceValue| #[trigger] arrived(v, x) implies arrived(v2, x) by {
        let p = choose|p: int|
            0 <= p < v.calls.len() && (#[trigger] v.calls[p]) == (CallMade::Sent {
                array: held_as(v.values[x]),
            }) && call_ended(v.calls, p);
        assert(v2.calls[p] == v.calls[p]);
    }
}

/// One more call of another kind, or none, leaves the list right.
pub proof fn lemma_brought_stays(calls: Seq<CallMade>, c: CallMade, copies: Seq<int>, b: Brought)
    requires
        brought_right(calls, copies, b),
    ensures
        brought_right(calls.push(c), copies, b),
{
    reveal(brought_right);
}

/// One more copy began.
pub proof fn lemma_brought_more(
    calls: Seq<CallMade>,
    array: ChipBytes,
    copies: Seq<int>,
    b: Brought,
)
    requires
        brought_right(calls, copies, b),
    ensures
        brought_right(
            calls.push(CallMade::Sent { array }),
            copies.push(calls.len() as int),
            b.and(SentCopy { call: calls.len() as int, array }),
        ),
{
    reveal(brought_right);
}

/// The first of those that the line waits for was seen over.
pub proof fn lemma_brought_over(calls: Seq<CallMade>, c: CallMade, copies: Seq<int>, b: Brought)
    requires
        brought_right(calls, copies, b),
        copies.len() > 0,
    ensures
        brought_right(calls.push(c), copies.drop_first(), b.one_over()),
{
    reveal(brought_right);
    let (left, b2) = (copies.drop_first(), b.one_over());
    assert forall|i: int| 0 <= i < left.len() implies #[trigger] left[i] == b2.all[b2.seen
        + i].call by {
        assert(left[i] == copies[i + 1]);
    }
}

} // verus!
