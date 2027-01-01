//! **New values of the owner's**, as lemmas over its view: what a value on the chips is while it is
//! made ([`each_holds`], [`added`]), and that nothing is left of it once it is given up again.
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::{with_value, DeviceValue};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramArrayWire;
use vstd::prelude::*;

verus! {

/// Each array of the list holds the bytes `all`, on a chip that has the value `w`.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn each_holds(
    o: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    all: Seq<u8>,
) -> bool {
    forall|k: int|
        0 <= k < values.len() ==> (#[trigger] values[k]).0 < o.chips && chips_of(
            w.place,
            o.chips,
        ).contains(values[k].0 as int) && o.values.contains_key(values[k].1)
            && o.values[values[k].1] == (ValueView {
            chip: values[k].0 as int,
            kind: kind_of(w),
            bytes: Some(all),
        })
}

/// **The owner has the values of the list more than before**, each of them new and in the list
/// once. All else is as it was, but for the calls.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn added(
    v: OwnerView,
    v2: OwnerView,
    values: Seq<(usize, DeviceValue)>,
) -> bool {
    &&& v2 == (OwnerView { values: v2.values, calls: v2.calls, ..v })
    &&& forall|x: DeviceValue| #[trigger]
        v.values.contains_key(x) ==> v2.values.contains_key(x) && v2.values[x] == v.values[x]
    &&& forall|x: DeviceValue| #[trigger]
        v2.values.contains_key(x) ==> v.values.contains_key(x) || listed(values).contains(x)
    &&& forall|k: int|
        0 <= k < values.len() ==> v2.values.contains_key((#[trigger] values[k]).1)
            && !v.values.contains_key(values[k].1)
    &&& forall|j: int, k: int|
        0 <= j < k < values.len() ==> (#[trigger] values[j]).1 != (#[trigger] values[k]).1
}

/// No value yet.
pub(in crate::seam::memory) proof fn lemma_added_none(v: OwnerView)
    ensures
        added(v, v, Seq::empty()),
{
    reveal(added);
}

/// One more value, which the owner did not have.
pub(in crate::seam::memory) proof fn lemma_added_one(
    v: OwnerView,
    v2: OwnerView,
    values: Seq<(usize, DeviceValue)>,
    own: (usize, DeviceValue),
    of: ValueView,
)
    requires
        added(v, v2, values),
        !v2.values.contains_key(own.1),
    ensures
        added(v, with_value(v2, own.1, of), values.push(own)),
{
    reveal(added);
    let (v3, more) = (with_value(v2, own.1, of), values.push(own));
    assert forall|x: DeviceValue| #[trigger]
        v3.values.contains_key(x) implies v.values.contains_key(x) || listed(more).contains(x) by {
        reveal(listed);
        if x == own.1 {
            assert(more[values.len() as int].1 == x);
        } else if !v.values.contains_key(x) {
            assert(v2.values.contains_key(x));
            let k = choose|k: int| 0 <= k < values.len() && (#[trigger] values[k]).1 == x;
            assert(more[k].1 == x);
        }
    }
}

/// The last value of the list gets its bytes.
pub(in crate::seam::memory) proof fn lemma_added_set(
    v: OwnerView,
    v2: OwnerView,
    values: Seq<(usize, DeviceValue)>,
    of: ValueView,
)
    requires
        added(v, v2, values),
        values.len() > 0,
    ensures
        added(v, with_value(v2, values.last().1, of), values),
{
    reveal(added);
    let x = values[values.len() - 1].1;
    assert(!v.values.contains_key(x) && v2.values.contains_key(x));
}

/// Calls that changed no value change nothing of this.
pub(in crate::seam::memory) proof fn lemma_added_calls(
    v: OwnerView,
    v2: OwnerView,
    v3: OwnerView,
    values: Seq<(usize, DeviceValue)>,
)
    requires
        added(v, v2, values),
        v3 == (OwnerView { calls: v3.calls, ..v2 }),
    ensures
        added(v, v3, values),
{
    reveal(added);
}

/// **Once the values of the list are gone, the owner has the values that it had.**
pub(in crate::seam::memory) proof fn lemma_added_gone(
    v: OwnerView,
    v2: OwnerView,
    v3: OwnerView,
    values: Seq<(usize, DeviceValue)>,
)
    requires
        added(v, v2, values),
        gave_up(v2, v3, listed(values)),
        none_left(v3, listed(values)),
    ensures
        v3 == (OwnerView { calls: v3.calls, ..v }),
{
    reveal(added);
    reveal(gave_up);
    reveal(none_left);
    assert forall|x: DeviceValue| #[trigger]
        v3.values.contains_key(x) == v.values.contains_key(x) by {
        if v.values.contains_key(x) {
            assert(v2.values.contains_key(x));
            assert(!listed(values).contains(x)) by {
                reveal(listed);
            }
        } else if v3.values.contains_key(x) {
            assert(v2.values.contains_key(x));
            assert(listed(values).contains(x));
        }
    }
    assert(v3.values =~= v.values);
}

/// **An array more that holds the bytes.** The owner got it as a new value, and then its bytes.
pub(in crate::seam::memory) proof fn lemma_one_more(
    v: OwnerView,
    v2: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    all: Seq<u8>,
    own: (usize, DeviceValue),
)
    requires
        each_holds(v, w, values, all),
        !v.values.contains_key(own.1),
        own.0 < v.chips && chips_of(w.place, v.chips).contains(own.0 as int),
        v2 == with_value(
            v,
            own.1,
            ValueView { chip: own.0 as int, kind: kind_of(w), bytes: Some(all) },
        ),
    ensures
        each_holds(v2, w, values.push(own), all),
{
    reveal(each_holds);
    let more = values.push(own);
    assert forall|k: int| 0 <= k < more.len() implies (#[trigger] more[k]).0 < v2.chips && chips_of(
        w.place,
        v2.chips,
    ).contains(more[k].0 as int) && v2.values.contains_key(more[k].1) && v2.values[more[k].1] == (
    ValueView { chip: more[k].0 as int, kind: kind_of(w), bytes: Some(all) }) by {
        if k < values.len() {
            assert(more[k] == values[k]);
        }
    }
}

/// **The whole value**: an array for each chip that has it, in the order of the chips.
pub(in crate::seam::memory) proof fn lemma_all_hold(
    o: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    all: Seq<u8>,
)
    requires
        is_whole(w.place),
        each_holds(o, w, values, all),
        forall|j: int, k: int|
            0 <= j < k < values.len() ==> (#[trigger] values[j]).0 < (#[trigger] values[k]).0,
        forall|c: int|
            0 <= c < o.chips && #[trigger] chips_of(w.place, o.chips).contains(c) ==> has_chip(
                values,
                c,
            ),
    ensures
        values_hold(o, w, values, all),
{
    reveal(each_holds);
    reveal(values_hold);
}

} // verus!
