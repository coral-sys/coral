//! **Which values a step empties**, by the arrays that its program takes for good, in the order of
//! the request: chip by chip, and argument by argument. For proofs alone.
#[cfg(verus_keep_ghost)]
use super::super::super::calls::given::*;
#[cfg(verus_keep_ghost)]
use super::super::super::decide::may::*;
#[cfg(verus_keep_ghost)]
use super::super::super::view::is_donated;
#[cfg(verus_keep_ghost)]
use super::super::super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::super::super::view::{OwnerView, ValueView};
#[cfg(verus_keep_ghost)]
use super::super::super::words::StepRequest;
use vstd::prelude::*;

verus! {

/// **`now` are the values `had`, but that those named hold nothing.** Each of them held something,
/// and none is named twice.
#[verifier::opaque]
pub(crate) open spec fn emptied(
    had: IMap<DeviceValue, ValueView>,
    now: IMap<DeviceValue, ValueView>,
    names: Seq<DeviceValue>,
) -> bool {
    &&& names.no_duplicates()
    &&& forall|k: int|
        0 <= k < names.len() ==> had.contains_key(#[trigger] names[k])
            && had[names[k]].bytes is Some
    &&& forall|x: DeviceValue| #[trigger] now.contains_key(x) <==> had.contains_key(x)
    &&& forall|x: DeviceValue| #[trigger]
        had.contains_key(x) ==> now[x] == if names.contains(x) {
            ValueView { bytes: None, ..had[x] }
        } else {
            had[x]
        }
}

/// Nothing is taken yet.
pub(crate) proof fn lemma_none_emptied(had: IMap<DeviceValue, ValueView>)
    ensures
        emptied(had, had, Seq::empty()),
{
    reveal(emptied);
}

/// One more value gives its array.
pub(crate) proof fn lemma_one_emptied(
    had: IMap<DeviceValue, ValueView>,
    now: IMap<DeviceValue, ValueView>,
    names: Seq<DeviceValue>,
    x: DeviceValue,
)
    requires
        emptied(had, now, names),
        now.contains_key(x),
        now[x].bytes is Some,
    ensures
        had.contains_key(x),
        had[x] == now[x],
        emptied(had, now.insert(x, ValueView { bytes: None, ..now[x] }), names.push(x)),
{
    reveal(emptied);
    assert(had.contains_key(x));
    assert(!names.contains(x));
    let more = names.push(x);
    let then = now.insert(x, ValueView { bytes: None, ..now[x] });
    assert forall|y: DeviceValue| #[trigger] had.contains_key(y) implies then[y]
        == if more.contains(y) {
        ValueView { bytes: None, ..had[y] }
    } else {
        had[y]
    } by {
        if names.contains(y) {
            let k = names.index_of(y);
            assert(more[k] == y);
        }
        if y == x {
            assert(more[names.len() as int] == y);
        }
        if more.contains(y) && y != x {
            let k = more.index_of(y);
            assert(names[k] == y);
        }
    }
}

/// The first of the emptied values got back what it had.
pub(crate) proof fn lemma_one_back(
    had: IMap<DeviceValue, ValueView>,
    now: IMap<DeviceValue, ValueView>,
    names: Seq<DeviceValue>,
)
    requires
        emptied(had, now, names),
        names.len() > 0,
    ensures
        had.contains_key(names[0]),
        now.contains_key(names[0]),
        had[names[0]].bytes is Some,
        now[names[0]] == (ValueView { bytes: None, ..had[names[0]] }),
        emptied(had, now.insert(names[0], had[names[0]]), names.skip(1)),
{
    reveal(emptied);
    let x = names[0];
    assert(names.contains(x));
    let left = names.skip(1);
    assert forall|y: DeviceValue| #[trigger] left.contains(y) == (names.contains(y) && y != x) by {
        if left.contains(y) {
            let k = left.index_of(y);
            assert(names[k + 1] == y);
        }
        if names.contains(y) && y != x {
            let k = names.index_of(y);
            assert(left[k - 1] == y);
        }
    }
    assert forall|k: int| 0 <= k < left.len() implies had.contains_key(#[trigger] left[k])
        && had[left[k]].bytes is Some by {
        assert(left[k] == names[k + 1]);
    }
    assert(left.no_duplicates());
}

/// With none left, all is as it was.
pub(crate) proof fn lemma_all_back(
    had: IMap<DeviceValue, ValueView>,
    now: IMap<DeviceValue, ValueView>,
)
    requires
        emptied(had, now, Seq::empty()),
    ensures
        now == had,
{
    reveal(emptied);
    assert(now =~= had);
}

/// What stands in the list is an argument that is taken for good.
proof fn lemma_donated_from(r: StepRequest, donated: Seq<bool>, c: int, i: int, x: DeviceValue)
    requires
        0 <= c <= r.chips@.len(),
        0 <= i,
        c < r.chips@.len() ==> i <= r.chips@[c].takes@.len(),
        c == r.chips@.len() ==> i == 0,
        for_good(r, donated, c, i).contains(x),
    ensures
        exists|c2: int, i2: int|
            0 <= c2 < r.chips@.len() && 0 <= i2 < r.chips@[c2].takes@.len()
                && #[trigger] r.chips@[c2].takes@[i2] == x && donated[i2],
    decreases c, i,
{
    let all = for_good(r, donated, c, i);
    if i > 0 {
        let had = for_good(r, donated, c, i - 1);
        if donated[i - 1] && r.chips@[c].takes@[i - 1] == x {
        } else {
            let k = all.index_of(x);
            assert(had[k] == x);
            lemma_donated_from(r, donated, c, i - 1, x);
        }
    } else if c > 0 {
        lemma_donated_from(r, donated, c - 1, r.chips@[c - 1].takes@.len() as int, x);
    }
}

/// **The list has just the values that `is_donated` names.**
pub(crate) proof fn lemma_all_donated(v: OwnerView, r: StepRequest)
    ensures
        forall|x: DeviceValue| #[trigger]
            all_for_good(r, asked_of(v, r).donated).contains(x) <==> is_donated(v, r, x),
{
    reveal(is_donated);
    let d = asked_of(v, r).donated;
    assert forall|x: DeviceValue| #[trigger]
        all_for_good(r, d).contains(x) <==> is_donated(v, r, x) by {
        if all_for_good(r, d).contains(x) {
            lemma_donated_from(r, d, r.chips@.len() as int, 0, x);
        }
        if is_donated(v, r, x) {
            let (c, i) = choose|c: int, i: int|
                0 <= c < r.chips@.len() && 0 <= i < r.chips@[c].takes@.len()
                    && #[trigger] r.chips@[c].takes@[i] == x && d[i];
            lemma_next_for_good(r, d, c, i);
        }
    }
}

/// **What is only lent stays as it was**, while what is taken for good leaves.
pub(crate) proof fn lemma_lent_stays(
    v: OwnerView,
    now: IMap<DeviceValue, ValueView>,
    r: StepRequest,
    c: int,
    i: int,
)
    requires
        may_send(v, r),
        emptied(v.values, now, all_for_good(r, asked_of(v, r).donated)),
        has_argument(r, c, i),
        !asked_of(v, r).donated[i],
    ensures
        now.contains_key(r.chips@[c].takes@[i]),
        now[r.chips@[c].takes@[i]] == v.values[r.chips@[c].takes@[i]],
{
    let d = asked_of(v, r).donated;
    let x = r.chips@[c].takes@[i];
    lemma_argument(v, r, c, i);
    if all_for_good(r, d).contains(x) {
        lemma_donated_from(r, d, r.chips@.len() as int, 0, x);
        let (c2, i2) = choose|c2: int, i2: int|
            0 <= c2 < r.chips@.len() && 0 <= i2 < r.chips@[c2].takes@.len()
                && #[trigger] r.chips@[c2].takes@[i2] == x && d[i2];
        lemma_donated_once(v, r, (c2, i2), (c, i));
    }
    reveal(emptied);
}

} // verus!
