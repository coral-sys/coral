//! **What a request was found to be so far** ([`Named`], one for each place of a value), and that
//! each argument and result that is looked at keeps it true.
//!
//! The arguments before argument `at` of chip `chip` are all of the chips before it, and the first
//! `at` of its own; the results likewise.
#[cfg(verus_keep_ghost)]
use super::super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use super::super::words::{ResultGoes, StepRequest};
#[cfg(verus_keep_ghost)]
use super::may::*;
use vstd::prelude::*;

verus! {

/// What a step does with a value.
#[derive(Clone, Copy)]
pub(super) struct Named {
    /// The program takes it for good.
    pub donated: bool,
    /// The program reads it.
    pub lent: bool,
    /// It gets a result.
    pub given: bool,
}

/// Place `i` of chip `c` is before place `at` of chip `chip`.
pub(super) open spec fn before(c: int, i: int, chip: int, at: int) -> bool {
    c < chip || (c == chip && i < at)
}

/// The arguments before are right, and none of them that is taken for good is there twice.
#[verifier::opaque]
pub(super) open spec fn arguments_so_far(v: OwnerView, r: StepRequest, chip: int, at: int) -> bool {
    &&& forall|c: int, i: int|
        has_argument(r, c, i) && before(c, i, chip, at) ==> lies_as(
            v,
            #[trigger] r.chips@[c].takes@[i],
            c,
            asked_of(v, r).takes[i],
        ) && v.values[r.chips@[c].takes@[i]].bytes is Some
    &&& forall|c: int, i: int, d: int, j: int|
        has_argument(r, c, i) && has_argument(r, d, j) && before(c, i, chip, at) && before(
            d,
            j,
            chip,
            at,
        ) && asked_of(v, r).donated[i] && (#[trigger] r.chips@[c].takes@[i]) == (
        #[trigger] r.chips@[d].takes@[j]) ==> c == d && i == j
}

/// Each argument before is written down at its value's place, by what the program does with it.
#[verifier::opaque]
pub(super) open spec fn arguments_noted(
    donated: Seq<bool>,
    r: StepRequest,
    named: Seq<Named>,
    chip: int,
    at: int,
) -> bool {
    forall|c: int, i: int|
        has_argument(r, c, i) && before(c, i, chip, at) ==> {
            let x = #[trigger] r.chips@[c].takes@[i];
            &&& x.at < named.len()
            &&& if donated[i] {
                named[x.at as int].donated
            } else {
                named[x.at as int].lent
            }
        }
}

/// The step takes the value at this place, for good or to read it.
pub(super) open spec fn is_noted(named: Seq<Named>, x: DeviceValue) -> bool {
    x.at < named.len() && (named[x.at as int].donated || named[x.at as int].lent)
}

/// The list so far: each value once, each an argument that only the host has, and of those that
/// were looked at none is missing.
#[verifier::opaque]
pub(super) open spec fn sends_so_far(
    v: OwnerView,
    on_host: ISet<DeviceValue>,
    r: StepRequest,
    named: Seq<Named>,
    sends: Seq<DeviceValue>,
) -> bool {
    &&& sends.no_duplicates()
    &&& forall|x: DeviceValue| #[trigger]
        sends.contains(x) ==> on_host.contains(x) && is_taken(r, x) && is_noted(named, x)
    &&& forall|x: DeviceValue| #[trigger]
        on_host.contains(x) && v.values.contains_key(x) && is_noted(named, x) ==> sends.contains(x)
}

/// The results before are right, each is written down at its value's place, and no value has two.
#[verifier::opaque]
pub(super) open spec fn results_so_far(
    v: OwnerView,
    r: StepRequest,
    named: Seq<Named>,
    chip: int,
    at: int,
) -> bool {
    &&& forall|c: int, i: int|
        has_result(r, c, i) && before(c, i, chip, at) ==> (
        #[trigger] r.chips@[c].gives@[i] matches ResultGoes::Into(x) ==> lies_as(
            v,
            x,
            c,
            asked_of(v, r).gives[i],
        ) && x.at < named.len() && named[x.at as int].given)
    &&& forall|c: int, i: int, d: int, j: int|
        has_result(r, c, i) && has_result(r, d, j) && before(c, i, chip, at) && before(
            d,
            j,
            chip,
            at,
        ) && (#[trigger] r.chips@[c].gives@[i]) is Into && r.chips@[c].gives@[i] == (
        #[trigger] r.chips@[d].gives@[j]) ==> c == d && i == j
}

/// The place of a value names one value: two that are there have two places.
#[verifier::opaque]
pub(super) open spec fn one_a_place(v: OwnerView) -> bool {
    forall|x: DeviceValue, y: DeviceValue| #[trigger]
        v.values.contains_key(x) && #[trigger] v.values.contains_key(y) && x.at == y.at ==> x == y
}

/// Before the first argument and the first result nothing is said.
pub(super) proof fn lemma_nothing_seen(
    v: OwnerView,
    on_host: ISet<DeviceValue>,
    r: StepRequest,
    named: Seq<Named>,
)
    requires
        forall|k: int|
            0 <= k < named.len() ==> !(#[trigger] named[k]).donated && !named[k].lent
                && !named[k].given,
    ensures
        arguments_so_far(v, r, 0, 0),
        arguments_noted(asked_of(v, r).donated, r, named, 0, 0),
        sends_so_far(v, on_host, r, named, Seq::empty()),
        results_so_far(v, r, named, 0, 0),
{
    reveal(arguments_so_far);
    reveal(arguments_noted);
    reveal(sends_so_far);
    reveal(results_so_far);
}

/// One more argument is right, and it is no value that is taken for good and was named, nor one
/// that was named and is now taken for good.
pub(super) proof fn lemma_one_more_argument(
    v: OwnerView,
    r: StepRequest,
    named: Seq<Named>,
    chip: int,
    at: int,
)
    requires
        arguments_so_far(v, r, chip, at),
        arguments_noted(asked_of(v, r).donated, r, named, chip, at),
        has_argument(r, chip, at),
        lies_as(v, r.chips@[chip].takes@[at], chip, asked_of(v, r).takes[at]),
        v.values[r.chips@[chip].takes@[at]].bytes is Some,
        !named[r.chips@[chip].takes@[at].at as int].donated,
        asked_of(v, r).donated[at] ==> !named[r.chips@[chip].takes@[at].at as int].lent,
    ensures
        arguments_so_far(v, r, chip, at + 1),
{
    reveal(arguments_so_far);
    reveal(arguments_noted);
}

/// It is written down.
pub(super) proof fn lemma_argument_noted(
    donated: Seq<bool>,
    r: StepRequest,
    named: Seq<Named>,
    chip: int,
    at: int,
)
    requires
        arguments_noted(donated, r, named, chip, at),
        has_argument(r, chip, at),
        r.chips@[chip].takes@[at].at < named.len(),
    ensures
        arguments_noted(
            donated,
            r,
            noted(named, r.chips@[chip].takes@[at], donated[at]),
            chip,
            at + 1,
        ),
{
    reveal(arguments_noted);
}

/// What stands there once `x` is taken once more.
pub(super) open spec fn noted(named: Seq<Named>, x: DeviceValue, donated: bool) -> Seq<Named> {
    let was = named[x.at as int];
    named.update(
        x.at as int,
        Named { donated: was.donated || donated, lent: was.lent || !donated, given: was.given },
    )
}

/// The list with one more argument: `x` is put to it if only the host has its bytes and it was not
/// named before.
pub(super) proof fn lemma_one_more_send(
    v: OwnerView,
    on_host: ISet<DeviceValue>,
    r: StepRequest,
    named: Seq<Named>,
    sends: Seq<DeviceValue>,
    x: DeviceValue,
    donated: bool,
)
    requires
        sends_so_far(v, on_host, r, named, sends),
        one_a_place(v),
        v.values.contains_key(x),
        is_taken(r, x),
        x.at < named.len(),
        !named[x.at as int].donated,
    ensures
        sends_so_far(
            v,
            on_host,
            r,
            noted(named, x, donated),
            if on_host.contains(x) && !named[x.at as int].lent {
                sends.push(x)
            } else {
                sends
            },
        ),
{
    reveal(sends_so_far);
    reveal(one_a_place);
    let now = noted(named, x, donated);
    let puts = on_host.contains(x) && !named[x.at as int].lent;
    let more = if puts {
        sends.push(x)
    } else {
        sends
    };
    assert(!is_noted(named, x) ==> !sends.contains(x));
    assert forall|y: DeviceValue| #[trigger] more.contains(y) implies sends.contains(y) || (puts
        && y == x) by {
        let k = choose|k: int| 0 <= k < more.len() && more[k] == y;
        if k < sends.len() {
            assert(sends[k] == y);
        }
    }
    assert forall|y: DeviceValue| #[trigger] sends.contains(y) implies more.contains(y) by {
        let k = choose|k: int| 0 <= k < sends.len() && sends[k] == y;
        assert(more[k] == y);
    }
    if puts {
        assert(more[sends.len() as int] == x);
        assert forall|a: int, b: int|
            0 <= a < more.len() && 0 <= b < more.len() && a != b implies more[a] != more[b] by {
            if a < sends.len() {
                assert(sends.contains(sends[a]));
            }
            if b < sends.len() {
                assert(sends.contains(sends[b]));
            }
        }
    }
    assert forall|y: DeviceValue| #[trigger]
        on_host.contains(y) && v.values.contains_key(y) && is_noted(now, y) implies more.contains(
        y,
    ) by {
        if y.at != x.at {
            assert(is_noted(named, y));
        } else {
            assert(y == x);
        }
    }
}

/// One more result: `x` is of its chip and kind and has none yet.
pub(super) proof fn lemma_one_more_result(
    v: OwnerView,
    r: StepRequest,
    named: Seq<Named>,
    chip: int,
    at: int,
    x: DeviceValue,
)
    requires
        results_so_far(v, r, named, chip, at),
        has_result(r, chip, at),
        r.chips@[chip].gives@[at] == ResultGoes::Into(x),
        lies_as(v, x, chip, asked_of(v, r).gives[at]),
        x.at < named.len(),
        !named[x.at as int].given,
    ensures
        results_so_far(v, r, given_at(named, x), chip, at + 1),
{
    reveal(results_so_far);
}

/// What stands there once `x` gets a result.
pub(super) open spec fn given_at(named: Seq<Named>, x: DeviceValue) -> Seq<Named> {
    named.update(x.at as int, Named { given: true, ..named[x.at as int] })
}

/// One more result that goes into no value.
pub(super) proof fn lemma_one_more_elsewhere(
    v: OwnerView,
    r: StepRequest,
    named: Seq<Named>,
    chip: int,
    at: int,
)
    requires
        results_so_far(v, r, named, chip, at),
        has_result(r, chip, at),
        !(r.chips@[chip].gives@[at] is Into),
    ensures
        results_so_far(v, r, named, chip, at + 1),
{
    reveal(results_so_far);
}

/// What is said of the results stays when an argument is written down.
pub(super) proof fn lemma_results_stay(
    v: OwnerView,
    r: StepRequest,
    named: Seq<Named>,
    chip: int,
    at: int,
    x: DeviceValue,
    donated: bool,
)
    requires
        results_so_far(v, r, named, chip, at),
        x.at < named.len(),
    ensures
        results_so_far(v, r, noted(named, x, donated), chip, at),
{
    reveal(results_so_far);
}

/// What is said of the arguments stays when a result is written down.
pub(super) proof fn lemma_arguments_stay(
    donated: Seq<bool>,
    r: StepRequest,
    named: Seq<Named>,
    chip: int,
    at: int,
    x: DeviceValue,
)
    requires
        arguments_noted(donated, r, named, chip, at),
        x.at < named.len(),
    ensures
        arguments_noted(donated, r, given_at(named, x), chip, at),
{
    reveal(arguments_noted);
}

/// So does what is said of the list: a result takes nothing.
pub(super) proof fn lemma_sends_stay(
    v: OwnerView,
    on_host: ISet<DeviceValue>,
    r: StepRequest,
    named: Seq<Named>,
    sends: Seq<DeviceValue>,
    x: DeviceValue,
)
    requires
        sends_so_far(v, on_host, r, named, sends),
        x.at < named.len(),
    ensures
        sends_so_far(v, on_host, r, given_at(named, x), sends),
{
    assert(forall|y: DeviceValue| is_noted(given_at(named, x), y) == is_noted(named, y));
    reveal(sends_so_far);
}

/// All arguments and results of a chip were looked at: so were all before the next chip's.
pub(super) proof fn lemma_next_chip(v: OwnerView, r: StepRequest, named: Seq<Named>, chip: int)
    requires
        0 <= chip < r.chips@.len(),
        arguments_so_far(v, r, chip, r.chips@[chip].takes@.len() as int),
        arguments_noted(asked_of(v, r).donated, r, named, chip, r.chips@[chip].takes@.len() as int),
        results_so_far(v, r, named, chip, r.chips@[chip].gives@.len() as int),
    ensures
        arguments_so_far(v, r, chip + 1, 0),
        arguments_noted(asked_of(v, r).donated, r, named, chip + 1, 0),
        results_so_far(v, r, named, chip + 1, 0),
{
    reveal(arguments_so_far);
    reveal(arguments_noted);
    reveal(results_so_far);
}

/// **All of it was looked at: the step may be sent**, and the list is what has to go first.
pub(super) proof fn lemma_all_seen(
    v: OwnerView,
    on_host: ISet<DeviceValue>,
    r: StepRequest,
    named: Seq<Named>,
    sends: Seq<DeviceValue>,
)
    requires
        as_many(v, r),
        arguments_so_far(v, r, r.chips@.len() as int, 0),
        arguments_noted(asked_of(v, r).donated, r, named, r.chips@.len() as int, 0),
        sends_so_far(v, on_host, r, named, sends),
        results_so_far(v, r, named, r.chips@.len() as int, 0),
    ensures
        may_send(v, r),
        sent_first(on_host, r, sends),
{
    assert(arguments_right(v, r)) by {
        reveal(arguments_so_far);
        reveal(arguments_right);
    }
    assert(donated_once(v, r)) by {
        reveal(arguments_so_far);
        reveal(donated_once);
    }
    assert(results_right(v, r)) by {
        reveal(results_so_far);
        reveal(results_right);
    }
    assert(given_once(r)) by {
        reveal(results_so_far);
        reveal(given_once);
    }
    assert(may_send(v, r)) by {
        reveal(may_send);
    }
    assert forall|x: DeviceValue|
        on_host.contains(x) && is_taken(r, x) implies #[trigger] sends.contains(x) by {
        reveal(is_taken);
        let (c, i) = choose|c: int, i: int|
            has_argument(r, c, i) && #[trigger] r.chips@[c].takes@[i] == x;
        lemma_argument(v, r, c, i);
        assert(is_noted(named, x)) by {
            reveal(arguments_noted);
        }
        reveal(sends_so_far);
    }
    reveal(sends_so_far);
    reveal(sent_first);
}

} // verus!
