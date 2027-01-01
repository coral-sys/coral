//! **What a yes to a step means** ([`may_send`], [`sent_first`]). Whoever sends the step takes
//! these as given, by the lemmas below, and asks nothing again.
#[cfg(verus_keep_ghost)]
use super::super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::ArrayKind;
#[cfg(verus_keep_ghost)]
use super::super::words::{ResultGoes, StepRequest};
use vstd::prelude::*;

verus! {

/// The program that a request names.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn asked_of(v: OwnerView, r: StepRequest) -> LoadedView {
    v.programs[r.program.place()]
}

/// The request has an argument `i` for chip `c`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn has_argument(r: StepRequest, c: int, i: int) -> bool {
    0 <= c < r.chips@.len() && 0 <= i < r.chips@[c].takes@.len()
}

/// The request has a place for result `i` of chip `c`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn has_result(r: StepRequest, c: int, i: int) -> bool {
    0 <= c < r.chips@.len() && 0 <= i < r.chips@[c].gives@.len()
}

/// Value `x` is there, and lies on chip `c` as an array of kind `k`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(crate) open spec fn lies_as(v: OwnerView, x: DeviceValue, c: int, k: ArrayKind) -> bool {
    v.values.contains_key(x) && v.values[x].chip == c && v.values[x].kind == k
}

/// The program is loaded, and the request has as many chips as the device, and for each as many
/// arguments and results as the program.
#[verifier::opaque]
pub(crate) open spec fn as_many(v: OwnerView, r: StepRequest) -> bool {
    let p = asked_of(v, r);
    &&& 0 <= r.program.place() < v.programs.len()
    &&& p.donated.len() == p.takes.len()
    &&& r.chips@.len() == v.chips
    &&& forall|c: int|
        0 <= c < r.chips@.len() ==> (#[trigger] r.chips@[c]).takes@.len() == p.takes.len()
            && r.chips@[c].gives@.len() == p.gives.len()
}

/// Each argument is a value of its chip, of the kind that the program takes there, and it has
/// bytes.
#[verifier::opaque]
pub(crate) open spec fn arguments_right(v: OwnerView, r: StepRequest) -> bool {
    forall|c: int, i: int|
        has_argument(r, c, i) ==> lies_as(
            v,
            #[trigger] r.chips@[c].takes@[i],
            c,
            asked_of(v, r).takes[i],
        ) && v.values[r.chips@[c].takes@[i]].bytes is Some
}

/// What the program takes for good is no other argument of the step, neither for good nor lent.
#[verifier::opaque]
pub(crate) open spec fn donated_once(v: OwnerView, r: StepRequest) -> bool {
    forall|c: int, i: int, d: int, j: int|
        has_argument(r, c, i) && has_argument(r, d, j) && asked_of(v, r).donated[i] && (
        #[trigger] r.chips@[c].takes@[i]) == (#[trigger] r.chips@[d].takes@[j]) ==> c == d && i == j
}

/// Each result that goes into a value goes into one of its chip and kind.
#[verifier::opaque]
pub(crate) open spec fn results_right(v: OwnerView, r: StepRequest) -> bool {
    forall|c: int, i: int|
        has_result(r, c, i) ==> (#[trigger] r.chips@[c].gives@[i] matches ResultGoes::Into(x)
            ==> lies_as(v, x, c, asked_of(v, r).gives[i]))
}

/// No value gets two results.
#[verifier::opaque]
pub(crate) open spec fn given_once(r: StepRequest) -> bool {
    forall|c: int, i: int, d: int, j: int|
        has_result(r, c, i) && has_result(r, d, j) && (#[trigger] r.chips@[c].gives@[i]) is Into
            && r.chips@[c].gives@[i] == (#[trigger] r.chips@[d].gives@[j]) ==> c == d && i == j
}

/// **The step may be sent.** Each part has a lemma below that gives it for one place of the
/// request.
#[verifier::opaque]
pub(crate) open spec fn may_send(v: OwnerView, r: StepRequest) -> bool {
    &&& as_many(v, r)
    &&& arguments_right(v, r)
    &&& donated_once(v, r)
    &&& results_right(v, r)
    &&& given_once(r)
}

/// Value `x` is an argument of the step.
#[verifier::opaque]
pub(crate) open spec fn is_taken(r: StepRequest, x: DeviceValue) -> bool {
    exists|c: int, i: int| has_argument(r, c, i) && #[trigger] r.chips@[c].takes@[i] == x
}

/// **`first` are the arguments whose bytes only the host has, each once.** `on_host`: the values of
/// the owner that are so.
#[verifier::opaque]
pub(crate) open spec fn sent_first(
    on_host: ISet<DeviceValue>,
    r: StepRequest,
    first: Seq<DeviceValue>,
) -> bool {
    &&& first.no_duplicates()
    &&& forall|x: DeviceValue| #[trigger]
        first.contains(x) <==> on_host.contains(x) && is_taken(r, x)
}

/// How many there are of all.
pub(crate) proof fn lemma_as_many(v: OwnerView, r: StepRequest)
    requires
        may_send(v, r),
    ensures
        0 <= r.program.place() < v.programs.len(),
        asked_of(v, r).donated.len() == asked_of(v, r).takes.len(),
        r.chips@.len() == v.chips,
        forall|c: int|
            0 <= c < r.chips@.len() ==> (#[trigger] r.chips@[c]).takes@.len() == asked_of(
                v,
                r,
            ).takes.len(),
        forall|c: int|
            0 <= c < r.chips@.len() ==> (#[trigger] r.chips@[c]).gives@.len() == asked_of(
                v,
                r,
            ).gives.len(),
{
    reveal(may_send);
    reveal(as_many);
}

/// What argument `i` of chip `c` is.
pub(crate) proof fn lemma_argument(v: OwnerView, r: StepRequest, c: int, i: int)
    requires
        may_send(v, r),
        has_argument(r, c, i),
    ensures
        lies_as(v, r.chips@[c].takes@[i], c, asked_of(v, r).takes[i]),
        v.values[r.chips@[c].takes@[i]].bytes is Some,
{
    reveal(may_send);
    reveal(arguments_right);
}

/// Two arguments that are one value are one argument, or both are only read.
pub(crate) proof fn lemma_donated_once(
    v: OwnerView,
    r: StepRequest,
    one: (int, int),
    other: (int, int),
)
    requires
        may_send(v, r),
        has_argument(r, one.0, one.1),
        has_argument(r, other.0, other.1),
        r.chips@[one.0].takes@[one.1] == r.chips@[other.0].takes@[other.1],
    ensures
        one == other || (!asked_of(v, r).donated[one.1] && !asked_of(v, r).donated[other.1]),
{
    reveal(may_send);
    reveal(donated_once);
}

/// What the value is that result `i` of chip `c` goes into.
pub(crate) proof fn lemma_result(v: OwnerView, r: StepRequest, c: int, i: int)
    requires
        may_send(v, r),
        has_result(r, c, i),
        r.chips@[c].gives@[i] is Into,
    ensures
        lies_as(v, r.chips@[c].gives@[i]->Into_0, c, asked_of(v, r).gives[i]),
{
    reveal(may_send);
    reveal(results_right);
}

/// Two results that go into one value are one result.
pub(crate) proof fn lemma_given_once(
    v: OwnerView,
    r: StepRequest,
    one: (int, int),
    other: (int, int),
)
    requires
        may_send(v, r),
        has_result(r, one.0, one.1),
        has_result(r, other.0, other.1),
        r.chips@[one.0].gives@[one.1] is Into,
        r.chips@[one.0].gives@[one.1] == r.chips@[other.0].gives@[other.1],
    ensures
        one == other,
{
    reveal(may_send);
    reveal(given_once);
}

/// **A yes stays one while host bytes go to their chips**: that changes no value and no program,
/// and a yes speaks of nothing else.
pub(crate) proof fn lemma_may_send_stays(v: OwnerView, v2: OwnerView, r: StepRequest)
    requires
        may_send(v, r),
        v2.chips == v.chips,
        v2.values == v.values,
        v2.programs == v.programs,
    ensures
        may_send(v2, r),
{
    reveal(may_send);
    reveal(as_many);
    reveal(arguments_right);
    reveal(donated_once);
    reveal(results_right);
}

} // verus!
