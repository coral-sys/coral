//! **What is handed to a step is what its request names** ([`all_right`], [`handed`]): lemmas about
//! lists, apart from the code that builds them.
//!
//! A step's arguments are a list for each chip. The arrays that the program takes for good were
//! taken out of their values before, in the order of the request, and are dealt out here again in
//! the same order. So the next one is always that of the argument at hand
//! ([`lemma_next_for_good`]), and if the driver refuses, what comes back, chip behind chip, is just
//! what was taken out ([`lemma_came_back`]).
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use super::super::held::steps::hold_theirs;
#[cfg(verus_keep_ghost)]
use super::super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::super::line::{lemma_quiet_joins, lemma_quiet_none};
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use super::super::words::{ChipValues, SentStep, StepRequest};
use vstd::prelude::*;

verus! {

/// **The values that a step takes for good**, in the order of the request, before argument `i` of
/// chip `c`. `donated`: which arguments the program takes so.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn for_good(r: StepRequest, donated: Seq<bool>, c: int, i: int) -> Seq<DeviceValue>
    decreases c, i,
{
    if i > 0 && donated[i - 1] {
        for_good(r, donated, c, i - 1).push(r.chips@[c].takes@[i - 1])
    } else if i > 0 {
        for_good(r, donated, c, i - 1)
    } else if c > 0 {
        for_good(r, donated, c - 1, r.chips@[c - 1].takes@.len() as int)
    } else {
        Seq::empty()
    }
}

/// All of them.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn all_for_good(r: StepRequest, donated: Seq<bool>) -> Seq<DeviceValue> {
    for_good(r, donated, r.chips@.len() as int, 0)
}

/// Those before an earlier argument are the first of those before a later one.
pub proof fn lemma_for_good_grows(
    r: StepRequest,
    donated: Seq<bool>,
    c: int,
    i: int,
    c2: int,
    i2: int,
)
    requires
        0 <= c <= c2 <= r.chips@.len(),
        0 <= i && 0 <= i2,
        c == c2 ==> i <= i2,
        c < c2 ==> i <= r.chips@[c].takes@.len(),
    ensures
        for_good(r, donated, c, i).is_prefix_of(for_good(r, donated, c2, i2)),
    decreases c2, i2,
{
    if c == c2 && i == i2 {
    } else if i2 > 0 {
        lemma_for_good_grows(r, donated, c, i, c2, i2 - 1);
    } else {
        lemma_for_good_grows(r, donated, c, i, c2 - 1, r.chips@[c2 - 1].takes@.len() as int);
    }
}

/// **The next one is that of the argument at hand.**
pub proof fn lemma_next_for_good(r: StepRequest, donated: Seq<bool>, c: int, i: int)
    requires
        0 <= c < r.chips@.len() && 0 <= i < r.chips@[c].takes@.len(),
        donated[i],
    ensures
        for_good(r, donated, c, i).len() < all_for_good(r, donated).len(),
        all_for_good(r, donated)[for_good(r, donated, c, i).len() as int] == r.chips@[c].takes@[i],
{
    let (now, next) = (for_good(r, donated, c, i), for_good(r, donated, c, i + 1));
    assert(next == now.push(r.chips@[c].takes@[i]));
    lemma_for_good_grows(r, donated, c, i + 1, r.chips@.len() as int, 0);
    assert(next[now.len() as int] == all_for_good(r, donated)[now.len() as int]);
}

/// The arrays that were given for good, chip behind chip.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn handed<A>(all: Seq<ChipArguments<A>>) -> Seq<A>
    decreases all.len(),
{
    if all.len() == 0 {
        Seq::empty()
    } else {
        handed(all.drop_last()) + donated_of(all.last().arguments@)
    }
}

/// The arrays of all chips, chip behind chip.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn joined<A>(all: Seq<ChipArrays<A>>) -> Seq<A>
    decreases all.len(),
{
    if all.len() == 0 {
        Seq::empty()
    } else {
        joined(all.drop_last()) + all.last().arrays@
    }
}

/// **What a refused execution gives back, chip behind chip, is what was given for good.**
pub proof fn lemma_came_back<A>(all: Seq<ChipArguments<A>>, back: Seq<ChipArrays<A>>)
    requires
        came_back(all, back),
    ensures
        joined(back) == handed(all),
    decreases all.len(),
{
    reveal(came_back);
    if all.len() > 0 {
        let (fewer, less) = (all.drop_last(), back.drop_last());
        assert forall|c: int| 0 <= c < fewer.len() implies (#[trigger] less[c]).arrays@
            == donated_of(fewer[c].arguments@) by {
            assert(less[c] == back[c]);
        }
        lemma_came_back(fewer, less);
        assert(back[all.len() - 1].arrays@ == donated_of(all[all.len() - 1].arguments@));
    }
}

/// One more argument of a chip.
pub proof fn lemma_one_more_argument<A>(some: Seq<ProgramArgument<A>>, a: ProgramArgument<A>)
    ensures
        donated_of(some.push(a)) == match a {
            ProgramArgument::Donated(x) => donated_of(some).push(x),
            ProgramArgument::Borrowed(_) => donated_of(some),
        },
{
    assert(some.push(a).drop_last() =~= some);
}

/// One more chip.
pub proof fn lemma_one_more_chip<A>(some: Seq<ChipArguments<A>>, own: ChipArguments<A>)
    ensures
        handed(some.push(own)) == handed(some) + donated_of(own.arguments@),
{
    assert(some.push(own).drop_last() =~= some);
}

/// Before argument `i` of chip `c`, `dealt` of the arrays are with their arguments, and `left` are
/// still to be dealt.
#[verifier::opaque]
pub open spec fn dealt_to<A>(
    r: StepRequest,
    donated: Seq<bool>,
    place: (int, int),
    arrays: Seq<A>,
    dealt: Seq<A>,
    left: Seq<A>,
) -> bool {
    arrays == dealt + left && dealt.len() == for_good(r, donated, place.0, place.1).len()
}

/// At the first argument none is dealt.
pub proof fn lemma_none_dealt<A>(r: StepRequest, donated: Seq<bool>, arrays: Seq<A>)
    ensures
        dealt_to(r, donated, (0, 0), arrays, Seq::empty(), arrays),
{
    reveal(dealt_to);
    assert(Seq::<A>::empty() + arrays =~= arrays);
}

/// **An argument that is taken for good gets the next array, and that is its own.**
pub(in crate::own) proof fn lemma_one_dealt<A: HoldsBytes>(
    v: OwnerView,
    r: StepRequest,
    donated: Seq<bool>,
    place: (int, int),
    arrays: Seq<A>,
    dealt: Seq<A>,
    left: Seq<A>,
)
    requires
        0 <= place.0 < r.chips@.len() && 0 <= place.1 < r.chips@[place.0].takes@.len(),
        donated[place.1],
        hold_theirs(v, all_for_good(r, donated), arrays),
        dealt_to(r, donated, place, arrays, dealt, left),
    ensures
        left.len() > 0,
        left[0].holds() == held_by(v, r.chips@[place.0].takes@[place.1]),
        dealt_to(
            r,
            donated,
            (place.0, place.1 + 1),
            arrays,
            dealt.push(left[0]),
            left.subrange(1, left.len() as int),
        ),
{
    reveal(hold_theirs);
    reveal(dealt_to);
    lemma_next_for_good(r, donated, place.0, place.1);
    assert(left[0] == arrays[dealt.len() as int]);
    assert(dealt.push(left[0]) + left.subrange(1, left.len() as int) =~= arrays);
}

/// An argument that is only lent changes nothing of that.
pub proof fn lemma_one_lent<A>(
    r: StepRequest,
    donated: Seq<bool>,
    place: (int, int),
    arrays: Seq<A>,
    dealt: Seq<A>,
    left: Seq<A>,
)
    requires
        place.1 >= 0 && !donated[place.1],
        dealt_to(r, donated, place, arrays, dealt, left),
    ensures
        dealt_to(r, donated, (place.0, place.1 + 1), arrays, dealt, left),
{
    reveal(dealt_to);
}

/// Behind the last argument of a chip stands the first of the next.
pub proof fn lemma_chip_dealt<A>(
    r: StepRequest,
    donated: Seq<bool>,
    c: int,
    arrays: Seq<A>,
    dealt: Seq<A>,
    left: Seq<A>,
)
    requires
        0 <= c < r.chips@.len(),
        dealt_to(r, donated, (c, r.chips@[c].takes@.len() as int), arrays, dealt, left),
    ensures
        dealt_to(r, donated, (c + 1, 0), arrays, dealt, left),
{
    reveal(dealt_to);
}

/// Behind the last chip all are dealt.
pub(in crate::own) proof fn lemma_all_dealt<A: HoldsBytes>(
    v: OwnerView,
    r: StepRequest,
    donated: Seq<bool>,
    arrays: Seq<A>,
    dealt: Seq<A>,
    left: Seq<A>,
)
    requires
        hold_theirs(v, all_for_good(r, donated), arrays),
        dealt_to(r, donated, (r.chips@.len() as int, 0), arrays, dealt, left),
    ensures
        dealt == arrays,
{
    reveal(hold_theirs);
    reveal(dealt_to);
    assert(dealt =~= arrays);
}

/// The arguments `some` of one chip hold what the first values of its part of the request do.
#[verifier::opaque]
pub open spec fn chip_right<A: HoldsBytes>(
    v: OwnerView,
    own: ChipValues,
    some: Seq<ProgramArgument<A>>,
) -> bool {
    &&& some.len() <= own.takes@.len()
    &&& forall|i: int|
        0 <= i < some.len() ==> argument_holds(#[trigger] some[i]) == held_by(v, own.takes@[i])
}

/// The first chips have their arguments, all of them.
#[verifier::opaque]
pub open spec fn all_right<A: HoldsBytes>(
    v: OwnerView,
    r: StepRequest,
    some: Seq<ChipArguments<A>>,
) -> bool {
    &&& some.len() <= r.chips@.len()
    &&& forall|c: int|
        0 <= c < some.len() ==> chip_right(v, r.chips@[c], (#[trigger] some[c]).arguments@)
            && some[c].arguments@.len() == r.chips@[c].takes@.len()
}

/// No argument yet.
pub proof fn lemma_none_right<A: HoldsBytes>(v: OwnerView, own: ChipValues)
    ensures
        chip_right::<A>(v, own, Seq::empty()),
{
    reveal(chip_right);
}

/// No chip yet.
pub proof fn lemma_none_all_right<A: HoldsBytes>(v: OwnerView, r: StepRequest)
    ensures
        all_right::<A>(v, r, Seq::empty()),
{
    reveal(all_right);
}

/// One more argument that holds the next value's bytes.
pub proof fn lemma_chip_goes_on<A: HoldsBytes>(
    v: OwnerView,
    own: ChipValues,
    some: Seq<ProgramArgument<A>>,
    a: ProgramArgument<A>,
)
    requires
        chip_right(v, own, some),
        some.len() < own.takes@.len(),
        argument_holds(a) == held_by(v, own.takes@[some.len() as int]),
    ensures
        chip_right(v, own, some.push(a)),
{
    reveal(chip_right);
}

/// One more chip that has all its arguments.
pub proof fn lemma_all_goes_on<A: HoldsBytes>(
    v: OwnerView,
    r: StepRequest,
    some: Seq<ChipArguments<A>>,
    own: ChipArguments<A>,
)
    requires
        all_right(v, r, some),
        some.len() < r.chips@.len(),
        chip_right(v, r.chips@[some.len() as int], own.arguments@),
        own.arguments@.len() == r.chips@[some.len() as int].takes@.len(),
    ensures
        all_right(v, r, some.push(own)),
{
    reveal(all_right);
}

/// **What the driver is given is what the values held.**
pub proof fn lemma_given<A: HoldsBytes>(v: OwnerView, r: StepRequest, all: Seq<ChipArguments<A>>)
    requires
        all_right(v, r, all),
        all.len() == r.chips@.len(),
    ensures
        given(all) == taken_by(v, r),
{
    reveal(all_right);
    let (is, asked) = (given(all), taken_by(v, r));
    assert forall|c: int| 0 <= c < all.len() implies is[c] == asked[c] by {
        let own = all[c].arguments@;
        assert(chip_right(v, r.chips@[c], own));
        assert(is[c].arrays =~= asked[c].arrays) by {
            reveal(chip_right);
            assert forall|i: int| 0 <= i < own.len() implies is[c].arrays[i]
                == asked[c].arrays[i] by {
                assert(argument_holds(own[i]) == held_by(v, r.chips@[c].takes@[i]));
            }
        }
    }
    assert(is =~= asked);
}

/// What a step did to the values is the same whatever calls ran nothing before it.
pub proof fn lemma_step_done_same(
    v: OwnerView,
    v1: OwnerView,
    v2: OwnerView,
    r: StepRequest,
    made: Seq<DeviceValue>,
    gave: Seq<ChipLists>,
)
    requires
        step_done(v1, v2, r, made, gave),
        v1.values == v.values,
        v1.programs == v.programs,
    ensures
        step_done(v, v2, r, made, gave),
{
    assert forall|x: DeviceValue| #[trigger] is_donated(v1, r, x) == is_donated(v, r, x) by {
        reveal(is_donated);
    }
    reveal(step_done);
}

/// **A step ran**: the driver's one call more is the program of the request on what the values
/// held, and the values are as the step leaves them.
pub proof fn lemma_step_ran(
    v: OwnerView,
    v2: OwnerView,
    r: StepRequest,
    sent: SentStep,
    ran: RanLists,
    did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        v2.calls == v.calls.push(
            CallMade::RanFile { file: v.programs[r.program.place()].file, ran },
        ),
        ran.takes == taken_by(v, r),
        ran.gives.len() == r.chips@.len(),
        of_kinds(ran.gives, v.chips, v.programs[r.program.place()].gives),
        step_done(v, v2, r, sent.made@, ran.gives),
        !v.line.contains_key(sent.ticket.at()),
        v2.line == v.line.insert(sent.ticket.at(), v2.calls.len() as int),
        v2.live && v2.chips == v.chips && v2.programs == v.programs && v2.reads == v.reads,
    ensures
        step_ran(v, v2, r, sent, did),
{
    assert(v2.calls.drop_last() =~= v.calls);
    lemma_quiet_none(v.calls, did);
    reveal(step_ran);
}

/// **It is one step also with the calls that ran nothing before it**: they change no value.
pub proof fn lemma_step_ran_later(
    v: OwnerView,
    v1: OwnerView,
    v2: OwnerView,
    r: StepRequest,
    sent: SentStep,
    did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        went_on(v, v1, did),
        step_ran(v1, v2, r, sent, did),
    ensures
        step_ran(v, v2, r, sent, did),
{
    reveal(step_ran);
    let gave = v2.calls.last()->ran.gives;
    lemma_step_done_same(v, v1, v2, r, sent.made@, gave);
    assert(taken_by(v1, r) =~= taken_by(v, r)) by {
        assert forall|c: int| 0 <= c < r.chips@.len() implies #[trigger] taken_by(v1, r)[c]
            == taken_by(v, r)[c] by {
            assert(taken_by(v1, r)[c].arrays =~= taken_by(v, r)[c].arrays);
        }
    }
    lemma_quiet_joins(v.calls, v1.calls, v2.calls.drop_last(), did);
}

} // verus!
