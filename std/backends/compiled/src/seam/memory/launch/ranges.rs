//! **Where the arrays of a launch lie**: the range of each argument and of each result, from the
//! call's addresses. What a yes says is in `spans.rs`.
use super::super::super::programs::{Call, Loaded};
use super::super::super::lies;
use super::super::super::words;
use super::super::super::stopped::CallStopped;
use super::super::names::{name_of, RangeAsker};
use super::super::{refused, RangeContents, Span};
#[cfg(verus_keep_ghost)]
use super::spans::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::size_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::{clash, LaunchRange, RangeView};
use coral_backend_compiled_ranges::{LaunchRanges, Owned};
use coral_plan_schema::program::{ProgramArrayWire, ProgramResultWire};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::{ProgramTakesWire, ProgramWire};
use vstd::prelude::*;

verus! {

/// Each of these ranges ends below the last address.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn all_end(all: Seq<Span>) -> bool {
    forall|i: int| 0 <= i < all.len() ==> (#[trigger] all[i]).at + all[i].len <= u64::MAX
}

/// The range from address `slot` of a launch on, `len` bytes long, as `array` is. It begins at the
/// launch's pointer itself, which has the place of a table in its block already.
fn range_at(slot: u32, len: Option<u64>, call: &Call, Ghost(array): Ghost<ProgramArrayWire>) -> (r:
    Option<Span>)
    requires
        len matches Some(n) ==> n == size_of(kind_of(array)),
    ensures
        r matches Some(span) ==> from_slot(call.at@, slot as int, array, span),
{
    let place = slot as usize;
    if place >= call.at.len() {
        return None;
    }
    Some(Span { at: call.at[place], len: len? })
}

/// Whether `span` shares a byte with one of `spans`.
fn meets_one(spans: &[Span], span: Span) -> (r: bool)
    requires
        all_end(spans@),
        span.at + span.len <= u64::MAX,
    ensures
        !r ==> forall|i: int| 0 <= i < spans@.len() ==> !meet(#[trigger] spans@[i], span),
{
    let mut i: usize = 0;
    while i < spans.len()
        invariant
            i <= spans@.len(),
            all_end(spans@),
            span.at + span.len <= u64::MAX,
            forall|k: int| 0 <= k < i ==> !meet(#[trigger] spans@[k], span),
        decreases spans@.len() - i,
    {
        proof {
            reveal(all_end);
        }
        if spans[i].meets(span) {
            return true;
        }
        i += 1;
    }
    false
}

/// The ranges of the arguments as they are held against each other: one that is taken for good must
/// be alone.
pub(in crate::seam::memory) closed spec fn as_held(
    takes: Seq<ProgramTakesWire>,
    all: Seq<Span>,
) -> Seq<LaunchRange> {
    Seq::new(all.len(), |i: int| held_as(all[i], takes[i].donated))
}

spec fn held_as(span: Span, alone: bool) -> LaunchRange {
    LaunchRange { at: span.at, len: span.len, alone }
}

/// The range has bytes, and all belong to the array `of`.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn is_of(map: RangeView, span: Span, of: Owned) -> bool {
    &&& span.len > 0 && of.at <= span.at && span.at + span.len <= of.at + of.len
    &&& forall|a: int|
        span.at <= a < span.at + span.len ==> #[trigger] map.of.contains_key(a) && map.of[a] == of
}

/// What a look-up in the map answered says so.
pub(in crate::seam::memory) proof fn lemma_is_of(map: RangeView, span: Span, of: Owned)
    requires
        span.len > 0 && of.at <= span.at && span.at + span.len <= of.at + of.len,
        forall|a: int|
            span.at <= a < span.at + span.len ==> #[trigger] map.of.contains_key(a) && map.of[a]
                == of,
    ensures
        is_of(map, span, of),
{
    reveal(is_of);
}

/// Where a range has an array beside it, all its bytes belong to that one.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn all_of(
    map: RangeView,
    all: Seq<Span>,
    of: Seq<Option<Owned>>,
) -> bool {
    &&& of.len() == all.len()
    &&& forall|i: int|
        0 <= i < all.len() ==> (#[trigger] of[i] matches Some(o) ==> is_of(map, all[i], o))
}

/// One range of them, with the array beside it.
pub(in crate::seam::memory) proof fn lemma_all_of(
    map: RangeView,
    all: Seq<Span>,
    of: Seq<Option<Owned>>,
    i: int,
)
    requires
        all_of(map, all, of),
    ensures
        of.len() == all.len(),
        0 <= i < all.len() ==> (of[i] matches Some(o) ==> is_of(map, all[i], o)),
{
    reveal(all_of);
}

/// No two of these clash.
#[verifier::opaque]
spec fn no_clash(all: Seq<LaunchRange>) -> bool {
    forall|i: int, j: int| 0 <= i < j < all.len() ==> !clash(#[trigger] all[i], #[trigger] all[j])
}

/// One more that clashes with none.
proof fn lemma_no_clash(all: Seq<LaunchRange>, one: LaunchRange)
    requires
        no_clash(all),
        forall|i: int| 0 <= i < all.len() ==> !clash(#[trigger] all[i], one),
    ensures
        no_clash(all.push(one)),
{
    reveal(no_clash);
}

/// Where each result so far is among the ranges that are held: at the argument that it comes back
/// over, or behind all arguments.
#[verifier::opaque]
spec fn results_held(
    wire: ProgramWire,
    held: Seq<LaunchRange>,
    results: Seq<Span>,
    lies: Seq<int>,
) -> bool {
    &&& lies.len() == results.len()
    &&& forall|r: int|
        0 <= r < lies.len() ==> {
            let i = #[trigger] lies[r];
            &&& 0 <= i < held.len() && held_as(results[r], held[i].alone) == held[i]
            &&& match argument_of(wire, r) {
                Some(a) => i == a,
                None => i >= wire.takes@.len(),
            }
        }
}

/// One more result, over a range that is held at `i` and must be alone, meets no other.
proof fn lemma_one_more(
    wire: ProgramWire,
    held: Seq<LaunchRange>,
    results: Seq<Span>,
    lies: Seq<int>,
    i: int,
    span: Span,
)
    requires
        in_place_right(wire),
        results.len() < wire.gives@.len(),
        no_clash(held),
        results_held(wire, held, results, lies),
        0 <= i < held.len(),
        held[i] == held_as(span, true),
        match argument_of(wire, results.len() as int) {
            Some(a) => i == a,
            None => i >= wire.takes@.len() && forall|r: int|
                0 <= r < lies.len() ==> #[trigger] lies[r] != i,
        },
    ensures
        results_held(wire, held, results.push(span), lies.push(i)),
        forall|r: int| 0 <= r < results.len() ==> !meet(#[trigger] results[r], span),
{
    reveal(no_clash);
    reveal(results_held);
    reveal(in_place_right);
    let n = results.len() as int;
    assert forall|r: int| 0 <= r < n implies !meet(#[trigger] results[r], span) by {
        let j = lies[r];
        // No two results come back over one argument.
        assert(wire.gives@[r] == wire.gives@[r] && wire.gives@[n] == wire.gives@[n]);
        assert(j != i);
        if j < i {
            assert(!clash(held[j], held[i]));
        } else {
            assert(!clash(held[i], held[j]));
        }
    }
}

/// A new range is held behind all others.
proof fn lemma_held_more(
    wire: ProgramWire,
    had: Seq<LaunchRange>,
    results: Seq<Span>,
    lies: Seq<int>,
    one: LaunchRange,
)
    requires
        results_held(wire, had, results, lies),
    ensures
        results_held(wire, had.push(one), results, lies),
        forall|r: int| 0 <= r < lies.len() ==> #[trigger] lies[r] != had.len(),
{
    reveal(results_held);
}

/// The arguments of a launch are held apart, as many as the program takes.
proof fn lemma_arguments_apart(wire: ProgramWire, at: Seq<u64>, map: RangeView, all: Seq<Span>)
    requires
        arguments_right(wire, at, map, all),
    ensures
        all.len() == wire.takes@.len(),
        no_clash(as_held(wire.takes@, all)),
{
    reveal(arguments_right);
    reveal(no_clash);
    let held = as_held(wire.takes@, all);
    assert forall|i: int, j: int| 0 <= i < j < held.len() implies !clash(
        #[trigger] held[i],
        #[trigger] held[j],
    ) by {
        assert(held[i] == held_as(all[i], wire.takes@[i].donated));
        assert(held[j] == held_as(all[j], wire.takes@[j].donated));
        assert(wire.takes@[i].donated || wire.takes@[j].donated ==> !meet(all[i], all[j]));
    }
}

impl RangeContents {
    /// The range of each argument, and the array that all its bytes belong to where one look-up
    /// said it. One that the program takes for good shares no byte with another. `held` had none,
    /// and has them all.
    pub(super) fn arguments(
        &self,
        program: &Loaded,
        call: &Call,
        held: &mut LaunchRanges<'_>,
    ) -> (r: Result<(Vec<Span>, Vec<Option<Owned>>), CallStopped>)
        requires
            old(held).wf() && old(held)@.len() == 0 && old(held).map()@ == self.map@,
            lies::lens_right(program.lens@, program.wire.takes@),
        ensures
            final(held).wf() && final(held).map() == old(held).map(),
            r matches Ok((all, of)) ==> {
                &&& all_end(all@) && arguments_right(program.wire, call.at@, self.map@, all@)
                &&& all_of(self.map@, all@, of@)
                &&& final(held)@ == as_held(program.wire.takes@, all@)
            },
            r matches Err(why) ==> !why.lost_it(),
    {
        proof {
            reveal(all_end);
            reveal(all_of);
        }
        let takes = &program.wire.takes;
        let mut all: Vec<Span> = Vec::with_capacity(takes.len());
        let mut of: Vec<Option<Owned>> = Vec::with_capacity(takes.len());
        let mut near: usize = 0;
        let mut at: usize = 0;
        proof {
            assert(held@ =~= as_held(takes@, all@));
        }
        while at < takes.len()
            invariant
                at <= takes@.len(),
                takes@ == program.wire.takes@ && lies::lens_right(program.lens@, takes@),
                all@.len() == at,
                all_end(all@) && all_of(self.map@, all@, of@),
                held.wf() && held.map() == old(held).map() && held.map()@ == self.map@,
                held@ == as_held(takes@, all@),
                forall|i: int|
                    0 <= i < at ==> from_slot(
                        call.at@,
                        takes@[i].slot as int,
                        takes@[i].array,
                        #[trigger] all@[i],
                    ) && self.map@.inside(all@[i].at as int, all@[i].len as int),
                forall|i: int, j: int|
                    0 <= i < j < at && (takes@[i].donated || takes@[j].donated) ==> !meet(
                        #[trigger] all@[i],
                        #[trigger] all@[j],
                    ),
            decreases takes@.len() - at,
        {
            let Some(span) = range_at(
                takes[at].slot,
                program.lens[at],
                call,
                Ghost(takes@[at as int].array),
            ) else {
                return refused(words::OUTSIDE);
            };
            if !self.map.inside_near(span.at, span.len, &mut near) {
                let asks = RangeAsker::Argument(name_of(program), at);
                return Err(self.refusal(words::OUTSIDE, asks, span));
            }
            let ghost (had, was) = (held@, held.map()@);
            let good = takes[at].donated;
            let added = held.add(span.at, span.len, good);
            if added.clash.is_some() {
                let asks = RangeAsker::Argument(name_of(program), at);
                return Err(self.refusal(words::ARGUMENTS_OVERLAP, asks, span));
            }
            let ghost before = all@;
            all.push(span);
            of.push(added.of);
            proof {
                reveal(all_end);
                if let Some(o) = added.of {
                    assert forall|a: int|
                        span.at <= a < span.at + span.len implies #[trigger] was.of.contains_key(a)
                        && was.of[a] == o by {}
                    lemma_is_of(was, span, o);
                }
                assert(was == self.map@);
                reveal(all_of);
                assert(held@ =~= as_held(takes@, all@));
                assert forall|i: int| 0 <= i < at && (takes@[i].donated || good) implies !meet(
                    #[trigger] before[i],
                    span,
                ) by {
                    assert(had[i] == held_as(before[i], takes@[i].donated));
                }
            }
            at += 1;
        }
        proof {
            reveal(arguments_right);
        }
        Ok((all, of))
    }

    /// The range of each result. A new array shares no byte with another result, nor with an
    /// argument. `held` has the arguments, and gets the new ones.
    pub(super) fn results(
        &self,
        program: &Loaded,
        call: &Call,
        arguments: &[Span],
        held: &mut LaunchRanges<'_>,
    ) -> (r: Result<Vec<Span>, CallStopped>)
        requires
            all_end(arguments@),
            arguments_right(program.wire, call.at@, self.map@, arguments@),
            in_place_right(program.wire),
            old(held).wf() && old(held)@ == as_held(program.wire.takes@, arguments@),
        ensures
            r matches Ok(all) ==> all_end(all@) && results_right(
                program.wire,
                call.at@,
                self.map@,
                arguments@,
                all@,
            ),
            r matches Err(why) ==> !why.lost_it(),
    {
        let ghost n = arguments@.len() as int;
        proof {
            reveal(all_end);
            lemma_arguments_apart(program.wire, call.at@, self.map@, arguments@);
        }
        let gives = &program.wire.gives;
        let mut all: Vec<Span> = Vec::with_capacity(gives.len());
        let ghost mut lies: Seq<int> = Seq::empty();
        let mut at: usize = 0;
        proof {
            reveal(results_held);
        }
        while at < gives.len()
            invariant
                at <= gives@.len(),
                gives@ == program.wire.gives@ && in_place_right(program.wire),
                n == arguments@.len() == program.wire.takes@.len(),
                all@.len() == at,
                all_end(all@),
                all_end(arguments@),
                arguments_right(program.wire, call.at@, self.map@, arguments@),
                held.wf() && n <= held@.len(),
                no_clash(held@),
                results_held(program.wire, held@, all@, lies),
                forall|i: int|
                    0 <= i < n ==> #[trigger] held@[i] == held_as(
                        arguments@[i],
                        program.wire.takes@[i].donated,
                    ),
                forall|r: int|
                    0 <= r < at ==> self.map@.inside(
                        (#[trigger] all@[r]).at as int,
                        all@[r].len as int,
                    ) && match argument_of(program.wire, r) {
                        Some(i) => i < arguments@.len() && all@[r] == arguments@[i],
                        None => from_slot(
                            call.at@,
                            slot_of_result(program.wire, r),
                            gives@[r].array,
                            all@[r],
                        ),
                    },
                forall|r: int, r2: int|
                    0 <= r < r2 < at ==> !meet(#[trigger] all@[r], #[trigger] all@[r2]),
                forall|r: int, i: int|
                    0 <= r < at && 0 <= i < arguments@.len() && argument_of(program.wire, r) is None
                        ==> !meet(#[trigger] all@[r], #[trigger] arguments@[i]),
            decreases gives@.len() - at,
        {
            let span = match gives[at].into {
                ProgramResultWire::InPlace(argument) => {
                    let place = argument as usize;
                    if place >= arguments.len() {
                        return refused(words::OUTSIDE);
                    }
                    let span = arguments[place];
                    // The start holds that it is taken for good and that no other result has it, so
                    // it is held apart from all others already.
                    proof {
                        let i = place as int;
                        assert(gives@[at as int] == gives@[at as int]);
                        assert(argument_of(program.wire, at as int) == Some(i));
                        assert(program.wire.takes@[i].donated) by {
                            reveal(in_place_right);
                        }
                        assert(held@[i] == held_as(span, true));
                        lemma_one_more(program.wire, held@, all@, lies, i, span);
                        lies = lies.push(i);
                        reveal(arguments_right);
                    }
                    span
                },
                ProgramResultWire::Fresh(slot) => {
                    let Some(span) = range_at(
                        slot,
                        lies::bytes(&gives[at].array),
                        call,
                        Ghost(gives@[at as int].array),
                    ) else {
                        return refused(words::OUTSIDE);
                    };
                    if !self.map.inside(span.at, span.len) {
                        let asks = RangeAsker::Result(name_of(program), at);
                        return Err(self.refusal(words::OUTSIDE, asks, span));
                    }
                    let ghost had = held@;
                    if held.add(span.at, span.len, true).clash.is_some() {
                        let why = if meets_one(all.as_slice(), span) {
                            words::RESULTS_OVERLAP
                        } else {
                            words::RESULT_OVER_ARGUMENT
                        };
                        let asks = RangeAsker::Result(name_of(program), at);
                        return Err(self.refusal(why, asks, span));
                    }
                    proof {
                        lemma_no_clash(had, held_as(span, true));
                        lemma_held_more(program.wire, had, all@, lies, held_as(span, true));
                        lemma_one_more(program.wire, held@, all@, lies, had.len() as int, span);
                        assert forall|i: int| 0 <= i < n implies !meet(
                            span,
                            #[trigger] arguments@[i],
                        ) by {
                            assert(had[i] == held_as(
                                arguments@[i],
                                program.wire.takes@[i].donated,
                            ));
                            assert(!clash(had[i], held_as(span, true)));
                        }
                        lies = lies.push(had.len() as int);
                    }
                    span
                },
            };
            proof {
                reveal(all_end);
            }
            all.push(span);
            at += 1;
        }
        proof {
            reveal(results_right);
        }
        Ok(all)
    }
}

} // verus!
