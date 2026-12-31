//! **The meaning of a home's mark holds in every record** (`marked_ranges`). A record starts from
//! the homes made at startup, with a new name for each inbox and weight that its plan uses
//! (`SessionAllocations::record_frame`: `allocation_ranges_since_open`, `sources_named`). Its slots
//! and outboxes then take the places of the buffers that its plan writes (`with_slots`). No written
//! buffer has its home in an inbox or a weight (`check_sources_unwritten`), so no slot replaces
//! one.
//!
//! The statement holds before any record (`lemma_marked_none`), for the homes of one record
//! (`lemma_record_marked`), and after one more record (`lemma_marked_grow`). It depends only on a
//! record's homes and plan, which are fixed before the record's first submission.
#[cfg(verus_keep_ghost)]
use {
    super::super::SessionPlaces,
    super::{marked_ranges, record_marked},
    crate::session::homes::opened::{allocation_ranges_since_open, sources_named},
    crate::session::homes::slots::{
        alone_first, lemma_with_slots_len, lemma_with_slots_shape, with_slots,
    },
    crate::session::homes::{
        allocation_fits_range, allocation_ranges_ok, is_source, AllocationRange,
    },
    coral_plan_ir::data::{DeploymentData, FrameData},
    coral_spec::execution::run::Run,
};
use vstd::prelude::*;

verus! {

/// No slot replaces a source: a buffer that gets a slot has an allocation whose home at startup is
/// neither an inbox nor a weight. The path proves it when it takes a record's slots: every slot
/// that it may take is for a buffer outside the sources (`take::take_right`).
#[verifier::opaque]
pub open spec fn slots_off_sources(
    f: FrameData,
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    slots: Seq<(int, AllocationRange)>,
) -> bool {
    forall|j: int|
        0 <= j < slots.len() ==> {
            let b = (#[trigger] slots[j]).0;
            let a = f.buffers@[b].alloc as int;
            0 <= b < f.buffers@.len() && a < at.len() && at[a] < made.len() && !is_source(
                made[at[a] as int],
            )
        }
}

/// A home that no slot replaces is unchanged.
proof fn lemma_home_stays(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    slots: Seq<(int, AllocationRange)>,
    i: int,
)
    requires
        allocation_ranges_ok(f, hs, at),
        0 <= i < hs.len(),
        forall|j: int|
            0 <= j < slots.len() ==> alone_first(f, #[trigger] slots[j].0)
                && at[f.buffers@[slots[j].0].alloc as int] != i,
    ensures
        with_slots(f, hs, at, slots)[i] == hs[i],
    decreases slots.len(),
{
    if slots.len() > 0 {
        let rest = slots.drop_last();
        let n = slots.len() - 1;
        assert forall|j: int| 0 <= j < rest.len() implies alone_first(f, #[trigger] rest[j].0)
            && at[f.buffers@[rest[j].0].alloc as int] != i by {
            assert(rest[j] == slots[j]);
        }
        lemma_home_stays(f, hs, at, rest, i);
        lemma_with_slots_shape(f, hs, at, rest, i);
        assert(slots.last() == slots[n]);
        assert(alone_first(f, slots[n].0));
        assert(at[f.buffers@[slots[n].0].alloc as int] < hs.len()) by {
            reveal(allocation_ranges_ok);
            reveal(alone_first);
            assert(allocation_fits_range(f, hs, at, f.buffers@[slots[n].0].alloc as int));
        }
    }
}

/// **The homes of one record keep the meaning of the marks.** `s`: the homes over which its frame
/// was made. `slots`: the slots that it put in afterwards.
pub proof fn lemma_record_marked(
    d: DeploymentData,
    f: FrameData,
    p: SessionPlaces,
    made: Seq<AllocationRange>,
    s: Seq<AllocationRange>,
    at: Seq<usize>,
    slots: Seq<(int, AllocationRange)>,
)
    requires
        allocation_ranges_ok(f, s, at),
        allocation_ranges_since_open(d, made, s, p.start),
        sources_named(s, at, p.start),
        forall|j: int| 0 <= j < slots.len() ==> alone_first(f, #[trigger] slots[j].0),
        slots_off_sources(f, made, at, slots),
    ensures
        record_marked(made, p.start, with_slots(f, s, at, slots), at),
{
    let t = with_slots(f, s, at, slots);
    reveal(record_marked);
    assert forall|a: int| 0 <= a < at.len() && (#[trigger] at[a]) < made.len() implies at[a]
        < t.len() && (is_source(made[at[a] as int]) ==> p.start <= t[at[a] as int].first) by {
        let i = at[a] as int;
        reveal(allocation_ranges_since_open);
        lemma_with_slots_len(f, s, at, slots);
        assert(s[i] == made[i] || crate::session::homes::opened::is_renamed_allocation_range(
            d,
            made[i],
            s[i],
            p.start,
        ));
        if is_source(made[i]) {
            assert forall|j: int| 0 <= j < slots.len() implies alone_first(f, #[trigger] slots[j].0)
                && at[f.buffers@[slots[j].0].alloc as int] != i by {
                reveal(slots_off_sources);
            }
            lemma_home_stays(f, s, at, slots, i);
            reveal(sources_named);
            assert(is_source(s[at[a] as int]));
        }
    }
}

/// `marked_ranges` holds before any record.
pub proof fn lemma_marked_none(r: Run, p: SessionPlaces, made: Seq<AllocationRange>)
    requires
        r.invocations.len() == 0,
    ensures
        marked_ranges(r, p, made),
{
    reveal(marked_ranges);
}

/// **`marked_ranges` still holds after one more record.** Run `r2` is `r` with that record, whose
/// homes keep the meaning of the marks.
pub proof fn lemma_marked_grow(
    r: Run,
    p: SessionPlaces,
    r2: Run,
    p2: SessionPlaces,
    made: Seq<AllocationRange>,
)
    requires
        marked_ranges(r, p, made),
        r2.invocations.len() == r.invocations.len() + 1,
        forall|k: int|
            0 <= k < r.invocations.len() ==> (#[trigger] r2.invocations[k]).plan
                == r.invocations[k].plan,
        forall|k: int|
            0 <= k < r.invocations.len() ==> #[trigger] (p2.invocation_homes)(k) == (
            p.invocation_homes)(k),
        p2.allocation_homes == p.allocation_homes && p2.start == p.start,
        ({
            let n = r.invocations.len() as int;
            record_marked(
                made,
                p.start,
                (p2.invocation_homes)(n),
                (p.allocation_homes)(r2.invocations[n].plan as int),
            )
        }),
    ensures
        marked_ranges(r2, p2, made),
{
    reveal(marked_ranges);
    assert forall|k: int| 0 <= k < r2.invocations.len() implies record_marked(
        made,
        p2.start,
        #[trigger] (p2.invocation_homes)(k),
        (p2.allocation_homes)(r2.invocations[k].plan as int),
    ) by {
        if k < r.invocations.len() {
            assert(r2.invocations[k].plan == r.invocations[k].plan);
            assert(record_marked(
                made,
                p.start,
                (p.invocation_homes)(k),
                (p.allocation_homes)(r.invocations[k].plan as int),
            ));
        }
    }
}

} // verus!
