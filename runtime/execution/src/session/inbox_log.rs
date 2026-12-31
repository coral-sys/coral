//! **No two records of a run share an inbox name.**
//!
//! The session keeps a log of the names it gave (`SessionAllocations::log`). It makes the homes of
//! each record by one call, `SessionAllocations::record_frame`, which gives every inbox of the
//! record's plan a new name. The length of the log before each such call (`marks`) tells which
//! entries belong to which record. `names_kept` states this for a run.
//!
//! Two facts follow from it. `names_logged` (`args_given.rs`): every home at or above `start` is an
//! entry of the log, whose entries are in order. `names_of_one_record` (`rules/host_homes.rs`): the
//! homes that two records give to allocations of their own plans share no address if both are at or
//! above `start` (`lemma_names_of_one_record`).
//!
//! `names_kept` holds before any record (`lemma_no_names`), after one more record
//! (`lemma_names_grow`), and after names that no record gets (`lemma_names_unused`). It depends
//! only on the homes and the plan of a record, and the frame is made before the first submission.
//! So it also covers a record in flight and one that stopped part way.
//!
//! A frame that was refused, or that no record used, leaves names in the log that belong to no
//! record. So `marks[k]..marks[k + 1]` contains all names of record `k` and may contain others.
//! What matters is that the intervals of two records do not overlap, which requires that frames are
//! made in the order in which the records are submitted.
//!
//! A record's staging slots and outboxes are put in after its frame is made. Each is a whole entry
//! of the list made at startup, below `start`, so the record's names are unchanged
//! (`lemma_slots_put`).
//!
//! The session marks a home as an inbox (`AllocationRangeKind::Inbox`) when it lists its memory.
//! `names_kept` does not depend on the mark: a home without a new name lies where it was made,
//! below `start`. Another fact does depend on it: every host buffer that a plan reads and never
//! writes is at or above `start`.
//!
//! `names_kept` says nothing about a home in which the record's plan has no allocation. Such a home
//! may have the name of an earlier record.
#[cfg(verus_keep_ghost)]
use super::args_given::{home_at, names_logged, offsets_apart};
#[cfg(verus_keep_ghost)]
use super::homes::allocation_ranges_ok;
#[cfg(verus_keep_ghost)]
use super::homes::slots::{alone_first, lemma_with_slots_len, lemma_with_slots_shape, with_slots};
use super::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use super::host_writes::{records_placed, SessionPlaces};
#[cfg(verus_keep_ghost)]
use super::inbox_names::{ranges_logged, named_between, names_in_order, own_entry};
#[cfg(verus_keep_ghost)]
use super::rules::host_homes::names_of_one_record;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::FrameData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The log of the names that a session gave, and which of them belong to which record.
pub ghost struct NameLog {
    /// Every name, as the home that got it, in the order in which they were given
    /// (`SessionAllocations::log`).
    pub names: Seq<AllocationRange>,
    /// The length of `names` before the homes of each record were made, and then its length after
    /// the last record.
    pub marks: Seq<int>,
}

/// **Each record of the run has names of its own.** The log `names` is in order. The homes of
/// record `k` at or above `start` are entries of it, and those of its own plan's allocations are
/// among the entries `marks[k]..marks[k + 1]`. The session must provide this. It makes the homes of
/// its records in the order of their submission, each by `SessionAllocations::record_frame`.
#[verifier::opaque]
pub open spec fn names_kept(r: Run, p: SessionPlaces, l: NameLog) -> bool {
    &&& names_in_order(l.names)
    &&& l.marks.len() == r.invocations.len() + 1
    &&& forall|k: int, k2: int|
        0 <= k <= k2 < l.marks.len() ==> #[trigger] l.marks[k] <= #[trigger] l.marks[k2]
    &&& l.marks[r.invocations.len() as int] <= l.names.len()
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> ranges_logged(
            #[trigger] (p.invocation_homes)(k),
            l.names,
            p.start,
        )
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> named_between(
            l.names,
            l.marks[k],
            l.marks[k + 1],
            #[trigger] (p.invocation_homes)(k),
            (p.allocation_homes)(r.invocations[k].plan as int),
            p.start,
        )
}

/// Before any record there is no name.
pub proof fn lemma_no_names(r: Run, p: SessionPlaces)
    requires
        r.invocations.len() == 0,
    ensures
        names_kept(r, p, NameLog { names: Seq::empty(), marks: seq![0] }),
{
    reveal(names_kept);
    reveal(names_in_order);
}

/// `t` is `s` with slots put in: a home that differs lies below `start`.
#[verifier::opaque]
pub open spec fn slots_put(s: Seq<AllocationRange>, t: Seq<AllocationRange>, start: int) -> bool {
    t.len() == s.len() && forall|i: int|
        0 <= i < t.len() ==> #[trigger] t[i] == s[i] || t[i].first < start
}

/// Putting in a record's slots (`with_slots`) gives `slots_put` if each slot lies below `start`, as
/// every home made at startup does.
pub proof fn lemma_slots_put(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    slots: Seq<(int, AllocationRange)>,
    start: int,
)
    requires
        allocation_ranges_ok(f, hs, at),
        forall|j: int| 0 <= j < slots.len() ==> alone_first(f, #[trigger] slots[j].0),
        forall|j: int| 0 <= j < slots.len() ==> (#[trigger] slots[j]).1.first < start,
    ensures
        slots_put(hs, with_slots(f, hs, at, slots), start),
{
    let t = with_slots(f, hs, at, slots);
    lemma_with_slots_len(f, hs, at, slots);
    reveal(slots_put);
    assert forall|i: int| 0 <= i < t.len() implies #[trigger] t[i] == hs[i] || t[i].first
        < start by {
        lemma_with_slots_shape(f, hs, at, slots, i);
    }
}

/// **Names that belong to no record keep `names_kept`.** A refused frame, or a frame for a
/// submission that was then refused (no free slot, a full queue), extends the log from `l.names` to
/// `more` and adds no record. The names of the next record come after them.
pub proof fn lemma_names_unused(r: Run, p: SessionPlaces, l: NameLog, more: Seq<AllocationRange>)
    requires
        names_kept(r, p, l),
        l.names.is_prefix_of(more),
        names_in_order(more),
    ensures
        names_kept(r, p, NameLog { names: more, ..l }),
{
    let start = p.start;
    reveal(names_kept);
    reveal(slots_put);
    assert(l.names.len() <= more.len());
    assert forall|k: int| 0 <= k < r.invocations.len() implies ranges_logged(
        #[trigger] (p.invocation_homes)(k),
        more,
        start,
    ) by {
        lemma_logged_more((p.invocation_homes)(k), (p.invocation_homes)(k), l.names, more, start);
    }
    assert forall|k: int| 0 <= k < r.invocations.len() implies named_between(
        more,
        l.marks[k],
        l.marks[k + 1],
        #[trigger] (p.invocation_homes)(k),
        (p.allocation_homes)(r.invocations[k].plan as int),
        start,
    ) by {
        lemma_between_more(
            l.names,
            more,
            l.marks[k],
            l.marks[k + 1],
            (p.invocation_homes)(k),
            (p.allocation_homes)(r.invocations[k].plan as int),
            start,
        );
    }
}

/// A record's own entries keep their positions when the log grows.
proof fn lemma_between_more(
    names: Seq<AllocationRange>,
    more: Seq<AllocationRange>,
    lo: int,
    hi: int,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    start: int,
)
    requires
        named_between(names, lo, hi, hs, at, start),
        names.is_prefix_of(more),
    ensures
        named_between(more, lo, hi, hs, at, start),
{
    reveal(named_between);
    assert forall|a: int|
        0 <= a < at.len() && start <= (#[trigger] hs[at[a] as int]).first implies exists|c: int|
        own_entry(lo, c) && c < hi && 0 <= c < more.len() && hs[at[a] as int]
            == #[trigger] more[c] by {
        let c = choose|c: int|
            own_entry(lo, c) && c < hi && 0 <= c < names.len() && hs[at[a] as int]
                == #[trigger] names[c];
        assert(more[c] == names[c]);
    }
}

/// **`names_kept` still holds after one more record.** Run `r2` is `r` with that record. Its frame
/// was made over the homes `made` by a call that extended the log from `names` to `more`
/// (`SessionAllocations::record_frame`), and `p2.invocation_homes` gives the record these homes
/// with its slots.
pub proof fn lemma_names_grow(
    r: Run,
    p: SessionPlaces,
    l: NameLog,
    r2: Run,
    p2: SessionPlaces,
    more: Seq<AllocationRange>,
    made: Seq<AllocationRange>,
)
    requires
        names_kept(r, p, l),
        r2.invocations.len() == r.invocations.len() + 1,
        forall|k: int|
            0 <= k < r.invocations.len() ==> (#[trigger] r2.invocations[k]).plan
                == r.invocations[k].plan,
        forall|k: int|
            0 <= k < r.invocations.len() ==> #[trigger] (p2.invocation_homes)(k) == (
            p.invocation_homes)(k),
        p2.allocation_homes == p.allocation_homes && p2.start == p.start,
        l.names.is_prefix_of(more),
        names_in_order(more) && ranges_logged(made, more, p.start),
        ({
            let q = r2.invocations[r.invocations.len() as int].plan as int;
            let at = (p.allocation_homes)(q);
            &&& named_between(more, l.names.len() as int, more.len() as int, made, at, p.start)
            &&& forall|a: int| 0 <= a < at.len() ==> (#[trigger] at[a]) < made.len()
        }),
        slots_put(made, (p2.invocation_homes)(r.invocations.len() as int), p.start),
    ensures
        names_kept(r2, p2, NameLog { names: more, marks: l.marks.push(more.len() as int) }),
{
    let n = r.invocations.len() as int;
    let m2 = l.marks.push(more.len() as int);
    let start = p.start;
    reveal(names_kept);
    reveal(slots_put);
    assert(l.names.len() <= more.len());
    assert forall|k: int, k2: int| 0 <= k <= k2 < m2.len() implies #[trigger] m2[k]
        <= #[trigger] m2[k2] by {
        if k <= n {
            assert(l.marks[k] <= l.marks[n]);
        }
    }
    assert forall|k: int| 0 <= k < r2.invocations.len() implies ranges_logged(
        #[trigger] (p2.invocation_homes)(k),
        more,
        start,
    ) by {
        if k < n {
            assert((p2.invocation_homes)(k) == (p.invocation_homes)(k));
            lemma_logged_more(
                (p.invocation_homes)(k),
                (p.invocation_homes)(k),
                l.names,
                more,
                start,
            );
        } else {
            lemma_logged_more(made, (p2.invocation_homes)(k), more, more, start);
        }
    }
    assert forall|k: int| 0 <= k < r2.invocations.len() implies named_between(
        more,
        m2[k],
        m2[k + 1],
        #[trigger] (p2.invocation_homes)(k),
        (p2.allocation_homes)(r2.invocations[k].plan as int),
        start,
    ) by {
        if k < n {
            assert((p2.invocation_homes)(k) == (p.invocation_homes)(k) && r2.invocations[k].plan
                == r.invocations[k].plan);
            lemma_between_more(
                l.names,
                more,
                l.marks[k],
                l.marks[k + 1],
                (p.invocation_homes)(k),
                (p.allocation_homes)(r.invocations[k].plan as int),
                start,
            );
        } else {
            assert(l.marks[n] <= l.names.len());
            reveal(named_between);
            let (hs, at) = (
                (p2.invocation_homes)(n),
                (p.allocation_homes)(r2.invocations[n].plan as int),
            );
            assert forall|a: int|
                0 <= a < at.len() && start <= (#[trigger] hs[at[a] as int]).first implies exists|
                c: int,
            |
                own_entry(m2[n], c) && c < m2[n + 1] && 0 <= c < more.len() && hs[at[a] as int]
                    == #[trigger] more[c] by {
                assert(hs[at[a] as int] == made[at[a] as int]);
                let c = choose|c: int|
                    own_entry(l.names.len() as int, c) && 0 <= c < more.len() && made[at[a] as int]
                        == #[trigger] more[c];
                assert(more[c] == made[at[a] as int]);
            }
        }
    }
}

/// Homes are still logged after slots are put in and after the log grows.
proof fn lemma_logged_more(
    s: Seq<AllocationRange>,
    t: Seq<AllocationRange>,
    names: Seq<AllocationRange>,
    more: Seq<AllocationRange>,
    start: int,
)
    requires
        ranges_logged(s, names, start),
        names.is_prefix_of(more),
        slots_put(s, t, start),
    ensures
        ranges_logged(t, more, start),
{
    reveal(ranges_logged);
    reveal(slots_put);
    assert forall|i: int| 0 <= i < t.len() && start <= (#[trigger] t[i]).first implies exists|
        c: int,
    |
        0 <= c < more.len() && t[i] == #[trigger] more[c] by {
        assert(t[i] == s[i]);
        let c = choose|c: int| 0 <= c < names.len() && s[i] == #[trigger] names[c];
        assert(more[c] == names[c]);
    }
}

/// **`names_logged`**, from which `names_apart` follows.
pub proof fn lemma_names_logged(r: Run, p: SessionPlaces, l: NameLog)
    requires
        names_kept(r, p, l),
    ensures
        names_logged(r, p, l.names),
{
    reveal(names_kept);
    reveal(names_logged);
    reveal(names_in_order);
    assert forall|k: int, i: int|
        0 <= k < r.invocations.len() && 0 <= i < (p.invocation_homes)(k).len() && p.start <= (
        #[trigger] (p.invocation_homes)(k)[i]).first implies exists|c: int|
        0 <= c < l.names.len() && (p.invocation_homes)(k)[i] == #[trigger] l.names[c] by {
        assert(ranges_logged((p.invocation_homes)(k), l.names, p.start));
        reveal(ranges_logged);
    }
}

/// **The names of two records share no address** (`names_of_one_record`), which the order of host
/// work uses (`rules/host_homes.rs`).
pub proof fn lemma_names_of_one_record(d: Deployment, r: Run, p: SessionPlaces, l: NameLog)
    requires
        records_placed(d, r, p),
        names_kept(r, p, l),
    ensures
        names_of_one_record(r, p),
{
    reveal(names_of_one_record);
    assert forall|k: int, k2: int, a: int, a2: int|
        #![trigger home_at(p, k, r.invocations[k].plan as int, a), home_at(p, k2, r.invocations[k2].plan as int, a2)]
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && k != k2 && 0 <= a
            < p.frames[r.invocations[k].plan as int].allocs@.len() && 0 <= a2
            < p.frames[r.invocations[k2].plan as int].allocs@.len() && p.start <= home_at(
            p,
            k,
            r.invocations[k].plan as int,
            a,
        ).first && p.start <= home_at(
            p,
            k2,
            r.invocations[k2].plan as int,
            a2,
        ).first implies offsets_apart(
        home_at(p, k, r.invocations[k].plan as int, a),
        home_at(p, k2, r.invocations[k2].plan as int, a2),
    ) by {
        let c = lemma_own_entry(d, r, p, l, k, a);
        let c2 = lemma_own_entry(d, r, p, l, k2, a2);
        reveal(names_kept);
        reveal(names_in_order);
        if k < k2 {
            assert(l.marks[k + 1] <= l.marks[k2]);
            assert(l.names[c].first + l.names[c].size < l.names[c2].first);
        } else {
            assert(l.marks[k2 + 1] <= l.marks[k]);
            assert(l.names[c2].first + l.names[c2].size < l.names[c].first);
        }
    }
}

/// The log entry with the name that record `k` gave to allocation `a` of its plan.
proof fn lemma_own_entry(d: Deployment, r: Run, p: SessionPlaces, l: NameLog, k: int, a: int) -> (c:
    int)
    requires
        records_placed(d, r, p),
        names_kept(r, p, l),
        0 <= k < r.invocations.len(),
        0 <= a < p.frames[r.invocations[k].plan as int].allocs@.len(),
        p.start <= home_at(p, k, r.invocations[k].plan as int, a).first,
    ensures
        l.marks[k] <= c < l.marks[k + 1] && 0 <= c < l.names.len() && home_at(
            p,
            k,
            r.invocations[k].plan as int,
            a,
        ) == l.names[c],
{
    let q = r.invocations[k].plan as int;
    let (hs, at) = ((p.invocation_homes)(k), (p.allocation_homes)(q));
    assert(at.len() == p.frames[q].allocs@.len()) by {
        reveal(records_placed);
        assert(r.invocations[k].plan as int == q);
        reveal(allocation_ranges_ok);
    }
    reveal(names_kept);
    assert(named_between(l.names, l.marks[k], l.marks[k + 1], hs, at, p.start));
    reveal(named_between);
    assert(p.start <= hs[at[a] as int].first);
    choose|c: int|
        own_entry(l.marks[k], c) && c < l.marks[k + 1] && 0 <= c < l.names.len() && hs[at[a] as int]
            == #[trigger] l.names[c]
}

} // verus!
