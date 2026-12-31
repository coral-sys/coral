//! The integer forward pass, executable. The source slot of each int_pre fact
//! (`UnitData::int_srcs`) says where the fact comes from: the plan's entry or an event's int_post,
//! which must state the very same fact, or the parameter ranges, from which it must follow. In the
//! first two cases no earlier unit wrote a tile the fact reads unless it happens before (or is) the
//! source. Where a unit not ordered before a `Post` source writes such a tile, a second look goes
//! by bytes (`write_spares`): the unit may stay if no write of it meets a word of the fact. Exit
//! facts are checked in the same way, but may not come from the parameter ranges and get no second
//! look.
//!
//! One pass in submission order over the write marks and the units' clocks: per fact, one lookup
//! per (tile, stream), so the cost is linear in units for a fixed STREAM_CAP. A second look adds a
//! walk over the units before the reader.
//!
//! The data result (`fact_src_data`) is what the proof of
//! `int_facts_sourced` reads.
//!
//! A `Post` source is an event of an earlier unit, or an event of the reader's own unit that is one
//! of the reader's `preds`. Every other event of the source's unit runs before the source, runs
//! after the reader (one unit alone), or writes no tile the fact reads; so no order that respects
//! `preds` puts an overwrite between the two.
//!
//! Limit (sound, refusing more than needed): when the source is the plan's entry or an earlier
//! unit, the reader unit's own earlier events may write no tile the fact reads.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::share_card;
use coral_graph_ir::steps::add_steps;
use crate::tiles::*;
use crate::lists::*;
use crate::order::*;
use coral_plan_ir::refusal::*;
use crate::touch::*;
use coral_plan_ir::terms::*;
use coral_plan_ir::data::*;
use crate::meet::check_share_card;
use crate::read_places::*;
use crate::event_tiles::EventTiles;
use crate::shared_answers::SharedAnswers;
use crate::write_spares::check_event_spares_always;
#[cfg(verus_keep_ghost)]
use crate::write_spares::event_spares_always;
use crate::int_args::*;
use coral_plan_ir::ids::*;
use coral_collections::ragged::Ragged;
use coral_collections::nested_lists::NestedLists;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Refusals
/// An integer fact's post source and its reader share no device (`share_card`): no device runs one
/// and may be touched by the other, so the sync edge between their units does not order them.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_POST_NOT_MEET: &'static str =
    "the fact's post source and its reader do not meet on a device";

/// An integer fact's post source names an event that its unit's contract does not have.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_POST_NO_EVENT: &'static str = "the fact's post source is not an event of its unit";

/// An integer fact's post source is in the reader's own unit, and the reader does not list it among
/// its `preds`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_POST_NOT_ORDERED: &'static str =
    "the fact's post source in the reader's unit is not one of the reader's preds";

/// An event of the reader's unit that may run between the post source there and the reader writes a
/// tile of the fact.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_OWN_OVERWRITE: &'static str =
    "another event of the reader's unit may write the fact's tiles between its post source and the reader";

/// An event of the reader's unit before the reader writes a tile of a fact that comes from the
/// entry or an earlier unit.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const FEATURE_OWN_WRITE: &'static str =
    "an earlier event of the reading unit writing a tile its fact reads";

/// A reaching-definitions refusal at unit `unit` (`None`: the plan's exit or the plan as a whole),
/// with its numbers.
pub fn reach_refusal(cause: &'static str, unit: Option<UnitIx>, values: Vec<i64>) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site { plan: None, unit, contract: None, buffer: None, port: None, node: None },
        values,
    }
}

/// One number, for a refusal.
pub fn refusal_number(a: usize) -> (r: Vec<i64>) {
    vec![a as i64]
}

/// Two numbers, for a refusal (event, fact).
pub fn refusal_number_pair(a: usize, b: usize) -> (r: Vec<i64>) {
    vec![a as i64, b as i64]
}

// ---------------------------------------------------------------- Facts compared as data
/// Two lists of guards are the same core guards: `terms::affines_eq`, which says it one way alone.
fn guards_same(a: &Vec<AffineData>, b: &Vec<AffineData>) -> (r: bool)
    ensures
        r == (affines_den(a@) == affines_den(b@)),
{
    if a.len() != b.len() {
        assert(affines_den(a@).len() != affines_den(b@).len());
        return false;
    }
    let mut k: usize = 0;
    while k < a.len()
        invariant
            a@.len() == b@.len(),
            k <= a@.len(),
            forall|j: int| 0 <= j < k ==> #[trigger] affines_den(a@)[j] == affines_den(b@)[j],
        decreases a@.len() - k,
    {
        if !affine_eq(&a[k], &b[k]) {
            assert(affines_den(a@)[k as int] != affines_den(b@)[k as int]);
            return false;
        }
        k += 1;
    }
    proof {
        assert(affines_den(a@) =~= affines_den(b@));
    }
    true
}

/// Two integer facts are the same core fact (a `Stores` is never matched here).
pub fn int_fact_eq(a: &AssertData, b: &AssertData) -> (r: bool)
    ensures
        r == (a.den() == b.den() && !(a.den() is Stores)),
{
    reveal(AssertData::den);
    match (a, b) {
        (
            AssertData::AllHold { rank: r1, bounds: b1, guards: g1, conclusion: c1 },
            AssertData::AllHold { rank: r2, bounds: b2, guards: g2, conclusion: c2 },
        ) => *r1 == *r2 && linears_eq(b1, b2) && guards_same(g1, g2) && affine_eq(c1, c2),
        (
            AssertData::Distinct { rank: r1, bounds: b1, guards: g1, value: v1 },
            AssertData::Distinct { rank: r2, bounds: b2, guards: g2, value: v2 },
        ) => *r1 == *r2 && linears_eq(b1, b2) && guards_same(g1, g2) && affine_eq(v1, v2),
        (
            AssertData::Apart { left: l1, right: r1 },
            AssertData::Apart { left: l2, right: r2 },
        ) => family_eq(l1, l2) && family_eq(r1, r2),
        // Facts of two different kinds are never the same fact.
        _ => false,
    }
}

/// Two families of `Apart` facts are the same core family.
fn family_eq(a: &FamilyData, b: &FamilyData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    a.rank == b.rank && linears_eq(&a.bounds, &b.bounds) && guards_same(&a.guards, &b.guards)
        && affine_eq(&a.value, &b.value)
}

// ---------------------------------------------------------------- Buffers a fact reads
fn affine_bufs_below(a: &AffineData, nb: usize) -> (r: bool) {
    let mut k: usize = 0;
    while k < a.words.len()
        decreases a.words@.len() - k,
    {
        if a.words[k].1.buffer.0 >= nb as u64 {
            return false;
        }
        k += 1;
    }
    true
}

/// Every buffer a family's guards and value read is below `nb`.
fn family_bufs_below(fam: &FamilyData, nb: usize) -> (r: bool) {
    let mut g: usize = 0;
    let mut inside = affine_bufs_below(&fam.value, nb);
    while g < fam.guards.len() && inside
        decreases fam.guards@.len() - g,
    {
        inside = affine_bufs_below(&fam.guards[g], nb);
        g += 1;
    }
    inside
}

/// Why `lists::list_assert` refused an integer fact (`exit`: the plan's exit fact, else a unit's
/// precondition). A refusal hint only: the listing is what the proof reads. Past the shape and
/// buffer checks, `inside::check_range_in_buffer` is the only refusal left, so the last cause is an
/// index outside its buffer.
pub fn fact_read_cause(f: &AssertData, nb: usize, exit: bool) -> (r: &'static str) {
    let (rank, bounds, gs, c) = match f {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        AssertData::Distinct { rank, bounds, guards, value } => (rank, bounds, guards, value),
        AssertData::Apart { left, right } => {
            // Name the first family that breaks a rank or buffer rule; else the last cause, as for
            // one family.
            let bad_left = left.rank != left.bounds.len() as u64 || !family_bufs_below(left, nb);
            let fam = if bad_left {
                left
            } else {
                right
            };
            (&fam.rank, &fam.bounds, &fam.guards, &fam.value)
        },
        AssertData::Stores { .. } => {
            return "an integer precondition is a Stores fact";
        },
    };
    if *rank != bounds.len() as u64 {
        return if exit {
            "an exit fact's rank differs from its bound count"
        } else {
            "an integer fact's rank differs from its bound count"
        };
    }
    let mut g: usize = 0;
    let mut inside = affine_bufs_below(c, nb);
    while g < gs.len() && inside
        decreases gs@.len() - g,
    {
        inside = affine_bufs_below(&gs[g], nb);
        g += 1;
    }
    if !inside {
        return if exit {
            "an exit fact reads a buffer outside the frame"
        } else {
            "an integer fact reads a buffer outside the frame"
        };
    }
    if exit {
        "an exit fact indexes past the end of its buffer"
    } else {
        "an integer fact indexes past the end of its buffer"
    }
}

/// The unit-to-tile write relation tracked by the write marks.
// verus-lint: allow(no-new-open-spec): the write relation of the access lists, which marks_ok reads
pub open spec fn write_relation(a: Seq<Access>) -> spec_fn(int, int) -> bool {
    |u: int, t: int| writes(a, u, t)
}

/// No unit before `c` writes a tile of `ts`.
#[verifier::opaque]
pub open spec fn quiet_entry(a: Seq<Access>, c: int, ts: Seq<usize>) -> bool {
    forall|w: int, k: int|
        0 <= w < c && 0 <= k < ts.len() ==> !#[trigger] writes(a, w, ts[k] as int)
}

/// Every unit before `c` that writes a tile of `ts` is the unit `s` or ordered before it.
#[verifier::opaque]
pub open spec fn quiet_post(
    us: Seq<UnitData>,
    a: Seq<Access>,
    c: int,
    s: int,
    ts: Seq<usize>,
) -> bool {
    forall|w: int, k: int|
        0 <= w < c && 0 <= k < ts.len() && #[trigger] writes(a, w, ts[k] as int) ==> upto(
            us,
            w as nat,
            s as nat,
        )
}

/// Every event of contract `k` spares fact `f` by its bytes.
#[verifier::opaque]
pub open spec fn unit_spares_fact(fr: FrameData, k: ContractData, f: AssertData) -> bool {
    forall|j: int|
        0 <= j < k.events@.len() ==> event_spares_always(fr, #[trigger] k.events@[j], f.den())
}

/// Every unit before `c` that writes a tile of `ts` is the unit `s`, or ordered before it, or
/// spares fact `f` by its bytes.
#[verifier::opaque]
pub open spec fn quiet_or_spares(
    p: PlanData,
    ks: Seq<ContractData>,
    a: Seq<Access>,
    c: int,
    s: int,
    ts: Seq<usize>,
    f: AssertData,
) -> bool {
    forall|w: int, k: int|
        0 <= w < c && 0 <= k < ts.len() && #[trigger] writes(a, w, ts[k] as int) ==> upto(
            p.units@,
            w as nat,
            s as nat,
        ) || unit_spares_fact(p.frame, ks[p.units@[w].contract.0 as int], f)
}

/// No tile of `xs` is a tile of `ys`.
#[verifier::opaque]
pub open spec fn apart(xs: Seq<usize>, ys: Seq<usize>) -> bool {
    forall|i: int, k: int|
        0 <= i < xs.len() && 0 <= k < ys.len() ==> #[trigger] xs[i] != #[trigger] ys[k]
}

/// Event `j2` of `k` writes no tile of `ts` (through some full tile listing of it).
#[verifier::opaque]
pub open spec fn event_quiet(fr: FrameData, k: ContractData, j2: int, ts: Seq<usize>) -> bool {
    exists|acc: Access| #[trigger]
        event_listed(fr, acc, k.events@[j2]) && event_fits(fr, k.events@[j2]) && apart(
            acc.writes@,
            ts,
        )
}

/// The consumer unit's events before `j` write no tile of `ts`.
#[verifier::opaque]
pub open spec fn own_quiet(fr: FrameData, k: ContractData, j: int, ts: Seq<usize>) -> bool {
    forall|j2: int| 0 <= j2 < j ==> #[trigger] event_quiet(fr, k, j2, ts)
}

/// Event `j2` is a declared predecessor of event `e` of `k`.
#[verifier::opaque]
pub open spec fn is_predecessor(k: ContractData, e: int, j2: int) -> bool {
    exists|p: int| 0 <= p < k.events@[e].preds@.len() && #[trigger] k.events@[e].preds@[p] == j2
}

/// `preds` alone keep event `j2` of the source's unit from running between source event `e` and the
/// reader: `j2` runs before `e`; or the reader is event `reader` of the same unit, and `j2` is that
/// event or runs after it. One look at the direct lists is enough: rule `Order` refuses a contract
/// whose `preds` are not closed (`hb::check_order_rule`, which gives the core's `plans_closed`).
#[verifier::opaque]
pub open spec fn never_between(k: ContractData, e: int, reader: Option<int>, j2: int) -> bool {
    is_predecessor(k, e, j2) || match reader {
        Some(j) => j2 == j || is_predecessor(k, j2, j),
        None => false,
    }
}

/// Every event of the source's unit other than source event `e` never runs between `e` and the
/// reader, or writes no tile of `ts`. `reader` is the reading event when it is in the same unit;
/// with `None` (a later unit, or the plan's exit) every event of the unit may still run after `e`.
#[verifier::opaque]
pub open spec fn src_unit_quiet(
    fr: FrameData,
    k: ContractData,
    e: int,
    reader: Option<int>,
    ts: Seq<usize>,
) -> bool {
    forall|j2: int|
        0 <= j2 < k.events@.len() && j2 != e ==> #[trigger] never_between(k, e, reader, j2)
            || event_quiet(fr, k, j2, ts)
}

/// Source event `from` (`(s, e)`: event `e` of unit `s`) runs before its reader `to` (`(c, j)`),
/// and no event that may run between the two writes a tile of `ts`, or, in a unit between, a byte
/// that fact `f` reads. The two events meet, and they are events of one unit (`e` is one of the
/// reader's `preds`), or `s` is an earlier unit that the plan orders before `c`.
#[verifier::opaque]
pub open spec fn post_reaches(
    p: PlanData,
    ks: Seq<ContractData>,
    a: Seq<Access>,
    to: (int, int),
    from: (int, int),
    ts: Seq<usize>,
    f: AssertData,
) -> bool {
    let ((c, j), (s, e)) = (to, from);
    let us = p.units@;
    let k = ks[us[c].contract.0 as int];
    let k2 = ks[us[s].contract.0 as int];
    &&& 0 <= s <= c
    &&& 0 <= e < k2.events@.len()
    &&& if s == c {
        is_predecessor(k, j, e) && src_unit_quiet(p.frame, k, e, Some(j), ts)
    } else {
        &&& ordered(us, s as nat, c as nat)
        &&& src_unit_quiet(p.frame, k2, e, None, ts)
        &&& own_quiet(p.frame, k, j, ts)
    }
    &&& share_card(k2.events@[e].den(), k.events@[j].den())
    &&& quiet_or_spares(p, ks, a, c, s, ts, f)
}

/// Fact `index` that event `event` of `k` leaves is `f`, an integer fact.
// verus-lint: allow(no-new-open-spec): the verbatim match of a post source, read by the pass and by its proof
pub open spec fn post_is(k: ContractData, event: int, index: int, f: AssertData) -> bool {
    &&& 0 <= index < k.events@[event].int_post@.len()
    &&& k.events@[event].int_post@[index].den() == f.den()
    &&& !(f.den() is Stores)
}

/// Unit `u`'s source slots have its contract's shape.
#[verifier::opaque]
pub open spec fn srcs_shaped(p: PlanData, ks: Seq<ContractData>, u: int) -> bool {
    let k = ks[p.units@[u].contract.0 as int];
    &&& (p.units@[u].contract.0 as int) < ks.len()
    &&& p.units@[u].int_srcs@.len() == k.events@.len()
    &&& forall|j: int|
        0 <= j < k.events@.len() ==> (#[trigger] p.units@[u].int_srcs@[j]).srcs@.len()
            == k.events@[j].int_pre@.len()
}

/// Fact `f` fits the frame and every buffer it reads is listed in `ts` (`list_assert`).
// verus-lint: allow(no-new-open-spec): fits and listed, the two facts every fact lemma reads
pub open spec fn fact_ok(fr: FrameData, ts: Seq<usize>, f: AssertData) -> bool {
    assert_fits(fr, f) && assert_listed(fr, ts, f)
}

/// Every unit of the plan names a listed contract.
spec fn contracts_named(p: PlanData, ks: Seq<ContractData>) -> bool {
    forall|u: int| 0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < ks.len()
}

/// Fact `i` of event `j` of unit `c` has the source its slot names. Unless it follows from the
/// parameter ranges, nothing that may run between the source and the reader writes a tile of `ts`,
/// or, in a unit after a `Post` source, a byte that the fact reads.
#[verifier::opaque]
pub open spec fn src_reaches(
    p: PlanData,
    ks: Seq<ContractData>,
    a: Seq<Access>,
    c: int,
    j: int,
    i: int,
    ts: Seq<usize>,
) -> bool {
    let us = p.units@;
    let k = ks[us[c].contract.0 as int];
    let f = k.events@[j].int_pre@[i];
    match us[c].int_srcs@[j].srcs@[i] {
        SrcData::Entry(x) => {
            &&& (x as int) < p.entry@.len()
            &&& p.entry@[x as int].den() == f.den()
            &&& !(f.den() is Stores)
            &&& own_quiet(p.frame, k, j, ts)
            &&& quiet_entry(a, c, ts)
        },
        SrcData::Args => args_fact_data(p.frame, f),
        SrcData::Post { unit, event, index } => {
            &&& post_is(ks[us[unit as int].contract.0 as int], event as int, index as int, f)
            &&& post_reaches(p, ks, a, (c, j), (unit as int, event as int), ts, f)
        },
    }
}

/// **The data result for fact `i` of event `j` of unit `c`.**
#[verifier::opaque]
pub open spec fn fact_src_data(
    p: PlanData,
    ks: Seq<ContractData>,
    a: Seq<Access>,
    c: int,
    j: int,
    i: int,
) -> bool {
    let f = ks[p.units@[c].contract.0 as int].events@[j].int_pre@[i];
    exists|ts: Seq<usize>| #[trigger] fact_ok(p.frame, ts, f) && src_reaches(p, ks, a, c, j, i, ts)
}

/// Every fact of unit `c` has its data result.
#[verifier::opaque]
pub open spec fn unit_src_data(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>, c: int) -> bool {
    let k = ks[p.units@[c].contract.0 as int];
    &&& srcs_shaped(p, ks, c)
    &&& forall|j: int, i: int|
        0 <= j < k.events@.len() && 0 <= i < k.events@[j].int_pre@.len()
            ==> #[trigger] fact_src_data(p, ks, a, c, j, i)
}

/// **The data result for integer exit fact `x`**: as for an int_pre fact, with every unit of the
/// plan before it.
#[verifier::opaque]
pub open spec fn exit_src_data(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>, x: int) -> bool {
    let us = p.units@;
    let n = us.len() as int;
    let f = p.exit@[x];
    exists|ts: Seq<usize>|
        #![trigger fact_ok(p.frame, ts, f)]
        fact_ok(p.frame, ts, f) && match p.exit_srcs@[x] {
            SrcData::Entry(e) => (e as int) < p.entry@.len() && p.entry@[e as int].den() == f.den()
                && !(f.den() is Stores) && quiet_entry(a, n, ts),
            SrcData::Args => false,
            SrcData::Post { unit, event, index } => {
                let s = unit as int;
                let k2 = ks[us[s].contract.0 as int];
                &&& s < n
                &&& (us[s].contract.0 as int) < ks.len()
                &&& (event as int) < k2.events@.len()
                &&& post_is(k2, event as int, index as int, f)
                &&& quiet_post(us, a, n, s, ts)
                &&& src_unit_quiet(p.frame, k2, event as int, None, ts)
            },
        }
}

/// Every integer exit fact has its data result.
#[verifier::opaque]
pub open spec fn exits_src_data(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>) -> bool {
    &&& p.exit_srcs@.len() == p.exit@.len()
    &&& forall|x: int|
        0 <= x < p.exit@.len() && !(#[trigger] p.exit@[x].den() is Stores) ==> exit_src_data(
            p,
            ks,
            a,
            x,
        )
}

/// Two tile lists share no tile, computed.
pub fn check_tile_lists_apart(xs: &Vec<usize>, ys: &Vec<usize>, steps: &mut u64) -> (r: bool)
    ensures
        r ==> apart(xs@, ys@),
{  /* reveals */
    proof {
        reveal(apart);
    }
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            forall|i2: int, k: int|
                0 <= i2 < i && 0 <= k < ys@.len() ==> #[trigger] xs@[i2] != #[trigger] ys@[k],
        decreases xs@.len() - i,
    {  /* reveals */
        proof {
            reveal(apart);
        }
        let mut k: usize = 0;
        while k < ys.len()
            invariant
                i < xs@.len(),
                k <= ys@.len(),
                forall|i2: int, k2: int|
                    0 <= i2 < i && 0 <= k2 < ys@.len() ==> #[trigger] xs@[i2] != #[trigger] ys@[k2],
                forall|k2: int| 0 <= k2 < k ==> xs@[i as int] != #[trigger] ys@[k2],
            decreases ys@.len() - k,
        {  /* reveals */
            proof {
                reveal(apart);
            }
            *steps = add_steps(*steps, 1);
            if xs[i] == ys[k] {
                return false;
            }
            k += 1;
        }
        i += 1;
    }
    true
}

/// The events before `j` of unit `c` write no tile of `ts`, computed from their lists.
fn check_earlier_events_quiet(
    lists: &EventTiles,
    (c, j): (usize, usize),
    ts: &Vec<usize>,
    steps: &mut u64,
    Ghost(of): Ghost<(PlanData, Seq<ContractData>)>,
) -> (r: bool)
    requires
        lists.are_of(of.0, of.1),
        c < of.0.units@.len(),
        j <= of.1[of.0.units@[c as int].contract.0 as int].events@.len(),
    ensures
        r ==> own_quiet(of.0.frame, of.1[of.0.units@[c as int].contract.0 as int], j as int, ts@),
{
    proof {
        reveal(own_quiet);
    }
    let mut j2: usize = 0;
    while j2 < j
        invariant
            lists.are_of(of.0, of.1),
            c < of.0.units@.len(),
            j <= of.1[of.0.units@[c as int].contract.0 as int].events@.len(),
            forall|j3: int|
                0 <= j3 < j2 ==> #[trigger] event_quiet(
                    of.0.frame,
                    of.1[of.0.units@[c as int].contract.0 as int],
                    j3,
                    ts@,
                ),
        decreases j - j2,
    {
        if !lists.check_quiet((c, j2), ts, steps, Ghost(of.0), Ghost(of.1)) {
            return false;
        }
        j2 += 1;
    }
    true
}

/// Whether `j2` is listed among event `e`'s preds, computed.
fn check_is_predecessor(k: &ContractData, e: usize, j2: usize, steps: &mut u64) -> (r: bool)
    requires
        e < k.events@.len(),
    ensures
        r ==> is_predecessor(*k, e as int, j2 as int),
{  /* reveals */
    proof {
        reveal(is_predecessor);
    }
    let ps = &k.events[e].preds;
    let mut p: usize = 0;
    while p < ps.len()
        invariant
            e < k.events@.len(),
            *ps == k.events@[e as int].preds,
            p <= ps@.len(),
        decreases ps@.len() - p,
    {  /* reveals */
        proof {
            reveal(is_predecessor);
        }
        *steps = add_steps(*steps, 1);
        if ps[p] == j2 as u64 {
            return true;
        }
        p += 1;
    }
    false
}

/// The reading event as the statements count it.
spec fn reader_at(reader: Option<usize>) -> Option<int> {
    match reader {
        Some(j) => Some(j as int),
        None => None,
    }
}

/// Whether `preds` alone keep event `j2` from running between source event `e` and the reader,
/// computed.
fn check_never_between(
    k: &ContractData,
    e: usize,
    reader: Option<usize>,
    j2: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        e < k.events@.len(),
        j2 < k.events@.len(),
    ensures
        r ==> never_between(*k, e as int, reader_at(reader), j2 as int),
{
    proof {
        reveal(never_between);
    }
    check_is_predecessor(k, e, j2, steps) || match reader {
        Some(j) => j2 == j || check_is_predecessor(k, j2, j, steps),
        None => false,
    }
}

/// Every event of the source's unit `s`, whose contract is `k`, other than source event `e` never
/// runs between `e` and the reader, or writes no tile of `ts`, computed from the lists of the
/// unit's events.
fn check_source_unit_quiet(
    lists: &EventTiles,
    (s, k): (usize, &ContractData),
    e: usize,
    reader: Option<usize>,
    ts: &Vec<usize>,
    steps: &mut u64,
    Ghost(of): Ghost<(PlanData, Seq<ContractData>)>,
) -> (r: bool)
    requires
        lists.are_of(of.0, of.1),
        s < of.0.units@.len(),
        *k == of.1[of.0.units@[s as int].contract.0 as int],
        e < k.events@.len(),
    ensures
        r ==> src_unit_quiet(of.0.frame, *k, e as int, reader_at(reader), ts@),
{
    proof {
        reveal(src_unit_quiet);
    }
    let mut j2: usize = 0;
    while j2 < k.events.len()
        invariant
            lists.are_of(of.0, of.1),
            s < of.0.units@.len(),
            *k == of.1[of.0.units@[s as int].contract.0 as int],
            e < k.events@.len(),
            j2 <= k.events@.len(),
            forall|j3: int|
                0 <= j3 < j2 && j3 != e ==> #[trigger] never_between(
                    *k,
                    e as int,
                    reader_at(reader),
                    j3,
                ) || event_quiet(of.0.frame, *k, j3, ts@),
        decreases k.events@.len() - j2,
    {
        let free = j2 == e || check_never_between(k, e, reader, j2, steps);
        if !free && !lists.check_quiet((s, j2), ts, steps, Ghost(of.0), Ghost(of.1)) {
            return false;
        }
        j2 += 1;
    }
    true
}

/// Marks covered by `s`'s clock: every earlier writer of a listed tile is upto `s`.
pub proof fn lemma_post_quiet(
    us: Seq<UnitData>,
    a: Seq<Access>,
    c: int,
    s: int,
    m: NestedLists<usize>,
    cl: Seq<usize>,
    ts: Seq<usize>,
)
    requires
        marks_ok(us, write_relation(a), c, cl.len() as nat, m),
        forall|u: nat| u < us.len() ==> #[trigger] stream(us, u) < cl.len(),
        0 <= c <= us.len(),
        0 <= s < us.len(),
        clock_ok(us, s as nat, cl),
        forall|i: int| 0 <= i < ts.len() ==> #[trigger] ts[i] < m@.len(),
        forall|i: int, st: int|
            0 <= i < ts.len() && 0 <= st < cl.len() ==> #[trigger] m@[ts[i] as int][st] <= cl[st],
    ensures
        quiet_post(us, a, c, s, ts),
{  /* reveals */
    reveal(clock_ok);
    reveal(marks_ok);  /* reveals */
    reveal(quiet_post);
    assert forall|w: int, k: int|
        0 <= w < c && 0 <= k < ts.len() && #[trigger] writes(a, w, ts[k] as int) implies upto(
        us,
        w as nat,
        s as nat,
    ) by {
        let t = ts[k] as int;
        assert(t < m@.len());
        assert(write_relation(a)(w, t));
        let st = stream(us, w as nat);
        assert(w < m@[t][st]);
        assert(m@[ts[k] as int][st] <= cl[st]);
    }
}

/// Marks covered by the zero clock: no earlier unit writes a listed tile.
pub proof fn lemma_entry_quiet(
    us: Seq<UnitData>,
    a: Seq<Access>,
    ns: nat,
    c: int,
    m: NestedLists<usize>,
    z: Seq<usize>,
    ts: Seq<usize>,
)
    requires
        marks_ok(us, write_relation(a), c, ns, m),
        forall|u: nat| u < us.len() ==> #[trigger] stream(us, u) < ns,
        0 <= c <= us.len(),
        z.len() == ns,
        forall|k: int| 0 <= k < ns ==> #[trigger] z[k] == 0,
        forall|i: int| 0 <= i < ts.len() ==> #[trigger] ts[i] < m@.len(),
        forall|i: int, st: int|
            0 <= i < ts.len() && 0 <= st < ns ==> #[trigger] m@[ts[i] as int][st] <= z[st],
    ensures
        quiet_entry(a, c, ts),
{  /* reveals */
    reveal(marks_ok);  /* reveals */
    reveal(quiet_entry);
    assert forall|w: int, k: int| 0 <= w < c && 0 <= k < ts.len() implies !#[trigger] writes(
        a,
        w,
        ts[k] as int,
    ) by {
        let t = ts[k] as int;
        if writes(a, w, t) {
            assert(write_relation(a)(w, t));
            let st = stream(us, w as nat);
            assert(w < m@[t][st]);
            assert(m@[ts[k] as int][st] <= z[st]);
        }
    }
}

/// A clock as a vector (the order check's `all_covered` reads a `Vec`).
fn clock_vec(r: &[usize]) -> (v: Vec<usize>)
    ensures
        v@ == r@,
{
    let mut v: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < r.len()
        invariant
            i <= r@.len(),
            v@ == r@.subrange(0, i as int),
        decreases r@.len() - i,
    {
        v.push(r[i]);
        i += 1;
        proof {
            assert(v@ =~= r@.subrange(0, i as int));
        }
    }
    proof {
        assert(v@ =~= r@);
    }
    v
}

/// The pass's state before a unit: the frame's tiles, the write marks of the units before it, the
/// unit clocks, an all-zero clock, the stream count and the lists of the plan's events.
struct PassState<'a> {
    /// The frame's tiles.
    pub t: Tiles,
    /// The write marks: per tile and stream, one more than the last earlier unit that writes the
    /// tile.
    pub m: NestedLists<usize>,
    /// An all-zero clock (the plan's entry).
    pub z: Vec<usize>,
    /// The unit clocks.
    pub cs: Ragged<usize>,
    /// The stream count.
    pub ns: usize,
    /// The tiles of the events of each unit.
    pub lists: &'a EventTiles,
}

/// An int_pre fact's position: fact `index` of event `event` of unit `unit`.
#[derive(Clone, Copy)]
struct FactPos {
    /// The unit.
    pub unit: usize,
    /// The event of the unit's contract.
    pub event: usize,
    /// The fact of the event's int_pre.
    pub index: usize,
}

/// `st` is the pass's state before unit `c` of plan `p` with write lists `a`.
spec fn pass_state_ok(
    p: PlanData,
    ks: Seq<ContractData>,
    a: Seq<Access>,
    st: PassState<'_>,
    c: int,
) -> bool {
    &&& st.lists.are_of(p, ks)
    &&& tiles_ok(p.frame, st.t)
    &&& a.len() == p.units@.len()
    &&& forall|u: nat| u < p.units@.len() ==> #[trigger] stream(p.units@, u) < st.ns
    &&& st.cs@.len() == p.units@.len()
    &&& clocks_ok(p.units@, st.ns as nat, st.cs)
    &&& st.z@.len() == st.ns
    &&& forall|k: int| 0 <= k < st.ns ==> #[trigger] st.z@[k] == 0
    &&& st.m@.len() == st.t.nt
    &&& forall|t: int| 0 <= t < st.m@.len() ==> (#[trigger] st.m@[t]).len() == st.ns
    &&& marks_ok(p.units@, write_relation(a), c, st.ns as nat, st.m)
}

/// Every event of the contract spares the fact, decided; `rs` are the places that the fact reads.
fn check_unit_spares_fact(
    fr: &FrameData,
    k: &ContractData,
    f: Ghost<AssertData>,
    rs: &Vec<ReadRef<'_>>,
    answers: &SharedAnswers,
    steps: &mut u64,
) -> (r: bool)
    requires
        fixed(places_den(rs@)) && reads_all(*fr, places_den(rs@), f@.den(), Seq::empty()),
    ensures
        r ==> unit_spares_fact(*fr, *k, f@),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            fixed(places_den(rs@)) && reads_all(*fr, places_den(rs@), f@.den(), Seq::empty()),
            forall|i: int|
                0 <= i < j ==> event_spares_always(*fr, #[trigger] k.events@[i], f@.den()),
        decreases k.events@.len() - j,
    {
        if !check_event_spares_always(fr, &k.events[j], Ghost(f@.den()), rs, answers, steps) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(unit_spares_fact);
    }
    true
}

/// `quiet_or_spares`, decided unit by unit: the second look, only where the marks refuse. `at` is
/// the reader's unit and the source's, whose clock is `before`.
fn check_quiet_or_spares(
    p: &PlanData,
    ks: &Vec<ContractData>,
    a: &Vec<Access>,
    at: (usize, usize),
    before: &Vec<usize>,
    read: (&AssertData, &Vec<usize>),
    steps: &mut u64,
) -> (r: bool)
    requires
        contracts_named(*p, ks@),
        assert_fits(p.frame, *read.0),
        a@.len() == p.units@.len(),
        at.0 < p.units@.len(),
        at.1 < p.units@.len(),
        clock_ok(p.units@, at.1 as nat, before@),
        forall|u: nat| u < p.units@.len() ==> #[trigger] stream(p.units@, u) < before@.len(),
    ensures
        r ==> quiet_or_spares(*p, ks@, a@, at.0 as int, at.1 as int, read.1@, *read.0),
{
    let ((c, s), (f, ts)) = (at, read);
    let (rs, answers) = (reads_of_fact(Ghost(p.frame), f, true), SharedAnswers::new());
    let mut w: usize = 0;
    while w < c
        invariant
            at == (c, s),
            read == (f, ts),
            fixed(places_den(rs@)) && reads_all(p.frame, places_den(rs@), f.den(), Seq::empty()),
            w <= c < p.units@.len(),
            s < p.units@.len(),
            contracts_named(*p, ks@),
            a@.len() == p.units@.len(),
            clock_ok(p.units@, s as nat, before@),
            forall|u: nat| u < p.units@.len() ==> #[trigger] stream(p.units@, u) < before@.len(),
            forall|v: int, k: int|
                0 <= v < w && 0 <= k < ts@.len() && #[trigger] writes(a@, v, ts@[k] as int)
                    ==> upto(p.units@, v as nat, s as nat) || unit_spares_fact(
                    p.frame,
                    ks@[p.units@[v].contract.0 as int],
                    *f,
                ),
        decreases c - w,
    {
        *steps = add_steps(*steps, 1);
        proof {
            assert(stream(p.units@, w as nat) < before@.len());
            assert(p.units@[w as int].contract.0 < ks@.len());
        }
        let st = p.units[w].stream.0;
        if st >= before.len() as u64 {
            return false;
        }
        let ordered = w < before[st as usize];
        proof {
            reveal(clock_ok);
            assert(st as usize as int == stream(p.units@, w as nat));
            assert(upto(p.units@, w as nat, s as nat) <==> (w as nat) < before@[stream(
                p.units@,
                w as nat,
            )]);
        }
        if !ordered {
            if check_tile_lists_apart(&a[w].writes, ts, steps) {
                proof {
                    lemma_apart_writes_none(a@, w as int, ts@);
                }
            } else {
                let at = p.units[w].contract.0;
                if at >= ks.len() as u64 {
                    return false;
                }
                let k = &ks[at as usize];
                assert(*k == ks@[p.units@[w as int].contract.0 as int]);
                if !check_unit_spares_fact(&p.frame, k, Ghost(*f), &rs, &answers, steps) {
                    return false;
                }
            }
        }
        w += 1;
    }
    proof {
        reveal(quiet_or_spares);
    }
    true
}

/// A unit whose tiles are apart from `ts` writes none of them.
proof fn lemma_apart_writes_none(a: Seq<Access>, w: int, ts: Seq<usize>)
    requires
        apart(a[w].writes@, ts),
    ensures
        forall|k: int| 0 <= k < ts.len() ==> !#[trigger] writes(a, w, ts[k] as int),
{
    reveal(apart);
    reveal(has);
}

/// The way of a fact from its post source to its reader: `link.0` is the fact's position, `link.1`
/// the source's unit and event, `link.2` what the reader's unit writes before the fact's event,
/// `read` the fact and its tiles. The source runs before the reader, and nothing that may run
/// between writes a tile, or, in a unit between, a byte of the fact.
fn check_post(
    p: &PlanData,
    ks: &Vec<ContractData>,
    a: &Vec<Access>,
    st: &PassState<'_>,
    link: (FactPos, (usize, usize)),
    read: (&AssertData, &Vec<usize>),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        contracts_named(*p, ks@),
        assert_fits(p.frame, *read.0),
        link.0.unit < p.units@.len(),
        pass_state_ok(*p, ks@, a@, *st, link.0.unit as int),
        link.0.event < ks@[p.units@[link.0.unit as int].contract.0 as int].events@.len(),
        link.1.0 <= link.0.unit,
        link.1.1 < ks@[p.units@[link.1.0 as int].contract.0 as int].events@.len(),
        tiles_below(read.1@, st.t.nt as int),
    ensures
        r is Ok ==> post_reaches(
            *p,
            ks@,
            a@,
            (link.0.unit as int, link.0.event as int),
            (link.1.0 as int, link.1.1 as int),
            read.1@,
            *read.0,
        ),
{
    let (f, ts) = read;
    let (at, (s, e)) = link;
    let (c, j, i) = (at.unit, at.event, at.index);
    let (t, m, cs, ns) = (&st.t, &st.m, &st.cs, st.ns);
    let fr = &p.frame;
    let nk = ks.len();
    proof {
        reveal(tiles_below);
        reveal(clocks_ok);
        reveal(post_reaches);
        assert(p.units@[c as int].contract.0 < nk);
        assert(p.units@[s as int].contract.0 < nk);
        assert(cs@[c as int].len() == ns && cs@[s as int].len() == ns);
        assert(stream(p.units@, s as nat) < ns);
    }
    let k = &ks[p.units[c].contract.0 as usize];
    let k2 = &ks[p.units[s].contract.0 as usize];
    if s == c {
        if !check_is_predecessor(k, j, e, steps) {
            return Err(
                reach_refusal(
                    CAUSE_POST_NOT_ORDERED,
                    Some(UnitIx(c as u64)),
                    refusal_number_pair(j, i),
                ),
            );
        }
        if !check_source_unit_quiet(st.lists, (s, k), e, Some(j), ts, steps, Ghost((*p, ks@))) {
            return Err(
                reach_refusal(
                    CAUSE_OWN_OVERWRITE,
                    Some(UnitIx(c as u64)),
                    refusal_number_pair(j, i),
                ),
            );
        }
    } else {
        if s >= cs.row(c)[p.units[s].stream.0 as usize] {
            return Err(
                reach_refusal(
                    "the fact's post source is not ordered before the reader",
                    Some(UnitIx(c as u64)),
                    refusal_number_pair(j, i),
                ),
            );
        }
        if !check_earlier_events_quiet(st.lists, (c, j), ts, steps, Ghost((*p, ks@))) {
            return Err(Refusal::Unsupported(FEATURE_OWN_WRITE));
        }
        if !check_source_unit_quiet(st.lists, (s, k2), e, None, ts, steps, Ghost((*p, ks@))) {
            return Err(
                reach_refusal(
                    "another event of the source unit may write the fact's tiles after it",
                    Some(UnitIx(c as u64)),
                    refusal_number_pair(j, i),
                ),
            );
        }
        proof {
            reveal(clock_ok);
            assert(clock_ok(p.units@, c as nat, cs@[c as int]));
            assert(upto(p.units@, s as nat, c as nat));
        }
    }
    if !check_share_card(&k2.events[e], &k.events[j], steps) {
        return Err(
            reach_refusal(CAUSE_POST_NOT_MEET, Some(UnitIx(c as u64)), refusal_number_pair(j, i)),
        );
    }
    let before = clock_vec(cs.row(s));
    proof {
        assert(clock_ok(p.units@, s as nat, cs@[s as int]));
    }
    if all_covered(ts, m, &before, steps) {
        proof {
            lemma_post_quiet(p.units@, a@, c as int, s as int, *m, cs@[s as int], ts@);
            reveal(quiet_post);
            reveal(quiet_or_spares);
        }
    } else if !check_quiet_or_spares(p, ks, a, (c, s), &before, read, steps) {
        return Err(
            reach_refusal(
                "a unit not ordered before the source may write the fact's tiles",
                Some(UnitIx(c as u64)),
                refusal_number_pair(j, i),
            ),
        );
    }
    Ok(())
}

/// One int_pre fact's check (the pass's inner step).
fn check_fact(
    p: &PlanData,
    ks: &Vec<ContractData>,
    a: &Vec<Access>,
    st: &PassState<'_>,
    at: FactPos,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        contracts_named(*p, ks@),
        at.unit < p.units@.len(),
        pass_state_ok(*p, ks@, a@, *st, at.unit as int),
        (p.units@[at.unit as int].contract.0 as int) < ks@.len(),
        at.event < ks@[p.units@[at.unit as int].contract.0 as int].events@.len(),
        p.units@[at.unit as int].int_srcs@.len()
            == ks@[p.units@[at.unit as int].contract.0 as int].events@.len(),
        p.units@[at.unit as int].int_srcs@[at.event as int].srcs@.len()
            == ks@[p.units@[at.unit as int].contract.0 as int].events@[at.event as int].int_pre@.len(),
        at.index
            < ks@[p.units@[at.unit as int].contract.0 as int].events@[at.event as int].int_pre@.len(),
    ensures
        r is Ok ==> fact_src_data(*p, ks@, a@, at.unit as int, at.event as int, at.index as int),
{
    proof {
        reveal(tiles_below);
        reveal(assert_fits);
        reveal(src_reaches);
        reveal(fact_src_data);
    }
    let (c, j, i) = (at.unit, at.event, at.index);
    let (t, m, z, ns) = (&st.t, &st.m, &st.z, st.ns);
    let fr = &p.frame;
    let nk = ks.len();
    let u = &p.units[c];
    proof {
        assert(p.units@[c as int].contract.0 < ks@.len());
        assert(u.contract.0 < nk);
    }
    let k = &ks[u.contract.0 as usize];
    proof {
        assert(*k == ks@[p.units@[c as int].contract.0 as int]);
    }
    let ev = &k.events[j];
    let f = &ev.int_pre[i];
    let mut ts: Vec<usize> = Vec::new();
    if !list_assert(fr, t, f, &mut ts, steps) {
        return Err(
            reach_refusal(
                fact_read_cause(f, fr.buffers.len(), false),
                Some(UnitIx(c as u64)),
                refusal_number_pair(j, i),
            ),
        );
    }
    match &u.int_srcs[j].srcs[i] {
        SrcData::Entry(x) => {
            if !check_earlier_events_quiet(st.lists, (c, j), &ts, steps, Ghost((*p, ks@))) {
                return Err(Refusal::Unsupported(FEATURE_OWN_WRITE));
            }
            let other = *x >= p.entry.len() as u64 || !int_fact_eq(&p.entry[*x as usize], f);
            if other {
                return Err(
                    reach_refusal(
                        "the fact's entry source is not this fact",
                        Some(UnitIx(c as u64)),
                        refusal_number_pair(j, i),
                    ),
                );
            }
            if !all_covered(&ts, m, z, steps) {
                return Err(
                    reach_refusal(
                        "a unit before the reader may write the fact's tiles after the plan's entry",
                        Some(UnitIx(c as u64)),
                        refusal_number_pair(j, i),
                    ),
                );
            }
            proof {
                lemma_entry_quiet(p.units@, a@, ns as nat, c as int, *m, z@, ts@);
                assert(fact_ok(p.frame, ts@, *f));
            }
        },
        SrcData::Args => {
            if !check_args_fact(fr, f, steps) {
                return Err(
                    reach_refusal(
                        CAUSE_NOT_ARGS_FACT,
                        Some(UnitIx(c as u64)),
                        refusal_number_pair(j, i),
                    ),
                );
            }
            proof {
                assert(fact_ok(p.frame, ts@, *f));
            }
        },
        SrcData::Post { unit, event, index } => {
            if *unit > c as u64 {
                return Err(
                    reach_refusal(
                        "the fact's post source is not an earlier unit",
                        Some(UnitIx(c as u64)),
                        refusal_number_pair(j, i),
                    ),
                );
            }
            let s = *unit as usize;
            proof {
                assert(p.units@[s as int].contract.0 < ks@.len());
            }
            let k2 = &ks[p.units[s].contract.0 as usize];
            if *event >= k2.events.len() as u64 {
                return Err(
                    reach_refusal(
                        CAUSE_POST_NO_EVENT,
                        Some(UnitIx(c as u64)),
                        refusal_number_pair(j, i),
                    ),
                );
            }
            let e = *event as usize;
            let e2 = &k2.events[e];
            if *index >= e2.int_post.len() as u64 || !int_fact_eq(
                &e2.int_post[*index as usize],
                f,
            ) {
                return Err(
                    reach_refusal(
                        "the fact's post source int_post is not this fact",
                        Some(UnitIx(c as u64)),
                        refusal_number_pair(j, i),
                    ),
                );
            }
            check_post(p, ks, a, st, (at, (s, e)), (f, &ts), steps)?;
            proof {
                assert(fact_ok(p.frame, ts@, *f));
            }
        },
    }
    proof {
        assert(src_reaches(*p, ks@, a@, c as int, j as int, i as int, ts@));
        assert(fact_ok(p.frame, ts@, *f));
    }
    Ok(())
}

/// One integer exit fact's check (a `Stores` exit is skipped).
fn check_exit(
    p: &PlanData,
    ks: &Vec<ContractData>,
    a: &Vec<Access>,
    st: &PassState<'_>,
    x: usize,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        contracts_named(*p, ks@),
        pass_state_ok(*p, ks@, a@, *st, p.units@.len() as int),
        p.exit_srcs@.len() == p.exit@.len(),
        x < p.exit@.len(),
    ensures
        r is Ok ==> (!(p.exit@[x as int].den() is Stores) ==> exit_src_data(*p, ks@, a@, x as int)),
{  /* reveals */
    proof {
        reveal(tiles_below);
        reveal(clocks_ok);
        reveal(assert_fits);
        reveal(clock_ok);
        reveal(path);
        reveal(quiet_entry);
        reveal(quiet_post);
        reveal(src_unit_quiet);
    }  /* reveals */
    proof {
        reveal(tiles_below);
        reveal(clocks_ok);
        reveal(exit_src_data);
    }  /* reveals */
    proof {
        reveal(tiles_below);
        reveal(clocks_ok);
        reveal(ordered);
        reveal(AssertData::den);
    }
    let (t, m, z, cs, ns) = (&st.t, &st.m, &st.z, &st.cs, st.ns);
    let nk = ks.len();
    let fr = &p.frame;
    let f = &p.exit[x];
    let is_stores = matches!(f, AssertData::Stores { .. });
    if !is_stores {
        let mut ts: Vec<usize> = Vec::new();
        if !list_assert(fr, t, f, &mut ts, steps) {
            return Err(
                reach_refusal(fact_read_cause(f, fr.buffers.len(), true), None, refusal_number(x)),
            );
        }
        match &p.exit_srcs[x] {
            SrcData::Entry(e) => {
                if *e >= p.entry.len() as u64 || !int_fact_eq(&p.entry[*e as usize], f) {
                    return Err(
                        reach_refusal(
                            "the exit fact's entry source is not this fact",
                            None,
                            refusal_number(x),
                        ),
                    );
                }
                if !all_covered(&ts, m, z, steps) {
                    return Err(
                        reach_refusal(
                            "a unit of the plan may write the exit fact's tiles after the plan's entry",
                            None,
                            refusal_number(x),
                        ),
                    );
                }
                proof {
                    lemma_entry_quiet(p.units@, a@, ns as nat, p.units@.len() as int, *m, z@, ts@);
                    assert(fact_ok(p.frame, ts@, *f));
                }
            },
            SrcData::Args => {
                return Err(reach_refusal(CAUSE_EXIT_ARGS, None, refusal_number(x)));
            },
            SrcData::Post { unit, event, index } => {
                let s = *unit;
                if s >= p.units.len() as u64 {
                    return Err(
                        reach_refusal(
                            "the exit fact's post source is not a unit of the plan",
                            None,
                            refusal_number(x),
                        ),
                    );
                }
                let su = &p.units[s as usize];
                proof {
                    assert(p.units@[s as int].contract.0 < ks@.len());
                    assert(su.contract.0 < nk);
                }
                let k2 = &ks[su.contract.0 as usize];
                if *event >= k2.events.len() as u64 {
                    return Err(reach_refusal(CAUSE_POST_NO_EVENT, None, refusal_number(x)));
                }
                let e2 = &k2.events[*event as usize];
                if *index >= e2.int_post.len() as u64 || !int_fact_eq(
                    &e2.int_post[*index as usize],
                    f,
                ) {
                    return Err(
                        reach_refusal(
                            "the exit fact's post source int_post is not this fact",
                            None,
                            refusal_number(x),
                        ),
                    );
                }
                if !check_source_unit_quiet(
                    st.lists,
                    (*unit as usize, k2),
                    *event as usize,
                    None,
                    &ts,
                    steps,
                    Ghost((*p, ks@)),
                ) {
                    return Err(
                        reach_refusal(
                            "another event of the source unit may write the exit fact's tiles after it",
                            None,
                            refusal_number(x),
                        ),
                    );
                }
                proof {
                    assert(cs@[s as int].len() == ns);
                }
                if !all_covered(&ts, m, &clock_vec(cs.row(s as usize)), steps) {
                    return Err(
                        reach_refusal(
                            "a unit not ordered before the source may write the exit fact's tiles",
                            None,
                            refusal_number(x),
                        ),
                    );
                }
                proof {
                    assert(clock_ok(p.units@, s as nat, cs@[s as int]));
                    lemma_post_quiet(
                        p.units@,
                        a@,
                        p.units@.len() as int,
                        s as int,
                        *m,
                        cs@[s as int],
                        ts@,
                    );
                    assert(fact_ok(p.frame, ts@, *f));
                }
            },
        }
    }
    Ok(())
}

/// One unit's int_pre facts, all checked.
fn check_unit(
    p: &PlanData,
    ks: &Vec<ContractData>,
    a: &Vec<Access>,
    st: &PassState<'_>,
    c: usize,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        contracts_named(*p, ks@),
        c < p.units@.len(),
        pass_state_ok(*p, ks@, a@, *st, c as int),
    ensures
        r is Ok ==> unit_src_data(*p, ks@, a@, c as int),
{  /* reveals */
    proof {
        reveal(fact_src_data);
        reveal(srcs_shaped);
        reveal(unit_src_data);
    }
    let nk = ks.len();
    let u = &p.units[c];
    proof {
        assert(p.units@[c as int].contract.0 < ks@.len());
        assert(u.contract.0 < nk);
    }
    let k = &ks[u.contract.0 as usize];
    if u.int_srcs.len() != k.events.len() {
        return Err(
            reach_refusal(
                "the unit's source slots do not match its contract's events",
                Some(UnitIx(c as u64)),
                refusal_number(c),
            ),
        );
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            a@.len() == p.units@.len(),
            contracts_named(*p, ks@),
            pass_state_ok(*p, ks@, a@, *st, c as int),
            c < p.units@.len(),
            *u == p.units@[c as int],
            (u.contract.0 as int) < ks@.len(),
            *k == ks@[u.contract.0 as int],
            u.int_srcs@.len() == k.events@.len(),
            j <= k.events@.len(),
            forall|j2: int|
                0 <= j2 < j ==> (#[trigger] u.int_srcs@[j2]).srcs@.len()
                    == k.events@[j2].int_pre@.len(),
            forall|j2: int, i2: int|
                0 <= j2 < j && 0 <= i2 < k.events@[j2].int_pre@.len() ==> #[trigger] fact_src_data(
                    *p,
                    ks@,
                    a@,
                    c as int,
                    j2,
                    i2,
                ),
        decreases k.events@.len() - j,
    {  /* reveals */
        proof {
            reveal(fact_src_data);
            reveal(srcs_shaped);
            reveal(unit_src_data);
        }
        let ev = &k.events[j];
        if u.int_srcs[j].srcs.len() != ev.int_pre.len() {
            return Err(
                reach_refusal(
                    "an event's source slots do not match its int_pre facts",
                    Some(UnitIx(c as u64)),
                    refusal_number(c),
                ),
            );
        }
        let mut i: usize = 0;
        while i < ev.int_pre.len()
            invariant
                a@.len() == p.units@.len(),
                contracts_named(*p, ks@),
                pass_state_ok(*p, ks@, a@, *st, c as int),
                c < p.units@.len(),
                *u == p.units@[c as int],
                (u.contract.0 as int) < ks@.len(),
                *k == ks@[u.contract.0 as int],
                j < k.events@.len(),
                u.int_srcs@.len() == k.events@.len(),
                *ev == k.events@[j as int],
                u.int_srcs@[j as int].srcs@.len() == ev.int_pre@.len(),
                i <= ev.int_pre@.len(),
                forall|i2: int|
                    0 <= i2 < i ==> #[trigger] fact_src_data(*p, ks@, a@, c as int, j as int, i2),
            decreases ev.int_pre@.len() - i,
        {  /* reveals */
            proof {
                reveal(fact_src_data);
                reveal(srcs_shaped);
                reveal(unit_src_data);
            }
            check_fact(p, ks, a, st, FactPos { unit: c, event: j, index: i }, steps)?;
            i += 1;
        }
        j += 1;
    }
    proof {
        assert(srcs_shaped(*p, ks@, c as int));
        assert(unit_src_data(*p, ks@, a@, c as int));
    }
    proof {
        assert(srcs_shaped(*p, ks@, c as int));
    }
    Ok(())
}

/// **The integer forward pass over one plan.** `a` holds each unit's tile lists (including the
/// tiles of the unit's int_pre and int_post facts), `lists` those of its events.
pub fn check_int_fact_sources(
    p: &PlanData,
    ks: &Vec<ContractData>,
    a: &Vec<Access>,
    ns: usize,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        lists.are_of(*p, ks@),
        a@.len() == p.units@.len(),
        waits_back(p.units@),
        forall|u: nat| u < p.units@.len() ==> #[trigger] stream(p.units@, u) < ns,
        forall|u: int| 0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < ks@.len(),
    ensures
        r is Ok ==> forall|c: int|
            0 <= c < p.units@.len() ==> #[trigger] unit_src_data(*p, ks@, a@, c),
        r is Ok ==> exits_src_data(*p, ks@, a@),
{  /* reveals */
    proof {
        reveal(tiles_below);
        reveal(clocks_ok);
        reveal(fact_src_data);
        reveal(has);
        reveal(marks_ok);
        reveal(quiet_entry);
        reveal(quiet_post);
        reveal(src_unit_quiet);
        reveal(srcs_shaped);
    }  /* reveals */
    proof {
        reveal(tiles_below);
        reveal(clocks_ok);
        reveal(exit_src_data);
        reveal(exits_src_data);
        reveal(unit_src_data);
        reveal(waits_back);
    }
    let n = p.units.len();
    let fr = &p.frame;
    let (bases, nt) = match tile_bases(fr) {
        Some(x) => x,
        None => {
            // verus-lint: allow(refusal-causes-asserted): the total tile count overflows usize, which no plan held in memory reaches
            return Err(reach_refusal("the frame's tiles cannot be numbered", None, Vec::new()));
        },
    };
    let cs = unit_clocks(&p.units, ns, steps);
    let m = zero_marks(nt, ns, steps);
    let mut st = PassState { t: Tiles { bases, nt }, m, z: zeros(ns), cs, ns, lists };
    proof {
        reveal(tiles_ok);
        assert(marks_ok(p.units@, write_relation(a@), 0, ns as nat, st.m));
    }
    let mut c: usize = 0;
    while c < n
        invariant
            n == p.units@.len(),
            a@.len() == n,
            *fr == p.frame,
            contracts_named(*p, ks@),
            st.t.nt == nt,
            st.ns == ns,
            c <= n,
            pass_state_ok(*p, ks@, a@, st, c as int),
            forall|c2: int| 0 <= c2 < c ==> #[trigger] unit_src_data(*p, ks@, a@, c2),
        decreases n - c,
    {  /* reveals */
        proof {
            reveal(tiles_below);
            reveal(clocks_ok);
            reveal(fact_src_data);
            reveal(has);
            reveal(marks_ok);
            reveal(quiet_entry);
            reveal(quiet_post);
            reveal(src_unit_quiet);
            reveal(srcs_shaped);
        }  /* reveals */
        proof {
            reveal(tiles_below);
            reveal(clocks_ok);
            reveal(exit_src_data);
            reveal(exits_src_data);
            reveal(unit_src_data);
            reveal(waits_back);
        }
        check_unit(p, ks, a, &st, c, steps)?;
        let u = &p.units[c];
        // Mark unit c's writes.
        let ghost m0 = st.m;
        let ws = &a[c].writes;
        let mut q: usize = 0;
        while q < ws.len()
            invariant
                q <= ws@.len(),
                forall|q2: int| 0 <= q2 < q ==> #[trigger] ws@[q2] < nt,
            decreases ws@.len() - q,
        {  /* reveals */
            proof {
                reveal(tiles_below);
                reveal(clocks_ok);
                reveal(fact_src_data);
                reveal(has);
                reveal(marks_ok);
                reveal(quiet_entry);
                reveal(quiet_post);
                reveal(src_unit_quiet);
                reveal(srcs_shaped);
            }  /* reveals */
            proof {
                reveal(tiles_below);
                reveal(clocks_ok);
                reveal(exit_src_data);
                reveal(exits_src_data);
                reveal(unit_src_data);
                reveal(waits_back);
            }
            if ws[q] >= nt {
                return Err(
                    reach_refusal(
                        "a unit lists a write tile outside the frame",
                        Some(UnitIx(c as u64)),
                        refusal_number(q),
                    ),
                );
            }
            q += 1;
        }
        proof {
            assert(stream(p.units@, c as nat) < ns);
        }
        mark(ws, &mut st.m, u.stream.0 as usize, c, steps, Ghost(ns as nat));
        proof {
            assert forall|tt: int| 0 <= tt < m0@.len() implies (#[trigger] st.m@[tt])
                == if write_relation(a@)(c as int, tt) {
                m0@[tt].update(stream(p.units@, c as nat), (c + 1) as usize)
            } else {
                m0@[tt]
            } by {
                assert(write_relation(a@)(c as int, tt) == has(ws@, tt));
            }
            lemma_mark(p.units@, write_relation(a@), c as int, ns as nat, m0, st.m);
            assert forall|tt: int| 0 <= tt < st.m@.len() implies (#[trigger] st.m@[tt]).len()
                == ns by {
                assert(m0@[tt].len() == ns);
            }
        }
        c += 1;
    }
    // Integer exit facts: every unit is before the exit.
    if p.exit_srcs.len() != p.exit.len() {
        return Err(
            reach_refusal("the plan's exit sources do not match its exit facts", None, Vec::new()),
        );
    }
    let mut x: usize = 0;
    while x < p.exit.len()
        invariant
            n == p.units@.len(),
            a@.len() == n,
            *fr == p.frame,
            contracts_named(*p, ks@),
            st.t.nt == nt,
            st.ns == ns,
            pass_state_ok(*p, ks@, a@, st, n as int),
            forall|c2: int| 0 <= c2 < n ==> #[trigger] unit_src_data(*p, ks@, a@, c2),
            p.exit_srcs@.len() == p.exit@.len(),
            x <= p.exit@.len(),
            forall|x2: int|
                0 <= x2 < x && !(#[trigger] p.exit@[x2].den() is Stores) ==> exit_src_data(
                    *p,
                    ks@,
                    a@,
                    x2,
                ),
        decreases p.exit@.len() - x,
    {  /* reveals */
        proof {
            reveal(tiles_below);
            reveal(clocks_ok);
            reveal(fact_src_data);
            reveal(has);
            reveal(marks_ok);
            reveal(quiet_entry);
            reveal(quiet_post);
            reveal(src_unit_quiet);
            reveal(srcs_shaped);
        }  /* reveals */
        proof {
            reveal(tiles_below);
            reveal(clocks_ok);
            reveal(exit_src_data);
            reveal(exits_src_data);
            reveal(unit_src_data);
            reveal(waits_back);
        }
        check_exit(p, ks, a, &st, x, steps)?;
        x += 1;
    }
    Ok(())
}

} // verus!
