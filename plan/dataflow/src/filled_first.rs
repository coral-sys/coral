//! **Every kernel of a plan finds only what something put there** (`reads_filled`): what its
//! contract takes from outside is filled, asked of every unit of every plan.
//!
//! What a buffer holds before a unit's first launch is taken from the plan: a fact of the plan's
//! entry says that something lies there (`says_filled`), or a unit before this one is stated to
//! store into it. Anything else is memory that no launch and no copy of this step wrote, and that
//! can hold another request's numbers from the step before.
//!
//! **Which half asks what.** A buffer that the contract takes from outside (`is_named`: an input
//! shows a cell of it, or a fact about its words comes from outside) is asked here, and so is what
//! a copy reads: a launch may read there only if it is filled. Any other buffer is the kernel's
//! own (`is_own`), and its declaration is asked (`own_reads` of `coral-plan-devices`), by bytes.
//!
//! A plan that states no value of a contract has it without its inputs, and nothing in it says
//! which buffer was one. There a launch of this unit up to the one that reads has to be stated to
//! store into the buffer, if nothing filled it. So a buffer that is an input, and that the same
//! launch writes, is not seen there: such a plan only proposes, or nobody takes a value of that
//! unit.
//!
//! An entry fact is no promise of the plan's. Each whole-number fact is one that every plan leaves
//! (`entry_facts_at_exits`), so a launch or an upload made it, and was asked here in its own plan.
//! Each stored value is of a kind for which the session has a source (`entry_kinds_known`): it came
//! with the record, the load step left it, or an earlier record did. Work of the host itself
//! (`host_work`) is not asked: it reads what the engine laid into the host's memory. What it
//! stores counts.
//!
//! **A collective may send what nobody filled** (`sends_nothing`): a call that starts on several
//! GPUs takes a buffer on each, also of a GPU that has nothing to send. Such a buffer is let
//! through where no input of the contract names it, the call goes by no word of it, and another
//! buffer that the call reads is filled.
//!
//! **A plan that only proposes may find what another plan left** (`handed_over`). It says of no
//! value what it is, so its entry names no weight and no row that the step before it leaves for a
//! drafter. A launch may read cells there if another plan has the very same buffer and stores into
//! it, and the memory stays that buffer's: no plan stores into a part of it, or into more, under
//! another place. No fact and no index word may go by them. What such a plan leaves are guesses,
//! and somebody still judges each (`crate::proposals`).
//!
//! **A copy may take a buffer that is put together from filled ones** (`made_of_filled`), which
//! is asked by memory: each tile of it lies in a buffer that is filled. A kernel may not: on memory
//! that is used in turns a tile can hold what another value of the step left there.
//!
//! **What it does not see.** It goes by the plan's numbers of buffers. So two buffers of a kernel
//! that the plan puts into one of its own count as one. And a buffer that a unit before this one
//! wrote counts as written also where a third buffer, on the same memory, was written in between: a
//! value is asked there by the rules of reaching definitions, and bytes that no value and no fact
//! names are not.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "the statements speak of a list by the place of each entry"
)]
use coral_plan_analysis::written_first::{
    add_words, check_cells_alone, check_is_collective, check_is_input, check_is_named,
    check_stored_till, check_waits_for, check_words, dry, left_words, read_cells, started_with,
    HeldBefore, NotWritten,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::written_first::{
    cells_alone, has_cell, is_collective, is_input, is_named, lemma_dry, lemma_has_cell,
    lemma_more_held, lemma_stores_all, lemma_stores_among, reads_cell, stored_till, stores_among,
    stores_into, waits_for, words_of, words_written,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use crate::kept_stated::same_buffer_x;
use crate::proposals::proposes_x;
#[cfg(verus_keep_ghost)]
use crate::{kept_stated::same_buffer, proposals::proposes};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What is asked
/// The bounds `bs` hold a point, whichever values the plan allows its parameters (`ps`).
pub closed spec fn has_a_point(bs: Seq<LinearData>, ps: Seq<(i64, i64)>) -> bool {
    forall|i: int| 0 <= i < bs.len() ==> is_above_0(#[trigger] bs[i], ps)
}

/// `l` is above 0 for every value of the parameters that `ps` allows: a sum of a number and of
/// parameters that are at least 1, none of them taken away.
pub closed spec fn is_above_0(l: LinearData, ps: Seq<(i64, i64)>) -> bool {
    &&& l.stride_terms@.len() == 0 && l.constant >= 0
    &&& l.constant > 0 || l.terms@.len() > 0
    &&& forall|i: int| 0 <= i < l.terms@.len() ==> #[trigger] adds(l.terms@[i], ps)
}

/// The term is a positive multiple of a parameter that is at least 1.
pub closed spec fn adds(t: (i64, VarData), ps: Seq<(i64, i64)>) -> bool {
    t.0 > 0 && (t.1 matches VarData::Param(p) && p.0 < ps.len() && ps[p.0 as int].0 > 0)
}

/// **Entry fact `f` says that something lies in buffer `b`**: a cell of a stored value, or a word
/// of which it says something at every time. A fact under a guard, or over a count that can be 0,
/// can say nothing, so its words do not count; nor do those of a fact that compares words, which
/// says nothing of one alone.
pub closed spec fn says_filled(f: AssertData, b: u64, ps: Seq<(i64, i64)>) -> bool {
    match f {
        AssertData::Stores { view, target: _ } => has_cell(view, b),
        AssertData::AllHold { rank: _, bounds, guards, conclusion } => guards@.len() == 0
            && has_a_point(bounds@, ps) && words_of(conclusion).contains(b),
        AssertData::Distinct { .. } | AssertData::Apart { .. } => false,
    }
}

/// An entry fact of plan `q` says that something lies in buffer `b`.
pub closed spec fn filled_at_entry(d: DeploymentData, q: int, b: u64) -> bool {
    exists|x: int|
        0 <= x < d.plans@[q].entry@.len() && says_filled(
            #[trigger] d.plans@[q].entry@[x],
            b,
            d.plans@[q].frame.params@,
        )
}

/// The contract that unit `u` of plan `q` runs.
pub closed spec fn contract_at(d: DeploymentData, q: int, u: int) -> ContractData {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int]
}

/// Its events.
pub closed spec fn events_at(d: DeploymentData, q: int, u: int) -> Seq<EventData> {
    contract_at(d, q, u).events@
}

/// An event of `es` stores into buffer `b`.
pub closed spec fn any_stores(es: Seq<EventData>, b: u64) -> bool {
    exists|j: int| 0 <= j < es.len() && stores_into(#[trigger] es[j], b)
}

/// A unit of plan `p` stores into buffer `b`.
pub closed spec fn plan_stores(d: DeploymentData, p: int, b: u64) -> bool {
    exists|u: int| 0 <= u < d.plans@[p].units@.len() && any_stores(#[trigger] events_at(d, p, u), b)
}

/// The place of a buffer: its allocation's number, its first tile, and how many tiles it takes.
pub closed spec fn place_of(b: BufferData) -> (u64, u64, u64) {
    (b.alloc, b.first, b.count)
}

/// The two places have a tile in common.
pub closed spec fn places_meet(x: (u64, u64, u64), y: (u64, u64, u64)) -> bool {
    x.0 == y.0 && x.1 < y.1 + y.2 && y.1 < x.1 + x.2
}

/// **The memory at place `at` stays one buffer's**: every store of every plan that meets it goes
/// through a buffer at that very place. Memory that plans use in turns does not.
pub closed spec fn stays(d: DeploymentData, at: (u64, u64, u64)) -> bool {
    forall|p: int, x: int|
        0 <= p < d.plans@.len() && 0 <= x < d.plans@[p].frame.buffers@.len() && plan_stores(
            d,
            p,
            x as u64,
        ) && places_meet(place_of(#[trigger] d.plans@[p].frame.buffers@[x]), at) ==> place_of(
            d.plans@[p].frame.buffers@[x],
        ) == at
}

/// **Plan `q` only proposes, and another plan stores into its buffer `b`**, which both have in one
/// place (`same_buffer`) that stays this buffer's: a weight that the load left, or what a step left
/// for a drafter.
pub closed spec fn handed_over(d: DeploymentData, q: int, b: u64) -> bool {
    &&& proposes(d, q) && b < d.plans@[q].frame.buffers@.len()
    &&& stays(d, place_of(d.plans@[q].frame.buffers@[b as int]))
    &&& exists|p: int|
        0 <= p < d.plans@.len() && p != q && #[trigger] plan_stores(d, p, b) && same_buffer(
            d,
            q,
            p,
            b,
        )
}

/// **Something lies in buffer `b` before unit `u` of plan `q`**: an entry fact says so, or a unit
/// before `u` stores into it. Two units that share a buffer into which one
/// of them stores have an order in the plan (`buffer_writers_ordered`), and the order goes forward:
/// that unit is done when `u` starts.
pub closed spec fn filled_before(d: DeploymentData, q: int, u: int, b: u64) -> bool {
    filled_at_entry(d, q, b) || exists|w: int|
        0 <= w < u && any_stores(#[trigger] events_at(d, q, w), b)
}

/// Event `n` of contract `k` reads a cell of a buffer that is filled: `p` holds of it, or an event
/// before `n` stores into it.
pub closed spec fn has_a_source(k: ContractData, n: int, p: spec_fn(u64) -> bool) -> bool {
    exists|i: int, c: int|
        0 <= i < k.events@[n].reads@.len() && 0 <= c < k.events@[n].reads@[i].cells@.len() && {
            let b = (#[trigger] k.events@[n].reads@[i].cells@[c]).buffer.0;
            p(b) || stored_till(k.events@, n, b)
        }
}

/// **Buffer `b` is of a device that has nothing to send in event `n` of contract `k`**: the event
/// is a call of a collective that starts on several devices, no input of the contract names the
/// buffer, the event goes by no word of it, and it reads another buffer that is filled (`p`, as in
/// `has_a_source`).
pub closed spec fn sends_nothing(k: ContractData, n: int, b: u64, p: spec_fn(u64) -> bool) -> bool {
    &&& is_collective(k.events@[n])
    &&& !is_input(k, b) && cells_alone(k.events@[n], b)
    &&& has_a_source(k, n, p)
}

/// Event `e` is a copy: one launch, which names a second device. No declared kernel is one: every
/// contract with such a launch has the form of a copy (`check_copies`).
pub closed spec fn is_copy(e: EventData) -> bool {
    e.launches@.len() == 1 && e.launches@[0].peer is Some
}

/// Tile `t` of the allocation of buffer `b` lies in a buffer of `f` that is filled (`p`).
pub closed spec fn tile_filled(f: FrameData, b: int, t: int, p: spec_fn(u64) -> bool) -> bool {
    exists|x: int|
        0 <= x < f.buffers@.len() && p(x as u64) && (#[trigger] f.buffers@[x]).alloc
            == f.buffers@[b].alloc && f.buffers@[x].first <= t < f.buffers@[x].first
            + f.buffers@[x].count
}

/// **Buffer `b` of `f` is put together from filled ones**: each tile of it lies in one (`p`). A
/// plan may give a buffer to each of several results that lie side by side, and bring them home by
/// one copy of a buffer that holds them all.
pub closed spec fn made_of_filled(f: FrameData, b: int, p: spec_fn(u64) -> bool) -> bool {
    &&& 0 <= b < f.buffers@.len() && f.buffers@[b].count > 0
    &&& forall|t: int|
        f.buffers@[b].first <= t < f.buffers@[b].first + f.buffers@[b].count
            ==> #[trigger] tile_filled(f, b, t, p)
}

/// What each buffer of plan `q` holds before unit `u`.
pub closed spec fn held_at(d: DeploymentData, q: int, u: int) -> Seq<HeldBefore> {
    told(d.plans@[q].frame.buffers@.len(), |b: u64| filled_before(d, q, u, b))
}

/// The plan states a value of contract `k`. Then it has the whole contract that is declared, with
/// each input.
pub closed spec fn names_value(k: ContractData) -> bool {
    k.inputs@.len() > 0 || k.body@.len() > 0 || k.outputs@.len() > 0
}

/// **Buffer `b` is the own one of a declared kernel**, of which event `n` is no copy: the contract
/// has all its inputs, and takes the buffer from nobody.
pub closed spec fn is_own(k: ContractData, n: int, b: u64) -> bool {
    !is_copy(k.events@[n]) && names_value(k) && !is_named(k, b)
}

/// **What buffer `b` of plan `q` may be taken to hold for event `n` of unit `u`**: it is filled, or
/// it is the kernel's own, of which the declaration is asked, or
/// it is of a device that sends nothing in the collective that the event is, or the event is a copy
/// and the buffer is put together from filled ones, or another plan left it for this one and the
/// event goes by no word of it and leaves none.
pub closed spec fn filled_for(d: DeploymentData, q: int, u: int, n: int, b: u64) -> bool {
    let p = |x: u64| filled_before(d, q, u, x);
    ||| p(b)
    ||| is_own(contract_at(d, q, u), n, b)
    ||| sends_nothing(contract_at(d, q, u), n, b, p)
    ||| is_copy(events_at(d, q, u)[n]) && made_of_filled(d.plans@[q].frame, b as int, p)
    ||| handed_over(d, q, b) && cells_alone(events_at(d, q, u)[n], b)
}

/// The same of each buffer.
pub closed spec fn held_for(d: DeploymentData, q: int, u: int, n: int) -> Seq<HeldBefore> {
    told(d.plans@[q].frame.buffers@.len(), |b: u64| filled_for(d, q, u, n, b))
}

/// Each of the first `n` buffers is `Given` where `p` holds of it, and `Nothing` elsewhere.
spec fn told(n: nat, p: spec_fn(u64) -> bool) -> Seq<HeldBefore> {
    Seq::new(
        n,
        |b: int|
            if p(b as u64) {
                HeldBefore::Given
            } else {
                HeldBefore::Nothing
            },
    )
}

/// The events are work of the host itself: each has a launch, and each launch runs on a host and
/// names no other device.
pub closed spec fn host_work(ds: Seq<DeviceData>, es: Seq<EventData>) -> bool {
    &&& forall|e: int| 0 <= e < es.len() ==> (#[trigger] es[e]).launches@.len() > 0
    &&& forall|e: int, l: int|
        0 <= e < es.len() && 0 <= l < es[e].launches@.len() ==> {
            let x = #[trigger] es[e].launches@[l];
            x.peer is None && x.device < ds.len() && ds[x.device as int].kind is Host
        }
}

/// **Event `n` of unit `u` may read cells of buffer `b`**: it waits for each earlier event of the
/// unit that writes there, and the buffer is filled (`filled_for`), or the contract does not take
/// it from outside, and this event or one before it is stated to store into it. What the contract
/// takes from outside, and what a copy reads, no store of the unit fills.
pub closed spec fn may_read(d: DeploymentData, q: int, u: int, n: int, b: u64) -> bool {
    let (k, es) = (contract_at(d, q, u), events_at(d, q, u));
    &&& waits_for(es, n, b)
    &&& filled_for(d, q, u, n, b) || (!is_named(k, b) && !is_copy(es[n]) && stored_till(
        es,
        n + 1,
        b,
    ))
}

/// **Each event of unit `u` of plan `q` finds only what something put there**: it reads cells where
/// it may (`may_read`), and the words that it goes by and of which its facts speak are written
/// (`words_written`). Work of the host is not asked.
pub closed spec fn unit_reads_filled(d: DeploymentData, q: int, u: int) -> bool {
    host_work(d.devices@, events_at(d, q, u)) || forall|n: int|
        0 <= n < events_at(d, q, u).len() ==> #[trigger] event_reads_filled(d, q, u, n)
}

/// The same of event `n`.
pub closed spec fn event_reads_filled(d: DeploymentData, q: int, u: int, n: int) -> bool {
    &&& words_written(events_at(d, q, u), n, held_for(d, q, u, n))
    &&& forall|b: u64| #[trigger] reads_cell(events_at(d, q, u)[n], b) ==> may_read(d, q, u, n, b)
}

/// `unit_reads_filled` of every unit of plan `q`.
pub closed spec fn plan_reads_filled(d: DeploymentData, q: int) -> bool {
    forall|u: int| 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_reads_filled(d, q, u)
}

/// **`plan_reads_filled` of every plan**: of the contract of every unit that the deployment runs.
pub closed spec fn reads_filled(d: DeploymentData) -> bool {
    forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_reads_filled(d, q)
}

/// What `reads_filled` says of one plan.
pub proof fn lemma_reads_filled(d: DeploymentData, q: int)
    requires
        reads_filled(d) && 0 <= q < d.plans@.len(),
    ensures
        plan_reads_filled(d, q),
{
}

// ---------------------------------------------------------------- Causes
/// A launch of a kernel finds something in a buffer that nothing filled (`site.buffer`; `values`:
/// the contract's event).
pub fn nothing_filled() -> &'static str {
    "a launch reads a buffer, or states a fact about its words, and nothing wrote it in this step: let a launch of the kernel write it first, or let the plan fill it as an input"
}

/// An earlier launch of the kernel writes the buffer, and the one that reads it does not wait for
/// it (`site.buffer`; `values`: the contract's event, and the one that writes).
pub fn not_waited() -> &'static str {
    "a launch reads a buffer, or states a fact about its words, and does not wait for the earlier launch of the kernel that writes it: name that launch in `preds`"
}

fn refused(q: usize, u: usize, c: u64, n: usize, why: NotWritten) -> Refusal {
    let site = Site {
        plan: Some(q as u64),
        unit: Some(UnitIx(u as u64)),
        contract: Some(ContractIx(c)),
        buffer: Some(BufferIx(why.buffer)),
        port: None,
        node: None,
    };
    let mut values: Vec<i64> = Vec::new();
    values.push(n as i64);
    let cause = match why.not_waited {
        Some(m) => {
            values.push(m as i64);
            not_waited()
        },
        None => nothing_filled(),
    };
    Refusal::Failed { rule: Rule::ReachingDefs, cause, site, values }
}

// ---------------------------------------------------------------- The check
/// `held` says `Given` of the buffers for which `p` holds, and `Nothing` of all others.
spec fn tells(held: Seq<HeldBefore>, p: spec_fn(u64) -> bool) -> bool {
    forall|b: int|
        0 <= b < held.len() ==> #[trigger] held[b] == if p(b as u64) {
            HeldBefore::Given
        } else {
            HeldBefore::Nothing
        }
}

/// Marks buffer `b` as filled, if the plan has it.
fn mark(held: &mut Vec<HeldBefore>, b: u64, p: Ghost<spec_fn(u64) -> bool>)
    requires
        tells(old(held)@, p@),
    ensures
        final(held)@.len() == old(held)@.len(),
        tells(final(held)@, |x: u64| p@(x) || x == b),
{
    if b < held.len() as u64 {
        held.set(b as usize, HeldBefore::Given);
    }
}

/// Marks the buffers of the cells `cs`.
fn mark_cells(held: &mut Vec<HeldBefore>, cs: &Vec<CellData>, p: Ghost<spec_fn(u64) -> bool>)
    requires
        tells(old(held)@, p@),
    ensures
        final(held)@.len() == old(held)@.len(),
        tells(
            final(held)@,
            |x: u64|
                p@(x) || exists|c: int| 0 <= c < cs@.len() && (#[trigger] cs@[c]).buffer.0 == x,
        ),
{
    let ghost len = held@.len();
    for i in 0..cs.len()
        invariant
            held@.len() == len,
            tells(
                held@,
                |x: u64| p@(x) || exists|c: int| 0 <= c < i && (#[trigger] cs@[c]).buffer.0 == x,
            ),
    {
        let ghost now = |x: u64|
            p@(x) || exists|c: int| 0 <= c < i && (#[trigger] cs@[c]).buffer.0 == x;
        mark(held, cs[i].buffer.0, Ghost(now));
    }
}

/// Computes `is_above_0`.
fn check_is_above_0(l: &LinearData, ps: &Vec<(i64, i64)>) -> (r: bool)
    ensures
        r == is_above_0(*l, ps@),
{
    if !l.stride_terms.is_empty() || l.constant < 0 || (l.constant == 0 && l.terms.is_empty()) {
        return false;
    }
    for i in 0..l.terms.len()
        invariant
            forall|x: int| 0 <= x < i ==> #[trigger] adds(l.terms@[x], ps@),
    {
        let t = &l.terms[i];
        let ok = t.0 > 0 && match &t.1 {
            VarData::Param(p) => p.0 < ps.len() as u64 && ps[p.0 as usize].0 > 0,
            _ => false,
        };
        if !ok {
            assert(!adds(l.terms@[i as int], ps@));
            return false;
        }
    }
    true
}

/// Computes `has_a_point`.
fn check_has_a_point(bs: &Vec<LinearData>, ps: &Vec<(i64, i64)>) -> (r: bool)
    ensures
        r == has_a_point(bs@, ps@),
{
    for i in 0..bs.len()
        invariant
            forall|x: int| 0 <= x < i ==> is_above_0(#[trigger] bs@[x], ps@),
    {
        if !check_is_above_0(&bs[i], ps) {
            assert(!is_above_0(bs@[i as int], ps@));
            return false;
        }
    }
    true
}

/// Marks the buffers of which entry fact `f` says that something lies there.
fn mark_fact(
    held: &mut Vec<HeldBefore>,
    f: &AssertData,
    ps: &Vec<(i64, i64)>,
    p: Ghost<spec_fn(u64) -> bool>,
)
    requires
        tells(old(held)@, p@),
    ensures
        final(held)@.len() == old(held)@.len(),
        tells(final(held)@, |x: u64| p@(x) || says_filled(*f, x, ps@)),
{
    match f {
        AssertData::Stores { view, target: _ } => {
            mark_cells(held, &view.cells, p);
            proof {
                lemma_has_cell(*view);
            }
        },
        AssertData::AllHold { rank: _, bounds, guards, conclusion } => {
            if !guards.is_empty() || !check_has_a_point(bounds, ps) {
                return;
            }
            let mut of: Vec<u64> = Vec::new();
            add_words(conclusion, &mut of);
            assert(of@ =~= words_of(*conclusion));
            let ghost len = held@.len();
            for i in 0..of.len()
                invariant
                    held@.len() == len,
                    tells(
                        held@,
                        |x: u64| p@(x) || exists|c: int| 0 <= c < i && #[trigger] of@[c] == x,
                    ),
            {
                let ghost now = |x: u64|
                    p@(x) || exists|c: int| 0 <= c < i && #[trigger] of@[c] == x;
                mark(held, of[i], Ghost(now));
            }
            assert(forall|b: u64| #[trigger]
                of@.contains(b) <==> exists|c: int| 0 <= c < of@.len() && #[trigger] of@[c] == b);
        },
        AssertData::Distinct { .. } | AssertData::Apart { .. } => {},
    }
}

/// Marks the buffers into which the events `es` store.
fn mark_stores(held: &mut Vec<HeldBefore>, es: &Vec<EventData>, p: Ghost<spec_fn(u64) -> bool>)
    requires
        tells(old(held)@, p@),
    ensures
        final(held)@.len() == old(held)@.len(),
        tells(final(held)@, |x: u64| p@(x) || any_stores(es@, x)),
{
    let ghost len = held@.len();
    for j in 0..es.len()
        invariant
            held@.len() == len,
            tells(held@, |x: u64| p@(x) || any_stores(es@.take(j as int), x)),
    {
        let e = &es[j];
        let ghost before = |x: u64| p@(x) || any_stores(es@.take(j as int), x);
        proof {
            lemma_stores_all(*e);
        }
        for i in 0..e.writes.len()
            invariant
                held@.len() == len,
                tells(held@, |x: u64| before(x) || stores_among(e.writes@, i as int, x)),
        {
            let ghost now = |x: u64| before(x) || stores_among(e.writes@, i as int, x);
            mark_cells(held, &e.writes[i].write_units, Ghost(now));
            proof {
                lemma_stores_among(e.writes@, i as int);
            }
        }
        proof {
            lemma_one_more(es@, j as int);
        }
    }
    assert(es@.take(es@.len() as int) =~= es@);
}

/// The first `j + 1` events store where the first `j` do, and where event `j` does.
proof fn lemma_one_more(es: Seq<EventData>, j: int)
    requires
        0 <= j < es.len(),
    ensures
        forall|b: u64| #[trigger]
            any_stores(es.take(j + 1), b) <==> any_stores(es.take(j), b) || stores_into(es[j], b),
{
    let (a, z) = (es.take(j), es.take(j + 1));
    assert forall|b: u64| #[trigger]
        any_stores(z, b) <==> any_stores(a, b) || stores_into(es[j], b) by {
        if any_stores(a, b) {
            let x = choose|x: int| 0 <= x < a.len() && stores_into(#[trigger] a[x], b);
            assert(z[x] == a[x]);
        }
        if stores_into(es[j], b) {
            assert(z[j] == es[j]);
        }
        if any_stores(z, b) {
            let x = choose|x: int| 0 <= x < z.len() && stores_into(#[trigger] z[x], b);
            if x < j {
                assert(a[x] == z[x]);
            }
        }
    }
}

/// Whether the events are work of the host.
fn is_host_work(ds: &Vec<DeviceData>, es: &Vec<EventData>) -> (r: bool)
    ensures
        r ==> host_work(ds@, es@),
{
    for e in 0..es.len()
        invariant
            forall|x: int| 0 <= x < e ==> (#[trigger] es@[x]).launches@.len() > 0,
            forall|x: int, l: int|
                0 <= x < e && 0 <= l < es@[x].launches@.len() ==> {
                    let y = #[trigger] es@[x].launches@[l];
                    y.peer is None && y.device < ds@.len() && ds@[y.device as int].kind is Host
                },
    {
        let ls = &es[e].launches;
        if ls.is_empty() {
            return false;
        }
        for l in 0..ls.len()
            invariant
                e < es@.len() && *ls == es@[e as int].launches,
                forall|x: int|
                    0 <= x < l ==> {
                        let y = #[trigger] ls@[x];
                        y.peer is None && y.device < ds@.len() && ds@[y.device as int].kind is Host
                    },
        {
            let x = &ls[l];
            if x.peer.is_some() || x.device >= ds.len() as u64
                || !matches!(
                ds[x.device as usize].kind,
                DeviceKindData::Host
            ) {
                return false;
            }
        }
    }
    true
}

/// A list of `n` buffers that hold nothing.
fn nothing(n: usize) -> (held: Vec<HeldBefore>)
    ensures
        held@.len() == n,
        tells(held@, |x: u64| false),
{
    let mut held: Vec<HeldBefore> = Vec::with_capacity(n);
    for i in 0..n
        invariant
            held@.len() == i,
            tells(held@, |x: u64| false),
    {
        held.push(HeldBefore::Nothing);
    }
    held
}

/// One of the first `k` units of plan `p` stores into buffer `b`.
spec fn stored_before(d: DeploymentData, p: int, k: int, b: u64) -> bool {
    exists|u: int| 0 <= u < k && any_stores(#[trigger] events_at(d, p, u), b)
}

/// The first `k + 1` units store where the first `k` do, and where unit `k` does.
proof fn lemma_stored_before(d: DeploymentData, p: int, k: int)
    requires
        0 <= k,
    ensures
        forall|b: u64| #[trigger]
            stored_before(d, p, k + 1, b) <==> stored_before(d, p, k, b) || any_stores(
                events_at(d, p, k),
                b,
            ),
{
    assert forall|b: u64| #[trigger]
        stored_before(d, p, k + 1, b) <==> stored_before(d, p, k, b) || any_stores(
            events_at(d, p, k),
            b,
        ) by {
        if any_stores(events_at(d, p, k), b) {
            assert(any_stores(events_at(d, p, k), b));
        }
    }
}

/// The buffers, of the first `n`, into which plan `p` stores.
fn stored_by(d: &DeploymentData, p: usize, n: usize) -> (held: Vec<HeldBefore>)
    requires
        input_bounds_ok(*d) && p < d.plans@.len(),
    ensures
        held@.len() == n,
        tells(held@, |x: u64| plan_stores(*d, p as int, x)),
{
    let mut held = nothing(n);
    for u in 0..d.plans[p].units.len()
        invariant
            input_bounds_ok(*d) && p < d.plans@.len() && held@.len() == n,
            tells(held@, |x: u64| stored_before(*d, p as int, u as int, x)),
    {
        proof {
            lemma_bounds_unit(*d, p as int, u as int);
            assert(d.contracts@.len() == d.contracts.len());
        }
        let es = &d.contracts[d.plans[p].units[u].contract.0 as usize].events;
        let ghost now = |x: u64| stored_before(*d, p as int, u as int, x);
        mark_stores(&mut held, es, Ghost(now));
        proof {
            assert(es@ == events_at(*d, p as int, u as int));
            lemma_stored_before(*d, p as int, u as int);
        }
    }
    held
}

/// The buffers of a plan, each `Given` if the plan stores into it.
struct StoredByPlan {
    held: Vec<HeldBefore>,
}

/// What all plans store into: for each plan its buffers, and every place once or more.
struct AllStored {
    by_plan: Vec<StoredByPlan>,
    places: Vec<(u64, u64, u64)>,
}

impl AllStored {
    /// It is `d`'s.
    spec fn of(self, d: DeploymentData) -> bool {
        &&& self.by_plan@.len() == d.plans@.len()
        &&& forall|p: int|
            0 <= p < d.plans@.len() ==> by_plan_of(d, p, (#[trigger] self.by_plan@[p]).held@)
        &&& forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] places_of(d, p, self.places@)
    }
}

/// `held` says of each buffer of plan `p` whether the plan stores into it.
spec fn by_plan_of(d: DeploymentData, p: int, held: Seq<HeldBefore>) -> bool {
    held.len() == d.plans@[p].frame.buffers@.len() && tells(held, |x: u64| plan_stores(d, p, x))
}

/// `places` has the place of each buffer into which plan `p` stores.
spec fn places_of(d: DeploymentData, p: int, places: Seq<(u64, u64, u64)>) -> bool {
    forall|x: int|
        0 <= x < d.plans@[p].frame.buffers@.len() && plan_stores(d, p, x as u64)
            ==> places.contains(place_of(#[trigger] d.plans@[p].frame.buffers@[x]))
}

/// A list with one place more has the old ones, the new one, and all that it had of the plans
/// before `p`.
proof fn lemma_place_added(
    d: DeploymentData,
    p: int,
    had: Seq<(u64, u64, u64)>,
    at: (u64, u64, u64),
)
    ensures
        had.push(at).contains(at),
        forall|y: (u64, u64, u64)| #[trigger] had.contains(y) ==> had.push(at).contains(y),
        forall|y: int|
            0 <= y < p && places_of(d, y, had) ==> #[trigger] places_of(d, y, had.push(at)),
{
    let now = had.push(at);
    assert(now[had.len() as int] == at);
    assert forall|y: (u64, u64, u64)| #[trigger] had.contains(y) implies now.contains(y) by {
        let i = had.index_of(y);
        assert(now[i] == y);
    }
}

/// Memory at a place that each listed place misses, or is, stays one buffer's.
proof fn lemma_stays(d: DeploymentData, places: Seq<(u64, u64, u64)>, at: (u64, u64, u64))
    requires
        forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] places_of(d, p, places),
        forall|j: int|
            0 <= j < places.len() && places_meet(#[trigger] places[j], at) ==> places[j] == at,
    ensures
        stays(d, at),
{
    assert forall|p: int, x: int|
        0 <= p < d.plans@.len() && 0 <= x < d.plans@[p].frame.buffers@.len() && plan_stores(
            d,
            p,
            x as u64,
        ) && places_meet(place_of(#[trigger] d.plans@[p].frame.buffers@[x]), at) implies place_of(
        d.plans@[p].frame.buffers@[x],
    ) == at by {
        assert(places_of(d, p, places));
        let j = places.index_of(place_of(d.plans@[p].frame.buffers@[x]));
        assert(places[j] == place_of(d.plans@[p].frame.buffers@[x]));
    }
}

/// What all plans of `d` store into.
fn all_stored(d: &DeploymentData) -> (r: AllStored)
    requires
        input_bounds_ok(*d),
    ensures
        r.of(*d),
{
    let mut by_plan: Vec<StoredByPlan> = Vec::with_capacity(d.plans.len());
    let mut places: Vec<(u64, u64, u64)> = Vec::new();
    // By a buffer's number, the place that was listed for it last: most plans have the same one.
    let mut last: Vec<Option<(u64, u64, u64)>> = Vec::new();
    for p in 0..d.plans.len()
        invariant
            input_bounds_ok(*d) && by_plan@.len() == p,
            forall|y: int| 0 <= y < p ==> by_plan_of(*d, y, (#[trigger] by_plan@[y]).held@),
            forall|y: int| 0 <= y < p ==> #[trigger] places_of(*d, y, places@),
            forall|x: int|
                0 <= x < last@.len() ==> (#[trigger] last@[x] matches Some(at) ==> places@.contains(
                    at,
                )),
    {
        let bs = &d.plans[p].frame.buffers;
        let held = stored_by(d, p, bs.len());
        for x in 0..bs.len()
            invariant
                p < d.plans@.len() && *bs == d.plans@[p as int].frame.buffers,
                by_plan_of(*d, p as int, held@),
                forall|y: int| 0 <= y < p ==> #[trigger] places_of(*d, y, places@),
                forall|y: int|
                    0 <= y < last@.len() ==> (#[trigger] last@[y] matches Some(at)
                        ==> places@.contains(at)),
                forall|y: int|
                    0 <= y < x && plan_stores(*d, p as int, y as u64) ==> places@.contains(
                        place_of(#[trigger] bs@[y]),
                    ),
        {
            if last.len() <= x {
                last.push(None);
            }
            let at = (bs[x].alloc, bs[x].first, bs[x].count);
            if !matches!(held[x], HeldBefore::Given) {
                continue;
            }
            let known = x < last.len() && match last[x] {
                Some(had) => had.0 == at.0 && had.1 == at.1 && had.2 == at.2,
                None => false,
            };
            if !known {
                let ghost had = places@;
                places.push(at);
                proof {
                    lemma_place_added(*d, p as int, had, at);
                }
                if x < last.len() {
                    last.set(x, Some(at));
                }
            }
        }
        by_plan.push(StoredByPlan { held });
    }
    AllStored { by_plan, places }
}

/// Whether the memory of buffer `b` of plan `q`, which only proposes, is handed over to it.
fn check_handed_over(d: &DeploymentData, q: usize, b: u64, all: &AllStored) -> (r: bool)
    requires
        q < d.plans@.len() && proposes(*d, q as int) && all.of(*d),
    ensures
        r ==> handed_over(*d, q as int, b),
{
    let bs = &d.plans[q].frame.buffers;
    if b >= bs.len() as u64 {
        return false;
    }
    let y = &bs[b as usize];
    let at = (y.alloc, y.first, y.count);
    for i in 0..all.places.len()
        invariant
            at == place_of(d.plans@[q as int].frame.buffers@[b as int]),
            forall|j: int|
                0 <= j < i && places_meet(#[trigger] all.places@[j], at) ==> all.places@[j] == at,
    {
        let x = all.places[i];
        let meets = x.0 == at.0 && (x.1 as u128) < at.1 as u128 + at.2 as u128 && (at.1 as u128)
            < x.1 as u128 + x.2 as u128;
        if meets && !(x.1 == at.1 && x.2 == at.2) {
            return false;
        }
    }
    proof {
        lemma_stays(*d, all.places@, at);
    }
    for p in 0..d.plans.len()
        invariant
            q < d.plans@.len() && proposes(*d, q as int) && all.of(*d),
            b < d.plans@[q as int].frame.buffers@.len(),
            stays(*d, place_of(d.plans@[q as int].frame.buffers@[b as int])),
    {
        if p != q && b < d.plans[p].frame.buffers.len() as u64 {
            assert(by_plan_of(*d, p as int, all.by_plan@[p as int].held@));
            if matches!(all.by_plan[p].held[b as usize], HeldBefore::Given) && same_buffer_x(
                d,
                q,
                p,
                b,
            ) {
                assert(all.by_plan@[p as int].held@[b as int] is Given);
                assert(plan_stores(*d, p as int, b));
                return true;
            }
        }
    }
    false
}

/// What the buffers of plan `q` hold before its first unit.
fn held_first(d: &DeploymentData, q: usize) -> (held: Vec<HeldBefore>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
    ensures
        held@ == held_at(*d, q as int, 0),
{
    let p = &d.plans[q];
    let n = p.frame.buffers.len();
    let mut held = nothing(n);
    for x in 0..p.entry.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int],
            held@.len() == n,
            tells(
                held@,
                |b: u64|
                    exists|y: int|
                        0 <= y < x && says_filled(#[trigger] p.entry@[y], b, p.frame.params@),
            ),
    {
        let ghost now = |b: u64|
            exists|y: int| 0 <= y < x && says_filled(#[trigger] p.entry@[y], b, p.frame.params@);
        mark_fact(&mut held, &p.entry[x], &p.frame.params, Ghost(now));
    }
    assert(held@ =~= held_at(*d, q as int, 0));
    held
}

/// Whether event `n` of `k` reads a cell of a buffer that `held` has, or that an event before it
/// stores into.
fn check_has_a_source(
    k: &ContractData,
    n: usize,
    held: &Vec<HeldBefore>,
    p: Ghost<spec_fn(u64) -> bool>,
) -> (r: bool)
    requires
        n < k.events@.len() && tells(held@, p@),
    ensures
        r ==> has_a_source(*k, n as int, p@),
{
    let e = &k.events[n];
    for i in 0..e.reads.len()
        invariant
            n < k.events@.len() && *e == k.events@[n as int] && tells(held@, p@),
    {
        let v = &e.reads[i];
        for c in 0..v.cells.len()
            invariant
                n < k.events@.len() && *e == k.events@[n as int] && tells(held@, p@),
                i < e.reads@.len() && *v == e.reads@[i as int],
        {
            let b = v.cells[c].buffer.0;
            assert(k.events@[n as int].reads@[i as int].cells@[c as int].buffer.0 == b);
            if !dry(held, b) {
                proof {
                    lemma_dry(held@, b);
                }
                return true;
            }
            if check_stored_till(&k.events, n, b) {
                return true;
            }
        }
    }
    false
}

/// Whether each tile of buffer `b` lies in a buffer that `held` has.
fn check_made_of_filled(
    f: &FrameData,
    b: u64,
    held: &Vec<HeldBefore>,
    p: Ghost<spec_fn(u64) -> bool>,
) -> (r: bool)
    requires
        held@.len() == f.buffers@.len() && tells(held@, p@),
    ensures
        r ==> made_of_filled(*f, b as int, p@),
{
    if b >= f.buffers.len() as u64 || f.buffers[b as usize].count == 0 {
        return false;
    }
    let of = &f.buffers[b as usize];
    for i in 0..of.count
        invariant
            b < f.buffers@.len() && *of == f.buffers@[b as int],
            held@.len() == f.buffers@.len() && tells(held@, p@),
            forall|t: int|
                of.first <= t < of.first + i ==> #[trigger] tile_filled(*f, b as int, t, p@),
    {
        let Some(t) = of.first.checked_add(i) else {
            return false;
        };
        let mut covered = false;
        for x in 0..f.buffers.len()
            invariant
                b < f.buffers@.len() && *of == f.buffers@[b as int],
                held@.len() == f.buffers@.len() && tells(held@, p@),
                covered ==> tile_filled(*f, b as int, t as int, p@),
        {
            let y = &f.buffers[x];
            if y.alloc == of.alloc && y.first <= t && t - y.first < y.count
                && matches!(
                held[x],
                HeldBefore::Given
            ) {
                assert(held@[x as int] is Given);
                assert(p@(x as u64));
                assert(f.buffers@[x as int].alloc == f.buffers@[b as int].alloc);
                covered = true;
            }
        }
        if !covered {
            return false;
        }
    }
    true
}

/// Computes `is_own`.
fn check_is_own(k: &ContractData, n: usize, b: u64) -> (r: bool)
    requires
        n < k.events@.len(),
    ensures
        r == is_own(*k, n as int, b),
{
    let ls = &k.events[n].launches;
    let copy = ls.len() == 1 && ls[0].peer.is_some();
    let value = !k.inputs.is_empty() || !k.body.is_empty() || !k.outputs.is_empty();
    !copy && value && !check_is_named(k, b)
}

/// Whether event `n` of `k` may find buffer `b` as it is, though nothing filled it: `b` is of a
/// device that sends nothing in the collective, the copy takes what filled buffers make up, or
/// another plan handed it over to this one. `all`: what the plans store into, if plan `q` only
/// proposes.
fn check_let_through(
    d: &DeploymentData,
    (q, u, n): (usize, usize, usize),
    k: &ContractData,
    b: u64,
    held: &Vec<HeldBefore>,
    all: &Option<AllStored>,
) -> (r: bool)
    requires
        q < d.plans@.len() && n < k.events@.len() && *k == contract_at(*d, q as int, u as int),
        held@ == held_at(*d, q as int, u as int),
        all matches Some(all) ==> proposes(*d, q as int) && all.of(*d),
    ensures
        r ==> filled_for(*d, q as int, u as int, n as int, b),
{
    let (f, e) = (&d.plans[q].frame, &k.events[n]);
    let ghost p = |x: u64| filled_before(*d, q as int, u as int, x);
    if e.launches.len() == 1 && e.launches[0].peer.is_some() && check_made_of_filled(
        f,
        b,
        held,
        Ghost(p),
    ) {
        return true;
    }
    if check_is_own(k, n, b) {
        return true;
    }
    if !check_cells_alone(e, b) {
        return false;
    }
    if check_is_collective(e) && !check_is_input(k, b) && check_has_a_source(k, n, held, Ghost(p)) {
        return true;
    }
    match all {
        Some(all) => check_handed_over(d, q, b, all),
        None => false,
    }
}

/// The list `of` of the buffers that event `n` reads makes up what `event_reads_filled` asks of
/// cells.
proof fn lemma_cells_read(d: DeploymentData, (q, u, n): (int, int, int), of: Seq<u64>)
    requires
        forall|b: u64| #[trigger] of.contains(b) <==> reads_cell(events_at(d, q, u)[n], b),
        forall|x: int| 0 <= x < of.len() ==> may_read(d, q, u, n, #[trigger] of[x]),
    ensures
        forall|b: u64| #[trigger] reads_cell(events_at(d, q, u)[n], b) ==> may_read(d, q, u, n, b),
{
    assert forall|b: u64| #[trigger] reads_cell(events_at(d, q, u)[n], b) implies may_read(
        d,
        q,
        u,
        n,
        b,
    ) by {
        assert(of.contains(b));
    }
}

/// Asks event `n` of the contract `k` of unit `u` of plan `q`.
fn check_event(
    d: &DeploymentData,
    (q, u, n): (usize, usize, usize),
    k: &ContractData,
    held: &Vec<HeldBefore>,
    stored: &Option<AllStored>,
) -> (r: Result<(), NotWritten>)
    requires
        q < d.plans@.len() && n < k.events@.len(),
        *k == contract_at(*d, q as int, u as int),
        held@ == held_at(*d, q as int, u as int),
        stored matches Some(all) ==> proposes(*d, q as int) && all.of(*d),
    ensures
        r is Ok ==> event_reads_filled(*d, q as int, u as int, n as int),
{
    check_event_words(d, (q, u, n), k, held, stored)?;
    let of = read_cells(&k.events[n]);
    for i in 0..of.len()
        invariant
            q < d.plans@.len() && n < k.events@.len(),
            *k == contract_at(*d, q as int, u as int),
            held@ == held_at(*d, q as int, u as int),
            stored matches Some(all) ==> proposes(*d, q as int) && all.of(*d),
            forall|x: int|
                0 <= x < i ==> may_read(*d, q as int, u as int, n as int, #[trigger] of@[x]),
    {
        check_cell_read(d, (q, u, n), k, of[i], held, stored)?;
    }
    proof {
        lemma_cells_read(*d, (q as int, u as int, n as int), of@);
    }
    Ok(())
}

/// Whether event `n` may read cells of buffer `b`.
fn check_cell_read(
    d: &DeploymentData,
    (q, u, n): (usize, usize, usize),
    k: &ContractData,
    b: u64,
    held: &Vec<HeldBefore>,
    stored: &Option<AllStored>,
) -> (r: Result<(), NotWritten>)
    requires
        q < d.plans@.len() && n < k.events@.len(),
        *k == contract_at(*d, q as int, u as int),
        held@ == held_at(*d, q as int, u as int),
        stored matches Some(all) ==> proposes(*d, q as int) && all.of(*d),
    ensures
        r is Ok ==> may_read(*d, q as int, u as int, n as int, b),
{
    let (es, e) = (&k.events, &k.events[n]);
    assert(es@.len() == es.len());
    let not_waited = check_waits_for(es, n, b);
    if not_waited.is_some() {
        return Err(NotWritten { buffer: b, not_waited });
    }
    if !dry(held, b) {
        proof {
            lemma_dry(held@, b);
        }
        return Ok(());
    }
    let copy = e.launches.len() == 1 && e.launches[0].peer.is_some();
    if !copy && check_stored_till(es, n + 1, b) && !check_is_named(k, b) {
        return Ok(());
    }
    if check_let_through(d, (q, u, n), k, b, held, stored) {
        return Ok(());
    }
    Err(NotWritten { buffer: b, not_waited: None })
}

/// Asks the words of event `n`. Where a buffer holds nothing and may be let through, it asks again
/// with that one let through.
fn check_event_words(
    d: &DeploymentData,
    (q, u, n): (usize, usize, usize),
    k: &ContractData,
    held: &Vec<HeldBefore>,
    stored: &Option<AllStored>,
) -> (r: Result<(), NotWritten>)
    requires
        q < d.plans@.len() && n < k.events@.len(),
        *k == contract_at(*d, q as int, u as int),
        held@ == held_at(*d, q as int, u as int),
        stored matches Some(all) ==> proposes(*d, q as int) && all.of(*d),
    ensures
        r is Ok ==> words_written(k.events@, n as int, held_for(*d, q as int, u as int, n as int)),
{
    let ghost all = held_for(*d, q as int, u as int, n as int);
    let Err(first) = check_words(&k.events, n, held) else {
        proof {
            lemma_more_held(k.events@, n as int, held@, all);
        }
        return Ok(());
    };
    if first.not_waited.is_some() || !check_let_through(
        d,
        (q, u, n),
        k,
        first.buffer,
        held,
        stored,
    ) {
        return Err(first);
    }
    // Each buffer of whose words the event speaks, once.

    let mut of = started_with(&k.events[n]);
    let mut left = left_words(&k.events[n]);
    of.append(&mut left);
    let mut more = held.clone();
    proof {
        lemma_cloned(held@, more@);
    }
    for i in 0..of.len()
        invariant
            q < d.plans@.len() && n < k.events@.len(),
            *k == contract_at(*d, q as int, u as int),
            held@ == held_at(*d, q as int, u as int),
            stored matches Some(x) ==> proposes(*d, q as int) && x.of(*d),
            all == held_for(*d, q as int, u as int, n as int),
            more@.len() == held@.len(),
            forall|b: int|
                0 <= b < more@.len() && !(#[trigger] more@[b] is Nothing) ==> !(all[b] is Nothing),
    {
        let b = of[i];
        if b < more.len() as u64 && matches!(more[b as usize], HeldBefore::Nothing)
            && check_let_through(d, (q, u, n), k, b, held, stored) {
            more.set(b as usize, HeldBefore::Given);
        }
    }
    check_words(&k.events, n, &more)?;
    proof {
        lemma_more_held(k.events@, n as int, more@, all);
    }
    Ok(())
}

/// A clone of a list of `HeldBefore` is that list.
proof fn lemma_cloned(a: Seq<HeldBefore>, b: Seq<HeldBefore>)
    requires
        a.len() == b.len(),
        forall|i: int| 0 <= i < a.len() ==> cloned(#[trigger] a[i], b[i]),
    ensures
        a == b,
{
    assert(a =~= b);
}

/// Before unit `u + 1` a buffer is filled if it was before unit `u`, or if `u` stores into it.
proof fn lemma_unit_done(d: DeploymentData, q: int, u: int)
    requires
        0 <= u,
    ensures
        forall|b: u64| #[trigger]
            filled_before(d, q, u + 1, b) <==> filled_before(d, q, u, b) || any_stores(
                events_at(d, q, u),
                b,
            ),
{
}

/// Asks unit `u` of plan `q`, and marks what it stores into.
fn check_unit(
    d: &DeploymentData,
    (q, u): (usize, usize),
    held: &mut Vec<HeldBefore>,
    stored: &Option<AllStored>,
) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
        old(held)@ == held_at(*d, q as int, u as int),
        stored matches Some(all) ==> proposes(*d, q as int) && all.of(*d),
    ensures
        r is Ok ==> unit_reads_filled(*d, q as int, u as int) && final(held)@ == held_at(
            *d,
            q as int,
            u + 1,
        ),
{
    proof {
        lemma_bounds_unit(*d, q as int, u as int);
        assert(d.contracts@.len() == d.contracts.len());
    }
    let c = d.plans[q].units[u].contract.0;
    let k = &d.contracts[c as usize];
    let es = &k.events;
    if !is_host_work(&d.devices, es) {
        for n in 0..es.len()
            invariant
                *k == contract_at(*d, q as int, u as int) && *es == k.events,
                es@ == events_at(*d, q as int, u as int),
                held@ == held_at(*d, q as int, u as int),
                q < d.plans@.len(),
                stored matches Some(all) ==> proposes(*d, q as int) && all.of(*d),
                forall|x: int|
                    0 <= x < n ==> #[trigger] event_reads_filled(*d, q as int, u as int, x),
        {
            let asked = check_event(d, (q, u, n), k, held, stored);
            if let Err(why) = asked {
                return Err(refused(q, u, c, n, why));
            }
        }
    }
    let ghost now = |b: u64| filled_before(*d, q as int, u as int, b);
    mark_stores(held, es, Ghost(now));
    proof {
        lemma_unit_done(*d, q as int, u as int);
        assert(held@ =~= held_at(*d, q as int, u + 1));
    }
    Ok(())
}

/// **Rule::ReachingDefs, scratch: every launch of every plan finds only what something put there**
/// (`reads_filled`). One pass over each plan's units.
pub fn check_reads_filled(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> reads_filled(*d),
{
    // Made for the first plan that only proposes; most deployments have none.
    let mut all: Option<AllStored> = None;
    let none: Option<AllStored> = None;
    for q in 0..d.plans.len()
        invariant
            input_bounds_ok(*d),
            none is None,
            all matches Some(x) ==> x.of(*d),
            forall|x: int| 0 <= x < q ==> #[trigger] plan_reads_filled(*d, x),
    {
        let mut held = held_first(d, q);
        let proposes_q = proposes_x(d, q, steps);
        if proposes_q && all.is_none() {
            all = Some(all_stored(d));
        }
        let stored = if proposes_q {
            &all
        } else {
            &none
        };
        for u in 0..d.plans[q].units.len()
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                held@ == held_at(*d, q as int, u as int),
                stored matches Some(all) ==> proposes(*d, q as int) && all.of(*d),
                forall|x: int| 0 <= x < u ==> #[trigger] unit_reads_filled(*d, q as int, x),
        {
            check_unit(d, (q, u), &mut held, stored)?;
            *steps = steps.saturating_add(1);
        }
    }
    Ok(())
}

} // verus!
