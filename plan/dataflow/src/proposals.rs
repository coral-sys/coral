//! **Plans whose calls only propose** (`proposes`): they run kernels, and no value of the graph is
//! said of what those leave. Such a plan says which bytes each call reads and writes, and nothing
//! more. What it leaves for the host are words that somebody still has to judge, such as proposed
//! tokens of the next words of a request.
//!
//! No check of values speaks of such a plan's results, so the one thing to ask is that they spoil
//! nothing: **it stores into no allocation that holds a value, or an index word, which any plan
//! finds there at its start** (`keeps_apart`). Those are the weights, the pages, the recurrent
//! states, the outputs kept on a GPU and the page table. `kept_stated` lets a plan write there if
//! it states the value again at its end. This one may not: it states no value. The index words are
//! those that an integer fact reads and those by which a fact finds a stored value.
//!
//! **What is left out.** A request's words and a weight's file in host memory (`request_word`,
//! `weight_file`) are no kept values, as in `kept_stated`, nor is a value that a copy finds in host
//! memory (`host_cache_value`), and an index word in host memory arrives with each record. A buffer
//! that no entry fact names is some record's own: its plan writes it before it reads it. Calls of
//! two records on one GPU run in the order sent, so two plans may share such a buffer.
//!
//! **What this check cannot see**: like `kept_stated` it compares allocation numbers. That no
//! allocation of another number lies in the same memory is verified startup's question
//! (`kept_allocation_ranges_ok`), and so is the host memory that a word waits in to be told.
//!
//! A plan that is nearly of this kind, with one unit that gives an output or one stored value
//! stated, is not `proposes` and is not looked at here. So whoever sends the records of such plans
//! has to ask for `proposes` itself.
//!
//! **How it is asked.** Many facts of a plan name the same few buffers. So the buffers that a
//! plan's entry facts name are noted once (`NamedBuffers`), and each plan that only proposes is
//! asked for those. Only where one of them is written is each fact asked by itself, for the refusal
//! that names it.
//!
//! **Where a deployment has no plan of this kind, `proposals_apart` says nothing**: it holds for
//! want of a plan. What it says of a plan that is of this kind is `lemma_value_left`; the tests of
//! a small model in `tests/plans/tests/tiny/` have a builder's plans that pass and are refused.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::kept_stated::{
    host_cache_value_x, check_on_host, request_word_x, same_buffer_x, check_buffer_unwritten,
    weight_file_x, written_allocs, CAUSE_KEPT_INDEX,
};
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{
    affine_word_in, fact_word_in, host_cache_value, guarded_word_in, leaves, marked, on_host,
    request_word, same_buffer, weight_file, writes_in,
};
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_units::key_forms::check_is_constant;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_const;
use vstd::prelude::*;

verus! {

/// Refused: a plan that only proposes writes where a plan finds a value or an index word at its
/// start (`site` = that plan, `values` = its entry fact's index, the plan that writes).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PROPOSAL_WRITES: &'static str =
    "a plan whose calls only propose writes into an allocation that holds a value or an index word of an entry fact";

// ---------------------------------------------------------------- The statement
/// The contract says which bytes its calls touch, and of no value what it is: it takes none,
/// computes none and gives none.
// verus-lint: allow(no-new-open-spec): four lengths, which the engine's proofs about names and kept outputs read
pub open spec fn bytes_only(k: ContractData) -> bool {
    &&& is_const(k.items.den(), 0) || is_const(k.items.den(), 1)
    &&& k.inputs@.len() == 0 && k.body@.len() == 0 && k.outputs@.len() == 0
}

/// The launch is a kernel's: it is no copy, and it does not run on a host.
// verus-lint: allow(no-new-open-spec): two fields of a launch
pub open spec fn kernel_launch(d: DeploymentData, l: LaunchData) -> bool {
    l.peer is None && !(l.device < d.devices@.len() && d.devices@[l.device as int].kind is Host)
}

/// Some launch of the event is a kernel's.
#[verifier::opaque]
pub open spec fn event_calls(d: DeploymentData, e: EventData) -> bool {
    exists|l: int| 0 <= l < e.launches@.len() && kernel_launch(d, #[trigger] e.launches@[l])
}

/// Some event of the contract launches a kernel.
#[verifier::opaque]
pub open spec fn contract_calls(d: DeploymentData, k: ContractData) -> bool {
    exists|e: int| 0 <= e < k.events@.len() && event_calls(d, #[trigger] k.events@[e])
}

/// Some unit of plan `q` launches a kernel. The plans that write a table, and the one that loads
/// the weights, have copies alone.
#[verifier::opaque]
pub open spec fn runs_kernel(d: DeploymentData, q: int) -> bool {
    exists|u: int|
        0 <= u < d.plans@[q].units@.len() && (#[trigger] d.plans@[q].units@[u]).contract.0
            < d.contracts@.len() && contract_calls(
            d,
            d.contracts@[d.plans@[q].units@[u].contract.0 as int],
        )
}

/// Every unit's contract is `bytes_only`.
#[verifier::opaque]
pub open spec fn units_bytes_only(d: DeploymentData, q: int) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> (#[trigger] d.plans@[q].units@[u]).contract.0
            < d.contracts@.len() && bytes_only(
            d.contracts@[d.plans@[q].units@[u].contract.0 as int],
        )
}

/// No fact of the list states a stored value.
#[verifier::opaque]
pub open spec fn states_no_value(xs: Seq<AssertData>) -> bool {
    forall|x: int| 0 <= x < xs.len() ==> !(#[trigger] xs[x] is Stores)
}

/// **The calls of plan `q` only propose**: it runs a kernel, no unit says a value, and no fact at
/// its start or end does.
// verus-lint: allow(no-new-open-spec): verified startup reads a plan's kind off it
pub open spec fn proposes(d: DeploymentData, q: int) -> bool {
    runs_kernel(d, q) && units_bytes_only(d, q) && states_no_value(d.plans@[q].entry@)
        && states_no_value(d.plans@[q].exit@)
}

/// Fact `a` finds its value by a word of buffer `b`: in a guard, where a cell lies, or in the
/// value's name. How a view is written says nothing at a plan's start.
#[verifier::opaque]
pub open spec fn stored_word_in(a: AssertData, b: u64) -> bool {
    a matches AssertData::Stores { view, target } && {
        ||| guarded_word_in(view.guards@, target.group, b)
        ||| affine_word_in(target.index, b)
        ||| affine_word_in(target.element, b)
        ||| exists|c: int|
            0 <= c < view.cells@.len() && affine_word_in((#[trigger] view.cells@[c]).offset, b)
        ||| target.pin matches Some(p) && exists|k: int|
            0 <= k < p.guards@.len() && affine_word_in(#[trigger] p.guards@[k], b)
    }
}

/// Buffer `b` of plan `q2` is in host memory, or plan `q` has the same buffer and no unit of it
/// writes into its allocation.
// verus-lint: allow(no-new-open-spec): one case of the statement
pub open spec fn buffer_untouched(d: DeploymentData, q: int, q2: int, b: u64) -> bool {
    on_host(d, q2, b) || (same_buffer(d, q2, q, b) && !writes_in(
        d,
        q,
        d.plans@[q].frame.buffers@[b as int].alloc,
    ))
}

/// Every index word that fact `a` of plan `q2` reads lies in such a buffer, whether the fact is
/// about integers or finds a stored value by it.
#[verifier::opaque]
pub open spec fn fact_words_untouched(d: DeploymentData, q: int, q2: int, a: AssertData) -> bool {
    &&& forall|b: u64| #[trigger] fact_word_in(a, b) ==> buffer_untouched(d, q, q2, b)
    &&& forall|b: u64| #[trigger] stored_word_in(a, b) ==> buffer_untouched(d, q, q2, b)
}

/// Plan `q` leaves alone what entry fact `x` of plan `q2` speaks of: the allocations of a stored
/// value, and those of the index words that the fact reads. Left out is what lies in host memory: a
/// request's word, a weight's file, a value that a copy finds there, and index words
/// (`buffer_untouched`).
// verus-lint: allow(no-new-open-spec): the statement for one fact
pub open spec fn fact_left(d: DeploymentData, q: int, q2: int, x: int) -> bool {
    let a = d.plans@[q2].entry@[x];
    &&& a is Stores ==> request_word(d, q2, a) || weight_file(d, q2, a) || host_cache_value(
        d,
        q2,
        a,
    ) || leaves(d, q, a)
    &&& fact_words_untouched(d, q, q2, a)
}

/// **Plan `q` stores into no allocation that holds what any plan finds at its start**, but for what
/// `fact_left` leaves out.
#[verifier::opaque]
pub open spec fn keeps_apart(d: DeploymentData, q: int) -> bool {
    forall|q2: int, x: int|
        0 <= q2 < d.plans@.len() && 0 <= x < d.plans@[q2].entry@.len() ==> #[trigger] fact_left(
            d,
            q,
            q2,
            x,
        )
}

/// **Every plan whose calls only propose keeps apart from what the plans find.** Where no plan is
/// of this kind it says nothing.
#[verifier::opaque]
pub open spec fn proposals_apart(d: DeploymentData) -> bool {
    forall|q: int| 0 <= q < d.plans@.len() && #[trigger] proposes(d, q) ==> keeps_apart(d, q)
}

/// **A plan that only proposes hands nobody a value**: no exit fact of what it denotes states one.
pub proof fn lemma_proposes_no_value(d: DeploymentData, q: int)
    requires
        0 <= q < d.plans@.len() && proposes(d, q),
    ensures
        forall|x: int|
            0 <= x < d.den().plans[q].exit.len() ==> !(
            #[trigger] d.den().plans[q].exit[x] is Stores),
{
    reveal(states_no_value);
    reveal(DeploymentData::den);
    reveal(PlanData::den);
    reveal(AssertData::den);
    let xs = d.plans@[q].exit@;
    assert forall|x: int| 0 <= x < d.den().plans[q].exit.len() implies !(
    #[trigger] d.den().plans[q].exit[x] is Stores) by {
        assert(d.den().plans[q].exit[x] == xs[x].den());
        assert(!(xs[x] is Stores));
    }
}

/// What the check gives for one plan and one stored value: no unit of the plan writes into an
/// allocation that a cell of it lies in.
pub proof fn lemma_value_left(d: DeploymentData, q: int, q2: int, x: int)
    requires
        proposals_apart(d),
        0 <= q < d.plans@.len() && proposes(d, q),
        0 <= q2 < d.plans@.len() && 0 <= x < d.plans@[q2].entry@.len(),
        d.plans@[q2].entry@[x] is Stores,
        !request_word(d, q2, d.plans@[q2].entry@[x]) && !weight_file(d, q2, d.plans@[q2].entry@[x])
            && !host_cache_value(d, q2, d.plans@[q2].entry@[x]),
    ensures
        leaves(d, q, d.plans@[q2].entry@[x]),
{
    reveal(proposals_apart);
    reveal(keeps_apart);
    assert(fact_left(d, q, q2, x));
}

// ---------------------------------------------------------------- Is it such a plan
/// Which plans only propose, by index.
// verus-lint: allow(no-new-open-spec): one bool a plan, which the check of the host reads takes as stated
pub open spec fn proposing(d: DeploymentData) -> Seq<bool> {
    Seq::new(d.plans@.len(), |q: int| proposes(d, q))
}

/// `proposing`, decided.
pub fn proposing_x(d: &DeploymentData, steps: &mut u64) -> (r: Vec<bool>)
    ensures
        r@ == proposing(*d),
{
    let mut out: Vec<bool> = Vec::with_capacity(d.plans.len());
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            out@.len() == q,
            forall|i: int| 0 <= i < q ==> #[trigger] out@[i] == proposes(*d, i),
        decreases d.plans@.len() - q,
    {
        out.push(proposes_x(d, q, steps));
        q += 1;
    }
    assert(out@ =~= proposing(*d));
    out
}

/// `bytes_only`, decided.
pub fn check_bytes_only(k: &ContractData) -> (r: bool)
    ensures
        r == bytes_only(*k),
{
    (check_is_constant(&k.items, 0) || check_is_constant(&k.items, 1)) && k.inputs.is_empty()
        && k.body.is_empty() && k.outputs.is_empty()
}

/// `kernel_launch`, decided.
fn check_kernel_launch(d: &DeploymentData, l: &LaunchData) -> (r: bool)
    ensures
        r == kernel_launch(*d, *l),
{
    l.peer.is_none() && !(l.device < d.devices.len() as u64
        && matches!(d.devices[l.device as usize].kind, DeviceKindData::Host))
}

/// `event_calls`, decided.
fn check_event_calls(d: &DeploymentData, e: &EventData) -> (r: bool)
    ensures
        r == event_calls(*d, *e),
{
    proof {
        reveal(event_calls);
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            forall|i: int| 0 <= i < l ==> !kernel_launch(*d, #[trigger] e.launches@[i]),
        decreases e.launches@.len() - l,
    {
        if check_kernel_launch(d, &e.launches[l]) {
            assert(kernel_launch(*d, e.launches@[l as int]) && event_calls(*d, *e)) by {
                reveal(event_calls);
            }
            return true;
        }
        l += 1;
    }
    false
}

/// `contract_calls`, decided.
fn check_contract_calls(d: &DeploymentData, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r == contract_calls(*d, *k),
{
    proof {
        reveal(contract_calls);
    }
    count(steps, k.events.len() as u64);
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|i: int| 0 <= i < e ==> !event_calls(*d, #[trigger] k.events@[i]),
        decreases k.events@.len() - e,
    {
        if check_event_calls(d, &k.events[e]) {
            assert(event_calls(*d, k.events@[e as int]) && contract_calls(*d, *k)) by {
                reveal(contract_calls);
            }
            return true;
        }
        e += 1;
    }
    false
}

/// `states_no_value`, decided.
fn check_states_no_value(xs: &Vec<AssertData>, steps: &mut u64) -> (r: bool)
    ensures
        r == states_no_value(xs@),
{
    proof {
        reveal(states_no_value);
    }
    count(steps, xs.len() as u64);
    let mut x: usize = 0;
    while x < xs.len()
        invariant
            x <= xs@.len(),
            forall|i: int| 0 <= i < x ==> !(#[trigger] xs@[i] is Stores),
        decreases xs@.len() - x,
    {
        if matches!(xs[x], AssertData::Stores { .. }) {
            assert(xs@[x as int] is Stores && !states_no_value(xs@)) by {
                reveal(states_no_value);
            }
            return false;
        }
        x += 1;
    }
    true
}

/// `proposes`, decided: verified startup asks it for a plan's kind.
pub fn proposes_x(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == proposes(*d, q as int),
{
    let p = &d.plans[q];
    if !check_states_no_value(&p.entry, steps) || !check_states_no_value(&p.exit, steps) {
        return false;
    }
    count(steps, p.units.len() as u64);
    let mut calls = false;
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|i: int|
                0 <= i < u ==> (#[trigger] p.units@[i]).contract.0 < d.contracts@.len()
                    && bytes_only(d.contracts@[p.units@[i].contract.0 as int]),
            calls ==> runs_kernel(*d, q as int),
            !calls ==> forall|i: int|
                0 <= i < u ==> !contract_calls(
                    *d,
                    d.contracts@[(#[trigger] p.units@[i]).contract.0 as int],
                ),
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract.0;
        if c >= d.contracts.len() as u64 || !check_bytes_only(&d.contracts[c as usize]) {
            assert(!units_bytes_only(*d, q as int)) by {
                reveal(units_bytes_only);
                assert(p.units@[u as int].contract.0 == c);
            }
            return false;
        }
        if !calls && check_contract_calls(d, &d.contracts[c as usize], steps) {
            assert(runs_kernel(*d, q as int)) by {
                reveal(runs_kernel);
                assert(d.plans@[q as int].units@[u as int].contract.0 == c);
            }
            calls = true;
        }
        u += 1;
    }
    proof {
        reveal(units_bytes_only);
        reveal(runs_kernel);
    }
    calls
}

// ---------------------------------------------------------------- What a plan's facts name
/// Buffer `b` is marked.
#[verifier::opaque]
spec fn noted(s: Seq<bool>, b: u64) -> bool {
    b < s.len() && s[b as int]
}

/// Every mark of `s` stands in `t`.
#[verifier::opaque]
spec fn more_noted(s: Seq<bool>, t: Seq<bool>) -> bool {
    s.len() == t.len() && forall|b: u64| #[trigger] noted(s, b) ==> noted(t, b)
}

proof fn lemma_more_noted(s: Seq<bool>, t: Seq<bool>, u: Seq<bool>)
    requires
        more_noted(s, t) && more_noted(t, u),
    ensures
        more_noted(s, u),
{
    reveal(more_noted);
}

/// Every index word that fact `a` reads lies in a marked buffer.
#[verifier::opaque]
spec fn words_noted(a: AssertData, s: Seq<bool>) -> bool {
    &&& forall|b: u64| #[trigger] fact_word_in(a, b) ==> noted(s, b)
    &&& forall|b: u64| #[trigger] stored_word_in(a, b) ==> noted(s, b)
}

/// So does each cell of the value that it stores, unless the value is none that is kept
/// (`fact_left`).
#[verifier::opaque]
spec fn cells_noted(d: DeploymentData, q2: int, a: AssertData, s: Seq<bool>) -> bool {
    a matches AssertData::Stores { view, .. } ==> request_word(d, q2, a) || weight_file(d, q2, a)
        || host_cache_value(d, q2, a) || forall|c: int|
        0 <= c < view.cells@.len() ==> noted(s, (#[trigger] view.cells@[c]).buffer.0)
}

/// **The buffers that entry facts of one plan name**, by the plan's own numbers: those of the index
/// words, and those in which a kept value lies.
struct NamedBuffers {
    words: Vec<bool>,
    cells: Vec<bool>,
}

impl NamedBuffers {
    /// They hold what entry fact `x` of plan `q2` names.
    spec fn has(self, d: DeploymentData, q2: int, x: int) -> bool {
        let a = d.plans@[q2].entry@[x];
        words_noted(a, self.words@) && cells_noted(d, q2, a, self.cells@)
    }

    /// Plan `q` leaves each of them alone.
    #[verifier::opaque]
    spec fn left(self, d: DeploymentData, q: int, q2: int) -> bool {
        &&& forall|b: u64| #[trigger] noted(self.words@, b) ==> buffer_untouched(d, q, q2, b)
        &&& forall|b: u64| #[trigger]
            noted(self.cells@, b) ==> b < d.plans@[q].frame.buffers@.len() && !writes_in(
                d,
                q,
                d.plans@[q].frame.buffers@[b as int].alloc,
            )
    }

    /// Every buffer that `was` holds.
    spec fn more(self, was: NamedBuffers) -> bool {
        more_noted(was.words@, self.words@) && more_noted(was.cells@, self.cells@)
    }
}

/// What a fact names stays noted.
proof fn lemma_still_has(d: DeploymentData, q2: int, x: int, was: NamedBuffers, now: NamedBuffers)
    requires
        was.has(d, q2, x) && now.more(was),
    ensures
        now.has(d, q2, x),
{
    reveal(more_noted);
    reveal(words_noted);
    reveal(cells_noted);
}

/// **A fact whose buffers are left alone is left**, as `fact_left` says it.
proof fn lemma_fact_left(d: DeploymentData, q: int, q2: int, x: int, n: NamedBuffers)
    requires
        n.has(d, q2, x) && n.left(d, q, q2),
    ensures
        fact_left(d, q, q2, x),
{
    reveal(NamedBuffers::left);
    reveal(words_noted);
    reveal(cells_noted);
    reveal(fact_words_untouched);
    reveal(leaves);
}

/// Marks buffer `b`, if the plan has it.
fn note(s: &mut Vec<bool>, b: u64) -> (r: bool)
    ensures
        more_noted(old(s)@, final(s)@),
        r ==> noted(final(s)@, b),
{
    proof {
        reveal(more_noted);
        reveal(noted);
    }
    if b >= s.len() as u64 {
        return false;
    }
    s.set(b as usize, true);
    true
}

/// Marks the buffers of the words of `a`.
fn note_words(a: &AffineData, s: &mut Vec<bool>, steps: &mut u64) -> (r: bool)
    ensures
        more_noted(old(s)@, final(s)@),
        r ==> forall|b: u64| #[trigger] affine_word_in(*a, b) ==> noted(final(s)@, b),
{
    proof {
        reveal(affine_word_in);
        reveal(more_noted);
    }
    count(steps, a.words.len() as u64);
    let mut n: usize = 0;
    while n < a.words.len()
        invariant
            more_noted(old(s)@, s@),
            n <= a.words@.len(),
            forall|i: int| 0 <= i < n ==> noted(s@, (#[trigger] a.words@[i]).1.buffer.0),
        decreases a.words@.len() - n,
    {
        let ghost was = s@;
        if !note(s, a.words[n].1.buffer.0) {
            proof {
                lemma_more_noted(old(s)@, was, s@);
            }
            return false;
        }
        proof {
            reveal(more_noted);
        }
        n += 1;
    }
    true
}

/// The same of every term of a list.
fn note_terms(xs: &Vec<AffineData>, s: &mut Vec<bool>, steps: &mut u64) -> (r: bool)
    ensures
        more_noted(old(s)@, final(s)@),
        r ==> forall|i: int, b: u64|
            0 <= i < xs@.len() && #[trigger] affine_word_in(xs@[i], b) ==> noted(final(s)@, b),
{
    proof {
        reveal(more_noted);
    }
    let mut k: usize = 0;
    while k < xs.len()
        invariant
            more_noted(old(s)@, s@),
            k <= xs@.len(),
            forall|i: int, b: u64|
                0 <= i < k && #[trigger] affine_word_in(xs@[i], b) ==> noted(s@, b),
        decreases xs@.len() - k,
    {
        let ghost was = s@;
        let all = note_words(&xs[k], s, steps);
        proof {
            lemma_more_noted(old(s)@, was, s@);
        }
        if !all {
            return false;
        }
        proof {
            reveal(more_noted);
        }
        k += 1;
    }
    true
}

/// The same of a guarded term.
fn note_guarded(gs: &Vec<AffineData>, v: &AffineData, s: &mut Vec<bool>, steps: &mut u64) -> (r:
    bool)
    ensures
        more_noted(old(s)@, final(s)@),
        r ==> forall|b: u64| #[trigger] guarded_word_in(gs@, *v, b) ==> noted(final(s)@, b),
{
    proof {
        reveal(guarded_word_in);
        reveal(more_noted);
    }
    note_words(v, s, steps) && note_terms(gs, s, steps)
}

/// The same of where the cells lie.
fn note_places(cs: &Vec<CellData>, s: &mut Vec<bool>, steps: &mut u64) -> (r: bool)
    ensures
        more_noted(old(s)@, final(s)@),
        r ==> forall|c: int, b: u64|
            0 <= c < cs@.len() && #[trigger] affine_word_in(cs@[c].offset, b) ==> noted(
                final(s)@,
                b,
            ),
{
    proof {
        reveal(more_noted);
    }
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            more_noted(old(s)@, s@),
            k <= cs@.len(),
            forall|c: int, b: u64|
                0 <= c < k && #[trigger] affine_word_in(cs@[c].offset, b) ==> noted(s@, b),
        decreases cs@.len() - k,
    {
        let ghost was = s@;
        let all = note_words(&cs[k].offset, s, steps);
        proof {
            lemma_more_noted(old(s)@, was, s@);
        }
        if !all {
            return false;
        }
        proof {
            reveal(more_noted);
        }
        k += 1;
    }
    true
}

/// Marks the buffers of the words by which a stored value is found (`stored_word_in`).
fn note_stored_words(a: &AssertData, s: &mut Vec<bool>, steps: &mut u64) -> (r: bool)
    ensures
        more_noted(old(s)@, final(s)@),
        r ==> forall|b: u64| #[trigger] stored_word_in(*a, b) ==> noted(final(s)@, b),
{
    proof {
        reveal(stored_word_in);
        reveal(more_noted);
    }
    match a {
        AssertData::Stores { view, target } => {
            let pinned = match &target.pin {
                Some(p) => note_terms(&p.guards, s, steps),
                None => true,
            };
            pinned && note_guarded(&view.guards, &target.group, s, steps) && note_words(
                &target.index,
                s,
                steps,
            ) && note_words(&target.element, s, steps) && note_places(&view.cells, s, steps)
        },
        _ => true,
    }
}

/// `words_noted`, made so.
fn note_fact_words(a: &AssertData, s: &mut Vec<bool>, steps: &mut u64) -> (r: bool)
    ensures
        more_noted(old(s)@, final(s)@),
        r ==> words_noted(*a, final(s)@),
{
    proof {
        reveal(words_noted);
        reveal(more_noted);
    }
    let ints = match a {
        AssertData::Stores { .. } => true,
        AssertData::AllHold { guards, conclusion, .. } => note_guarded(
            guards,
            conclusion,
            s,
            steps,
        ),
        AssertData::Distinct { guards, value, .. } => note_guarded(guards, value, s, steps),
        AssertData::Apart { left, right } => note_guarded(&left.guards, &left.value, s, steps)
            && note_guarded(&right.guards, &right.value, s, steps),
    };
    ints && note_stored_words(a, s, steps)
}

/// `cells_noted`, made so.
fn note_fact_cells(
    d: &DeploymentData,
    q2: usize,
    a: &AssertData,
    s: &mut Vec<bool>,
    steps: &mut u64,
) -> (r: bool)
    requires
        q2 < d.plans@.len(),
    ensures
        more_noted(old(s)@, final(s)@),
        r ==> cells_noted(*d, q2 as int, *a, final(s)@),
{
    proof {
        reveal(cells_noted);
        reveal(more_noted);
    }
    let view = match a {
        AssertData::Stores { view, .. } => view,
        _ => {
            return true;
        },
    };
    if request_word_x(d, q2, a, steps) || weight_file_x(d, q2, a, steps) || host_cache_value_x(
        d,
        q2,
        a,
        steps,
    ) {
        return true;
    }
    count(steps, view.cells.len() as u64);
    let mut c: usize = 0;
    while c < view.cells.len()
        invariant
            more_noted(old(s)@, s@),
            c <= view.cells@.len(),
            forall|i: int| 0 <= i < c ==> noted(s@, (#[trigger] view.cells@[i]).buffer.0),
        decreases view.cells@.len() - c,
    {
        let ghost was = s@;
        let there = note(s, view.cells[c].buffer.0);
        proof {
            lemma_more_noted(old(s)@, was, s@);
        }
        if !there {
            return false;
        }
        proof {
            reveal(more_noted);
        }
        c += 1;
    }
    true
}

/// Notes what entry fact `x` of plan `q2` names.
fn note_fact(d: &DeploymentData, q2: usize, x: usize, n: &mut NamedBuffers, steps: &mut u64) -> (r:
    bool)
    requires
        q2 < d.plans@.len(),
        x < d.plans@[q2 as int].entry@.len(),
    ensures
        final(n).more(*old(n)),
        r ==> final(n).has(*d, q2 as int, x as int),
{
    let a = &d.plans[q2].entry[x];
    let cells = note_fact_cells(d, q2, a, &mut n.cells, steps);
    let words = note_fact_words(a, &mut n.words, steps);
    cells && words
}

/// No buffer of plan `q2` is noted yet.
fn note_nothing(d: &DeploymentData, q2: usize) -> (r: NamedBuffers)
    requires
        q2 < d.plans@.len(),
{
    let many = d.plans[q2].frame.buffers.len();
    NamedBuffers { words: vec![false; many], cells: vec![false; many] }
}

/// **The buffers that the entry facts of plan `q2` name**, all of them; none, where a fact names a
/// buffer that the plan does not have.
fn named_by_plan(d: &DeploymentData, q2: usize, steps: &mut u64) -> (r: Option<NamedBuffers>)
    requires
        q2 < d.plans@.len(),
    ensures
        r matches Some(n) ==> forall|x: int|
            0 <= x < d.plans@[q2 as int].entry@.len() ==> #[trigger] n.has(*d, q2 as int, x),
{
    let mut n = note_nothing(d, q2);
    let mut x: usize = 0;
    while x < d.plans[q2].entry.len()
        invariant
            q2 < d.plans@.len(),
            x <= d.plans@[q2 as int].entry@.len(),
            forall|i: int| 0 <= i < x ==> #[trigger] n.has(*d, q2 as int, i),
        decreases d.plans@[q2 as int].entry@.len() - x,
    {
        let ghost was = n;
        if !note_fact(d, q2, x, &mut n, steps) {
            return None;
        }
        proof {
            assert forall|i: int| 0 <= i < x implies #[trigger] n.has(*d, q2 as int, i) by {
                assert(was.has(*d, q2 as int, i));
                lemma_still_has(*d, q2 as int, i, was, n);
            }
        }
        x += 1;
    }
    Some(n)
}

/// The same of every plan.
spec fn named_ok(d: DeploymentData, ns: Seq<Option<NamedBuffers>>, many: int) -> bool {
    ns.len() == many && forall|p: int, x: int|
        0 <= p < many && 0 <= x < d.plans@[p].entry@.len() && ns[p] is Some
            ==> #[trigger] ns[p]->Some_0.has(d, p, x)
}

/// The buffers that each plan's entry facts name.
fn named_by_plans(d: &DeploymentData, steps: &mut u64) -> (r: Vec<Option<NamedBuffers>>)
    ensures
        named_ok(*d, r@, d.plans@.len() as int),
{
    let mut ns: Vec<Option<NamedBuffers>> = Vec::with_capacity(d.plans.len());
    let mut q2: usize = 0;
    while q2 < d.plans.len()
        invariant
            q2 <= d.plans@.len(),
            named_ok(*d, ns@, q2 as int),
        decreases d.plans@.len() - q2,
    {
        ns.push(named_by_plan(d, q2, steps));
        q2 += 1;
    }
    ns
}

// ---------------------------------------------------------------- What it leaves alone
/// `NamedBuffers::left`, soundly; `w` marks the allocations that plan `q` writes into.
fn check_named_left(
    d: &DeploymentData,
    q: usize,
    q2: usize,
    n: &NamedBuffers,
    w: &Vec<bool>,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && q2 < d.plans@.len(),
        marked(*d, q as int, w@, d.plans@[q as int].units@.len() as int),
    ensures
        r ==> n.left(*d, q as int, q2 as int),
{
    proof {
        reveal(noted);
        reveal(NamedBuffers::left);
    }
    count(steps, add_steps(n.words.len() as u64, n.cells.len() as u64));
    let mut b: usize = 0;
    while b < n.words.len()
        invariant
            q < d.plans@.len() && q2 < d.plans@.len(),
            marked(*d, q as int, w@, d.plans@[q as int].units@.len() as int),
            b <= n.words@.len(),
            forall|i: u64|
                i < b && #[trigger] noted(n.words@, i) ==> buffer_untouched(
                    *d,
                    q as int,
                    q2 as int,
                    i,
                ),
        decreases n.words@.len() - b,
    {
        let at = b as u64;
        if n.words[b] && !check_on_host(d, q2, at) && !(same_buffer_x(d, q2, q, at)
            && check_buffer_unwritten(d, q, at, w)) {
            return false;
        }
        proof {
            reveal(noted);
        }
        b += 1;
    }
    let mut b: usize = 0;
    while b < n.cells.len()
        invariant
            q < d.plans@.len(),
            marked(*d, q as int, w@, d.plans@[q as int].units@.len() as int),
            b <= n.cells@.len(),
            forall|i: u64|
                i < b && #[trigger] noted(n.cells@, i) ==> i
                    < d.plans@[q as int].frame.buffers@.len() && !writes_in(
                    *d,
                    q as int,
                    d.plans@[q as int].frame.buffers@[i as int].alloc,
                ),
        decreases n.cells@.len() - b,
    {
        if n.cells[b] && !check_buffer_unwritten(d, q, b as u64, w) {
            return false;
        }
        proof {
            reveal(noted);
        }
        b += 1;
    }
    true
}

/// `fact_left`, soundly, asked of the one fact; `w` marks the allocations that plan `q` writes
/// into.
fn check_fact_left(
    d: &DeploymentData,
    q: usize,
    q2: usize,
    x: usize,
    w: &Vec<bool>,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && q2 < d.plans@.len(),
        x < d.plans@[q2 as int].entry@.len(),
        marked(*d, q as int, w@, d.plans@[q as int].units@.len() as int),
    ensures
        r ==> fact_left(*d, q as int, q2 as int, x as int),
{
    let mut n = note_nothing(d, q2);
    let r = note_fact(d, q2, x, &mut n, steps) && check_named_left(d, q, q2, &n, w, steps);
    proof {
        if r {
            lemma_fact_left(*d, q as int, q2 as int, x as int, n);
        }
    }
    r
}

fn refuse(q2: usize, x: usize, q: usize, cause: &'static str) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(q2 as u64),
            unit: None,
            contract: None,
            buffer: None,
            port: None,
            node: None,
        },
        values: vec![x as i64, q as i64],
    }
}

/// Plan `q` leaves alone each entry fact of plan `q2`, asked one by one, or the refusal naming the
/// first that it does not.
fn check_facts_left(d: &DeploymentData, q: usize, q2: usize, w: &Vec<bool>, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        q < d.plans@.len() && q2 < d.plans@.len(),
        marked(*d, q as int, w@, d.plans@[q as int].units@.len() as int),
    ensures
        r is Ok ==> forall|x: int|
            0 <= x < d.plans@[q2 as int].entry@.len() ==> #[trigger] fact_left(
                *d,
                q as int,
                q2 as int,
                x,
            ),
{
    let mut x: usize = 0;
    while x < d.plans[q2].entry.len()
        invariant
            q < d.plans@.len(),
            q2 < d.plans@.len(),
            x <= d.plans@[q2 as int].entry@.len(),
            marked(*d, q as int, w@, d.plans@[q as int].units@.len() as int),
            forall|i: int| 0 <= i < x ==> #[trigger] fact_left(*d, q as int, q2 as int, i),
        decreases d.plans@[q2 as int].entry@.len() - x,
    {
        if !check_fact_left(d, q, q2, x, w, steps) {
            return Err(refuse(q2, x, q, CAUSE_PROPOSAL_WRITES));
        }
        x += 1;
    }
    Ok(())
}

/// `keeps_apart`, or the refusal naming the entry fact and plan `q`. `ns` holds the buffers that
/// each plan's facts name: a plan whose buffers are left alone has every fact left, and only of
/// another is each fact asked by itself.
fn check_apart(d: &DeploymentData, q: usize, ns: &Vec<Option<NamedBuffers>>, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        named_ok(*d, ns@, d.plans@.len() as int),
    ensures
        r is Ok ==> keeps_apart(*d, q as int),
{
    let w = match written_allocs(d, q, steps) {
        Some(w) => w,
        None => return Err(refuse(q, 0, q, CAUSE_KEPT_INDEX)),
    };
    let mut q2: usize = 0;
    while q2 < d.plans.len()
        invariant
            q < d.plans@.len(),
            q2 <= d.plans@.len(),
            named_ok(*d, ns@, d.plans@.len() as int),
            marked(*d, q as int, w@, d.plans@[q as int].units@.len() as int),
            forall|p: int, x: int|
                0 <= p < q2 && 0 <= x < d.plans@[p].entry@.len() ==> #[trigger] fact_left(
                    *d,
                    q as int,
                    p,
                    x,
                ),
        decreases d.plans@.len() - q2,
    {
        let all = match &ns[q2] {
            Some(n) => check_named_left(d, q, q2, n, &w, steps),
            None => false,
        };
        if all {
            proof {
                let n = ns@[q2 as int]->Some_0;
                assert forall|x: int|
                    0 <= x < d.plans@[q2 as int].entry@.len() implies #[trigger] fact_left(
                    *d,
                    q as int,
                    q2 as int,
                    x,
                ) by {
                    assert(n.has(*d, q2 as int, x));
                    lemma_fact_left(*d, q as int, q2 as int, x, n);
                }
            }
        } else {
            check_facts_left(d, q, q2, &w, steps)?;
        }
        q2 += 1;
    }
    proof {
        reveal(keeps_apart);
    }
    Ok(())
}

/// **A plan whose calls only propose writes over nothing that a plan finds**: `proposals_apart`, or
/// the refusal naming the plan and the entry fact, and the plan that writes.
pub fn check_proposals(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> proposals_apart(*d),
{
    let mut ns: Option<Vec<Option<NamedBuffers>>> = None;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            ns matches Some(l) ==> named_ok(*d, l@, d.plans@.len() as int),
            forall|p: int| 0 <= p < q && #[trigger] proposes(*d, p) ==> keeps_apart(*d, p),
        decreases d.plans@.len() - q,
    {
        if proposes_x(d, q, steps) {
            let l = match ns {
                Some(l) => l,
                None => named_by_plans(d, steps),
            };
            check_apart(d, q, &l, steps)?;
            ns = Some(l);
        }
        q += 1;
    }
    proof {
        reveal(proposals_apart);
    }
    Ok(())
}

} // verus!
