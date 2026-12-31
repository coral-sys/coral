//! **The staged bytes at a unit's entry: a table only the invocation's upload writes holds the
//! staged bytes at every later position of the invocation** (`lemma_staged_at`). The invocation's
//! memory is the serial replay: its units run in order and each unit's events back to back, so
//! between the upload at `(u0, j0)` and a later position `(u, j)` only events of the same
//! invocation run. The upload stores exactly its staged bytes (`staged_ok`, a finished staged op on
//! a GPU) and its invocation event replays that (`op_replayed`). Every event after it misses the
//! table: its stores lie in its write views at its op's start memory (`event_ok`), where its
//! `int_pre` holds (`ops_int_pre`), and no other event of the plan writes the table's buffer there
//! (`only_upload_writes`, a plan check). Nothing of `runtime_ok` or the serving theorem is used.
//! The premise `ops_int_pre` is part of `theorem_physical_safety`'s conclusion, which asks for
//! complete invocations (`device_trace_ok`): for a stopped run it is not there, and nothing here
//! speaks of one.
#![allow(unused_imports)]
use coral_spec::execution::run::staged_tables::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Where the lemma looks: invocation `k`, its upload op `iu` at `(u0, j0)` with staged bytes `s`,
/// the table's buffer `b`, byte `x`.
pub ghost struct StagedSite {
    /// The invocation.
    pub k: int,
    /// The upload's trace op.
    pub iu: int,
    /// The upload's unit.
    pub u0: int,
    /// The upload's event in its unit.
    pub j0: int,
    /// The table's buffer.
    pub b: BufferId,
    /// The byte.
    pub x: Addr,
    /// The bytes the host staged for the upload.
    pub s: Mem,
}

/// Every op met its integer precondition at its start memory: part of what
/// `theorem_physical_safety` concludes.
#[verifier::opaque]
pub open spec fn ops_int_pre(d: Deployment, r: Run) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() ==> ints_hold(
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int].int_pre,
            r.trace.ops[i].event.m0,
            r.invocations[r.trace.ops[i].step as int].args,
        )
}

/// What the lemma reads of the run: it is well formed, invocation `k` ran to the end, the device
/// assumptions under our duties, every op inside its contract event, and `ops_int_pre`.
#[verifier::opaque]
pub open spec fn staged_ctx(d: Deployment, r: Run, k: int) -> bool {
    &&& 0 <= k < r.invocations.len()
    &&& run_wf(d, r)
    &&& submission_prefix_rules(d, r)
    &&& invocations_args_ok(d, r)
    &&& seal_physical(d)
    &&& staged_ops_ok(d, r)
    &&& invocations_complete(d, r, k)
    &&& ops_event_ok(d, r)
    &&& ops_int_pre(d, r)
}

/// The site is one: the upload op runs `(u0, j0)` of invocation `k` on no host, with staged bytes
/// `s` holding `x`; `x` is a byte of buffer `b` at the invocation's arguments; only the upload
/// writes `b`.
#[verifier::opaque]
pub open spec fn site_ok(d: Deployment, r: Run, c: StagedSite) -> bool {
    &&& 0 <= c.u0 < r.invocations[c.k].units.len()
    &&& 0 <= c.j0 < r.invocations[c.k].units[c.u0].events.len()
    &&& 0 <= c.iu < r.trace.ops.len()
    &&& r.trace.ops[c.iu].step == c.k && r.trace.ops[c.iu].unit == c.u0 && r.trace.ops[c.iu].local
        == c.j0
    &&& r.trace.ops[c.iu].staged == Some(c.s)
    &&& !op_on_host(d, r.trace.ops[c.iu])
    &&& c.s.bytes.contains_key(c.x)
    &&& buffer_bytes(
        r.invocations[c.k].args,
        d.plans[r.invocations[c.k].plan as int].frame,
        c.b,
    ).contains(c.x)
    &&& only_upload_writes(d, r.invocations[c.k].plan, c.u0, c.j0, c.b)
}

/// The upload's place is in invocation `k`.
proof fn lemma_site_place(d: Deployment, r: Run, c: StagedSite)
    requires
        site_ok(d, r, c),
    ensures
        0 <= c.u0 < r.invocations[c.k].units.len(),
        0 <= c.j0 < r.invocations[c.k].units[c.u0].events.len(),
        c.s.bytes.contains_key(c.x),
{
    reveal(site_ok);
}

/// Memory `m` holds the staged byte at `x`.
pub open spec fn held(m: Mem, c: StagedSite) -> bool {
    m.bytes.contains_key(c.x) && m.bytes[c.x] == c.s.bytes[c.x]
}

/// The invocation's memory before position `j` of unit `u` (its exit after the last event).
pub open spec fn pos_mem(r: Run, k: int, u: int, j: int) -> Mem {
    if j < r.invocations[k].units[u].events.len() {
        r.invocations[k].units[u].events[j].m0
    } else {
        exit(r.invocations[k].units[u])
    }
}

/// Invocation `k` has the right shape (its units chain, each unit's events chain), and its
/// arguments fit its plan.
proof fn lemma_ctx_shape(d: Deployment, r: Run, k: int)
    requires
        staged_ctx(d, r, k),
    ensures
        invocation_shape_ok(d, r.invocations[k]),
        invocation_args_ok(d, r.invocations[k]),
{
    reveal(staged_ctx);
    assert(invocations_ok(d, r));
    assert(invocation_args_ok(d, r.invocations[k]));
}

/// The run-level facts `staged_ctx` holds, one lemma so each caller reveals nothing.
proof fn lemma_ctx_parts(d: Deployment, r: Run, k: int)
    requires
        staged_ctx(d, r, k),
    ensures
        0 <= k < r.invocations.len(),
        invocations_replay(d, r),
        submission_prefix_rules(d, r),
        invocations_complete(d, r, k),
        ops_event_ok(d, r),
        ops_int_pre(d, r),
{
    reveal(staged_ctx);
}

/// Event `(u, j)` of invocation `k` has a finished trace op.
proof fn lemma_has_op(d: Deployment, r: Run, k: int, u: int, j: int) -> (i: int)
    requires
        invocations_complete(d, r, k),
        0 <= k < r.invocations.len(),
        0 <= u < r.invocations[k].units.len(),
        0 <= j < r.invocations[k].units[u].events.len(),
    ensures
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step == k && r.trace.ops[i].unit == u && r.trace.ops[i].local == j,
        finished(r.trace.ops[i]),
{
    reveal(invocations_complete);
    assert(has_op(r, k, u, j));
    reveal(has_op);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j;
    assert(r.trace.ops[i].step <= k);
    i
}

/// The trace op running event `(u, j)` of invocation `k`: replayed by that invocation event,
/// finished, inside its contract event with its `int_pre` met.
proof fn lemma_position_op(d: Deployment, r: Run, k: int, u: int, j: int) -> (i: int)
    requires
        staged_ctx(d, r, k),
        0 <= u < r.invocations[k].units.len(),
        0 <= j < r.invocations[k].units[u].events.len(),
    ensures
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step == k && r.trace.ops[i].unit == u && r.trace.ops[i].local == j,
        r.trace.ops[i].plan == r.invocations[k].plan,
        op_replayed(r, i),
        finished(r.trace.ops[i]),
        event_ok(
            contract_of(d, r.invocations[k].plan, u).events[j],
            r.invocations[k].args,
            r.trace.ops[i].event,
        ),
        ints_hold(
            contract_of(d, r.invocations[k].plan, u).events[j].int_pre,
            r.trace.ops[i].event.m0,
            r.invocations[k].args,
        ),
{
    lemma_ctx_parts(d, r, k);
    let i = lemma_has_op(d, r, k, u, j);
    lemma_ops_name_events(d, r);
    assert(r.trace.ops[i].plan == r.invocations[k].plan);
    assert(op_replayed(r, i));
    assert(event_ok(
        contract_of(d, r.invocations[k].plan, u).events[j],
        r.invocations[k].args,
        r.trace.ops[i].event,
    ));
    reveal(ops_int_pre);
    assert(ints_hold(
        contract_of(d, r.invocations[k].plan, u).events[j].int_pre,
        r.trace.ops[i].event.m0,
        r.invocations[k].args,
    ));
    i
}

/// An event of invocation `k` other than the upload stores nothing of the table at its invocation
/// event.
proof fn lemma_event_misses(d: Deployment, r: Run, c: StagedSite, u: int, j: int)
    requires
        staged_ctx(d, r, c.k),
        site_ok(d, r, c),
        0 <= u < r.invocations[c.k].units.len(),
        0 <= j < r.invocations[c.k].units[u].events.len(),
        !(u == c.u0 && j == c.j0),
    ensures
        !r.invocations[c.k].units[u].events[j].stores.contains(c.x),
{
    lemma_ctx_shape(d, r, c.k);
    let i = lemma_position_op(d, r, c.k, u, j);
    let q = r.invocations[c.k].plan;
    let args = r.invocations[c.k].args;
    let ae = contract_of(d, q, u).events[j];
    let o = r.trace.ops[i];
    reveal(site_ok);
    assert(o.event.stores.subset_of(views_write_bytes(o.event.m0, args, ae.writes)));
    assert(r.invocations[c.k].units[u].events.len() == contract_of(d, q, u).events.len());
    assert(plan_event(d, q, u, j));
    reveal(only_upload_writes);
    assert(views_write_bytes(o.event.m0, args, ae.writes).disjoint(
        buffer_bytes(args, d.plans[q as int].frame, c.b),
    ));
}

/// The upload's invocation event ends with the staged byte.
proof fn lemma_upload_puts(d: Deployment, r: Run, c: StagedSite)
    requires
        staged_ctx(d, r, c.k),
        site_ok(d, r, c),
    ensures
        held(r.invocations[c.k].units[c.u0].events[c.j0].m1, c),
{
    reveal(site_ok);
    let i = lemma_position_op(d, r, c.k, c.u0, c.j0);
    assert(submission_prefix_rules(d, r)) by {
        reveal(staged_ctx);
    }
    lemma_ops_name_events(d, r);
    if i != c.iu {
        assert(r.trace.ops[i].step == r.trace.ops[c.iu].step && r.trace.ops[i].unit
            == r.trace.ops[c.iu].unit && r.trace.ops[i].local == r.trace.ops[c.iu].local);
    }
    assert(i == c.iu);
    let o = r.trace.ops[i];
    assert(staged_ok(o)) by {
        reveal(staged_ctx);
        reveal(staged_ops_ok);
        assert(!op_on_host(d, r.trace.ops[i]) && finished(r.trace.ops[i]));
    }
    reveal(staged_ok);
    assert(o.event.stores.contains(c.x));
}

/// One event that misses the table carries the staged byte from its position to the next.
proof fn lemma_step(d: Deployment, r: Run, c: StagedSite, u: int, j: int)
    requires
        staged_ctx(d, r, c.k),
        site_ok(d, r, c),
        0 <= u < r.invocations[c.k].units.len(),
        0 <= j < r.invocations[c.k].units[u].events.len(),
        !(u == c.u0 && j == c.j0),
        held(pos_mem(r, c.k, u, j), c),
    ensures
        held(pos_mem(r, c.k, u, j + 1), c),
{
    lemma_ctx_shape(d, r, c.k);
    lemma_event_misses(d, r, c, u, j);
    let i = lemma_position_op(d, r, c.k, u, j);
    let ev = r.invocations[c.k].units[u];
    assert(event_chain_ok(ev));
    if j + 1 < ev.events.len() {
        assert(ev.events[j].m1 == ev.events[j + 1].m0);
    }
}

/// Inside unit `u`, from position `j1` to `j2`, no event being the upload: the staged byte is kept.
proof fn lemma_walk_unit(d: Deployment, r: Run, c: StagedSite, u: int, j1: int, j2: int)
    requires
        staged_ctx(d, r, c.k),
        site_ok(d, r, c),
        0 <= u < r.invocations[c.k].units.len(),
        0 <= j1 <= j2 <= r.invocations[c.k].units[u].events.len(),
        u == c.u0 ==> c.j0 < j1,
        held(pos_mem(r, c.k, u, j1), c),
    ensures
        held(pos_mem(r, c.k, u, j2), c),
    decreases j2 - j1,
{
    if j1 < j2 {
        lemma_step(d, r, c, u, j1);
        lemma_walk_unit(d, r, c, u, j1 + 1, j2);
    }
}

/// Right after the upload, the staged byte is there.
proof fn lemma_after_upload(d: Deployment, r: Run, c: StagedSite)
    requires
        staged_ctx(d, r, c.k),
        site_ok(d, r, c),
    ensures
        held(pos_mem(r, c.k, c.u0, c.j0 + 1), c),
{
    lemma_ctx_shape(d, r, c.k);
    lemma_site_place(d, r, c);
    lemma_upload_puts(d, r, c);
    let ev = r.invocations[c.k].units[c.u0];
    assert(event_chain_ok(ev));
    if c.j0 + 1 < ev.events.len() {
        assert(ev.events[c.j0].m1 == ev.events[c.j0 + 1].m0);
    }
}

/// At the entry of every unit after the upload's, the staged byte is there.
proof fn lemma_walk_units(d: Deployment, r: Run, c: StagedSite, u: int)
    requires
        staged_ctx(d, r, c.k),
        site_ok(d, r, c),
        c.u0 < u < r.invocations[c.k].units.len(),
    ensures
        held(pos_mem(r, c.k, u, 0), c),
    decreases u,
{
    lemma_ctx_shape(d, r, c.k);
    lemma_site_place(d, r, c);
    let st = r.invocations[c.k];
    let p = u - 1;
    if p == c.u0 {
        lemma_after_upload(d, r, c);
        lemma_walk_unit(d, r, c, p, c.j0 + 1, st.units[p].events.len() as int);
    } else {
        lemma_walk_units(d, r, c, p);
        lemma_walk_unit(d, r, c, p, 0, st.units[p].events.len() as int);
    }
    assert(exit(st.units[p]) == entry(st.units[u]));
    assert(event_chain_ok(st.units[u]));
}

/// **The staged bytes at a later position.** At every position `(u, j)` of invocation `k` after the
/// upload's `(u0, j0)` in submission order, the invocation's memory holds the staged byte at `x`.
pub proof fn lemma_staged_at(d: Deployment, r: Run, c: StagedSite, u: int, j: int)
    requires
        staged_ctx(d, r, c.k),
        site_ok(d, r, c),
        0 <= u < r.invocations[c.k].units.len(),
        0 <= j < r.invocations[c.k].units[u].events.len(),
        c.u0 < u || (u == c.u0 && c.j0 < j),
    ensures
        held(r.invocations[c.k].units[u].events[j].m0, c),
{
    lemma_site_place(d, r, c);
    if u == c.u0 {
        lemma_after_upload(d, r, c);
        lemma_walk_unit(d, r, c, u, c.j0 + 1, j);
    } else {
        lemma_walk_units(d, r, c, u);
        lemma_walk_unit(d, r, c, u, 0, j);
    }
}

/// Site `c` with byte `y` in place of its own.
pub open spec fn site_at(c: StagedSite, y: Addr) -> StagedSite {
    StagedSite { k: c.k, iu: c.iu, u0: c.u0, j0: c.j0, b: c.b, x: y, s: c.s }
}

/// **The staged value of a word at a later position**: at position `p = (u, j)` of invocation `k`
/// after the upload, a word all of whose bytes the upload staged into the table reads what it reads
/// in the staged bytes.
pub proof fn lemma_staged_word(
    d: Deployment,
    r: Run,
    c: StagedSite,
    p: (int, int),
    pt: Point,
    w: Word,
)
    requires
        staged_ctx(d, r, c.k),
        0 <= p.0 < r.invocations[c.k].units.len(),
        0 <= p.1 < r.invocations[c.k].units[p.0].events.len(),
        c.u0 < p.0 || (p.0 == c.u0 && c.j0 < p.1),
        forall|y: Addr| #[trigger]
            word_bytes(r.invocations[c.k].args, pt, w).contains(y) ==> site_ok(d, r, site_at(c, y)),
    ensures
        word_value(r.invocations[c.k].units[p.0].events[p.1].m0, r.invocations[c.k].args, pt, w)
            == word_value(c.s, r.invocations[c.k].args, pt, w),
{
    let (m, args) = (r.invocations[c.k].units[p.0].events[p.1].m0, r.invocations[c.k].args);
    let bs = word_bytes(args, pt, w);
    assert forall|y: Addr| #[trigger] bs.contains(y) implies (m.bytes.contains_key(y)
        <==> c.s.bytes.contains_key(y)) && (m.bytes.contains_key(y) ==> m.bytes[y]
        == c.s.bytes[y]) by {
        lemma_site_place(d, r, site_at(c, y));
        lemma_staged_at(d, r, site_at(c, y), p.0, p.1);
    }
    assert(agree_on(m, c.s, bs));
    super::serialization::serial::lemma_word_agree(m, c.s, args, pt, w, bs);
}

} // verus!
