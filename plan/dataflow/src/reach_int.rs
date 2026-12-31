//! **Rule::ReachingDefs, integer half** (`reaching_defs_int_ok`): the sources of the facts
//! (`reach_sound::check_reaching_src`) with the conflict check
//! (`conflicts_ordered::check_conflicts`) and forward happens-before gives every event's int_pre at
//! its entry memory and every integer exit fact at the record's exit, in every serialized record.
//! The proof inducts over the record's events in submission order: an event's fact comes from its
//! source (an entry fact at the step's entry, or an earlier event's int_post at that event's exit)
//! and is carried to the consumer's entry by the core's `lemma_frame`, since each event in between
//! writes nothing the fact reads: it happens before the consumer (the no-writer clause of
//! `int_facts_sourced`) or is unordered with it (`unordered_spare_index_words`). The check reads
//! nothing at run time: `plans_have_contracts` comes from InputBounds.
use coral_plan_ir::bounds::*;
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Happens-before points forward
/// `(u1, j1)` comes before `(u2, j2)` in submission order.
spec fn lex_lt(u1: int, j1: int, u2: int, j2: int) -> bool {
    u1 < u2 || (u1 == u2 && j1 < j2)
}

/// Happens-before inside a plan points forward in submission order.
spec fn plans_fwd(d: Deployment) -> bool {
    forall|q: nat, u2: int, j2: int, u: int, j: int|
        q < d.plans.len() && plan_event(d, q, u2, j2) && plan_event(d, q, u, j)
            && #[trigger] plan_hb(d, q, u2, j2, u, j) ==> lex_lt(u2, j2, u, j)
}

/// The core's `plans_forward` (predecessors point backward, sync edges point forward) gives
/// `plans_fwd`.
proof fn lemma_plans_fwd(d: Deployment)
    requires
        plans_forward(d),
        plans_have_contracts(d),
    ensures
        plans_fwd(d),
{
    assert forall|q: nat, u2: int, j2: int, u: int, j: int|
        q < d.plans.len() && plan_event(d, q, u2, j2) && plan_event(d, q, u, j)
            && #[trigger] plan_hb(d, q, u2, j2, u, j) implies lex_lt(u2, j2, u, j) by {
        if u2 == u && contract_of(d, q, u).events[j].preds.contains(EventId(j2 as nat)) {
            let c = d.plans[q as int].units[u].contract;
            assert(d.contracts.contains_key(c));
            let ps = contract_of(d, q, u).events[j].preds;
            let p = choose|p: int| 0 <= p < ps.len() && ps[p] == EventId(j2 as nat);
            assert(d.contracts[c].events[j].preds[p].0 < j);
        } else {
            assert(d.plans[q as int].sync.contains((u2 as nat, u as nat)));
        }
    }
}

// ----------------------------------------------- Unordered events spare each other's int_pre facts
/// An event writes nothing an unordered event's int_pre facts read (`unordered_spare_index_words`,
/// fact by fact).
spec fn c2a_pre(d: Deployment) -> bool {
    forall|q: nat, args: Args, u1: int, j1: int, u2: int, j2: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u1, j1) && plan_event(
            d,
            q,
            u2,
            j2,
        ) && !(u1 == u2 && j1 == j2) && !plan_hb(d, q, u1, j1, u2, j2) && !plan_hb(
            d,
            q,
            u2,
            j2,
            u1,
            j1,
        ) && 0 <= f < contract_of(d, q, u2).events[j2].int_pre.len()
            ==> #[trigger] writes_disjoint_from_fact(
            contract_of(d, q, u1).events[j1],
            args,
            contract_of(d, q, u2).events[j2].int_pre[f],
        )
}

/// `unordered_spare_index_words` gives this: an int_pre fact's footprint is part of the event's
/// tables.
proof fn lemma_c2a_pre(d: Deployment)
    requires
        unordered_spare_index_words(d),
    ensures
        c2a_pre(d),
{
    assert forall|q: nat, args: Args, u1: int, j1: int, u2: int, j2: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u1, j1) && plan_event(
            d,
            q,
            u2,
            j2,
        ) && !(u1 == u2 && j1 == j2) && !plan_hb(d, q, u1, j1, u2, j2) && !plan_hb(
            d,
            q,
            u2,
            j2,
            u1,
            j1,
        ) && 0 <= f < contract_of(
            d,
            q,
            u2,
        ).events[j2].int_pre.len() implies #[trigger] writes_disjoint_from_fact(
        contract_of(d, q, u1).events[j1],
        args,
        contract_of(d, q, u2).events[j2].int_pre[f],
    ) by {
        let e1 = contract_of(d, q, u1).events[j1];
        let e2 = contract_of(d, q, u2).events[j2];
        assert forall|m1: Mem, m2: Mem| #[trigger]
            ints_hold(e1.int_pre, m1, args) implies views_write_bytes(m1, args, e1.writes).disjoint(
            #[trigger] footprint(m2, args, e2.int_pre[f]),
        ) by {
            assert(plan_unordered(d, q, u1, j1, u2, j2));
            assert(spares_index_words_of(d, q, args, u1, j1, u2, j2, m1, m2));
            assert forall|x: Addr|
                footprint(m2, args, e2.int_pre[f]).contains(x) implies pre_tables(
                m2,
                args,
                e2,
            ).contains(x) by {
                assert(asserts_footprint(m2, args, e2.int_pre).contains(x));
            }
        }
    }
}

// ---------------------------------------------------------------- Record positions
spec fn rec_valid(st: PlanInvocation, u: int, j: int) -> bool {
    0 <= u < st.units.len() && 0 <= j < st.units[u].events.len()
}

spec fn memory_before_event(st: PlanInvocation, u: int, j: int) -> Mem {
    st.units[u].events[j].m0
}

spec fn memory_after_event(st: PlanInvocation, u: int, j: int) -> Mem {
    st.units[u].events[j].m1
}

spec fn previous_event_unit(u: int, j: int) -> int {
    if j > 0 {
        u
    } else {
        u - 1
    }
}

spec fn previous_event_index(st: PlanInvocation, u: int, j: int) -> int {
    if j > 0 {
        j - 1
    } else {
        st.units[u - 1].events.len() - 1
    }
}

/// The event's int_pre held at its entry.
spec fn pre_ok(d: Deployment, st: PlanInvocation, u: int, j: int) -> bool {
    ints_hold(contract_of(d, st.plan, u).events[j].int_pre, memory_before_event(st, u, j), st.args)
}

/// The event ran under its int_pre and writes nothing `a` reads.
spec fn quiet(d: Deployment, st: PlanInvocation, a: MemAssert, u: int, j: int) -> bool {
    pre_ok(d, st, u, j) && writes_disjoint_from_fact(
        contract_of(d, st.plan, u).events[j],
        st.args,
        a,
    )
}

spec fn serial_ok(d: Deployment, st: PlanInvocation) -> bool {
    invocation_shape_ok(d, st) && invocation_args_ok(d, st) && events_physical_ok(d, st)
}

/// The event before `(u, j)` exists, and its exit memory is `(u, j)`'s entry memory.
proof fn lemma_prev(d: Deployment, st: PlanInvocation, u: int, j: int)
    requires
        serial_ok(d, st),
        rec_valid(st, u, j),
        u > 0 || j > 0,
    ensures
        rec_valid(st, previous_event_unit(u, j), previous_event_index(st, u, j)),
        lex_lt(previous_event_unit(u, j), previous_event_index(st, u, j), u, j),
        memory_after_event(st, previous_event_unit(u, j), previous_event_index(st, u, j))
            == memory_before_event(st, u, j),
        forall|u2: int, j2: int|
            lex_lt(u2, j2, u, j) && rec_valid(st, u2, j2) ==> !lex_lt(
                previous_event_unit(u, j),
                previous_event_index(st, u, j),
                u2,
                j2,
            ),
{
    assert(event_chain_ok(st.units[u]));
    if j > 0 {
        assert(st.units[u].events[j - 1].m1 == st.units[u].events[j].m0);
    } else {
        assert(event_chain_ok(st.units[u - 1]));
        assert(exit(st.units[u - 1]) == entry(st.units[u]));
    }
}

/// An event that ran under its int_pre and writes nothing `a` reads keeps `a` from its entry to its
/// exit.
proof fn lemma_across(d: Deployment, st: PlanInvocation, a: MemAssert, u: int, j: int)
    requires
        serial_ok(d, st),
        rec_valid(st, u, j),
        quiet(d, st, a, u, j),
        int_fact_holds(memory_before_event(st, u, j), st.args, a),
    ensures
        int_fact_holds(memory_after_event(st, u, j), st.args, a),
{
    let e = st.units[u].events[j];
    let ce = contract_of(d, st.plan, u).events[j];
    assert(event_ok(ce, st.args, e));
    let fp = footprint(e.m0, st.args, a);
    assert(views_write_bytes(e.m0, st.args, ce.writes).disjoint(footprint(e.m0, st.args, a)));
    assert(agree_on(e.m0, e.m1, fp)) by {
        assert forall|x: Addr| #[trigger] fp.contains(x) implies (e.m0.bytes.contains_key(x)
            <==> e.m1.bytes.contains_key(x)) && (e.m0.bytes.contains_key(x) ==> e.m0.bytes[x]
            == e.m1.bytes[x]) by {
            assert(!e.stores.contains(x));
            assert(e.stores.complement().contains(x));
        }
    }
    lemma_frame(no_codecs(), e.m0, e.m1, st.args, IMap::empty(), a, IMap::empty());
}

/// **Carry**: `a` holds at the entry of `(su, sj)` and every event from there up to (not including)
/// `(cu, cj)` is quiet, so `a` holds at `(cu, cj)`'s entry.
proof fn lemma_carry(
    d: Deployment,
    st: PlanInvocation,
    a: MemAssert,
    su: int,
    sj: int,
    cu: int,
    cj: int,
)
    requires
        serial_ok(d, st),
        rec_valid(st, su, sj),
        rec_valid(st, cu, cj),
        !lex_lt(cu, cj, su, sj),
        int_fact_holds(memory_before_event(st, su, sj), st.args, a),
        forall|u: int, j: int|
            rec_valid(st, u, j) && !lex_lt(u, j, su, sj) && lex_lt(u, j, cu, cj)
                ==> #[trigger] quiet(d, st, a, u, j),
    ensures
        int_fact_holds(memory_before_event(st, cu, cj), st.args, a),
    decreases cu, cj,
{
    if !(cu == su && cj == sj) {
        lemma_prev(d, st, cu, cj);
        let (pu, pj) = (previous_event_unit(cu, cj), previous_event_index(st, cu, cj));
        lemma_carry(d, st, a, su, sj, pu, pj);
        lemma_across(d, st, a, pu, pj);
    }
}

/// Event `(u, j)` of the record is event `(u, j)` of its plan.
proof fn lemma_plan_event(d: Deployment, st: PlanInvocation, u: int, j: int)
    requires
        serial_ok(d, st),
        rec_valid(st, u, j),
    ensures
        plan_event(d, st.plan, u, j),
{
    assert(st.units[u].events.len() == contract_of(d, st.plan, u).events.len());
}

/// Event `w3`, which comes before the consumer `(u, j)` in submission order, writes nothing that
/// the consumer's fact `f` reads: either it happens before the consumer and may run after the
/// fact's source (`int_facts_sourced`), or the two are unordered (`unordered_spare_index_words`).
proof fn lemma_between_quiet(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    j: int,
    f: int,
    s: IntFactSource,
    w3: (int, int),
)
    requires
        serial_ok(d, st),
        plans_fwd(d),
        c2a_pre(d),
        rec_valid(st, u, j),
        rec_valid(st, w3.0, w3.1),
        0 <= f < contract_of(d, st.plan, u).events[j].int_pre.len(),
        no_writer_between(
            d,
            st.plan,
            st.args,
            u,
            j,
            contract_of(d, st.plan, u).events[j].int_pre[f],
            s,
        ),
        lex_lt(w3.0, w3.1, u, j),
        plan_hb(d, st.plan, w3.0, w3.1, u, j) ==> may_run_between(d, st.plan, w3.0, w3.1, u, j, s),
    ensures
        writes_disjoint_from_fact(
            contract_of(d, st.plan, w3.0).events[w3.1],
            st.args,
            contract_of(d, st.plan, u).events[j].int_pre[f],
        ),
{
    let (u3, j3) = w3;
    lemma_plan_event(d, st, u, j);
    lemma_plan_event(d, st, u3, j3);
    let q = st.plan;
    if plan_hb(d, q, u3, j3, u, j) {
        assert(may_run_between(d, q, u3, j3, u, j, s));
    } else {
        if plan_hb(d, q, u, j, u3, j3) {
            assert(lex_lt(u, j, u3, j3));
        }
        assert(writes_disjoint_from_fact(
            contract_of(d, q, u3).events[j3],
            st.args,
            contract_of(d, q, u).events[j].int_pre[f],
        ));
    }
}

/// One int_pre fact of event `(u, j)` holds at its entry, given every earlier event's int_pre.
proof fn lemma_fact_at(d: Deployment, st: PlanInvocation, u: int, j: int, f: int)
    requires
        serial_ok(d, st),
        plans_fwd(d),
        c2a_pre(d),
        int_facts_sourced(d),
        int_entry_holds(d, st),
        rec_valid(st, u, j),
        0 <= f < contract_of(d, st.plan, u).events[j].int_pre.len(),
        forall|u2: int, j2: int|
            rec_valid(st, u2, j2) && lex_lt(u2, j2, u, j) ==> #[trigger] pre_ok(d, st, u2, j2),
    ensures
        int_fact_holds(
            memory_before_event(st, u, j),
            st.args,
            contract_of(d, st.plan, u).events[j].int_pre[f],
        ),
        !(contract_of(d, st.plan, u).events[j].int_pre[f] is Stores),
{
    let q = st.plan;
    let a = contract_of(d, q, u).events[j].int_pre[f];
    lemma_plan_event(d, st, u, j);
    assert(int_fact_sourced(d, q, st.args, u, j, f));
    let s = choose|s: IntFactSource| #[trigger]
        int_fact_source_valid(d, q, u, j, a, s) && no_writer_between(d, q, st.args, u, j, a, s);
    match s {
        IntFactSource::Args => {
            reveal(args_fact);
            assert(args_ok(d, q, st.args));
            assert(holds(
                no_codecs(),
                memory_before_event(st, u, j),
                st.args,
                IMap::empty(),
                a,
                IMap::empty(),
            ));
        },
        IntFactSource::Entry(x) => {
            assert(int_fact_holds(
                invocation_entry(st),
                st.args,
                d.plans[q as int].entry[x as int],
            ));
            assert(rec_valid(st, 0, 0)) by {
                assert(event_chain_ok(st.units[0]));
            }
            assert forall|u3: int, j3: int|
                rec_valid(st, u3, j3) && !lex_lt(u3, j3, 0, 0) && lex_lt(
                    u3,
                    j3,
                    u,
                    j,
                ) implies #[trigger] quiet(d, st, a, u3, j3) by {
                assert(pre_ok(d, st, u3, j3));
                lemma_between_quiet(d, st, u, j, f, s, (u3, j3));
            }
            lemma_carry(d, st, a, 0, 0, u, j);
        },
        IntFactSource::Post(u2, j2, g) => {
            let (su, sj) = (u2 as int, j2 as int);
            assert(st.units.len() == d.plans[q as int].units.len());
            assert(rec_valid(st, su, sj)) by {
                assert(st.units[su].events.len() == contract_of(d, q, su).events.len());
            }
            assert(lex_lt(su, sj, u, j));
            assert(pre_ok(d, st, su, sj));
            assert(event_ok(contract_of(d, q, su).events[sj], st.args, st.units[su].events[sj]));
            assert(int_fact_holds(memory_after_event(st, su, sj), st.args, a));
            // The event after the source: its entry memory is the source's exit memory.
            let nu = if sj + 1 < st.units[su].events.len() {
                su
            } else {
                su + 1
            };
            let nj = if sj + 1 < st.units[su].events.len() {
                sj + 1
            } else {
                0
            };
            assert(rec_valid(st, nu, nj)) by {
                if nu == su + 1 {
                    assert(nu <= u);
                    assert(event_chain_ok(st.units[nu]));
                }
            }
            lemma_prev(d, st, nu, nj);
            assert(previous_event_unit(nu, nj) == su && previous_event_index(st, nu, nj) == sj);
            assert(!lex_lt(u, j, nu, nj));
            assert forall|u3: int, j3: int|
                rec_valid(st, u3, j3) && !lex_lt(u3, j3, nu, nj) && lex_lt(
                    u3,
                    j3,
                    u,
                    j,
                ) implies #[trigger] quiet(d, st, a, u3, j3) by {
                assert(pre_ok(d, st, u3, j3));
                if plan_hb(d, q, u3, j3, u, j) {
                    lemma_plan_event(d, st, u3, j3);
                    if plan_hb(d, q, u3, j3, su, sj) {
                        assert(lex_lt(u3, j3, su, sj));
                    }
                    assert(may_run_between(d, q, u3, j3, u, j, s));
                }
                lemma_between_quiet(d, st, u, j, f, s, (u3, j3));
            }
            lemma_carry(d, st, a, nu, nj, u, j);
        },
    }
}

/// **Every event's int_pre held**, by induction in submission order.
proof fn lemma_pre(d: Deployment, st: PlanInvocation, u: int, j: int)
    requires
        serial_ok(d, st),
        plans_fwd(d),
        c2a_pre(d),
        int_facts_sourced(d),
        int_entry_holds(d, st),
        rec_valid(st, u, j),
    ensures
        pre_ok(d, st, u, j),
    decreases u, j,
{
    assert forall|u2: int, j2: int|
        rec_valid(st, u2, j2) && lex_lt(u2, j2, u, j) implies #[trigger] pre_ok(d, st, u2, j2) by {
        lemma_pre(d, st, u2, j2);
    }
    let pre = contract_of(d, st.plan, u).events[j].int_pre;
    assert forall|k: int| 0 <= k < pre.len() implies !(pre[k] is Stores) && holds(
        no_codecs(),
        memory_before_event(st, u, j),
        st.args,
        IMap::empty(),
        #[trigger] pre[k],
        IMap::empty(),
    ) by {
        lemma_fact_at(d, st, u, j, k);
    }
}

/// The record's last unit.
spec fn last_event_unit(st: PlanInvocation) -> int {
    st.units.len() - 1
}

spec fn last_event_index(st: PlanInvocation) -> int {
    st.units[last_event_unit(st)].events.len() - 1
}

/// One non-Stores exit fact holds at the step's exit, from an entry source.
proof fn lemma_exit_entry(d: Deployment, st: PlanInvocation, x: int, s: IntFactSource)
    requires
        serial_ok(d, st),
        plans_fwd(d),
        c2a_pre(d),
        int_facts_sourced(d),
        int_entry_holds(d, st),
        0 <= x < d.plans[st.plan as int].exit.len(),
        !(d.plans[st.plan as int].exit[x] is Stores),
        exit_fact_source_valid(d, st.plan, d.plans[st.plan as int].exit[x], s),
        no_writer_after(d, st.plan, st.args, d.plans[st.plan as int].exit[x], s),
        s is Entry,
    ensures
        int_fact_holds(invocation_exit(st), st.args, d.plans[st.plan as int].exit[x]),
{
    let q = st.plan;
    let a = d.plans[q as int].exit[x];
    let (lu, lj) = (last_event_unit(st), last_event_index(st));
    assert(event_chain_ok(st.units[lu]));
    assert(rec_valid(st, lu, lj));
    assert(invocation_exit(st) == memory_after_event(st, lu, lj));
    let e = s->Entry_0;
    assert(int_fact_holds(invocation_entry(st), st.args, d.plans[q as int].entry[e as int]));
    assert(event_chain_ok(st.units[0]));
    assert forall|u3: int, j3: int|
        rec_valid(st, u3, j3) && !lex_lt(u3, j3, 0, 0) && !lex_lt(
            lu,
            lj,
            u3,
            j3,
        ) implies #[trigger] quiet(d, st, a, u3, j3) by {
        lemma_pre(d, st, u3, j3);
        lemma_plan_event(d, st, u3, j3);
    }
    assert(!lex_lt(lu, lj, 0, 0));
    lemma_carry(d, st, a, 0, 0, lu, lj);
    lemma_across(d, st, a, lu, lj);
}

/// One non-Stores exit fact holds at the step's exit, from a post source.
proof fn lemma_exit_post(d: Deployment, st: PlanInvocation, x: int, s: IntFactSource)
    requires
        serial_ok(d, st),
        plans_fwd(d),
        c2a_pre(d),
        int_facts_sourced(d),
        int_entry_holds(d, st),
        0 <= x < d.plans[st.plan as int].exit.len(),
        !(d.plans[st.plan as int].exit[x] is Stores),
        exit_fact_source_valid(d, st.plan, d.plans[st.plan as int].exit[x], s),
        no_writer_after(d, st.plan, st.args, d.plans[st.plan as int].exit[x], s),
        s is Post,
    ensures
        int_fact_holds(invocation_exit(st), st.args, d.plans[st.plan as int].exit[x]),
{
    let q = st.plan;
    let a = d.plans[q as int].exit[x];
    let (lu, lj) = (last_event_unit(st), last_event_index(st));
    assert(event_chain_ok(st.units[lu]));
    assert(rec_valid(st, lu, lj));
    assert(invocation_exit(st) == memory_after_event(st, lu, lj));
    let (u2, j2) = (s->Post_0, s->Post_1);
    let (su, sj) = (u2 as int, j2 as int);
    assert(st.units.len() == d.plans[q as int].units.len());
    assert(rec_valid(st, su, sj)) by {
        assert(st.units[su].events.len() == contract_of(d, q, su).events.len());
    }
    lemma_pre(d, st, su, sj);
    assert(event_ok(contract_of(d, q, su).events[sj], st.args, st.units[su].events[sj]));
    assert(int_fact_holds(memory_after_event(st, su, sj), st.args, a));
    if !(su == lu && sj == lj) {
        let nu = if sj + 1 < st.units[su].events.len() {
            su
        } else {
            su + 1
        };
        let nj = if sj + 1 < st.units[su].events.len() {
            sj + 1
        } else {
            0
        };
        assert(rec_valid(st, nu, nj)) by {
            if nu == su + 1 {
                assert(event_chain_ok(st.units[nu]));
            }
        }
        lemma_prev(d, st, nu, nj);
        assert(previous_event_unit(nu, nj) == su && previous_event_index(st, nu, nj) == sj);
        assert forall|u3: int, j3: int|
            rec_valid(st, u3, j3) && !lex_lt(u3, j3, nu, nj) && !lex_lt(
                lu,
                lj,
                u3,
                j3,
            ) implies #[trigger] quiet(d, st, a, u3, j3) by {
            lemma_pre(d, st, u3, j3);
            lemma_plan_event(d, st, u3, j3);
            lemma_plan_event(d, st, su, sj);
            if plan_hb(d, q, u3, j3, su, sj) {
                assert(lex_lt(u3, j3, su, sj));
            }
        }
        assert(!lex_lt(lu, lj, nu, nj));
        lemma_carry(d, st, a, nu, nj, lu, lj);
        lemma_across(d, st, a, lu, lj);
    }
}

/// One non-Stores exit fact holds at the step's exit.
proof fn lemma_exit_fact(d: Deployment, st: PlanInvocation, x: int)
    requires
        serial_ok(d, st),
        plans_fwd(d),
        c2a_pre(d),
        int_facts_sourced(d),
        int_entry_holds(d, st),
        0 <= x < d.plans[st.plan as int].exit.len(),
        !(d.plans[st.plan as int].exit[x] is Stores),
    ensures
        int_fact_holds(invocation_exit(st), st.args, d.plans[st.plan as int].exit[x]),
{
    let q = st.plan;
    let a = d.plans[q as int].exit[x];
    assert(exit_fact_sourced(d, q, st.args, x));
    let s = choose|s: IntFactSource| #[trigger]
        exit_fact_source_valid(d, q, a, s) && no_writer_after(d, q, st.args, a, s);
    if s is Entry {
        lemma_exit_entry(d, st, x, s);
    } else {
        lemma_exit_post(d, st, x, s);
    }
}

/// **`int_facts_sourced`, with `unordered_spare_index_words` and forward happens-before, gives the
/// integer half of `reaching_defs_ok`.** Stated on the core's definitions alone, so a witness can
/// call it.
pub proof fn lemma_src_gives_int(d: Deployment)
    requires
        plans_forward(d),
        plans_have_contracts(d),
        unordered_spare_index_words(d),
        int_facts_sourced(d),
    ensures
        reaching_defs_int_ok(d),
{
    lemma_plans_fwd(d);
    lemma_c2a_pre(d);
    assert forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(d, st)
            && events_physical_ok(d, st) implies events_int_pre(d, st) && int_exit_holds(d, st) by {
        assert forall|u: int, j: int|
            0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
        ) by {
            lemma_pre(d, st, u, j);
        }
        let plan = d.plans[st.plan as int];
        assert forall|x: int|
            0 <= x < plan.exit.len() && !((
            #[trigger] plan.exit[x]) is Stores) implies int_fact_holds(
            invocation_exit(st),
            st.args,
            plan.exit[x],
        ) by {
            lemma_exit_fact(d, st, x);
        }
    }
}

// ---------------------------------------------------------------- The check
/// Every unit of every plan names a listed contract, so the core's plans have their contracts.
proof fn lemma_have_contracts(d: DeploymentData)
    requires
        forall|q: int, u: int|
            0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> (
            #[trigger] d.plans@[q].units@[u]).contract.0 < d.contracts@.len(),
    ensures
        plans_have_contracts(d.den()),
{
    reveal(PlanData::den);
    let g = d.den();
    assert forall|q: int, u: int|
        0 <= q < g.plans.len() && 0 <= u < g.plans[q].units.len() implies g.contracts.contains_key(
        #[trigger] g.plans[q].units[u].contract,
    ) by {
        let p = d.plans@[q];
        assert(g.plans[q] == p.den());
        assert(g.plans[q].units[u] == p.units@[u].den());
        assert(p.units@[u].contract.0 < d.contracts@.len());
    }
}

/// **Rule::ReachingDefs, integers.** Nothing to read at run time: the contract indices are
/// `InputBounds`', and the integer half itself is `lemma_src_gives_int`.
pub fn check_reaching_int(d: &DeploymentData, _steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        plans_forward(d.den()),
        int_facts_sourced(d.den()),
        unordered_spare_index_words(d.den()),
    ensures
        r is Ok ==> reaching_defs_int_ok(d.den()),
{
    proof {
        assert forall|q: int, u: int|
            0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() implies (
        #[trigger] d.plans@[q].units@[u]).contract.0 < d.contracts@.len() by {
            lemma_bounds_unit(*d, q, u);
        }
        lemma_have_contracts(*d);
        lemma_src_gives_int(d.den());
    }
    Ok(())
}

} // verus!
