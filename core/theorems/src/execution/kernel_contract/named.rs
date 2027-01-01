//! What `crate::execution::miss` says of one call, and how a valuation that names its misses gives
//! back one that names none: each lost or missed value has its item (`lemma_lost_item`,
//! `lemma_missed_item`); the two sets together are the taint (`lemma_sets_are_mains`); the
//! exceptions that a word rests on are an input-closed set's (`lemma_rests_closed`); and the claim
//! without named misses follows by forgetting every value that was computed from a miss
//! (`lemma_unnamed_claim`).
#[cfg(verus_keep_ghost)]
use super::unit_step_proof::{
    facts::*,
    unit_step::{lemma_item_and_body_index_unique, lemma_out_item, lemma_out_stable},
};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::{kept, lemma_holds_mono};
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::named_holds::*;
use vstd::prelude::*;

verus! {

/// What the lemmas about one call ask of it: `lemma_unit_step`'s premises without the valuation.
#[verifier::opaque]
pub open spec fn ran_ok(w: EvaluationContext, x: RanUnit) -> bool {
    &&& event_chain_ok(x.ev)
    &&& binding_ok(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev))
    &&& words_stable(x.k, x.u.binding, x.ev)
    &&& meets_frame(x.k, w.codecs, x.ev)
    &&& all_int_pre(x.k, x.ev)
}

/// A valuation that grows keeps what a call stored.
pub proof fn lemma_stored_stays(cx: CodecEnv, x: RanUnit, env: Env, env2: Env)
    requires
        stored_as(cx, x, env),
        kept(env, env2),
    ensures
        stored_as(cx, x, env2),
{
    let (m, args) = (exit(x.ev), x.ev.args);
    assert forall|o: int| 0 <= o < x.k.outputs.len() implies holds(
        cx,
        m,
        args,
        x.names,
        MemAssert::Stores { view: #[trigger] x.k.outputs[o].view, target: x.u.binding.outputs[o] },
        env2,
    ) by {
        lemma_holds_mono(
            cx,
            m,
            args,
            x.names,
            MemAssert::Stores { view: x.k.outputs[o].view, target: x.u.binding.outputs[o] },
            env,
            env2,
        );
    }
}

/// A valuation that grows keeps what a call was given.
pub proof fn lemma_given_stays(cx: CodecEnv, x: RanUnit, env: Env, env2: Env)
    requires
        given_as(cx, x, env),
        kept(env, env2),
    ensures
        given_as(cx, x, env2),
{
    let (m, args, names, k, b) = (entry(x.ev), x.ev.args, x.names, x.k, x.u.binding);
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, names, b.inputs[p], i, j) {
        Some(id) => env2.contains_key(id),
        None => false,
    } by {
        let id = member_id(m, args, names, b.inputs[p], i, j).unwrap();
        assert(env.contains_key(id));
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_stored(
        cx,
        m,
        args,
        names,
        #[trigger] k.inputs[p],
        b.inputs[p],
        env2,
    ) by {
        lemma_port_stays(cx, x, p, env, env2);
    }
}

/// One port of it.
pub proof fn lemma_port_stays(cx: CodecEnv, x: RanUnit, q: int, env: Env, env2: Env)
    requires
        port_stored(cx, entry(x.ev), x.ev.args, x.names, x.k.inputs[q], x.u.binding.inputs[q], env),
        kept(env, env2),
    ensures
        port_stored(
            cx,
            entry(x.ev),
            x.ev.args,
            x.names,
            x.k.inputs[q],
            x.u.binding.inputs[q],
            env2,
        ),
{
    let (m, args, names, p, t) = (
        entry(x.ev),
        x.ev.args,
        x.names,
        x.k.inputs[q],
        x.u.binding.inputs[q],
    );
    if p.zero.len() == 0 {
        lemma_holds_mono(
            cx,
            m,
            args,
            names,
            MemAssert::Stores { view: p.view, target: t },
            env,
            env2,
        );
    } else {
        assert forall|pt: Point| #[trigger]
            in_box(args, pt, p.view.rank, p.view.bounds) implies guards_defined(
            m,
            args,
            pt,
            p.view.guards,
        ) && (guards_hold(m, args, pt, p.view.guards) && !zero_at(m, args, p, pt) ==> stores_at(
            cx,
            m,
            args,
            names,
            p.view,
            t,
            env2,
            pt,
        )) by {
            if guards_hold(m, args, pt, p.view.guards) && !zero_at(m, args, p, pt) {
                assert(stores_at(cx, m, args, names, p.view, t, env, pt));
                let id = target_id(m, args, names, t, pt).unwrap().0;
                assert(env.contains_key(id));
            }
        }
    }
}

/// The value of item `i`'s body node `bi` in call `x`.
// verus-lint: allow(no-new-open-spec-theorems): a name for the value of one body node
pub open spec fn id_of(x: RanUnit, i: int, bi: int) -> ValueId {
    body_value_id(entry(x.ev), x.ev.args, x.names, x.u.binding, i, bi).unwrap()
}

/// **The pin**: in EVERY valuation that holds what memory held, a stored value that is `Ok` has the
/// stored number.
pub proof fn lemma_pinned(
    w: EvaluationContext,
    x: RanUnit,
    env: Env,
    i: int,
    bi: int,
    e: int,
    at: (int, Point),
)
    requires
        ran_ok(w, x),
        stored_as(w.codecs, x, env),
        stored_here(x.k, seen(x.ev), i, bi, e, at),
    ensures
        env.contains_key(id_of(x, i, bi)),
        env[id_of(x, i, bi)] is Ok ==> 0 <= e < ok_value(env[id_of(x, i, bi)]).len()
            && stored_scalar(w.codecs, x.k, seen(x.ev), at) == Some(
            Scalar::Finite(ok_value(env[id_of(x, i, bi)])[e]),
        ),
{
    reveal(ran_ok);
    let (k, b, ev, names, m, args, o, pt) = (
        x.k,
        x.u.binding,
        x.ev,
        x.names,
        entry(x.ev),
        x.ev.args,
        at.0,
        at.1,
    );
    assert(binding_ok_opaque(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
    }
    assert(frame_met_opaque(k, sem_of(w), ev)) by {
        reveal(frame_met_opaque);
    }
    lemma_mok_events(k, sem_of(w), ev);
    assert(crate::execution::kernel_contract::unit_step_proof::evals::chain_safe(k, ev));
    lemma_out_item(w, k, b, ev, names, o, pt);
    lemma_bok_out_follows(w, k, b, args, names, m, o);
    lemma_bok_inst(w, k, b, args, names, m, i, bi);
    lemma_body_id_step(m, args, names, b, i, bi);
    lemma_target_item(m, args, names, b, bi, b.outputs[o], pt);
    lemma_out_stable(k, b, ev, o, pt);
    lemma_target_mems(m, exit(ev), args, names, b.outputs[o], pt);
    lemma_holds_stores(w.codecs, exit(ev), args, names, k.outputs[o].view, b.outputs[o], env, pt);
}

/// **The pin at the entry**: a place that a call read holds the number of the value that the graph
/// names for it, in every valuation that says what the call was given. So a call that was handed
/// another request's item is in no such valuation, also when its kernel missed.
pub proof fn lemma_given_pinned(cx: CodecEnv, x: RanUnit, env: Env, p: int, pt: Point)
    requires
        given_as(cx, x, env),
        0 <= p < x.k.inputs.len(),
        x.k.inputs[p].zero.len() == 0,
        point_ok(entry(x.ev), x.ev.args, x.k.inputs[p].view, pt),
    ensures
        match target_id(entry(x.ev), x.ev.args, x.names, x.u.binding.inputs[p], pt) {
            Some((id, e)) => env.contains_key(id) && (env[id] is Ok ==> 0 <= e < ok_value(
                env[id],
            ).len() && view_scalar(cx, entry(x.ev), x.ev.args, x.k.inputs[p].view, pt) == Some(
                Scalar::Finite(ok_value(env[id])[e]),
            )),
            None => false,
        },
{
    let (m, args, v, t) = (entry(x.ev), x.ev.args, x.k.inputs[p].view, x.u.binding.inputs[p]);
    assert(port_stored(cx, m, args, x.names, x.k.inputs[p], t, env));
    lemma_holds_stores(cx, m, args, x.names, v, t, env, pt);
}

/// **A call that read no number was handed none by the valuation either**: if an input of item `i`
/// is missing or not finite, then a value that the graph names for it is `Fault` in every valuation
/// that says what the call was given. So such a fault always has its cause in an earlier call: a
/// place that the server left unwritten, or gave to the wrong call, is in no such valuation, and
/// excuses nothing.
pub proof fn lemma_fault_has_a_cause(w: EvaluationContext, x: RanUnit, env: Env, i: int)
    requires
        ran_ok(w, x),
        given_as(w.codecs, x, env),
        0 <= i < item_count(entry(x.ev), x.ev.args, x.k),
        item_inputs(w.codecs, entry(x.ev), x.ev.args, x.k, i) is None,
    ensures
        exists|p: int|
            0 <= p < x.k.inputs.len() && #[trigger] input_has_fault(
                entry(x.ev),
                x.ev.args,
                x.names,
                x.k,
                x.u.binding,
                env,
                i,
                p,
            ),
{
    reveal(ran_ok);
    let (m, args, names, k, b) = (entry(x.ev), x.ev.args, x.names, x.k, x.u.binding);
    if !(exists|p: int|
        0 <= p < k.inputs.len() && #[trigger] input_has_fault(m, args, names, k, b, env, i, p)) {
        assert forall|p: int, j: int|
            #![trigger member_id(m, args, names, b.inputs[p], i, j)]
            0 <= p < k.inputs.len() && 0 <= j < member_count(
                m,
                args,
                k.inputs[p],
                i,
            ) implies match member_id(m, args, names, b.inputs[p], i, j) {
            Some(id) => env.contains_key(id) && env[id] is Ok,
            None => false,
        } by {
            assert(!input_has_fault(m, args, names, k, b, env, i, p));
        }
        lemma_item_inputs_some(w, k, b, x.ev, names, env, i);
    }
}

/// One call judges each value once: the binding check says so.
pub proof fn lemma_one_item(
    w: EvaluationContext,
    x: RanUnit,
    ib: (int, int),
    jb: (int, int),
    id: ValueId,
)
    requires
        binding_ok(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev)),
        judges(x, ib, id),
        judges(x, jb, id),
    ensures
        ib == jb,
{
    let (k, b, args, names, m) = (x.k, x.u.binding, x.ev.args, x.names, entry(x.ev));
    assert(binding_ok_opaque(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
    }
    lemma_item_and_body_index_unique(w, k, b, args, names, m, ib.0, ib.1, jb.0, jb.1);
}

/// The item of a lost value.
pub proof fn lemma_lost_item(sem: Sem, x: RanUnit, id: ValueId) -> (ib: (int, int))
    requires
        lost_in(sem, x).contains(id),
    ensures
        judges(x, ib, id),
        item_lost(sem, x.k, x.ev, ib.0),
{
    reveal(unit_lost);
    choose|ib: (int, int)|
        0 <= ib.0 < item_count(entry(x.ev), x.ev.args, x.k) && 0 <= ib.1 < x.k.body.len()
            && item_lost(sem, x.k, x.ev, ib.0) && #[trigger] body_value_id(
            entry(x.ev),
            x.ev.args,
            x.names,
            x.u.binding,
            ib.0,
            ib.1,
        ) == Some(id)
}

/// The item of a readable miss.
pub proof fn lemma_missed_item(sem: Sem, x: RanUnit, id: ValueId) -> (ib: (int, int))
    requires
        misses_in(sem, x).contains(id),
    ensures
        judges(x, ib, id),
        item_readable_miss(sem, x.k, x.ev, ib.0),
{
    reveal(unit_readable_misses);
    choose|ib: (int, int)|
        0 <= ib.0 < item_count(entry(x.ev), x.ev.args, x.k) && 0 <= ib.1 < x.k.body.len()
            && item_readable_miss(sem, x.k, x.ev, ib.0) && #[trigger] body_value_id(
            entry(x.ev),
            x.ev.args,
            x.names,
            x.u.binding,
            ib.0,
            ib.1,
        ) == Some(id)
}

/// No item is both lost and a readable miss.
pub proof fn lemma_lost_or_kept(sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    ensures
        !(item_lost(sem, k, ev, i) && item_readable_miss(sem, k, ev, i)),
{
    reveal(item_lost);
    reveal(item_readable_miss);
}

/// **Control: a value whose length the contract leaves open** (none, or below zero) makes the miss
/// unreadable. Read as a length of zero, such a miss would have nothing to store and would pass as
/// readable, with a valuation free to choose its number.
pub proof fn lemma_no_length_is_lost(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, bi: int)
    requires
        item_missed(sem, k, ev, i),
        0 <= bi < k.body.len(),
        !(body_len(entry(ev), ev.args, k, i, bi) matches Some(n) && n >= 0),
    ensures
        !item_readable_miss(sem, k, ev, i),
        item_lost(sem, k, ev, i),
{
    reveal(stored_whole);
    reveal(item_readable_miss);
    reveal(item_lost);
}

/// **Control: a value that nobody stores**: a miss of an item that has one is unreadable. So is a
/// miss of a call without outputs, and one where a view leaves out an element. Its values are
/// `Fault`, and no proof gets to choose a number.
pub proof fn lemma_unstored_is_lost(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    bi: int,
    e: int,
)
    requires
        item_missed(sem, k, ev, i),
        0 <= bi < k.body.len(),
        0 <= e < value_len(k, seen(ev), i, bi),
        !stored_some(k, seen(ev), i, bi, e),
    ensures
        !item_readable_miss(sem, k, ev, i),
        item_lost(sem, k, ev, i),
{
    reveal(stored_whole);
    reveal(item_readable_miss);
    reveal(item_lost);
}

/// **The rule of items that take from each other**: a miss of an item that a later item of the call
/// takes a value from is unreadable, whatever it stored. Its values are `Fault`, and so is what is
/// computed from them, as where no miss is named.
pub proof fn lemma_carried_miss_is_lost(sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    requires
        item_missed(sem, k, ev, i),
        carried_on(k, seen(ev), i),
    ensures
        !item_readable_miss(sem, k, ev, i),
        item_lost(sem, k, ev, i),
{
    reveal(item_readable_miss);
    reveal(item_lost);
}

/// **Nothing is lost by the split**: the two sets together are `unit_taint`, and the readable
/// misses are among `unit_misses`.
pub proof fn lemma_sets_are_mains(sem: Sem, x: RanUnit)
    ensures
        lost_in(sem, x).union(misses_in(sem, x)) =~= unit_taint(
            sem,
            x.k,
            x.u.binding,
            x.ev,
            x.names,
        ),
        misses_in(sem, x).subset_of(unit_misses(sem, x.k, x.u.binding, x.ev, x.names)),
{
    reveal(unit_readable_misses);
    reveal(unit_lost);
    reveal(unit_taint);
    reveal(unit_misses);
    let (k, b, ev, names) = (x.k, x.u.binding, x.ev, x.names);
    assert forall|i: int| #[trigger]
        item_tainted(sem, k, ev, i) == (item_lost(sem, k, ev, i) || item_readable_miss(
            sem,
            k,
            ev,
            i,
        )) by {
        reveal(item_readable_miss);
        reveal(item_lost);
        reveal(item_tainted);
    }
    assert forall|i: int| #[trigger] item_readable_miss(sem, k, ev, i) implies item_missed(
        sem,
        k,
        ev,
        i,
    ) by {
        reveal(item_readable_miss);
    }
    let (l, p, t) = (lost_in(sem, x), misses_in(sem, x), unit_taint(sem, k, b, ev, names));
    assert forall|id: ValueId| #[trigger] t.contains(id) implies l.union(p).contains(id) by {
        let ib = choose|ib: (int, int)|
            {
                let bad = item_tainted(sem, k, ev, ib.0);
                0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len() && bad
                    && #[trigger] body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1) == Some(
                    id,
                )
            };
        assert(item_lost(sem, k, ev, ib.0) || item_readable_miss(sem, k, ev, ib.0));
    }
}

/// `rests_on` is an input-closed set with the value in it.
pub proof fn lemma_rests_closed(w: EvaluationContext, id: ValueId)
    ensures
        rests_on(w, id).contains(id),
        ancestor_closed(w, rests_on(w, id)),
{
    reveal(rests_on);
    let one = ISet::empty().insert(id);
    if clean(w, one, id) {
        let s = choose|s: ISet<ValueId>|
            s.contains(id) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
                s.contains(x) ==> !one.contains(x);
        assert(one.contains(id));
    }
    let r = rests_on(w, id);
    assert forall|x: ValueId, i: int, j: int|
        #![trigger r.contains(x), input_ids(w.operator_graph, w.step_graph, x)[i][j]]
        r.contains(x) && 0 <= i < input_ids(w.operator_graph, w.step_graph, x).len() && 0 <= j
            < input_ids(w.operator_graph, w.step_graph, x)[i].len() implies r.contains(
        input_ids(w.operator_graph, w.step_graph, x)[i][j],
    ) by {
        let y = input_ids(w.operator_graph, w.step_graph, x)[i][j];
        let (ty, tx) = (ISet::empty().insert(y), ISet::empty().insert(x));
        if clean(w, ty, id) {
            let s = choose|s: ISet<ValueId>|
                s.contains(id) && ancestor_closed(w, s) && forall|z: ValueId| #[trigger]
                    s.contains(z) ==> !ty.contains(z);
            if s.contains(x) {
                assert(s.contains(input_ids(w.operator_graph, w.step_graph, x)[i][j]));
                assert(ty.contains(y));
            }
            assert(forall|z: ValueId| #[trigger] s.contains(z) ==> !tx.contains(z));
            assert(clean(w, tx, id));
        }
    }
}

/// A set that spares `id`'s cone has nothing in `rests_on`, and the other way round.
pub proof fn lemma_clean_is_apart(w: EvaluationContext, t: ISet<ValueId>, id: ValueId)
    ensures
        clean(w, t, id) <==> rests_on(w, id).disjoint(t),
{
    lemma_rests_closed(w, id);
    let r = rests_on(w, id);
    if clean(w, t, id) {
        reveal(rests_on);
        let s = choose|s: ISet<ValueId>|
            s.contains(id) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
                s.contains(x) ==> !t.contains(x);
        assert forall|x: ValueId| !(#[trigger] r.contains(x) && t.contains(x)) by {
            if r.contains(x) && t.contains(x) {
                assert(!s.contains(x));
                let tx = ISet::empty().insert(x);
                assert(forall|z: ValueId| #[trigger] s.contains(z) ==> !tx.contains(z));
                assert(clean(w, tx, id));
            }
        }
    }
    if r.disjoint(t) {
        assert(forall|x: ValueId| #[trigger] r.contains(x) ==> !t.contains(x));
        assert(clean(w, t, id));
    }
}

/// **A word that rests on no exception gives the condition without names back**: where it rests on
/// nothing lost either, its cone is clean of the whole taint.
pub proof fn lemma_no_exception_is_clean(w: EvaluationContext, mk: Marks, id: ValueId)
    requires
        clean(w, mk.faults, id),
        exceptions_rested_on(w, mk, id) == ISet::<ValueId>::empty(),
    ensures
        clean(w, mk.faults.union(mk.misses), id),
{
    lemma_clean_is_apart(w, mk.faults, id);
    let r = rests_on(w, id);
    assert forall|x: ValueId|
        !(#[trigger] r.contains(x) && mk.faults.union(mk.misses).contains(x)) by {
        if r.contains(x) && mk.misses.contains(x) {
            assert(exceptions_rested_on(w, mk, id).contains(x));
        }
    }
    lemma_clean_is_apart(w, mk.faults.union(mk.misses), id);
}

/// A value that an operation computes: no padding step, no client input, no weight.
// verus-lint: allow(no-new-open-spec-theorems): a name for three kinds of node
pub open spec fn open_node(w: EvaluationContext, id: ValueId) -> bool {
    let kind = w.operator_graph.kinds[w.operator_graph.nodes[id.node].op];
    !is_pad(w.operator_graph, w.step_graph, id.step) && !(kind is ClientInput) && !(kind is Weight)
}

/// `s` holds the inputs of its computed values, and none of those is in `t`.
#[verifier::opaque]
pub open spec fn free_of(w: EvaluationContext, t: ISet<ValueId>, s: ISet<ValueId>) -> bool {
    &&& forall|x: ValueId, i: int, j: int|
        #![trigger s.contains(x), input_ids(w.operator_graph, w.step_graph, x)[i][j]]
        s.contains(x) && open_node(w, x) && 0 <= i < input_ids(
            w.operator_graph,
            w.step_graph,
            x,
        ).len() && 0 <= j < input_ids(w.operator_graph, w.step_graph, x)[i].len() ==> s.contains(
            input_ids(w.operator_graph, w.step_graph, x)[i][j],
        )
    &&& forall|x: ValueId| #[trigger] s.contains(x) && open_node(w, x) ==> !t.contains(x)
}

/// No computed value under `id` is in `t`.
#[verifier::opaque]
pub open spec fn untouched(w: EvaluationContext, t: ISet<ValueId>, id: ValueId) -> bool {
    exists|s: ISet<ValueId>| #[trigger] free_of(w, t, s) && s.contains(id)
}

/// The valuation without named misses, out of the one with them: `Fault` wherever the value was
/// computed from something of `t`.
#[verifier::opaque]
pub open spec fn forget(w: EvaluationContext, t: ISet<ValueId>, env: Env) -> Env {
    IMap::new(
        |id: ValueId| env.contains_key(id),
        |id: ValueId|
            if untouched(w, t, id) {
                env[id]
            } else {
                Outcome::Fault
            },
    )
}

/// `forget` at one value.
pub proof fn lemma_forget_at(w: EvaluationContext, t: ISet<ValueId>, env: Env, id: ValueId)
    ensures
        forget(w, t, env).contains_key(id) == env.contains_key(id),
        env.contains_key(id) ==> forget(w, t, env)[id] == (if untouched(w, t, id) {
            env[id]
        } else {
            Outcome::Fault
        }),
{
    reveal(forget);
}

/// The untouched values hold their own inputs.
proof fn lemma_untouched_in(w: EvaluationContext, t: ISet<ValueId>, id: ValueId, a: int, j: int)
    requires
        untouched(w, t, id),
        open_node(w, id),
        0 <= a < input_ids(w.operator_graph, w.step_graph, id).len(),
        0 <= j < input_ids(w.operator_graph, w.step_graph, id)[a].len(),
    ensures
        untouched(w, t, input_ids(w.operator_graph, w.step_graph, id)[a][j]),
        !t.contains(id),
{
    reveal(free_of);
    reveal(untouched);
    let s = choose|s: ISet<ValueId>| #[trigger] free_of(w, t, s) && s.contains(id);
    assert(s.contains(input_ids(w.operator_graph, w.step_graph, id)[a][j]));
}

/// A computed value outside `t` with untouched inputs is untouched, and so is every value that no
/// operation computes.
proof fn lemma_untouched_up(w: EvaluationContext, t: ISet<ValueId>, id: ValueId)
    requires
        !open_node(w, id) || (!t.contains(id) && forall|a: int, j: int|
            0 <= a < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
                w.operator_graph,
                w.step_graph,
                id,
            )[a].len() ==> untouched(
                w,
                t,
                #[trigger] input_ids(w.operator_graph, w.step_graph, id)[a][j],
            )),
    ensures
        untouched(w, t, id),
{
    reveal(free_of);
    reveal(untouched);
    let s = ISet::new(|x: ValueId| x == id || untouched(w, t, x));
    assert(free_of(w, t, s)) by {
        assert forall|x: ValueId, i: int, j: int|
            #![trigger s.contains(x), input_ids(w.operator_graph, w.step_graph, x)[i][j]]
            s.contains(x) && open_node(w, x) && 0 <= i < input_ids(
                w.operator_graph,
                w.step_graph,
                x,
            ).len() && 0 <= j < input_ids(
                w.operator_graph,
                w.step_graph,
                x,
            )[i].len() implies s.contains(input_ids(w.operator_graph, w.step_graph, x)[i][j]) by {
            if x != id {
                lemma_untouched_in(w, t, x, i, j);
            }
        }
        assert forall|x: ValueId| #[trigger] s.contains(x) && open_node(w, x) implies !t.contains(
            x,
        ) by {
            if x != id {
                assert(untouched(w, t, x));
                let s2 = choose|s2: ISet<ValueId>| #[trigger] free_of(w, t, s2) && s2.contains(x);
                assert(s2.contains(x));
            }
        }
    }
    assert(s.contains(id));
}

/// **The claim without names follows**: out of a valuation that names the misses comes one that
/// `explains` takes against the two sets together, with the same value wherever `clean` of them
/// holds. So `serve_holds`, and every claim that reads it, stays true.
pub proof fn lemma_unnamed_claim(w: EvaluationContext, mk: Marks, env: Env)
    requires
        explains_named(w, mk, env),
    ensures
        explains(w, mk.faults.union(mk.misses), forget(w, mk.faults.union(mk.misses), env)),
        forall|id: ValueId|
            env.contains_key(id) && #[trigger] clean(w, mk.faults.union(mk.misses), id) ==> forget(
                w,
                mk.faults.union(mk.misses),
                env,
            )[id] == env[id],
{
    reveal(free_of);
    let t = mk.faults.union(mk.misses);
    let old = forget(w, t, env);
    assert forall|id: ValueId| #[trigger] old.contains_key(id) implies node_ok(w, t, old, id) by {
        lemma_forget_at(w, t, env, id);
        lemma_unnamed_node(w, mk, env, id);
    }
    assert forall|id: ValueId| env.contains_key(id) && #[trigger] clean(w, t, id) implies old[id]
        == env[id] by {
        let s = choose|s: ISet<ValueId>|
            s.contains(id) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
                s.contains(x) ==> !t.contains(x);
        assert(free_of(w, t, s));
        reveal(untouched);
        lemma_forget_at(w, t, env, id);
    }
}

/// An untouched computed value is not in the set.
proof fn lemma_untouched_out(w: EvaluationContext, t: ISet<ValueId>, id: ValueId)
    requires
        untouched(w, t, id),
        open_node(w, id),
    ensures
        !t.contains(id),
{
    reveal(free_of);
    reveal(untouched);
    let s = choose|s: ISet<ValueId>| #[trigger] free_of(w, t, s) && s.contains(id);
    assert(s.contains(id));
}

/// Two valuations that agree on every input of `id` give it the same inputs.
proof fn lemma_same_reads(w: EvaluationContext, old: Env, env: Env, id: ValueId)
    requires
        ({
            let ids = input_ids(w.operator_graph, w.step_graph, id);
            forall|a: int, j: int|
                0 <= a < ids.len() && 0 <= j < ids[a].len() ==> old[#[trigger] ids[a][j]]
                    == env[ids[a][j]]
        }),
    ensures
        all_ok(old, input_ids(w.operator_graph, w.step_graph, id)) == all_ok(
            env,
            input_ids(w.operator_graph, w.step_graph, id),
        ),
        ok_values(old, input_ids(w.operator_graph, w.step_graph, id)) == ok_values(
            env,
            input_ids(w.operator_graph, w.step_graph, id),
        ),
{
    hide(input_ids);
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    assert(ok_values(old, ids) =~~= ok_values(env, ids));
}

/// `lemma_unnamed_claim` at a value that was computed from nothing of the set.
proof fn lemma_unnamed_untouched(w: EvaluationContext, mk: Marks, env: Env, id: ValueId)
    requires
        explains_named(w, mk, env),
        env.contains_key(id),
        open_node(w, id),
        untouched(w, mk.faults.union(mk.misses), id),
    ensures
        node_ok(w, mk.faults.union(mk.misses), forget(w, mk.faults.union(mk.misses), env), id),
{
    hide(instantiated);
    hide(input_ids);
    hide(is_pad);
    reveal(explains_named);
    let t = mk.faults.union(mk.misses);
    let old = forget(w, t, env);
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    assert(node_ok_named(w, mk, env, id));
    lemma_untouched_out(w, t, id);
    lemma_forget_at(w, t, env, id);
    assert forall|a: int, j: int|
        0 <= a < ids.len() && 0 <= j < ids[a].len() implies old.contains_key(#[trigger] ids[a][j])
        && old[ids[a][j]] == env[ids[a][j]] by {
        lemma_untouched_in(w, t, id, a, j);
        lemma_forget_at(w, t, env, ids[a][j]);
        assert(env.contains_key(ids[a][j]));
    }
    lemma_same_reads(w, old, env, id);
}

/// At a value that was computed from something of the set: it is `Fault` in the valuation without
/// names, and it is in the set or an input of it is `Fault`.
proof fn lemma_unnamed_touched(w: EvaluationContext, mk: Marks, env: Env, id: ValueId)
    requires
        explains_named(w, mk, env),
        env.contains_key(id),
        open_node(w, id),
        !untouched(w, mk.faults.union(mk.misses), id),
    ensures
        node_ok(w, mk.faults.union(mk.misses), forget(w, mk.faults.union(mk.misses), env), id),
{
    hide(instantiated);
    hide(input_ids);
    hide(is_pad);
    reveal(explains_named);
    reveal(has_a_number);
    let t = mk.faults.union(mk.misses);
    let old = forget(w, t, env);
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    assert(node_ok_named(w, mk, env, id));
    lemma_forget_at(w, t, env, id);
    assert forall|a: int, j: int|
        0 <= a < ids.len() && 0 <= j < ids[a].len() implies old.contains_key(
        #[trigger] ids[a][j],
    ) by {
        lemma_forget_at(w, t, env, ids[a][j]);
        assert(env.contains_key(ids[a][j]));
    }
    if all_ok(old, ids) && !t.contains(id) {
        assert forall|a: int, j: int| 0 <= a < ids.len() && 0 <= j < ids[a].len() implies untouched(
            w,
            t,
            #[trigger] ids[a][j],
        ) by {
            assert(old[ids[a][j]] is Ok);
            assert(env.contains_key(ids[a][j]));
            lemma_forget_at(w, t, env, ids[a][j]);
        }
        lemma_untouched_up(w, t, id);
    }
}

/// At a value that no operation computes: a padding value, a client input or a weight.
proof fn lemma_unnamed_leaf(w: EvaluationContext, mk: Marks, env: Env, id: ValueId)
    requires
        explains_named(w, mk, env),
        env.contains_key(id),
        !open_node(w, id),
    ensures
        node_ok(w, mk.faults.union(mk.misses), forget(w, mk.faults.union(mk.misses), env), id),
{
    hide(instantiated);
    hide(input_ids);
    hide(is_pad);
    reveal(explains_named);
    reveal(has_a_number);
    let t = mk.faults.union(mk.misses);
    assert(node_ok_named(w, mk, env, id));
    lemma_untouched_up(w, t, id);
    lemma_forget_at(w, t, env, id);
}

/// `lemma_unnamed_claim` at one value.
proof fn lemma_unnamed_node(w: EvaluationContext, mk: Marks, env: Env, id: ValueId)
    requires
        explains_named(w, mk, env),
        env.contains_key(id),
    ensures
        node_ok(w, mk.faults.union(mk.misses), forget(w, mk.faults.union(mk.misses), env), id),
{
    hide(node_ok);
    hide(node_ok_named);
    hide(open_node);
    let t = mk.faults.union(mk.misses);
    if !open_node(w, id) {
        lemma_unnamed_leaf(w, mk, env, id);
    } else if untouched(w, t, id) {
        lemma_unnamed_untouched(w, mk, env, id);
    } else {
        lemma_unnamed_touched(w, mk, env, id);
    }
}

} // verus!
