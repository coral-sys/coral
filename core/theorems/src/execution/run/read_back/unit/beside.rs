//! **The unit that joins the token, whatever else it computes: the values that it reads.** It goes
//! in the run's own world, over what it found in memory (`found_env`): the placeholder in the leaf,
//! and the read word at the fed output. Here is what a join, and any other node, makes of that in
//! the run and in the seen run. `joined` has the unit.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use super::same::*;
#[cfg(verus_keep_ghost)]
use super::{lemma_other_node_reads, words_sized};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::known::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a join takes in
/// What the join of step `s` takes in, in two valuations: `e` is the seen run's, `ef` the one of
/// what the unit found. They differ where the word was read: the seen run has it in the leaf, the
/// unit found it at the output that was fed.
// verus-lint: allow(no-new-open-spec-theorems): a part of one proof, which the next file reads
#[verifier::opaque]
pub(super) open spec fn join_sides(sn: ReadRun, e: Env, ef: Env, s: StepId) -> bool {
    let leaf = ValueId { step: s, node: sn.a.leaf };
    let word = word_read(sn.r, sn.a, sn.rd, s);
    &&& e.contains_key(leaf) && e[leaf] is Ok && ef.contains_key(leaf) && ef[leaf] is Ok
    &&& word is None ==> ef[leaf] == e[leaf]
    &&& word matches Some(t) ==> e[leaf] == Outcome::Ok(t)
    &&& forall|x: int|
        0 <= x < sn.a.feeds.len() ==> (#[trigger] fed_by(sn.r.step_graph, sn.a, s, x) matches Some(
            o,
        ) ==> e.contains_key(o) && ef.contains_key(o) && ef[o] == match word_out(sn.rd, sn.a, o) {
            Some(t) => Outcome::Ok(t),
            None => e[o],
        })
}

/// The two sides, for a step whose leaf is known, and each fed output.
pub(super) proof fn lemma_sides(sn: ReadRun, taint: ISet<ValueId>, env: Env, s: StepId)
    requires
        join_placed(sn.d, sn.a),
        explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env),
        explains(evaluation_context_of(sn.sem, sn.d, sn.r), taint, leaf_env(sn.d, sn.r)),
        !is_pad(optimized_graph(sn.d), sn.r.step_graph, s),
        env.contains_key(ValueId { step: s, node: sn.a.leaf }),
        forall|x: int|
            0 <= x < sn.a.feeds.len() ==> (#[trigger] fed_by(
                sn.r.step_graph,
                sn.a,
                s,
                x,
            ) matches Some(o) ==> env.contains_key(o)),
    ensures
        join_sides(sn, env, found_env(sn, env), s),
{
    reveal(join_sides);
    reveal(is_source);
    let g = optimized_graph(sn.d);
    let leaf = ValueId { step: s, node: sn.a.leaf };
    lemma_held_leaf(sn, taint, env, leaf);
    let z = evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd));
    assert(node_ok(z, taint, env, leaf));
    lemma_no_source(sn);
    assert(env[leaf] is Ok) by {
        reveal(join_placed);
        lemma_stage_same(g, sn.r, sn.a, sn.rd);
    }
    assert forall|x: int|
        0 <= x < sn.a.feeds.len() && #[trigger] fed_by(
            sn.r.step_graph,
            sn.a,
            s,
            x,
        ) is Some implies {
        let o = fed_by(sn.r.step_graph, sn.a, s, x)->0;
        found_env(sn, env)[o] == match word_out(sn.rd, sn.a, o) {
            Some(t) => Outcome::Ok(t),
            None => env[o],
        }
    } by {
        let o = fed_by(sn.r.step_graph, sn.a, s, x)->0;
        assert(sn.a.feeds[x].output == o.node);
        assert(is_source(sn.a, o.node));
    }
}

/// The leaf is no fed output.
pub(super) proof fn lemma_no_source(sn: ReadRun)
    requires
        join_placed(sn.d, sn.a),
    ensures
        !is_source(sn.a, sn.a.leaf),
{
    reveal(join_placed);
    reveal(is_source);
}

/// The two sides stay when both valuations grow.
pub(super) proof fn lemma_sides_kept(sn: ReadRun, e: Env, ef: Env, e1: Env, ef1: Env, s: StepId)
    requires
        join_sides(sn, e, ef, s),
        kept(e, e1) && kept(ef, ef1),
    ensures
        join_sides(sn, e1, ef1, s),
{
    reveal(join_sides);
}

/// The inputs of join `id` in the seen run and in the run: at the leaf one value in both, and at a
/// feed what it brings, or nothing in the seen run once the word was read.
proof fn lemma_join_inputs(sn: ReadRun, id: ValueId)
    requires
        join_placed(sn.d, sn.a),
        sn.a.joins.contains(id.node),
    ensures
        ({
            let g = optimized_graph(sn.d);
            let iw = input_ids(g, sn.r.step_graph, id);
            let iz = input_ids(g, seen_step_graph(sn.r, sn.a, sn.rd), id);
            &&& iw.len() == sn.a.feeds.len() + 1 && iz.len() == iw.len()
            &&& iw[0] == seq![ValueId { step: id.step, node: sn.a.leaf }] && iz[0] == iw[0]
            &&& forall|x: int|
                0 <= x < sn.a.feeds.len() ==> {
                    &&& iw[x + 1] == match #[trigger] fed_by(sn.r.step_graph, sn.a, id.step, x) {
                        Some(o) => seq![o],
                        None => Seq::<ValueId>::empty(),
                    }
                    &&& iz[x + 1] == if word_read(sn.r, sn.a, sn.rd, id.step) is Some {
                        Seq::<ValueId>::empty()
                    } else {
                        iw[x + 1]
                    }
                }
        }),
{
    reveal(is_feed);
    let (g, zd) = (optimized_graph(sn.d), seen_step_graph(sn.r, sn.a, sn.rd));
    lemma_join_ids(sn.d, sn.a, id.node, g, sn.r.step_graph, id.step);
    lemma_join_ids(sn.d, sn.a, id.node, g, zd, id.step);
    assert forall|x: int| 0 <= x < sn.a.feeds.len() implies #[trigger] fed_by(
        sn.r.step_graph,
        sn.a,
        id.step,
        x,
    ) == fed_by(sn.r.step_graph, sn.a, id.step, x) && fed_by(zd, sn.a, id.step, x) == if word_read(
        sn.r,
        sn.a,
        sn.rd,
        id.step,
    ) is Some {
        None
    } else {
        fed_by(sn.r.step_graph, sn.a, id.step, x)
    } by {
        assert(is_feed(sn.a, sn.a.feeds[x].edge));
        lemma_seen_parent(sn.r, sn.a, sn.rd, id.step, sn.a.feeds[x].edge);
    }
}

/// The join's inputs are all numbers in the one just if they are in the other, and what the
/// operator allows of them in the run it allows in the seen run.
// verus-lint: allow(no-new-open-spec-theorems): a part of one proof, which the next file reads
pub(super) open spec fn sides_agree(sn: ReadRun, e: Env, ef: Env, id: ValueId) -> bool {
    let g = optimized_graph(sn.d);
    let iw = input_ids(g, sn.r.step_graph, id);
    let iz = input_ids(g, seen_step_graph(sn.r, sn.a, sn.rd), id);
    &&& forall|i: int, j: int|
        0 <= i < iz.len() && 0 <= j < iz[i].len() ==> e.contains_key(#[trigger] iz[i][j])
    &&& all_ok(ef, iw) == all_ok(e, iz)
    &&& all_ok(ef, iw) ==> forall|v: Tensor| #[trigger]
        (sn.sem.policy.rel)(g.nodes[id.node].op, ok_values(ef, iw), v) ==> (sn.sem.policy.rel)(
            g.nodes[id.node].op,
            ok_values(e, iz),
            v,
        )
}

/// The step's word was read: the operator took the placeholder and the word, and what it allows of
/// them it allows of the word alone (`join_right`).
proof fn lemma_sides_read(sn: ReadRun, e: Env, ef: Env, id: ValueId)
    requires
        join_right(sn.sem, sn.d, sn.a) && join_placed(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a),
        sn.a.joins.contains(id.node),
        join_sides(sn, e, ef, id.step),
        word_read(sn.r, sn.a, sn.rd, id.step) is Some,
    ensures
        sides_agree(sn, e, ef, id),
{
    reveal(join_sides);
    let (s, d) = (id.step, sn.r.step_graph);
    let leaf = ValueId { step: s, node: sn.a.leaf };
    let g = optimized_graph(sn.d);
    let iw = input_ids(g, d, id);
    let iz = input_ids(g, seen_step_graph(sn.r, sn.a, sn.rd), id);
    lemma_join_inputs(sn, id);
    let t = word_read(sn.r, sn.a, sn.rd, s)->0;
    let x = lemma_word_feed(sn.r, sn.a, sn.rd, s);
    let o = fed_by(d, sn.a, s, x)->0;
    assert(iw[x + 1] == seq![o] && ef[o] == Outcome::Ok(t));
    assert forall|p: int| 0 < p < iz.len() implies (#[trigger] iz[p]).len() == 0 by {
        assert(fed_by(d, sn.a, s, p - 1) == fed_by(d, sn.a, s, p - 1));
    }
    assert forall|p: int| 0 < p < iw.len() && p != x + 1 implies (#[trigger] iw[p]).len() == 0 by {
        reveal(one_feed);
        assert(fed_by(d, sn.a, s, p - 1) is None);
    }
    assert forall|p: int, j: int| 0 <= p < iw.len() && 0 <= j < iw[p].len() implies (
    #[trigger] ef[iw[p][j]]) is Ok by {
        assert(p == 0 || p == x + 1);
    }
    assert(all_ok(e, iz) && all_ok(ef, iw));
    assert(ok_values(e, iz) =~~= from_leaf(sn.a, t));
    assert(ok_values(ef, iw) =~~= from_feed(sn.a, ok_value(ef[leaf]), x, t));
    reveal(join_right);
}

/// The step's word was not read: the join takes the same values in both.
proof fn lemma_sides_unread(sn: ReadRun, e: Env, ef: Env, id: ValueId)
    requires
        join_placed(sn.d, sn.a),
        sn.a.joins.contains(id.node),
        join_sides(sn, e, ef, id.step),
        word_read(sn.r, sn.a, sn.rd, id.step) is None,
    ensures
        sides_agree(sn, e, ef, id),
{
    reveal(join_sides);
    let (s, d) = (id.step, sn.r.step_graph);
    let iw = input_ids(optimized_graph(sn.d), d, id);
    lemma_join_inputs(sn, id);
    assert(iw =~= input_ids(optimized_graph(sn.d), seen_step_graph(sn.r, sn.a, sn.rd), id)) by {
        assert forall|p: int| 0 < p < iw.len() implies #[trigger] iw[p] == input_ids(
            optimized_graph(sn.d),
            seen_step_graph(sn.r, sn.a, sn.rd),
            id,
        )[p] by {
            assert(fed_by(d, sn.a, s, p - 1) == fed_by(d, sn.a, s, p - 1));
        }
    }
    assert forall|p: int, j: int| 0 <= p < iw.len() && 0 <= j < iw[p].len() implies e.contains_key(
        #[trigger] iw[p][j],
    ) && ef.contains_key(iw[p][j]) && ef[iw[p][j]] == e[iw[p][j]] by {
        if p > 0 {
            let x = p - 1;
            assert(fed_by(d, sn.a, s, x) is Some);
            let o = fed_by(d, sn.a, s, x)->0;
            if word_out(sn.rd, sn.a, o) is Some {
                assert(read_over(sn.r, sn.a, sn.rd, s, x));
                lemma_over_is_read(sn.r, sn.a, sn.rd, s, x);
            }
        }
    }
    lemma_same_values(sn, e, ef, id);
}

/// **The join is one in both**: it has all its inputs as numbers in the seen run just if the unit
/// had them, and what the operator allows of what the unit found it allows of the seen inputs.
pub(super) proof fn lemma_sides_agree(sn: ReadRun, e: Env, ef: Env, id: ValueId)
    requires
        join_right(sn.sem, sn.d, sn.a) && join_placed(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a),
        sn.a.joins.contains(id.node),
        join_sides(sn, e, ef, id.step),
    ensures
        sides_agree(sn, e, ef, id),
{
    if word_read(sn.r, sn.a, sn.rd, id.step) is Some {
        lemma_sides_read(sn, e, ef, id);
    } else {
        lemma_sides_unread(sn, e, ef, id);
    }
}

// ---------------------------------------------------------------- What any other node takes in
/// A node that is no join reads the same values in both worlds, and never the leaf.
pub(super) proof fn lemma_other_ids(sn: ReadRun, id: ValueId)
    requires
        join_placed(sn.d, sn.a),
        step_graph_wf(sn.r.step_graph),
        optimized_graph(sn.d).nodes.contains_key(id.node) && !sn.a.joins.contains(id.node),
    ensures
        ({
            let g = optimized_graph(sn.d);
            let ids = input_ids(g, sn.r.step_graph, id);
            &&& ids == input_ids(g, seen_step_graph(sn.r, sn.a, sn.rd), id)
            &&& forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() ==> (#[trigger] ids[i][j]).node
                    != sn.a.leaf
        }),
{
    let g = optimized_graph(sn.d);
    let iw = input_ids(g, sn.r.step_graph, id);
    let iz = input_ids(g, seen_step_graph(sn.r, sn.a, sn.rd), id);
    let inp = g.nodes[id.node].inputs;
    assert forall|i: int| 0 <= i < inp.len() implies #[trigger] iw[i] == iz[i] && inp[i].source
        != sn.a.leaf by {
        lemma_other_node_reads(sn.d, sn.a, id.node, i);
        lemma_window_same(sn.r, sn.a, sn.rd, id.step, inp[i].window);
    }
    assert(iw =~= iz);
    assert forall|i: int, j: int| 0 <= i < iw.len() && 0 <= j < iw[i].len() implies (
    #[trigger] iw[i][j]).node != sn.a.leaf by {
        assert(iw[i] == iz[i]);
    }
}

/// Two valuations that agree on what the node of `id` takes in have all of it as numbers alike, and
/// the same ones.
pub(super) proof fn lemma_same_values(sn: ReadRun, e: Env, ey: Env, id: ValueId)
    requires
        ({
            let ids = input_ids(optimized_graph(sn.d), sn.r.step_graph, id);
            forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() && e.contains_key(#[trigger] ids[i][j])
                    ==> ey.contains_key(ids[i][j]) && ey[ids[i][j]] == e[ids[i][j]]
        }),
    ensures
        ({
            let ids = input_ids(optimized_graph(sn.d), sn.r.step_graph, id);
            (forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() ==> e.contains_key(
                    #[trigger] ids[i][j],
                )) ==> all_ok(ey, ids) == all_ok(e, ids) && ok_values(ey, ids) == ok_values(e, ids)
                && (forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() ==> ey.contains_key(
                    #[trigger] ids[i][j],
                ))
        }),
{
    let ids = input_ids(optimized_graph(sn.d), sn.r.step_graph, id);
    if forall|i: int, j: int|
        0 <= i < ids.len() && 0 <= j < ids[i].len() ==> e.contains_key(#[trigger] ids[i][j]) {
        assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
        #[trigger] ey[ids[i][j]]) == e[ids[i][j]] by {
            assert(e.contains_key(ids[i][j]));
        }
        assert(all_ok(ey, ids) == all_ok(e, ids));
        assert(ok_values(ey, ids) =~~= ok_values(e, ids));
    }
}

// ---------------------------------------------------------------- What the unit found is known
/// Each value that the unit found has what the unit step asks of it (`value_known`).
pub(super) proof fn lemma_found_known(sn: ReadRun, taint: ISet<ValueId>, env: Env)
    requires
        join_placed(sn.d, sn.a) && words_sized(sn.d, sn.r, sn.a, sn.rd),
        explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env),
        explains(evaluation_context_of(sn.sem, sn.d, sn.r), taint, leaf_env(sn.d, sn.r)),
    ensures
        known(evaluation_context_of(sn.sem, sn.d, sn.r), found_env(sn, env)),
{
    reveal(known);
    let (w, z) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
    );
    lemma_stage_same(optimized_graph(sn.d), sn.r, sn.a, sn.rd);
    lemma_seen_rest(sn.r, sn.a, sn.rd);
    assert forall|id: ValueId| #[trigger] found_env(sn, env).contains_key(id) implies value_known(
        w,
        found_env(sn, env),
        id,
    ) by {
        assert(env.contains_key(id));
        assert(node_ok(z, taint, env, id));
        if is_source(sn.a, id.node) && word_out(sn.rd, sn.a, id) is Some {
            reveal(words_sized);
        } else if id.node == sn.a.leaf {
            lemma_held_leaf(sn, taint, env, id);
        }
    }
}

} // verus!
