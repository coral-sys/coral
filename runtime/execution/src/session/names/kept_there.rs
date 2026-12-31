//! **How the kept outputs change a record's names, and what they leave unchanged.** A record of
//! tokens names the outputs that the GPU holds in addition to the names of its batched requests
//! (`with_kept`), under keys of group -4. The record check compares a record's client leaves under
//! the names of its batched requests alone, and the record's units run under all names. This module
//! shows that the two agree on every other key but that of the step before a batch token, which the
//! check takes for no client's word. So what the check found also holds under the names that the
//! session submits. It also states what the proofs need about the list of kept outputs
//! (`kept_before`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::kept_before::kept_before;
#[cfg(verus_keep_ghost)]
use super::step_across::{lemma_over_keys, names_over};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::lemma_last_step_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::lemma_frame_key;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::{
    leaf_carried, leaf_earlier, leaf_fact_ok, leaf_point_ok, names_no_step_before, LeafEnv,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The two maps of names
/// **The submitted names are those of the batched requests, on every key except those of kept
/// outputs, of kept values and of the step before a batch token.**
pub proof fn lemma_kept_agree(
    names: Names,
    kind: SubmittedAs,
    n: Names,
    prev: Seq<StepId>,
    k: ItemKey,
)
    requires
        names_over(names, kind, n, prev),
        k.group > -4,
        kind is Tokens ==> k.group != -3,
    ensures
        names.contains_key(k) <==> n.contains_key(k),
        n.contains_key(k) ==> names[k] == n[k],
{
    assert(names.contains_key(k) || !names.contains_key(k));
    if let SubmittedAs::Tokens(b) = kind {
        lemma_over_keys(names, b, n, prev);
    }
}

/// A record of the batch `bt` has the names of its batched requests, whatever outputs and values it
/// names in addition.
pub proof fn lemma_kept_rows_named(names: Names, bt: Batch, prev: Seq<StepId>)
    requires
        names_over(names, SubmittedAs::Tokens(bt), frame_names(bt.den(), StepId(0)), prev),
    ensures
        rows_named(names, bt.den()),
{
    reveal(rows_named);
    lemma_over_keys(names, bt, frame_names(bt.den(), StepId(0)), prev);
}

/// The batched requests of a record name nothing under a key of group -4 or below.
pub proof fn lemma_rows_name_none(kind: SubmittedAs, load: StepId, k: ItemKey)
    requires
        batched_requests_of_kind(kind).names(load).contains_key(k),
    ensures
        k.group > -4,
{
    match batched_requests_of_kind(kind) {
        InvocationBatch::Tokens(b) => lemma_frame_key(b, load, k),
        InvocationBatch::Last(r) => lemma_last_step_names(r, load),
    }
}

/// At a point where the names of the batched requests give a target, the submitted names give the
/// same one.
proof fn lemma_target_kept(
    e: LeafEnv,
    names: Names,
    load: StepId,
    kind: SubmittedAs,
    prev: Seq<StepId>,
    t: TargetName,
    q: Point,
)
    requires
        e.names == batched_requests_of_kind(kind).names(load),
        names_over(names, kind, e.names, prev),
        target_id(e.mem, e.args, e.names, t, q) is Some,
        kind is Tokens ==> e.rows && names_no_step_before(e, t, q),
    ensures
        target_id(e.mem, e.args, names, t, q) == target_id(e.mem, e.args, e.names, t, q),
{
    let k = ItemKey {
        group: eval_affine(e.mem, e.args, q, t.group)->0,
        index: eval_affine(e.mem, e.args, q, t.index)->0,
    };
    assert(e.names.contains_key(k));
    lemma_rows_name_none(kind, load, k);
    lemma_kept_agree(names, kind, e.names, prev, k);
}

/// **A client's fact that holds under the names of the batched requests holds under the submitted
/// names.** At a point that named a kept output, the names of the batched requests would give no
/// target, and the check refuses such a point.
pub proof fn lemma_leaf_kept(
    e: LeafEnv,
    names: Names,
    load: StepId,
    kind: SubmittedAs,
    prev: Seq<StepId>,
    a: MemAssert,
)
    requires
        e.names == batched_requests_of_kind(kind).names(load),
        names_over(names, kind, e.names, prev) && (kind is Tokens ==> e.rows),
        leaf_fact_ok(e, a),
    ensures
        leaf_fact_ok(LeafEnv { names, ..e }, a),
{
    reveal(leaf_fact_ok);
    let e2 = LeafEnv { names, ..e };
    if let MemAssert::Stores { view, target } = a {
        assert forall|q: Point| #[trigger]
            in_box(e2.args, q, view.rank, view.bounds) implies leaf_point_ok(
            e2,
            view,
            target,
            q,
        ) by {
            assert(in_box(e.args, q, view.rank, view.bounds));
            assert(leaf_point_ok(e, view, target, q));
            if guards_hold(e.mem, e.args, q, view.guards) {
                lemma_target_kept(e, names, load, kind, prev, target, q);
            }
        }
    }
}

/// The same for a fact that names a step of an earlier record.
pub proof fn lemma_carried_kept(
    e: LeafEnv,
    names: Names,
    load: StepId,
    kind: SubmittedAs,
    prev: Seq<StepId>,
    a: MemAssert,
)
    requires
        e.names == batched_requests_of_kind(kind).names(load),
        names_over(names, kind, e.names, prev) && (kind is Tokens ==> e.rows),
        leaf_carried(e, batched_requests_of_kind(kind), a),
    ensures
        leaf_carried(LeafEnv { names, ..e }, batched_requests_of_kind(kind), a),
{
    reveal(leaf_carried);
    let e2 = LeafEnv { names, ..e };
    if let MemAssert::Stores { view, target } = a {
        let q = choose|q: Point| #[trigger]
            leaf_earlier(e, view, target, batched_requests_of_kind(kind), q);
        lemma_target_kept(e, names, load, kind, prev, target, q);
        assert(leaf_earlier(e2, view, target, batched_requests_of_kind(kind), q));
    }
}

// ---------------------------------------------------------------- The list
/// **If no earlier record wrote kept outputs, the list is empty**, so a deployment whose plans keep
/// nothing uses only the names of its batched requests.
pub proof fn lemma_none_written(kinds: Seq<SubmittedAs>, writes: spec_fn(int) -> bool, q: int)
    requires
        forall|j: int| 0 <= j < q ==> !#[trigger] writes(j),
    ensures
        kept_before(kinds, writes, q) == Seq::<StepId>::empty(),
    decreases q,
{
    if q > 0 {
        assert(!writes(q - 1));
        lemma_none_written(kinds, writes, q - 1);
    }
}

/// A batch picks nothing if none of its first `n` batched requests gives an output.
proof fn lemma_picks_none(bt: Batch, n: int)
    requires
        0 <= n <= bt.requests@.len(),
        forall|s: int| 0 <= s < n ==> (#[trigger] bt.requests@[s]).emit_count() == 0,
    ensures
        bt.output_steps_before(n) == Seq::<StepId>::empty(),
    decreases n,
{
    if n > 0 {
        assert(bt.requests@[n - 1].emit_count() == 0);
        lemma_picks_none(bt, n - 1);
        bt.lemma_given_len(n - 1);
        assert(bt.output_steps_before(n) =~= Seq::<StepId>::empty());
    }
}

/// **A record that writes the kept outputs and gives none leaves an empty list**, not that of an
/// older record: the older outputs are still in memory but have no name.
pub(crate) proof fn lemma_no_pick_leaves_none(
    kinds: Seq<SubmittedAs>,
    writes: spec_fn(int) -> bool,
    q: int,
    bt: Batch,
)
    requires
        0 <= q < kinds.len() && kinds[q] == SubmittedAs::Tokens(bt) && writes(q),
        forall|s: int|
            0 <= s < bt.requests@.len() ==> (#[trigger] bt.requests@[s]).emit_count() == 0,
    ensures
        kept_before(kinds, writes, q + 1) == Seq::<StepId>::empty(),
{
    lemma_picks_none(bt, bt.requests@.len() as int);
}

/// Every step of the record's batched requests is below `n`.
#[verifier::opaque]
pub open spec fn steps_below(kind: SubmittedAs, n: nat) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> bt.wf() && forall|s: StepId| #[trigger]
        batch_steps(bt.den(), bt.den().len() as int).contains(s) ==> s.0 < n
}

/// What a batch picks are steps that it runs.
proof fn lemma_picks_below(bt: Batch, m: int, n: nat)
    requires
        steps_below(SubmittedAs::Tokens(bt), n),
        0 <= m <= bt.requests@.len(),
    ensures
        forall|i: int|
            0 <= i < bt.output_steps_before(m).len() ==> (#[trigger] bt.output_steps_before(m)[i]).0
                < n,
    decreases m,
{
    if m > 0 {
        lemma_picks_below(bt, m - 1, n);
        let s = m - 1;
        reveal(steps_below);
        bt.lemma_batch();
        bt.lemma_given(s);
        let (old, new) = (bt.output_steps_before(s), bt.given(s));
        assert forall|i: int| 0 <= i < bt.output_steps_before(m).len() implies (
        #[trigger] bt.output_steps_before(m)[i]).0 < n by {
            if i < old.len() {
                assert(bt.output_steps_before(m)[i] == old[i]);
            } else {
                let j = i - old.len();
                assert(bt.output_steps_before(m)[i] == new[j]);
                lemma_output_runs(bt, s, j);
                lemma_batch_token_names(bt.den(), StepId(0), s, bt.requests@[s].emit_first() + j);
            }
        }
    }
}

/// **Each kept output belongs to a step that an earlier record runs**, so its name is a step of the
/// run.
pub proof fn lemma_kept_ran(kinds: Seq<SubmittedAs>, writes: spec_fn(int) -> bool, q: int, n: nat)
    requires
        forall|j: int| 0 <= j < q ==> steps_below(#[trigger] kinds[j], n),
    ensures
        forall|i: int|
            0 <= i < kept_before(kinds, writes, q).len() ==> (#[trigger] kept_before(
                kinds,
                writes,
                q,
            )[i]).0 < n,
    decreases q,
{
    if q > 0 {
        assert(steps_below(kinds[q - 1], n));
        if !writes(q - 1) {
            lemma_kept_ran(kinds, writes, q - 1, n);
            assert(kept_before(kinds, writes, q) == kept_before(kinds, writes, q - 1));
        } else if let SubmittedAs::Tokens(bt) = kinds[q - 1] {
            lemma_picks_below(bt, bt.requests@.len() as int, n);
            assert(kept_before(kinds, writes, q) == bt.output_steps_before(
                bt.requests@.len() as int,
            ));
        } else {
            assert(kept_before(kinds, writes, q) == Seq::<StepId>::empty());
        }
    }
}

} // verus!
