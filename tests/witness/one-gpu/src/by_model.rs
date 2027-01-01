//! **A caller uses the sentence by the model** (`by_the_callers_own_measure`): from outside the
//! session's crate, and from what `CheckedExecution::answers_by_model` promises alone. It names the
//! model that the session was opened from, asks the session whether its plans only split, copy and
//! join, accepts the rewrites of that form alone, and brings a measure of its own that is far
//! stricter than the library's: where a kernel rounds, nothing but the exact result.
//!
//! Were a definition closed that the promise speaks in, this would not verify: a caller could then
//! have the sentence by the loosest measure alone, which takes any numbers of the right length.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_variables,
        reason = "what only the contract names, erased by plain cargo"
    )
)]
#[cfg(verus_keep_ghost)]
use super::linked::OneOps;
use super::reached::OneExecution;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_session::execution_state::theorem::by_model::{served_model, served_rewriting},
    coral_plan_ir::{
        served_rewrite::{library_of, model_of, rewriting_of},
    },
    coral_runtime_plugin::plugin::serving::gate::Gate,
    coral_spec::execution::plan_verifier::optimized_graph,
    coral_spec::serving::any_relation::{fits, joins_words, judged_by, sem_with, server_computes},
    coral_spec::serving::seen::{from_feed, from_leaf, join_right},
    coral_spec::serving::session::{token_place_of, word_place},
    coral_spec::model::eval::Tensor,
    coral_spec::model::graph::{GraphNodeId, OpId},
    coral_spec::optimization::preservation::exact_in_rel,
    coral_spec::serving::seen::joins::library_joins_tokens,
    coral_theorems::serving::unfed_claim::feeds_nothing,
    coral_spec::serving::response::reference_of,
    coral_spec::execution::session::SessionTrace,
    coral_spec::serving::by_model::{
        semantics_by_name, plain_splits, rewritten, session_by_model, OpName, OperatorLibrary,
        ReferenceModel, Rewriting,
    },
};
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plain_splits::AskedForm;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use vstd::prelude::*;

verus! {

/// The host computes an operator of this name in the session.
#[verifier::opaque]
pub open spec fn host_computes(t: SessionTrace, names: Seq<OpName>, n: OpName) -> bool {
    exists|op: OpId|
        op.0 < names.len() && names[op.0 as int] == n && #[trigger] server_computes(t, op)
}

/// An operator of this name takes in, in the session, a token that a step took on the device
/// (`joins_words`). Of a server without such a step there is none (`lemma_no_join_unfed`).
#[verifier::opaque]
pub open spec fn joins_token(t: SessionTrace, names: Seq<OpName>, n: OpName) -> bool {
    exists|op: OpId| op.0 < names.len() && names[op.0 as int] == n && #[trigger] joins_words(t, op)
}

/// **The caller's measure**: the exact result and no other. Where the model leaves a choice open,
/// where the server itself computes, and where a token goes in that a step took on the device, what
/// `lib` accepts.
pub open spec fn exact_alone(
    t: SessionTrace,
    names: Seq<OpName>,
    lib: OperatorLibrary,
) -> OperatorLibrary {
    OperatorLibrary {
        rel: |n: OpName, ins: Seq<Seq<Tensor>>, x: Tensor|
            (lib.exact)(n, ins) == Some(x) || ((lib.kind)(n) is Discrete || host_computes(
                t,
                names,
                n,
            ) || joins_token(t, names, n)) && (lib.rel)(n, ins, x),
        ..lib
    }
}

/// Where no step takes a token on the device, no operator is measured more loosely for it.
proof fn lemma_no_join_unfed(t: SessionTrace, names: Seq<OpName>, n: OpName)
    requires
        feeds_nothing(t),
    ensures
        !joins_token(t, names, n),
{
    reveal(joins_token);
    reveal(joins_words);
    reveal(token_place_of);
}

/// It fits every session whose reference is the model under the rewrite `x`.
proof fn lemma_exact_alone_fits(
    t: SessionTrace,
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
)
    requires
        reference_of(t.opened) == rewritten(m, lib, x),
        library_joins_tokens(t),
    ensures
        fits(t, rewritten(m, exact_alone(t, m.names + x.added, lib), x).sem.policy.rel),
{
    let names = m.names + x.added;
    let strict = exact_alone(t, names, lib);
    reveal(rewritten);
    let rel = rewritten(m, strict, x).sem.policy.rel;
    assert(rel == semantics_by_name(strict, names).rel);
    assert(t.opened.sem == rewritten(m, lib, x).sem && t.opened.d.reference_graph == rewritten(
        m,
        lib,
        x,
    ).graph);
    assert(t.opened.sem.policy == semantics_by_name(lib, names));
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, y: Tensor|
        #![trigger rel(op, ins, y)]
        server_computes(t, op) && (t.opened.sem.policy.rel)(op, ins, y) implies rel(op, ins, y) by {
        assert(op.0 < names.len());
        assert(host_computes(t, names, names[op.0 as int])) by {
            reveal(host_computes);
        }
    }
    let (own, a) = (sem_with(t.opened.sem, rel), word_place(t.opened));
    assert(join_right(own, t.opened.d, a)) by {
        reveal(join_right);
        reveal(exact_in_rel);
        assert forall|join: GraphNodeId, y: Tensor, i: int, z: Tensor, v: Tensor|
            a.joins.contains(join) && 0 <= i < a.feeds.len() && #[trigger] rel(
                optimized_graph(t.opened.d).nodes[join].op,
                from_feed(a, y, i, z),
                v,
            ) implies rel(optimized_graph(t.opened.d).nodes[join].op, from_leaf(a, z), v) by {
            let op = optimized_graph(t.opened.d).nodes[join].op;
            let served = t.opened.sem.policy.rel;
            assert(served(op, from_feed(a, y, i, z), v));
            assert(served(op, from_leaf(a, z), v));
            assert(joins_token(t, names, names[op.0 as int])) by {
                reveal(joins_words);
                reveal(joins_token);
                assert(joins_words(t, op));
            }
        }
    }
    reveal(fits);
}

/// It is stricter than the library: a result of a rounding operator that is not the exact one is
/// refused, unless the host computed the operator or it took in a token from the device.
proof fn lemma_exact_alone_refuses(
    t: SessionTrace,
    names: Seq<OpName>,
    lib: OperatorLibrary,
    n: OpName,
    ins: Seq<Seq<Tensor>>,
    y: Tensor,
)
    requires
        !((lib.kind)(n) is Discrete) && !host_computes(t, names, n) && !joins_token(t, names, n)
            && (lib.exact)(n, ins) != Some(y),
    ensures
        !(exact_alone(t, names, lib).rel)(n, ins, y),
{
}

/// **What a caller has who opened a session on the model `model` and the plans `data`**, once the
/// session answered that its plans only split, copy and join (`true`): by that model, over the
/// rewrites of that form, and by a measure of its own, the answers of the session are answers of
/// the model.
pub fn by_the_callers_own_measure<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    owner: &OneExecution<'a, P, F, B>,
    model: &ModelData,
    data: &DeploymentData,
    asked: &AskedForm<'_>,
) -> (plain: bool)
    requires
        owner.execution_state().startup().served().model() == *model,
        owner.execution_state().startup().served().raw() == *data,
    ensures
        plain ==> ({
            let t = owner.execution_state().trace(Gate::opened(&owner.gate()).pins);
            let (m, lib) = (
                model_of(*model, t.opened.weights, t.opened.sem.codecs),
                library_of::<OneOps>(),
            );
            let x = rewriting_of(*model, *data);
            let strict = exact_alone(t, m.names + x.added, lib);
            let own = rewritten(m, strict, x).sem.policy.rel;
            &&& fits(t, own)
            &&& session_by_model(judged_by(t, own), m, strict, plain_splits(m, lib, asked.form()))
        }),
{
    let plain = owner.splits_plainly(asked).is_ok();
    owner.answers_by_model(Ghost(asked.form()));
    proof {
        if plain {
            let (s, pins) = (owner.execution_state(), Gate::opened(&owner.gate()).pins);
            let (t, m, lib, x) = (
                s.trace(pins),
                served_model(s, pins),
                library_of::<OneOps>(),
                rewriting_of(*model, *data),
            );
            assert(served_rewriting(s) == x);
            lemma_exact_alone_fits(t, m, lib, x);
            let strict = exact_alone(t, m.names + x.added, lib);
            assert(strict.kind == lib.kind && strict.exact == lib.exact);
            assert(fits(t, rewritten(m, strict, served_rewriting(s)).sem.policy.rel));
        }
    }
    plain
}

} // verus!
