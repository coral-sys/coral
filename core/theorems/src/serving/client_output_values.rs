//! **What the claim says of the value of a token in a client's output**
//! (`lemma_release_client_output_values_ok`), for every decode rule: it is the value of the rule's
//! output node at its step, and right there in the graph (`node_ok`). That the node's operator
//! accepts it on the step's own inputs is `lemma_accepted`, for a reader who knows two things more
//! that the claim does not say: that the step is no padding, and that the node is an operator's and
//! no input or weight. It follows from `release_claim`: a client's tokens are of outputs that the
//! run emitted (`segments_ok`), and the claim explains those by one valuation of the graph
//! (`serve_holds`).
//!
//! It holds under the claim's own two conditions, the execution assumptions
//! (`execution_assumptions`) and the kernel assumption (`kernel_assumption`), and only of an output
//! that was computed from no faulted and no missed value (`clean`). `emitted` is what the server
//! wrote down as read: that the host read these bytes is no line of the claim, and is not needed
//! here.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::model::eval::{Env, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{all_ok, clean, explains, node_ok, ok_value, ok_values};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{input_ids, is_pad};
use coral_spec::model::graph::{StepId, ValueId};
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    gave, read_run, rule_run, request_id_of_attempt, runs_after, segment_ok, segments_ok,
    client_output_valid_in_trace, client_output_valid, output_has_token, output_tokens_in_order,
    tokens_placed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{kernel_assumption, run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
#[cfg(verus_keep_ghost)]
use super::segments::{lemma_given_at, lemma_segment_at};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{giving_steps, segment_of};
use coral_spec::execution::session::{ClaimRule, SessionTrace};
use coral_spec::serving::session::{Segment, ClientOutput};
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_taint, evaluation_context_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// `out` is the value that `env` has of the rule's output node at step `s`, if that was computed
/// from no faulted and no missed value; and the value is right there in the graph (`node_ok`): at
/// an operator's node, one that the operator accepts on the step's inputs (`lemma_accepted`).
#[verifier::opaque]
pub open spec fn output_valued(
    w: Served,
    l: LinksV,
    env: Env,
    s: StepId,
    out: TensorDataV,
) -> bool {
    let (world, taint, v) = (
        evaluation_context_of(w.sem, w.d, w.r),
        run_taint(w.sem, w.d, w.r),
        ValueId { step: s, node: l.output },
    );
    clean(world, taint, v) ==> env.contains_key(v) && env[v] is Ok && TensorDataV::meaning(
        out,
        w.sem.codecs,
    ) == Some(ok_value(env[v])) && node_ok(world, taint, env, v)
}

/// What `rule` emitted to the client of request `q`, whose later runs are `again`, is tokens of the
/// outputs of its segments, and each of these outputs is as `output_valued` says at the step that
/// gave it.
#[verifier::opaque]
pub open spec fn client_output_valued(
    w: Served,
    rule: ClaimRule,
    env: Env,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
) -> bool {
    x.chunks.len() > 0 || x.done ==> w.m.contains_key(q) && exists|
        segs: Seq<Segment>,
        outs: Seq<TensorDataV>,
    | #[trigger]
        segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (rule.cut)(
            w.m[q].input,
            x,
            outs,
        ) && forall|i: int|
            0 <= i < outs.len() ==> output_valued(
                w,
                rule.links,
                env,
                #[trigger] giving_steps(segs)[i],
                outs[i],
            )
}

/// The tensor starts with a token: a word from 0 on, that a signed word of 8 bytes can hold.
#[verifier::opaque]
pub open spec fn is_token(out: Tensor) -> bool {
    out.len() > 0 && 0real <= out[0] < 9223372036854775808real
}

/// **Each token that the run emitted was computed from no faulted and no missed value.**
#[verifier::opaque]
pub open spec fn emitted_clean(w: Served) -> bool {
    forall|k: int|
        0 <= k < w.r.emitted.len() && is_token((#[trigger] w.r.emitted[k]).out) ==> clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_taint(w.sem, w.d, w.r),
            w.r.emitted[k].value,
        )
}

/// `client_output_valued`, and **no token among those outputs was computed from a value that
/// faulted or missed**: so each of them has the value that the graph gives it.
#[verifier::opaque]
pub open spec fn client_output_clean(
    w: Served,
    rule: ClaimRule,
    env: Env,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
) -> bool {
    x.chunks.len() > 0 || x.done ==> w.m.contains_key(q) && exists|
        segs: Seq<Segment>,
        outs: Seq<TensorDataV>,
    | #[trigger]
        segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (rule.cut)(
            w.m[q].input,
            x,
            outs,
        ) && forall|i: int|
            0 <= i < outs.len() ==> {
                let v = ValueId { step: #[trigger] giving_steps(segs)[i], node: rule.links.output };
                &&& output_valued(w, rule.links, env, v.step, outs[i])
                &&& (TensorDataV::meaning(outs[i], w.sem.codecs) matches Some(t) && is_token(t))
                    ==> clean(evaluation_context_of(w.sem, w.d, w.r), run_taint(w.sem, w.d, w.r), v)
            }
}

/// `client_output_clean`, where each emitted token is clean.
pub proof fn lemma_client_output_clean(
    w: Served,
    rule: ClaimRule,
    env: Env,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
)
    requires
        client_output_valued(w, rule, env, again, q, x) && emitted_clean(w),
    ensures
        client_output_clean(w, rule, env, again, q, x),
{
    reveal(client_output_valued);
    reveal(client_output_clean);
    reveal(emitted_clean);
    if x.chunks.len() > 0 || x.done {
        let (segs, outs) = choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
            segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (
            rule.cut)(w.m[q].input, x, outs) && forall|i: int|
                0 <= i < outs.len() ==> output_valued(
                    w,
                    rule.links,
                    env,
                    #[trigger] giving_steps(segs)[i],
                    outs[i],
                );
        assert forall|i: int|
            0 <= i < outs.len() && (TensorDataV::meaning(outs[i], w.sem.codecs) matches Some(t)
                && is_token(t)) implies clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_taint(w.sem, w.d, w.r),
            ValueId { step: #[trigger] giving_steps(segs)[i], node: rule.links.output },
        ) by {
            let _p = lemma_given_at(w, rule, q, again, segs, outs, i as nat);
            reveal(gave);
        }
    }
}

/// An output that the run gave is as `output_valued` says, in a valuation that explains the run and
/// names every emission's value.
proof fn lemma_output_valued(w: Served, l: LinksV, env: Env, s: StepId, out: TensorDataV)
    requires
        gave(w, l, s, out),
        explains(evaluation_context_of(w.sem, w.d, w.r), run_taint(w.sem, w.d, w.r), env),
        forall|k: int|
            #![trigger w.r.emitted[k]]
            0 <= k < w.r.emitted.len() ==> env.contains_key(w.r.emitted[k].value) && (clean(
                evaluation_context_of(w.sem, w.d, w.r),
                run_taint(w.sem, w.d, w.r),
                w.r.emitted[k].value,
            ) ==> env[w.r.emitted[k].value] == coral_spec::model::eval::Outcome::Ok(
                w.r.emitted[k].out,
            )),
    ensures
        output_valued(w, l, env, s, out),
{
    reveal(gave);
    reveal(output_valued);
}

/// **Every clean emitted token has its value in the graph**: one valuation explains the run, and
/// every client was given tokens of outputs that are right there (`node_ok`): with
/// `lemma_accepted`, one that the output node's operator accepts on that step's inputs. It asks the
/// claim and its two conditions, and names no decode rule.
pub proof fn lemma_release_client_output_values_ok(t: SessionTrace, w: Served) -> (env: Env)
    requires
        release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
    ensures
        explains(
            evaluation_context_of(t.opened.sem, t.opened.d, read_run(t, w).r),
            run_taint(t.opened.sem, t.opened.d, read_run(t, w).r),
            env,
        ),
        forall|q: ReqId| #[trigger]
            t.client_outputs.contains_key(q) ==> {
                let k = t.asked[q].rule.0 as int;
                t.asked.contains_key(q) && t.opened.rules.contains_key(k) && client_output_valued(
                    rule_run(t, w, k),
                    t.opened.rules[k],
                    env,
                    runs_after(t, q),
                    q,
                    t.client_outputs[q],
                )
            },
{
    let (sem, d, r) = (t.opened.sem, t.opened.d, read_run(t, w).r);
    assert(run_serves(t, w)) by {
        reveal(release_claim);
    }
    assert(w.sem == sem && w.d == d) by {
        reveal(run_of);
    }
    reveal(run_serves);
    reveal(serve_holds);
    let env = choose|env: Env| #[trigger]
        explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), env) && forall|k: int|
            #![trigger r.emitted[k]]
            0 <= k < r.emitted.len() ==> env.contains_key(r.emitted[k].value) && (clean(
                evaluation_context_of(sem, d, r),
                run_taint(sem, d, r),
                r.emitted[k].value,
            ) ==> env[r.emitted[k].value] == coral_spec::model::eval::Outcome::Ok(
                r.emitted[k].out,
            ));
    assert forall|q: ReqId| #[trigger] t.client_outputs.contains_key(q) implies {
        let k = t.asked[q].rule.0 as int;
        t.asked.contains_key(q) && t.opened.rules.contains_key(k) && client_output_valued(
            rule_run(t, w, k),
            t.opened.rules[k],
            env,
            runs_after(t, q),
            q,
            t.client_outputs[q],
        )
    } by {
        assert(client_output_valid_in_trace(t, w, q));
        let (k, x) = (t.asked[q].rule.0 as int, t.client_outputs[q]);
        lemma_client_output_valued(
            rule_run(t, w, k),
            t.opened.rules[k],
            env,
            runs_after(t, q),
            q,
            x,
        );
    }
    env
}

/// The same of one client.
proof fn lemma_client_output_valued(
    w: Served,
    rule: ClaimRule,
    env: Env,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
)
    requires
        client_output_valid(w, rule, again, q, x),
        explains(evaluation_context_of(w.sem, w.d, w.r), run_taint(w.sem, w.d, w.r), env),
        forall|k: int|
            #![trigger w.r.emitted[k]]
            0 <= k < w.r.emitted.len() ==> env.contains_key(w.r.emitted[k].value) && (clean(
                evaluation_context_of(w.sem, w.d, w.r),
                run_taint(w.sem, w.d, w.r),
                w.r.emitted[k].value,
            ) ==> env[w.r.emitted[k].value] == coral_spec::model::eval::Outcome::Ok(
                w.r.emitted[k].out,
            )),
    ensures
        client_output_valued(w, rule, env, again, q, x),
{
    reveal(client_output_valid);
    reveal(client_output_valued);
    if x.chunks.len() > 0 || x.done {
        let (segs, outs) = choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
            segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (
            rule.cut)(w.m[q].input, x, outs);
        assert forall|i: int| 0 <= i < outs.len() implies output_valued(
            w,
            rule.links,
            env,
            #[trigger] giving_steps(segs)[i],
            outs[i],
        ) by {
            let _p = lemma_given_at(w, rule, q, again, segs, outs, i as nat);
            lemma_output_valued(w, rule.links, env, giving_steps(segs)[i], outs[i]);
        }
    }
}

/// For a caller who knows the graph: at a step that is no padding and a node that is an operator's,
/// the operator accepts the value on the step's inputs.
pub proof fn lemma_accepted(w: Served, l: LinksV, env: Env, s: StepId, out: TensorDataV)
    requires
        output_valued(w, l, env, s, out),
        ({
            let (world, taint, v) = (
                evaluation_context_of(w.sem, w.d, w.r),
                run_taint(w.sem, w.d, w.r),
                ValueId { step: s, node: l.output },
            );
            &&& clean(world, taint, v) && !is_pad(world.operator_graph, world.step_graph, s)
            &&& !(
            world.operator_graph.kinds[world.operator_graph.nodes[l.output].op] is ClientInput)
                && !(world.operator_graph.kinds[world.operator_graph.nodes[l.output].op] is Weight)
        }),
    ensures
        ({
            let (world, v) = (
                evaluation_context_of(w.sem, w.d, w.r),
                ValueId { step: s, node: l.output },
            );
            let ids = input_ids(world.operator_graph, world.step_graph, v);
            &&& TensorDataV::meaning(out, w.sem.codecs) matches Some(x) && (w.sem.policy.rel)(
                world.operator_graph.nodes[l.output].op,
                ok_values(env, ids),
                x,
            )
            &&& all_ok(env, ids)
        }),
{
    reveal(output_valued);
}

// ---------------------------------------------------------------- Controls
/// Every output of the run that has the first token that `x` emits is step `s`'s.
spec fn first_word_of(w: Served, l: LinksV, x: ClientOutput, s: StepId) -> bool {
    &&& output_has_token(x, (0int, 0int))
    &&& forall|p: StepId, out: TensorDataV| #[trigger]
        gave(w, l, p, out) && TensorDataV::words(out).contains(
            TensorDataV::words(x.chunks[0].data)[0],
        ) ==> p == s
}

/// The output that the first token emitted to the client is of, the step that gave it, and the run
/// whose step that is.
proof fn lemma_first_word(
    w: Served,
    rule: ClaimRule,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
) -> (r: (int, ReqId))
    requires
        output_has_token(x, (0int, 0int)),
        segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs),
    ensures
        0 <= r.0 < outs.len() && gave(w, rule.links, giving_steps(segs)[r.0], outs[r.0]),
        r.1 == request_id_of_attempt(q, again, segs[segment_of(segs, r.0 as nat)].run)
            && w.m.contains_key(r.1) && w.m[r.1].own.contains(giving_steps(segs)[r.0]),
        TensorDataV::words(outs[r.0]).contains(TensorDataV::words(x.chunks[0].data)[0]),
{
    reveal(output_tokens_in_order);
    reveal(tokens_placed);
    let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
        tokens_placed(x, outs, from);
    let at = from((0int, 0int));
    assert(output_has_token(x, (0int, 0int)));
    assert(TensorDataV::words(outs[at.0])[at.1] == TensorDataV::words(x.chunks[0].data)[0]);
    let p = lemma_given_at(w, rule, q, again, segs, outs, at.0 as nat);
    (at.0, p)
}

/// Control: **the server emits a token that the operator refuses**, such as the second best of the
/// right logits: whatever output it is of was given at step `s`, is clean, and is no value that
/// `env` has there.
proof fn control_word_refused(
    w: Served,
    rule: ClaimRule,
    env: Env,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
    s: StepId,
)
    requires
        first_word_of(w, rule.links, x, s),
        clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_taint(w.sem, w.d, w.r),
            ValueId { step: s, node: rule.links.output },
        ),
        forall|out: TensorDataV| #[trigger]
            gave(w, rule.links, s, out) && TensorDataV::words(out).contains(
                TensorDataV::words(x.chunks[0].data)[0],
            ) ==> TensorDataV::meaning(out, w.sem.codecs) != Some(
                ok_value(env[ValueId { step: s, node: rule.links.output }]),
            ),
    ensures
        !client_output_valued(w, rule, env, again, q, x),
{
    reveal(client_output_valued);
    if client_output_valued(w, rule, env, again, q, x) {
        let (segs, outs) = choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
            segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (
            rule.cut)(w.m[q].input, x, outs) && forall|i: int|
                0 <= i < outs.len() ==> output_valued(
                    w,
                    rule.links,
                    env,
                    #[trigger] giving_steps(segs)[i],
                    outs[i],
                );
        let (i, _p) = lemma_first_word(w, rule, again, q, x, segs, outs);
        assert(giving_steps(segs)[i] == s);
        assert(output_valued(w, rule.links, env, giving_steps(segs)[i], outs[i]));
        reveal(output_valued);
    }
}

/// Control: **the server emits the token of another request**: it is of an output that a step of
/// another request gave, and of no other. Another request is one that is neither this one nor a
/// later run of it.
proof fn control_word_of_another_request(
    w: Served,
    rule: ClaimRule,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
    s: StepId,
)
    requires
        first_word_of(w, rule.links, x, s),
        forall|k: nat|
            k <= again.len() ==> !w.m[#[trigger] request_id_of_attempt(q, again, k)].own.contains(
                s,
            ),
    ensures
        !client_output_valid(w, rule, again, q, x),
{
    reveal(client_output_valid);
    if client_output_valid(w, rule, again, q, x) {
        let (segs, outs) = choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
            segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (
            rule.cut)(w.m[q].input, x, outs);
        let (i, _p) = lemma_first_word(w, rule, again, q, x, segs, outs);
        assert(giving_steps(segs)[i] == s);
        let k = lemma_segment_at(w, rule, q, again, segs, outs, i as nat);
        assert(segs[k].run <= again.len()) by {
            reveal(segment_ok);
        }
    }
}

} // verus!
