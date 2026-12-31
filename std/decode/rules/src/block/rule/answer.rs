//! **An explained block, in the block rule's own terms** (`lemma_rounds_explained`).
//! `explains_output` (`coral_spec::model::explanation`) says of output `i` that one history of
//! steps and one valuation stand behind it, and names no rule. For this rule the outputs are the
//! blocks of the rounds, and it says: every round up to `i` is `unmask` of the logits that it
//! computed, on the whole prompt and on the very block that the round before it left
//! (`round_explained`); a place that was filled keeps its token; and each round fills as many
//! places as its schedule asks.
//!
//! The proof is that of a run's rounds (`lemma_round`, `lemma_tokens_kept`), on a run made from the
//! explanation: its steps and its values from outside.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::lemma_window_after;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    explains_output, is_first_output_step, next_step, one_history, own_values,
};
use coral_spec::model::explanation::{SeededRequest, OutputExplanation, Reference};
use coral_spec::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{edge_chain, input_value, keeps_parents};
use coral_spec::execution::run::SessionId;

verus! {

/// The block that output `j` holds, as numbers.
// verus-lint: allow(no-new-open-spec): one lookup, which the statement below reads
pub open spec fn block_of_output(cx: CodecEnv, y: Seq<TensorDataV>, j: int) -> Tensor {
    y[j].meaning(cx)->0
}

/// The block that round `j` starts from: output `j - 1`, or a block of masks.
// verus-lint: allow(no-new-open-spec): one case for the first round, one for a later one
pub open spec fn output_before(
    p: BlockParams,
    cx: CodecEnv,
    y: Seq<TensorDataV>,
    j: int,
) -> Tensor {
    if j == 0 {
        all_masks(p.unmask.block, p.unmask.mask)
    } else {
        block_of_output(cx, y, j - 1)
    }
}

/// **Round `j` is the model's**: output `j` is `unmask` of the logits that the explanation has at
/// that round's step, on the whole prompt of the request and the block that output `j - 1` holds
/// (all masks at the first round).
#[verifier::opaque]
pub open spec fn round_explained(
    m: Reference,
    p: BlockParams,
    q: ReqInput,
    y: Seq<TensorDataV>,
    x: OutputExplanation,
    j: int,
) -> bool {
    let logits = ValueId {
        step: x.steps[j],
        node: derive(m.graph, m.cert).nodes[p.emit].inputs[0].source,
    };
    &&& y[j].meaning(m.sem.codecs) is Some && x.env.contains_key(logits)
    &&& unmask_exact(
        p.unmask,
        ok_value(x.env[logits]),
        padded(ids_attrs(p), prompt_values(m.sem.codecs, q)) + output_before(p, m.sem.codecs, y, j),
    ) == Some(block_of_output(m.sem.codecs, y, j))
}

/// **Every round up to `i` is the model's, a filled place keeps its token in each later round, and
/// each round meets its schedule**, in one explanation.
#[verifier::opaque]
pub open spec fn rounds_explained(
    m: Reference,
    p: BlockParams,
    q: ReqInput,
    y: Seq<TensorDataV>,
    x: OutputExplanation,
    i: nat,
) -> bool {
    let cx = m.sem.codecs;
    &&& forall|j: int| 0 <= j <= i ==> #[trigger] round_explained(m, p, q, y, x, j)
    &&& forall|j: int, k: int|
        0 <= j <= k <= i ==> keeps(
            p.unmask.mask,
            #[trigger] block_of_output(cx, y, j),
            #[trigger] block_of_output(cx, y, k),
        )
    &&& forall|j: int|
        0 <= j <= i ==> p.unmask.schedule[j] <= filled(
            p.unmask.mask,
            #[trigger] block_of_output(cx, y, j),
        )
}

/// A run made from an explanation: its steps and values from outside, over the deployment `d`,
/// whose graph and rewrite are the reference's.
spec fn run_of_answer(m: Reference, d: Deployment, x: OutputExplanation) -> Served {
    let any: Run = arbitrary();
    Served {
        sem: m.sem,
        d,
        r: Run { step_graph: x.step_graph, ingress: x.ingress, weights: m.weights, ..any },
        m: Map::empty(),
    }
}

/// The request of an answer, whose first round is step `s`.
spec fn spec_of(q: SeededRequest, s: StepId) -> ReqSpec {
    ReqSpec { input: q.input, resolved_seed: q.seed, base: 0, first_out: s.0, own: ISet::empty() }
}

/// The valuation of an explanation explains that run, and the rule's parameters match the graph
/// there.
proof fn lemma_answer_valued(m: Reference, d: Deployment, p: BlockParams, x: OutputExplanation)
    requires
        block_params_ok(d, m.sem.policy, p) && d.reference_graph == m.graph && d.cert == m.cert,
        explains(
            EvaluationContext {
                operator_graph: derive(m.graph, m.cert),
                step_graph: x.step_graph,
                policy: m.sem.policy,
                codecs: m.sem.codecs,
                ingress: x.ingress,
                weights: m.weights,
            },
            ISet::empty(),
            x.env,
        ),
    ensures
        (Valued { w: run_of_answer(m, d, x), p, env: x.env }).ok(),
{
    let w = run_of_answer(m, d, x);
    let (world, taint) = (evaluation_context_of(w.sem, w.d, w.r), run_taint(w.sem, w.d, w.r));
    assert forall|id: ValueId| #[trigger] x.env.contains_key(id) implies node_ok(
        world,
        taint,
        x.env,
        id,
    ) by {
        assert(node_ok(world, ISet::empty(), x.env, id));
    }
    reveal(Valued::ok);
}

/// The steps of an explanation are one chain of rounds.
proof fn lemma_answer_chain(
    m: Reference,
    d: Deployment,
    p: BlockParams,
    q: SeededRequest,
    i: nat,
    x: OutputExplanation,
)
    requires
        one_history(derive(m.graph, m.cert), round_links(p.prompt_node, p.emit), q.input, i, x),
    ensures
        one_chain(run_of_answer(m, d, x).r, x.steps[0].0, x.steps),
        x.steps.len() == i + 1 && parent(x.step_graph, x.steps[0], round_edge()) is None,
        window_steps(x.step_graph, x.steps[0], whole_prompt()) == x.input && x.input.len()
            == input_tokens(q.input).len(),
{
    let l = round_links(p.prompt_node, p.emit);
    reveal(one_history);
    reveal(round_links);
    reveal(is_first_output_step);
    let s = x.steps[0];
    assert(window_steps(x.step_graph, s, whole_prompt()) == x.input) by {
        match parent(x.step_graph, s, prompt_edge()) {
            Some(last) => {
                lemma_window_after(x.step_graph, prompt_edge(), s, last);
            },
            None => {
                reveal_with_fuel(depth, 1);
                assert(window_steps(x.step_graph, s, whole_prompt()) =~= x.input);
            },
        }
    }
    assert(one_chain(run_of_answer(m, d, x).r, s.0, x.steps)) by {
        reveal(one_chain);
        assert forall|j: int| 0 <= j < x.steps.len() implies is_round(
            run_of_answer(m, d, x).r,
            #[trigger] x.steps[j],
        ) && (j > 0 ==> next_round(run_of_answer(m, d, x).r, x.steps[j], x.steps[j - 1])) by {
            if j > 0 {
                assert(next_step(l, x.step_graph, x.steps[j], x.steps[j - 1]));
                reveal(next_step);
                reveal(keeps_parents);
                assert(l.kept[0] == prompt_edge());
            }
        }
    }
}

/// The valuation names the block of each round up to `i`, and the tokens of the prompt: each round
/// was computed from them.
proof fn lemma_answer_names(v: Valued, steps: Seq<StepId>, j: int, i: int)
    requires
        v.ok(),
        one_chain(v.w.r, steps[0].0, steps),
        0 <= j <= i < steps.len(),
        v.good(steps[i], v.p.emit),
    ensures
        v.good(steps[j], v.p.emit) && v.good(steps[j], v.p.ids_node),
    decreases i - j,
{
    reveal(one_chain);
    let (s, d, r) = (steps[i], v.w.d, v.w.r);
    assert(is_round(r, s));
    lemma_unmask_read(v, s);
    if j < i {
        reveal(Valued::ok);
        reveal(shape_ok);
        reveal(ids_shape);
        let id = ValueId { step: s, node: v.p.ids_node };
        lemma_plain_node(d.reference_graph, d.cert, v.p.ids_node);
        lemma_ids_inputs(v, s);
        lemma_computed(evaluation_context_of(v.w.sem, d, r), run_taint(v.w.sem, d, r), v.env, id);
        let ids = input_ids(optimized_graph(d), r.step_graph, id);
        assert(next_round(r, steps[i], steps[i - 1]));
        assert(ids[1][0] == ValueId { step: steps[i - 1], node: v.p.emit });
        assert(v.good(steps[i - 1], v.p.emit));
        lemma_answer_names(v, steps, j, i - 1);
    }
}

/// The first round comes after the whole prompt, each token of which is the request's.
proof fn lemma_answer_prompt(
    m: Reference,
    d: Deployment,
    p: BlockParams,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    x: OutputExplanation,
)
    requires
        (Valued { w: run_of_answer(m, d, x), p, env: x.env }).ok(),
        (Valued { w: run_of_answer(m, d, x), p, env: x.env }).good(x.steps[0], p.ids_node),
        rule.links == round_links(p.prompt_node, p.emit),
        own_values(derive(m.graph, m.cert), m.sem.codecs, rule, q, y, x),
        window_steps(x.step_graph, x.steps[0], whole_prompt()) == x.input && x.input.len()
            == input_tokens(q.input).len(),
    ensures
        reads_prompt(run_of_answer(m, d, x), p, q.input, x.steps[0]),
{
    let w = run_of_answer(m, d, x);
    let v = Valued { w, p, env: x.env };
    let (s, ws) = (x.steps[0], x.input);
    reveal(Valued::ok);
    reveal(shape_ok);
    reveal(ids_shape);
    reveal(own_values);
    reveal(round_links);
    reveal(reads_prompt);
    let id = ValueId { step: s, node: p.ids_node };
    lemma_plain_node(w.d.reference_graph, w.d.cert, p.ids_node);
    lemma_plain_node(w.d.reference_graph, w.d.cert, p.prompt_node);
    lemma_ids_inputs(v, s);
    lemma_computed(evaluation_context_of(w.sem, w.d, w.r), run_taint(w.sem, w.d, w.r), x.env, id);
    let ids = input_ids(optimized_graph(w.d), w.r.step_graph, id);
    assert forall|j: int| #![trigger ws[j]] 0 <= j < ws.len() implies w.r.ingress.contains_key(
        ValueId { step: ws[j], node: p.prompt_node },
    ) && input_tokens(q.input)[j].meaning(w.sem.codecs) == Some(
        w.r.ingress[ValueId { step: ws[j], node: p.prompt_node }],
    ) by {
        let u = ValueId { step: ws[j], node: p.prompt_node };
        assert(ids[0][j] == u);
        assert(x.env.contains_key(ids[0][j]));
        assert(u == input_value(rule.links, x.input[j]));
        assert(node_ok(
            evaluation_context_of(w.sem, w.d, w.r),
            run_taint(w.sem, w.d, w.r),
            x.env,
            u,
        ));
    }
}

/// **An explained output of the block rule is a round of the model, and so is every round before
/// it.** `d` is the deployment that the rule was checked against.
pub proof fn lemma_rounds_explained(
    m: Reference,
    d: Deployment,
    p: BlockParams,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    at: (nat, OutputExplanation),
)
    requires
        explains_output(m, rule, q, y, at.0, at.1),
        block_params_ok(d, m.sem.policy, p) && d.reference_graph == m.graph && d.cert == m.cert,
        rule.links == round_links(p.prompt_node, p.emit),
        at.0 < y.len() <= rounds(p),
    ensures
        rounds_explained(m, p, q.input, y, at.1, at.0),
{
    let (i, x) = at;
    let (w, r, cx) = (run_of_answer(m, d, x), spec_of(q, x.steps[0]), m.sem.codecs);
    let v = Valued { w, p, env: x.env };
    reveal(explains_output);
    assert(rule.links.output == p.emit && rule.links.first_stage == round_stage()) by {
        reveal(round_links);
    }
    lemma_answer_valued(m, d, p, x);
    lemma_answer_chain(m, d, p, q, i, x);
    lemma_attrs_wf(v);
    assert(v.good(x.steps[i as int], p.emit));
    lemma_answer_names(v, x.steps, 0, i as int);
    lemma_answer_prompt(m, d, p, rule, q, y, x);
    assert(starts_ok(w, p, r)) by {
        reveal(one_chain);
        assert(is_round(w.r, x.steps[0]));
    }
    // The valuation's block of each round is the output that the client's answer has for it.
    assert forall|j: int| 0 <= j <= i implies y[j].meaning(cx) == Some(
        #[trigger] block_at(p, x.env, x.steps[j]),
    ) by {
        lemma_answer_names(v, x.steps, j, i as int);
        assert(x.env.contains_key(ValueId { step: x.steps[j], node: rule.links.output }));
    }
    assert forall|j: int| 0 <= j < x.steps.len() implies #[trigger] round_served(
        w,
        p,
        q.input,
        x.env,
        x.steps,
        j,
    ) by {
        lemma_answer_names(v, x.steps, j, i as int);
        lemma_chain_reads(w, p, r, x.steps, j);
        lemma_round(v, r, x.steps, j);
    }
    reveal(rounds_explained);
    assert forall|j: int| 0 <= j <= i implies #[trigger] round_explained(
        m,
        p,
        q.input,
        y,
        x,
        j,
    ) by {
        assert(round_served(w, p, q.input, x.env, x.steps, j));
        reveal(round_served);
        reveal(round_explained);
        assert(y[j].meaning(cx) == Some(block_at(p, x.env, x.steps[j])));
        if j > 0 {
            assert(y[j - 1].meaning(cx) == Some(block_at(p, x.env, x.steps[j - 1])));
        }
        lemma_answer_names(v, x.steps, j, i as int);
        lemma_logits_named(v, x.steps[j]);
    }
    assert forall|j: int, k: int| 0 <= j <= k <= i implies keeps(
        p.unmask.mask,
        #[trigger] block_of_output(cx, y, j),
        #[trigger] block_of_output(cx, y, k),
    ) by {
        lemma_tokens_kept(v, q.input, x.steps, j, k);
        assert(y[j].meaning(cx) == Some(block_at(p, x.env, x.steps[j])) && y[k].meaning(cx) == Some(
            block_at(p, x.env, x.steps[k]),
        ));
    }
    assert forall|j: int| 0 <= j <= i implies p.unmask.schedule[j] <= filled(
        p.unmask.mask,
        #[trigger] block_of_output(cx, y, j),
    ) by {
        lemma_tokens_kept(v, q.input, x.steps, j, j);
        assert(y[j].meaning(cx) == Some(block_at(p, x.env, x.steps[j])));
    }
}

/// If the valuation has the block of a round, it has the round's logits too.
proof fn lemma_logits_named(v: Valued, s: StepId)
    requires
        v.ok(),
        v.good(s, v.p.emit),
    ensures
        v.env.contains_key(
            ValueId { step: s, node: optimized_graph(v.w.d).nodes[v.p.emit].inputs[0].source },
        ),
{
    let (d, r) = (v.w.d, v.w.r);
    lemma_unmask_inputs(v, s);
    reveal(Valued::ok);
    reveal(shape_ok);
    reveal(emit_shape);
    let id = ValueId { step: s, node: v.p.emit };
    lemma_computed(evaluation_context_of(v.w.sem, d, r), run_taint(v.w.sem, d, r), v.env, id);
    assert(input_ids(optimized_graph(d), r.step_graph, id)[0][0] == ValueId {
        step: s,
        node: optimized_graph(d).nodes[v.p.emit].inputs[0].source,
    });
}

} // verus!
