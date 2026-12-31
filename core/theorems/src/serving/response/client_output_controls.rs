//! Controls of the statement that a client is given, `one_client`, and of three lines of an
//! explanation: servers that each of them refuses. A theorem whose conclusion gets weaker still
//! verifies. So each line here has a planted fault that takes it out.
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_step;
#[cfg(verus_keep_ghost)]
use super::cone::{cone, lemma_holds_cone, output_of};
use coral_spec::model::explanation::{SharedValuation, OutputExplanation, Reference, SeededRequest};
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    answer_by, each_explained, each_explained_on, explains_output, of_history, own_values, part_of,
    explanation_may_read, seen_in, was_answered,
};
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{operator_graph_shape_ok, is_pad};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::derive;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    clean_outputs, giving_steps, one_client, reference_of, client_output_from_segments,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{rule_run, runs_after};
use coral_spec::execution::session::{ClaimRule, SessionTrace};
use coral_spec::serving::session::{ItemV, Segment};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{feed_parent, input_value};
use coral_spec::serving::request::{ReqId, Served};
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Output `i` of the answer `y` that `q` was told by the segments `segs` is clean in the run, and
/// no explanation covers it, whatever the seed.
spec fn output_unexplained(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
) -> bool {
    let k = t.asked[q].rule.0 as int;
    let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
    &&& i < y.len() && clean_outputs(c, rule.links, giving_steps(segs)).contains(i)
    &&& forall|seed: u64, x: OutputExplanation|
        !#[trigger] explains_output(
            reference_of(t.opened),
            rule,
            SeededRequest { input: t.asked[q], seed },
            y,
            i,
            x,
        )
}

/// Control: **a clean word that nothing explains.** Whatever steps and outputs are what this client
/// was told, one of the outputs is clean and has no explanation. `one_client` refuses the server.
/// It could not if it left the steps open, for then no step at all would do; nor if it named no
/// output clean.
proof fn control_clean_word_unexplained(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>)
    requires
        was_answered(items),
        ({
            let k = t.asked[q].rule.0 as int;
            forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                client_output_from_segments(
                    rule_run(t, w, k),
                    t.opened.rules[k],
                    runs_after(t, q),
                    q,
                    t.client_outputs[q],
                    segs,
                    y,
                ) ==> exists|i: nat| #[trigger] output_unexplained(t, w, q, segs, y, i)
        }),
    ensures
        !one_client(t, w, q, items),
{
    if one_client(t, w, q, items) {
        reveal(one_client);
        let k = t.asked[q].rule.0 as int;
        let (rule, c, m) = (t.opened.rules[k], rule_run(t, w, k), reference_of(t.opened));
        let (segs, y) = choose|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
            client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
                && answer_by(
                m,
                rule,
                t.asked[q],
                items,
                y,
                clean_outputs(c, rule.links, giving_steps(segs)),
            );
        assert(client_output_from_segments(
            c,
            rule,
            runs_after(t, q),
            q,
            t.client_outputs[q],
            segs,
            y,
        ));
        let i = choose|i: nat| #[trigger] output_unexplained(t, w, q, segs, y, i);
        reveal(answer_by);
        let seed = choose|seed: u64| #[trigger]
            each_explained(
                m,
                rule,
                SeededRequest { input: t.asked[q], seed },
                y,
                clean_outputs(c, rule.links, giving_steps(segs)),
            ) && ((rule.seed)(t.asked[q]) matches Some(n) ==> seed == n);
        reveal(each_explained);
        let x = choose|x: OutputExplanation| #[trigger]
            explains_output(m, rule, SeededRequest { input: t.asked[q], seed }, y, i, x);
        assert(explains_output(m, rule, SeededRequest { input: t.asked[q], seed }, y, i, x));
    }
}

/// Control: **another word was fed than the client got.** The step of output `j` took a word in
/// from outside, the output was computed from it, and it is not output `j - 1`: the client reads
/// one answer, and the model went on with another.
proof fn control_other_word_fed(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    j: int,
)
    requires
        0 < j < x.steps.len() && !x.input.contains(x.steps[j]) && feed_parent(
            x.step_graph,
            rule.links,
            x.steps[j],
        ) is None,
        x.env.contains_key(input_value(rule.links, x.steps[j])),
        y[j - 1].meaning(m.sem.codecs) != Some(x.ingress[input_value(rule.links, x.steps[j])]),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(own_values);
}

/// Control: **a value of another request's step.** The output was computed from value `v`, whose
/// step took in no token of this prompt, gave no output of this answer and holds no auxiliary input
/// of this request, and which is no weight or what the load made of one.
proof fn control_value_of_another_request(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    v: ValueId,
)
    requires
        x.env.contains_key(v) && !of_history(x, v.step) && !is_pad(
            derive(m.graph, m.cert),
            x.step_graph,
            v.step,
        ),
        !aux_input_step(
            seen_in(derive(m.graph, m.cert), m.sem.codecs, x),
            rule.links,
            q.input,
            v.step,
        ),
        ({
            let st = derive(m.graph, m.cert).stages;
            st[rule.links.input_stage].contains(v.node) || st[rule.links.first_stage].contains(
                v.node,
            ) || st[rule.links.stage].contains(v.node)
        }),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    if explains_output(m, rule, q, y, i, x) {
        assert(explanation_may_read(
            derive(m.graph, m.cert),
            m.sem.codecs,
            rule.links,
            q.input,
            x,
            v,
        ));
    }
}

/// The same of a rule with no kind of value, as every model of words alone has: a step that is none
/// of this history and no padding gave the output nothing.
proof fn control_value_of_another_request_of_words(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    v: ValueId,
)
    requires
        rule.links.aux_input_kinds.len() == 0,
        x.env.contains_key(v) && !of_history(x, v.step) && !is_pad(
            derive(m.graph, m.cert),
            x.step_graph,
            v.step,
        ),
        ({
            let st = derive(m.graph, m.cert).stages;
            st[rule.links.input_stage].contains(v.node) || st[rule.links.first_stage].contains(
                v.node,
            ) || st[rule.links.stage].contains(v.node)
        }),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(aux_input_step);
    control_value_of_another_request(m, rule, q, y, i, x, v);
}

/// Control: **two clients that were given two numbers for one value**, such as a key in a page that
/// both read. Their two explanations are parts of no one valuation, so a run that has
/// `all_clients_on` has no such pair.
proof fn control_two_numbers_for_one_value(
    a: OutputExplanation,
    b: OutputExplanation,
    all: SharedValuation,
    v: ValueId,
)
    requires
        a.env.contains_key(v) && b.env.contains_key(v) && a.env[v] != b.env[v],
    ensures
        !(part_of(a, all) && part_of(b, all)),
{
    reveal(part_of);
}

/// Two explanations, one of output `i` of the outputs `a.y` and one of output `j` of `b.y`, that
/// have the same number for `v`.
spec fn agree_at(m: Reference, a: OutputsOver, b: OutputsOver, i: nat, j: nat, v: ValueId) -> bool {
    exists|x: OutputExplanation, z: OutputExplanation|
        #![trigger explains_output(m, a.rule, a.q, a.y, i, x), explains_output(m, b.rule, b.q, b.y, j, z)]
        explains_output(m, a.rule, a.q, a.y, i, x) && explains_output(m, b.rule, b.q, b.y, j, z)
            && x.env.contains_key(v) && z.env.contains_key(v) && x.env[v] == z.env[v]
}

/// One client's request, the steps that each of its outputs stands on, and the outputs.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost value of a control, erased by plain cargo"))]
ghost struct OutputsOver {
    rule: ClaimRule,
    q: SeededRequest,
    on: spec_fn(nat) -> Seq<StepId>,
    y: Seq<TensorDataV>,
    clean: ISet<nat>,
}

/// Control: **two clients whose words were computed from one value have one number for it**, such
/// as a position of a cached page that both prompts begin with. It holds because each explanation
/// goes over the steps that gave the client its words: over any others, a second client's with the
/// same prompt say, it would not have the value.
proof fn control_one_value_two_clients(
    m: Reference,
    all: SharedValuation,
    a: OutputsOver,
    b: OutputsOver,
    i: nat,
    j: nat,
    v: ValueId,
)
    requires
        operator_graph_shape_ok(derive(m.graph, m.cert)) && derive(
            m.graph,
            m.cert,
        ).padding.pad is None,
        each_explained_on(m, a.rule, a.q, a.on, a.y, a.clean, all) && each_explained_on(
            m,
            b.rule,
            b.q,
            b.on,
            b.y,
            b.clean,
            all,
        ),
        i < a.y.len() && a.clean.contains(i) && i < (a.on)(i).len(),
        j < b.y.len() && b.clean.contains(j) && j < (b.on)(j).len(),
        cone(
            derive(m.graph, m.cert),
            all.step_graph,
            output_of(a.rule.links, (a.on)(i)[i as int]),
        ).contains(v),
        cone(
            derive(m.graph, m.cert),
            all.step_graph,
            output_of(b.rule.links, (b.on)(j)[j as int]),
        ).contains(v),
    ensures
        agree_at(m, a, b, i, j, v),
{
    reveal(each_explained_on);
    reveal(part_of);
    let x = choose|x: OutputExplanation| #[trigger]
        explains_output(m, a.rule, a.q, a.y, i, x) && part_of(x, all) && x.steps == (a.on)(i);
    let z = choose|z: OutputExplanation| #[trigger]
        explains_output(m, b.rule, b.q, b.y, j, z) && part_of(z, all) && z.steps == (b.on)(j);
    lemma_holds_cone(m, a.rule, a.q, a.y, i, x, v);
    lemma_holds_cone(m, b.rule, b.q, b.y, j, z, v);
    assert(x.env[v] == all.env[v] && z.env[v] == all.env[v]);
}

} // verus!
