//! **What the claim says of a request's picture, true of this run**: the picture fits its prompt,
//! each of its two places reads the request's own picture and the word behind them none, the places
//! are computed together and with no other, no request reads another's values, and the client's
//! token was computed from its own request alone.
use crate::{data::*, run::*, session::*, steps::*};
use coral_spec::serving::aux_inputs::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::serving::links::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::*;
use coral_spec::serving::request::*;
use coral_spec::execution::run::*;
use coral_spec::execution::run::unfinished_run::*;
use coral_spec::model::value::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_cut_parts, lemma_invocations_floor};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::unfed_claim::{feeds_nothing, lemma_unfed_run};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The prompt and the picture
/// The word of row `i`.
pub open spec fn word(i: int) -> int {
    if i == 0 {
        2
    } else if i == 1 {
        3
    } else {
        1
    }
}

/// A tensor of one byte without a shape has that byte as its one word.
proof fn lemma_one_word(t: TensorDataV)
    requires
        t.codec == byte_format() && t.shape.len() == 0 && t.bytes.len() == 1,
    ensures
        t.count() == 1 && t.words() == seq![t.bytes[0] as int] && t.meaning(sem().codecs) == Some(
            seq![t.bytes[0] as int as real],
        ),
{
    reveal_with_fuel(numel, 1);
    assert(t.count() == 1);
    assert(t.cell(0) =~= seq![t.bytes[0]]);
    assert(t.words() =~= seq![t.bytes[0] as int]);
    assert(Seq::new(t.count(), |i: int| t.words()[i] as real) =~= seq![t.bytes[0] as int as real]);
}

/// The rows of the prompt, and which place of the picture each is.
proof fn lemma_rows(i: int)
    requires
        0 <= i < 3,
    ensures
        input_tokens(request()).len() == 3 && prompt_token_at(request(), i) == word(i),
        input_tokens(request())[i].meaning(sem().codecs) == Some(seq![word(i) as real]),
        place_at(kind(), request(), i) == if i < 2 {
            Some(i as nat)
        } else {
            None
        },
{
    let t = prompt().row(i);
    let n = (prompt().bytes.len() / prompt().rows()) as int;
    assert(n == 3int / 3 && 3int / 3 == 1);
    vstd::arithmetic::mul::lemma_mul_basics(i);
    assert(i * n == i);
    lemma_one_word(t);
}

/// A row that is not there is no place.
proof fn lemma_no_row(i: int)
    requires
        i < 0 || i >= 3,
    ensures
        place_at(kind(), request(), i) is None,
{
}

/// One picture begins, at the first row.
proof fn lemma_begun()
    ensures
        begun(kind(), request(), 0) == 1 && begun(kind(), request(), 1) == 1 && begun(
            kind(),
            request(),
            2,
        ) == 1,
{
    lemma_rows(0);
    lemma_rows(1);
    lemma_rows(2);
    reveal_with_fuel(begun, 5);
}

/// The request has one picture, its second tensor.
proof fn lemma_picture()
    ensures
        count_named(request(), picture_name()) == 1 && value_at(request(), picture_name(), 0)
            == Some(1nat),
        picture().meaning(sem().codecs) == Some(seq![5real, 6real]) && picture().wf() && of_kind(
            kind(),
            request().inputs[1],
        ),
{
    reveal_with_fuel(named_from, 3);
    reveal_with_fuel(nth_named, 3);
    let t = picture();
    reveal_with_fuel(numel, 2);
    assert(t.shape.drop_last() =~= Seq::<nat>::empty());
    assert(t.count() == 2);
    assert(t.cell(0) =~= seq![5u8]);
    assert(t.cell(1) =~= seq![6u8]);
    assert(t.words() =~= seq![5int, 6int]);
    assert(Seq::new(t.count(), |i: int| t.words()[i] as real) =~= seq![5real, 6real]);
}

/// **The picture fits the prompt**: its two places stand in one run with a word of text behind
/// them, and there is one picture for the one run.
pub proof fn lemma_fits()
    ensures
        aux_inputs_fit(links(), request()),
{
    let (l, q, b) = (links(), request(), kind());
    lemma_begun();
    lemma_picture();
    lemma_rows(0);
    lemma_rows(1);
    lemma_rows(2);
    lemma_no_row(-1);
    assert(l.aux_input_kinds[0] == b);
    assert forall|i: int| (#[trigger] place_at(b, q, i)) is Some implies run_whole(
        l,
        b,
        q,
        i,
        place_at(b, q, i)->0,
    ) by {
        if i < 0 || i >= 3 {
            lemma_no_row(i);
        }
        assert(i == 0 || i == 1 || i == 2);
        assert(text_at(l, q, -1) && text_at(l, q, 2));
    }
    assert(kind_fits(l, b, q));
    assert(of_some_kind(l, q.inputs[1])) by {
        assert(of_kind(l.aux_input_kinds[0], q.inputs[1]));
    }
    reveal(aux_inputs_fit);
}

/// Which row ends the group of row `i`.
proof fn lemma_together(i: int)
    requires
        0 <= i < 3,
    ensures
        together_end(links(), request(), i) == if i < 2 {
            1int
        } else {
            2
        },
{
    let (l, q) = (links(), request());
    lemma_rows(i);
    assert(l.aux_input_kinds[0] == kind());
    if i < 2 {
        assert(in_placeholder_run(l, q, i, 0));
    } else {
        assert forall|k: int| !#[trigger] in_placeholder_run(l, q, i, k) by {}
    }
}

// ---------------------------------------------------------------- The runs that the claim reads
/// `w` has this run's graph of steps, its values and its request. The claim reads the run up to the
/// last record that the host read, and the requests of one rule: that is still all of it
/// (`lemma_read`).
pub open spec fn like(w: Served) -> bool {
    &&& w.sem == sem() && w.d == deployment() && w.m == table()
    &&& w.r.step_graph == step_graph() && w.r.ingress == ingress() && w.r.weights == run().weights
        && w.r.engine_fed == run().engine_fed && w.r.emitted == run().emitted
}

/// What the claim reads of this run is this run.
pub proof fn lemma_read()
    ensures
        like(served()) && like(rule_run(session(), served(), 0)),
{
    let c = read_run(session(), served());
    let r = run();
    lemma_cut_parts(r, 2);
    lemma_invocations_floor(r, 3);
    assert(c.r.step_graph.steps =~= r.step_graph.steps);
    assert(c.r.emitted == r.emitted) by {
        reveal(cut_emitted);
        let keep = |e: Emission| e.invocation <= 2;
        reveal_with_fuel(Seq::filter, 2);
        assert(r.emitted.drop_last() =~= Seq::<Emission>::empty());
        assert(r.emitted.filter(keep) =~= r.emitted);
    }
    assert(c.m[ReqId(0)].own =~= row().own);
    assert(c.m =~= table());
    assert(of_rule(c.m, 0) =~= table());
    // The one rule has no feed edge, so the claim reads the run as it is.
    assert(feeds_nothing(session())) by {
        reveal(token_place_of);
        assert forall|k: int| !#[trigger] feeds_rule(session().opened.rules, k) by {}
    }
    lemma_unfed_run(session(), served());
}

// ---------------------------------------------------------------- Whose picture a row reads
/// **Each row reads this request's own picture where it stands for one of its rows, and none
/// elsewhere.** The step that holds the picture is alone, reads nothing but the load, and took in
/// the very numbers that this request sent.
pub proof fn lemma_uses_own(w: Served, i: int)
    requires
        like(w) && 0 <= i < 3,
    ensures
        reads_own_aux_inputs(served_step_context(w), links(), request(), StepId((2 + i) as nat), i),
{
    let x = served_step_context(w);
    lemma_no_rewrite();
    lemma_rows(i);
    lemma_begun();
    lemma_picture();
    assert(step_holds_aux_input(x, links(), kind(), picture_step(), request().inputs[1].data)) by {
        reveal(step_holds_aux_input);
        assert forall|y: EdgeId| y != load() implies #[trigger] parent(
            step_graph(),
            picture_step(),
            y,
        ) is None by {
            lemma_parent(1, y);
        }
    }
    lemma_parent((2 + i) as nat, to_picture());
    reveal(reads_own_aux_inputs);
}

/// So step 1 holds the picture that this request sent.
proof fn lemma_holds_picture(w: Served)
    requires
        like(w),
    ensures
        step_holds_aux_input(
            served_step_context(w),
            links(),
            kind(),
            picture_step(),
            request().inputs[1].data,
        ),
{
    lemma_uses_own(w, 0);
    lemma_rows(0);
    lemma_begun();
    lemma_picture();
    lemma_parent(2, to_picture());
    reveal(reads_own_aux_inputs);
    assert(uses_kind(
        served_step_context(w),
        links(),
        links().aux_input_kinds[0],
        request(),
        StepId(2),
        0,
    ));
}

/// The request's input chain: the three rows of its prompt.
proof fn lemma_input_chain(w: Served)
    requires
        like(w),
    ensures
        chain_of(w.r, links(), row()) == seq![StepId(2), StepId(3), StepId(4)],
{
    reveal(edge_chain);
    lemma_whole_chain(4, DepWindow { edge: next(), lo: 0, hi: None, pick: Pick::Each });
}

/// **The request was computed after its whole input**, its picture with it: each row at its step
/// with its own word, each place with this request's picture, and both places together.
pub proof fn lemma_input_whole(w: Served)
    requires
        like(w),
    ensures
        input_whole(w, links(), row()),
{
    let (l, q, r) = (links(), row(), w.r);
    let c = chain_of(r, l, q);
    reveal(input_whole);
    lemma_no_rewrite();
    lemma_input_chain(w);
    lemma_fits();
    assert forall|i: int| 0 <= i < 3 implies {
        &&& #[trigger] c[i] == StepId((2 + i) as nat) && takes_input_token(r, l, c[i])
            && r.ingress[input_value(l, c[i])] == seq![word(i) as real]
        &&& step_graph().steps[c[i].0 as int] == step_at((2 + i) as nat)
    } by {}
    assert(took_input_tokens(r, l, w.sem.codecs, c, input_tokens(q.input))) by {
        reveal(took_input_tokens);
        lemma_rows(0);
        assert forall|i: int| 0 <= i < c.len() implies #[trigger] takes_input_token(r, l, c[i])
            && feed_parent(r.step_graph, l, c[i]) is None && input_tokens(q.input)[i].meaning(
            w.sem.codecs,
        ) == Some(r.ingress[input_value(l, c[i])]) by {
            lemma_rows(i);
        }
    }
    assert forall|i: int| 0 <= i < c.len() implies input_token_step(w, l, #[trigger] c[i])
        && !is_pad(optimized_graph(w.d), r.step_graph, c[i]) by {
        reveal(input_token_step);
    }
    assert forall|i: int| 0 <= i < c.len() implies reads_own_aux_inputs(
        served_step_context(w),
        l,
        q.input,
        #[trigger] c[i],
        i,
    ) && ends_with(r.step_graph, c, i, together_end(l, q.input, i)) by {
        lemma_uses_own(w, i);
        lemma_together(i);
    }
}

// ---------------------------------------------------------------- Nothing of another request
/// Step 1 is a step that holds an auxiliary input of the request, and its leaf holds that.
proof fn lemma_picture_step(w: Served)
    requires
        like(w),
    ensures
        aux_input_step(served_step_context(w), links(), request(), picture_step()),
        aux_input_leaf(
            served_step_context(w),
            links(),
            request(),
            ValueId { step: picture_step(), node: node(1) },
        ),
{
    lemma_holds_picture(w);
    let l = links();
    assert(l.aux_input_kinds[0] == kind());
    assert(request().inputs[1].name == l.aux_input_kinds[0].name);
    reveal(aux_input_step);
    reveal(aux_input_leaf);
}

/// What the request may read of step `s`.
proof fn lemma_may_read(w: Served, v: ValueId)
    requires
        like(w) && v.step.0 < 5,
    ensures
        q_value(w, links(), ISet::empty(), row(), v),
{
    lemma_picture_step(w);
}

/// A value from outside that the request reads is its own word, its own picture, or a weight.
proof fn lemma_leaf(w: Served, v: ValueId)
    requires
        like(w) && v.step.0 < 5 && instantiated(optimized_graph(w.d), w.r.step_graph, v)
            && leaf_env(w.d, w.r).contains_key(v),
    ensures
        leaf_case(w, links(), rule().place, rule().request, row(), v),
{
    lemma_no_rewrite();
    reveal(leaf_case);
    lemma_picture_step(w);
    lemma_input_chain(w);
    let s = v.step.0;
    let n = v.node.base;
    if n == 0 {
        let i = s - 2;
        lemma_rows(i);
    }
}

/// **By the graph of steps the request reads nothing of another's**, with its picture on the way.
pub proof fn lemma_reads_own(w: Served)
    requires
        like(w),
    ensures
        request_dependencies_and_leaves_valid(w, links(), rule().place, rule().request),
{
    let (g, l, t) = (optimized_graph(w.d), links(), ISet::<GraphNodeId>::empty());
    reveal(request_dependencies_and_leaves_valid);
    assert(local_ok(g, l, t)) by {
        reveal(closed_over_request_local);
        reveal(no_lookback_reads);
    }
    assert forall|qid: ReqId, p: Seq<ValueId>, m: int|
        #![trigger q_value(w, l, t, w.m[qid], p[m])]
        w.m.contains_key(qid) && read_path(g, w.r.step_graph, p) && w.m[qid].own.contains(p[0].step)
            && 0 <= m < p.len() implies q_value(w, l, t, w.m[qid], p[m]) && (instantiated(
        g,
        w.r.step_graph,
        p[m],
    ) && leaf_env(w.d, w.r).contains_key(p[m]) ==> leaf_case(
        w,
        l,
        rule().place,
        rule().request,
        w.m[qid],
        p[m],
    )) by {
        lemma_on_path(p, m);
        lemma_may_read(w, p[m]);
        if instantiated(g, w.r.step_graph, p[m]) && leaf_env(w.d, w.r).contains_key(p[m]) {
            lemma_leaf(w, p[m]);
        }
    }
}

// ---------------------------------------------------------------- What the client got
/// **The client's token is the output of the prompt's last row**, which read nothing but its own
/// request.
pub proof fn lemma_told(w: Served)
    requires
        like(w),
    ensures
        client_output_valid(w, rule(), Seq::empty(), ReqId(0), told()),
{
    let (l, q, c, outs) = (links(), ReqId(0), seq![StepId(4)], seq![token(1)]);
    lemma_no_rewrite();
    lemma_one_word(token(1));
    assert(gave(w, l, c[0], outs[0])) by {
        reveal(gave);
        assert(w.r.emitted[0] == emission());
    }
    assert(chain_ok(w, l, rule().valid, q, c, outs)) by {
        reveal(chain_ok);
    }
    assert(output_chain_reads_own_only(w, l, q, c)) by {
        reveal(output_chain_reads_own_only);
        assert(step_graph().steps[4] == step_at(4));
        lemma_input_chain(w);
        lemma_picture_step(w);
        let g = optimized_graph(w.d);
        assert forall|p: Seq<ValueId>, m: int|
            #![trigger read_path(g, w.r.step_graph, p), p[m]]
            read_path(g, w.r.step_graph, p) && c.contains(p[0].step) && 0 <= m
                < p.len() implies c.contains(p[m].step) || chain_of(w.r, l, w.m[q]).contains(
            p[m].step,
        ) || is_pad(g, w.r.step_graph, p[m].step) || load_alone(w, l, p[m].node) || aux_input_step(
            served_step_context(w),
            l,
            w.m[q].input,
            p[m].step,
        ) by {
            assert(p[0].step == StepId(4));
            lemma_on_path(p, m);
            let s = p[m].step;
            let steps = seq![StepId(2), StepId(3), StepId(4)];
            assert(steps[0] == StepId(2) && steps[1] == StepId(3) && steps[2] == StepId(4));
            if s.0 == 0 {
                assert(load_alone(w, l, p[m].node));
            } else if s.0 == 1 {
                assert(s == picture_step());
            } else {
                assert(s == steps[s.0 - 2]);
                assert(steps.contains(s));
            }
        }
    }
    assert(output_tokens_in_order(told(), outs)) by {
        reveal(output_tokens_in_order);
        reveal(tokens_placed);
        let from = |a: (int, int)| (0int, 0int);
        assert(told().chunks[0].data == token(1));
        assert forall|a: (int, int)| #[trigger] output_has_token(told(), a) implies a == (
            0int,
            0int,
        ) by {}
        assert(tokens_placed(told(), outs, from));
    }
    assert(outs[0] == token(1));
    coral_theorems::serving::segments::lemma_client_output_from_one_chain(w, rule(), q, told());
}

} // verus!
