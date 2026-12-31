//! Controls of what a step reads over the edge of a kind of auxiliary input: a request whose prompt
//! reads the auxiliary input of another request, beside the runs that are right. Also of what the
//! step that holds such a value reads itself: the load step.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use coral_spec::serving::aux_inputs::GhostAuxiliaryInputKind;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{named_from, nth_named, of_kind, step_holds_aux_input};
use coral_spec::model::value::{TensorCodec, WordKindData};
use vstd::prelude::*;

verus! {

/// A kind of which a request has one auxiliary input for its whole prompt. Its steps are of stage 5
/// and are read over edge 5.
spec fn kind() -> GhostAuxiliaryInputKind {
    GhostAuxiliaryInputKind {
        name: seq!['v'],
        codec: TensorCodec::Int(WordKindData::U8),
        shape: seq![1nat],
        edge: EdgeId(5),
        stage: StageId(5),
        leaf: GraphNodeId { base: 5, sub: 0 },
        places: None,
    }
}

/// The links of a rule with that kind.
spec fn aux_input_links() -> LinksV {
    LinksV { kept: seq![EdgeId(5)], aux_input_kinds: seq![kind()], ..lk() }
}

/// Steps 0 and 1 hold a value each. Step 2 is the prompt of request 0 and reads step 0; step 3 is
/// the prompt of request 1 and reads step `p`.
spec fn step_graph_values(p: nat) -> StepGraph {
    let reads = |e: nat| (StageId(0), IMap::<EdgeId, StepId>::empty().insert(EdgeId(5), StepId(e)));
    let holds = (StageId(5), IMap::<EdgeId, StepId>::empty());
    lone(seq![holds, holds, reads(0), reads(p)])
}

/// What two requests ask, and what the run took in for them.
ghost struct Asked {
    /// Their inputs: a prompt of one row, and one value.
    pub q: Seq<ReqInput>,
    /// What their rows mean.
    pub row: Seq<Tensor>,
    /// What their values mean.
    pub value: Seq<Tensor>,
}

/// Request `k` has a prompt of one row and one auxiliary input.
spec fn asks(w: Served, x: Asked, k: int) -> bool {
    let q = x.q[k];
    &&& input_tokens(q).len() == 1 && input_tokens(q)[0].meaning(w.sem.codecs) == Some(x.row[k])
    &&& q.inputs.len() == 2 && of_kind(kind(), q.inputs[1]) && q.inputs[1].data.meaning(
        w.sem.codecs,
    ) == Some(x.value[k])
}

/// Where step `e` takes its value in.
spec fn taken(e: nat) -> ValueId {
    ValueId { step: StepId(e), node: kind().leaf }
}

/// The run: step `k` holds the value of request `k`, and step `2 + k` its row. Request 1 reads the
/// value of step `p`.
spec fn valued(w: Served, x: Asked, p: nat) -> bool {
    &&& optimized_graph(w.d).padding.pad is None
    &&& w.r.step_graph == step_graph_values(p)
    &&& instantiated(optimized_graph(w.d), w.r.step_graph, at(2)) && instantiated(
        optimized_graph(w.d),
        w.r.step_graph,
        at(3),
    )
    &&& asks(w, x, 0) && asks(w, x, 1)
    &&& w.r.ingress == IMap::empty().insert(taken(0), x.value[0]).insert(
        taken(1),
        x.value[1],
    ).insert(at(2), x.row[0]).insert(at(3), x.row[1])
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q[0], 0, 2, steps(2, 2))).insert(
        ReqId(1),
        spec_of(x.q[1], 0, 3, steps(3, 3)),
    )
}

/// Each step's parents, and the input chain of each request.
proof fn lemma_values_step_graph(w: Served, x: Asked, p: nat)
    requires
        valued(w, x, p) && p < 2,
    ensures
        forall|e: EdgeId|
            parent(w.r.step_graph, StepId(0), e) is None && parent(
                w.r.step_graph,
                StepId(1),
                e,
            ) is None,
        forall|e: EdgeId|
            e != EdgeId(5) ==> parent(w.r.step_graph, StepId(2), e) is None && parent(
                w.r.step_graph,
                StepId(3),
                e,
            ) is None,
        parent(w.r.step_graph, StepId(2), EdgeId(5)) == Some(StepId(0)),
        parent(w.r.step_graph, StepId(3), EdgeId(5)) == Some(StepId(p)),
        chain_of(w.r, aux_input_links(), w.m[ReqId(0)]) == seq![StepId(2)],
        chain_of(w.r, aux_input_links(), w.m[ReqId(1)]) == seq![StepId(3)],
{
    let d = w.r.step_graph;
    assert(d.steps[2].parents.contains_key(EdgeId(5)) && d.steps[3].parents.contains_key(
        EdgeId(5),
    ));
    assert(d.steps[2].parents[EdgeId(5)] == StepId(0) && d.steps[3].parents[EdgeId(5)] == StepId(
        p,
    ));
    lemma_chain_first(d, EdgeId(0), StepId(2));
    lemma_chain_first(d, EdgeId(0), StepId(3));
}

/// Step `e` holds the value of request `k` just when the two values mean the same.
proof fn lemma_holds(w: Served, x: Asked, p: nat, k: int, e: nat)
    requires
        valued(w, x, p) && p < 2,
        0 <= k < 2 && e < 2,
    ensures
        step_holds_aux_input(
            served_step_context(w),
            aux_input_links(),
            kind(),
            StepId(e),
            x.q[k].inputs[1].data,
        ) == (x.value[k] == x.value[e as int]),
        holds_aux_input(w, aux_input_links(), x.q[k], StepId(e)) == (x.value[k]
            == x.value[e as int]),
{
    reveal(step_holds_aux_input);
    reveal(aux_input_step);
    lemma_values_step_graph(w, x, p);
    assert(w.r.ingress.contains_key(taken(e)) && w.r.ingress[taken(e)] == x.value[e as int]);
    assert(aux_input_links().aux_input_kinds[0] == kind() && x.q[k].inputs[1].name
        == aux_input_links().aux_input_kinds[0].name);
}

/// The one value of request `k` is what each row of its prompt reads, and it fits the prompt.
proof fn lemma_one_value(w: Served, x: Asked, k: int)
    requires
        asks(w, x, k),
    ensures
        uses(kind(), x.q[k], 0) == Some(1nat),
        aux_inputs_fit(aux_input_links(), x.q[k]),
        together_end(aux_input_links(), x.q[k], 0) == 0,
{
    let q = x.q[k];
    reveal(aux_inputs_fit);
    reveal_with_fuel(named_from, 3);
    reveal_with_fuel(nth_named, 2);
    assert(aux_input_links().aux_input_kinds[0] == kind());
    assert forall|j: int|
        1 <= j < q.inputs.len() implies coral_spec::serving::aux_inputs::of_some_kind(
        aux_input_links(),
        #[trigger] q.inputs[j],
    ) by {
        assert(of_kind(aux_input_links().aux_input_kinds[0], q.inputs[1]));
    }
    assert(forall|n: int| !#[trigger] in_placeholder_run(aux_input_links(), q, 0, n));
}

/// Request `k` is in place when the step that its prompt reads holds its own value.
proof fn lemma_valued_request(w: Served, x: Asked, p: nat, k: int)
    requires
        valued(w, x, p) && p < 2,
        0 <= k < 2,
        k == 1 ==> x.value[1] == x.value[p as int],
    ensures
        request_ok(w, aux_input_links(), w.m[ReqId(k as u64)]),
{
    let (l, q, s) = (aux_input_links(), w.m[ReqId(k as u64)], StepId((2 + k) as nat));
    let c = seq![s];
    let e: nat = if k == 0 {
        0
    } else {
        p
    };
    lemma_values_step_graph(w, x, p);
    lemma_holds(w, x, p, k, e);
    lemma_one_value(w, x, k);
    assert(q == spec_of(x.q[k], 0, (2 + k) as nat, steps((2 + k) as nat, (2 + k) as nat)));
    assert(chain_of(w.r, l, q) == c);
    assert(w.r.ingress.contains_key(input_value(l, s)) && w.r.ingress[input_value(l, s)]
        == x.row[k]);
    assert(forall|o: StepId| #[trigger] q.own.contains(o) ==> o == s);
    assert(took_input_tokens(w.r, l, w.sem.codecs, c, input_tokens(q.input))) by {
        reveal(took_input_tokens);
    }
    assert(own_input(w.r, l, c, q)) by {
        reveal(own_input);
    }
    assert(input_token_step(w, l, s)) by {
        reveal(input_token_step);
    }
    assert(l.aux_input_kinds[0] == kind());
    assert(aux_input_edge(l, EdgeId(5)));
    assert(parents_stay(w, l, q.input, c, q.own)) by {
        reveal(parents_stay);
        reveal(parents_in);
    }
    assert(values_ok(w, l, c, q)) by {
        reveal(values_ok);
        reveal(reads_own_aux_inputs);
        assert(uses_kind(served_step_context(w), l, kind(), q.input, s, 0));
        assert(w.r.step_graph.steps[s.0 as int].last == c[0]);
    }
    assert(c[0] == s);
    assert(c.contains(s));
    reveal(request_ok);
}

/// Both requests are in place when each reads a step that holds its own value.
proof fn lemma_valued_map(w: Served, x: Asked, p: nat)
    requires
        valued(w, x, p) && p < 2,
        x.value[1] == x.value[p as int],
    ensures
        request_map_ok(w, aux_input_links()),
{
    lemma_valued_request(w, x, p, 0);
    lemma_valued_request(w, x, p, 1);
    lemma_values_step_graph(w, x, p);
    lemma_lone(w, aux_input_links());
    assert(values_loaded(w, aux_input_links())) by {
        reveal(values_loaded);
        reveal(aux_input_step);
        reveal(step_holds_aux_input);
        assert forall|q: ReqId, s: StepId| #[trigger]
            w.m.contains_key(q) && #[trigger] holds_aux_input(
                w,
                aux_input_links(),
                w.m[q].input,
                s,
            ) implies parent(w.r.step_graph, s, EdgeId(7)) is None by {
            assert(s == StepId(0) || s == StepId(1) || s == StepId(2) || s == StepId(3));
        }
    }
    reveal(request_map_ok);
}

/// The accepted run: each request reads the step that holds its own value.
proof fn control_reads_own_value(w: Served, x: Asked)
    requires
        valued(w, x, 1),
    ensures
        request_map_ok(w, aux_input_links()),
{
    lemma_valued_map(w, x, 1);
}

/// Accepted too: both requests have the same auxiliary input, and both read the one step that holds
/// it.
proof fn control_two_read_one_value(w: Served, x: Asked)
    requires
        valued(w, x, 0),
        x.value[0] == x.value[1],
    ensures
        request_map_ok(w, aux_input_links()),
{
    lemma_valued_map(w, x, 0);
}

/// Refused: request 1 reads the step that holds the value of request 0, and its own value is
/// another one. `parents_stay` and `values_ok` each refuse it.
proof fn control_reads_another_requests_value(w: Served, x: Asked)
    requires
        valued(w, x, 0),
        x.value[0] != x.value[1],
    ensures
        !parents_stay(
            w,
            aux_input_links(),
            w.m[ReqId(1)].input,
            chain_of(w.r, aux_input_links(), w.m[ReqId(1)]),
            w.m[ReqId(1)].own,
        ),
        !values_ok(
            w,
            aux_input_links(),
            chain_of(w.r, aux_input_links(), w.m[ReqId(1)]),
            w.m[ReqId(1)],
        ),
        !request_map_ok(w, aux_input_links()),
{
    let (l, q, s) = (aux_input_links(), w.m[ReqId(1)], StepId(3));
    let c = chain_of(w.r, l, q);
    lemma_values_step_graph(w, x, 0);
    lemma_holds(w, x, 0, 1, 0);
    lemma_one_value(w, x, 1);
    assert(c[0] == s && q.own.contains(s) && q.input == x.q[1]);
    assert(!parents_stay(w, l, q.input, c, q.own)) by {
        reveal(parents_stay);
        reveal(parents_in);
        assert(!parents_in(w, l, q.input, s, |o: StepId| q.own.contains(o) || c.contains(o)));
    }
    assert(!values_ok(w, l, c, q)) by {
        reveal(values_ok);
        reveal(reads_own_aux_inputs);
        assert(l.aux_input_kinds[0] == kind());
        assert(!uses_kind(served_step_context(w), l, l.aux_input_kinds[0], q.input, c[0], 0));
    }
    assert(w.m.contains_key(ReqId(1)));
    reveal(request_map_ok);
    reveal(request_ok);
}

// ---------------------------------------------------------------- The weights that a value's step
// reads
/// Step 0 is the load step; step 1 is another one that is none. Step 2 holds the request's value
/// and reads step `ld` over the load edge. Step 3 is the prompt: it reads step 2, and the load
/// step.
spec fn step_graph_loaded(ld: nat) -> StepGraph {
    let none = IMap::<EdgeId, StepId>::empty();
    lone(
        seq![
            (StageId(9), none),
            (StageId(5), none),
            (StageId(5), none.insert(EdgeId(7), StepId(ld))),
            (StageId(0), none.insert(EdgeId(5), StepId(2)).insert(EdgeId(7), StepId(0))),
        ],
    )
}

/// The run of one request, whose value's step reads step `ld` over the load edge.
spec fn loaded(w: Served, x: Asked, ld: nat) -> bool {
    &&& optimized_graph(w.d).padding.pad is None
    &&& w.r.step_graph == step_graph_loaded(ld)
    &&& instantiated(optimized_graph(w.d), w.r.step_graph, at(3))
    &&& asks(w, x, 0)
    &&& w.r.ingress == IMap::empty().insert(taken(2), x.value[0]).insert(at(3), x.row[0])
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q[0], 0, 3, steps(3, 3)))
}

/// Each step's parents, which steps are load steps, and the step that holds the request's value.
proof fn lemma_loaded_step_graph(w: Served, x: Asked, ld: nat)
    requires
        loaded(w, x, ld) && ld < 2,
    ensures
        forall|e: EdgeId|
            parent(w.r.step_graph, StepId(0), e) is None && parent(
                w.r.step_graph,
                StepId(1),
                e,
            ) is None,
        forall|e: EdgeId| e != EdgeId(7) ==> parent(w.r.step_graph, StepId(2), e) is None,
        forall|e: EdgeId|
            e != EdgeId(5) && e != EdgeId(7) ==> parent(w.r.step_graph, StepId(3), e) is None,
        parent(w.r.step_graph, StepId(2), EdgeId(7)) == Some(StepId(ld)),
        parent(w.r.step_graph, StepId(3), EdgeId(5)) == Some(StepId(2)),
        parent(w.r.step_graph, StepId(3), EdgeId(7)) == Some(StepId(0)),
        chain_of(w.r, aux_input_links(), w.m[ReqId(0)]) == seq![StepId(3)],
        load_step(w, aux_input_links(), StepId(0)) && !load_step(w, aux_input_links(), StepId(1)),
        step_holds_aux_input(
            served_step_context(w),
            aux_input_links(),
            kind(),
            StepId(2),
            x.q[0].inputs[1].data,
        ) && holds_aux_input(w, aux_input_links(), x.q[0], StepId(2)),
{
    let d = w.r.step_graph;
    assert(d.steps[2].parents.contains_key(EdgeId(7)) && d.steps[2].parents[EdgeId(7)] == StepId(
        ld,
    ));
    assert(d.steps[3].parents.contains_key(EdgeId(5)) && d.steps[3].parents[EdgeId(5)] == StepId(
        2,
    ));
    assert(d.steps[3].parents.contains_key(EdgeId(7)) && d.steps[3].parents[EdgeId(7)] == StepId(
        0,
    ));
    lemma_chain_first(d, EdgeId(0), StepId(3));
    reveal(step_holds_aux_input);
    assert(w.r.ingress.contains_key(taken(2)) && w.r.ingress[taken(2)] == x.value[0]);
    assert(step_holds_aux_input(
        served_step_context(w),
        aux_input_links(),
        kind(),
        StepId(2),
        x.q[0].inputs[1].data,
    ));
    reveal(aux_input_step);
    assert(aux_input_links().aux_input_kinds[0] == kind() && x.q[0].inputs[1].name
        == aux_input_links().aux_input_kinds[0].name);
}

/// The request itself is in place, whatever step its value's step reads over the load edge: only
/// `values_loaded` speaks of that.
proof fn lemma_loaded_request(w: Served, x: Asked, ld: nat)
    requires
        loaded(w, x, ld) && ld < 2,
    ensures
        request_ok(w, aux_input_links(), w.m[ReqId(0)]),
{
    let (l, q, s) = (aux_input_links(), w.m[ReqId(0)], StepId(3));
    let c = seq![s];
    lemma_loaded_step_graph(w, x, ld);
    lemma_one_value(w, x, 0);
    assert(q == spec_of(x.q[0], 0, 3, steps(3, 3)));
    assert(w.r.ingress.contains_key(input_value(l, s)) && w.r.ingress[input_value(l, s)]
        == x.row[0]);
    assert(forall|o: StepId| #[trigger] q.own.contains(o) ==> o == s);
    assert(took_input_tokens(w.r, l, w.sem.codecs, c, input_tokens(q.input))) by {
        reveal(took_input_tokens);
    }
    assert(own_input(w.r, l, c, q)) by {
        reveal(own_input);
    }
    assert(input_token_step(w, l, s)) by {
        reveal(input_token_step);
    }
    assert(l.aux_input_kinds[0] == kind());
    assert(aux_input_edge(l, EdgeId(5)));
    assert(parents_stay(w, l, q.input, c, q.own)) by {
        reveal(parents_stay);
        reveal(parents_in);
    }
    assert(values_ok(w, l, c, q)) by {
        reveal(values_ok);
        reveal(reads_own_aux_inputs);
        assert(uses_kind(served_step_context(w), l, kind(), q.input, s, 0));
        assert(w.r.step_graph.steps[s.0 as int].last == c[0]);
    }
    assert(c[0] == s);
    assert(c.contains(s));
    reveal(request_ok);
}

/// The accepted run: the step that holds the value reads the load step.
proof fn control_value_reads_the_load(w: Served, x: Asked)
    requires
        loaded(w, x, 0),
    ensures
        request_map_ok(w, aux_input_links()),
{
    lemma_loaded_step_graph(w, x, 0);
    lemma_loaded_request(w, x, 0);
    lemma_lone(w, aux_input_links());
    assert(values_loaded(w, aux_input_links())) by {
        reveal(values_loaded);
        reveal(aux_input_step);
        reveal(step_holds_aux_input);
        assert forall|q: ReqId, s: StepId| #[trigger]
            w.m.contains_key(q) && #[trigger] holds_aux_input(
                w,
                aux_input_links(),
                w.m[q].input,
                s,
            ) implies (parent(w.r.step_graph, s, EdgeId(7)) matches Some(p) ==> load_step(
            w,
            aux_input_links(),
            p,
        )) by {
            assert(s == StepId(0) || s == StepId(1) || s == StepId(2) || s == StepId(3));
        }
    }
    reveal(request_map_ok);
}

/// Refused: the step that holds the value reads over the load edge a step that loaded nothing, so
/// it was not computed from the model's weights. The request is in place all the same:
/// `values_loaded` alone refuses the run.
proof fn control_value_reads_no_load(w: Served, x: Asked)
    requires
        loaded(w, x, 1),
    ensures
        request_ok(w, aux_input_links(), w.m[ReqId(0)]),
        !values_loaded(w, aux_input_links()),
        !request_map_ok(w, aux_input_links()),
{
    lemma_loaded_step_graph(w, x, 1);
    lemma_loaded_request(w, x, 1);
    assert(w.m.contains_key(ReqId(0)));
    assert(!values_loaded(w, aux_input_links())) by {
        reveal(values_loaded);
        assert(holds_aux_input(w, aux_input_links(), w.m[ReqId(0)].input, StepId(2)));
    }
    reveal(request_map_ok);
}

} // verus!
