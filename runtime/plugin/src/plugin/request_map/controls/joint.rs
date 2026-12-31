//! Accepted runs where the definitions hold together, and the depth that does not count padding.
//!
//! The joint run: a request shares step 0, whose token another request (gone from the table)
//! generated, owns its first output step 1 and the step 2 it generated, and both of its steps were
//! delivered. `request_map_ok`, `leaves_ok` and `steps_owned` all hold of it.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, steps_before_on_edges, input_chain, input_tokens, leaf_value, takes_input_token,
};

verus! {

/// Three stages (input 0, first output 1, going on 2, fed), a position by place and a temperature
/// by request.
spec fn lj() -> LinksV {
    LinksV {
        leaves: seq![(pos(), LeafDependence::ByPlace), (temp(), LeafDependence::ByRequestLocal)],
        ..links3(true)
    }
}

/// What request `q`'s temperature means.
spec fn own_temperature(x: Leaves, q: ReqSpec) -> Tensor {
    (x.ov)(q.input, q.resolved_seed, temp())
}

/// The leaf values mean what [`Leaves`] says, whatever the padding.
spec fn leaves_meant(w: Served, x: Leaves) -> bool {
    &&& forall|at: Depth| #[trigger]
        (x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(at(EdgeId(0))))
    &&& forall|q: ReqInput, sd: u64, at: Depth| #[trigger]
        (x.request)(q, sd, at, temp()).meaning(w.sem.codecs) == Some((x.ov)(q, sd, temp()))
}

/// The marks of the joint run's leaves.
proof fn lemma_marks()
    ensures
        lj().marks(pos(), LeafDependence::ByPlace),
        lj().marks(temp(), LeafDependence::ByRequestLocal) && !lj().marks(
            temp(),
            LeafDependence::ByPlace,
        ),
{
    let ls = lj().leaves;
    assert(ls[0] == (pos(), LeafDependence::ByPlace) && ls[1] == (
        temp(),
        LeafDependence::ByRequestLocal,
    ));
}

// ---------------------------------------------------------------- The joint run
/// Step 0 (going on, generated and fed for another request), step 1 (first output) after it, step 2
/// (going on, fed) after step 1.
spec fn step_graph_joint() -> StepGraph {
    lone(
        seq![
            (StageId(2), IMap::empty()),
            (StageId(1), IMap::empty().insert(EdgeId(0), StepId(0))),
            (StageId(2), IMap::empty().insert(EdgeId(0), StepId(1))),
        ],
    )
}

/// The joint run's leaves: the tokens, a position at each step, the request's temperature at its
/// own steps and the gone request's `ta` at step 0.
spec fn ingress_joint(r: Rows, x: Leaves, q: ReqSpec, ta: Tensor) -> IMap<ValueId, Tensor> {
    IMap::empty().insert(at(0), r.v[0]).insert(at(1), r.v[1]).insert(at(2), r.v[2]).insert(
        ValueId { step: StepId(0), node: pos() },
        (x.pv)(0),
    ).insert(ValueId { step: StepId(1), node: pos() }, (x.pv)(1)).insert(
        ValueId { step: StepId(2), node: pos() },
        (x.pv)(2),
    ).insert(ValueId { step: StepId(0), node: temp() }, ta).insert(
        ValueId { step: StepId(1), node: temp() },
        own_temperature(x, q),
    ).insert(ValueId { step: StepId(2), node: temp() }, own_temperature(x, q))
}

/// One delivery of request 0: the commit of step `s`.
spec fn entry(s: nat) -> Delivered<()> {
    Delivered {
        req: ReqId(0),
        record: s,
        judged: None,
        commit: GhostCommit { req: ReqId(0), outs: seq![arbitrary()], steps: seq![StepId(s)] },
        cut: GhostCut { chunk: None, ending: crate::plugin::Ending::GoesOn },
        before: (),
        after: (),
    }
}

/// The joint run, its table and its history.
spec fn joint(w: Served, r: Rows, x: Leaves, ta: Tensor) -> bool {
    let q = spec_of(r.q0, 1, 1, steps(1, 2));
    &&& rows_ok(w, r)
    &&& leaves_meant(w, x)
    &&& w.r.step_graph == step_graph_joint()
    &&& w.r.ingress == ingress_joint(r, x, q, ta)
    &&& w.r.engine_fed == ISet::empty().insert(at(0)).insert(at(2))
    &&& w.m == Map::empty().insert(ReqId(0), q)
    &&& forall|s: StepId, n: GraphNodeId|
        #![trigger instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })
            && input_node(w.d, n) && n != lj().input_node ==> s.0 < 3 && (n == pos() || n == temp())
}

proof fn lemma_joint_step_graph(w: Served)
    requires
        w.r.step_graph == step_graph_joint(),
        optimized_graph(w.d).padding.pad is None,
    ensures
        input_chain(w.r, lj(), StepId(1)) == seq![StepId(0), StepId(1)],
        forall|e: EdgeId| parent(w.r.step_graph, StepId(0), e) is None,
        forall|e: EdgeId|
            e != EdgeId(0) ==> parent(w.r.step_graph, StepId(1), e) is None && parent(
                w.r.step_graph,
                StepId(2),
                e,
            ) is None,
        parent(w.r.step_graph, StepId(2), EdgeId(0)) == Some(StepId(1)),
        forall|s: StepId|
            s.0 < 3 ==> #[trigger] steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s)(
                EdgeId(0),
            ) == s.0,
{
    let r = w.r;
    assert(r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    assert(r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(1), StepId(0));
    assert(seq![StepId(0)].push(StepId(1)) =~= seq![StepId(0), StepId(1)]);
    reveal_with_fuel(steps_before, 3);
}

/// The joint run's chain took in the request's rows, its own input steps are those of its chain
/// from its base on (`own_input`), and what its steps read stays inside.
proof fn lemma_joint_parts(w: Served, r: Rows, x: Leaves, ta: Tensor)
    requires
        joint(w, r, x, ta),
    ensures
        took_input_tokens(
            w.r,
            lj(),
            w.sem.codecs,
            seq![StepId(0), StepId(1)],
            input_tokens(w.m[ReqId(0)].input),
        ),
        own_input(w.r, lj(), seq![StepId(0), StepId(1)], w.m[ReqId(0)]),
        parents_stay(w, lj(), w.m[ReqId(0)].input, seq![StepId(0), StepId(1)], w.m[ReqId(0)].own),
{
    reveal(parents_in);
    reveal(took_input_tokens);
    reveal(own_input);
    reveal(parents_stay);
    lemma_joint_step_graph(w);
    let l = lj();
    let q = w.m[ReqId(0)];
    let c = seq![StepId(0), StepId(1)];
    assert(c[0] == StepId(0) && c[1] == StepId(1));
    assert(takes_input_token(w.r, l, c[0]) && takes_input_token(w.r, l, c[1]));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        l,
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(1) || s == StepId(2));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        l,
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
}

/// The joint run's request is placed as `request_map_ok` says.
proof fn lemma_joint_map(w: Served, r: Rows, x: Leaves, ta: Tensor)
    requires
        joint(w, r, x, ta),
    ensures
        request_map_ok(w, lj()),
{
    lemma_lone(w, lj());
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_joint_step_graph(w);
    lemma_joint_parts(w, r, x, ta);
    let l = lj();
    let q = w.m[ReqId(0)];
    let c = seq![StepId(0), StepId(1)];
    assert(chain_of(w.r, l, q) == c);
    assert forall|s: StepId| #[trigger] q.own.contains(s) && !c.contains(s) implies !client_row(
        w.r,
        l,
        s,
    ) by {
        assert(s == StepId(2));
    }
}

/// The joint run's leaves are right.
proof fn lemma_joint_leaves(w: Served, r: Rows, x: Leaves, ta: Tensor)
    requires
        joint(w, r, x, ta),
    ensures
        leaves_ok(w, lj(), x.place, x.request),
{
    reveal(leaves_ok);
    lemma_joint_step_graph(w);
    lemma_marks();
    let l = lj();
    let c = seq![StepId(0), StepId(1)];
    assert forall|qq: ReqId, s: StepId, n: GraphNodeId|
        #![trigger w.m[qq].own.contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        #![trigger chain_of(w.r, l, w.m[qq]).contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        w.m.contains_key(qq) && (w.m[qq].own.contains(s) || l.marks(n, LeafDependence::ByPlace)
            && chain_of(w.r, l, w.m[qq]).contains(s)) && n != l.input_node && instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(w.d, n) implies {
        &&& l.marks(n, LeafDependence::ByPlace) || l.marks(n, LeafDependence::ByRequestLocal)
        &&& w.r.ingress.contains_key(ValueId { step: s, node: n })
        &&& leaf_value(w, l, x.place, x.request, w.m[qq], s, n).meaning(w.sem.codecs) == Some(
            w.r.ingress[ValueId { step: s, node: n }],
        )
    } by {
        assert(chain_of(w.r, l, w.m[qq]) == c);
        if !w.m[qq].own.contains(s) {
            let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
        }
        let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s);
        assert(at(EdgeId(0)) == s.0);
        assert((x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(at(EdgeId(0)))));
        let q = w.m[qq];
        assert((x.request)(q.input, q.resolved_seed, at, temp()).meaning(w.sem.codecs) == Some(
            own_temperature(x, q),
        ));
    }
}

/// Both of the joint run's deliveries are of the request's own steps.
proof fn lemma_joint_owned(w: Served, r: Rows, x: Leaves, ta: Tensor)
    requires
        joint(w, r, x, ta),
    ensures
        steps_owned(w.m, seq![entry(1), entry(2)]),
{
    reveal(steps_owned::<()>);
    reveal(entry_owned::<()>);
    let h = seq![entry(1), entry(2)];
    assert forall|i: int| 0 <= i < h.len() implies #[trigger] entry_owned(w.m, h[i]) by {
        assert(h[i].commit.steps[0] == StepId((i + 1) as nat));
    }
}

/// Accepted: one run where the request map, the leaves and the deliveries are all right: a shared
/// step whose token another request generated, the request's own first output step, and a step it
/// generated, both delivered.
proof fn control_joint_run(w: Served, r: Rows, x: Leaves, ta: Tensor)
    requires
        joint(w, r, x, ta),
    ensures
        request_map_ok(w, lj()),
        leaves_ok(w, lj(), x.place, x.request),
        steps_owned(w.m, seq![entry(1), entry(2)]),
{
    lemma_lone(w, lj());
    reveal(request_map_ok);
    reveal(leaves_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_joint_map(w, r, x, ta);
    lemma_joint_leaves(w, r, x, ta);
    lemma_joint_owned(w, r, x, ta);
}

// ---------------------------------------------------------------- Padding is not counted
/// Step 0 is a padding step (stage 8); the request's own step 1 follows it on edge 0 and holds the
/// position `pv(p1)`.
spec fn padded(w: Served, x: Leaves, q: ReqSpec, p1: nat) -> bool {
    &&& leaves_meant(w, x)
    &&& optimized_graph(w.d).padding.pad == Some(StageId(8))
    &&& w.r.step_graph == lone(
        seq![(StageId(8), IMap::empty()), (StageId(0), IMap::empty().insert(EdgeId(0), StepId(0)))],
    )
    &&& w.r.ingress == IMap::empty().insert(ValueId { step: StepId(1), node: pos() }, (x.pv)(p1))
    &&& q.base == 1 && q.first_out == 1 && q.own == steps(1, 1)
    &&& w.m == Map::empty().insert(ReqId(0), q)
    &&& forall|s: StepId, n: GraphNodeId|
        #![trigger instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })
            && input_node(w.d, n) && n != lj().input_node ==> s == StepId(1) && n == pos()
}

/// Step 1's depth on edge 0 does not count the padding step before it.
proof fn lemma_padded(w: Served, x: Leaves, q: ReqSpec, p1: nat)
    requires
        padded(w, x, q, p1),
    ensures
        steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(1))(EdgeId(0)) == 0,
        input_chain(w.r, lj(), StepId(1)) == seq![StepId(0), StepId(1)],
{
    assert(w.r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    assert(is_pad(optimized_graph(w.d), w.r.step_graph, StepId(0)));
    reveal_with_fuel(steps_before, 2);
    lemma_chain_first(w.r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_step(w.r.step_graph, EdgeId(0), StepId(1), StepId(0));
    assert(seq![StepId(0)].push(StepId(1)) =~= seq![StepId(0), StepId(1)]);
}

/// Accepted: the step after a padding step holds the position of depth 0.
proof fn control_padding_not_counted(w: Served, x: Leaves, q: ReqSpec)
    requires
        padded(w, x, q, 0),
    ensures
        leaves_ok(w, lj(), x.place, x.request),
{
    reveal(leaves_ok);
    lemma_padded(w, x, q, 0);
    lemma_marks();
    let l = lj();
    assert forall|qq: ReqId, s: StepId, n: GraphNodeId|
        #![trigger w.m[qq].own.contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        #![trigger chain_of(w.r, l, w.m[qq]).contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        w.m.contains_key(qq) && (w.m[qq].own.contains(s) || l.marks(n, LeafDependence::ByPlace)
            && chain_of(w.r, l, w.m[qq]).contains(s)) && n != l.input_node && instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(w.d, n) implies {
        &&& l.marks(n, LeafDependence::ByPlace) || l.marks(n, LeafDependence::ByRequestLocal)
        &&& w.r.ingress.contains_key(ValueId { step: s, node: n })
        &&& leaf_value(w, l, x.place, x.request, w.m[qq], s, n).meaning(w.sem.codecs) == Some(
            w.r.ingress[ValueId { step: s, node: n }],
        )
    } by {
        let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s);
        assert((x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(at(EdgeId(0)))));
    }
}

/// Refused: the same step holds the position of depth 1, as if the padding step counted.
proof fn control_padding_counted(w: Served, x: Leaves, q: ReqSpec)
    requires
        padded(w, x, q, 1),
        (x.pv)(0) != (x.pv)(1),
        instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: StepId(1), node: pos() },
        ),
        input_node(w.d, pos()),
    ensures
        !leaves_ok(w, lj(), x.place, x.request),
{
    reveal(leaves_ok);
    lemma_padded(w, x, q, 1);
    lemma_marks();
    let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(1));
    assert((x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(0)));
    assert(w.m[ReqId(0)].own.contains(StepId(1)));
}

} // verus!
