//! Controls of [`leaves_ok`], with any leaf values of a rule's shape ([`Leaves`]): a position read
//! from the depth on the input edge, a round number read from the depth on edge 1 (both by place),
//! and a temperature and a seed that are the request's own (by request). Refused: a step with its
//! neighbour's position, a step whose position is not staged, two requests' temperatures swapped,
//! two requests' seeds swapped, a shared step below `base` (its owner gone from the table) with a
//! wrong position, and a second round staged with the first round's number. Each beside an accepted
//! twin.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{chain_of, steps_before_on_edges, input_chain, leaf_value};

verus! {

/// The links of the controls: input on edge 0, the position and the round by place, the temperature
/// and the seed by request.
spec fn lk() -> LinksV {
    LinksV {
        leaves: seq![
            (pos(), LeafDependence::ByPlace),
            (round(), LeafDependence::ByPlace),
            (temp(), LeafDependence::ByRequestLocal),
            (seed(), LeafDependence::ByRequestLocal),
        ],
        ..links0(true)
    }
}

/// The rule's values have those meanings, in `w`'s number formats; `w` runs with no padding stage.
spec fn leaves_fix(w: Served, x: Leaves) -> bool {
    &&& optimized_graph(w.d).padding.pad is None
    &&& forall|at: Depth| #[trigger]
        (x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(at(EdgeId(0))))
    &&& forall|at: Depth| #[trigger]
        (x.place)(at, round()).meaning(w.sem.codecs) == Some((x.rv)(at(EdgeId(1))))
    &&& forall|q: ReqInput, sd: u64, at: Depth| #[trigger]
        (x.request)(q, sd, at, temp()).meaning(w.sem.codecs) == Some((x.ov)(q, sd, temp()))
    &&& forall|q: ReqInput, sd: u64, at: Depth| #[trigger]
        (x.request)(q, sd, at, seed()).meaning(w.sem.codecs) == Some((x.ov)(q, sd, seed()))
}

/// What request `q`'s temperature or seed means.
spec fn own(x: Leaves, q: ReqSpec, n: GraphNodeId) -> Tensor {
    (x.ov)(q.input, q.resolved_seed, n)
}

/// The client leaves other than the input node that a step of `w` has are among `ns`.
spec fn leaves_among(w: Served, ns: spec_fn(GraphNodeId) -> bool) -> bool {
    forall|s: StepId, n: GraphNodeId|
        #![trigger instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })
            && input_node(w.d, n) && n != lk().input_node ==> ns(n)
}

/// Step `s` has client leaf `n`.
spec fn has(w: Served, s: nat, n: GraphNodeId) -> bool {
    instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: StepId(s), node: n })
        && input_node(w.d, n)
}

spec fn v(s: nat, n: GraphNodeId) -> ValueId {
    ValueId { step: StepId(s), node: n }
}

/// The leaf values of the controls' rule.
spec fn ok(w: Served, x: Leaves) -> bool {
    leaves_ok(w, lk(), x.place, x.request)
}

/// The scope and the conclusion of `leaves_ok` at one step and leaf.
spec fn ok_at(w: Served, x: Leaves, q: ReqId, s: StepId, n: GraphNodeId) -> bool {
    w.m.contains_key(q) && (w.m[q].own.contains(s) || lk().marks(n, LeafDependence::ByPlace)
        && chain_of(w.r, lk(), w.m[q]).contains(s)) && n != lk().input_node && instantiated(
        optimized_graph(w.d),
        w.r.step_graph,
        ValueId { step: s, node: n },
    ) && input_node(w.d, n) ==> {
        &&& lk().marks(n, LeafDependence::ByPlace) || lk().marks(n, LeafDependence::ByRequestLocal)
        &&& w.r.ingress.contains_key(ValueId { step: s, node: n })
        &&& leaf_value(w, lk(), x.place, x.request, w.m[q], s, n).meaning(w.sem.codecs) == Some(
            w.r.ingress[ValueId { step: s, node: n }],
        )
    }
}

/// `leaves_ok` from every step and leaf.
proof fn lemma_ok(w: Served, x: Leaves)
    requires
        forall|q: ReqId, s: StepId, n: GraphNodeId| #[trigger] ok_at(w, x, q, s, n),
    ensures
        ok(w, x),
{
    reveal(leaves_ok);
    assert forall|q: ReqId, s: StepId, n: GraphNodeId|
        #![trigger w.m[q].own.contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        #![trigger chain_of(w.r, lk(), w.m[q]).contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        w.m.contains_key(q) && (w.m[q].own.contains(s) || lk().marks(n, LeafDependence::ByPlace)
            && chain_of(w.r, lk(), w.m[q]).contains(s)) && n != lk().input_node && instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(w.d, n) implies {
        &&& lk().marks(n, LeafDependence::ByPlace) || lk().marks(n, LeafDependence::ByRequestLocal)
        &&& w.r.ingress.contains_key(ValueId { step: s, node: n })
        &&& leaf_value(w, lk(), x.place, x.request, w.m[q], s, n).meaning(w.sem.codecs) == Some(
            w.r.ingress[ValueId { step: s, node: n }],
        )
    } by {
        assert(ok_at(w, x, q, s, n));
    }
}

/// The marks of the controls' leaves.
proof fn lemma_marks()
    ensures
        lk().marks(pos(), LeafDependence::ByPlace) && lk().marks(round(), LeafDependence::ByPlace),
        lk().marks(temp(), LeafDependence::ByRequestLocal) && !lk().marks(
            temp(),
            LeafDependence::ByPlace,
        ),
        lk().marks(seed(), LeafDependence::ByRequestLocal) && !lk().marks(
            seed(),
            LeafDependence::ByPlace,
        ),
{
    let ls = lk().leaves;
    assert(ls[0] == (pos(), LeafDependence::ByPlace) && ls[1] == (
        round(),
        LeafDependence::ByPlace,
    ));
    assert(ls[2] == (temp(), LeafDependence::ByRequestLocal) && ls[3] == (
        seed(),
        LeafDependence::ByRequestLocal,
    ));
}

// ---------------------------------------------------------------- Two requests
/// Steps 0 -> 1 (request 0) and 2 -> 3 (request 1).
spec fn step_graph2() -> StepGraph {
    lone(seq![first(), after(0), first(), after(2)])
}

/// Step `id.step`'s leaf `id.node`: its depth's position and round 0, its request's temperature and
/// seed; but at step 1 the position of depth `p1`, and with `swap_t` or `swap_s` request 1's
/// temperature or seed.
spec fn value2(
    x: Leaves,
    q0: ReqSpec,
    q1: ReqSpec,
    id: ValueId,
    p1: nat,
    swap_t: bool,
    swap_s: bool,
) -> Tensor {
    let s = id.step.0;
    if id.node == pos() {
        (x.pv)(
            if s == 1 {
                p1
            } else {
                s % 2
            },
        )
    } else if id.node == round() {
        (x.rv)(0)
    } else if s == 1 && (id.node == temp() && swap_t || id.node == seed() && swap_s) {
        own(x, q1, id.node)
    } else {
        own(
            x,
            if s < 2 {
                q0
            } else {
                q1
            },
            id.node,
        )
    }
}

/// The staged leaves of steps 0 to 3; step 1's position only when `staged1`.
spec fn leaves2(
    x: Leaves,
    q0: ReqSpec,
    q1: ReqSpec,
    p1: nat,
    staged1: bool,
    swap_t: bool,
    swap_s: bool,
) -> IMap<ValueId, Tensor> {
    IMap::new(
        |id: ValueId|
            id.step.0 < 4 && (id.node == pos() || id.node == round() || id.node == temp() || id.node
                == seed()) && !(id.step.0 == 1 && id.node == pos() && !staged1),
        |id: ValueId| value2(x, q0, q1, id, p1, swap_t, swap_s),
    )
}

/// The run of two requests: `q0` owns steps 0 and 1, `q1` steps 2 and 3.
spec fn two(w: Served, x: Leaves, q0: ReqSpec, q1: ReqSpec) -> bool {
    &&& leaves_fix(w, x)
    &&& w.r.step_graph == step_graph2()
    &&& q0.base == 0 && q0.first_out == 1 && q0.own == steps(0, 1)
    &&& q1.base == 0 && q1.first_out == 3 && q1.own == steps(2, 3)
    &&& w.m == Map::empty().insert(ReqId(0), q0).insert(ReqId(1), q1)
}

/// The chains and depths of the run of two requests.
proof fn lemma_step_graph2(w: Served)
    requires
        w.r.step_graph == step_graph2(),
        optimized_graph(w.d).padding.pad is None,
    ensures
        input_chain(w.r, lk(), StepId(1)) == seq![StepId(0), StepId(1)],
        input_chain(w.r, lk(), StepId(3)) == seq![StepId(2), StepId(3)],
        forall|s: StepId|
            s.0 < 4 ==> #[trigger] steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s)(
                EdgeId(0),
            ) == s.0 % 2 && steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s)(
                EdgeId(1),
            ) == 0,
{
    let r = w.r;
    assert(r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    assert(r.step_graph.steps[3].parents.contains_key(EdgeId(0)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(2));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(1), StepId(0));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(3), StepId(2));
    assert(seq![StepId(0)].push(StepId(1)) =~= seq![StepId(0), StepId(1)]);
    assert(seq![StepId(2)].push(StepId(3)) =~= seq![StepId(2), StepId(3)]);
    reveal_with_fuel(steps_before, 2);
}

/// Request `q`'s own steps and the steps on its chain, in the run of two requests.
proof fn lemma_two_steps(w: Served, x: Leaves, q0: ReqSpec, q1: ReqSpec, q: ReqId, s: StepId)
    requires
        two(w, x, q0, q1),
        w.m.contains_key(q),
        w.m[q].own.contains(s) || chain_of(w.r, lk(), w.m[q]).contains(s),
    ensures
        if q == ReqId(0) {
            s.0 <= 1
        } else {
            2 <= s.0 <= 3
        },
{
    lemma_step_graph2(w);
    let c = chain_of(w.r, lk(), w.m[q]);
    if !w.m[q].own.contains(s) {
        let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
    }
}

/// Accepted: every step holds its depth's position and round, and its request's temperature and
/// seed.
proof fn control_leaves_accepted(w: Served, x: Leaves, q0: ReqSpec, q1: ReqSpec)
    requires
        two(w, x, q0, q1),
        w.r.ingress == leaves2(x, q0, q1, 1, true, false, false),
        leaves_among(w, |n: GraphNodeId| n == pos() || n == round() || n == temp() || n == seed()),
    ensures
        ok(w, x),
{
    reveal(leaves_ok);
    lemma_step_graph2(w);
    lemma_marks();
    assert forall|q: ReqId, s: StepId, n: GraphNodeId| #[trigger] ok_at(w, x, q, s, n) by {
        if w.m.contains_key(q) && (w.m[q].own.contains(s) || lk().marks(n, LeafDependence::ByPlace)
            && chain_of(w.r, lk(), w.m[q]).contains(s)) && n != lk().input_node && instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(w.d, n) {
            lemma_two_steps(w, x, q0, q1, q, s);
            let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s);
            assert(at(EdgeId(0)) == s.0 % 2 && at(EdgeId(1)) == 0);
            assert((x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(at(EdgeId(0)))));
            assert((x.place)(at, round()).meaning(w.sem.codecs) == Some((x.rv)(at(EdgeId(1)))));
            assert((x.request)(w.m[q].input, w.m[q].resolved_seed, at, temp()).meaning(w.sem.codecs)
                == Some(own(x, w.m[q], temp())));
            assert((x.request)(w.m[q].input, w.m[q].resolved_seed, at, seed()).meaning(w.sem.codecs)
                == Some(own(x, w.m[q], seed())));
        }
    }
    lemma_ok(w, x);
}

/// Refused at step 1 of request 0, leaf `n`, if the run does not hold `want` there.
proof fn lemma_refuse1(w: Served, x: Leaves, q0: ReqSpec, q1: ReqSpec, n: GraphNodeId)
    requires
        two(w, x, q0, q1),
        has(w, 1, n),
        n == pos() || n == temp() || n == seed(),
        !w.r.ingress.contains_key(v(1, n)) || leaf_value(
            w,
            lk(),
            x.place,
            x.request,
            q0,
            StepId(1),
            n,
        ).meaning(w.sem.codecs) != Some(w.r.ingress[v(1, n)]),
    ensures
        !ok(w, x),
{
    reveal(leaves_ok);
    lemma_step_graph2(w);
    assert(w.m[ReqId(0)].own.contains(StepId(1)));
    assert(instantiated(optimized_graph(w.d), w.r.step_graph, v(1, n)));
}

/// Refused: step 1 holds the position of depth 0, its neighbour's.
proof fn control_neighbour_position(w: Served, x: Leaves, q0: ReqSpec, q1: ReqSpec)
    requires
        two(w, x, q0, q1),
        w.r.ingress == leaves2(x, q0, q1, 0, true, false, false),
        has(w, 1, pos()),
        (x.pv)(0) != (x.pv)(1),
    ensures
        !ok(w, x),
{
    reveal(leaves_ok);
    lemma_step_graph2(w);
    lemma_marks();
    let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(1));
    assert((x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(1)));
    lemma_refuse1(w, x, q0, q1, pos());
}

/// Refused: step 1 has a position leaf, and none is staged.
proof fn control_position_not_staged(w: Served, x: Leaves, q0: ReqSpec, q1: ReqSpec)
    requires
        two(w, x, q0, q1),
        w.r.ingress == leaves2(x, q0, q1, 1, false, false, false),
        has(w, 1, pos()),
    ensures
        !ok(w, x),
{
    reveal(leaves_ok);
    assert(!w.r.ingress.contains_key(v(1, pos())));
    lemma_refuse1(w, x, q0, q1, pos());
}

/// Refused: step 1 of request 0 holds request 1's temperature.
proof fn control_settings_swapped(w: Served, x: Leaves, q0: ReqSpec, q1: ReqSpec)
    requires
        two(w, x, q0, q1),
        w.r.ingress == leaves2(x, q0, q1, 1, true, true, false),
        has(w, 1, temp()),
        own(x, q0, temp()) != own(x, q1, temp()),
    ensures
        !ok(w, x),
{
    reveal(leaves_ok);
    lemma_marks();
    let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(1));
    assert((x.request)(q0.input, q0.resolved_seed, at, temp()).meaning(w.sem.codecs) == Some(
        own(x, q0, temp()),
    ));
    lemma_refuse1(w, x, q0, q1, temp());
}

/// Refused: step 1 of request 0 holds request 1's seed: the seed is read from each request's
/// resolved seed.
proof fn control_seed_swapped(w: Served, x: Leaves, q0: ReqSpec, q1: ReqSpec)
    requires
        two(w, x, q0, q1),
        w.r.ingress == leaves2(x, q0, q1, 1, true, false, true),
        has(w, 1, seed()),
        own(x, q0, seed()) != own(x, q1, seed()),
    ensures
        !ok(w, x),
{
    reveal(leaves_ok);
    lemma_marks();
    let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(1));
    assert((x.request)(q0.input, q0.resolved_seed, at, seed()).meaning(w.sem.codecs) == Some(
        own(x, q0, seed()),
    ));
    lemma_refuse1(w, x, q0, q1, seed());
}

// ---------------------------------------------------------------- A shared prefix whose owner left
/// Step 0 is shared: request A (gone from the table) went on to step 1, request `q` to its own
/// step 2.
spec fn step_graph_shared() -> StepGraph {
    lone(seq![first(), after(0), after(0)])
}

/// Step 0 holds the position of depth `p0` and A's temperature `ta`; step 2 holds its own.
spec fn leaves_shared(x: Leaves, q: ReqSpec, p0: nat, ta: Tensor) -> IMap<ValueId, Tensor> {
    IMap::empty().insert(v(0, pos()), (x.pv)(p0)).insert(v(0, temp()), ta).insert(
        v(2, pos()),
        (x.pv)(1),
    ).insert(v(2, temp()), own(x, q, temp()))
}

/// Only `q` is in the table: its chain is steps 0 and 2, its base place 1 and only own step 2.
spec fn shared(w: Served, x: Leaves, q: ReqSpec) -> bool {
    &&& leaves_fix(w, x)
    &&& w.r.step_graph == step_graph_shared()
    &&& q.base == 1 && q.first_out == 2 && q.own == steps(2, 2)
    &&& w.m == Map::empty().insert(ReqId(0), q)
}

proof fn lemma_shared(w: Served)
    requires
        w.r.step_graph == step_graph_shared(),
        optimized_graph(w.d).padding.pad is None,
    ensures
        input_chain(w.r, lk(), StepId(2)) == seq![StepId(0), StepId(2)],
        steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(0))(EdgeId(0)) == 0,
        steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(2))(EdgeId(0)) == 1,
{
    let r = w.r;
    assert(r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(2), StepId(0));
    assert(seq![StepId(0)].push(StepId(2)) =~= seq![StepId(0), StepId(2)]);
    reveal_with_fuel(steps_before, 2);
}

/// Accepted: the shared step's position is right for `q`, and its temperature, A's, is not asked.
proof fn control_shared_owner_gone_ok(w: Served, x: Leaves, q: ReqSpec, ta: Tensor)
    requires
        shared(w, x, q),
        w.r.ingress == leaves_shared(x, q, 0, ta),
        leaves_among(w, |n: GraphNodeId| n == pos() || n == temp()),
    ensures
        ok(w, x),
{
    reveal(leaves_ok);
    lemma_shared(w);
    lemma_marks();
    let c = seq![StepId(0), StepId(2)];
    assert forall|qq: ReqId, s: StepId, n: GraphNodeId| #[trigger] ok_at(w, x, qq, s, n) by {
        if w.m.contains_key(qq) && (w.m[qq].own.contains(s) || lk().marks(
            n,
            LeafDependence::ByPlace,
        ) && chain_of(w.r, lk(), w.m[qq]).contains(s)) && n != lk().input_node && instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(w.d, n) {
            assert(chain_of(w.r, lk(), w.m[qq]) == c);
            if !w.m[qq].own.contains(s) {
                let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
            }
            let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s);
            assert((x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(at(EdgeId(0)))));
            assert((x.request)(q.input, q.resolved_seed, at, temp()).meaning(w.sem.codecs) == Some(
                own(x, q, temp()),
            ));
        }
    }
    lemma_ok(w, x);
}

/// Refused: the shared step below `q`'s base, whose owner left the table, holds the position of
/// depth 1.
proof fn control_shared_owner_gone_position(w: Served, x: Leaves, q: ReqSpec, ta: Tensor)
    requires
        shared(w, x, q),
        w.r.ingress == leaves_shared(x, q, 1, ta),
        has(w, 0, pos()),
        (x.pv)(0) != (x.pv)(1),
    ensures
        !ok(w, x),
{
    reveal(leaves_ok);
    lemma_shared(w);
    lemma_marks();
    assert(chain_of(w.r, lk(), w.m[ReqId(0)]) == seq![StepId(0), StepId(2)]);
    assert(seq![StepId(0), StepId(2)][0] == StepId(0));
    assert(chain_of(w.r, lk(), w.m[ReqId(0)]).contains(StepId(0)));
    let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(0));
    assert((x.place)(at, pos()).meaning(w.sem.codecs) == Some((x.pv)(0)));
    assert(instantiated(optimized_graph(w.d), w.r.step_graph, v(0, pos())));
}

// ---------------------------------------------------------------- Rounds
/// Step 0 is the prompt token; rounds 1 and 2 follow it on edge 0, and round 2 follows round 1 on
/// edge 1.
spec fn step_graph_rounds() -> StepGraph {
    lone(
        seq![
            first(),
            after(0),
            (StageId(0), IMap::empty().insert(EdgeId(0), StepId(0)).insert(EdgeId(1), StepId(1))),
        ],
    )
}

/// Round 1 holds round number `rv(0)`; round 2 holds `rv(r2)`.
spec fn rounds(w: Served, x: Leaves, q: ReqSpec, r2: nat) -> bool {
    &&& leaves_fix(w, x)
    &&& w.r.step_graph == step_graph_rounds()
    &&& w.r.ingress == IMap::empty().insert(v(1, round()), (x.rv)(0)).insert(
        v(2, round()),
        (x.rv)(r2),
    )
    &&& q.base == 0 && q.first_out == 1 && q.own == steps(0, 2)
    &&& w.m == Map::empty().insert(ReqId(0), q)
}

/// Refused: round 2 holds round 1's number (both rounds are one step after the prompt on edge 0;
/// only edge 1 tells them apart).
proof fn control_rounds_same_number(w: Served, x: Leaves, q: ReqSpec)
    requires
        rounds(w, x, q, 0),
        has(w, 2, round()),
        (x.rv)(0) != (x.rv)(1),
    ensures
        !ok(w, x),
{
    reveal(leaves_ok);
    lemma_marks();
    assert(w.r.step_graph.steps[2].parents.contains_key(EdgeId(1)));
    assert(w.r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    reveal_with_fuel(steps_before, 2);
    let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, StepId(2));
    assert(at(EdgeId(1)) == 1);
    assert((x.place)(at, round()).meaning(w.sem.codecs) == Some((x.rv)(1)));
    assert(w.m[ReqId(0)].own.contains(StepId(2)));
    assert(instantiated(optimized_graph(w.d), w.r.step_graph, v(2, round())));
}

} // verus!
