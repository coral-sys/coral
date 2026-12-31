//! Controls of [`request_map_ok`]: runs it must refuse, each beside an accepted twin that differs
//! only in the mistake.
//!
//! The runs have no padding stage. Their rows and meanings are any values ([`Rows`]); only the step
//! graph, the ingress, the fed set and the request table matter.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use super::super::step_rule::{GhostCommit, GhostCut, Delivered};
use coral_spec::serving::request::{Depth, ReqId, ReqInput, ReqSpec, RequestMap, Served};
#[cfg(verus_keep_ghost)]
use super::super::step_rule::{entry_owned, steps_owned};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, input_chain, input_tokens, input_value, last_input, load_step, steps_before,
    takes_input_token,
};
use coral_spec::model::value::TensorDataV;
use coral_spec::serving::links::{LeafDependence, LinksV};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::model::eval::{CodecEnv, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{instantiated, is_pad, parent};
use coral_spec::model::graph::{EdgeId, GraphNodeId, StageId, Step, StepGraph, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{input_node, step_has_invocation};
use coral_spec::execution::run::Run;

mod device_feed;
mod groups;
mod joint;
mod leaf_controls;
mod other_value;

verus! {

/// Links whose input edge is 0 and input node 0, with every stage 0; `first`: the first output step
/// is the last input step, on one chain edge; otherwise the steps that go on follow one another on
/// edge 1 (block diffusion's rounds).
spec fn links0(first: bool) -> LinksV {
    LinksV {
        across: if first {
            EdgeId(0)
        } else {
            EdgeId(1)
        },
        within: if first {
            EdgeId(0)
        } else {
            EdgeId(1)
        },
        kept: Seq::empty(),
        input_edge: EdgeId(0),
        input_node: GraphNodeId { base: 0, sub: 0 },
        input_first: first,
        input_stage: StageId(0),
        first_stage: StageId(0),
        stage: StageId(0),
        load_edge: EdgeId(7),
        load_stage: StageId(9),
        aux_input_kinds: Seq::empty(),
        fed: first,
        feed: None,
        output: GraphNodeId { base: 1, sub: 0 },
        leaves: Seq::empty(),
    }
}

spec fn lk() -> LinksV {
    links0(true)
}

/// The step graph of the steps `s`, each a stage and its parents. Each is computed alone; groups
/// would follow edge 0.
pub(super) open spec fn lone(s: Seq<(StageId, IMap<EdgeId, StepId>)>) -> StepGraph {
    StepGraph {
        steps: Seq::new(
            s.len(),
            |i: int| Step { stage: s[i].0, parents: s[i].1, last: StepId(i as nat) },
        ),
        group: EdgeId(0),
    }
}

/// In such a step graph nothing is computed together; and a rule with no kind of value asks nothing
/// more of a request that has only tokens.
pub(super) proof fn lemma_lone(w: Served, l: LinksV)
    requires
        forall|i: int|
            0 <= i < w.r.step_graph.steps.len() ==> (#[trigger] w.r.step_graph.steps[i]).last
                == StepId(i as nat),
    ensures
        groups_stay(w, l),
        l.aux_input_kinds.len() == 0 ==> values_loaded(w, l) && forall|c: Seq<StepId>, q: ReqSpec|
            q.input.inputs.len() <= 1 && (forall|i: int|
                0 <= i < c.len() ==> (#[trigger] c[i]).0 < w.r.step_graph.steps.len())
                ==> #[trigger] values_ok(w, l, c, q),
{
    reveal(steps_lone);
    lemma_lone_stay(w, l);
    if l.aux_input_kinds.len() == 0 {
        lemma_no_kind_loaded(w, l);
        assert forall|c: Seq<StepId>, q: ReqSpec|
            q.input.inputs.len() <= 1 && (forall|i: int|
                0 <= i < c.len() ==> (#[trigger] c[i]).0
                    < w.r.step_graph.steps.len()) implies #[trigger] values_ok(w, l, c, q) by {
            assert forall|i: int| 0 <= i < c.len() implies (#[trigger] c[i]).0
                < w.r.step_graph.steps.len() && group_of_one(w.r.step_graph, c[i]) by {
                assert(w.r.step_graph.steps[c[i].0 as int].last == StepId(c[i].0 as int as nat));
            }
            lemma_no_kind_values(w, l, c, q);
        }
    }
}

/// A step of stage 0 with no parent.
spec fn first() -> (StageId, IMap<EdgeId, StepId>) {
    (StageId(0), IMap::empty())
}

/// A step of stage 0 whose parent on edge 0 is step `p`.
spec fn after(p: nat) -> (StageId, IMap<EdgeId, StepId>) {
    (StageId(0), IMap::empty().insert(EdgeId(0), StepId(p)))
}

/// Requests' inputs, with two rows each, and the rows' meanings.
ghost struct Rows {
    /// Request 0's input.
    pub q0: ReqInput,
    /// Request 1's input.
    pub q1: ReqInput,
    /// What the four rows mean: request 0's two, then request 1's two.
    pub v: Seq<Tensor>,
    /// The one step, if any, whose stage lacks the input node.
    pub hole: nat,
}

/// `w` runs with no padding stage; every step of its step graph but `hole` has the input node;
/// request 0's rows mean `v[0]`, `v[1]`, and request 1's mean `v[2]`, `v[3]`.
spec fn rows_core(w: Served, x: Rows) -> bool {
    &&& optimized_graph(w.d).padding.pad is None
    &&& forall|s: StepId|
        #![trigger instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: GraphNodeId { base: 0, sub: 0 } })]
        s.0 < w.r.step_graph.steps.len() && s.0 != x.hole ==> instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: GraphNodeId { base: 0, sub: 0 } },
        )
    &&& !instantiated(
        optimized_graph(w.d),
        w.r.step_graph,
        ValueId { step: StepId(x.hole), node: GraphNodeId { base: 0, sub: 0 } },
    )
    &&& x.v.len() == 4
    &&& x.q0.inputs.len() == 1 && x.q1.inputs.len() == 1
    &&& input_tokens(x.q0).len() == 2 && input_tokens(x.q1).len() == 2
    &&& input_tokens(x.q0)[0].meaning(w.sem.codecs) == Some(x.v[0]) && input_tokens(
        x.q0,
    )[1].meaning(w.sem.codecs) == Some(x.v[1])
    &&& input_tokens(x.q1)[0].meaning(w.sem.codecs) == Some(x.v[2]) && input_tokens(
        x.q1,
    )[1].meaning(w.sem.codecs) == Some(x.v[3])
}

/// [`rows_core`] with every step of the step graph having the input node.
spec fn rows_ok(w: Served, x: Rows) -> bool {
    rows_core(w, x) && x.hole >= 100
}

/// The steps numbered `lo` to `hi`.
spec fn steps(lo: nat, hi: nat) -> ISet<StepId> {
    ISet::new(|s: StepId| lo <= s.0 <= hi)
}

/// The entry of the request table for input `q`, with seed 0.
spec fn spec_of(q: ReqInput, base: nat, first_out: nat, own: ISet<StepId>) -> ReqSpec {
    ReqSpec { input: q, resolved_seed: 0, base, first_out, own }
}

spec fn at(s: nat) -> ValueId {
    input_value(lk(), StepId(s))
}

// ---------------------------------------------------------------- Two requests
/// Steps 0 -> 1 and 2 -> 3; with `cross`, step 3 follows step 0 instead (request 1 reads request
/// 0's row). Step 1 is of stage `st1`.
spec fn step_graph(cross: bool, st1: nat) -> StepGraph {
    lone(
        seq![
            first(),
            (StageId(st1), after(0).1),
            first(),
            after(
                if cross {
                    0
                } else {
                    2
                },
            ),
        ],
    )
}

/// Steps 0 to 3 hold `v[0]` to `v[3]`; with `swap`, steps 0 and 1 hold `v[1]` and `v[0]`.
spec fn ingress(x: Rows, swap: bool) -> IMap<ValueId, Tensor> {
    IMap::empty().insert(
        at(0),
        if swap {
            x.v[1]
        } else {
            x.v[0]
        },
    ).insert(
        at(1),
        if swap {
            x.v[0]
        } else {
            x.v[1]
        },
    ).insert(at(2), x.v[2]).insert(at(3), x.v[3])
}

/// Request 0 owns steps 0 and 1 (`own0_hi` is its last), request 1 steps 2 and 3.
spec fn table(x: Rows, own0_hi: nat) -> Map<ReqId, ReqSpec> {
    Map::empty().insert(ReqId(0), spec_of(x.q0, 0, 1, steps(0, own0_hi))).insert(
        ReqId(1),
        spec_of(x.q1, 0, 3, steps(2, 3)),
    )
}

/// The run of two requests.
spec fn two(
    w: Served,
    x: Rows,
    cross: bool,
    st1: nat,
    swap: bool,
    fed: ISet<ValueId>,
    own0_hi: nat,
) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph(cross, st1)
    &&& w.r.ingress == ingress(x, swap)
    &&& w.r.engine_fed == fed
    &&& w.m == table(x, own0_hi)
}

/// The parents on edge 0 and the chains of the two runs' last input steps.
proof fn lemma_step_graph(r: Run, cross: bool, st1: nat)
    requires
        r.step_graph == step_graph(cross, st1),
    ensures
        input_chain(r, lk(), StepId(1)) == seq![StepId(0), StepId(1)],
        input_chain(r, lk(), StepId(3)) == seq![
            StepId(
                if cross {
                    0
                } else {
                    2
                },
            ),
            StepId(3),
        ],
        forall|e: EdgeId|
            parent(r.step_graph, StepId(0), e) is None && parent(
                r.step_graph,
                StepId(2),
                e,
            ) is None,
        forall|e: EdgeId|
            e != EdgeId(0) ==> parent(r.step_graph, StepId(1), e) is None && parent(
                r.step_graph,
                StepId(3),
                e,
            ) is None,
{
    let p3 = StepId(
        if cross {
            0
        } else {
            2
        },
    );
    assert(r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    assert(r.step_graph.steps[3].parents.contains_key(EdgeId(0)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(2));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(1), StepId(0));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(3), p3);
    assert(seq![StepId(0)].push(StepId(1)) =~= seq![StepId(0), StepId(1)]);
    assert(seq![p3].push(StepId(3)) =~= seq![p3, StepId(3)]);
}

/// What request `k` (0 or 1) of the run of two requests reads stays inside it.
proof fn lemma_two_parents(w: Served, x: Rows, k: nat)
    requires
        two(w, x, false, 0, false, ISet::empty(), 1),
        k == 0 || k == 1,
    ensures
        parents_stay(
            w,
            lk(),
            w.m[ReqId(k as u64)].input,
            seq![StepId(2 * k), StepId(2 * k + 1)],
            w.m[ReqId(k as u64)].own,
        ),
{
    reveal(parents_in);
    reveal(parents_stay);
    lemma_step_graph(w.r, false, 0);
    let q = w.m[ReqId(k as u64)];
    let c = seq![StepId(2 * k), StepId(2 * k + 1)];
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        lk(),
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(2 * k) || s == StepId(2 * k + 1));
        assert(c[0] == StepId(2 * k));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        lk(),
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {
        assert(c[0] == StepId(2 * k));
    }
}

/// Request `k` (0 or 1) of the run of two requests took in its rows, and its own input steps are
/// those of its chain from its base on (`own_input`).
proof fn lemma_req_input(w: Served, x: Rows, k: nat)
    requires
        two(w, x, false, 0, false, ISet::empty(), 1),
        k == 0 || k == 1,
    ensures
        took_input_tokens(
            w.r,
            lk(),
            w.sem.codecs,
            seq![StepId(2 * k), StepId(2 * k + 1)],
            input_tokens(w.m[ReqId(k as u64)].input),
        ),
        own_input(w.r, lk(), seq![StepId(2 * k), StepId(2 * k + 1)], w.m[ReqId(k as u64)]),
{
    reveal(took_input_tokens);
    reveal(own_input);
    let c = seq![StepId(2 * k), StepId(2 * k + 1)];
    assert(c[0] == StepId(2 * k) && c[1] == StepId(2 * k + 1));
    assert(takes_input_token(w.r, lk(), c[0]) && takes_input_token(w.r, lk(), c[1]));
}

/// Request `k` (0 or 1) of the run of two requests is in place.
proof fn lemma_req(w: Served, x: Rows, k: nat)
    requires
        two(w, x, false, 0, false, ISet::empty(), 1),
        k == 0 || k == 1,
    ensures
        request_ok(w, lk(), w.m[ReqId(k as u64)]),
{
    lemma_lone(w, lk());
    reveal(request_ok);
    reveal(input_token_step);
    lemma_step_graph(w.r, false, 0);
    lemma_two_parents(w, x, k);
    lemma_req_input(w, x, k);
    let q = w.m[ReqId(k as u64)];
    let c = seq![StepId(2 * k), StepId(2 * k + 1)];
    assert(chain_of(w.r, lk(), q) == c);
    assert forall|s: StepId| #[trigger] q.own.contains(s) && !c.contains(s) implies !client_row(
        w.r,
        lk(),
        s,
    ) by {
        assert(s == StepId(2 * k) || s == StepId(2 * k + 1));
        assert(c[0] == StepId(2 * k) && c[1] == StepId(2 * k + 1));
    }
}

/// The accepted twin: both requests in place.
proof fn control_accepted(w: Served, x: Rows)
    requires
        two(w, x, false, 0, false, ISet::empty(), 1),
    ensures
        request_map_ok(w, lk()),
{
    lemma_lone(w, lk());
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_req(w, x, 0);
    lemma_req(w, x, 1);
}

/// Refused: request 0's two rows are held in the wrong order.
proof fn control_rows_swapped(w: Served, x: Rows)
    requires
        two(w, x, false, 0, true, ISet::empty(), 1),
        x.v[0] != x.v[1],
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    lemma_step_graph(w.r, false, 0);
    assert(chain_of(w.r, lk(), w.m[ReqId(0)])[0] == StepId(0));
    assert(takes_input_token(w.r, lk(), StepId(0)));
    assert(!request_ok(w, lk(), w.m[ReqId(0)]));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: request 0's second row is one the engine fed, not the client.
proof fn control_fed_as_client(w: Served, x: Rows)
    requires
        two(w, x, false, 0, false, ISet::empty().insert(at(1)), 1),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(own_input);
    lemma_step_graph(w.r, false, 0);
    let c = chain_of(w.r, lk(), w.m[ReqId(0)]);
    assert(c[1] == StepId(1) && w.m[ReqId(0)].own.contains(c[1]));
    assert(!client_row(w.r, lk(), c[1]));
    assert(!request_ok(w, lk(), w.m[ReqId(0)]));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: request 0's first output step is a fill step, not of the output stage.
proof fn control_first_out_fill_step(w: Served, x: Rows)
    requires
        two(w, x, false, 1, false, ISet::empty(), 1),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    assert(!request_ok(w, lk(), w.m[ReqId(0)]));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: two requests own one step (request 0's own steps run into request 1's).
proof fn control_two_owners(w: Served, x: Rows)
    requires
        two(w, x, false, 0, false, ISet::empty(), 2),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    assert(w.m[ReqId(0)].own.contains(StepId(2)) && w.m[ReqId(1)].own.contains(StepId(2)));
}

// ---------------------------------------------------------------- One request and a generated step
/// Steps 0 -> 1 -> 2, all of stage 0.
spec fn step_graph3() -> StepGraph {
    lone(seq![first(), after(0), after(1)])
}

proof fn lemma_step_graph3(r: Run)
    requires
        r.step_graph == step_graph3(),
    ensures
        parent(r.step_graph, StepId(2), EdgeId(0)) == Some(StepId(1)),
        input_chain(r, lk(), StepId(1)) == seq![StepId(0), StepId(1)],
        input_chain(r, lk(), StepId(2)).len() == 3,
        forall|e: EdgeId| parent(r.step_graph, StepId(0), e) is None,
        forall|e: EdgeId|
            e != EdgeId(0) ==> parent(r.step_graph, StepId(1), e) is None && parent(
                r.step_graph,
                StepId(2),
                e,
            ) is None,
{
    assert(r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    assert(r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(1), StepId(0));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(2), StepId(1));
    assert(seq![StepId(0)].push(StepId(1)) =~= seq![StepId(0), StepId(1)]);
}

/// One request owning steps 0 to 2, with rows at steps 0 and 1 and, when `row2`, a row at step 2,
/// fed when `fed2`.
spec fn one(w: Served, x: Rows, l: LinksV, first_out: nat, row2: bool, fed2: bool) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph3()
    &&& w.r.ingress == if row2 {
        IMap::empty().insert(at(0), x.v[0]).insert(at(1), x.v[1]).insert(at(2), x.v[2])
    } else {
        IMap::empty().insert(at(0), x.v[0]).insert(at(1), x.v[1])
    }
    &&& w.r.engine_fed == if fed2 {
        ISet::empty().insert(at(2))
    } else {
        ISet::<ValueId>::empty()
    }
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 0, first_out, steps(0, 2)))
}

/// What the one request reads stays inside it.
proof fn lemma_one_parents(w: Served, x: Rows, l: LinksV, first_out: nat, row2: bool, fed2: bool)
    requires
        one(w, x, l, first_out, row2, fed2),
        l == links0(first_out == 1),
    ensures
        parents_stay(w, l, w.m[ReqId(0)].input, seq![StepId(0), StepId(1)], w.m[ReqId(0)].own),
{
    reveal(parents_in);
    reveal(parents_stay);
    lemma_step_graph3(w.r);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(0), StepId(1)];
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        l,
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(0) || s == StepId(1) || s == StepId(2));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        l,
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {
        assert(c[1] == StepId(1));
    }
}

/// The one request took in its rows, and its own input steps are those of its chain from its base
/// on (`own_input`).
proof fn lemma_one_input(w: Served, x: Rows, l: LinksV, first_out: nat, row2: bool, fed2: bool)
    requires
        one(w, x, l, first_out, row2, fed2),
        l == links0(first_out == 1),
        first_out == 1 || first_out == 2 && !row2,
    ensures
        took_input_tokens(
            w.r,
            l,
            w.sem.codecs,
            seq![StepId(0), StepId(1)],
            input_tokens(w.m[ReqId(0)].input),
        ),
        own_input(w.r, l, seq![StepId(0), StepId(1)], w.m[ReqId(0)]),
{
    reveal(took_input_tokens);
    reveal(own_input);
    let c = seq![StepId(0), StepId(1)];
    assert(c[0] == StepId(0) && c[1] == StepId(1));
    assert(takes_input_token(w.r, l, c[0]) && takes_input_token(w.r, l, c[1]));
}

/// The one request is in place when its step 2 holds no client row.
proof fn lemma_one(w: Served, x: Rows, l: LinksV, first_out: nat, row2: bool, fed2: bool)
    requires
        one(w, x, l, first_out, row2, fed2),
        l == links0(first_out == 1),
        first_out == 1 || first_out == 2 && !row2,
        row2 ==> fed2,
    ensures
        request_map_ok(w, l),
{
    lemma_lone(w, l);
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_step_graph3(w.r);
    lemma_one_parents(w, x, l, first_out, row2, fed2);
    lemma_one_input(w, x, l, first_out, row2, fed2);
    let q = w.m[ReqId(0)];
    assert(input_chain(w.r, l, StepId(1)) == input_chain(w.r, lk(), StepId(1)));
    assert(last_input(w.r, l, q) == Some(StepId(1)));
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

/// Accepted: block diffusion's shape. The first output step, step 2, takes in no row and follows
/// the last input step.
proof fn control_first_output_takes_no_row(w: Served, x: Rows)
    requires
        one(w, x, links0(false), 2, false, false),
    ensures
        request_map_ok(w, links0(false)),
{
    lemma_lone(w, links0(false));
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_one(w, x, links0(false), 2, false, false);
}

/// Accepted: a generated step whose token the engine fed.
proof fn control_generated_step_fed(w: Served, x: Rows)
    requires
        one(w, x, lk(), 1, true, true),
    ensures
        request_map_ok(w, lk()),
{
    lemma_lone(w, lk());
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_one(w, x, lk(), 1, true, true);
}

/// Refused: a generated step after the prompt holds a client row.
proof fn control_stray_client_row(w: Served, x: Rows)
    requires
        one(w, x, lk(), 1, true, false),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_step_graph3(w.r);
    let q = w.m[ReqId(0)];
    assert(chain_of(w.r, lk(), q) == seq![StepId(0), StepId(1)]);
    assert(q.own.contains(StepId(2)) && !seq![StepId(0), StepId(1)].contains(StepId(2)));
    assert(client_row(w.r, lk(), StepId(2)));
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

// ---------------------------------------------------------------- What a step reads
/// A step of stage 0 with parent `p0` on edge 0, if any, and `p1` on edge 1, if any.
spec fn step2(p0: Option<nat>, p1: Option<nat>) -> (StageId, IMap<EdgeId, StepId>) {
    let a: IMap<EdgeId, StepId> = match p0 {
        Some(p) => IMap::empty().insert(EdgeId(0), StepId(p)),
        None => IMap::empty(),
    };
    (
        StageId(0),
        match p1 {
            Some(p) => a.insert(EdgeId(1), StepId(p)),
            None => a,
        },
    )
}

/// Step 0 is no request's. The request's input steps are 1 -> 2, and its generated step 3 follows 2
/// and reads step `p` on edge 1.
spec fn step_graph_gen(p: nat) -> StepGraph {
    lone(seq![first(), first(), after(1), step2(Some(2), Some(p))])
}

/// The request owns steps 1 to 3; step 3's token was fed.
spec fn gen(w: Served, x: Rows, p: nat) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph_gen(p)
    &&& w.r.ingress == IMap::empty().insert(at(1), x.v[0]).insert(at(2), x.v[1]).insert(
        at(3),
        x.v[2],
    )
    &&& w.r.engine_fed == ISet::empty().insert(at(3))
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 0, 2, steps(1, 3)))
}

/// The chain of the request's last input step in [`step_graph_gen`].
proof fn lemma_gen_chain(r: Run, p: nat)
    requires
        r.step_graph == step_graph_gen(p),
        p < 3,
    ensures
        input_chain(r, lk(), StepId(2)) == seq![StepId(1), StepId(2)],
        parent(r.step_graph, StepId(3), EdgeId(1)) == Some(StepId(p)),
{
    assert(r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    assert(r.step_graph.steps[3].parents.contains_key(EdgeId(1)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(1));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(2), StepId(1));
    assert(seq![StepId(1)].push(StepId(2)) =~= seq![StepId(1), StepId(2)]);
}

/// The request of [`gen`] took in its rows, and its own input steps are those of its chain from its
/// base on (`own_input`).
proof fn lemma_gen_input(w: Served, x: Rows)
    requires
        gen(w, x, 1),
    ensures
        took_input_tokens(
            w.r,
            lk(),
            w.sem.codecs,
            seq![StepId(1), StepId(2)],
            input_tokens(w.m[ReqId(0)].input),
        ),
        own_input(w.r, lk(), seq![StepId(1), StepId(2)], w.m[ReqId(0)]),
{
    reveal(took_input_tokens);
    reveal(own_input);
    let c = seq![StepId(1), StepId(2)];
    assert(c[0] == StepId(1) && c[1] == StepId(2));
    assert(takes_input_token(w.r, lk(), c[0]) && takes_input_token(w.r, lk(), c[1]));
}

/// What the request of [`gen`] reads stays inside it, when step 3 reads step 1.
proof fn lemma_gen_parents(w: Served, x: Rows)
    requires
        gen(w, x, 1),
    ensures
        parents_stay(w, lk(), w.m[ReqId(0)].input, seq![StepId(1), StepId(2)], w.m[ReqId(0)].own),
{
    reveal(parents_in);
    reveal(parents_stay);
    lemma_gen_chain(w.r, 1);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(c[0] == StepId(1) && c[1] == StepId(2));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        lk(),
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(1) || s == StepId(2) || s == StepId(3));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        lk(),
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
}

/// Accepted: the generated step reads, on edge 1, the request's own first input step.
proof fn control_reads_own_step(w: Served, x: Rows)
    requires
        gen(w, x, 1),
    ensures
        request_map_ok(w, lk()),
{
    lemma_lone(w, lk());
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_gen_chain(w.r, 1);
    lemma_gen_input(w, x);
    lemma_gen_parents(w, x);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(chain_of(w.r, lk(), q) == c);
    assert forall|s: StepId| #[trigger] q.own.contains(s) && !c.contains(s) implies !client_row(
        w.r,
        lk(),
        s,
    ) by {
        assert(s == StepId(3));
    }
}

/// Refused: the generated step reads, on edge 1, step 0, which is neither its request's nor on its
/// chain (`parents_stay`, own steps).
proof fn control_reads_foreign_step(w: Served, x: Rows)
    requires
        gen(w, x, 0),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(parents_in);
    reveal(input_token_step);
    reveal(parents_stay);
    lemma_gen_chain(w.r, 0);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(chain_of(w.r, lk(), q) == c);
    assert(q.own.contains(StepId(3)));
    assert(!parents_in(
        w,
        lk(),
        q.input,
        StepId(3),
        |p: StepId| q.own.contains(p) || c.contains(p),
    ));
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

/// Step 0 is another request's. Step 1 is a shared step on the request's chain, which reads step 0
/// on edge 1 when `kept`; step 2 is the request's own input step after it.
spec fn step_graph_shared(kept: bool) -> StepGraph {
    lone(
        seq![
            first(),
            step2(
                None,
                if kept {
                    Some(0)
                } else {
                    None
                },
            ),
            after(1),
        ],
    )
}

/// The request's rows are held by the shared step 1 and its own step 2.
spec fn shared(w: Served, x: Rows, kept: bool) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph_shared(kept)
    &&& w.r.ingress == IMap::empty().insert(at(1), x.v[0]).insert(at(2), x.v[1])
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 1, 2, steps(2, 2)))
}

proof fn lemma_shared_chain(r: Run, kept: bool)
    requires
        r.step_graph == step_graph_shared(kept),
    ensures
        input_chain(r, lk(), StepId(2)) == seq![StepId(1), StepId(2)],
        kept ==> parent(r.step_graph, StepId(1), EdgeId(1)) == Some(StepId(0)),
        !kept ==> forall|e: EdgeId| parent(r.step_graph, StepId(1), e) is None,
        forall|e: EdgeId| e != EdgeId(0) ==> parent(r.step_graph, StepId(2), e) is None,
{
    assert(r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    if kept {
        assert(r.step_graph.steps[1].parents.contains_key(EdgeId(1)));
    }
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(1));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(2), StepId(1));
    assert(seq![StepId(1)].push(StepId(2)) =~= seq![StepId(1), StepId(2)]);
}

/// Accepted: a shared prefix step that reads nothing off the chain.
proof fn control_shared_step_ok(w: Served, x: Rows)
    requires
        shared(w, x, false),
    ensures
        request_map_ok(w, lk()),
{
    lemma_lone(w, lk());
    reveal(request_map_ok);
    reveal(parents_in);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    reveal(own_input);
    reveal(parents_stay);
    lemma_shared_chain(w.r, false);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(chain_of(w.r, lk(), q) == c);
    assert(c[0] == StepId(1) && c[1] == StepId(2));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        lk(),
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(2));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        lk(),
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
}

/// Refused: the shared step on the request's chain reads, on edge 1, another request's step off the
/// chain (`parents_stay`, chain steps).
proof fn control_shared_step_reads_foreign(w: Served, x: Rows)
    requires
        shared(w, x, true),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(parents_in);
    reveal(input_token_step);
    reveal(parents_stay);
    lemma_shared_chain(w.r, true);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(chain_of(w.r, lk(), q) == c);
    assert(c[0] == StepId(1));
    assert(!parents_in(w, lk(), q.input, c[0], |p: StepId| c.contains(p)));
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

/// The prompt steps 0 -> 1, a first round 2 after step 1, and a round 3 after step 1 that follows
/// round 2 on edge 1.
spec fn step_graph_rounds() -> StepGraph {
    lone(seq![first(), after(0), after(1), step2(Some(1), Some(2))])
}

/// One request whose first output step is round `f`.
spec fn rounds(w: Served, x: Rows, f: nat) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph_rounds()
    &&& w.r.ingress == IMap::empty().insert(at(0), x.v[0]).insert(at(1), x.v[1])
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 0, f, steps(0, 3)))
}

/// Refused: the first output step is round 3, which follows round 2 of the same request on the edge
/// between records, so it is not the first round.
proof fn control_first_out_after_a_round(w: Served, x: Rows)
    requires
        rounds(w, x, 3),
    ensures
        !request_map_ok(w, links0(false)),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    assert(w.r.step_graph.steps[3].parents.contains_key(EdgeId(1)));
    assert(parent(w.r.step_graph, StepId(3), EdgeId(1)) == Some(StepId(2)));
    assert(!request_ok(w, links0(false), w.m[ReqId(0)]));
    assert(w.m.contains_key(ReqId(0)));
}

// ---------------------------------------------------------------- The load step
/// Step 0 is the load step (stage 9). The request's input steps 1 -> 2 have it as their parent on
/// the load edge 7.
spec fn step_graph_load() -> StepGraph {
    lone(
        seq![
            (StageId(9), IMap::empty()),
            (StageId(0), IMap::empty().insert(EdgeId(7), StepId(0))),
            (StageId(0), IMap::empty().insert(EdgeId(0), StepId(1)).insert(EdgeId(7), StepId(0))),
        ],
    )
}

/// One request owning steps 1 and 2; with `row0`, the load step holds a client row.
spec fn load(w: Served, x: Rows, row0: bool) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph_load()
    &&& w.r.ingress == if row0 {
        IMap::empty().insert(at(0), x.v[2]).insert(at(1), x.v[0]).insert(at(2), x.v[1])
    } else {
        IMap::empty().insert(at(1), x.v[0]).insert(at(2), x.v[1])
    }
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 0, 2, steps(1, 2)))
}

proof fn lemma_load(r: Run)
    requires
        r.step_graph == step_graph_load(),
    ensures
        input_chain(r, lk(), StepId(2)) == seq![StepId(1), StepId(2)],
        forall|e: EdgeId| e != EdgeId(7) ==> parent(r.step_graph, StepId(1), e) is None,
        parent(r.step_graph, StepId(1), EdgeId(7)) == Some(StepId(0)),
        forall|e: EdgeId|
            e != EdgeId(0) && e != EdgeId(7) ==> parent(r.step_graph, StepId(2), e) is None,
        parent(r.step_graph, StepId(2), EdgeId(7)) == Some(StepId(0)),
{
    assert(r.step_graph.steps[1].parents.contains_key(EdgeId(7)));
    assert(r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    assert(r.step_graph.steps[2].parents.contains_key(EdgeId(7)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(1));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(2), StepId(1));
    assert(seq![StepId(1)].push(StepId(2)) =~= seq![StepId(1), StepId(2)]);
}

/// The request of [`load`] took in its rows, and its own input steps are those of its chain from
/// its base on (`own_input`).
proof fn lemma_load_input(w: Served, x: Rows)
    requires
        load(w, x, false),
    ensures
        took_input_tokens(
            w.r,
            lk(),
            w.sem.codecs,
            seq![StepId(1), StepId(2)],
            input_tokens(w.m[ReqId(0)].input),
        ),
        own_input(w.r, lk(), seq![StepId(1), StepId(2)], w.m[ReqId(0)]),
{
    reveal(took_input_tokens);
    reveal(own_input);
    let c = seq![StepId(1), StepId(2)];
    assert(c[0] == StepId(1) && c[1] == StepId(2));
    assert(takes_input_token(w.r, lk(), c[0]) && takes_input_token(w.r, lk(), c[1]));
}

/// What the request of [`load`] reads stays inside it, with the load step on the load edge.
proof fn lemma_load_parents(w: Served, x: Rows)
    requires
        load(w, x, false),
    ensures
        parents_stay(w, lk(), w.m[ReqId(0)].input, seq![StepId(1), StepId(2)], w.m[ReqId(0)].own),
{
    reveal(parents_in);
    reveal(parents_stay);
    lemma_load(w.r);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(c[0] == StepId(1) && c[1] == StepId(2));
    assert(load_step(w, lk(), StepId(0)));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        lk(),
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(1) || s == StepId(2));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        lk(),
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
}

/// Accepted: the request's steps read the load step on the load edge.
proof fn control_load_step_parent(w: Served, x: Rows)
    requires
        load(w, x, false),
    ensures
        request_map_ok(w, lk()),
{
    lemma_lone(w, lk());
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_load(w.r);
    lemma_load_input(w, x);
    lemma_load_parents(w, x);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(chain_of(w.r, lk(), q) == c);
}

/// Refused: the load step holds a client row, so it is no load step, and the request's steps read a
/// step that is not theirs.
proof fn control_load_step_with_client_row(w: Served, x: Rows)
    requires
        load(w, x, true),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(parents_in);
    reveal(input_token_step);
    reveal(parents_stay);
    lemma_load(w.r);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(chain_of(w.r, lk(), q) == c);
    assert(c[0] == StepId(1) && c[1] == StepId(2));
    assert(client_row(w.r, lk(), StepId(0)));
    assert(!c.contains(StepId(0)));
    assert(!parents_in(w, lk(), q.input, c[0], |p: StepId| c.contains(p)));
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

// ---------------------------------------------------------------- A shared page of generated
// tokens
/// The shared step 1 holds `word`, which the engine fed for another request (gone from the table);
/// the request's own step 2 holds its second row.
spec fn shared_fed(w: Served, x: Rows, word: Tensor) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph_shared(false)
    &&& w.r.ingress == IMap::empty().insert(at(1), word).insert(at(2), x.v[1])
    &&& w.r.engine_fed == ISet::empty().insert(at(1))
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 1, 2, steps(2, 2)))
}

/// Accepted: the request shares a step whose token another request generated, and the token equals
/// its first row.
proof fn control_shares_generated_token(w: Served, x: Rows)
    requires
        shared_fed(w, x, x.v[0]),
    ensures
        request_map_ok(w, lk()),
{
    lemma_lone(w, lk());
    reveal(request_map_ok);
    reveal(parents_in);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    reveal(own_input);
    reveal(parents_stay);
    lemma_shared_chain(w.r, false);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(chain_of(w.r, lk(), q) == c);
    assert(c[0] == StepId(1) && c[1] == StepId(2));
    assert(takes_input_token(w.r, lk(), c[0]) && takes_input_token(w.r, lk(), c[1]));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        lk(),
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(2));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        lk(),
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
}

/// Refused: the same, but the generated token differs from the request's first row.
proof fn control_shares_wrong_generated_token(w: Served, x: Rows)
    requires
        shared_fed(w, x, x.v[2]),
        x.v[0] != x.v[2],
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    lemma_shared_chain(w.r, false);
    let q = w.m[ReqId(0)];
    assert(chain_of(w.r, lk(), q)[0] == StepId(1));
    assert(takes_input_token(w.r, lk(), StepId(1)));
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

// ---------------------------------------------------------------- The stage of a shared step
/// Links with three stages: input 0, first output 1, going on 2; `fed`: a step that goes on takes
/// its token at the input node.
spec fn links3(fed: bool) -> LinksV {
    LinksV {
        input_stage: StageId(0),
        first_stage: StageId(1),
        stage: StageId(2),
        fed,
        ..links0(true)
    }
}

/// Step 0, of stage `st0`, is a shared step whose token another request generated; step 1, of the
/// first-output stage, is the request's own last input step.
spec fn step_graph_staged(st0: nat) -> StepGraph {
    lone(
        seq![
            (StageId(st0), IMap::empty()),
            (StageId(1), IMap::empty().insert(EdgeId(0), StepId(0))),
        ],
    )
}

/// The request shares step 0 (its token fed for a request gone from the table) and owns step 1.
spec fn staged(w: Served, x: Rows, st0: nat) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph_staged(st0)
    &&& w.r.ingress == IMap::empty().insert(at(0), x.v[0]).insert(at(1), x.v[1])
    &&& w.r.engine_fed == ISet::empty().insert(at(0))
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 1, 1, steps(1, 1)))
}

proof fn lemma_staged(r: Run, st0: nat)
    requires
        r.step_graph == step_graph_staged(st0),
    ensures
        input_chain(r, lk(), StepId(1)) == seq![StepId(0), StepId(1)],
        forall|e: EdgeId| parent(r.step_graph, StepId(0), e) is None,
        forall|e: EdgeId| e != EdgeId(0) ==> parent(r.step_graph, StepId(1), e) is None,
{
    assert(r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(1), StepId(0));
    assert(seq![StepId(0)].push(StepId(1)) =~= seq![StepId(0), StepId(1)]);
}

/// Accepted: the shared step is a step that went on, and such steps take their token at the input
/// node.
proof fn control_shared_fed_step(w: Served, x: Rows)
    requires
        staged(w, x, 2),
    ensures
        request_map_ok(w, links3(true)),
{
    lemma_lone(w, links3(true));
    reveal(request_map_ok);
    reveal(parents_in);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    reveal(own_input);
    reveal(parents_stay);
    let l = links3(true);
    lemma_staged(w.r, 2);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(0), StepId(1)];
    assert(input_chain(w.r, l, StepId(1)) == input_chain(w.r, lk(), StepId(1)));
    assert(chain_of(w.r, l, q) == c);
    assert(c[0] == StepId(0) && c[1] == StepId(1));
    assert(takes_input_token(w.r, l, c[0]) && takes_input_token(w.r, l, c[1]));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        l,
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(1));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        l,
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
}

/// Refused: the same step under a rule whose steps that go on read their token through a window
/// (`fed` false): the step never computed on the token at its input node.
proof fn control_shared_step_not_fed(w: Served, x: Rows)
    requires
        staged(w, x, 2),
    ensures
        !request_map_ok(w, links3(false)),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    let l = links3(false);
    lemma_staged(w.r, 2);
    let q = w.m[ReqId(0)];
    assert(input_chain(w.r, l, StepId(1)) == input_chain(w.r, lk(), StepId(1)));
    assert(chain_of(w.r, l, q)[0] == StepId(0));
    assert(!input_token_stage(l, w.r.step_graph.steps[0].stage));
    assert(!request_ok(w, l, q));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: the shared step is of a stage that is not one of those that take in a row (another
/// rule's, say), so it may read an output back.
proof fn control_shared_step_foreign_stage(w: Served, x: Rows)
    requires
        staged(w, x, 5),
    ensures
        !request_map_ok(w, links3(true)),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    let l = links3(true);
    lemma_staged(w.r, 5);
    let q = w.m[ReqId(0)];
    assert(input_chain(w.r, l, StepId(1)) == input_chain(w.r, lk(), StepId(1)));
    assert(chain_of(w.r, l, q)[0] == StepId(0));
    assert(!input_token_stage(l, w.r.step_graph.steps[0].stage));
    assert(!request_ok(w, l, q));
    assert(w.m.contains_key(ReqId(0)));
}

// ---------------------------------------------------------------- Each mistake alone
/// Steps 0 -> 1 and 2, and step 3 after step 0. Request 0 owns 0 and 1; request 1's chain is steps
/// 0 and 3, it shares step 0 (place 0) and owns step 3. Steps hold `v[0]`, `v[1]`, `v[2]`, `v[3]`.
spec fn cross(w: Served, x: Rows) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph(true, 0)
    &&& w.r.ingress == ingress(x, false)
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 0, 1, steps(0, 1))).insert(
        ReqId(1),
        spec_of(x.q1, 1, 3, ISet::empty().insert(StepId(3))),
    )
}

/// Refused, for its token alone: request 1's chain runs through request 0's step 0, a shared step
/// allowed by every other clause, but that step holds `v[0]`, not request 1's first row `v[2]`.
proof fn control_reads_other_request(w: Served, x: Rows)
    requires
        cross(w, x),
        x.v[0] != x.v[2],
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    lemma_step_graph(w.r, true, 0);
    assert(chain_of(w.r, lk(), w.m[ReqId(1)])[0] == StepId(0));
    assert(takes_input_token(w.r, lk(), StepId(0)));
    assert(!request_ok(w, lk(), w.m[ReqId(1)]));
    assert(w.m.contains_key(ReqId(1)));
}

/// Steps 0 -> 1, both with the input node; step 1 holds a row exactly when `row1`. One request owns
/// both, its first output at step 1.
spec fn two_steps(w: Served, x: Rows, row1: bool) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == lone(seq![first(), after(0)])
    &&& w.r.ingress == if row1 {
        IMap::empty().insert(at(0), x.v[0]).insert(at(1), x.v[1])
    } else {
        IMap::empty().insert(at(0), x.v[0])
    }
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 0, 1, steps(0, 1)))
}

proof fn lemma_two_steps_chain(r: Run)
    requires
        r.step_graph == lone(seq![first(), after(0)]),
    ensures
        input_chain(r, lk(), StepId(1)) == seq![StepId(0), StepId(1)],
        forall|e: EdgeId| parent(r.step_graph, StepId(0), e) is None,
        forall|e: EdgeId| e != EdgeId(0) ==> parent(r.step_graph, StepId(1), e) is None,
{
    assert(r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(1), StepId(0));
    assert(seq![StepId(0)].push(StepId(1)) =~= seq![StepId(0), StepId(1)]);
}

/// Accepted: the twin of the next control, with step 1's row.
proof fn control_token_first_out_with_row(w: Served, x: Rows)
    requires
        two_steps(w, x, true),
    ensures
        request_map_ok(w, lk()),
{
    lemma_lone(w, lk());
    reveal(request_map_ok);
    reveal(parents_in);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    reveal(own_input);
    reveal(parents_stay);
    lemma_two_steps_chain(w.r);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(0), StepId(1)];
    assert(chain_of(w.r, lk(), q) == c);
    assert(c[0] == StepId(0) && c[1] == StepId(1));
    assert(takes_input_token(w.r, lk(), c[0]) && takes_input_token(w.r, lk(), c[1]));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        lk(),
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(0) || s == StepId(1));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        lk(),
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
}

/// Refused: a token rule's first output step took in no row (its only difference from the twin
/// above).
proof fn control_token_first_out_without_row(w: Served, x: Rows)
    requires
        two_steps(w, x, false),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    lemma_two_steps_chain(w.r);
    let q = w.m[ReqId(0)];
    assert(chain_of(w.r, lk(), q)[1] == StepId(1));
    assert(!takes_input_token(w.r, lk(), StepId(1)));
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: step 1, on request 0's chain and of a stage that takes in a row, does not have the
/// input node, so the value staged there is no token it computed on. Its only difference from
/// `control_accepted` is the missing node.
proof fn control_chain_step_without_input_node(w: Served, x: Rows)
    requires
        rows_core(w, x),
        x.hole == 1,
        w.r.step_graph == step_graph(false, 0),
        w.r.ingress == ingress(x, false),
        w.r.engine_fed == ISet::<ValueId>::empty(),
        w.m == table(x, 1),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_step_graph(w.r, false, 0);
    let q = w.m[ReqId(0)];
    let c = chain_of(w.r, lk(), q);
    assert(c[1] == StepId(1));
    assert(!input_token_step(w, lk(), c[1]));
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

/// Block diffusion's first round 2 follows steps 0 -> 1, which another request (gone from the
/// table) sent with rows equal to this request's. The whole chain is shared: `base == c.len()`.
spec fn whole_shared(w: Served, x: Rows) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == step_graph3()
    &&& w.r.ingress == IMap::empty().insert(at(0), x.v[0]).insert(at(1), x.v[1])
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 2, 2, steps(2, 2)))
}

/// Accepted: a request of a rule whose first output step follows its last input step shares its
/// whole input chain.
proof fn control_whole_chain_shared(w: Served, x: Rows)
    requires
        whole_shared(w, x),
    ensures
        request_map_ok(w, links0(false)),
{
    lemma_lone(w, links0(false));
    reveal(request_map_ok);
    reveal(parents_in);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    reveal(own_input);
    reveal(parents_stay);
    let l = links0(false);
    lemma_step_graph3(w.r);
    let q = w.m[ReqId(0)];
    assert(!w.r.ingress.contains_key(at(2)));
    assert(input_chain(w.r, l, StepId(1)) == input_chain(w.r, lk(), StepId(1)));
    assert(last_input(w.r, l, q) == Some(StepId(1)));
    let c = seq![StepId(0), StepId(1)];
    assert(chain_of(w.r, l, q) == c);
    assert(c[0] == StepId(0) && c[1] == StepId(1));
    assert(takes_input_token(w.r, l, c[0]) && takes_input_token(w.r, l, c[1]));
    assert(w.r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        l,
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(2));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        l,
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
}

/// Step 0 is a load step; step 1 has it as parent on edge `e`; step 2 follows step 1. The request
/// owns steps `own_lo` to 2.
spec fn load_on(w: Served, x: Rows, e: nat, own_lo: nat) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == lone(
        seq![
            (StageId(9), IMap::empty()),
            (StageId(0), IMap::empty().insert(EdgeId(e), StepId(0))),
            (StageId(0), IMap::empty().insert(EdgeId(0), StepId(1))),
        ],
    )
    &&& w.r.ingress == IMap::empty().insert(at(1), x.v[0]).insert(at(2), x.v[1])
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, 0, 2, steps(own_lo, 2)))
}

proof fn lemma_load_on(r: Run, e: nat)
    requires
        r.step_graph == lone(
            seq![
                (StageId(9), IMap::empty()),
                (StageId(0), IMap::empty().insert(EdgeId(e), StepId(0))),
                (StageId(0), IMap::empty().insert(EdgeId(0), StepId(1))),
            ],
        ),
        e != 0,
    ensures
        input_chain(r, lk(), StepId(2)) == seq![StepId(1), StepId(2)],
        parent(r.step_graph, StepId(1), EdgeId(e)) == Some(StepId(0)),
{
    assert(r.step_graph.steps[1].parents.contains_key(EdgeId(e)));
    assert(r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    lemma_chain_first(r.step_graph, EdgeId(0), StepId(1));
    lemma_chain_step(r.step_graph, EdgeId(0), StepId(2), StepId(1));
    assert(seq![StepId(1)].push(StepId(2)) =~= seq![StepId(1), StepId(2)]);
}

/// Refused: the request's first input step reads the load step on edge 3, not on the load edge.
proof fn control_load_step_wrong_edge(w: Served, x: Rows)
    requires
        load_on(w, x, 3, 1),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(parents_in);
    reveal(input_token_step);
    reveal(parents_stay);
    lemma_load_on(w.r, 3);
    let q = w.m[ReqId(0)];
    let c = seq![StepId(1), StepId(2)];
    assert(chain_of(w.r, lk(), q) == c);
    assert(c[0] == StepId(1));
    assert(!parents_in(w, lk(), q.input, c[0], |p: StepId| c.contains(p)));
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: the request claims the load step as one of its own.
proof fn control_load_step_owned(w: Served, x: Rows)
    requires
        load_on(w, x, 7, 0),
    ensures
        !request_map_ok(w, lk()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    let q = w.m[ReqId(0)];
    assert(q.own.contains(StepId(0)));
    assert(w.r.step_graph.steps[0].stage == lk().load_stage);
    assert(!request_ok(w, lk(), q));
    assert(w.m.contains_key(ReqId(0)));
}

// ---------------------------------------------------------------- Rounds that read back (`fed`
// false)
/// Block diffusion's links: prompt steps of stage 0 on the input edge 0, a first round of stage 1,
/// later rounds of stage 2 on `across` 1, a `within` edge `within`; a round reads the round before
/// back through a window.
spec fn links_rounds(within: nat) -> LinksV {
    LinksV {
        across: EdgeId(1),
        within: EdgeId(within),
        input_first: false,
        input_stage: StageId(0),
        first_stage: StageId(1),
        stage: StageId(2),
        fed: false,
        feed: None,
        ..links0(true)
    }
}

/// Prompt steps 0 -> 1; the first round 2 after step 1 (and, when `within == 3`, with step 1 as its
/// parent on edge 3); round 3, of stage `st3`, after step 1 on edge 0 and after step `a3` on
/// `across`. The request owns its prompt steps from place `base` and both rounds.
spec fn back(w: Served, x: Rows, within: nat, st3: nat, a3: nat, base: nat) -> bool {
    &&& rows_ok(w, x)
    &&& w.r.step_graph == lone(
        seq![
            first(),
            after(0),
            (
                StageId(1),
                if within == 3 {
                    IMap::empty().insert(EdgeId(0), StepId(1)).insert(EdgeId(3), StepId(1))
                } else {
                    IMap::empty().insert(EdgeId(0), StepId(1))
                },
            ),
            (
                StageId(st3),
                IMap::empty().insert(EdgeId(0), StepId(1)).insert(EdgeId(1), StepId(a3)),
            ),
        ],
    )
    &&& w.r.ingress == IMap::empty().insert(at(0), x.v[0]).insert(at(1), x.v[1])
    &&& w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::empty().insert(ReqId(0), spec_of(x.q0, base, 2, steps(base, 3)))
}

/// The chain of the prompt, and the parents of the rounds.
proof fn lemma_back(w: Served, x: Rows, within: nat, st3: nat, a3: nat, base: nat)
    requires
        back(w, x, within, st3, a3, base),
        a3 < 3,
    ensures
        input_chain(w.r, lk(), StepId(1)) == seq![StepId(0), StepId(1)],
        parent(w.r.step_graph, StepId(2), EdgeId(0)) == Some(StepId(1)),
        parent(w.r.step_graph, StepId(3), EdgeId(1)) == Some(StepId(a3)),
        forall|e: EdgeId| parent(w.r.step_graph, StepId(0), e) is None,
        forall|e: EdgeId| e != EdgeId(0) ==> parent(w.r.step_graph, StepId(1), e) is None,
{
    assert(w.r.step_graph.steps[1].parents.contains_key(EdgeId(0)));
    assert(w.r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    assert(w.r.step_graph.steps[3].parents.contains_key(EdgeId(1)));
    lemma_chain_first(w.r.step_graph, EdgeId(0), StepId(0));
    lemma_chain_step(w.r.step_graph, EdgeId(0), StepId(1), StepId(0));
    assert(seq![StepId(0)].push(StepId(1)) =~= seq![StepId(0), StepId(1)]);
}

/// Every own step of [`back`]'s request reads outputs of its own steps alone, when round 3 follows
/// round 2.
proof fn lemma_back_reads_own(w: Served, x: Rows, st3: nat)
    requires
        back(w, x, 1, st3, 2, 1),
    ensures
        forall|s: StepId| #[trigger]
            w.m[ReqId(0)].own.contains(s) ==> reads_own(w, links_rounds(1), w.m[ReqId(0)].own, s),
{
    lemma_back(w, x, 1, st3, 2, 1);
    let own = w.m[ReqId(0)].own;
    assert forall|s: StepId| #[trigger] own.contains(s) implies reads_own(
        w,
        links_rounds(1),
        own,
        s,
    ) by {
        assert(s == StepId(1) || s == StepId(2) || s == StepId(3));
    }
}

/// The request of [`back`] with its rounds reading only its own steps is in place.
proof fn lemma_back_ok(w: Served, x: Rows, st3: nat)
    requires
        back(w, x, 1, st3, 2, 1),
        st3 != 9,
    ensures
        request_map_ok(w, links_rounds(1)),
{
    lemma_lone(w, links_rounds(1));
    reveal(request_map_ok);
    reveal(parents_in);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    reveal(own_input);
    reveal(parents_stay);
    let l = links_rounds(1);
    lemma_back(w, x, 1, st3, 2, 1);
    let q = w.m[ReqId(0)];
    assert(input_chain(w.r, l, StepId(1)) == input_chain(w.r, lk(), StepId(1)));
    assert(last_input(w.r, l, q) == Some(StepId(1)));
    let c = seq![StepId(0), StepId(1)];
    assert(chain_of(w.r, l, q) == c);
    assert(c[0] == StepId(0) && c[1] == StepId(1));
    assert(takes_input_token(w.r, l, c[0]) && takes_input_token(w.r, l, c[1]));
    assert(!w.r.ingress.contains_key(at(2)));
    assert(w.r.step_graph.steps[2].parents.contains_key(EdgeId(0)));
    assert(w.r.step_graph.steps[3].parents.contains_key(EdgeId(0)));
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
        w,
        l,
        q.input,
        s,
        |p: StepId| q.own.contains(p) || c.contains(p),
    ) by {
        assert(s == StepId(1) || s == StepId(2) || s == StepId(3));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        l,
        q.input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {}
    lemma_back_reads_own(w, x, st3);
    assert forall|s: StepId| #[trigger] q.own.contains(s) && !c.contains(s) implies !client_row(
        w.r,
        l,
        s,
    ) by {
        assert(s == StepId(2) || s == StepId(3));
    }
}

/// Accepted: an own prompt step right after a shared page, and rounds that read back only the
/// request's own rounds.
proof fn control_rounds_read_own(w: Served, x: Rows)
    requires
        back(w, x, 1, 2, 2, 1),
    ensures
        request_map_ok(w, links_rounds(1)),
{
    lemma_lone(w, links_rounds(1));
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_back_ok(w, x, 2);
}

/// Accepted: the same with the later round of a stage the links do not name, reading back the
/// request's own round.
proof fn control_unnamed_stage_reads_own(w: Served, x: Rows)
    requires
        back(w, x, 1, 4, 2, 1),
    ensures
        request_map_ok(w, links_rounds(1)),
{
    lemma_lone(w, links_rounds(1));
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    lemma_back_ok(w, x, 4);
}

/// Refused: a later round reads back, on `across`, the shared prompt step 0, which another request
/// put out.
proof fn control_round_reads_shared(w: Served, x: Rows)
    requires
        back(w, x, 1, 2, 0, 1),
    ensures
        !request_map_ok(w, links_rounds(1)),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    let l = links_rounds(1);
    lemma_back(w, x, 1, 2, 0, 1);
    let q = w.m[ReqId(0)];
    assert(q.own.contains(StepId(3)) && !q.own.contains(StepId(0)));
    assert(!is_pad(optimized_graph(w.d), w.r.step_graph, StepId(0)));
    assert(!reads_own(w, l, q.own, StepId(3)));
    assert(!request_ok(w, l, q));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: the same with the later round of a stage the links do not name.
proof fn control_unnamed_stage_reads_shared(w: Served, x: Rows)
    requires
        back(w, x, 1, 4, 0, 1),
    ensures
        !request_map_ok(w, links_rounds(1)),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    let l = links_rounds(1);
    lemma_back(w, x, 1, 4, 0, 1);
    let q = w.m[ReqId(0)];
    assert(q.own.contains(StepId(3)) && !q.own.contains(StepId(0)));
    assert(!is_pad(optimized_graph(w.d), w.r.step_graph, StepId(0)));
    assert(!reads_own(w, l, q.own, StepId(3)));
    assert(!request_ok(w, l, q));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: the first round has a parent on `within`, so it may follow another round.
proof fn control_first_round_within_parent(w: Served, x: Rows)
    requires
        back(w, x, 3, 2, 2, 1),
    ensures
        !request_map_ok(w, links_rounds(3)),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    assert(w.r.step_graph.steps[2].parents.contains_key(EdgeId(3)));
    assert(parent(w.r.step_graph, StepId(2), EdgeId(3)) == Some(StepId(1)));
    assert(!request_ok(w, links_rounds(3), w.m[ReqId(0)]));
    assert(w.m.contains_key(ReqId(0)));
}

// ---------------------------------------------------------------- Leaves the leaf controls and the
// joint run read
/// The position leaf: by place, the depth on edge 0.
spec fn pos() -> GraphNodeId {
    GraphNodeId { base: 2, sub: 0 }
}

/// The round leaf: by place, the depth on edge 1.
spec fn round() -> GraphNodeId {
    GraphNodeId { base: 3, sub: 0 }
}

/// The temperature leaf: by request.
spec fn temp() -> GraphNodeId {
    GraphNodeId { base: 4, sub: 0 }
}

/// The seed leaf: by request.
spec fn seed() -> GraphNodeId {
    GraphNodeId { base: 5, sub: 0 }
}

/// A rule's leaf values, and what they mean: the position at depth `k` on edge 0 means `pv(k)`, the
/// round at depth `k` on edge 1 means `rv(k)`, and a request's temperature and seed mean
/// `ov(input, resolved_seed, node)`.
ghost struct Leaves {
    /// The rule's values of leaves marked by place.
    pub place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    /// The rule's values of leaves marked by request.
    pub request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    /// What the position means at each depth.
    pub pv: spec_fn(nat) -> Tensor,
    /// What the round means at each depth.
    pub rv: spec_fn(nat) -> Tensor,
    /// What a request's temperature and seed mean.
    pub ov: spec_fn(ReqInput, u64, GraphNodeId) -> Tensor,
}

} // verus!
