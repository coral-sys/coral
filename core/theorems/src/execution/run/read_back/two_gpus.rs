//! **Two GPUs, a join on each.** The plan of two GPUs computes the join twice: `Rewrite::Replicate`
//! keeps the join (sub 0) and adds a copy (sub 1), both with the join's operator and inputs, so
//! both read the leaf. `TokenSources::joins` holds both.
//!
//! | Item | Says |
//! |---|---|
//! | `lemma_every_copy_is_in` | in any deployment that keeps one leaf: if the join is in `joins`, each copy that a rewrite makes of it has to be |
//! | `lemma_no_copy_left_out` | in any deployment: `joins` without one of its nodes is refused |
//! | `lemma_two_gpus` | there is a deployment with a join on each of two GPUs, beside the layers that take it in, that `join_placed` and `join_apart` hold of |
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::expand_lemmas::lemmas::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::graph::no_padding;
#[cfg(verus_keep_ghost)]
use crate::execution::run::past_run::two_gpus::part_launch;
#[cfg(verus_keep_ghost)]
use crate::execution::run::past_run::{constant_linear, plain};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `a` without the join `n`.
pub closed spec fn without(a: TokenSources, n: GraphNodeId) -> TokenSources {
    TokenSources { joins: a.joins.remove(n), ..a }
}

/// **No GPU's join can be left out**: without one of them, a node that is no join reads the leaf.
pub proof fn lemma_no_copy_left_out(d: Deployment, a: TokenSources, n: GraphNodeId)
    requires
        join_placed(d, a),
        a.joins.contains(n),
    ensures
        !join_placed(d, without(a, n)),
{
    reveal(join_reads);
    let b = without(a, n);
    assert(join_reads(optimized_graph(d), a, n)) by {
        reveal(join_placed);
    }
    assert(!b.joins.contains(n) && optimized_graph(d).nodes[n].inputs[0].source == b.leaf);
    if join_placed(d, b) {
        reveal(join_placed);
        assert(optimized_graph(d).nodes[n].inputs[0].source != b.leaf);
    }
}

/// **Every copy of a join is a join**: a deployment that copies the join for its GPUs, and does not
/// copy the leaf, has to name each copy.
pub proof fn lemma_every_copy_is_in(d: Deployment, a: TokenSources, n: GraphNodeId, sub: nat)
    requires
        join_placed(d, a),
        a.joins.contains(n) && n.sub == 0 && a.leaf.sub == 0,
        d.reference_graph.nodes.contains_key(n),
        rewrite_of(d.cert, n) matches Rewrite::Replicate { copies, .. } && sub <= copies,
        !(rewrite_of(d.cert, a.leaf) is Replicate),
    ensures
        a.joins.contains(nid(n.base, sub)),
{
    reveal(join_reads);
    let (g, m) = (optimized_graph(d), nid(n.base, sub));
    assert(base_id(n) == n && base_id(m) == n && base_id(a.leaf) == a.leaf);
    lemma_expand_cases(d.reference_graph, d.cert, n, n);
    lemma_expand_cases(d.reference_graph, d.cert, n, m);
    lemma_expand(d.reference_graph, d.cert, n, n);
    lemma_expand(d.reference_graph, d.cert, n, m);
    lemma_derive_node(d.reference_graph, d.cert, n);
    lemma_derive_node(d.reference_graph, d.cert, m);
    reveal(join_placed);
    assert(join_reads(g, a, n));
    let inp = d.reference_graph.nodes[n].inputs[0];
    assert(g.nodes[n].inputs[0].source == coral_spec::optimization::rewrite::read_of(
        d.cert,
        n,
        n,
        0,
        inp.source,
    ));
    assert(g.nodes[m].inputs[0].source == coral_spec::optimization::rewrite::read_of(
        d.cert,
        n,
        m,
        0,
        inp.source,
    ));
    assert(rewrite_of(d.cert, base_id(inp.source)) is Replicate ==> base_id(inp.source) != a.leaf);
    assert(base_id(g.nodes[n].inputs[0].source) == base_id(inp.source));
    assert(g.nodes[m].inputs[0].source == a.leaf);
}

// ---------------------------------------------------------------- A made-up deployment on two GPUs
/// The nodes of the made-up model: 0 the leaf, 1 the sampler, 2 the join, 3 the layers. Sub 1 is
/// GPU 1's copy.
spec fn node(base: nat, sub: nat) -> GraphNodeId {
    GraphNodeId { base, sub }
}

/// Reads `n` at the current step.
spec fn here(n: GraphNodeId) -> Input {
    Input { source: n, window: now() }
}

/// GPU 1 has a copy of node `base`: of the join and of the layers.
spec fn copied(base: nat) -> bool {
    2 <= base < 4
}

/// What GPU `g`'s join reads: the sampler's word of the step before, over edge 1. There is one
/// sampler, for both.
spec fn word_before(g: nat) -> Input {
    Input {
        source: node(
            1,
            if copied(1) {
                g
            } else {
                0
            },
        ),
        window: DepWindow { edge: EdgeId(1), lo: 1, hi: Some(2), pick: Pick::Each },
    }
}

/// The model, with one join: `sampler <- layers <- join <- (leaf, the sampler's word one step
/// back)`.
spec fn made_reference_graph() -> OperatorGraph {
    let inputs = |n: GraphNodeId|
        if n.base == 0 {
            Seq::empty()
        } else if n.base == 1 {
            seq![here(node(3, 0))]
        } else if n.base == 2 {
            seq![here(node(0, 0)), word_before(0)]
        } else {
            seq![here(node(2, 0))]
        };
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < 4,
            |n: GraphNodeId| GraphNode { op: OpId(n.base), inputs: inputs(n) },
        ),
        kinds: IMap::new(
            |o: OpId| o.0 < 4,
            |o: OpId|
                if o.0 == 0 {
                    OpKind::ClientInput
                } else if o.0 == 1 {
                    OpKind::Discrete
                } else {
                    OpKind::Continuous
                },
        ),
        laws: arbitrary(),
        stages: IMap::new(
            |s: StageId| s.0 == 0,
            |s: StageId| ISet::new(|n: GraphNodeId| n.sub == 0 && n.base < 4),
        ),
        outputs: IMap::new(|s: StageId| s.0 == 0, |s: StageId| seq![node(1, 0)]),
        lens: |id: ValueId| 1nat,
        padding: no_padding(),
    }
}

/// The join and the layers have a copy each, for GPU 1; the layers' copy reads the join's copy. The
/// leaf and the sampler stay one node each.
spec fn made_cert() -> RewriteCert {
    let copy = |uses: IMap<ConsumerUse, nat>| Rewrite::Replicate { copies: 1, uses };
    let gpu1 = |base: nat, input: nat|
        IMap::<ConsumerUse, nat>::empty().insert(
            ConsumerUse { consumer: node(base, 1), input },
            0nat,
        );
    let sampler = if copied(1) {
        copy(gpu1(2, 1))
    } else {
        Rewrite::Identity
    };
    RewriteCert {
        rewrites: IMap::<GraphNodeId, Rewrite>::empty().insert(node(1, 0), sampler).insert(
            node(2, 0),
            copy(gpu1(3, 0)),
        ).insert(node(3, 0), copy(IMap::empty())),
    }
}

/// Element 0 of the value of node `n` at group 0 and index 0, for every item. Each value of this
/// model has one element.
spec fn all_of(n: GraphNodeId) -> TargetName {
    let zero = plain(constant_linear(0));
    TargetName { node: n, group: zero, index: zero, element: zero, pin: no_pin() }
}

/// A unit with contract `c` that computes `body` out of `inputs` and stores `outputs`.
spec fn made_unit(
    c: nat,
    body: Seq<GraphNodeId>,
    inputs: Seq<TargetName>,
    outputs: Seq<TargetName>,
) -> Unit {
    let zero = plain(constant_linear(0));
    Unit {
        contract: ContractId(c),
        binding: Binding { body_nodes: body, item_group: zero, item_index: zero, inputs, outputs },
        stream: c,
    }
}

/// GPU `g`'s step: it computes the join out of the leaf and the sampler's word, and the layers out
/// of the join, and stores the layers.
spec fn step_unit(g: nat) -> Unit {
    made_unit(
        g,
        seq![node(2, g), node(3, g)],
        seq![all_of(node(0, 0)), all_of(node(1, 0))],
        seq![all_of(node(3, g))],
    )
}

/// The units of the one plan: the step on each GPU, a unit that only copies the leaf, and the
/// sampler on GPU 0. The contract of a unit has its place in the plan as its number.
spec fn made_units() -> Seq<Unit> {
    seq![
        step_unit(0),
        step_unit(1),
        made_unit(2, Seq::empty(), seq![all_of(node(0, 0))], seq![all_of(node(0, 0))]),
        made_unit(3, seq![node(1, 0)], seq![all_of(node(3, 0))], seq![all_of(node(1, 0))]),
    ]
}

/// A body node of one element that runs operator `op` on `args`.
spec fn made_node(op: nat, args: Seq<Operand>) -> BodyNode {
    BodyNode { op: OpId(op), args, len: plain(constant_linear(1)) }
}

/// What the unit with contract `c` computes: the join from both ports and the layers from the join,
/// or nothing, or the sampler's word.
spec fn made_body(c: nat) -> Seq<BodyNode> {
    if c < 2 {
        seq![
            made_node(2, seq![Operand::Input(0), Operand::Input(1)]),
            made_node(3, seq![Operand::Body(0)]),
        ]
    } else if c == 2 {
        Seq::empty()
    } else {
        seq![made_node(1, seq![Operand::Input(0)])]
    }
}

/// The contract of unit `c`: on GPU 1 for the second step, else on GPU 0.
spec fn made_contract(c: nat) -> KernelContract {
    let gpu = if c == 1 {
        1int
    } else {
        0
    };
    let event = AtomicEvent { launches: seq![part_launch(gpu)], ..arbitrary() };
    KernelContract { events: seq![event], body: made_body(c), ..arbitrary() }
}

/// Two GPUs and their host.
spec fn made_deployment() -> Deployment {
    let gpu = |g: nat|
        DeviceInfo { node: 0, kind: DeviceKind::Device { backend: Seq::empty() }, ordinal: g };
    let host = DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 };
    let plan = ExecutionPlan { units: made_units(), ..arbitrary() };
    Deployment {
        reference_graph: made_reference_graph(),
        cert: made_cert(),
        contracts: IMap::new(|c: ContractId| c.0 < 4, |c: ContractId| made_contract(c.0)),
        plans: seq![plan],
        devices: seq![gpu(0), gpu(1), host],
    }
}

/// One feed, and both joins.
spec fn made_words() -> TokenSources {
    let joins = iset![node(2, 0), node(2, 1)];
    TokenSources {
        feeds: seq![WordFeed { edge: EdgeId(1), output: node(1, 0) }],
        leaf: node(0, 0),
        joins,
        keeps: |t: Tensor| true,
    }
}

/// What the rewrites make of node `m`: the join and the layers twice, the leaf and the sampler
/// once, each with its op and its inputs.
proof fn lemma_made_node(m: GraphNodeId)
    ensures
        ({
            let g = optimized_graph(made_deployment());
            &&& g.nodes.contains_key(m) == (m.base < 4 && (m.sub == 0 || m.sub == 1 && copied(
                m.base,
            )))
            &&& g.nodes.contains_key(m) ==> g.nodes[m].op == OpId(m.base) && g.nodes[m].inputs
                =~= if m.base == 0 {
                Seq::empty()
            } else if m.base == 1 {
                seq![here(node(3, 0))]
            } else if m.base == 2 {
                seq![here(node(0, 0)), word_before(m.sub)]
            } else {
                seq![here(node(2, m.sub))]
            }
        }),
{
    let (g1, cert, b) = (made_reference_graph(), made_cert(), base_id(m));
    lemma_derive_node(g1, cert, m);
    lemma_expand(g1, cert, b, m);
    lemma_expand_cases(g1, cert, b, m);
    assert(!is_slice_node(g1, cert, b, m)) by {
        if is_slice_node(g1, cert, b, m) {
            let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| #[trigger]
                slice_use(g1, cert, c, i, k, b, slice_op_of(cert, b, m));
            assert(partition_ops_of(g1, cert, c) is None);
        }
    }
    if m.base == 3 && m.sub == 1 {
        assert(ConsumerUse { consumer: m, input: 0 } == ConsumerUse {
            consumer: node(3, 1),
            input: 0nat,
        });
    }
    if m.base == 2 && m.sub == 1 {
        assert(ConsumerUse { consumer: m, input: 1 } == ConsumerUse {
            consumer: node(2, 1),
            input: 1nat,
        });
    }
}

/// Both joins read the leaf and the one sampler's word of the step before, and nothing else does
/// either.
proof fn lemma_made_placed()
    ensures
        join_placed(made_deployment(), made_words()),
{
    let (d, a) = (made_deployment(), made_words());
    let g = optimized_graph(d);
    reveal(is_feed);
    reveal(join_reads);
    lemma_derive_fields(d.reference_graph, d.cert);
    lemma_made_node(a.leaf);
    // The one source of a word is the sampler, which chooses.
    lemma_made_node(a.feeds[0].output);
    assert(kind_of(g, g.nodes[a.feeds[0].output].op) == Some(OpKind::Discrete));
    assert(is_feed(a, EdgeId(1))) by {
        assert(a.feeds[0].edge == EdgeId(1));
    }
    assert forall|join: GraphNodeId| #[trigger] a.joins.contains(join) implies join_reads(
        g,
        a,
        join,
    ) by {
        lemma_made_node(join);
        assert(g.nodes[join].inputs[0] == here(a.leaf) && g.nodes[join].inputs[1] == word_before(
            join.sub,
        ));
    }
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() && !a.joins.contains(
            n,
        ) implies g.nodes[n].inputs[i].source != a.leaf && (is_feed(
        a,
        g.nodes[n].inputs[i].window.edge,
    ) ==> !looks_back(g.nodes[n].inputs[i])) by {
        lemma_made_node(n);
        assert(n == node(n.base, n.sub));
    }
    reveal(join_placed);
}

/// Each step's join takes both of its sides from the ports, its layers take the join alone, and of
/// the other units only the one that copies names the leaf.
proof fn lemma_made_apart()
    ensures
        join_apart(made_deployment(), made_words()),
{
    let (d, a) = (made_deployment(), made_words());
    reveal(has_join);
    reveal(is_source);
    reveal(unit_apart);
    assert(d.plans.len() == 1 && d.plans[0].units == made_units());
    assert forall|q: nat, u: int|
        #![trigger plan_unit(d, q, u)]
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() implies unit_apart(
        contract_of(d, q, u),
        plan_unit(d, q, u).binding,
        a,
    ) by {
        let (k, b) = (contract_of(d, q, u), plan_unit(d, q, u).binding);
        assert(k.body == made_body(u as nat));
        if u < 2 {
            assert(b.body_nodes[0] == node(2, u as nat));
            assert(joins_as(b, a, node(2, u as nat)));
            assert(!a.joins.contains(b.body_nodes[1]));
        } else {
            assert forall|n: GraphNodeId| !#[trigger] joins_as(b, a, n) by {}
        }
    }
    reveal(join_apart);
}

/// Unit `u` of plan `p` computes the join `n` on GPU `g`.
pub closed spec fn joins_on(
    d: Deployment,
    a: TokenSources,
    p: nat,
    u: int,
    n: GraphNodeId,
    g: nat,
) -> bool {
    &&& p < d.plans.len() && 0 <= u < d.plans[p as int].units.len() && joins_as(
        plan_unit(d, p, u).binding,
        a,
        n,
    )
    &&& d.devices[g as int].kind is Device && contract_of(d, p, u).events[0].launches[0].device
        == DeviceId(g)
}

/// **There is a deployment on two GPUs, with a join on each, that `join_placed` and `join_apart`
/// hold of**: units 0 and 1 of its one plan compute the two joins, each a node of its own and each
/// beside another node. So neither condition rules out two GPUs, or a unit that computes more than
/// the join. And neither GPU's join can be left out.
pub proof fn lemma_two_gpus()
    ensures
        exists|d: Deployment, a: TokenSources, m: GraphNodeId, n: GraphNodeId|
            {
                &&& #[trigger] joins_on(d, a, 0, 0, m, 0) && #[trigger] joins_on(d, a, 0, 1, n, 1)
                    && m != n
                &&& plan_unit(d, 0, 0).binding.body_nodes.len() == 2 && plan_unit(
                    d,
                    0,
                    1,
                ).binding.body_nodes.len() == 2
                &&& join_placed(d, a) && join_apart(d, a)
                &&& !join_placed(d, without(a, m)) && !join_placed(d, without(a, n))
            },
{
    let (d, a, m, n) = (made_deployment(), made_words(), node(2, 0), node(2, 1));
    lemma_made_placed();
    lemma_made_apart();
    lemma_no_copy_left_out(d, a, m);
    lemma_no_copy_left_out(d, a, n);
    assert(plan_unit(d, 0, 0).binding.body_nodes[0] == m && plan_unit(d, 0, 1).binding.body_nodes[0]
        == n);
    assert(joins_on(d, a, 0, 0, m, 0) && joins_on(d, a, 0, 1, n, 1));
}

} // verus!
