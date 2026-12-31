//! The plan is about the model: `check_model` gives `model_matches` (Rule::Model).
//!
//! The builder writes the plan and is not trusted. The target gives the model. Everything in the
//! plan that says which model it runs is compared with the model:
//! - the graph, part by part. The plan may add operations after the model's (slices, combines), and
//!   its own specs of the two law tables, which list the laws and splits this plan uses. No node of
//!   the model may use an added operation. A model that brings law uses of its own is refused, so
//!   that nobody believes they count;
//! - what the operation numbers mean, and the decoding: the plan's tables have the model's specs;
//! - how the plan reads bytes that come from outside or go there: the weights, the client's inputs
//!   and the output nodes. In every view of such a node, on entry, on exit and in every kernel, the
//!   codec number must mean, in the plan's table, what the model's source or codec says.
//!
//! The model's own sources and codecs are checked against its graph. Every weight has exactly one
//! source, whose tensors have as many elements as the weight. Every client input and every output
//! node has exactly one codec. One pass over each list.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_graph_verifier::lens::FEATURE_PADDING;
use coral_graph_verifier::model_graph::same_input;
use coral_plan_ir::model::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

fn differs(cause: &'static str, node: Option<NodeIx>, value: u64) -> (r: Refusal) {
    let mut values: Vec<i64> = Vec::new();
    values.push(
        if value <= i64::MAX as u64 {
            value as i64
        } else {
            i64::MAX
        },
    );
    let mut site = Site::none();
    site.node = node;
    Refusal::Failed { rule: Rule::Model, cause, site, values }
}

// ---------------------------------------------------------------- The graph
fn same_kind(a: &OpKindData, b: &OpKindData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    matches!(
        (a, b),
        (OpKindData::ClientInput, OpKindData::ClientInput) | (OpKindData::Weight, OpKindData::Weight) | (
            OpKindData::Continuous,
            OpKindData::Continuous,
        ) | (OpKindData::Discrete, OpKindData::Discrete)
    )
}

fn same_list(a: &[u64], b: &[u64], steps: &mut u64) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        count(steps, 1);
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// The plan's node `b` is the model's.
fn check_same_node(m: &GraphData, g: &GraphData, b: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        b < g.nodes@.len(),
        m.nodes@.len() == g.nodes@.len(),
    ensures
        r is Ok ==> g.nodes@[b as int].den() == m.nodes@[b as int].den(),
        r is Ok ==> m.nodes@[b as int].op < m.kinds@.len(),
{
    count(steps, 1);
    let (x, y) = (&g.nodes[b], &m.nodes[b]);
    let at = Some(NodeIx(b as u64));
    if y.op >= m.kinds.len() as u64 {
        return Err(differs("model's node has an operation the model does not list", at, y.op));
    }
    if x.op != y.op {
        return Err(differs("node's operation is not the model's", at, x.op));
    }
    if x.inputs.len() != y.inputs.len() {
        return Err(
            differs(
                "node has another number of inputs than the model's",
                at,
                x.inputs.len() as u64,
            ),
        );
    }
    let mut i: usize = 0;
    while i < x.inputs.len()
        invariant
            i <= x.inputs@.len(),
            x.inputs@.len() == y.inputs@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] x.inputs@[k]).den() == y.inputs@[k].den(),
        decreases x.inputs@.len() - i,
    {
        count(steps, 1);
        if !same_input(&x.inputs[i], &y.inputs[i]) {
            return Err(differs("node's input is not the model's", at, i as u64));
        }
        i += 1;
    }
    assert(x.den().inputs =~= y.den().inputs);
    Ok(())
}

/// The plan's graph is the model's, but for the law environment and the operations the plan adds.
fn check_same_graph(m: &GraphData, g: &GraphData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> operator_graph_matches(g.den(), m.den()),
{
    if !m.laws.is_empty() || !m.parts.is_empty() {
        return Err(
            differs(
                "model's graph lists laws or splits, which are the plan's to choose",
                None,
                m.laws.len() as u64,
            ),
        );
    }
    if m.padding.pad.is_some() || !m.padding.padded.is_empty() || g.padding.pad.is_some()
        || !g.padding.padded.is_empty() {
        return Err(Refusal::Unsupported(FEATURE_PADDING));
    }
    if g.nodes.len() != m.nodes.len() {
        return Err(
            differs(
                "graph has another number of nodes than the model's",
                None,
                g.nodes.len() as u64,
            ),
        );
    }
    if g.kinds.len() < m.kinds.len() {
        return Err(differs("graph lacks an operation of the model", None, g.kinds.len() as u64));
    }
    if g.stages.len() != m.stages.len() {
        return Err(
            differs(
                "graph has another number of stages than the model's",
                None,
                g.stages.len() as u64,
            ),
        );
    }
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            m.nodes@.len() == g.nodes@.len(),
            b <= g.nodes@.len(),
            forall|k: int|
                0 <= k < b ==> (#[trigger] g.nodes@[k]).den() == m.nodes@[k].den() && m.nodes@[k].op
                    < m.kinds@.len(),
        decreases g.nodes@.len() - b,
    {
        check_same_node(m, g, b, steps)?;
        proof {
            assert forall|k: int| 0 <= k < b + 1 implies (#[trigger] g.nodes@[k]).den()
                == m.nodes@[k].den() && m.nodes@[k].op < m.kinds@.len() by {
                if k < b {
                    assert(g.nodes@[k].den() == m.nodes@[k].den());
                }
            }
        }
        b += 1;
    }
    let mut o: usize = 0;
    while o < m.kinds.len()
        invariant
            m.kinds@.len() <= g.kinds@.len(),
            o <= m.kinds@.len(),
            forall|k: int| 0 <= k < o ==> g.kinds@[k].den() == (#[trigger] m.kinds@[k]).den(),
        decreases m.kinds@.len() - o,
    {
        count(steps, 1);
        if !same_kind(&g.kinds[o], &m.kinds[o]) {
            return Err(differs("operation's kind is not the model's", None, o as u64));
        }
        o += 1;
    }
    let mut s: usize = 0;
    while s < g.stages.len()
        invariant
            m.stages@.len() == g.stages@.len(),
            s <= g.stages@.len(),
            forall|k: int|
                0 <= k < s ==> (#[trigger] g.stages@[k]).nodes@ == m.stages@[k].nodes@
                    && g.stages@[k].outputs@ == m.stages@[k].outputs@,
        decreases g.stages@.len() - s,
    {
        count(steps, 1);
        if !same_list(g.stages[s].nodes.as_slice(), m.stages[s].nodes.as_slice(), steps) {
            return Err(differs("stage's nodes are not the model's", None, s as u64));
        }
        if !same_list(g.stages[s].outputs.as_slice(), m.stages[s].outputs.as_slice(), steps) {
            return Err(differs("stage's outputs are not the model's", None, s as u64));
        }
        s += 1;
    }
    if !same_list(g.lens.as_slice(), m.lens.as_slice(), steps) {
        return Err(differs("lengths of the values are not the model's", None, g.lens.len() as u64));
    }
    proof {
        lemma_same_graph(*m, *g);
    }
    Ok(())
}

proof fn lemma_same_graph(m: GraphData, g: GraphData)
    requires
        m.nodes@.len() == g.nodes@.len(),
        forall|k: int|
            0 <= k < g.nodes@.len() ==> (#[trigger] g.nodes@[k]).den() == m.nodes@[k].den()
                && m.nodes@[k].op < m.kinds@.len(),
        m.kinds@.len() <= g.kinds@.len(),
        forall|k: int|
            0 <= k < m.kinds@.len() ==> g.kinds@[k].den() == (#[trigger] m.kinds@[k]).den(),
        m.stages@.len() == g.stages@.len(),
        forall|k: int|
            0 <= k < g.stages@.len() ==> (#[trigger] g.stages@[k]).nodes@ == m.stages@[k].nodes@
                && g.stages@[k].outputs@ == m.stages@[k].outputs@,
        g.lens@ == m.lens@,
        g.padding.pad is None && m.padding.pad is None,
        g.padding.padded@.len() == 0 && m.padding.padded@.len() == 0,
    ensures
        operator_graph_matches(g.den(), m.den()),
{
    reveal(operator_graph_matches);
    reveal(GraphData::den);
    let (x, y) = (g.den(), m.den());
    assert(x.nodes =~= y.nodes);
    assert forall|n: GraphNodeId| #[trigger] y.nodes.contains_key(n) implies y.kinds.contains_key(
        y.nodes[n].op,
    ) by {
        assert(g.nodes@[n.base as int].den() == m.nodes@[n.base as int].den());
    }
    assert forall|s: StageId| #[trigger] x.stages.contains_key(s) implies x.stages[s]
        == y.stages[s] by {
        assert(g.stages@[s.0 as int].nodes@ == m.stages@[s.0 as int].nodes@);
        assert(x.stages[s] =~= y.stages[s]);
    }
    assert(x.stages =~= y.stages);
    assert forall|s: StageId| #[trigger] x.outputs.contains_key(s) implies x.outputs[s]
        == y.outputs[s] by {
        assert(g.stages@[s.0 as int].outputs@ == m.stages@[s.0 as int].outputs@);
        assert(x.outputs[s] =~= y.outputs[s]);
    }
    assert forall|s: StageId| #[trigger] y.outputs.contains_key(s) implies x.outputs.contains_key(
        s,
    ) by {
        assert(g.stages@[s.0 as int].outputs@ == m.stages@[s.0 as int].outputs@);
    }
    assert(x.outputs =~= y.outputs);
    assert(g.padding.padded@ =~= m.padding.padded@);
    assert(x.padding == y.padding);
}

// ---------------------------------------------------------------- The weights
/// The number of elements of the shape, if it fits.
fn count_elements(shape: &[u64], steps: &mut u64) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == elements(shape@),
{
    let mut n: u64 = 1;
    let mut i: usize = 0;
    while i < shape.len()
        invariant
            i <= shape@.len(),
            n == elements(shape@.take(i as int)),
        decreases shape@.len() - i,
    {
        count(steps, 1);
        assert(shape@.take(i + 1).drop_last() =~= shape@.take(i as int));
        n = n.checked_mul(shape[i])?;
        i += 1;
    }
    assert(shape@.take(i as int) =~= shape@);
    Some(n)
}

/// `sources` finds the first `k` weight sources by their node, and no node has two.
spec fn sources_found(m: ModelData, k: int, sources: Seq<Option<usize>>) -> bool {
    &&& sources.len() == m.graph.nodes@.len()
    &&& forall|i: int|
        0 <= i < k ==> weight_source_ok(m.graph, #[trigger] m.weights@[i])
            && sources[m.weights@[i].node.0 as int] == Some(i as usize)
    &&& forall|b: int|
        0 <= b < sources.len() ==> (#[trigger] sources[b] matches Some(i) ==> i < k
            && m.weights@[i as int].node.0 == b)
}

/// The elements of the source's tensors together, if there is a tensor and their shapes differ at
/// most in the outermost dimension. `at` and `i` are the source's node and number, for the refusal.
fn count_tensors(source: &WeightSourceData, at: Option<NodeIx>, i: u64, steps: &mut u64) -> (r:
    Result<u64, Refusal>)
    ensures
        r matches Ok(n) ==> n == elements_of(source.tensors@) && source.tensors@.len() > 0
            && tensors_alike(source.tensors@),
{
    if source.tensors.is_empty() {
        return Err(differs("weight source names no tensor", at, i));
    }
    let mut len: u64 = 0;
    let mut p: usize = 0;
    while p < source.tensors.len()
        invariant
            p <= source.tensors@.len(),
            source.tensors@.len() > 0,
            len == elements_of(source.tensors@.take(p as int)),
            forall|q: int|
                0 <= q < p ==> same_inner(
                    (#[trigger] source.tensors@[q]).shape@,
                    source.tensors@[0].shape@,
                ),
        decreases source.tensors@.len() - p,
    {
        let shape = source.tensors[p].shape.as_slice();
        if !inner_same(shape, source.tensors[0].shape.as_slice(), steps) {
            return Err(
                differs("weight's tensors differ in another dimension than the outermost", at, i),
            );
        }
        let one = match count_elements(shape, steps) {
            Some(n) => n,
            None => return Err(
                differs("weight's shape has more elements than fit in 64 bits", at, i),
            ),
        };
        assert(source.tensors@.take(p + 1).drop_last() =~= source.tensors@.take(p as int));
        len =
        match len.checked_add(one) {
            Some(n) => n,
            None => return Err(
                differs("weight's tensors have more elements than fit in 64 bits", at, i),
            ),
        };
        p += 1;
    }
    assert(source.tensors@.take(p as int) =~= source.tensors@);
    proof {
        reveal(tensors_alike);
    }
    Ok(len)
}

/// `same_inner`, decided.
fn inner_same(a: &[u64], b: &[u64], steps: &mut u64) -> (r: bool)
    ensures
        r == same_inner(a@, b@),
{
    proof {
        reveal(same_inner);
    }
    if a.len() != b.len() {
        return false;
    }
    let mut d: usize = 1;
    while d < a.len()
        invariant
            1 <= d,
            a@.len() == b@.len(),
            forall|c: int| 1 <= c < d && c < a@.len() ==> #[trigger] a@[c] == b@[c],
        decreases a@.len() - d,
    {
        count(steps, 1);
        if a[d] != b[d] {
            proof {
                reveal(same_inner);
            }
            return false;
        }
        d += 1;
    }
    true
}

/// Source `i` names a weight without a source so far, and at least one tensor; its tensors have as
/// many elements together.
fn check_weight_source(
    m: &ModelData,
    i: usize,
    sources: &mut Vec<Option<usize>>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        i < m.weights@.len(),
        sources_found(*m, i as int, old(sources)@),
    ensures
        r is Ok ==> sources_found(*m, i + 1, final(sources)@),
{
    count(steps, 1);
    let (g, source) = (&m.graph, &m.weights[i]);
    let (at, b) = (Some(source.node), source.node.0);
    if b >= g.nodes.len() as u64 {
        return Err(differs("weight source names something that is not a node", at, i as u64));
    }
    let op = g.nodes[b as usize].op;
    if op >= g.kinds.len() as u64 || !matches!(g.kinds[op as usize], OpKindData::Weight) {
        return Err(differs("weight source names a node that is not a weight", at, i as u64));
    }
    if sources[b as usize].is_some() {
        return Err(differs("weight has two sources", at, i as u64));
    }
    let len = count_tensors(source, at, i as u64, steps)?;
    if b >= g.lens.len() as u64 || g.lens[b as usize] != len {
        return Err(
            differs("weight's tensors have another number of elements than the weight", at, len),
        );
    }
    let ghost was = sources@;
    sources.set(b as usize, Some(i));
    proof {
        assert forall|k: int| 0 <= k < i + 1 implies weight_source_ok(
            m.graph,
            #[trigger] m.weights@[k],
        ) && sources@[m.weights@[k].node.0 as int] == Some(k as usize) by {
            if k < i {
                assert(was[m.weights@[k].node.0 as int] == Some(k as usize));
            }
        }
    }
    Ok(())
}

/// The weight sources are well formed. `Ok` finds each node's source.
fn check_weights(m: &ModelData, steps: &mut u64) -> (r: Result<Vec<Option<usize>>, Refusal>)
    ensures
        r matches Ok(sources) ==> weights_ok(*m) && sources_found(
            *m,
            m.weights@.len() as int,
            sources@,
        ),
{
    let g = &m.graph;
    let mut sources: Vec<Option<usize>> = Vec::new();
    while sources.len() < g.nodes.len()
        invariant
            sources@.len() <= g.nodes@.len(),
            forall|b: int| 0 <= b < sources@.len() ==> #[trigger] sources@[b] is None,
        decreases g.nodes@.len() - sources@.len(),
    {
        count(steps, 1);
        sources.push(None);
    }
    let mut i: usize = 0;
    while i < m.weights.len()
        invariant
            i <= m.weights@.len(),
            sources_found(*m, i as int, sources@),
        decreases m.weights@.len() - i,
    {
        check_weight_source(m, i, &mut sources, steps)?;
        i += 1;
    }
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            *g == m.graph,
            b <= g.nodes@.len(),
            sources@.len() == g.nodes@.len(),
            forall|x: int| 0 <= x < b && #[trigger] is_weight(*g, x) ==> sources@[x] is Some,
        decreases g.nodes@.len() - b,
    {
        count(steps, 1);
        let op = g.nodes[b].op;
        if op < g.kinds.len() as u64 && matches!(g.kinds[op as usize], OpKindData::Weight)
            && sources[b].is_none() {
            return Err(differs("weight has no source", Some(NodeIx(b as u64)), 0));
        }
        b += 1;
    }
    proof {
        reveal(weights_ok);
        assert forall|i: int, j: int| 0 <= i < j < m.weights@.len() implies (
        #[trigger] m.weights@[i]).node != (#[trigger] m.weights@[j]).node by {
            assert(sources@[m.weights@[i].node.0 as int] == Some(i as usize));
            assert(sources@[m.weights@[j].node.0 as int] == Some(j as usize));
        }
        assert forall|x: int| #[trigger] is_weight(m.graph, x) implies exists|k: int|
            0 <= k < m.weights@.len() && (#[trigger] m.weights@[k]).node.0 == x by {
            assert(sources@[x] is Some);
            let k = sources@[x]->Some_0 as int;
            assert(m.weights@[k].node.0 == x);
        }
    }
    Ok(sources)
}

// ---------------------------------------------------------------- What the numbers mean
fn specs_agree(a: &RegisteredSpec, b: &RegisteredSpec, steps: &mut u64) -> (r: bool)
    ensures
        r ==> same_spec(*a, *b),
{
    count(steps, 1);
    a.id == b.id && same_list(a.attributes.as_slice(), b.attributes.as_slice(), steps)
}

/// The plan's tables have the model's specs for the operations and the decoding.
fn check_meanings(m: &ModelData, p: &PolicyData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> meanings_match(*m, *p),
{
    if m.ops.len() != m.graph.kinds.len() {
        return Err(
            differs(
                "model has another number of operation specs than operations",
                None,
                m.ops.len() as u64,
            ),
        );
    }
    if p.ops.len() < m.ops.len() {
        return Err(
            differs("plan's operation table lacks a spec of the model", None, p.ops.len() as u64),
        );
    }
    if p.decode.len() != m.decode.len() {
        return Err(
            differs(
                "plan has another number of decode specs than the model",
                None,
                p.decode.len() as u64,
            ),
        );
    }
    let mut i: usize = 0;
    while i < m.ops.len()
        invariant
            m.ops@.len() <= p.ops@.len(),
            i <= m.ops@.len(),
            forall|k: int| 0 <= k < i ==> same_spec(p.ops@[k], #[trigger] m.ops@[k]),
        decreases m.ops@.len() - i,
    {
        if !specs_agree(&p.ops[i], &m.ops[i], steps) {
            return Err(
                differs(
                    "operation number means something else in the plan than in the model",
                    None,
                    i as u64,
                ),
            );
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < m.decode.len()
        invariant
            m.decode@.len() == p.decode@.len(),
            i <= m.decode@.len(),
            forall|k: int| 0 <= k < i ==> same_spec(p.decode@[k], #[trigger] m.decode@[k]),
        decreases m.decode@.len() - i,
    {
        if !specs_agree(&p.decode[i], &m.decode[i], steps) {
            return Err(differs("decode spec is not the model's", None, i as u64));
        }
        i += 1;
    }
    proof {
        reveal(meanings_match);
    }
    Ok(())
}

// ---------------------------------------------------------------- Codecs
/// `codecs` finds the first `k` leaf codecs by their node, and no node has two.
spec fn leaves_found(m: ModelData, k: int, codecs: Seq<Option<usize>>) -> bool {
    &&& codecs.len() == m.graph.nodes@.len()
    &&& forall|i: int|
        0 <= i < k ==> (#[trigger] m.leaves@[i]).node.0 < codecs.len()
            && codecs[m.leaves@[i].node.0 as int] == Some(i as usize)
    &&& forall|b: int|
        0 <= b < codecs.len() ==> (#[trigger] codecs[b] matches Some(i) ==> i < k
            && m.leaves@[i as int].node.0 == b)
}

/// Finds each node's leaf codec.
fn index_leaves(m: &ModelData, steps: &mut u64) -> (r: Result<Vec<Option<usize>>, Refusal>)
    ensures
        r matches Ok(codecs) ==> leaves_found(*m, m.leaves@.len() as int, codecs@),
{
    let n = m.graph.nodes.len();
    let mut codecs: Vec<Option<usize>> = Vec::new();
    while codecs.len() < n
        invariant
            codecs@.len() <= n,
            forall|b: int| 0 <= b < codecs@.len() ==> #[trigger] codecs@[b] is None,
        decreases n - codecs@.len(),
    {
        count(steps, 1);
        codecs.push(None);
    }
    let mut i: usize = 0;
    while i < m.leaves.len()
        invariant
            n == m.graph.nodes@.len(),
            i <= m.leaves@.len(),
            leaves_found(*m, i as int, codecs@),
        decreases m.leaves@.len() - i,
    {
        count(steps, 1);
        let b = m.leaves[i].node;
        if b.0 >= n as u64 {
            return Err(differs("leaf codec names something that is not a node", Some(b), i as u64));
        }
        if codecs[b.0 as usize].is_some() {
            return Err(differs("node has two codecs", Some(b), i as u64));
        }
        let ghost was = codecs@;
        codecs.set(b.0 as usize, Some(i));
        proof {
            assert forall|k: int| 0 <= k < i + 1 implies (#[trigger] m.leaves@[k]).node.0
                < codecs@.len() && codecs@[m.leaves@[k].node.0 as int] == Some(k as usize) by {
                if k < i {
                    assert(was[m.leaves@[k].node.0 as int] == Some(k as usize));
                }
            }
        }
        i += 1;
    }
    Ok(codecs)
}

/// Every client input has a codec.
fn check_client_inputs(m: &ModelData, codecs: &[Option<usize>], steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        codecs@.len() == m.graph.nodes@.len(),
    ensures
        r is Ok ==> forall|b: int|
            0 <= b < codecs@.len() && m.graph.nodes@[b].op < m.graph.kinds@.len()
                && m.graph.kinds@[m.graph.nodes@[b].op as int] is ClientInput
                ==> #[trigger] codecs@[b] is Some,
{
    let g = &m.graph;
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            *g == m.graph,
            codecs@.len() == g.nodes@.len(),
            b <= g.nodes@.len(),
            forall|x: int|
                0 <= x < b && g.nodes@[x].op < g.kinds@.len()
                    && g.kinds@[g.nodes@[x].op as int] is ClientInput
                    ==> #[trigger] codecs@[x] is Some,
        decreases g.nodes@.len() - b,
    {
        count(steps, 1);
        let op = g.nodes[b].op;
        if op < g.kinds.len() as u64 && matches!(g.kinds[op as usize], OpKindData::ClientInput)
            && codecs[b].is_none() {
            return Err(differs("client input has no codec", Some(NodeIx(b as u64)), 0));
        }
        b += 1;
    }
    Ok(())
}

/// Every output node of stage `s` has a codec.
fn check_stage_outputs(m: &ModelData, s: usize, codecs: &[Option<usize>], steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        codecs@.len() == m.graph.nodes@.len(),
        s < m.graph.stages@.len(),
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < m.graph.stages@[s as int].outputs@.len() ==> (
            #[trigger] m.graph.stages@[s as int].outputs@[i]) < codecs@.len()
                && codecs@[m.graph.stages@[s as int].outputs@[i] as int] is Some,
{
    let outputs = &m.graph.stages[s].outputs;
    let mut i: usize = 0;
    while i < outputs.len()
        invariant
            *outputs == m.graph.stages@[s as int].outputs,
            i <= outputs@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] outputs@[k]) < codecs@.len()
                    && codecs@[outputs@[k] as int] is Some,
        decreases outputs@.len() - i,
    {
        count(steps, 1);
        let b = outputs[i];
        if b >= codecs.len() as u64 || codecs[b as usize].is_none() {
            return Err(differs("output node has no codec", Some(NodeIx(b)), s as u64));
        }
        i += 1;
    }
    Ok(())
}

/// The leaf codecs are complete, one a node. `Ok` finds each node's codec.
fn check_leaves(m: &ModelData, steps: &mut u64) -> (r: Result<Vec<Option<usize>>, Refusal>)
    ensures
        r matches Ok(codecs) ==> leaves_ok(*m) && leaves_found(*m, m.leaves@.len() as int, codecs@),
{
    let n: usize = m.leaves.len();
    let codecs = index_leaves(m, steps)?;
    check_client_inputs(m, codecs.as_slice(), steps)?;
    let stages = &m.graph.stages;
    let mut s: usize = 0;
    while s < stages.len()
        invariant
            *stages == m.graph.stages,
            codecs@.len() == m.graph.nodes@.len(),
            s <= stages@.len(),
            forall|x: int, i: int|
                0 <= x < s && 0 <= i < stages@[x].outputs@.len() ==> (
                #[trigger] stages@[x].outputs@[i]) < codecs@.len()
                    && codecs@[stages@[x].outputs@[i] as int] is Some,
        decreases stages@.len() - s,
    {
        count(steps, 1);
        check_stage_outputs(m, s, codecs.as_slice(), steps)?;
        s += 1;
    }
    proof {
        reveal(leaves_ok);
        assert(m.leaves@.len() == n);
        assert forall|i: int, j: int| 0 <= i < j < m.leaves@.len() implies (
        #[trigger] m.leaves@[i]).node != (#[trigger] m.leaves@[j]).node by {
            assert(codecs@[m.leaves@[i].node.0 as int] == Some(i as usize));
            assert(codecs@[m.leaves@[j].node.0 as int] == Some(j as usize));
        }
        assert forall|b: int| #[trigger] is_boundary(m.graph, b) implies exists|k: int|
            0 <= k < m.leaves@.len() && (#[trigger] m.leaves@[k]).node.0 == b by {
            reveal(is_boundary);
            assert(codecs@[b] is Some);
            let k = codecs@[b]->Some_0 as int;
            assert(m.leaves@[k].node.0 == b);
        }
    }
    Ok(codecs)
}

/// Which weight source and which leaf codec each node has, by their numbers.
struct SourceIndices {
    weights: Vec<Option<usize>>,
    leaves: Vec<Option<usize>>,
}

impl SourceIndices {
    spec fn ok(&self, m: ModelData) -> bool {
        &&& sources_found(m, m.weights@.len() as int, self.weights@)
        &&& leaves_found(m, m.leaves@.len() as int, self.leaves@)
    }
}

fn number_means(p: &PolicyData, codec: u64, spec: &RegisteredSpec, steps: &mut u64) -> (r: bool)
    ensures
        r ==> means(*p, codec, *spec),
{
    codec < p.codecs.len() as u64 && specs_agree(&p.codecs[codec as usize], spec, steps)
}

/// The codec's format is the one of the spec's id, in whatever form.
fn number_names(p: &PolicyData, codec: u64, spec: &RegisteredSpec, steps: &mut u64) -> (r: bool)
    ensures
        r ==> codec < p.codecs@.len() && p.codecs@[codec as int].id@ == spec.id@,
{
    count(steps, 1);
    codec < p.codecs.len() as u64 && p.codecs[codec as usize].id == spec.id
}

/// A view of `target`'s node with codec number `codec`.
fn check_codec(
    m: &ModelData,
    p: &PolicyData,
    indices: &SourceIndices,
    codec: u64,
    target: &TargetData,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        indices.ok(*m),
    ensures
        r is Ok ==> codec_ok(*m, *p, codec, *target),
{
    count(steps, 1);
    let (n_weights, n_leaves): (usize, usize) = (m.weights.len(), m.leaves.len());
    let b = target.node.base;
    // A node past the graph has none: every source and codec names a node of the graph.
    if target.node.sub == 0 && b.0 < indices.weights.len() as u64 {
        if let Some(i) = indices.weights[b.0 as usize] {
            if m.weights[i].scales.is_some() {
                if !number_names(p, codec, &m.weights[i].codec, steps) {
                    return Err(
                        differs(
                            "weight of codes and scales is viewed in another format than its source names",
                            Some(b),
                            codec,
                        ),
                    );
                }
            } else if !number_means(p, codec, &m.weights[i].codec, steps) {
                return Err(
                    differs(
                        "weight is viewed in another codec than its source names",
                        Some(b),
                        codec,
                    ),
                );
            }
        }
        if let Some(i) = indices.leaves[b.0 as usize] {
            if !number_means(p, codec, &m.leaves[i].codec, steps) {
                return Err(
                    differs(
                        "client input or output is viewed in another codec than its leaf codec",
                        Some(b),
                        codec,
                    ),
                );
            }
        }
    }
    proof {
        reveal(codec_ok);
        assert(m.weights@.len() == n_weights && m.leaves@.len() == n_leaves);
        assert forall|i: int|
            0 <= i < m.weights@.len() && target.node.sub == 0 && (#[trigger] m.weights@[i]).node
                == b implies views_as(*p, codec, m.weights@[i]) by {
            assert(indices.weights@[b.0 as int] == Some(i as usize));
        }
        assert forall|i: int|
            0 <= i < m.leaves@.len() && target.node.sub == 0 && (#[trigger] m.leaves@[i]).node
                == b implies means(*p, codec, m.leaves@[i].codec) by {
            assert(indices.leaves@[b.0 as int] == Some(i as usize));
        }
    }
    Ok(())
}

fn check_facts(
    m: &ModelData,
    p: &PolicyData,
    indices: &SourceIndices,
    facts: &[AssertData],
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        indices.ok(*m),
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < facts@.len() ==> fact_codec_ok(*m, *p, #[trigger] facts@[i]),
{
    let mut i: usize = 0;
    while i < facts.len()
        invariant
            indices.ok(*m),
            i <= facts@.len(),
            forall|k: int| 0 <= k < i ==> fact_codec_ok(*m, *p, #[trigger] facts@[k]),
        decreases facts@.len() - i,
    {
        count(steps, 1);
        if let AssertData::Stores { view, target } = &facts[i] {
            check_codec(m, p, indices, view.codec, target, steps)?;
        }
        i += 1;
    }
    Ok(())
}

/// The ports and outputs of unit `u`. A contract or a port that is missing is refused by the rules
/// on units and bindings.
fn check_unit(
    m: &ModelData,
    d: &DeploymentData,
    indices: &SourceIndices,
    u: &UnitData,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        indices.ok(*m),
    ensures
        r is Ok ==> unit_codecs_ok(*m, *d, *u),
{
    count(steps, 1);
    proof {
        reveal(unit_codecs_ok);
    }
    if u.contract.0 >= d.contracts.len() as u64 {
        return Ok(());
    }
    let k = &d.contracts[u.contract.0 as usize];
    let to = &u.binding;
    let mut i: usize = 0;
    while i < k.inputs.len() && i < to.inputs.len()
        invariant
            indices.ok(*m),
            forall|x: int|
                0 <= x < i ==> codec_ok(
                    *m,
                    d.policy,
                    k.inputs@[x].view.codec,
                    #[trigger] to.inputs@[x],
                ),
        ensures
            i >= k.inputs@.len() || i >= to.inputs@.len(),
        decreases k.inputs@.len() - i,
    {
        check_codec(m, &d.policy, indices, k.inputs[i].view.codec, &to.inputs[i], steps)?;
        i += 1;
    }
    let mut o: usize = 0;
    while o < k.outputs.len() && o < to.outputs.len()
        invariant
            indices.ok(*m),
            forall|x: int|
                0 <= x < o ==> codec_ok(
                    *m,
                    d.policy,
                    k.outputs@[x].view.codec,
                    #[trigger] to.outputs@[x],
                ),
        ensures
            o >= k.outputs@.len() || o >= to.outputs@.len(),
        decreases k.outputs@.len() - o,
    {
        check_codec(m, &d.policy, indices, k.outputs[o].view.codec, &to.outputs[o], steps)?;
        o += 1;
    }
    Ok(())
}

fn check_plan(
    m: &ModelData,
    d: &DeploymentData,
    indices: &SourceIndices,
    p: &PlanData,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        indices.ok(*m),
    ensures
        r is Ok ==> plan_codecs_ok(*m, *d, *p),
{
    count(steps, 1);
    check_facts(m, &d.policy, indices, p.entry.as_slice(), steps)?;
    check_facts(m, &d.policy, indices, p.exit.as_slice(), steps)?;
    let mut i: usize = 0;
    while i < p.units.len()
        invariant
            indices.ok(*m),
            i <= p.units@.len(),
            forall|x: int| 0 <= x < i ==> unit_codecs_ok(*m, *d, #[trigger] p.units@[x]),
        decreases p.units@.len() - i,
    {
        check_unit(m, d, indices, &p.units[i], steps)?;
        i += 1;
    }
    proof {
        reveal(plan_codecs_ok);
    }
    Ok(())
}

/// **Plan data `d` is about model `m`** (module doc).
pub fn check_model(m: &ModelData, d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> model_matches(*m, *d),
{
    check_same_graph(&m.graph, &d.reference_graph, steps)?;
    check_meanings(m, &d.policy, steps)?;
    let weights = check_weights(m, steps)?;
    let leaves = check_leaves(m, steps)?;
    let indices = SourceIndices { weights, leaves };
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            indices.ok(*m),
            p <= d.plans@.len(),
            forall|k: int| 0 <= k < p ==> plan_codecs_ok(*m, *d, #[trigger] d.plans@[k]),
        decreases d.plans@.len() - p,
    {
        check_plan(m, d, &indices, &d.plans[p], steps)?;
        p += 1;
    }
    proof {
        reveal(codecs_match);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    const WEIGHT: u64 = 0;
    const OP: u64 = 1;
    const TOKENS: u64 = 2;
    /// Codec numbers of the plan.
    const FP16: u64 = 0;
    const BF16: u64 = 1;
    const I32: u64 = 2;
    const FP32: u64 = 3;
    const U32: u64 = 4;

    fn read(base: u64) -> InputData {
        InputData {
            source: NodeIdData {
                base: NodeIx(base),
                sub: 0,
            },
            edge: 0,
            lo: 0,
            hi: Some(1),
            pick: PickData::Each,
        }
    }

    /// Weights 0 and 1 of 6 and 4 elements, output node 2 over both, the client's tokens (3), and
    /// an inner node 4.
    fn graph() -> GraphData {
        let node = |op, reads: &[u64]| NodeData {
            op,
            inputs: reads.iter().map(|b| read(*b)).collect(),
        };
        GraphData {
            nodes: vec![
                node(WEIGHT, &[]),
                node(WEIGHT, &[]),
                node(OP, &[0, 1]),
                node(TOKENS, &[]),
                node(OP, &[3]),
            ],
            kinds: vec![
                OpKindData::Weight,
                OpKindData::Continuous,
                OpKindData::ClientInput,
            ],
            laws: vec![],
            parts: vec![],
            stages: vec![StageData {
                nodes: vec![0, 1, 2, 3, 4],
                outputs: vec![2],
            }],
            lens: vec![6, 4, 8, 8, 8],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        }
    }

    fn meaning(id: &str, words: &[u64]) -> RegisteredSpec {
        RegisteredSpec {
            id: id.into(),
            attributes: words.to_vec(),
        }
    }

    fn ops() -> Vec<RegisteredSpec> {
        vec![
            meaning("weight", &[]),
            meaning("matmul", &[2, 3]),
            meaning("tokens", &[]),
        ]
    }

    fn source(node: u64, shape: &[u64], codec: &str) -> WeightSourceData {
        let tensors = vec![CheckpointTensorData {
            name: format!("w{node}"),
            shape: shape.to_vec(),
        }];
        WeightSourceData {
            node: NodeIx(node),
            tensors,
            dtype: codec.to_uppercase(),
            codec: meaning(codec, &[16]),
            scales: None,
        }
    }

    fn linear() -> LinearData {
        LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        }
    }

    fn zero() -> AffineData {
        AffineData {
            linear: linear(),
            words: vec![],
        }
    }

    fn view(codec: u64) -> ViewData {
        ViewData {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            cells: vec![],
            write_units: vec![],
            codec,
            lane: linear(),
        }
    }

    fn target(node: u64) -> TargetData {
        let node = NodeIdData {
            base: NodeIx(node),
            sub: 0,
        };
        TargetData {
            node,
            group: zero(),
            index: zero(),
            element: zero(),
            pin: None,
        }
    }

    /// Node `node` is held with codec number `codec`.
    fn held(node: u64, codec: u64) -> AssertData {
        AssertData::Stores {
            view: view(codec),
            target: target(node),
        }
    }

    /// A kernel that reads weight 0 and the tokens, and writes the output node.
    fn kernel() -> ContractData {
        let port = |codec| PortData {
            view: view(codec),
            members: zero(),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let output = OutputData {
            view: view(FP32),
            source: OperandData::Body(0),
            live: vec![],
            pin: None,
        };
        ContractData {
            events: vec![],
            items: zero(),
            inputs: vec![port(BF16), port(I32)],
            body: vec![],
            outputs: vec![output],
        }
    }

    fn unit() -> UnitData {
        let binding = BindingData {
            body_nodes: vec![],
            item_group: zero(),
            item_index: zero(),
            inputs: vec![target(0), target(3)],
            outputs: vec![target(2)],
        };
        UnitData {
            contract: ContractIx(0),
            binding,
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        }
    }

    fn model() -> ModelData {
        let decode = vec![meaning("sample_one", &[2])];
        let leaf = |node, codec| LeafCodecData {
            node: NodeIx(node),
            codec: meaning(codec, &[32]),
        };
        let weights = vec![source(0, &[2, 3], "bf16"), source(1, &[4], "fp16")];
        ModelData {
            graph: graph(),
            ops: ops(),
            decode,
            weights,
            leaves: vec![leaf(3, "i32"), leaf(2, "fp32")],
        }
    }

    /// A plan that holds every node in its codec, on entry and on exit, and runs the kernel once.
    fn plan() -> DeploymentData {
        let facts = || {
            vec![
                held(0, BF16),
                held(1, FP16),
                held(2, FP32),
                held(3, I32),
                held(4, FP16),
            ]
        };
        let frame = FrameData {
            params: vec![],
            allocs: vec![],
            buffers: vec![],
        };
        let one = PlanData {
            units: vec![unit()],
            streams: 1,
            entry: facts(),
            exit: facts(),
            exit_srcs: vec![],
            frame,
            captured: None,
            hints: vec![],
        };
        let codecs = vec![
            meaning("fp16", &[16]),
            meaning("bf16", &[16]),
            meaning("i32", &[32]),
            meaning("fp32", &[32]),
            meaning("u32", &[32]),
        ];
        let decode = vec![meaning("sample_one", &[2])];
        let policy = PolicyData {
            ops: ops(),
            codecs,
            decode,
            laws: vec![],
            parts: vec![],
        };
        DeploymentData {
            policy,
            devices: vec![],
            reference_graph: graph(),
            cert: vec![],
            contracts: vec![kernel()],
            plans: vec![one],
        }
    }

    fn check(change: fn(&mut ModelData, &mut DeploymentData)) -> Result<(), Refusal> {
        let (mut m, mut d) = (model(), plan());
        change(&mut m, &mut d);
        check_model(&m, &d, &mut 0)
    }

    fn refused(
        cause: &'static str,
        node: Option<u64>,
        value: u64,
        change: fn(&mut ModelData, &mut DeploymentData),
    ) {
        assert_eq!(
            check(change),
            Err(differs(cause, node.map(NodeIx), value)),
            "{cause}"
        );
    }

    #[test]
    fn the_plan_s_graph_is_the_model_s() {
        assert_eq!(check(|_, _| ()), Ok(()));
        refused(
            "graph has another number of nodes than the model's",
            None,
            2,
            |_, d| d.reference_graph.nodes.truncate(2),
        );
        refused("graph lacks an operation of the model", None, 1, |_, d| {
            d.reference_graph.kinds.truncate(1)
        });
        refused(
            "graph has another number of stages than the model's",
            None,
            0,
            |_, d| d.reference_graph.stages.clear(),
        );
        refused("node's operation is not the model's", Some(2), 0, |_, d| {
            d.reference_graph.nodes[2].op = WEIGHT
        });
        refused(
            "node has another number of inputs than the model's",
            Some(2),
            1,
            |_, d| d.reference_graph.nodes[2].inputs.truncate(1),
        );
        refused("operation's kind is not the model's", None, 1, |_, d| {
            d.reference_graph.kinds[1] = OpKindData::Discrete
        });
        refused("stage's nodes are not the model's", None, 0, |_, d| {
            d.reference_graph.stages[0].nodes.swap(0, 1)
        });
        refused("stage's outputs are not the model's", None, 0, |_, d| {
            d.reference_graph.stages[0].outputs[0] = 1
        });
        refused(
            "lengths of the values are not the model's",
            None,
            5,
            |_, d| d.reference_graph.lens[2] = 9,
        );
    }

    /// Each part of an input counts, the two weights swapped above all.
    #[test]
    fn every_part_of_an_input_is_compared() {
        let input = "node's input is not the model's";
        refused(input, Some(2), 0, |_, d| {
            d.reference_graph.nodes[2].inputs.swap(0, 1)
        });
        refused(input, Some(2), 1, |_, d| {
            d.reference_graph.nodes[2].inputs[1].source.sub = 1
        });
        refused(input, Some(2), 1, |_, d| {
            d.reference_graph.nodes[2].inputs[1].edge = 1
        });
        refused(input, Some(2), 1, |_, d| {
            d.reference_graph.nodes[2].inputs[1].lo = 1
        });
        refused(input, Some(2), 1, |_, d| {
            d.reference_graph.nodes[2].inputs[1].hi = Some(2)
        });
        refused(input, Some(2), 1, |_, d| {
            d.reference_graph.nodes[2].inputs[1].hi = None
        });
        refused(input, Some(2), 1, |_, d| {
            d.reference_graph.nodes[2].inputs[1].pick = PickData::Group
        });
        refused(input, Some(2), 1, |_, d| {
            d.reference_graph.nodes[2].inputs[1].pick = PickData::Ends(4)
        });
    }

    /// A plan that splits nodes adds operations and specs of its own; the model has none of them.
    #[test]
    fn the_plan_adds_only_after_the_model() {
        let adds = |_: &mut ModelData, d: &mut DeploymentData| {
            d.reference_graph.kinds.push(OpKindData::Continuous);
            d.policy.ops.push(meaning("slice", &[2]));
            d.reference_graph.laws.push(LawUseData {
                law: 0,
                node: 2,
                nodes: vec![],
                lens: vec![],
            });
        };
        assert_eq!(check(adds), Ok(()));
        // A node of the model whose operation only the plan lists.
        let borrowed = |m: &mut ModelData, d: &mut DeploymentData| {
            d.reference_graph.kinds.push(OpKindData::Continuous);
            d.policy.ops.push(meaning("anything", &[]));
            (m.graph.nodes[2].op, d.reference_graph.nodes[2].op) = (3, 3);
        };
        refused(
            "model's node has an operation the model does not list",
            Some(2),
            3,
            borrowed,
        );
        // The plan points a node of the model at an operation of its own.
        let pointed = |_: &mut ModelData, d: &mut DeploymentData| {
            d.reference_graph.kinds.push(OpKindData::Continuous);
            d.policy.ops.push(meaning("anything", &[]));
            d.reference_graph.nodes[2].op = 3;
        };
        refused("node's operation is not the model's", Some(2), 3, pointed);
        let laws = "model's graph lists laws or splits, which are the plan's to choose";
        refused(laws, None, 1, |m, _| {
            m.graph.laws.push(LawUseData {
                law: 0,
                node: 2,
                nodes: vec![],
                lens: vec![],
            })
        });
        assert_eq!(
            check(|m, _| m.graph.padding.pad = Some(0)),
            Err(Refusal::Unsupported(FEATURE_PADDING))
        );
        assert_eq!(
            check(|_, d| d.reference_graph.padding.pad = Some(0)),
            Err(Refusal::Unsupported(FEATURE_PADDING))
        );
    }

    #[test]
    fn numbers_mean_in_the_plan_what_they_mean_in_the_model() {
        let op = "operation number means something else in the plan than in the model";
        refused(op, None, 0, |_, d| d.policy.ops.swap(0, 1));
        refused(op, None, 1, |_, d| d.policy.ops[1].attributes[1] = 4);
        refused(op, None, 1, |_, d| d.policy.ops[1].attributes.truncate(1));
        refused(
            "plan's operation table lacks a spec of the model",
            None,
            1,
            |_, d| d.policy.ops.truncate(1),
        );
        refused(
            "model has another number of operation specs than operations",
            None,
            1,
            |m, _| m.ops.truncate(1),
        );
        refused(
            "plan has another number of decode specs than the model",
            None,
            0,
            |_, d| d.policy.decode.clear(),
        );
        // The decode spec names the output node.
        refused("decode spec is not the model's", None, 0, |_, d| {
            d.policy.decode[0].attributes[0] = 1
        });
        refused("decode spec is not the model's", None, 0, |_, d| {
            d.policy.decode[0].id = "other".into()
        });
    }

    /// Codec numbers are the plan's; what they mean must be what the weight's source says.
    #[test]
    fn weights_are_viewed_in_the_codec_their_source_names() {
        let codec = "weight is viewed in another codec than its source names";
        refused(codec, Some(0), BF16, |_, d| d.policy.codecs.swap(0, 1));
        refused(codec, Some(0), BF16, |_, d| {
            d.policy.codecs[1].attributes[0] = 8
        });
        refused(codec, Some(1), BF16, |_, d| {
            d.plans[0].entry[1] = held(1, BF16)
        });
        refused(codec, Some(1), BF16, |_, d| {
            d.plans[0].exit[1] = held(1, BF16)
        });
        refused(codec, Some(0), 9, |_, d| d.plans[0].entry.push(held(0, 9)));
        refused(codec, Some(0), FP16, |_, d| {
            d.contracts[0].inputs[0].view.codec = FP16
        });
        // The model has no codec for an inner node: its codec is the plan's choice.
        assert_eq!(check(|_, d| d.plans[0].entry[4] = held(4, BF16)), Ok(()));
    }

    /// A weight of codes and scales is viewed in the format that its source names, in any of its
    /// forms: on entry, on exit and at a port. A view in another format, such as that of the codes
    /// alone, is refused.
    #[test]
    fn a_weight_of_codes_and_scales_is_viewed_in_its_format_alone() {
        fn scaled(m: &mut ModelData, node: usize, words: &[u64]) {
            let id = m.weights[node].codec.id.clone();
            m.weights[node].codec = meaning(&id, words);
            m.weights[node].scales = Some(WeightScalesData {
                tensors: vec![CheckpointTensorData {
                    name: "s".into(),
                    shape: vec![1, 1],
                }],
                dtype: "BF16".into(),
                block_rows: 128,
                block_cols: 128,
            });
        }
        let cause = "weight of codes and scales is viewed in another format than its source names";
        assert_eq!(
            check(|m, _| scaled(m, 1, &[7])),
            Ok(()),
            "another form of the format"
        );
        refused(cause, Some(1), BF16, |m, d| {
            scaled(m, 1, &[7]);
            d.plans[0].entry[1] = held(1, BF16);
        });
        refused(cause, Some(1), FP16, |m, _| {
            scaled(m, 1, &[7]);
            m.weights[1].codec = meaning("codes", &[7]);
        });
        refused(cause, Some(0), BF16, |m, d| {
            scaled(m, 0, &[]);
            m.weights[0].codec = meaning("codes", &[]);
            (d.plans[0].entry, d.plans[0].exit) = (vec![], vec![]);
        });
    }

    /// Where the client and the decoding meet the model: token ids read as another integer, the
    /// output written as one.
    #[test]
    fn client_inputs_and_outputs_are_viewed_in_their_codec() {
        let codec = "client input or output is viewed in another codec than its leaf codec";
        refused(codec, Some(3), U32, |_, d| {
            d.plans[0].entry[3] = held(3, U32)
        });
        refused(codec, Some(3), U32, |_, d| {
            d.contracts[0].inputs[1].view.codec = U32
        });
        refused(codec, Some(2), I32, |_, d| {
            d.contracts[0].outputs[0].view.codec = I32
        });
        refused(codec, Some(2), I32, |_, d| {
            d.plans[0].exit[2] = held(2, I32)
        });
        // Unit 1 is checked too, though it runs the same kernel: here it reads the tokens as bf16.
        let second = |_: &mut ModelData, d: &mut DeploymentData| {
            let mut u = unit();
            u.binding.inputs[0] = target(3);
            d.plans[0].units.push(u);
        };
        refused(codec, Some(3), BF16, second);
    }

    #[test]
    fn every_client_input_and_output_has_one_leaf_codec() {
        refused(
            "leaf codec names something that is not a node",
            Some(5),
            1,
            |m, _| m.leaves[1].node = NodeIx(5),
        );
        refused("node has two codecs", Some(3), 1, |m, _| {
            m.leaves[1].node = NodeIx(3)
        });
        refused("client input has no codec", Some(3), 0, |m, _| {
            drop(m.leaves.remove(0))
        });
        refused("output node has no codec", Some(2), 0, |m, _| {
            m.leaves.truncate(1)
        });
    }

    #[test]
    fn every_weight_has_one_source_of_its_length() {
        refused(
            "weight source names something that is not a node",
            Some(5),
            1,
            |m, _| m.weights[1].node = NodeIx(5),
        );
        refused(
            "weight source names a node that is not a weight",
            Some(2),
            1,
            |m, _| m.weights[1].node = NodeIx(2),
        );
        refused("weight has two sources", Some(0), 2, |m, _| {
            m.weights.push(source(0, &[6], "bf16"))
        });
        refused("weight has no source", Some(1), 0, |m, _| {
            m.weights.truncate(1)
        });
        let long = "weight's tensors have another number of elements than the weight";
        refused(long, Some(1), 8, |m, _| {
            m.weights[1].tensors[0].shape = vec![2, 4]
        });
        refused(long, Some(1), 1, |m, _| {
            m.weights[1].tensors[0].shape = vec![]
        });
        let wide = "weight's shape has more elements than fit in 64 bits";
        refused(wide, Some(1), 1, |m, _| {
            m.weights[1].tensors[0].shape = vec![1 << 32, 1 << 32, 0]
        });
    }

    /// A weight of four elements as two tensors of two, one after another; and lists that are too
    /// short, too long, empty, or of more elements than a number holds.
    #[test]
    fn a_source_may_name_several_tensors() {
        fn listed(m: &mut ModelData, names: &[&str], each: u64) {
            m.weights[1].tensors = names
                .iter()
                .map(|n| CheckpointTensorData {
                    name: n.to_string(),
                    shape: vec![each],
                })
                .collect();
        }
        assert_eq!(check(|m, _| listed(m, &["a", "b"], 2)), Ok(()));
        let long = "weight's tensors have another number of elements than the weight";
        refused(long, Some(1), 2, |m, _| listed(m, &["a"], 2));
        refused(long, Some(1), 8, |m, _| listed(m, &["a", "b"], 4));
        refused("weight source names no tensor", Some(1), 1, |m, _| {
            listed(m, &[], 4)
        });
        let wide = "weight's tensors have more elements than fit in 64 bits";
        refused(wide, Some(1), 1, |m, _| listed(m, &["a", "b"], 1 << 63));
    }

    /// Weight 0 has six elements. Its tensors have two columns each and rows of their own; the last
    /// one short, or one more, is refused, and so is a tensor of other columns or of another number
    /// of dimensions whose elements would make up the six.
    #[test]
    fn each_tensor_of_a_source_has_its_own_rows() {
        fn shaped(m: &mut ModelData, shapes: &[&[u64]]) {
            let tensor = |(i, shape): (usize, &&[u64])| CheckpointTensorData {
                name: format!("t{i}"),
                shape: shape.to_vec(),
            };
            m.weights[0].tensors = shapes.iter().enumerate().map(tensor).collect();
        }
        assert_eq!(check(|m, _| shaped(m, &[&[2, 2], &[1, 2]])), Ok(()));
        assert_eq!(check(|m, _| shaped(m, &[&[1, 2], &[2, 2]])), Ok(()));
        assert_eq!(
            check(|m, _| shaped(m, &[&[1, 2], &[0, 2], &[2, 2], &[0, 2]])),
            Ok(())
        );
        let long = "weight's tensors have another number of elements than the weight";
        refused(long, Some(0), 4, |m, _| shaped(m, &[&[2, 2], &[0, 2]]));
        refused(long, Some(0), 8, |m, _| shaped(m, &[&[2, 2], &[2, 2]]));
        let inner = "weight's tensors differ in another dimension than the outermost";
        refused(inner, Some(0), 0, |m, _| shaped(m, &[&[1, 2], &[1, 4]]));
        refused(inner, Some(0), 0, |m, _| shaped(m, &[&[2, 2], &[2]]));
        refused(inner, Some(0), 0, |m, _| {
            shaped(m, &[&[1, 2, 2], &[1, 2, 1]])
        });
    }

    #[test]
    fn steps_are_linear_in_the_model() {
        let grow = |g: &mut GraphData, n: u64| {
            for _ in 0..n {
                let b = g.nodes.len() as u64;
                g.nodes.push(NodeData {
                    op: WEIGHT,
                    inputs: vec![],
                });
                g.nodes.push(NodeData {
                    op: OP,
                    inputs: vec![read(b), read(b - 1)],
                });
                g.lens.extend([4, 4]);
                g.stages[0].nodes.extend([b, b + 1]);
            }
        };
        let steps = |n: u64| {
            let (mut m, mut d) = (model(), plan());
            grow(&mut m.graph, n);
            grow(&mut d.reference_graph, n);
            m.weights
                .extend((0..n).map(|i| source(5 + 2 * i, &[2, 2], "bf16")));
            d.plans[0].units.extend((0..n).map(|_| unit()));
            d.plans[0]
                .entry
                .extend((0..n).map(|i| held(5 + 2 * i, BF16)));
            let mut steps = 0;
            assert_eq!(check_model(&m, &d, &mut steps), Ok(()));
            steps
        };
        let s = [1_000, 10_000, 100_000].map(steps);
        println!("check_model: {s:?} steps at 1,000, 10,000 and 100,000 weights");
        assert_eq!((s[1] - s[0]) / 9_000, (s[2] - s[1]) / 90_000);
    }
}
