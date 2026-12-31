//! The model graph is well formed: `check_model_graph` gives the core's `operator_graph_wf` of the
//! graph the data denotes.
//!
//! - Every node's operation has a kind, its inputs name nodes over well-formed windows, and a leaf
//!   (a client input or a weight) has none.
//! - Every stage lists nodes, each once, its outputs are among them, and so is every node they read
//!   in the same step.
//! - No node depends on itself within one step (`same_step`).
//! - Nothing is padded: a graph that declares padding is refused by name, since no check here
//!   decides `padding_ok`.
//!
//! One pass over the nodes and one over each stage. A stage's members are marked with the stage's
//! number, so membership is one lookup and the marks are never cleared. A member listed twice is
//! refused: the core reads the list as a set, and walking a node's inputs once a repeat would let a
//! small list cost a large number of steps.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use crate::lens::FEATURE_PADDING;
use coral_graph_ir::refusal::*;
use crate::same_step::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

/// The refusal of `rule` for `cause` at `node`; `value` is the number the cause names.
fn refuse(rule: GraphRule, cause: &'static str, node: Option<NodeIx>, value: u64) -> (r:
    GraphRefusal) {
    let mut values: Vec<i64> = Vec::new();
    values.push(
        if value <= i64::MAX as u64 {
            value as i64
        } else {
            i64::MAX
        },
    );
    GraphRefusal::Failed { rule, cause, node, values }
}

/// The refusal of rule `Admissible`.
pub fn refuse_node(cause: &'static str, node: Option<NodeIx>, value: u64) -> (r: GraphRefusal) {
    refuse(GraphRule::Admissible, cause, node, value)
}

/// The refusal of an input whose window is not well formed.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WINDOW: &'static str =
    "an input reads a group from behind its own step, or blocks of no step";

/// Two inputs that denote the same input.
pub fn same_input(a: &InputData, b: &InputData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    let hi = match (a.hi, b.hi) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    };
    let pick = match (a.pick, b.pick) {
        (PickData::Each, PickData::Each) | (PickData::Group, PickData::Group) => true,
        (PickData::Ends(x), PickData::Ends(y)) => x == y,
        _ => false,
    };
    a.source.base.0 == b.source.base.0 && a.source.sub == b.source.sub && a.edge == b.edge && a.lo
        == b.lo && hi && pick
}

// ---------------------------------------------------------------- Statements over the data
/// Node `b`: its operation has a kind, its inputs name nodes, and a leaf has none.
pub(crate) open spec fn node_ok(g: GraphData, b: int) -> bool {
    let n = g.nodes@[b];
    &&& (n.op as int) < g.kinds@.len()
    &&& forall|i: int|
        0 <= i < n.inputs@.len() ==> (#[trigger] n.inputs@[i]).source.sub == 0 && (
        n.inputs@[i].source.base.0 as int) < g.nodes@.len() && window_wf(n.inputs@[i].den().window)
    &&& (g.kinds@[n.op as int] is ClientInput || g.kinds@[n.op as int] is Weight)
        ==> n.inputs@.len() == 0
}

/// `x` is one of the first `k` members of stage `st`.
spec fn listed(st: StageData, k: int, x: int) -> bool {
    exists|j: int| 0 <= j < k && #[trigger] st.nodes@[j] == x
}

spec fn in_stage(st: StageData, x: int) -> bool {
    listed(st, st.nodes@.len() as int, x)
}

/// What stage `s`'s node `b` reads in the same step is in the stage.
spec fn sources_in_stage(g: GraphData, s: int, b: int) -> bool {
    forall|i: int|
        0 <= i < g.nodes@[b].inputs@.len() && (#[trigger] g.nodes@[b].inputs@[i]).lo == 0
            ==> in_stage(g.stages@[s], g.nodes@[b].inputs@[i].source.base.0 as int)
}

spec fn stage_ok(g: GraphData, s: int) -> bool {
    let st = g.stages@[s];
    &&& forall|j: int|
        0 <= j < st.nodes@.len() ==> (#[trigger] st.nodes@[j] as int) < g.nodes@.len()
            && sources_in_stage(g, s, st.nodes@[j] as int)
    &&& forall|i: int| 0 <= i < st.outputs@.len() ==> in_stage(st, #[trigger] st.outputs@[i] as int)
}

/// The marks after the first `k` members of stage `s`: exactly those nodes carry the stage's
/// number, and no node a later one.
spec fn marks(g: GraphData, s: int, k: int, mark: Seq<usize>) -> bool {
    &&& mark.len() == g.nodes@.len()
    &&& forall|x: int|
        0 <= x < mark.len() ==> #[trigger] mark[x] <= s + 1 && (mark[x] == s + 1 <==> listed(
            g.stages@[s],
            k,
            x,
        ))
}

// ---------------------------------------------------------------- The checks
/// `window_wf`, decided.
fn check_window(i: &InputData) -> (r: bool)
    ensures
        r == window_wf(i.den().window),
{
    match i.pick {
        PickData::Each => true,
        PickData::Group => i.lo == 0,
        PickData::Ends(k) => k >= 1,
    }
}

fn check_node(g: &GraphData, b: usize, steps: &mut u64) -> (r: Result<(), GraphRefusal>)
    requires
        b < g.nodes@.len(),
    ensures
        r is Ok ==> node_ok(*g, b as int),
{
    let n = &g.nodes[b];
    let at = Some(NodeIx(b as u64));
    count(steps, 1);
    if n.op >= g.kinds.len() as u64 {
        return Err(refuse_node("operation without a kind", at, n.op));
    }
    let leaf = matches!(g.kinds[n.op as usize], OpKindData::ClientInput | OpKindData::Weight);
    if leaf && !n.inputs.is_empty() {
        return Err(refuse_node("client input or weight with inputs", at, n.inputs.len() as u64));
    }
    let mut i: usize = 0;
    while i < n.inputs.len()
        invariant
            i <= n.inputs@.len(),
            *n == g.nodes@[b as int],
            forall|i2: int|
                0 <= i2 < i ==> (#[trigger] n.inputs@[i2]).source.sub == 0 && (
                n.inputs@[i2].source.base.0 as int) < g.nodes@.len() && window_wf(
                    n.inputs@[i2].den().window,
                ),
        decreases n.inputs@.len() - i,
    {
        count(steps, 1);
        let src = &n.inputs[i].source;
        if src.sub != 0 || src.base.0 >= g.nodes.len() as u64 {
            return Err(refuse_node("input is not a node of the model graph", at, i as u64));
        }
        if !check_window(&n.inputs[i]) {
            return Err(refuse_node(CAUSE_WINDOW, at, i as u64));
        }
        i += 1;
    }
    Ok(())
}

/// Marking member `k` extends the marks to the first `k + 1` members.
proof fn lemma_mark(g: GraphData, s: int, k: int, was: Seq<usize>, mark: Seq<usize>)
    requires
        0 <= s < usize::MAX,
        0 <= k < g.stages@[s].nodes@.len(),
        g.stages@[s].nodes@[k] < g.nodes@.len(),
        marks(g, s, k, was),
        mark == was.update(g.stages@[s].nodes@[k] as int, (s + 1) as usize),
    ensures
        marks(g, s, k + 1, mark),
{
    let st = g.stages@[s];
    assert forall|x: int| 0 <= x < mark.len() implies #[trigger] mark[x] <= s + 1 && (mark[x] == s
        + 1 <==> listed(st, k + 1, x)) by {
        assert(was[x] <= s + 1);
        if x == st.nodes@[k] {
            assert(st.nodes@[k] == x);
        } else if listed(st, k + 1, x) {
            let j = choose|j: int| 0 <= j < k + 1 && #[trigger] st.nodes@[j] == x;
            assert(j < k);
        } else if listed(st, k, x) {
            let j = choose|j: int| 0 <= j < k && #[trigger] st.nodes@[j] == x;
            assert(0 <= j < k + 1);
        }
    }
}

/// Marks stage `s`'s members.
fn mark_members(g: &GraphData, s: usize, mark: &mut Vec<usize>, steps: &mut u64) -> (r: Result<
    (),
    GraphRefusal,
>)
    requires
        s < g.stages@.len() && s < usize::MAX,
        marks(*g, s as int, 0, old(mark)@),
    ensures
        r is Ok ==> marks(*g, s as int, g.stages@[s as int].nodes@.len() as int, final(mark)@),
        r is Ok ==> forall|j: int|
            0 <= j < g.stages@[s as int].nodes@.len() ==> (
            #[trigger] g.stages@[s as int].nodes@[j] as int) < g.nodes@.len(),
{
    let st = &g.stages[s];
    let mut j: usize = 0;
    while j < st.nodes.len()
        invariant
            s < g.stages@.len() && s < usize::MAX,
            *st == g.stages@[s as int],
            j <= st.nodes@.len(),
            marks(*g, s as int, j as int, mark@),
            forall|j2: int| 0 <= j2 < j ==> (#[trigger] st.nodes@[j2] as int) < g.nodes@.len(),
        decreases st.nodes@.len() - j,
    {
        count(steps, 1);
        let v = st.nodes[j];
        if v >= g.nodes.len() as u64 {
            return Err(
                refuse_node("stage lists something that is not a node", Some(NodeIx(v)), s as u64),
            );
        }
        if mark[v as usize] == s + 1 {
            return Err(refuse_node("stage lists the node twice", Some(NodeIx(v)), s as u64));
        }
        let ghost was = mark@;
        mark.set(v as usize, s + 1);
        proof {
            lemma_mark(*g, s as int, j as int, was, mark@);
        }
        j += 1;
    }
    Ok(())
}

fn check_outputs(g: &GraphData, s: usize, mark: &[usize], steps: &mut u64) -> (r: Result<
    (),
    GraphRefusal,
>)
    requires
        s < g.stages@.len() && s < usize::MAX,
        marks(*g, s as int, g.stages@[s as int].nodes@.len() as int, mark@),
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < g.stages@[s as int].outputs@.len() ==> in_stage(
                g.stages@[s as int],
                #[trigger] g.stages@[s as int].outputs@[i] as int,
            ),
{
    let st = &g.stages[s];
    let mut i: usize = 0;
    while i < st.outputs.len()
        invariant
            s < g.stages@.len() && s < usize::MAX,
            *st == g.stages@[s as int],
            marks(*g, s as int, st.nodes@.len() as int, mark@),
            i <= st.outputs@.len(),
            forall|i2: int| 0 <= i2 < i ==> in_stage(*st, #[trigger] st.outputs@[i2] as int),
        decreases st.outputs@.len() - i,
    {
        count(steps, 1);
        let o = st.outputs[i];
        if o >= g.nodes.len() as u64 || mark[o as usize] != s + 1 {
            return Err(
                refuse_node("stage output is not one of its nodes", Some(NodeIx(o)), s as u64),
            );
        }
        assert(mark@[o as int] == s + 1);
        i += 1;
    }
    Ok(())
}

/// Stage `s`'s member `b` reads only members in the same step.
fn check_sources(g: &GraphData, s: usize, b: usize, mark: &[usize], steps: &mut u64) -> (r: Result<
    (),
    GraphRefusal,
>)
    requires
        s < g.stages@.len() && s < usize::MAX,
        b < g.nodes@.len(),
        node_ok(*g, b as int),
        marks(*g, s as int, g.stages@[s as int].nodes@.len() as int, mark@),
    ensures
        r is Ok ==> sources_in_stage(*g, s as int, b as int),
{
    let n = &g.nodes[b];
    let nodes = g.nodes.len();
    let mut i: usize = 0;
    while i < n.inputs.len()
        invariant
            s < g.stages@.len() && s < usize::MAX,
            b < g.nodes@.len(),
            nodes == g.nodes@.len(),
            *n == g.nodes@[b as int],
            node_ok(*g, b as int),
            marks(*g, s as int, g.stages@[s as int].nodes@.len() as int, mark@),
            i <= n.inputs@.len(),
            forall|i2: int|
                0 <= i2 < i && (#[trigger] n.inputs@[i2]).lo == 0 ==> in_stage(
                    g.stages@[s as int],
                    n.inputs@[i2].source.base.0 as int,
                ),
        decreases n.inputs@.len() - i,
    {
        count(steps, 1);
        let inp = &n.inputs[i];
        let src = inp.source.base.0;
        assert(n.inputs@[i as int].source.base.0 < g.nodes@.len());
        let outside = mark[src as usize] != s + 1;
        if inp.lo == 0 && outside {
            return Err(
                refuse_node(
                    "stage reads a node outside it in the same step",
                    Some(NodeIx(b as u64)),
                    s as u64,
                ),
            );
        }
        assert(mark@[src as int] <= s + 1);
        i += 1;
    }
    Ok(())
}

fn check_stage(g: &GraphData, s: usize, mark: &mut Vec<usize>, steps: &mut u64) -> (r: Result<
    (),
    GraphRefusal,
>)
    requires
        s < g.stages@.len() && s < usize::MAX,
        forall|b: int| 0 <= b < g.nodes@.len() ==> #[trigger] node_ok(*g, b),
        old(mark)@.len() == g.nodes@.len(),
        forall|x: int| 0 <= x < old(mark)@.len() ==> #[trigger] old(mark)@[x] <= s,
    ensures
        r is Ok ==> stage_ok(*g, s as int),
        r is Ok ==> final(mark)@.len() == g.nodes@.len() && forall|x: int|
            0 <= x < final(mark)@.len() ==> #[trigger] final(mark)@[x] <= s + 1,
{
    mark_members(g, s, mark, steps)?;
    check_outputs(g, s, mark.as_slice(), steps)?;
    let st = &g.stages[s];
    let nodes = g.nodes.len();
    let mut j: usize = 0;
    while j < st.nodes.len()
        invariant
            s < g.stages@.len() && s < usize::MAX,
            *st == g.stages@[s as int],
            nodes == g.nodes@.len(),
            forall|b: int| 0 <= b < g.nodes@.len() ==> #[trigger] node_ok(*g, b),
            marks(*g, s as int, st.nodes@.len() as int, mark@),
            forall|j2: int|
                0 <= j2 < st.nodes@.len() ==> (#[trigger] st.nodes@[j2] as int) < g.nodes@.len(),
            j <= st.nodes@.len(),
            forall|j2: int|
                0 <= j2 < j ==> sources_in_stage(*g, s as int, #[trigger] st.nodes@[j2] as int),
        decreases st.nodes@.len() - j,
    {
        count(steps, 1);
        assert(st.nodes@[j as int] < g.nodes@.len());
        check_sources(g, s, st.nodes[j] as usize, mark.as_slice(), steps)?;
        j += 1;
    }
    Ok(())
}

/// **The model graph is well formed** (module doc). `steps` grows by the work done, for the tests
/// of linear cost.
pub fn check_model_graph(g: &GraphData, steps: &mut u64) -> (r: Result<(), GraphRefusal>)
    ensures
        r is Ok ==> operator_graph_wf(g.den()),
{
    if g.padding.pad.is_some() || !g.padding.padded.is_empty() {
        return Err(GraphRefusal::Unsupported(FEATURE_PADDING));
    }
    let mut mark: Vec<usize> = Vec::new();
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            b <= g.nodes@.len(),
            forall|b2: int| 0 <= b2 < b ==> #[trigger] node_ok(*g, b2),
            mark@.len() == b,
            forall|x: int| 0 <= x < b ==> #[trigger] mark@[x] == 0,
        decreases g.nodes@.len() - b,
    {
        check_node(g, b, steps)?;
        mark.push(0);
        b += 1;
    }
    let mut s: usize = 0;
    while s < g.stages.len()
        invariant
            s <= g.stages@.len(),
            forall|b2: int| 0 <= b2 < g.nodes@.len() ==> #[trigger] node_ok(*g, b2),
            forall|s2: int| 0 <= s2 < s ==> #[trigger] stage_ok(*g, s2),
            mark@.len() == g.nodes@.len(),
            forall|x: int| 0 <= x < mark@.len() ==> #[trigger] mark@[x] <= s,
        decreases g.stages@.len() - s,
    {
        count(steps, 1);
        check_stage(g, s, &mut mark, steps)?;
        s += 1;
    }
    check_same_step(g, steps)?;
    proof {
        lemma_graph(*g);
    }
    Ok(())
}

// ---------------------------------------------------------------- The data's statements are the
// core's
proof fn lemma_nodes(g: GraphData)
    requires
        forall|b: int| 0 <= b < g.nodes@.len() ==> #[trigger] node_ok(g, b),
        forall|s: int| 0 <= s < g.stages@.len() ==> #[trigger] stage_ok(g, s),
    ensures
        operator_graph_nodes_ok(g.den()),
{
    reveal(operator_graph_nodes_ok);
    reveal(GraphData::den);
    let d = g.den();
    assert forall|n: GraphNodeId| #[trigger] d.nodes.contains_key(n) implies {
        &&& d.kinds.contains_key(d.nodes[n].op)
        &&& forall|i: int|
            0 <= i < d.nodes[n].inputs.len() ==> d.nodes.contains_key(
                #[trigger] d.nodes[n].inputs[i].source,
            )
        &&& forall|i: int|
            0 <= i < d.nodes[n].inputs.len() ==> window_wf(#[trigger] d.nodes[n].inputs[i].window)
        &&& (d.kinds[d.nodes[n].op] is ClientInput || d.kinds[d.nodes[n].op] is Weight)
            ==> d.nodes[n].inputs.len() == 0
    } by {
        let b = n.base as int;
        assert(node_ok(g, b));
        assert forall|i: int| 0 <= i < d.nodes[n].inputs.len() implies d.nodes.contains_key(
            #[trigger] d.nodes[n].inputs[i].source,
        ) by {
            assert(d.nodes[n].inputs[i] == g.nodes@[b].inputs@[i].den());
        }
        assert forall|i: int| 0 <= i < d.nodes[n].inputs.len() implies window_wf(
            #[trigger] d.nodes[n].inputs[i].window,
        ) by {
            assert(d.nodes[n].inputs[i] == g.nodes@[b].inputs@[i].den());
        }
    }
    assert forall|s: StageId, n: GraphNodeId|
        d.stages.contains_key(s) && #[trigger] d.stages[s].contains(n) implies d.nodes.contains_key(
        n,
    ) by {
        let st = g.stages@[s.0 as int];
        assert(stage_ok(g, s.0 as int));
        let j = choose|j: int|
            0 <= j < st.nodes@.len() && n == reference_node_id(#[trigger] st.nodes@[j]);
        assert(st.nodes@[j] < g.nodes@.len());
    }
    assert forall|s: StageId, i: int|
        d.outputs.contains_key(s) && 0 <= i < d.outputs[s].len() implies d.stages.contains_key(s)
        && d.stages[s].contains(#[trigger] d.outputs[s][i]) by {
        let st = g.stages@[s.0 as int];
        assert(stage_ok(g, s.0 as int));
        assert(d.outputs[s][i] == reference_node_id(st.outputs@[i]));
        lemma_member(g, s.0 as int, st.outputs@[i]);
    }
}

/// A node the data lists in stage `s` is in the core's stage.
proof fn lemma_member(g: GraphData, s: int, b: u64)
    requires
        0 <= s < g.stages@.len(),
        in_stage(g.stages@[s], b as int),
    ensures
        g.den().stages[StageId(s as nat)].contains(reference_node_id(b)),
{
    reveal(GraphData::den);
    let st = g.stages@[s];
    let j = choose|j: int| 0 <= j < st.nodes@.len() && #[trigger] st.nodes@[j] == b as int;
    assert(reference_node_id(st.nodes@[j]) == reference_node_id(b));
}

proof fn lemma_stages(g: GraphData)
    requires
        forall|b: int| 0 <= b < g.nodes@.len() ==> #[trigger] node_ok(g, b),
        forall|s: int| 0 <= s < g.stages@.len() ==> #[trigger] stage_ok(g, s),
    ensures
        stage_closed(g.den()),
{
    reveal(stage_closed);
    reveal(GraphData::den);
    let d = g.den();
    assert forall|s: StageId, n: GraphNodeId, i: int|
        d.stages.contains_key(s) && d.stages[s].contains(n) && d.nodes.contains_key(n) && 0 <= i
            < d.nodes[n].inputs.len() && d.nodes[n].inputs[i].window.lo
            == 0 implies d.stages[s].contains(d.nodes[n].inputs[i].source) by {
        let st = g.stages@[s.0 as int];
        assert(stage_ok(g, s.0 as int));
        let j = choose|j: int|
            0 <= j < st.nodes@.len() && n == reference_node_id(#[trigger] st.nodes@[j]);
        let b = st.nodes@[j] as int;
        assert(sources_in_stage(g, s.0 as int, b));
        assert(node_ok(g, b));
        let inp = g.nodes@[b].inputs@[i];
        assert(d.nodes[n].inputs[i] == inp.den());
        lemma_member(g, s.0 as int, inp.source.base.0);
    }
}

proof fn lemma_unpadded(g: GraphData)
    requires
        g.padding.pad is None,
        g.padding.padded@.len() == 0,
    ensures
        padding_ok(g.den()),
        g.den().padding.pad is None,
{
    reveal(padding_ok);
    reveal(pad_stage_ok);
    reveal(pad_input_ok);
    reveal(GraphData::den);
    let d = g.den();
    let s = g.padding.padded@.map_values(|p: (u64, PadEdgeData)| (EdgeId(p.0 as nat), p.1.den()));
    assert forall|e: EdgeId| !#[trigger] d.padding.padded.contains_key(e) by {
        assert(find(s, e, s.len()) is None);
    }
}

/// The checks together are the core's clause.
proof fn lemma_graph(g: GraphData)
    requires
        forall|b: int| 0 <= b < g.nodes@.len() ==> #[trigger] node_ok(g, b),
        forall|s: int| 0 <= s < g.stages@.len() ==> #[trigger] stage_ok(g, s),
        same_step_acyclic(g.den()),
        g.padding.pad is None,
        g.padding.padded@.len() == 0,
    ensures
        operator_graph_wf(g.den()),
{
    reveal(operator_graph_wf);
    reveal(operator_graph_shape_ok);
    lemma_nodes(g);
    lemma_stages(g);
    lemma_unpadded(g);
    assert forall|n: GraphNodeId| #[trigger] g.den().nodes.contains_key(n) implies n.sub == 0 by {
        reveal(GraphData::den);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    const LEAF: u64 = 0;
    const OP: u64 = 1;
    const INGRESS: u64 = 2;

    fn read(base: u64, lo: u64) -> InputData {
        InputData {
            source: NodeIdData {
                base: NodeIx(base),
                sub: 0,
            },
            edge: 0,
            lo,
            hi: Some(lo + 1),
            pick: PickData::Each,
        }
    }

    fn node(op: u64, inputs: Vec<InputData>) -> NodeData {
        NodeData { op, inputs }
    }

    fn graph(nodes: Vec<NodeData>, stages: Vec<StageData>) -> GraphData {
        let lens = vec![1; nodes.len()];
        let kinds = vec![
            OpKindData::Weight,
            OpKindData::Continuous,
            OpKindData::ClientInput,
        ];
        let hist = PaddingSpecData {
            pad: None,
            padded: vec![],
        };
        GraphData {
            nodes,
            kinds,
            laws: vec![],
            parts: vec![],
            stages,
            lens,
            padding: hist,
        }
    }

    /// A weight, two operations over it, and a second stage that holds the weight alone, with one
    /// change.
    fn check(change: fn(&mut GraphData)) -> Result<(), GraphRefusal> {
        let nodes = vec![
            node(LEAF, vec![]),
            node(OP, vec![read(0, 0)]),
            node(OP, vec![read(1, 0), read(0, 0)]),
        ];
        let stages = vec![
            StageData {
                nodes: vec![0, 1, 2],
                outputs: vec![2],
            },
            StageData {
                nodes: vec![0],
                outputs: vec![],
            },
        ];
        let mut g = graph(nodes, stages);
        change(&mut g);
        check_model_graph(&g, &mut 0)
    }

    fn refused(cause: &'static str, node: Option<u64>, value: u64, change: fn(&mut GraphData)) {
        assert_eq!(
            check(change),
            Err(refuse_node(cause, node.map(NodeIx), value))
        );
    }

    #[test]
    fn each_rule_refuses_by_name() {
        assert_eq!(check(|_| ()), Ok(()));
        refused("operation without a kind", Some(2), 3, |g| {
            g.nodes[2].op = 3
        });
        refused("input is not a node of the model graph", Some(2), 0, |g| {
            g.nodes[2].inputs[0].source.sub = 1
        });
        refused("input is not a node of the model graph", Some(2), 1, |g| {
            g.nodes[2].inputs[1].source.base = NodeIx(3)
        });
        refused("input is not a node of the model graph", Some(2), 1, |g| {
            g.nodes[2].inputs[1].source.base = NodeIx(u64::MAX)
        });
        refused("client input or weight with inputs", Some(1), 1, |g| {
            g.nodes[1].op = LEAF
        });
        refused("client input or weight with inputs", Some(1), 1, |g| {
            g.nodes[1].op = INGRESS
        });
        refused(
            "stage lists something that is not a node",
            Some(3),
            1,
            |g| g.stages[1].nodes[0] = 3,
        );
        refused("stage lists the node twice", Some(0), 1, |g| {
            g.stages[1].nodes.push(0)
        });
        refused("stage output is not one of its nodes", Some(3), 0, |g| {
            g.stages[0].outputs[0] = 3
        });
        refused("stage output is not one of its nodes", Some(2), 1, |g| {
            g.stages[1].outputs.push(2)
        });
        refused(
            "stage reads a node outside it in the same step",
            Some(2),
            1,
            |g| g.stages[1].nodes = vec![2],
        );
        refused("node depends on itself within one step", Some(1), 0, |g| {
            g.nodes[1].inputs[0] = read(1, 0)
        });
        refused("node depends on itself within one step", Some(2), 0, |g| {
            g.nodes[1].inputs[0] = read(2, 0)
        });
        assert_eq!(
            check(|g| g.padding.pad = Some(0)),
            Err(GraphRefusal::Unsupported(FEATURE_PADDING))
        );
        let edge = |g: &mut GraphData| {
            g.padding
                .padded
                .push((0, PadEdgeData { base: 0, steps: 1 }))
        };
        assert_eq!(check(edge), Err(GraphRefusal::Unsupported(FEATURE_PADDING)));
    }

    /// Input `i` of node 2 picks `pick` of the range from `lo` to `hi`.
    fn pick(g: &mut GraphData, i: usize, lo: u64, hi: Option<u64>, pick: PickData) {
        g.nodes[2].inputs[i] = InputData {
            lo,
            hi,
            pick,
            ..read(1, 0)
        };
    }

    /// A group is read from the reader's own step on, and a block has a step.
    #[test]
    fn a_window_that_is_not_well_formed_is_refused() {
        refused(CAUSE_WINDOW, Some(2), 0, |g| {
            pick(g, 0, 1, None, PickData::Group)
        });
        refused(CAUSE_WINDOW, Some(2), 1, |g| {
            pick(g, 1, 0, None, PickData::Ends(0))
        });
        assert_eq!(check(|g| pick(g, 0, 0, None, PickData::Group)), Ok(()));
        for size in [1, 4, 128] {
            let mut g = graph(
                vec![
                    node(LEAF, vec![]),
                    node(OP, vec![read(0, 0)]),
                    node(OP, vec![read(1, 0)]),
                ],
                vec![],
            );
            pick(&mut g, 0, 0, None, PickData::Ends(size));
            assert_eq!(check_model_graph(&g, &mut 0), Ok(()));
        }
    }

    /// Node 2 reads node 1 over its whole group, and node 1 reads node 2 one step back. Along the
    /// groups' edge that step can be of the same group, so the two wait for each other; along
    /// another edge, or with no group read, it is an earlier one. A read of the steps that end
    /// blocks is ranked as any other that holds the current step.
    #[test]
    fn a_circle_through_a_group_is_refused() {
        let cause = "node depends on itself within one step";
        refused(cause, Some(2), 0, |g| {
            pick(g, 0, 0, None, PickData::Group);
            g.nodes[1].inputs[0] = read(2, 1);
        });
        let apart = |g: &mut GraphData| {
            pick(g, 0, 0, None, PickData::Group);
            g.nodes[1].inputs[0] = InputData {
                edge: 7,
                ..read(2, 1)
            };
        };
        assert_eq!(check(apart), Ok(()));
        let blocks = |g: &mut GraphData| {
            pick(g, 0, 0, None, PickData::Ends(4));
            g.nodes[1].inputs[0] = read(2, 1);
        };
        assert_eq!(check(blocks), Ok(()));
        refused(cause, Some(2), 0, |g| {
            pick(g, 0, 0, None, PickData::Ends(4));
            g.nodes[1].inputs[0] = read(2, 0);
        });
    }

    /// Reading an earlier step makes no cycle and does not bring the source into the stage; two
    /// paths to one node are none.
    #[test]
    fn graphs_that_must_be_accepted() {
        assert_eq!(check(|g| g.nodes[1].inputs[0] = read(1, 1)), Ok(()));
        assert_eq!(check(|g| g.nodes[1].inputs[0] = read(2, 1)), Ok(()));
        assert_eq!(
            check(|g| g.nodes[2].inputs = vec![read(1, 0), read(1, 0), read(0, 0)]),
            Ok(())
        );
        let earlier = |g: &mut GraphData| {
            g.nodes[1].inputs[0] = read(0, 1);
            g.stages[1].nodes = vec![1];
        };
        assert_eq!(check(earlier), Ok(()));
        assert_eq!(check_model_graph(&graph(vec![], vec![]), &mut 0), Ok(()));
    }

    /// One chain, listed so that the search starts at its far end, and `n` nodes that read one
    /// weight three times.
    #[test]
    fn steps_are_linear_in_nodes_and_inputs() {
        let stage = |n: u64, output| {
            vec![StageData {
                nodes: (0..n).collect(),
                outputs: vec![output],
            }]
        };
        let chain = |n: u64| {
            let link = |b| {
                if b + 1 == n {
                    node(LEAF, vec![])
                } else {
                    node(OP, vec![read(b + 1, 0)])
                }
            };
            graph((0..n).map(link).collect(), stage(n, 0))
        };
        let shared = |n: u64| {
            let reader = |b| {
                if b == 0 {
                    node(LEAF, vec![])
                } else {
                    node(OP, (0..3).map(|_| read(0, 0)).collect())
                }
            };
            graph((0..n).map(reader).collect(), stage(n, n - 1))
        };
        let steps = |g: GraphData| {
            let mut steps = 0;
            assert_eq!(check_model_graph(&g, &mut steps), Ok(()));
            steps
        };
        for make in [&chain as &dyn Fn(u64) -> GraphData, &shared] {
            let s = [1_000, 10_000, 100_000].map(|n| steps(make(n)));
            println!("check_model_graph: {s:?} steps at 1,000, 10,000 and 100,000 nodes");
            assert_eq!((s[1] - s[0]) / 9_000, (s[2] - s[1]) / 90_000);
        }
    }
}
