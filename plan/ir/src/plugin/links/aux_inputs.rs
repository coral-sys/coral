//! The check of the kinds of auxiliary input that a request may have (`aux_input_kinds_ok`): each
//! has a stage, a leaf and an edge of its own, two kinds share nothing, and only on the rule's
//! input edge does a node read its whole group. One pass over the stages for each kind, and one
//! over the graph's inputs.
use super::*;
use coral_graph_ir::plugin::text::same_text;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    aux_input_kinds_ok, kinds_apart, takes_in, value_edge_ok, value_leaf_ok, value_stage_ok,
};

verus! {

/// The inputs of the `k`-th node that stage `st` lists look back over edge `e` alone.
spec fn listed_back_on(g: GraphData, e: EdgeId, st: StageId, k: int) -> bool {
    let n = listed(g, st)[k];
    n < g.nodes@.len() ==> forall|i: int|
        0 <= i < g.nodes@[n as int].inputs@.len() ==> (looks_back(
            (#[trigger] g.nodes@[n as int].inputs@[i]).den(),
        ) ==> g.nodes@[n as int].inputs@[i].den().window.edge == e)
}

/// A node of the stage and its input that looks back over edge `x`.
proof fn lemma_back_at(d: OperatorGraph, st: StageId, x: EdgeId) -> (r: (GraphNodeId, int))
    requires
        stage_looks_back(d, st, x),
    ensures
        d.stages.contains_key(st) && d.stages[st].contains(r.0) && d.nodes.contains_key(r.0) && 0
            <= r.1 < d.nodes[r.0].inputs.len(),
        looks_back(d.nodes[r.0].inputs[r.1]) && d.nodes[r.0].inputs[r.1].window.edge == x,
{
    choose|n: GraphNodeId, i: int|
        #![trigger d.nodes[n].inputs[i]]
        d.stages.contains_key(st) && d.stages[st].contains(n) && d.nodes.contains_key(n) && 0 <= i
            < d.nodes[n].inputs.len() && looks_back(d.nodes[n].inputs[i])
            && d.nodes[n].inputs[i].window.edge == x
}

/// The place at which stage `st` lists a node of it.
proof fn lemma_listed_at(g: GraphData, st: int, n: GraphNodeId) -> (j: int)
    requires
        0 <= st < g.stages@.len() && g.den().stages[StageId(st as nat)].contains(n),
    ensures
        0 <= j < g.stages@[st].nodes@.len() && n == reference_node_id(g.stages@[st].nodes@[j]),
{
    lemma_stage(g, StageId(st as nat), n);
    choose|j: int|
        0 <= j < g.stages@[st].nodes@.len() && n == reference_node_id(
            #[trigger] g.stages@[st].nodes@[j],
        )
}

/// A node and its input that reads a whole group on edge `x`.
proof fn lemma_group_at(d: OperatorGraph, x: EdgeId) -> (r: (GraphNodeId, int))
    requires
        reads_group(d, x),
    ensures
        d.nodes.contains_key(r.0) && 0 <= r.1 < d.nodes[r.0].inputs.len(),
        d.nodes[r.0].inputs[r.1].window.pick is Group && d.nodes[r.0].inputs[r.1].window.edge == x,
{
    reveal(reads_group);
    choose|m: GraphNodeId, i: int|
        #![trigger d.nodes[m].inputs[i]]
        d.nodes.contains_key(m) && 0 <= i < d.nodes[m].inputs.len()
            && d.nodes[m].inputs[i].window.pick is Group && d.nodes[m].inputs[i].window.edge == x
}

/// Each node that stage `st` lists looks back over edge `e` alone, decided.
fn looks_back_on(g: &GraphData, e: u64, st: usize) -> (r: bool)
    requires
        st < g.stages@.len(),
    ensures
        r ==> forall|x: EdgeId| #[trigger]
            stage_looks_back(g.den(), StageId(st as nat), x) ==> x == EdgeId(e as nat),
{
    let ghost sid = StageId(st as nat);
    let v = &g.stages[st].nodes;
    let mut k: usize = 0;
    while k < v.len()
        invariant
            k <= v@.len(),
            v@ == listed(*g, sid),
            forall|j: int| 0 <= j < k ==> #[trigger] listed_back_on(*g, EdgeId(e as nat), sid, j),
        decreases v.len() - k,
    {
        if v[k] < g.nodes.len() as u64 {
            let ins = &g.nodes[v[k] as usize].inputs;
            let mut i: usize = 0;
            while i < ins.len()
                invariant
                    i <= ins@.len(),
                    forall|j: int|
                        0 <= j < i ==> (looks_back((#[trigger] ins@[j]).den())
                            ==> ins@[j].den().window.edge == EdgeId(e as nat)),
                decreases ins.len() - i,
            {
                if input_looks_back(&ins[i]) && ins[i].edge != e {
                    return false;
                }
                i += 1;
            }
        }
        assert(listed_back_on(*g, EdgeId(e as nat), sid, k as int));
        k += 1;
    }
    proof {
        let d = g.den();
        assert forall|x: EdgeId| #[trigger] stage_looks_back(d, sid, x) implies x == EdgeId(
            e as nat,
        ) by {
            let (n, i) = lemma_back_at(d, sid, x);
            lemma_node(*g, n);
            let j = lemma_listed_at(*g, st as int, n);
            assert(listed(*g, sid)[j] == g.stages@[st as int].nodes@[j]);
            assert(listed_back_on(*g, EdgeId(e as nat), sid, j));
        }
    }
    true
}

/// `value_stage_ok`, decided.
fn check_value_stage(g: &GraphData, l: &Links, b: &AuxInputKindData) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> value_stage_ok(g.den(), l@, b@) && b.stage < g.stages@.len(),
{
    if b.stage >= g.stages.len() as u64 {
        return Err("the stage of an auxiliary input of a request is not in the graph");
    }
    if b.stage == l.load_stage || b.stage == l.input_stage || b.stage == l.first_stage || b.stage
        == l.stage {
        return Err("an auxiliary input of a request has a stage of the rule's other steps");
    }
    let st = b.stage as usize;
    if !g.stages[st].outputs.is_empty() {
        return Err("the stage of an auxiliary input of a request emits a value");
    }
    proof {
        lemma_silent_stage_at(*g, StageId(st as nat));
        lemma_stage(*g, StageId(st as nat), reference_node_id(b.leaf.0));
    }
    if !looks_back_on(g, l.load_edge, st) {
        return Err(
            "the stage of an auxiliary input of a request looks back at another step than the load step",
        );
    }
    Ok(())
}

/// The nodes that stage `st` lists hold no leaf from outside but node `leaf`.
fn one_leaf(g: &GraphData, st: usize, leaf: u64) -> (r: bool)
    requires
        st < g.stages@.len(),
    ensures
        r ==> forall|n: GraphNodeId| #[trigger]
            takes_in(g.den(), n) && g.den().stages[StageId(st as nat)].contains(n) ==> n
                == reference_node_id(leaf),
{
    let ghost sid = StageId(st as nat);
    let v = &g.stages[st].nodes;
    let mut k: usize = 0;
    while k < v.len()
        invariant
            k <= v@.len(),
            v@ == listed(*g, sid),
            forall|j: int|
                0 <= j < k ==> (is_client_leaf(g.den(), reference_node_id(#[trigger] v@[j]))
                    ==> v@[j] == leaf),
        decreases v.len() - k,
    {
        if v[k] != leaf && is_client_leaf_exec(g, v[k]) {
            return false;
        }
        k += 1;
    }
    proof {
        assert forall|n: GraphNodeId| #[trigger]
            takes_in(g.den(), n) && g.den().stages[sid].contains(n) implies n == reference_node_id(
            leaf,
        ) by {
            let j = lemma_listed_at(*g, st as int, n);
            assert(is_client_leaf(g.den(), reference_node_id(v@[j])));
        }
    }
    true
}

/// Node `n` stands at no stage but `at`.
fn at_one_stage(g: &GraphData, n: NodeIx, at: u64) -> (r: bool)
    ensures
        r ==> forall|st: StageId|
            g.den().stages.contains_key(st) && #[trigger] g.den().stages[st].contains(
                reference_node_id(n.0),
            ) ==> st == StageId(at as nat),
{
    let mut k: usize = 0;
    while k < g.stages.len()
        invariant
            k <= g.stages@.len(),
            forall|j: int|
                0 <= j < k ==> (#[trigger] g.den().stages[StageId(j as nat)].contains(
                    reference_node_id(n.0),
                ) ==> j == at),
        decreases g.stages.len() - k,
    {
        if k as u64 != at && in_stage(g, k, n) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(GraphData::den);
        assert forall|st: StageId|
            g.den().stages.contains_key(st) && #[trigger] g.den().stages[st].contains(
                reference_node_id(n.0),
            ) implies st == StageId(at as nat) by {
            let j = st.0 as int;
            assert(StageId(j as nat) == st && 0 <= j < g.stages@.len());
            assert(g.den().stages[StageId(j as nat)].contains(reference_node_id(n.0)));
        }
    }
    true
}

/// `value_leaf_ok`, decided.
fn check_value_leaf(g: &GraphData, l: &Links, b: &AuxInputKindData) -> (r: Result<(), &'static str>)
    requires
        b.stage < g.stages@.len(),
    ensures
        r is Ok ==> value_leaf_ok(g.den(), l@, b@),
{
    let count = g.stages.len();
    assert(b.stage < count);
    let st = b.stage as usize;
    if !is_client_leaf_exec(g, b.leaf.0) || !in_stage(g, st, b.leaf) {
        return Err("the leaf of an auxiliary input of a request is no input leaf of its stage");
    }
    if !one_leaf(g, st, b.leaf.0) {
        return Err("the stage of an auxiliary input of a request takes in another leaf");
    }
    if !at_one_stage(g, b.leaf, b.stage) {
        return Err("the leaf of an auxiliary input of a request stands at another stage");
    }
    if b.leaf.0 == l.input_node.0 || names_leaf(l, b.leaf.0) {
        return Err("the rule gives the leaf of an auxiliary input of a request another value");
    }
    proof {
        let (d, v) = (g.den(), b@);
        assert(v.leaf == reference_node_id(b.leaf.0) && v.stage == StageId(st as nat));
        assert(v.leaf.base == b.leaf.0 && l@.input_node.base == l.input_node.0);
        assert(is_client_leaf(d, v.leaf) && takes_in(d, v.leaf) && d.stages[v.stage].contains(
            v.leaf,
        ));
        assert(forall|n: GraphNodeId| #[trigger]
            takes_in(d, n) && d.stages[v.stage].contains(n) ==> n == v.leaf);
        assert(v.leaf != l@.input_node && !l@.names(v.leaf));
    }
    Ok(())
}

/// `value_edge_ok`, decided.
fn check_value_edge(g: &GraphData, l: &Links, b: &AuxInputKindData) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> value_edge_ok(g.den(), l@, b@),
{
    let e = b.edge;
    if !keeps(l, e) {
        return Err("a step does not keep the edge to an auxiliary input of its request");
    }
    let fed = match l.feed {
        Some(f) => f.edge == e,
        None => false,
    };
    if fed || e == l.across || e == l.within || e == l.input_edge || e == l.load_edge || !unpadded(
        g,
        e,
    ) {
        return Err("the edge to an auxiliary input of a request has another use");
    }
    Ok(())
}

/// The graph pads no edge `e`.
fn unpadded(g: &GraphData, e: u64) -> (r: bool)
    ensures
        r ==> !g.den().padding.padded.contains_key(EdgeId(e as nat)),
{
    let v = &g.padding.padded;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            v@ == g.padding.padded@,
            forall|k: int| 0 <= k < i ==> (#[trigger] v@[k]).0 != e,
        decreases v.len() - i,
    {
        if v[i].0 == e {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(GraphData::den);
        let s = v@.map_values(|p: (u64, PadEdgeData)| (EdgeId(p.0 as nat), p.1.den()));
        assert(g.den().padding.padded == imap_of(s));
        if g.den().padding.padded.contains_key(EdgeId(e as nat)) {
            let k = lemma_find_at(s, EdgeId(e as nat));
            assert(v@[k].0 != e);
        }
    }
    true
}

/// A key of the map of a list is the key of an entry.
proof fn lemma_find_at<V>(s: Seq<(EdgeId, V)>, k: EdgeId) -> (i: int)
    requires
        imap_of(s).contains_key(k),
    ensures
        0 <= i < s.len() && s[i].0 == k,
{
    lemma_find(s, k, s.len());
    let v = find(s, k, s.len())->Some_0;
    choose|i: int| 0 <= i < s.len() && #[trigger] s[i] == (k, v)
}

/// `kinds_apart`, decided.
fn check_kinds_apart(a: &AuxInputKindData, b: &AuxInputKindData) -> (r: bool)
    ensures
        r ==> kinds_apart(a@, b@) && kinds_apart(b@, a@),
{
    let words = match (&a.places, &b.places) {
        (Some(x), Some(y)) => (x.first <= y.first && x.rows <= y.first - x.first) || (y.first
            <= x.first && y.rows <= x.first - y.first),
        _ => true,
    };
    words && a.edge != b.edge && a.stage != b.stage && !same_text(a.name.as_str(), b.name.as_str())
}

/// Every input that reads the reader's whole group reads it on edge `e`.
fn groups_on(g: &GraphData, e: u64) -> (r: bool)
    ensures
        r ==> forall|x: EdgeId| #[trigger] reads_group(g.den(), x) ==> x == EdgeId(e as nat),
{
    let mut n: usize = 0;
    while n < g.nodes.len()
        invariant
            n <= g.nodes@.len(),
            forall|k: int, i: int|
                #![trigger g.nodes@[k].inputs@[i]]
                0 <= k < n && 0 <= i < g.nodes@[k].inputs@.len()
                    && g.nodes@[k].inputs@[i].pick is Group ==> g.nodes@[k].inputs@[i].edge == e,
        decreases g.nodes.len() - n,
    {
        let ins = &g.nodes[n].inputs;
        let mut i: usize = 0;
        while i < ins.len()
            invariant
                i <= ins@.len(),
                forall|j: int|
                    0 <= j < i ==> ((#[trigger] ins@[j]).pick is Group ==> ins@[j].edge == e),
            decreases ins.len() - i,
        {
            if matches!(ins[i].pick, PickData::Group) && ins[i].edge != e {
                return false;
            }
            i += 1;
        }
        n += 1;
    }
    proof {
        let d = g.den();
        assert forall|x: EdgeId| #[trigger] reads_group(d, x) implies x == EdgeId(e as nat) by {
            let (m, i) = lemma_group_at(d, x);
            lemma_node(*g, m);
            assert(d.nodes[m].inputs[i] == g.nodes@[m.base as int].inputs@[i].den());
        }
    }
    true
}

/// `aux_input_kinds_ok`, decided.
pub(super) fn check_aux_input_kinds(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    requires
        g.den().stages.contains_key(l@.load_stage),
    ensures
        r is Ok ==> aux_input_kinds_ok(g.den(), l@),
{
    let v = &l.aux_input_kinds;
    let mut k: usize = 0;
    while k < v.len()
        invariant
            k <= v@.len(),
            v@ == l.aux_input_kinds@,
            forall|j: int|
                0 <= j < k ==> value_stage_ok(g.den(), l@, #[trigger] v@[j]@) && value_leaf_ok(
                    g.den(),
                    l@,
                    v@[j]@,
                ) && value_edge_ok(g.den(), l@, v@[j]@) && (v@[j]@.places matches Some(p)
                    ==> p.tokens > 0),
            forall|j: int, j2: int|
                0 <= j < j2 < k ==> kinds_apart(#[trigger] v@[j]@, #[trigger] v@[j2]@),
        decreases v.len() - k,
    {
        let b = &v[k];
        check_value_stage(g, l, b)?;
        check_value_leaf(g, l, b)?;
        check_value_edge(g, l, b)?;
        if let Some(p) = &b.places {
            if p.rows == 0 {
                return Err("an auxiliary input of a request has places and no row");
            }
        }
        let mut j: usize = 0;
        while j < k
            invariant
                j <= k < v@.len(),
                *b == v@[k as int],
                forall|x: int| 0 <= x < j ==> kinds_apart(#[trigger] v@[x]@, b@),
            decreases k - j,
        {
            if !check_kinds_apart(&v[j], b) {
                return Err(
                    "two kinds of auxiliary input of a request share a name, an edge, a stage or a word",
                );
            }
            j += 1;
        }
        k += 1;
    }
    if !groups_on(g, l.input_edge) {
        return Err("a node reads its whole group on another edge than the rule's input edge");
    }
    proof {
        reveal(aux_input_kinds_ok);
        assert forall|j: int|
            0 <= j < l@.aux_input_kinds.len() implies #[trigger] l@.aux_input_kinds[j]
            == v@[j]@ by {}
    }
    Ok(())
}

} // verus!
