//! The check of what a step that takes in a row looks back at (`input_token_look_back_confined`):
//! one pass over the inputs of the nodes of its stages. And that the rule's output is a result
//! (`output_computed`), and that a fed rule keeps the edges of kinds of value alone
//! (`keeps_values`).
use super::*;

verus! {

/// The graph pads edge `e`.
fn is_padded(g: &GraphData, e: u64) -> (r: bool)
    ensures
        r ==> g.den().padding.padded.contains_key(EdgeId(e as nat)),
{
    let v = &g.padding.padded;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            v@ == g.padding.padded@,
        decreases v.len() - i,
    {
        if v[i].0 == e {
            proof {
                reveal(GraphData::den);
                let s = v@.map_values(|p: (u64, PadEdgeData)| (EdgeId(p.0 as nat), p.1.den()));
                assert(g.den().padding.padded == imap_of(s));
                lemma_find(s, EdgeId(e as nat), s.len());
                assert(s[i as int].0 == EdgeId(e as nat));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Edge `e` is that of a kind of value, decided.
fn is_value_edge(l: &Links, e: u64) -> (r: bool)
    ensures
        r ==> aux_input_edge(l@, EdgeId(e as nat)),
{
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
        decreases l.aux_input_kinds.len() - k,
    {
        if l.aux_input_kinds[k].edge == e {
            assert(l@.aux_input_kinds[k as int] == l.aux_input_kinds@[k as int]@);
            return true;
        }
        k += 1;
    }
    false
}

/// Input `x` of a step that takes in a row, if it looks back, does so along an edge that such a
/// step may (`input_token_edge`).
fn check_row_input(g: &GraphData, l: &Links, x: &InputData) -> (r: bool)
    ensures
        r ==> (looks_back(x.den()) ==> input_token_edge(g.den(), l@, x.den().window.edge)),
{
    if !input_looks_back(x) || x.edge == l.input_edge || x.edge == l.load_edge {
        return true;
    }
    if let Some(f) = l.feed {
        if x.edge == f.edge {
            return true;
        }
    }
    is_padded(g, x.edge) || is_value_edge(l, x.edge)
}

/// The inputs of the `k`-th node that stage `st` lists are so.
spec fn listed_rows_ok(g: GraphData, l: LinksV, st: StageId, k: int) -> bool {
    let n = listed(g, st)[k];
    n < g.nodes@.len() ==> forall|i: int|
        0 <= i < g.nodes@[n as int].inputs@.len() ==> (looks_back(
            (#[trigger] g.nodes@[n as int].inputs@[i]).den(),
        ) ==> input_token_edge(g.den(), l, g.nodes@[n as int].inputs@[i].den().window.edge))
}

/// `listed_rows_ok` of every node that stage `st` lists, decided.
fn check_stage_rows(g: &GraphData, l: &Links, st: usize) -> (r: Result<(), &'static str>)
    requires
        st < g.stages@.len(),
    ensures
        r is Ok ==> forall|k: int|
            0 <= k < listed(*g, StageId(st as nat)).len() ==> #[trigger] listed_rows_ok(
                *g,
                l@,
                StageId(st as nat),
                k,
            ),
{
    let ghost sid = StageId(st as nat);
    let v = &g.stages[st].nodes;
    let mut k: usize = 0;
    while k < v.len()
        invariant
            k <= v@.len(),
            v@ == listed(*g, sid),
            forall|j: int| 0 <= j < k ==> #[trigger] listed_rows_ok(*g, l@, sid, j),
        decreases v.len() - k,
    {
        if v[k] < g.nodes.len() as u64 {
            let ins = &g.nodes[v[k] as usize].inputs;
            let mut i: usize = 0;
            while i < ins.len()
                invariant
                    i <= ins@.len(),
                    forall|j: int|
                        0 <= j < i ==> (looks_back((#[trigger] ins@[j]).den()) ==> input_token_edge(
                            g.den(),
                            l@,
                            ins@[j].den().window.edge,
                        )),
                decreases ins.len() - i,
            {
                if !check_row_input(g, l, &ins[i]) {
                    return Err(
                        "a step that takes in a row looks back over an edge other than the rule's input edge, its load edge, its feed edge and those of its kinds of value",
                    );
                }
                i += 1;
            }
        }
        assert(listed_rows_ok(*g, l@, sid, k as int));
        k += 1;
    }
    Ok(())
}

/// A stage whose listed nodes are so looks back over such edges alone.
proof fn lemma_stage_rows(g: GraphData, l: LinksV, st: StageId, e: EdgeId)
    requires
        st.0 < g.stages@.len(),
        forall|k: int| 0 <= k < listed(g, st).len() ==> #[trigger] listed_rows_ok(g, l, st, k),
        stage_looks_back(g.den(), st, e),
    ensures
        input_token_edge(g.den(), l, e),
{
    let d = g.den();
    let (n, i) = choose|n: GraphNodeId, i: int|
        #![trigger d.nodes[n].inputs[i]]
        d.stages.contains_key(st) && d.stages[st].contains(n) && d.nodes.contains_key(n) && 0 <= i
            < d.nodes[n].inputs.len() && looks_back(d.nodes[n].inputs[i])
            && d.nodes[n].inputs[i].window.edge == e;
    lemma_stage(g, st, n);
    lemma_node(g, n);
    let k = choose|k: int|
        0 <= k < g.stages@[st.0 as int].nodes@.len() && n == reference_node_id(
            #[trigger] g.stages@[st.0 as int].nodes@[k],
        );
    assert(listed(g, st)[k] == g.stages@[st.0 as int].nodes@[k]);
    assert(listed_rows_ok(g, l, st, k));
}

/// `input_token_look_back_confined`, decided.
pub(super) fn check_input_token_look_back(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    requires
        l.input_stage < g.stages@.len() && l.first_stage < g.stages@.len() && l.stage
            < g.stages@.len(),
    ensures
        r is Ok ==> input_token_look_back_confined(g.den(), l@),
{
    let count = g.stages.len();
    assert(l.input_stage < count && l.first_stage < count && l.stage < count);
    check_stage_rows(g, l, l.input_stage as usize)?;
    if l.input_first {
        check_stage_rows(g, l, l.first_stage as usize)?;
    }
    if l.fed {
        check_stage_rows(g, l, l.stage as usize)?;
    }
    proof {
        reveal(input_token_look_back_confined);
        assert forall|st: StageId, e: EdgeId|
            (st == l@.input_stage || l@.input_first && st == l@.first_stage || l@.fed && st
                == l@.stage) && #[trigger] stage_looks_back(
                g.den(),
                st,
                e,
            ) implies input_token_edge(g.den(), l@, e) by {
            lemma_stage_rows(*g, l@, st, e);
        }
    }
    Ok(())
}

/// Of a rule that is fed its words, `keeps_values`, decided.
pub(super) fn check_keeps_values(l: &Links) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> (l@.fed ==> keeps_values(l@)),
{
    let mut k: usize = 0;
    while l.fed && k < l.kept.len()
        invariant
            k <= l.kept@.len(),
            forall|j: int| 0 <= j < k ==> aux_input_edge(l@, #[trigger] l@.kept[j]),
        ensures
            l.fed ==> k == l.kept@.len(),
        decreases l.kept.len() - k,
    {
        if !is_value_edge(l, l.kept[k]) {
            return Err(
                "a rule that is fed its words keeps an edge that is not the edge of a kind of value",
            );
        }
        assert(l@.kept[k as int] == EdgeId(l.kept@[k as int] as nat));
        k += 1;
    }
    proof {
        reveal(keeps_values);
    }
    Ok(())
}

/// `output_computed`, decided.
pub(super) fn check_output(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> output_computed(g.den(), l@),
{
    proof {
        reveal(GraphData::den);
    }
    let n = l.output.0;
    if n < g.nodes.len() as u64 {
        let op = g.nodes[n as usize].op;
        if op < g.kinds.len() as u64
            && !matches!(g.kinds[op as usize], OpKindData::ClientInput | OpKindData::Weight) {
            return Ok(());
        }
    }
    Err("the rule's output is a leaf of the graph and no result of an operator")
}

} // verus!
