//! The check of a rule's feed edge (`device_feed_ok`): one pass over the inputs of the graph's
//! nodes.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LinksV, reads_feed};

verus! {

/// A node's inputs in the core's terms.
spec fn dens(v: Seq<InputData>) -> Seq<Input> {
    v.map_values(|i: InputData| i.den())
}

/// Input `x` looks back over the feed edge.
fn looks_over_feed(x: &InputData, l: &Links) -> (r: bool)
    ensures
        r == (looks_back(x.den()) && (l@.feed matches Some(f) && x.den().window.edge == f.edge)),
{
    match l.feed {
        Some(f) => x.edge == f.edge && input_looks_back(x),
        None => false,
    }
}

/// `joins_words` and `feed_alone`, decided. `Ok(b)`: they hold, and `b` says whether the node reads
/// the output over the feed edge.
fn check_node_words(v: &[InputData], l: &Links) -> (r: Result<bool, &'static str>)
    ensures
        r matches Ok(b) ==> joins_words(dens(v@), l@) && feed_alone(dens(v@), l@) && b == feeds(
            dens(v@),
            l@,
        ),
{
    let mut leaf = false;
    let mut feed = false;
    let mut stray = false;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            feed == exists|k: int| 0 <= k < i && reads_feed(#[trigger] dens(v@)[k], l@),
            leaf ==> exists|k: int| 0 <= k < i && reads_leaf(#[trigger] dens(v@)[k], l@),
            !stray ==> forall|k: int|
                0 <= k < i && (#[trigger] dens(v@)[k]).source == l@.input_node ==> reads_leaf(
                    dens(v@)[k],
                    l@,
                ) && leaf,
            l@.feed matches Some(f) ==> forall|k: int|
                0 <= k < i && looks_back(#[trigger] dens(v@)[k]) && dens(v@)[k].window.edge
                    == f.edge ==> reads_feed(dens(v@)[k], l@),
        decreases v.len() - i,
    {
        let x = &v[i];
        assert(dens(v@)[i as int] == x.den());
        if input_reads_feed(x, l) {
            feed = true;
        } else if looks_over_feed(x, l) {
            return Err("a node reads something other than the output over the feed edge");
        }
        if x.source.base.0 == l.input_node.0 && x.source.sub == 0 {
            if x.lo == 0 && !input_looks_back(x) {
                leaf = true;
            } else {
                stray = true;
            }
        }
        i += 1;
    }
    proof {
        reveal(feeds);
        reveal(joins_words);
        reveal(feed_alone);
    }
    if stray || leaf != feed {
        Err(
            "a node reads the input leaf and not the output over the feed edge, or the other way round",
        )
    } else {
        Ok(feed)
    }
}

/// Node `n` takes in a step's word from the leaf and over the feed edge both, or from neither, and
/// if it does it is node `by`.
#[verifier::opaque]
spec fn words_by(g: OperatorGraph, l: LinksV, n: GraphNodeId, by: GraphNodeId) -> bool {
    let ins = g.nodes[n].inputs;
    joins_words(ins, l) && feed_alone(ins, l) && (feeds(ins, l) ==> n == by)
}

/// `words_by` of every node, decided.
fn check_nodes(g: &GraphData, l: &Links, by: u64) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> forall|n: GraphNodeId| #[trigger]
            g.den().nodes.contains_key(n) ==> words_by(g.den(), l@, n, reference_node_id(by)),
{
    let mut n: usize = 0;
    while n < g.nodes.len()
        invariant
            n <= g.nodes@.len(),
            forall|k: int|
                0 <= k < n ==> words_by(
                    g.den(),
                    l@,
                    #[trigger] reference_node_id(k as u64),
                    reference_node_id(by),
                ),
        decreases g.nodes.len() - n,
    {
        let fed = check_node_words(g.nodes[n].inputs.as_slice(), l)?;
        if fed && n as u64 != by {
            return Err("a node other than the joining one reads the output over the feed edge");
        }
        proof {
            let id = reference_node_id(n as u64);
            lemma_node(*g, id);
            assert(g.den().nodes[id].inputs =~= dens(g.nodes@[n as int].inputs@));
            reveal(words_by);
        }
        n += 1;
    }
    proof {
        assert forall|m: GraphNodeId| #[trigger] g.den().nodes.contains_key(m) implies words_by(
            g.den(),
            l@,
            m,
            reference_node_id(by),
        ) by {
            lemma_node(*g, m);
            assert(m == reference_node_id(m.base as u64));
        }
    }
    Ok(())
}

/// `feed_edge_apart`, decided.
fn check_feed_edge(l: &Links, e: u64) -> (r: bool)
    ensures
        r ==> feed_edge_apart(l@, EdgeId(e as nat)),
{
    e != l.across && e != l.within && e != l.input_edge && e != l.load_edge && !keeps(l, e)
}

/// `joins_in_order` of node `n`, decided.
fn check_join(g: &GraphData, l: &Links, n: u64) -> (r: bool)
    ensures
        r ==> g.den().nodes.contains_key(reference_node_id(n)) && joins_in_order(
            g.den().nodes[reference_node_id(n)].inputs,
            l@,
        ),
{
    if n >= g.nodes.len() as u64 {
        return false;
    }
    let v = &g.nodes[n as usize].inputs;
    if v.len() != 2 || v[0].source.base.0 != l.input_node.0 || v[0].source.sub != 0 || v[0].lo != 0
        || input_looks_back(&v[0]) {
        return false;
    }
    proof {
        lemma_node(*g, reference_node_id(n));
        assert(g.den().nodes[reference_node_id(n)].inputs =~= dens(v@));
        assert(dens(v@)[0] == v@[0].den() && dens(v@)[1] == v@[1].den());
    }
    input_reads_feed(&v[1], l)
}

/// Stage `st` does not emit node `n`.
fn not_emitted(g: &GraphData, st: usize, n: u64) -> (r: bool)
    requires
        st < g.stages@.len(),
    ensures
        r ==> !g.stages@[st as int].outputs@.contains(n),
{
    let v = &g.stages[st].outputs;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            v@ == g.stages@[st as int].outputs@,
            forall|k: int| 0 <= k < i ==> #[trigger] v@[k] != n,
        decreases v.len() - i,
    {
        if v[i] == n {
            return false;
        }
        i += 1;
    }
    true
}

/// `leaf_takes_output`, decided.
fn check_leaf(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> leaf_takes_output(g.den(), l@),
{
    let (leaf, out) = (l.input_node.0, l.output.0);
    if leaf >= g.lens.len() as u64 || out >= g.lens.len() as u64 || g.lens[leaf as usize]
        != g.lens[out as usize] {
        return Err("the input leaf and the output that the feed edge reads have two lengths");
    }
    let mut st: usize = 0;
    while st < g.stages.len()
        invariant
            st <= g.stages@.len(),
            leaf == l.input_node.0,
            forall|k: int| 0 <= k < st ==> !(#[trigger] g.stages@[k]).outputs@.contains(leaf),
        decreases g.stages.len() - st,
    {
        if !not_emitted(g, st, leaf) {
            return Err("a stage emits the input leaf of a rule with a feed edge");
        }
        st += 1;
    }
    proof {
        reveal(leaf_takes_output);
        reveal(GraphData::den);
        assert forall|s: StageId, i: int|
            g.den().outputs.contains_key(s) && 0 <= i
                < g.den().outputs[s].len() implies #[trigger] g.den().outputs[s][i]
            != l@.input_node by {
            let v = g.stages@[s.0 as int].outputs@;
            assert(g.den().outputs[s][i] == reference_node_id(v[i]));
            assert(v.contains(v[i]));
        }
    }
    Ok(())
}

/// An edge that no entry of the padded list names is not padded in the graph.
proof fn lemma_unpadded(g: GraphData, e: u64)
    requires
        forall|k: int|
            0 <= k < g.padding.padded@.len() ==> (#[trigger] g.padding.padded@[k]).0 != e,
    ensures
        !g.den().padding.padded.contains_key(EdgeId(e as nat)),
{
    reveal(GraphData::den);
    let v = g.padding.padded@;
    let s = v.map_values(|p: (u64, PadEdgeData)| (EdgeId(p.0 as nat), p.1.den()));
    assert(g.den().padding.padded == imap_of(s));
    lemma_find(s, EdgeId(e as nat), s.len());
    if find(s, EdgeId(e as nat), s.len()) is Some {
        let k = choose|k: int|
            0 <= k < s.len() && #[trigger] s[k] == (
                EdgeId(e as nat),
                find(s, EdgeId(e as nat), s.len())->0,
            );
        assert(v[k].0 == e);
    }
}

/// The graph does not pad edge `e`.
fn not_padded(g: &GraphData, e: u64) -> (r: bool)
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
        lemma_unpadded(*g, e);
    }
    true
}

/// `device_feed_ok`, decided.
pub(super) fn check_device_feed(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    requires
        l.input_stage < g.stages@.len() && l.first_stage < g.stages@.len() && l.stage
            < g.stages@.len(),
    ensures
        r is Ok ==> device_feed_ok(g.den(), l@),
{
    proof {
        reveal(device_feed_ok);
    }
    let f = match l.feed {
        Some(f) => f,
        None => return Ok(()),
    };
    if !l.fed || !l.input_first {
        return Err(
            "a rule with a feed edge has a step that does not take its word in at the input leaf",
        );
    }
    if f.from.0 != l.output.0 {
        return Err("the feed edge reads another node than the rule's output");
    }
    if f.from.0 == l.input_node.0 || f.from.0 == f.join.0 || f.join.0 == l.input_node.0 {
        return Err("the input leaf, the output and the joining node are not three nodes");
    }
    if !check_feed_edge(l, f.edge) {
        return Err("the feed edge is one of the rule's other edges");
    }
    if !not_padded(g, f.edge) {
        return Err("the graph pads the feed edge");
    }
    check_nodes(g, l, f.join.0)?;
    if !check_join(g, l, f.join.0) {
        return Err(
            "the joining node does not read the leaf and then the output over the feed edge",
        );
    }
    let count = g.stages.len();
    assert(l.stage < count);
    if !in_stage(g, l.stage as usize, f.join) {
        return Err("a step that goes on reads nothing over the feed edge");
    }
    check_leaf(g, l)?;
    proof {
        let j = reference_node_id(f.join.0);
        assert(l@.feed->0.join == j);
        assert forall|n: GraphNodeId| #[trigger] g.den().nodes.contains_key(n) implies word_node_ok(
            g.den(),
            l@,
            n,
        ) by {
            assert(words_by(g.den(), l@, n, j));
            reveal(words_by);
            reveal(word_node_ok);
            assert(base_id(j) == j);
        }
    }
    Ok(())
}

} // verus!
