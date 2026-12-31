//! Every input that reads a copied node names one of its copies: `check_copies` gives the core's
//! `uses_complete` for the whole certificate in one pass.
//!
//! An input of the model graph reads one node, so one slot an input is enough. First the entries of
//! every copied node are written into the slots of the inputs that read it; an entry for any other
//! input is ignored, as the core does, and a later entry overwrites an earlier one, which is the
//! entry the core looks up. Then every input whose source is copied must have a copy below that
//! node's count. The work is one step an input and one an entry, whatever the number of copied
//! nodes: the graph is not walked again for each of them.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use crate::model_graph::refuse_node;
use coral_graph_ir::refusal::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// The copy each input of one node names, if any.
struct EdgeCopies {
    copies: Vec<Option<u64>>,
}

// ---------------------------------------------------------------- Statements
/// The core's map of a copied node's uses.
pub(crate) open spec fn use_map(us: Seq<UseData>) -> IMap<ConsumerUse, nat> {
    imap_of(us.map_values(|u: UseData| u.den()))
}

/// If rewrite `rw` copies node `s`, every input that reads `s` names one of its copies.
pub(crate) open spec fn copies_named(g: GraphData, rw: RewriteData, s: int) -> bool {
    rw matches RewriteData::Replicate { copies, uses } ==> uses_complete(
        g.den(),
        reference_node_id(s as u64),
        copies as nat,
        use_map(uses@),
    )
}

/// The entries of node `s`'s rewrite (none unless it is replicated).
spec fn entries(c: Seq<RewriteData>, s: int) -> Seq<UseData> {
    match c[s] {
        RewriteData::Replicate { copies: _, uses } => uses@,
        _ => Seq::empty(),
    }
}

/// `u` is an entry for input `i` of reference-graph node `b`.
spec fn names_edge(u: UseData, b: int, i: int) -> bool {
    u.consumer.base.0 == b && u.consumer.sub == 0 && u.input == i
}

/// The copy the last of the first `h` entries gives input `i` of node `b`.
spec fn last_copy(us: Seq<UseData>, b: int, i: int, h: nat) -> Option<u64>
    decreases h,
{
    if h == 0 {
        None
    } else if names_edge(us[h - 1], b, i) {
        Some(us[h - 1].copy)
    } else {
        last_copy(us, b, i, (h - 1) as nat)
    }
}

spec fn source_of(g: GraphData, b: int, i: int) -> NodeIdData {
    g.nodes@[b].inputs@[i].source
}

/// One slot an edge.
spec fn shaped(g: GraphData, t: Seq<EdgeCopies>) -> bool {
    t.len() == g.nodes@.len() && forall|b: int|
        0 <= b < t.len() ==> (#[trigger] t[b]).copies@.len() == g.nodes@[b].inputs@.len()
}

/// What the slot of an edge from `(r, 0)` holds when the nodes below `s` are written and the first
/// `h` entries of `s` are.
spec fn slot_value(c: Seq<RewriteData>, r: int, b: int, i: int, s: int, h: nat) -> Option<u64> {
    if r < s {
        last_copy(entries(c, r), b, i, entries(c, r).len())
    } else if r == s {
        last_copy(entries(c, r), b, i, h)
    } else {
        None
    }
}

spec fn slots_ok(g: GraphData, c: Seq<RewriteData>, t: Seq<EdgeCopies>, s: int, h: nat) -> bool {
    forall|b: int, i: int|
        #![trigger t[b].copies@[i]]
        0 <= b < t.len() && 0 <= i < g.nodes@[b].inputs@.len() && source_of(g, b, i).sub == 0
            && source_of(g, b, i).base.0 < c.len() ==> t[b].copies@[i] == slot_value(
            c,
            source_of(g, b, i).base.0 as int,
            b,
            i,
            s,
            h,
        )
}

/// Edge `(b, i)`, if its source is replicated, has a copy below the source's count.
spec fn edge_ok(g: GraphData, c: Seq<RewriteData>, b: int, i: int) -> bool {
    let r = source_of(g, b, i);
    r.sub == 0 && r.base.0 < c.len() ==> (c[r.base.0 as int] matches RewriteData::Replicate {
        copies,
        uses,
    } ==> (last_copy(uses@, b, i, uses@.len()) matches Some(x) && x < copies))
}

// ---------------------------------------------------------------- From slots to the core's clause
/// The core's lookup is the last entry for the edge.
proof fn lemma_last_copy(us: Seq<UseData>, b: int, i: int, h: nat)
    requires
        h <= us.len(),
        0 <= b,
        0 <= i,
    ensures
        find(
            us.map_values(|u: UseData| u.den()),
            ConsumerUse { consumer: GraphNodeId { base: b as nat, sub: 0 }, input: i as nat },
            h,
        ) == (match last_copy(us, b, i, h) {
            Some(x) => Some(x as nat),
            None => None,
        }),
    decreases h,
{
    if h > 0 {
        let t = us.map_values(|u: UseData| u.den());
        assert(t[h - 1] == us[h - 1].den());
        lemma_last_copy(us, b, i, (h - 1) as nat);
    }
}

/// If every edge passes, every replicated node's uses are complete.
proof fn lemma_copies_named(g: GraphData, c: Seq<RewriteData>, s: int)
    requires
        0 <= s < c.len(),
        s <= u64::MAX,
        c.len() <= g.nodes@.len(),
        forall|b: int, i: int|
            #![trigger g.nodes@[b].inputs@[i]]
            0 <= b < g.nodes@.len() && 0 <= i < g.nodes@[b].inputs@.len() ==> edge_ok(g, c, b, i),
    ensures
        copies_named(g, c[s], s),
{
    reveal(uses_complete);
    reveal(GraphData::den);
    if let RewriteData::Replicate { copies, uses } = c[s] {
        let (g1, um) = (g.den(), use_map(uses@));
        assert forall|k: GraphNodeId, i: int|
            #![trigger g1.nodes[k].inputs[i]]
            g1.nodes.contains_key(k) && 0 <= i < g1.nodes[k].inputs.len()
                && g1.nodes[k].inputs[i].source == reference_node_id(s as u64) implies {
            &&& um.contains_key(ConsumerUse { consumer: k, input: i as nat })
            &&& um[ConsumerUse { consumer: k, input: i as nat }] < copies as nat
        } by {
            let b = k.base as int;
            assert(k == GraphNodeId { base: b as nat, sub: 0 });
            assert(g1.nodes[k] == g.nodes@[b].den());
            assert(g1.nodes[k].inputs.len() == g.nodes@[b].inputs@.len());
            assert(g1.nodes[k].inputs[i] == g.nodes@[b].inputs@[i].den());
            assert(source_of(g, b, i).den() == reference_node_id(s as u64));
            assert(source_of(g, b, i).sub == 0 && source_of(g, b, i).base.0 == s);
            assert(edge_ok(g, c, b, i));
            lemma_last_copy(uses@, b, i, uses@.len());
            assert(uses@.map_values(|u: UseData| u.den()).len() == uses@.len());
        }
    }
}

// ---------------------------------------------------------------- Executable
/// Every slot empty.
fn empty_slots(g: &GraphData, c: Ghost<Seq<RewriteData>>, steps: &mut u64) -> (t: Vec<EdgeCopies>)
    ensures
        shaped(*g, t@),
        slots_ok(*g, c@, t@, 0, 0),
{
    let mut t: Vec<EdgeCopies> = Vec::new();
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            b <= g.nodes@.len(),
            t@.len() == b,
            forall|x: int|
                0 <= x < b ==> (#[trigger] t@[x]).copies@.len() == g.nodes@[x].inputs@.len(),
            forall|x: int, i: int|
                #![trigger t@[x].copies@[i]]
                0 <= x < b && 0 <= i < t@[x].copies@.len() ==> t@[x].copies@[i] is None,
        decreases g.nodes@.len() - b,
    {
        let n = g.nodes[b].inputs.len();
        let mut node_copies: Vec<Option<u64>> = Vec::new();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                node_copies@.len() == i,
                forall|x: int| 0 <= x < i ==> (#[trigger] node_copies@[x]) is None,
            decreases n - i,
        {
            count(steps, 1);
            node_copies.push(None);
            i += 1;
        }
        count(steps, 1);
        t.push(EdgeCopies { copies: node_copies });
        b += 1;
    }
    t
}

fn put(t: &mut Vec<EdgeCopies>, b: usize, i: usize, x: u64)
    requires
        b < old(t)@.len(),
        i < old(t)@[b as int].copies@.len(),
    ensures
        final(t)@.len() == old(t)@.len(),
        forall|k: int|
            0 <= k < old(t)@.len() ==> (#[trigger] final(t)@[k]).copies@ == if k == b {
                old(t)@[k].copies@.update(i as int, Some(x))
            } else {
                old(t)@[k].copies@
            },
{
    let mut node_copies = EdgeCopies { copies: Vec::new() };
    t.set_and_swap(b, &mut node_copies);
    node_copies.copies.set(i, Some(x));
    t.set_and_swap(b, &mut node_copies);
}

/// Entry `h` of node `s`, written to the edge it names if that edge reads `s`.
fn write_use(
    g: &GraphData,
    c: Ghost<Seq<RewriteData>>,
    t: &mut Vec<EdgeCopies>,
    s: usize,
    h: Ghost<nat>,
    u: &UseData,
    steps: &mut u64,
)
    requires
        shaped(*g, old(t)@),
        s < c@.len(),
        h@ < entries(c@, s as int).len(),
        *u == entries(c@, s as int)[h@ as int],
        slots_ok(*g, c@, old(t)@, s as int, h@),
    ensures
        shaped(*g, final(t)@),
        slots_ok(*g, c@, final(t)@, s as int, h@ + 1),
{
    count(steps, 1);
    let (cb, ci) = (u.consumer.base.0, u.input);
    if u.consumer.sub == 0 && cb < g.nodes.len() as u64 && ci
        < g.nodes[cb as usize].inputs.len() as u64 {
        let r = &g.nodes[cb as usize].inputs[ci as usize].source;
        if r.sub == 0 && r.base.0 == s as u64 {
            put(t, cb as usize, ci as usize, u.copy);
        }
    }
    proof {
        let t0 = old(t)@;
        assert forall|b: int, i: int|
            #![trigger t@[b].copies@[i]]
            0 <= b < t@.len() && 0 <= i < g.nodes@[b].inputs@.len() && source_of(*g, b, i).sub == 0
                && source_of(*g, b, i).base.0 < c@.len() implies t@[b].copies@[i] == slot_value(
            c@,
            source_of(*g, b, i).base.0 as int,
            b,
            i,
            s as int,
            h@ + 1,
        ) by {
            assert(t0[b].copies@.len() == g.nodes@[b].inputs@.len());
            assert(t0[b].copies@[i] == slot_value(
                c@,
                source_of(*g, b, i).base.0 as int,
                b,
                i,
                s as int,
                h@,
            ));
        }
    }
}

/// Every entry of every replicated node, in order.
fn fill(g: &GraphData, c: &[RewriteData], steps: &mut u64) -> (t: Vec<EdgeCopies>)
    ensures
        shaped(*g, t@),
        slots_ok(*g, c@, t@, c@.len() as int, 0),
{
    let mut t = empty_slots(g, Ghost(c@), steps);
    let mut s: usize = 0;
    while s < c.len()
        invariant
            s <= c@.len(),
            shaped(*g, t@),
            slots_ok(*g, c@, t@, s as int, 0),
        decreases c@.len() - s,
    {
        count(steps, 1);
        if let RewriteData::Replicate { copies: _, uses } = &c[s] {
            let mut h: usize = 0;
            while h < uses.len()
                invariant
                    s < c@.len(),
                    uses@ == entries(c@, s as int),
                    h <= uses@.len(),
                    shaped(*g, t@),
                    slots_ok(*g, c@, t@, s as int, h as nat),
                decreases uses@.len() - h,
            {
                write_use(g, Ghost(c@), &mut t, s, Ghost(h as nat), &uses[h], steps);
                h += 1;
            }
        }
        assert(slots_ok(*g, c@, t@, s as int, entries(c@, s as int).len()));
        assert(slots_ok(*g, c@, t@, s + 1, 0));
        s += 1;
    }
    t
}

/// Input `i` of node `b` passes, read from its slot.
fn check_edge(
    g: &GraphData,
    c: &[RewriteData],
    t: &[EdgeCopies],
    b: usize,
    i: usize,
    steps: &mut u64,
) -> (r: Result<(), GraphRefusal>)
    requires
        shaped(*g, t@),
        slots_ok(*g, c@, t@, c@.len() as int, 0),
        b < g.nodes@.len(),
        i < g.nodes@[b as int].inputs@.len(),
    ensures
        r is Ok ==> edge_ok(*g, c@, b as int, i as int),
{
    count(steps, 1);
    let r = &g.nodes[b].inputs[i].source;
    if r.sub != 0 || r.base.0 >= c.len() as u64 {
        return Ok(());
    }
    if let RewriteData::Replicate { copies, uses } = &c[r.base.0 as usize] {
        assert(t@[b as int].copies@.len() == g.nodes@[b as int].inputs@.len());
        assert(t@[b as int].copies@[i as int] == last_copy(uses@, b as int, i as int, uses@.len()));
        let named = t[b].copies[i].is_some();
        if !named {
            return Err(
                refuse_node(
                    "input reads a copied node and names no copy",
                    Some(NodeIx(b as u64)),
                    i as u64,
                ),
            );
        }
        if let Some(x) = t[b].copies[i] {
            if x >= *copies {
                return Err(
                    refuse_node(
                        "input names a copy past the node's copies",
                        Some(NodeIx(b as u64)),
                        x,
                    ),
                );
            }
        }
    }
    Ok(())
}

/// **Every input that reads a copied node names one of its copies** (module doc).
pub(crate) fn check_copies(g: &GraphData, c: &[RewriteData], steps: &mut u64) -> (r: Result<
    (),
    GraphRefusal,
>)
    requires
        c@.len() <= g.nodes@.len(),
    ensures
        r is Ok ==> forall|s: int| 0 <= s < c@.len() ==> copies_named(*g, #[trigger] c@[s], s),
{
    let t = fill(g, c, steps);
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            b <= g.nodes@.len(),
            shaped(*g, t@),
            slots_ok(*g, c@, t@, c@.len() as int, 0),
            forall|x: int, i: int|
                #![trigger g.nodes@[x].inputs@[i]]
                0 <= x < b && 0 <= i < g.nodes@[x].inputs@.len() ==> edge_ok(*g, c@, x, i),
        decreases g.nodes@.len() - b,
    {
        let mut i: usize = 0;
        while i < g.nodes[b].inputs.len()
            invariant
                b < g.nodes@.len(),
                i <= g.nodes@[b as int].inputs@.len(),
                shaped(*g, t@),
                slots_ok(*g, c@, t@, c@.len() as int, 0),
                forall|x: int, j: int|
                    #![trigger g.nodes@[x].inputs@[j]]
                    0 <= x < b && 0 <= j < g.nodes@[x].inputs@.len() ==> edge_ok(*g, c@, x, j),
                forall|j: int|
                    #![trigger g.nodes@[b as int].inputs@[j]]
                    0 <= j < i ==> edge_ok(*g, c@, b as int, j),
            decreases g.nodes@[b as int].inputs@.len() - i,
        {
            check_edge(g, c, t.as_slice(), b, i, steps)?;
            i += 1;
        }
        b += 1;
    }
    let n = c.len();
    proof {
        assert forall|s: int| 0 <= s < c@.len() implies copies_named(*g, #[trigger] c@[s], s) by {
            assert(s < n);
            lemma_copies_named(*g, c@, s);
        }
    }
    Ok(())
}

} // verus!
