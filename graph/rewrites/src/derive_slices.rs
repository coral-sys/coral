//! **The slice table and slice expansions** (for `derive_parts`). `build_slice_table` makes one
//! pass over the consumers and records which slice ops of which reference-graph node some part
//! reads, with the fraction (part width, extent) of a use; `append_slices` appends a base's slice
//! subs after its own expansion, each equal to core's `expand` there with derive's length.
//! Refusals: `derive_parts`' causes.
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use crate::places::*;
use crate::derive_parts::*;
use crate::derived::*;
use coral_graph_ir::parts::*;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_ir::refusal::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Slice nodes
// A slice node of reference-graph node `s` exists for each slice op some partitioned consumer reads
// at an unchained sliced input (core `slice_wanted`). One pass over the consumers fills a table:
// `tab[s.base.0][o]` is the fraction (part width, extent) of the first use found of slice op `o` of
// `s`, or `None` when no consumer reads it.
/// One reference-graph node's part of the slice table: `ops[o]` is the fraction (part width,
/// extent) of a use of slice op `o` of the node, if any.
pub(crate) struct NodeFractions {
    /// By slice op.
    pub(crate) ops: Vec<Option<(u64, u64)>>,
}

/// The slice table: one `NodeFractions` per reference-graph node.
pub(crate) type SliceTable = Vec<NodeFractions>;

/// The table entry at source base `b`, slice op `o` (`None` past the table).
pub(crate) open spec fn tab_at(t: Seq<NodeFractions>, b: int, o: int) -> Option<(u64, u64)> {
    if 0 <= b < t.len() && 0 <= o < t[b].ops@.len() {
        t[b].ops@[o]
    } else {
        None
    }
}

/// Entry `(w, e)` at `(b, o)` is the fraction of a use of slice op `o` of reference-graph node `b`.
pub(crate) open spec fn entry_used(
    g: GraphData,
    c: Seq<RewriteData>,
    b: int,
    o: int,
    w: u64,
    e: u64,
) -> bool {
    exists|cn: GraphNodeId, i: int, k: int| #[trigger]
        slice_use(g.den(), cert_den(c), cn, i, k, reference_node_id(b as u64), OpId(o as nat))
            && rewrite_of(cert_den(c), cn)->Partition_parts[k].len() == w as nat && rewrite_of(
            cert_den(c),
            cn,
        )->Partition_extent == e as nat
}

/// A use with its fraction is an entry's witness.
pub(crate) proof fn lemma_entry_used(
    g: GraphData,
    c: Seq<RewriteData>,
    u: (GraphNodeId, int, int),
    b: int,
    o: int,
    f: (u64, u64),
)
    requires
        slice_use(g.den(), cert_den(c), u.0, u.1, u.2, reference_node_id(b as u64), OpId(o as nat)),
        rewrite_of(cert_den(c), u.0)->Partition_parts[u.2].len() == f.0 as nat,
        rewrite_of(cert_den(c), u.0)->Partition_extent == f.1 as nat,
    ensures
        entry_used(g, c, b, o, f.0, f.1),
{
}

/// Every entry is a use.
pub(crate) open spec fn tab_sound(
    g: GraphData,
    c: Seq<RewriteData>,
    t: Seq<NodeFractions>,
) -> bool {
    forall|b: int, o: int| #[trigger]
        tab_at(t, b, o) is Some ==> entry_used(
            g,
            c,
            b,
            o,
            tab_at(t, b, o)->Some_0.0,
            tab_at(t, b, o)->Some_0.1,
        )
}

/// Every use by a consumer at base `cb` is in the table.
pub(crate) open spec fn tab_has(
    g: GraphData,
    c: Seq<RewriteData>,
    t: Seq<NodeFractions>,
    cb: int,
) -> bool {
    forall|i: int, k: int, b: int, o: int|
        #![trigger slice_use(g.den(), cert_den(c), reference_node_id(cb as u64), i, k, reference_node_id(b as u64), OpId(o as nat))]
        0 <= b <= u64::MAX && 0 <= o && slice_use(
            g.den(),
            cert_den(c),
            reference_node_id(cb as u64),
            i,
            k,
            reference_node_id(b as u64),
            OpId(o as nat),
        ) ==> tab_at(t, b, o) is Some
}

/// Entries only appear (an existing entry keeps its value).
pub(crate) open spec fn tab_grows(s: Seq<NodeFractions>, t: Seq<NodeFractions>) -> bool {
    &&& s.len() == t.len()
    &&& forall|b: int, o: int| #[trigger]
        tab_at(s, b, o) is Some ==> tab_at(t, b, o) == tab_at(s, b, o)
}

/// **The slice table is right**: an entry exactly where a consumer reads the slice, and each entry
/// is a use's fraction.
pub(crate) open spec fn slice_table_ok(
    g: GraphData,
    c: Seq<RewriteData>,
    t: Seq<NodeFractions>,
) -> bool {
    &&& t.len() == g.nodes@.len()
    &&& tab_sound(g, c, t)
    &&& forall|b: int, o: int|
        0 <= b < t.len() && 0 <= o ==> (#[trigger] tab_at(t, b, o) is Some <==> slice_wanted(
            g.den(),
            cert_den(c),
            reference_node_id(b as u64),
            OpId(o as nat),
        ))
}

/// Record slice op `o` of base `b` with fraction `(w, e)`, a use, if not yet there.
pub(crate) fn tab_put(
    t: &mut Vec<NodeFractions>,
    b: usize,
    o: u64,
    w: u64,
    e: u64,
    Ghost(g): Ghost<GraphData>,
    Ghost(c): Ghost<Seq<RewriteData>>,
)
    requires
        b < old(t)@.len(),
        tab_sound(g, c, old(t)@),
        entry_used(g, c, b as int, o as int, w, e),
        (o as int) < usize::MAX,
    ensures
        tab_grows(old(t)@, final(t)@),
        tab_sound(g, c, final(t)@),
        tab_at(final(t)@, b as int, o as int) is Some,
{
    let ghost t0 = t@;
    let mut sr = NodeFractions { ops: Vec::new() };
    std::mem::swap(&mut sr, &mut t[b]);
    let mut fractions = sr.ops;
    let ghost r0 = fractions@;
    assert(r0 == t0[b as int].ops@);
    while (fractions.len() as u64) <= o
        invariant
            r0.len() <= fractions@.len(),
            forall|j: int| 0 <= j < r0.len() ==> fractions@[j] == r0[j],
            forall|j: int| r0.len() <= j < fractions@.len() ==> fractions@[j] is None,
            (o as int) < usize::MAX,
        decreases o + 1 - fractions@.len(),
    {
        fractions.push(None);
    }
    if fractions[o as usize].is_none() {
        fractions.set(o as usize, Some((w, e)));
    }
    t.set(b, NodeFractions { ops: fractions });
    proof {
        assert forall|b2: int, o2: int| #[trigger] tab_at(t0, b2, o2) is Some implies tab_at(
            t@,
            b2,
            o2,
        ) == tab_at(t0, b2, o2) by {
            if b2 == b {
                assert(o2 < r0.len());
            } else {
                assert(t@[b2] == t0[b2]);
            }
        }
        assert forall|b2: int, o2: int| #[trigger] tab_at(t@, b2, o2) is Some implies entry_used(
            g,
            c,
            b2,
            o2,
            tab_at(t@, b2, o2)->Some_0.0,
            tab_at(t@, b2, o2)->Some_0.1,
        ) by {
            if b2 == b && tab_at(t0, b2, o2) is None {
                if o2 < r0.len() {
                    assert(o2 == o as int);
                } else {
                    assert(o2 == o as int);
                }
            } else if b2 != b {
                assert(t@[b2] == t0[b2]);
                assert(tab_at(t@, b2, o2) == tab_at(t0, b2, o2));
            }
        }
    }
}

/// The width of canonical part `k`, as a number (`width`).
pub(crate) fn compute_part_width(parts: &[IntervalsData], extent: u64, k: usize) -> (r: u64)
    requires
        parts_canonical(parts@, extent as int),
        k < parts@.len(),
    ensures
        r as nat == parts_den(parts@)[k as int].len(),
{
    proof {
        reveal(parts_canonical);
        lemma_part_len(parts@, extent as int, k as int);
    }
    let (lo, hi) = parts[k].ranges[0];
    hi - lo
}

/// The table has every slice-op use by consumer `cb` before `(i0, k0)`: at an input before `i0`, or
/// at input `i0` by a part before `k0`.
pub(crate) open spec fn tab_has_to(
    g: GraphData,
    c: Seq<RewriteData>,
    t: Seq<NodeFractions>,
    cb: int,
    i0: int,
    k0: int,
) -> bool {
    forall|i: int, k: int, b: int, o: int|
        #![trigger slice_use(g.den(), cert_den(c), reference_node_id(cb as u64), i, k, reference_node_id(b as u64), OpId(o as nat))]
        0 <= b <= u64::MAX && 0 <= o && (i < i0 || (i == i0 && k < k0)) && slice_use(
            g.den(),
            cert_den(c),
            reference_node_id(cb as u64),
            i,
            k,
            reference_node_id(b as u64),
            OpId(o as nat),
        ) ==> tab_at(t, b, o) is Some
}

pub(crate) proof fn lemma_has_grows(
    g: GraphData,
    c: Seq<RewriteData>,
    s: Seq<NodeFractions>,
    t: Seq<NodeFractions>,
    cb: int,
    i0: int,
    k0: int,
)
    requires
        tab_has_to(g, c, s, cb, i0, k0),
        tab_grows(s, t),
    ensures
        tab_has_to(g, c, t, cb, i0, k0),
{
    assert forall|i: int, k: int, b: int, o: int|
        #![trigger slice_use(g.den(), cert_den(c), reference_node_id(cb as u64), i, k, reference_node_id(b as u64), OpId(o as nat))]
        0 <= b <= u64::MAX && 0 <= o && (i < i0 || (i == i0 && k < k0)) && slice_use(
            g.den(),
            cert_den(c),
            reference_node_id(cb as u64),
            i,
            k,
            reference_node_id(b as u64),
            OpId(o as nat),
        ) implies tab_at(t, b, o) is Some by {
        assert(tab_at(s, b, o) is Some);
    }
}

/// A use, from its parts (core `slice_use` unfolded).
pub(crate) proof fn lemma_slice_use_at(
    g1: OperatorGraph,
    cert: RewriteCert,
    n: GraphNodeId,
    pd: PartitionOps,
    ik: (int, int),
    sd: GraphNodeId,
    o: OpId,
)
    requires
        g1.nodes.contains_key(n),
        partition_ops_of(g1, cert, n) == Some(pd),
        !is_leaf(g1, g1.nodes[n].op),
        0 <= ik.0 < g1.nodes[n].inputs.len(),
        g1.nodes[n].inputs[ik.0].source == sd,
        0 <= ik.0 < pd.in_slices.len(),
        pd.in_slices[ik.0] is Some,
        0 <= ik.1 < pd.in_slices[ik.0]->Some_0.len(),
        pd.in_slices[ik.0]->Some_0[ik.1] == o,
        !chained(g1, cert, pd, sd, ik.0),
    ensures
        slice_use(g1, cert, n, ik.0, ik.1, sd, o),
{
    reveal(slice_use);
}

/// The uses at input `i` of consumer `cb`: one per listed slice op, all put in the table.
pub(crate) fn record_input_slices(
    g: &GraphData,
    c: &[RewriteData],
    cb: usize,
    po: &PartUseData,
    ep: (u64, &[IntervalsData]),
    slot: (usize, &[u64]),
    t: &mut Vec<NodeFractions>,
) -> (r: Result<u64, GraphRefusal>)
    requires
        cb < g.nodes@.len(),
        slot.0 < g.nodes@[cb as int].inputs@.len(),
        old(t)@.len() == g.nodes@.len(),
        tab_sound(*g, c@, old(t)@),
        tab_has_to(*g, c@, old(t)@, cb as int, slot.0 as int, 0),
        parts_canonical(ep.1@, ep.0 as int),
        ({
            let (g1, cert, n) = (g.den(), cert_den(c@), reference_node_id(cb as u64));
            let pd = po.den();
            let s = g.nodes@[cb as int].inputs@[slot.0 as int].source;
            &&& g1.nodes.contains_key(n) && g1.nodes[n] == g.nodes@[cb as int].den()
            &&& partition_ops_of(g1, cert, n) == Some(pd)
            &&& !is_leaf(g1, g1.nodes[n].op)
            &&& (slot.0 as int) < pd.in_slices.len() && pd.in_slices[slot.0 as int] == Some(
                ops_den(slot.1@),
            )
            &&& s.sub == 0 && (s.base.0 as int) < g.nodes@.len()
            &&& !chained(g1, cert, pd, s.den(), slot.0 as int)
            &&& rewrite_of(cert, n)->Partition_parts == parts_den(ep.1@) && rewrite_of(
                cert,
                n,
            )->Partition_extent == ep.0 as nat
            &&& parts_den(ep.1@).len() == ep.1@.len()
        }),
    ensures
        r is Ok ==> tab_grows(old(t)@, final(t)@) && tab_sound(*g, c@, final(t)@) && tab_has_to(
            *g,
            c@,
            final(t)@,
            cb as int,
            slot.0 as int + 1,
            0,
        ),
{
    let (extent, parts) = ep;
    let (i, ops) = slot;
    let ghost (g1, cert, n, pd) = (g.den(), cert_den(c@), reference_node_id(cb as u64), po.den());
    let ghost t0 = t@;
    let s = &g.nodes[cb].inputs[i].source;
    let ghost sd = s.den();
    assert(g1.nodes[n].inputs[i as int] == g.nodes@[cb as int].inputs@[i as int].den());
    assert(sd == reference_node_id(s.base.0));
    if ops.len() > parts.len() {
        return Err(fail(GraphRule::Admissible, CAUSE_SLICE_OPS_COUNT, cb as u64));
    }
    let mut k: usize = 0;
    while k < ops.len()
        invariant
            k <= ops@.len(),
            ops@.len() <= parts@.len(),
            t@.len() == g.nodes@.len(),
            (s.base.0 as int) < g.nodes@.len(),
            tab_grows(t0, t@),
            tab_sound(*g, c@, t@),
            tab_has_to(*g, c@, t@, cb as int, i as int, k as int),
            parts_canonical(parts@, extent as int),
            (i as int) < pd.in_slices.len() && pd.in_slices[i as int] == Some(ops_den(ops@)),
            !chained(g1, cert, pd, sd, i as int),
            0 <= i < g1.nodes[n].inputs.len() && g1.nodes[n].inputs[i as int].source == sd,
            partition_ops_of(g1, cert, n) == Some(pd),
            !is_leaf(g1, g1.nodes[n].op),
            g1.nodes.contains_key(n),
            rewrite_of(cert, n)->Partition_parts == parts_den(parts@) && rewrite_of(
                cert,
                n,
            )->Partition_extent == extent as nat,
            parts_den(parts@).len() == parts@.len(),
            sd == reference_node_id(s.base.0),
            g1 == g.den() && cert == cert_den(c@) && n == reference_node_id(cb as u64) && pd
                == po.den(),
        decreases ops@.len() - k,
    {
        let o = ops[k];
        if o >= usize::MAX as u64 {
            return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, cb as u64));
        }
        let w = compute_part_width(parts, extent, k);
        proof {
            assert(ops_den(ops@)[k as int] == OpId(o as nat));
            lemma_slice_use_at(g1, cert, n, pd, (i as int, k as int), sd, OpId(o as nat));
            assert(((s.base.0 as int) as u64) == s.base.0 && ((o as int) as nat) == o as nat);
            assert(slice_use(
                g1,
                cert,
                n,
                i as int,
                k as int,
                reference_node_id((s.base.0 as int) as u64),
                OpId((o as int) as nat),
            ));
            assert(rewrite_of(cert, n)->Partition_parts[k as int].len() == w as nat);
            assert(rewrite_of(cert, n)->Partition_extent == extent as nat);
            lemma_entry_used(
                *g,
                c@,
                (n, i as int, k as int),
                s.base.0 as int,
                o as int,
                (w, extent),
            );
        }
        let ghost tk = t@;
        let nl = g.nodes.len();
        assert((s.base.0 as int) < nl as int);
        assert((s.base.0 as usize) as int == s.base.0 as int);
        tab_put(t, s.base.0 as usize, o, w, extent, Ghost(*g), Ghost(c@));
        proof {
            lemma_has_grows(*g, c@, tk, t@, cb as int, i as int, k as int);
            assert forall|i2: int, k2: int, b: int, o2: int|
                #![trigger slice_use(g1, cert, n, i2, k2, reference_node_id(b as u64), OpId(o2 as nat))]
                0 <= b <= u64::MAX && 0 <= o2 && (i2 < i || (i2 == i && k2 < k + 1)) && slice_use(
                    g1,
                    cert,
                    n,
                    i2,
                    k2,
                    reference_node_id(b as u64),
                    OpId(o2 as nat),
                ) implies tab_at(t@, b, o2) is Some by {
                reveal(slice_use);
                if i2 == i && k2 == k {
                    assert(reference_node_id(b as u64) == sd);
                    assert(b == s.base.0 as int);
                    assert(ops_den(ops@)[k as int] == OpId(o2 as nat));
                    assert(o2 == o as int);
                }
            }
        }
        k += 1;
    }
    proof {
        assert forall|i2: int, k2: int, b: int, o2: int|
            #![trigger slice_use(g1, cert, n, i2, k2, reference_node_id(b as u64), OpId(o2 as nat))]
            0 <= b <= u64::MAX && 0 <= o2 && (i2 < i + 1 || (i2 == i + 1 && k2 < 0)) && slice_use(
                g1,
                cert,
                n,
                i2,
                k2,
                reference_node_id(b as u64),
                OpId(o2 as nat),
            ) implies tab_at(t@, b, o2) is Some by {
            reveal(slice_use);
            if i2 == i {
                assert(k2 < ops@.len());
            }
        }
    }
    Ok(ops.len() as u64)
}

/// core's `chained` at input `i` of a consumer with operators `po`, for a reference-graph source
/// `s`; `Err` when it cannot tell (a non-canonical part list at `s`).
pub(crate) fn check_chained(
    g: &GraphData,
    c: &[RewriteData],
    po: &PartUseData,
    s: &NodeIdData,
    i: usize,
) -> (r: Result<bool, GraphRefusal>)
    requires
        partition_table_canonical(g.parts@),
        s.sub == 0,
        (s.base.0 as int) < g.nodes@.len(),
        i < po.in_slices@.len(),
    ensures
        r matches Ok(v) ==> v == chained(g.den(), cert_den(c@), po.den(), s.den(), i as int),
{
    let ghost (g1, sd) = (g.den(), s.den());
    assert(po.den().in_slices[i as int] == opt_ops(po.in_slices@[i as int]));
    match find_partition(g, c, s) {
        Err(e) => Err(e),
        Ok(None) => Ok(false),
        Ok(Some(ps)) => {
            assert(g1.nodes.contains_key(sd) && g1.nodes[sd] == g.nodes@[s.base.0 as int].den())
                by {
                reveal(GraphData::den);
            }
            let nl = g.nodes.len();
            assert((s.base.0 as int) < nl as int);
            let si = s.base.0 as usize;
            assert(si as int == s.base.0 as int);
            let op = g.nodes[si].op;
            assert(g1.nodes[sd].op == OpId(op as nat));
            let leaf = check_is_leaf(g, op);
            let some = ps.out_slices.is_some();
            let same = opt_ops_same(&ps.out_slices, &po.in_slices[i]);
            proof {
                let pd = po.den();
                let psd = ps.den();
                assert(partition_ops_of(g1, cert_den(c@), sd) == Some(psd));
                assert(leaf == is_leaf(g1, g1.nodes[sd].op));
                assert(psd.out_slices == opt_ops(ps.out_slices));
                assert(some == (psd.out_slices is Some));
                assert(same == (psd.out_slices == pd.in_slices[i as int]));
            }
            Ok(!leaf && some && same)
        },
    }
}

/// Every slice-op use by consumer `cb` (a partitioned non-leaf reference-graph node with operators
/// `po`) is put in the table.
pub(crate) fn record_consumer_slices(
    g: &GraphData,
    c: &[RewriteData],
    cb: usize,
    t: &mut Vec<NodeFractions>,
) -> (r: Result<u64, GraphRefusal>)
    requires
        partition_table_canonical(g.parts@),
        cb < c@.len(),
        c@.len() <= g.nodes@.len(),
        old(t)@.len() == g.nodes@.len(),
        tab_sound(*g, c@, old(t)@),
    ensures
        r is Ok ==> tab_grows(old(t)@, final(t)@) && tab_sound(*g, c@, final(t)@) && tab_has_to(
            *g,
            c@,
            final(t)@,
            cb as int,
            g.nodes@[cb as int].inputs@.len() as int,
            0,
        ),
{
    let ghost (g1, cert, n) = (g.den(), cert_den(c@), reference_node_id(cb as u64));
    let ghost t0 = t@;
    let cn = NodeIdData { base: NodeIx(cb as u64), sub: 0 };
    assert(cn.den() == n);
    let nin = g.nodes[cb].inputs.len();
    proof {
        lemma_reference_node(*g, cb as nat);
    }
    assert(g1.nodes.contains_key(n) && g1.nodes[n] == g.nodes@[cb as int].den());
    let po = match find_partition(g, c, &cn) {
        Err(e) => {
            return Err(e);
        },
        Ok(None) => {
            proof {
                assert forall|i: int, k: int, b: int, o: int|
                    #![trigger slice_use(g1, cert, n, i, k, reference_node_id(b as u64), OpId(o as nat))]
                    0 <= b <= u64::MAX && 0 <= o && (i < nin || (i == nin && k < 0)) && slice_use(
                        g1,
                        cert,
                        n,
                        i,
                        k,
                        reference_node_id(b as u64),
                        OpId(o as nat),
                    ) implies tab_at(t@, b, o) is Some by {
                    reveal(slice_use);
                }
                assert(tab_grows(t0, t@));
            }
            return Ok(1);
        },
        Ok(Some(p)) => p,
    };
    let ghost pd = po.den();
    if check_is_leaf(g, g.nodes[cb].op) {
        proof {
            assert(tab_grows(t0, t@));
            assert forall|i: int, k: int, b: int, o: int|
                #![trigger slice_use(g1, cert, n, i, k, reference_node_id(b as u64), OpId(o as nat))]
                0 <= b <= u64::MAX && 0 <= o && (i < nin || (i == nin && k < 0)) && slice_use(
                    g1,
                    cert,
                    n,
                    i,
                    k,
                    reference_node_id(b as u64),
                    OpId(o as nat),
                ) implies tab_at(t@, b, o) is Some by {
                reveal(slice_use);
            }
        }
        return Ok(1);
    }
    assert(cert.rewrites.contains_key(n) && cert.rewrites[n] == c@[cb as int].den());
    proof {
        lemma_rewrite_of_data(c@, cb as nat);
    }
    let (extent, parts) = match &c[cb] {
        RewriteData::Partition { axis: _, extent, parts } => (*extent, parts),
        _ => vstd::pervasive::unreached(),
    };
    let mut ps_steps: u64 = 0;
    if !check_parts_canonical(parts, extent, &mut ps_steps) {
        return Err(GraphRefusal::Unsupported(FEATURE_NON_CANONICAL_PARTS));
    }
    proof {
        assert(parts_den(parts@).len() == parts@.len());
        assert(rewrite_of(cert, n)->Partition_parts == parts_den(parts@) && rewrite_of(
            cert,
            n,
        )->Partition_extent == extent as nat);
        assert forall|i: int, k: int, b: int, o: int|
            #![trigger slice_use(g1, cert, n, i, k, reference_node_id(b as u64), OpId(o as nat))]
            0 <= b <= u64::MAX && 0 <= o && (i < 0 || (i == 0 && k < 0)) && slice_use(
                g1,
                cert,
                n,
                i,
                k,
                reference_node_id(b as u64),
                OpId(o as nat),
            ) implies tab_at(t@, b, o) is Some by {
            reveal(slice_use);
        }
    }
    let mut work: u64 = 1;
    let mut i: usize = 0;
    while i < nin
        invariant
            partition_table_canonical(g.parts@),
            cb < c@.len(),
            c@.len() <= g.nodes@.len(),
            nin == g.nodes@[cb as int].inputs@.len(),
            i <= nin,
            t@.len() == g.nodes@.len(),
            tab_grows(t0, t@),
            tab_sound(*g, c@, t@),
            tab_has_to(*g, c@, t@, cb as int, i as int, 0),
            parts_canonical(parts@, extent as int),
            partition_ops_of(g1, cert, n) == Some(pd),
            !is_leaf(g1, g1.nodes[n].op),
            g1.nodes.contains_key(n) && g1.nodes[n] == g.nodes@[cb as int].den(),
            rewrite_of(cert, n)->Partition_parts == parts_den(parts@) && rewrite_of(
                cert,
                n,
            )->Partition_extent == extent as nat,
            parts_den(parts@).len() == parts@.len(),
            g1 == g.den() && cert == cert_den(c@) && n == reference_node_id(cb as u64) && pd
                == po.den(),
        decreases nin - i,
    {
        let inp = &g.nodes[cb].inputs[i];
        assert(g1.nodes[n].inputs[i as int] == inp.den());
        let s = &inp.source;
        let ghost sd = s.den();
        let ghost mut done_here = true;
        if i < po.in_slices.len() {
            assert(pd.in_slices[i as int] == opt_ops(po.in_slices@[i as int]));
            if let Some(ol) = &po.in_slices[i] {
                let ops = &ol.ops;
                if s.sub == 0 {
                    if s.base.0 >= g.nodes.len() as u64 {
                        return Err(
                            fail(
                                GraphRule::InputBounds,
                                CAUSE_SOURCE_PAST_REFERENCE_GRAPH,
                                cb as u64,
                            ),
                        );
                    }
                    let is_chained = match check_chained(g, c, po, s, i) {
                        Ok(v) => v,
                        Err(e) => {
                            return Err(e);
                        },
                    };
                    if !is_chained {
                        if ops.len() > parts.len() {
                            return Err(
                                fail(GraphRule::Admissible, CAUSE_SLICE_OPS_COUNT, cb as u64),
                            );
                        }
                        match record_input_slices(g, c, cb, po, (extent, parts), (i, ops), t) {
                            Ok(m) => {
                                work = sat_add(work, m);
                            },
                            Err(e) => {
                                return Err(e);
                            },
                        }
                        proof {
                            done_here = false;
                        }
                    }
                }
            }
        }
        proof {
            if done_here {
                // No use at input i: unsliced, a source that is not a reference-graph node id, or
                // chained.
                assert forall|i2: int, k2: int, b: int, o2: int|
                    #![trigger slice_use(g1, cert, n, i2, k2, reference_node_id(b as u64), OpId(o2 as nat))]
                    0 <= b <= u64::MAX && 0 <= o2 && (i2 < i + 1 || (i2 == i + 1 && k2 < 0))
                        && slice_use(
                        g1,
                        cert,
                        n,
                        i2,
                        k2,
                        reference_node_id(b as u64),
                        OpId(o2 as nat),
                    ) implies tab_at(t@, b, o2) is Some by {
                    reveal(slice_use);
                    if i2 == i {
                        assert(reference_node_id(b as u64) == sd);
                    }
                }
            }
        }
        work = sat_add(work, 1);
        i += 1;
    }
    Ok(work)
}

/// After the pass: an entry exactly where some consumer reads the slice.
pub(crate) proof fn lemma_table_done(g: GraphData, c: Seq<RewriteData>, t: Seq<NodeFractions>)
    requires
        g.nodes@.len() <= usize::MAX,
        c.len() <= g.nodes@.len(),
        t.len() == g.nodes@.len(),
        tab_sound(g, c, t),
        forall|c2: int|
            0 <= c2 < c.len() ==> #[trigger] tab_has_to(
                g,
                c,
                t,
                c2,
                g.nodes@[c2].inputs@.len() as int,
                0,
            ),
    ensures
        slice_table_ok(g, c, t),
{
    reveal(GraphData::den);
    reveal(RewriteData::den);
    reveal(slice_wanted);
    reveal(slice_use);
    let (g1, cert) = (g.den(), cert_den(c));
    assert forall|b2: int, o: int| 0 <= b2 < t.len() && 0 <= o implies (#[trigger] tab_at(
        t,
        b2,
        o,
    ) is Some <==> slice_wanted(g1, cert, reference_node_id(b2 as u64), OpId(o as nat))) by {
        assert(b2 <= u64::MAX);
        if tab_at(t, b2, o) is Some {
            let (w, e) = tab_at(t, b2, o)->Some_0;
            assert(entry_used(g, c, b2, o, w, e));
            let (cn, i, k) = choose|cn: GraphNodeId, i: int, k: int| #[trigger]
                slice_use(g1, cert, cn, i, k, reference_node_id(b2 as u64), OpId(o as nat))
                    && rewrite_of(cert, cn)->Partition_parts[k].len() == w as nat && rewrite_of(
                    cert,
                    cn,
                )->Partition_extent == e as nat;
            assert(slice_use(g1, cert, cn, i, k, reference_node_id(b2 as u64), OpId(o as nat)));
        }
        if slice_wanted(g1, cert, reference_node_id(b2 as u64), OpId(o as nat)) {
            let (cn, i, k) = choose|cn: GraphNodeId, i: int, k: int| #[trigger]
                slice_use(g1, cert, cn, i, k, reference_node_id(b2 as u64), OpId(o as nat));
            assert(partition_ops_of(g1, cert, cn) is Some);
            assert(cert.rewrites.contains_key(cn));
            assert(cn.base < c.len() && cn.sub == 0);
            assert(cn == reference_node_id(cn.base as u64));
            let c2 = cn.base as int;
            assert(tab_has_to(g, c, t, c2, g.nodes@[c2].inputs@.len() as int, 0));
            assert(slice_use(
                g1,
                cert,
                reference_node_id(c2 as u64),
                i,
                k,
                reference_node_id(b2 as u64),
                OpId(o as nat),
            ));
        }
    }
}

/// **The slice table** of every reference-graph node: one pass over the consumers.
pub(crate) fn build_slice_table(g: &GraphData, c: &[RewriteData], steps: &mut u64) -> (r: Result<
    SliceTable,
    GraphRefusal,
>)
    requires
        partition_table_canonical(g.parts@),
        c@.len() <= g.nodes@.len(),
    ensures
        r matches Ok(t) ==> slice_table_ok(*g, c@, t@),
{
    let ghost (g1, cert) = (g.den(), cert_den(c@));
    let mut t: Vec<NodeFractions> = Vec::new();
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            b <= g.nodes@.len(),
            t@.len() == b,
            forall|j: int| 0 <= j < b ==> (#[trigger] t@[j]).ops@.len() == 0,
        decreases g.nodes@.len() - b,
    {
        t.push(NodeFractions { ops: Vec::new() });
        b += 1;
    }
    assert(tab_sound(*g, c@, t@)) by {
        assert forall|b2: int, o: int| #[trigger] tab_at(t@, b2, o) is Some implies entry_used(
            *g,
            c@,
            b2,
            o,
            tab_at(t@, b2, o)->Some_0.0,
            tab_at(t@, b2, o)->Some_0.1,
        ) by {
            assert(tab_at(t@, b2, o) is None);
        }
    }
    let mut cb: usize = 0;
    while cb < c.len()
        invariant
            partition_table_canonical(g.parts@),
            c@.len() <= g.nodes@.len(),
            cb <= c@.len(),
            t@.len() == g.nodes@.len(),
            tab_sound(*g, c@, t@),
            forall|c2: int|
                0 <= c2 < cb ==> #[trigger] tab_has_to(
                    *g,
                    c@,
                    t@,
                    c2,
                    g.nodes@[c2].inputs@.len() as int,
                    0,
                ),
            g1 == g.den() && cert == cert_den(c@),
        decreases c@.len() - cb,
    {
        let ghost t0 = t@;
        match record_consumer_slices(g, c, cb, &mut t) {
            Ok(m) => {
                *steps = sat_add(*steps, m);
            },
            Err(e) => {
                return Err(e);
            },
        }
        proof {
            assert forall|c2: int| 0 <= c2 < cb + 1 implies #[trigger] tab_has_to(
                *g,
                c@,
                t@,
                c2,
                g.nodes@[c2].inputs@.len() as int,
                0,
            ) by {
                if c2 < cb {
                    lemma_has_grows(*g, c@, t0, t@, c2, g.nodes@[c2].inputs@.len() as int, 0);
                }
            }
        }
        cb += 1;
    }
    proof {
        assert(g.nodes@.len() == g.nodes.len());
        lemma_table_done(*g, c@, t@);
    }
    Ok(t)
}

// ---------------------------------------------------------------- Slice expansions
/// A use of a slice op of `n` divides `n`'s length exactly, by a positive extent
/// (`slice_lens_exact`, `rewrite_ok`).
pub(crate) proof fn lemma_use_exact(
    g1: OperatorGraph,
    cert: RewriteCert,
    u: (GraphNodeId, int, int),
    n: GraphNodeId,
    o: OpId,
    t: StepId,
)
    requires
        admissible_data(g1, cert),
        slice_use(g1, cert, u.0, u.1, u.2, n, o),
    ensures
        ({
            let rw = rewrite_of(cert, u.0);
            &&& rw is Partition
            &&& rw->Partition_extent > 0
            &&& 0 <= u.2 < rw->Partition_parts.len()
            &&& (((g1.lens)(ValueId { step: t, node: n }) * rw->Partition_parts[u.2].len()) as int)
                % (rw->Partition_extent as int) == 0
        }),
{
    reveal(slice_lens_exact);
    reveal(admissible_data);
    reveal(rewrite_ok);
    reveal(slice_use);
    reveal(part_ops_listed);
    reveal(slice_ops_listed);
    let (cn, i, k) = u;
    let po = partition_ops_of(g1, cert, cn)->Some_0;
    assert(cert.rewrites.contains_key(cn));
    let rw = cert.rewrites[cn];
    assert(rewrite_ok(g1, cn, rw));
    let (axis, extent, parts) = (rw->Partition_axis, rw->Partition_extent, rw->Partition_parts);
    assert(part_ops(g1, cn, axis, extent, parts) == Some(po));
    assert(part_ops_listed(g1, g1.nodes[cn].op, axis, extent, parts, g1.nodes[cn].inputs.len()));
    assert(po.in_axes[i] is Some);
    assert(slice_ops_listed(g1, po.in_slices[i], parts.len()));
    assert(src_len(g1, cn, t, i) == (g1.lens)(ValueId { step: t, node: n }));
    assert(parts[k] == parts[k]);
}

/// **A slice node's length**: `full * w / e` for the fraction `(w, e)` of any of its uses (all
/// agree).
pub(crate) proof fn lemma_slice_len(
    g: GraphData,
    c: Seq<RewriteData>,
    b: nat,
    o: nat,
    w: u64,
    e: u64,
    full: u64,
)
    requires
        b <= u64::MAX,
        admissible_data(g.den(), cert_den(c)),
        entry_used(g, c, b as int, o as int, w, e),
        full as nat == (g.den().lens)(
            ValueId { step: StepId(0), node: GraphNodeId { base: b, sub: 0 } },
        ),
        forall|t: StepId|
            (g.den().lens)(ValueId { step: t, node: GraphNodeId { base: b, sub: 0 } })
                == full as nat,
    ensures
        e > 0,
        forall|t: StepId|
            #![trigger (derive(g.den(), cert_den(c)).lens)(ValueId { step: t, node: slice_id(cert_den(c), GraphNodeId { base: b, sub: 0 }, OpId(o)) })]
            (derive(g.den(), cert_den(c)).lens)(
                ValueId {
                    step: t,
                    node: slice_id(cert_den(c), GraphNodeId { base: b, sub: 0 }, OpId(o)),
                },
            ) == (full as nat * w as nat / e as nat) as nat,
{
    reveal(slice_lens_agree);
    reveal(GraphData::den);
    reveal(RewriteData::den);
    reveal(admissible_data);
    reveal(slice_use);
    reveal(slice_wanted);
    reveal(derive);
    reveal(added_len);
    let (g1, cert) = (g.den(), cert_den(c));
    let n = GraphNodeId { base: b, sub: 0 };
    assert(reference_node_id(b as u64) == n);
    let (c1, i1, k1) = choose|cn: GraphNodeId, i: int, k: int| #[trigger]
        slice_use(g1, cert, cn, i, k, reference_node_id(b as u64), OpId(o as nat)) && rewrite_of(
            cert,
            cn,
        )->Partition_parts[k].len() == w as nat && rewrite_of(cert, cn)->Partition_extent
            == e as nat;
    lemma_use_exact(g1, cert, (c1, i1, k1), n, OpId(o), StepId(0));
    reveal(expand_len);
    assert forall|t: StepId|
        #![trigger (derive(g1, cert).lens)(ValueId { step: t, node: slice_id(cert, n, OpId(o)) })]
        (derive(g1, cert).lens)(ValueId { step: t, node: slice_id(cert, n, OpId(o)) }) == (
        full as nat * w as nat / e as nat) as nat by {
        let m = slice_id(cert, n, OpId(o));
        let id = ValueId { step: t, node: m };
        assert(base_id(m) == n);
        assert(slice_op_of(cert, n, m) == OpId(o));
        assert(slice_wanted(g1, cert, n, OpId(o)));
        let (c2, i2, k2) = choose|cn: GraphNodeId, i: int, k: int|
            slice_use(g1, cert, cn, i, k, n, OpId(o));
        lemma_use_exact(g1, cert, (c2, i2, k2), n, OpId(o), t);
        lemma_use_exact(g1, cert, (c1, i1, k1), n, OpId(o), t);
        let (p2, e2) = (
            rewrite_of(cert, c2)->Partition_parts[k2].len(),
            rewrite_of(cert, c2)->Partition_extent,
        );
        assert(slice_use(g1, cert, c1, i1, k1, n, OpId(o)) && slice_use(
            g1,
            cert,
            c2,
            i2,
            k2,
            n,
            OpId(o),
        ));
        assert(w as nat * e2 == p2 * e as nat);
        // The two fractions of `full` agree (`p1 / e1 == p2 / e2`, both exact).
        assert((full as nat * w as nat) / (e as nat) == (full as nat * p2) / e2) by {
            let (f, p1, e1, p2i, e2i) = (full as int, w as int, e as int, p2 as int, e2 as int);
            let (a, c) = (f * p1, f * p2i);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a, e1);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(c, e2i);
            let (q1, q2) = (a / e1, c / e2i);
            assert(a == e1 * q1);
            assert(c == e2i * q2);
            // a e2 = f (p1 e2) = f (p2 e1) = c e1.
            assert(p1 * e2i == p2i * e1) by {
                vstd::arithmetic::mul::lemma_mul_is_commutative(p2i, e1);
            }
            vstd::arithmetic::mul::lemma_mul_is_associative(f, p1, e2i);
            vstd::arithmetic::mul::lemma_mul_is_associative(f, p2i, e1);
            assert(a * e2i == c * e1);
            // a e2 = (e1 e2) q1 and c e1 = (e1 e2) q2.
            let m = e1 * e2i;
            vstd::arithmetic::mul::lemma_mul_is_associative(e1, q1, e2i);
            vstd::arithmetic::mul::lemma_mul_is_commutative(q1, e2i);
            vstd::arithmetic::mul::lemma_mul_is_associative(e1, e2i, q1);
            assert(a * e2i == m * q1);
            vstd::arithmetic::mul::lemma_mul_is_associative(e2i, q2, e1);
            vstd::arithmetic::mul::lemma_mul_is_commutative(q2, e1);
            vstd::arithmetic::mul::lemma_mul_is_associative(e2i, e1, q2);
            vstd::arithmetic::mul::lemma_mul_is_commutative(e2i, e1);
            assert(c * e1 == m * q2);
            vstd::arithmetic::mul::lemma_mul_strictly_positive(e1, e2i);
            vstd::arithmetic::mul::lemma_mul_equality_converse(m, q1, q2);
            assert(q1 == q2);
        }
        assert(expand_len(g1, cert, id) == (full as nat * p2 / e2) as nat);
        lemma_admissible_rewrites_ok(g1, cert);
        lemma_slice_sub_len(g1, cert, id);
    }
}

/// One slice node of base `b`: sub `sub`, node `x`, length `len`.
pub(crate) open spec fn slice_entry_ok(
    g: GraphData,
    c: Seq<RewriteData>,
    b: nat,
    sub: nat,
    x: NodeData,
    len: u64,
) -> bool {
    let (g1, cert, n) = (g.den(), cert_den(c), GraphNodeId { base: b, sub: 0 });
    let m = nid(b, sub);
    &&& is_slice_node(g1, cert, n, m)
    &&& expand(g1, cert, n).contains_key(m) && x.den() == expand(g1, cert, n)[m]
    &&& forall|t: StepId|
        #![trigger (derive(g1, cert).lens)(ValueId { step: t, node: m })]
        (derive(g1, cert).lens)(ValueId { step: t, node: m }) == len as nat
}

/// A slice node is `expand`'s at its id.
pub(crate) proof fn lemma_slice_expand(
    g1: OperatorGraph,
    cert: RewriteCert,
    n: GraphNodeId,
    m: GraphNodeId,
)
    requires
        admissible_data(g1, cert),
        is_slice_node(g1, cert, n, m),
        n.sub == 0,
    ensures
        expand(g1, cert, n).contains_key(m),
        expand(g1, cert, n)[m] == slice_node(n, slice_op_of(cert, n, m)),
{
    reveal(is_slice_node);
    reveal(expand);
    lemma_admissible_rewrites_ok(g1, cert);
    if expand_base(g1, cert, n).contains_key(m) {
        lemma_base_subs(g1, cert, n, m);
    }
}

/// A listed slice op's entry is right: in `expand`, the slice node, `full * w / e` long.
pub(crate) proof fn lemma_slice_entry(
    g: GraphData,
    c: Seq<RewriteData>,
    t: Seq<NodeFractions>,
    at: (nat, nat, nat),
    ent: (NodeData, u64),
    full: u64,
    f: (u64, u64),
)
    requires
        slice_table_ok(g, c, t),
        admissible_data(g.den(), cert_den(c)),
        at.0 < g.nodes@.len(),
        g.nodes@.len() <= usize::MAX,
        tab_at(t, at.0 as int, at.1 as int) == Some((f.0, f.1)),
        at.2 == rewrite_sub_count(cert_den(c), GraphNodeId { base: at.0, sub: 0 }) + 1 + at.1,
        full as nat == (g.den().lens)(
            ValueId { step: StepId(0), node: GraphNodeId { base: at.0, sub: 0 } },
        ),
        forall|t2: StepId|
            (g.den().lens)(ValueId { step: t2, node: GraphNodeId { base: at.0, sub: 0 } })
                == full as nat,
        ent.0.den() == slice_node(GraphNodeId { base: at.0, sub: 0 }, OpId(at.1)),
        ent.1 as nat == (full as nat * f.0 as nat / f.1 as nat) as nat,
    ensures
        slice_entry_ok(g, c, at.0, at.2, ent.0, ent.1),
{
    reveal(GraphData::den);
    reveal(RewriteData::den);
    reveal(admissible_data);
    reveal(slice_wanted);
    reveal(is_slice_node);
    let (b, o, sub) = at;
    let (x, len) = ent;
    let (w, e) = f;
    let (g1, cert, n) = (g.den(), cert_den(c), GraphNodeId { base: b, sub: 0 });
    assert(b <= u64::MAX);
    assert(n == reference_node_id(b as u64));
    assert(entry_used(g, c, b as int, o as int, w, e));
    lemma_slice_len(g, c, b, o, w, e, full);
    let m = nid(b, sub);
    assert(m == slice_id(cert, n, OpId(o)));
    assert(slice_op_of(cert, n, m) == OpId(o));
    assert(slice_wanted(g1, cert, reference_node_id(b as u64), OpId(o)));
    assert(is_slice_node(g1, cert, n, m));
    lemma_slice_expand(g1, cert, n, m);
}

/// core's `slice_node`: op `o`, one input, `(b, 0)`'s full value at the current step.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the one input is built by push")]
pub(crate) fn build_slice_node(b: u64, o: u64) -> (x: NodeData)
    ensures
        x.den() == slice_node(GraphNodeId { base: b as nat, sub: 0 }, OpId(o as nat)),
{
    let mut ins: Vec<InputData> = Vec::new();
    ins.push(
        InputData {
            source: NodeIdData { base: NodeIx(b), sub: 0 },
            edge: 0,
            lo: 0,
            hi: Some(1),
            pick: PickData::Each,
        },
    );
    let x = NodeData { op: o, inputs: ins };
    assert(x.den().inputs =~= seq![
        Input { source: GraphNodeId { base: b as nat, sub: 0 }, window: now() },
    ]);
    x
}

/// The slice node of base `b` for listed slice op `o` (fraction `(w, e)`): sub `bc + 1 + o`, its
/// node and length.
pub(crate) fn build_slice_entry(
    g: &GraphData,
    c: &[RewriteData],
    t: &[NodeFractions],
    b: usize,
    o: usize,
    f: (u64, u64),
    bf: (u64, u64),
) -> (r: Result<(u64, NodeData, u64), GraphRefusal>)
    requires
        slice_table_ok(*g, c@, t@),
        admissible_data(g.den(), cert_den(c@)),
        b < g.nodes@.len(),
        tab_at(t@, b as int, o as int) == Some((f.0, f.1)),
        bf.0 as nat == rewrite_sub_count(cert_den(c@), GraphNodeId { base: b as nat, sub: 0 }),
        bf.1 as nat == (g.den().lens)(
            ValueId { step: StepId(0), node: GraphNodeId { base: b as nat, sub: 0 } },
        ),
        forall|t2: StepId|
            (g.den().lens)(ValueId { step: t2, node: GraphNodeId { base: b as nat, sub: 0 } })
                == bf.1 as nat,
    ensures
        r matches Ok((sub, x, len)) ==> sub as nat == bf.0 + 1 + o && slice_entry_ok(
            *g,
            c@,
            b as nat,
            sub as nat,
            x,
            len,
        ),
{
    let (w, e) = f;
    let (bc, full) = bf;
    let ghost (g1, cert) = (g.den(), cert_den(c@));
    let ghost n = GraphNodeId { base: b as nat, sub: 0 };
    if bc > u64::MAX - 1 || o as u64 > u64::MAX - 1 - bc {
        return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, b as u64));
    }
    let sub = bc + 1 + o as u64;
    proof {
        vstd::arithmetic::mul::lemma_mul_upper_bound(
            full as int,
            u64::MAX as int,
            w as int,
            u64::MAX as int,
        );
        assert((u64::MAX as int) * (u64::MAX as int) <= u128::MAX);
    }
    proof {
        // An admissible certificate's extents are positive (`slice_lens_exact`), so the fraction is
        // defined.
        assert(b as int <= u64::MAX);
        assert(entry_used(*g, c@, b as int, o as int, w, e));
        lemma_slice_len(*g, c@, b as nat, o as nat, w, e, full);
    }
    let v = (full as u128) * (w as u128) / (e as u128);
    if v > u64::MAX as u128 {
        return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, b as u64));
    }
    let x = build_slice_node(b as u64, o as u64);
    proof {
        assert(g.nodes@.len() == g.nodes.len());
        lemma_slice_entry(
            *g,
            c@,
            t@,
            (b as nat, o as nat, sub as nat),
            (x, v as u64),
            full,
            (w, e),
        );
    }
    Ok((sub, x, v as u64))
}

/// Sub `j` of base `b`'s expansion: present exactly when `expand` has it, equal to it, and its
/// length equals the derived length.
pub(crate) open spec fn expansion_at_ok(
    g: OperatorGraph,
    c: RewriteCert,
    b: nat,
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
    j: nat,
) -> bool {
    &&& (expansion[j as int] is Some <==> expand(g, c, nid(b, 0)).contains_key(nid(b, j)))
    &&& (expansion[j as int] matches Some(x) ==> x.den() == expand(g, c, nid(b, 0))[nid(b, j)])
    &&& forall|s: StepId| #[trigger]
        (derive(g, c).lens)(ValueId { step: s, node: nid(b, j) }) == lens[j as int] as nat
}

/// Every sub in the range `lo..hi` of base `b`'s expansion agrees with the expansion and derived
/// length.
pub(crate) open spec fn expansion_part_ok(
    g: OperatorGraph,
    c: RewriteCert,
    b: nat,
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
    lo: nat,
    hi: nat,
) -> bool {
    &&& lo <= hi <= expansion.len() && lens.len() == expansion.len()
    &&& forall|j: nat| lo <= j < hi ==> #[trigger] expansion_at_ok(g, c, b, expansion, lens, j)
}

/// `expansion_part_ok` is `derived::expansion_ok`, sub by sub.
pub(crate) proof fn lemma_expansion_ok(
    g: OperatorGraph,
    c: RewriteCert,
    b: nat,
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
    lo: nat,
    hi: nat,
)
    requires
        expansion_part_ok(g, c, b, expansion, lens, lo, hi),
    ensures
        expansion_ok(g, c, b, expansion, lens, lo, hi),
{
    reveal(expansion_ok);
    reveal(expansion_end);
    reveal(derive);
    assert forall|j: nat| #![trigger expansion[j as int]] lo <= j < hi implies {
        &&& (expansion[j as int] is Some <==> expand(g, c, nid(b, 0)).contains_key(nid(b, j)))
        &&& expansion[j as int] matches Some(x) ==> x.den() == expand(g, c, nid(b, 0))[nid(b, j)]
        &&& forall|s: StepId| #[trigger]
            (derive(g, c).lens)(ValueId { step: s, node: nid(b, j) }) == lens[j as int] as nat
    } by {
        assert(expansion_at_ok(g, c, b, expansion, lens, j));
    }
}

/// Past a base's own subs, a sub is in `expand` only as a wanted slice; an unwanted one has the
/// base's length.
pub(crate) proof fn lemma_gap(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId, j: nat)
    requires
        admissible_data(g1, cert),
        n.sub == 0,
        j > rewrite_sub_count(cert, n),
        !slice_wanted(g1, cert, n, slice_op_of(cert, n, nid(n.base, j))),
    ensures
        !expand(g1, cert, n).contains_key(nid(n.base, j)),
        forall|s: StepId|
            #![trigger (derive(g1, cert).lens)(ValueId { step: s, node: nid(n.base, j) })]
            (derive(g1, cert).lens)(ValueId { step: s, node: nid(n.base, j) }) == (g1.lens)(
                ValueId { step: s, node: n },
            ),
{
    reveal(slice_wanted);
    reveal(is_slice_node);
    reveal(derive);
    reveal(added_len);
    reveal(expand);
    reveal(expand_len);
    let m = nid(n.base, j);
    assert(base_id(m) == n);
    lemma_admissible_rewrites_ok(g1, cert);
    if expand_base(g1, cert, n).contains_key(m) {
        lemma_base_subs(g1, cert, n, m);
    }
    assert(!is_slice_node(g1, cert, n, m));
    assert forall|s: StepId|
        #![trigger (derive(g1, cert).lens)(ValueId { step: s, node: m })]
        (derive(g1, cert).lens)(ValueId { step: s, node: m }) == (g1.lens)(
            ValueId { step: s, node: n },
        ) by {
        lemma_slice_sub_len(g1, cert, ValueId { step: s, node: m });
    }
}

/// One sub `j` of an expansion, as an entry and a length: present exactly when `expand` has it,
/// equal to it, derive's length.
pub(crate) open spec fn sub_ok(
    g: OperatorGraph,
    c: RewriteCert,
    b: nat,
    j: nat,
    ent: Option<NodeData>,
    len: u64,
) -> bool {
    &&& (ent is Some <==> expand(g, c, nid(b, 0)).contains_key(nid(b, j)))
    &&& (ent matches Some(x) ==> x.den() == expand(g, c, nid(b, 0))[nid(b, j)])
    &&& forall|s: StepId| #[trigger]
        (derive(g, c).lens)(ValueId { step: s, node: nid(b, j) }) == len as nat
}

/// Slice op `o` of base `b`: its slice node and length, or `None` and the base's length where no
/// consumer reads it.
pub(crate) fn build_slice_or_gap(
    g: &GraphData,
    c: &[RewriteData],
    t: &[NodeFractions],
    b: usize,
    o: usize,
    bc: u64,
    full: u64,
) -> (r: Result<(Option<NodeData>, u64), GraphRefusal>)
    requires
        slice_table_ok(*g, c@, t@),
        admissible_data(g.den(), cert_den(c@)),
        b < g.nodes@.len(),
        o < t@[b as int].ops@.len(),
        bc as nat == rewrite_sub_count(cert_den(c@), GraphNodeId { base: b as nat, sub: 0 }),
        full as nat == (g.den().lens)(
            ValueId { step: StepId(0), node: GraphNodeId { base: b as nat, sub: 0 } },
        ),
        forall|t2: StepId|
            (g.den().lens)(ValueId { step: t2, node: GraphNodeId { base: b as nat, sub: 0 } })
                == full as nat,
    ensures
        r matches Ok((ent, len)) ==> sub_ok(
            g.den(),
            cert_den(c@),
            b as nat,
            (bc + 1 + o) as nat,
            ent,
            len,
        ),
{
    let ghost (g1, cert) = (g.den(), cert_den(c@));
    let ghost n = GraphNodeId { base: b as nat, sub: 0 };
    let ghost j: nat = (bc + 1 + o) as nat;
    assert(n == reference_node_id(b as u64) && nid(b as nat, 0) == n);
    match t[b].ops[o] {
        Some((w, e)) => {
            assert(tab_at(t@, b as int, o as int) == Some((w, e)));
            let (sub, x, len) = match build_slice_entry(g, c, t, b, o, (w, e), (bc, full)) {
                Ok(v) => v,
                Err(e) => {
                    return Err(e);
                },
            };
            proof {
                assert(sub as nat == j);
                assert(slice_entry_ok(*g, c@, b as nat, sub as nat, x, len));
            }
            Ok((Some(x), len))
        },
        None => {
            proof {
                let m = nid(b as nat, j);
                assert(slice_op_of(cert, n, m) == OpId(o as nat));
                assert(tab_at(t@, b as int, o as int) is None);
                assert(!slice_wanted(g1, cert, reference_node_id(b as u64), OpId(o as nat)));
                lemma_gap(g1, cert, n, j);
            }
            Ok((None, full))
        },
    }
}

/// The length of base `b`'s own values.
pub(crate) fn own_len(g: &GraphData, b: usize) -> (full: u64)
    ensures
        full == if b < g.lens@.len() {
            g.lens@[b as int]
        } else {
            0
        },
{
    if b < g.lens.len() {
        g.lens[b]
    } else {
        0
    }
}

/// **The slice expansions of base `b`**, whatever its rewrite, appended after its own
/// `rewrite_sub_count + 1` subs: for each slice op up to the last one some consumer reads, its
/// slice node (or `None` where none reads it) and its length.
pub(crate) fn append_slices(
    g: &GraphData,
    c: &[RewriteData],
    t: &[NodeFractions],
    b: usize,
    expansion: Places<Option<NodeData>>,
    lens: Places<u64>,
) -> (r: Result<(Places<Option<NodeData>>, Places<u64>), GraphRefusal>)
    requires
        slice_table_ok(*g, c@, t@),
        admissible_data(g.den(), cert_den(c@)),
        b < g.nodes@.len(),
        expansion.rest() is None,
        expansion@.len() == rewrite_sub_count(cert_den(c@), GraphNodeId { base: b as nat, sub: 0 })
            + 1,
        lens@.len() == expansion@.len(),
    ensures
        r matches Ok(r) ==> {
            &&& r.0@.len() >= expansion@.len()
            &&& forall|j: int|
                0 <= j < expansion@.len() ==> r.0@[j] == expansion@[j] && r.1@[j] == lens@[j]
            &&& expansion_ok(
                g.den(),
                cert_den(c@),
                b as nat,
                r.0@,
                r.1@,
                expansion@.len() as nat,
                r.0@.len() as nat,
            )
            &&& expansion_end(g.den(), cert_den(c@), b as nat, r.0@.len() as nat)
        },
{
    let ghost (g1, cert) = (g.den(), cert_den(c@));
    let ghost n = GraphNodeId { base: b as nat, sub: 0 };
    let ghost (expansion0, lens0) = (expansion@, lens@);
    let (mut expansion, mut lens) = (expansion, lens);
    let bn = NodeIdData { base: NodeIx(b as u64), sub: 0 };
    assert(bn.den() == n && n == reference_node_id(b as u64));
    let bc = count_rewrite_subs(c, &bn);
    if bc == u64::MAX || expansion.len() != bc + 1 {
        return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, b as u64));
    }
    let full = own_len(g, b);
    assert forall|t2: StepId| (g1.lens)(ValueId { step: t2, node: n }) == full as nat by {
        lemma_g_lens(*g, ValueId { step: t2, node: n });
    }
    let tb = &t[b].ops;
    let mut o: usize = 0;
    while o < tb.len()
        invariant
            expansion.rest() is None,
            slice_table_ok(*g, c@, t@),
            admissible_data(g1, cert),
            b < g.nodes@.len(),
            tb@ == t@[b as int].ops@,
            o <= tb@.len(),
            bc as nat == rewrite_sub_count(cert, n),
            full as nat == (g1.lens)(ValueId { step: StepId(0), node: n }),
            forall|t2: StepId| (g1.lens)(ValueId { step: t2, node: n }) == full as nat,
            expansion@.len() == bc + 1 + o && lens@.len() == expansion@.len(),
            expansion0.len() == bc + 1,
            forall|j: int|
                0 <= j < expansion0.len() ==> expansion@[j] == expansion0[j] && lens@[j]
                    == lens0[j],
            forall|j: nat|
                bc + 1 <= j < expansion@.len() ==> #[trigger] expansion_at_ok(
                    g1,
                    cert,
                    b as nat,
                    expansion@,
                    lens@,
                    j,
                ),
            g1 == g.den() && cert == cert_den(c@) && n == reference_node_id(b as u64),
        decreases tb@.len() - o,
    {
        let ghost (r1, l1) = (expansion@, lens@);
        let ghost j: nat = (bc + 1 + o) as nat;
        let (ent, len) = match build_slice_or_gap(g, c, t, b, o, bc, full) {
            Ok(v) => v,
            Err(e) => {
                return Err(e);
            },
        };
        // A sub without a node is counted and not kept.
        let kept = match ent {
            Some(x) => expansion.push(Some(x)),
            None => expansion.skip(),
        };
        let told = if len == lens.usual() {
            lens.skip()
        } else {
            lens.push(len)
        };
        let (Some(kept), Some(told)) = (kept, told) else {
            return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, b as u64));
        };
        (expansion, lens) = (kept, told);
        proof {
            assert(expansion@[j as int] == ent && lens@[j as int] == len);
            assert(expansion_at_ok(g1, cert, b as nat, expansion@, lens@, j));
        }
        proof {
            assert forall|j2: nat|
                bc + 1 <= j2 < expansion@.len() implies #[trigger] expansion_at_ok(
                g1,
                cert,
                b as nat,
                expansion@,
                lens@,
                j2,
            ) by {
                if j2 < r1.len() {
                    assert(expansion@[j2 as int] == r1[j2 as int] && lens@[j2 as int]
                        == l1[j2 as int]);
                    assert(expansion_at_ok(g1, cert, b as nat, r1, l1, j2));
                }
            }
        }
        o += 1;
    }
    proof {
        assert forall|j: nat| j >= expansion@.len() implies !#[trigger] expand(
            g1,
            cert,
            nid(b as nat, 0),
        ).contains_key(nid(b as nat, j)) by {
            let o2 = (j - bc - 1) as int;
            assert(nid(b as nat, 0) == n);
            assert(slice_op_of(cert, n, nid(b as nat, j)) == OpId(o2 as nat));
            assert(tab_at(t@, b as int, o2) is None);
            lemma_gap(g1, cert, n, j);
        }
        assert(expansion_end(g1, cert, b as nat, expansion@.len() as nat)) by {
            reveal(expansion_end);
        }
    }
    proof {
        lemma_expansion_ok(
            g1,
            cert,
            b as nat,
            expansion@,
            lens@,
            expansion0.len() as nat,
            expansion@.len() as nat,
        );
    }
    Ok((expansion, lens))
}

} // verus!
