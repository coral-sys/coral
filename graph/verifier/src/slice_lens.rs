//! The lengths of slices, for the whole certificate: with `check_slices` passed for every split
//! node, two clauses of the core's `admissible_data` hold (`lemma_slices`). A slice's length is
//! never rounded (`slice_lens_exact`), and every use of one slice operation takes the same fraction
//! of its source (`slice_lens_agree`).
//!
//! One pass over the certificate. For the second clause it keeps, by slice operation, the first
//! fraction it met, as (indices, extent), and every later use must equal it, so no two uses are
//! compared with each other. The work is one step for each part of each sliced input of each split
//! node.
//!
//! Sound, not exact. Refused although the core allows them:
//! - one slice operation that takes different fractions of two different sources (give each
//!   fraction its own operation);
//! - the same when one use reads the producer's own parts, which makes no slice.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use crate::model_graph::refuse_node;
use coral_graph_ir::parts::*;
use coral_graph_ir::refusal::*;
use coral_graph_ir::steps::count;
use crate::split::*;
use coral_math::index::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the pass establishes, over
// the data
/// The fraction each slice op takes, where one is known: (indices, extent).
pub(crate) type Seen = Seq<Option<(u64, u64)>>;

/// Taking `w` of `e` is the fraction recorded for slice op `o`.
pub(crate) open spec fn use_fits(seen: Seen, o: u64, w: int, e: int) -> bool {
    o < seen.len() && match seen[o as int] {
        Some(x) => x.1 > 0 && w * x.1 == x.0 * e,
        None => false,
    }
}

/// Recorded fractions stay.
pub(crate) open spec fn seen_grows(s: Seen, t: Seen) -> bool {
    s.len() == t.len() && forall|o: int|
        0 <= o < s.len() && #[trigger] s[o] is Some ==> t[o] == s[o]
}

/// The element count of an input's source.
pub(crate) open spec fn len_at(g: GraphData, s: NodeIdData) -> int {
    if s.base.0 < g.lens@.len() {
        g.lens@[s.base.0 as int] as int
    } else {
        0
    }
}

/// A split, as its slices are checked: its parts, their extent, and its use of the parts table.
pub(crate) ghost struct Cut {
    pub(crate) parts: Seq<IntervalsData>,
    pub(crate) extent: int,
    pub(crate) part_use: PartUseData,
}

/// Input `i` (read as `inp`), if the use reads it along an axis, has no rounded slice.
pub(crate) open spec fn exact_ok(g: GraphData, inp: InputData, cut: Cut, i: int) -> bool {
    i < cut.part_use.in_axes@.len() && cut.part_use.in_axes@[i] is Some ==> forall|k: int|
        0 <= k < cut.parts.len() ==> (len_at(g, inp.source) * #[trigger] width(cut.parts, k))
            % cut.extent == 0
}

/// Input `i`, if the use reads it through slice operations, has one operation a part, and each
/// takes its recorded fraction.
pub(crate) open spec fn slices_fit(cut: Cut, i: int, seen: Seen) -> bool {
    i < cut.part_use.in_slices@.len() ==> match cut.part_use.in_slices@[i] {
        Some(ops) => {
            &&& ops.ops@.len() == cut.parts.len()
            &&& forall|k: int|
                0 <= k < cut.parts.len() ==> use_fits(
                    seen,
                    #[trigger] ops.ops@[k],
                    width(cut.parts, k),
                    cut.extent,
                )
        },
        None => true,
    }
}

pub(crate) open spec fn input_ok(
    g: GraphData,
    inp: InputData,
    cut: Cut,
    i: int,
    seen: Seen,
) -> bool {
    exact_ok(g, inp, cut, i) && slices_fit(cut, i, seen)
}

/// Use `h` is the one the core looks up for node `b`'s split, and every input of `b` passes under
/// it.
pub(crate) open spec fn entry_ok(
    g: GraphData,
    c: Seq<RewriteData>,
    b: int,
    h: int,
    seen: Seen,
) -> bool {
    c[b] matches RewriteData::Partition { axis, extent, parts } ==> {
        &&& split_use(g, b, axis.den(), extent, parts@, h)
        &&& forall|i: int|
            0 <= i < g.nodes@[b].inputs@.len() ==> input_ok(
                g,
                #[trigger] g.nodes@[b].inputs@[i],
                Cut { parts: parts@, extent: extent as int, part_use: g.parts@[h] },
                i,
                seen,
            )
    }
}

/// Node `b`'s split, if it is one, passes.
pub(crate) open spec fn split_ok(g: GraphData, c: Seq<RewriteData>, b: int, seen: Seen) -> bool {
    c[b] is Partition ==> exists|h: int| #[trigger] entry_ok(g, c, b, h, seen)
}

proof fn lemma_slices_grow(cut: Cut, i: int, s: Seen, t: Seen)
    requires
        slices_fit(cut, i, s),
        seen_grows(s, t),
        0 <= i,
    ensures
        slices_fit(cut, i, t),
{
    if i < cut.part_use.in_slices@.len() && cut.part_use.in_slices@[i] is Some {
        let ops = cut.part_use.in_slices@[i]->Some_0.ops;
        assert forall|k: int| 0 <= k < cut.parts.len() implies use_fits(
            t,
            #[trigger] ops@[k],
            width(cut.parts, k),
            cut.extent,
        ) by {
            assert(use_fits(s, ops@[k], width(cut.parts, k), cut.extent));
            assert(s[ops@[k] as int] is Some);
        }
    }
}

pub(crate) proof fn lemma_split_grows(g: GraphData, c: Seq<RewriteData>, b: int, s: Seen, t: Seen)
    requires
        split_ok(g, c, b, s),
        seen_grows(s, t),
    ensures
        split_ok(g, c, b, t),
{
    if let RewriteData::Partition { axis: _, extent, parts } = c[b] {
        let h = choose|h: int| #[trigger] entry_ok(g, c, b, h, s);
        let cut = Cut { parts: parts@, extent: extent as int, part_use: g.parts@[h] };
        assert(entry_ok(g, c, b, h, t)) by {
            assert forall|i: int| 0 <= i < g.nodes@[b].inputs@.len() implies input_ok(
                g,
                #[trigger] g.nodes@[b].inputs@[i],
                cut,
                i,
                t,
            ) by {
                assert(input_ok(g, g.nodes@[b].inputs@[i], cut, i, s));
                lemma_slices_grow(cut, i, s, t);
            }
        }
    }
}

// ---------------------------------------------------------------- From the data to the core's
// clauses
/// A listed node of the certificate and the graph, as the data has it.
proof fn lemma_at(g: GraphData, c: Seq<RewriteData>, n: GraphNodeId)
    requires
        c.len() <= g.nodes@.len(),
        cert_den(c).rewrites.contains_key(n),
    ensures
        n.sub == 0 && n.base < c.len(),
        cert_den(c).rewrites[n] == c[n.base as int].den(),
        g.den().nodes[n] == g.nodes@[n.base as int].den(),
        g.den().nodes[n].op == OpId(g.nodes@[n.base as int].op as nat),
        g.den().nodes[n].inputs.len() == g.nodes@[n.base as int].inputs@.len(),
{
    reveal(GraphData::den);
}

/// One input of one partitioned node: its slices are exact.
proof fn lemma_input(
    g: GraphData,
    c: Seq<RewriteData>,
    n: GraphNodeId,
    h: int,
    seen: Seen,
    i: int,
    k: int,
)
    requires
        c.len() <= g.nodes@.len(),
        cert_den(c).rewrites.contains_key(n),
        c[n.base as int] is Partition,
        entry_ok(g, c, n.base as int, h, seen),
        0 <= i < g.den().nodes[n].inputs.len(),
        0 <= k < c[n.base as int]->Partition_parts@.len(),
    ensures
        i < g.parts@[h].den().in_axes.len() && g.parts@[h].den().in_axes[i] is Some ==> forall|
            s: StepId,
        |
            ((#[trigger] src_len(g.den(), n, s, i) * parts_den(
                c[n.base as int]->Partition_parts@,
            )[k].len()) as int) % (c[n.base as int]->Partition_extent as int) == 0,
{
    reveal(GraphData::den);
    lemma_at(g, c, n);
    let (b, q) = (n.base as int, g.parts@[h]);
    let (parts, extent) = (c[b]->Partition_parts@, c[b]->Partition_extent as int);
    let inp = g.nodes@[b].inputs@[i];
    assert(g.den().nodes[n].inputs[i] == inp.den());
    assert(g.den().nodes[n].inputs[i].source == inp.source.den());
    let cut = Cut { parts, extent, part_use: q };
    assert(input_ok(g, inp, cut, i, seen));
    assert(exact_ok(g, inp, cut, i) && slices_fit(cut, i, seen));
    lemma_part_len(parts, extent, k);
    assert forall|s: StepId| #[trigger] src_len(g.den(), n, s, i) == len_at(g, inp.source) by {}
    if i < q.in_axes@.len() {
        assert(q.den().in_axes[i] == opt_axis(q.in_axes@[i]));
        if q.in_axes@[i] is Some {
            assert((len_at(g, inp.source) * width(cut.parts, k)) % cut.extent == 0);
        }
    }
}

/// A slice use found by the core takes the fraction recorded for its op.
proof fn lemma_use(
    g: GraphData,
    c: Seq<RewriteData>,
    seen: Seen,
    n: GraphNodeId,
    i: int,
    k: int,
    o: OpId,
)
    requires
        c.len() <= g.nodes@.len(),
        forall|b: int| 0 <= b < c.len() ==> #[trigger] split_ok(g, c, b, seen),
        slice_use(g.den(), cert_den(c), n, i, k, g.den().nodes[n].inputs[i].source, o),
    ensures
        o.0 < seen.len() && seen[o.0 as int] is Some && seen[o.0 as int]->Some_0.1 > 0,
        rewrite_of(cert_den(c), n) is Partition,
        rewrite_of(cert_den(c), n)->Partition_parts[k].len() * seen[o.0 as int]->Some_0.1
            == seen[o.0 as int]->Some_0.0 * rewrite_of(cert_den(c), n)->Partition_extent,
{
    reveal(slice_use);
    reveal(GraphData::den);
    reveal(RewriteData::den);
    let cert = cert_den(c);
    assert(cert.rewrites.contains_key(n));
    lemma_at(g, c, n);
    let b = n.base as int;
    assert(split_ok(g, c, b, seen));
    assert(c[b] is Partition);
    let (parts, extent) = (c[b]->Partition_parts@, c[b]->Partition_extent as int);
    let h = choose|h: int| #[trigger] entry_ok(g, c, b, h, seen);
    let q = g.parts@[h];
    assert(partition_ops_of(g.den(), cert, n) == Some(q.den()));
    let inp = g.nodes@[b].inputs@[i];
    assert(input_ok(g, inp, Cut { parts, extent, part_use: q }, i, seen));
    assert(q.den().in_slices[i] == opt_ops(q.in_slices@[i]));
    let ops = q.in_slices@[i]->Some_0.ops;
    assert(ops_den(ops@)[k] == OpId(ops@[k] as nat));
    assert(use_fits(seen, ops@[k], width(parts, k), extent));
    lemma_part_len(parts, extent, k);
}

/// **If every rewrite passes with one record of fractions, the core's two slice clauses hold.**
pub(crate) proof fn lemma_slices(g: GraphData, c: Seq<RewriteData>, seen: Seen)
    requires
        c.len() <= g.nodes@.len(),
        forall|b: int| 0 <= b < c.len() ==> #[trigger] split_ok(g, c, b, seen),
    ensures
        slice_lens_exact(g.den(), cert_den(c)),
        slice_lens_agree(g.den(), cert_den(c)),
{
    reveal(slice_lens_exact);
    reveal(slice_lens_agree);
    reveal(RewriteData::den);
    let (g1, cert) = (g.den(), cert_den(c));
    assert forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) implies match cert.rewrites[n] {
        Rewrite::Partition { axis, extent, parts } => extent > 0 && match (g1.laws.partition)(
            g1.nodes[n].op,
            axis,
            extent,
            parts,
        ) {
            Some(po) => forall|s: StepId, i: int, k: int|
                #![trigger po.in_axes[i], parts[k], src_len(g1, n, s, i)]
                0 <= i < po.in_axes.len() && po.in_axes[i] is Some && 0 <= k < parts.len() && i
                    < g1.nodes[n].inputs.len() ==> ((src_len(g1, n, s, i) * parts[k].len()) as int)
                    % (extent as int) == 0,
            None => false,
        },
        _ => true,
    } by {
        lemma_at(g, c, n);
        let b = n.base as int;
        assert(split_ok(g, c, b, seen));
        if c[b] is Partition {
            let (parts, extent) = (c[b]->Partition_parts@, c[b]->Partition_extent as int);
            let h = choose|h: int| #[trigger] entry_ok(g, c, b, h, seen);
            let po = g.parts@[h].den();
            lemma_canon_pos(parts, extent);
            assert forall|s: StepId, i: int, k: int|
                #![trigger po.in_axes[i], parts_den(parts)[k], src_len(g1, n, s, i)]
                0 <= i < po.in_axes.len() && po.in_axes[i] is Some && 0 <= k < parts_den(
                    parts,
                ).len() && i < g1.nodes[n].inputs.len() implies ((src_len(g1, n, s, i) * parts_den(
                parts,
            )[k].len()) as int) % extent == 0 by {
                lemma_input(g, c, n, h, seen, i, k);
            }
        }
    }
    assert forall|
        c1: GraphNodeId,
        i1: int,
        k1: int,
        c2: GraphNodeId,
        i2: int,
        k2: int,
        s: GraphNodeId,
        o: OpId,
    |
        #![trigger slice_use(g1, cert, c1, i1, k1, s, o), slice_use(g1, cert, c2, i2, k2, s, o)]
        slice_use(g1, cert, c1, i1, k1, s, o) && slice_use(
            g1,
            cert,
            c2,
            i2,
            k2,
            s,
            o,
        ) implies rewrite_of(cert, c1)->Partition_parts[k1].len() * rewrite_of(
        cert,
        c2,
    )->Partition_extent == rewrite_of(cert, c2)->Partition_parts[k2].len() * rewrite_of(
        cert,
        c1,
    )->Partition_extent by {
        assert(s == g1.nodes[c1].inputs[i1].source && s == g1.nodes[c2].inputs[i2].source) by {
            reveal(slice_use);
        }
        lemma_use(g, c, seen, c1, i1, k1, o);
        lemma_use(g, c, seen, c2, i2, k2, o);
        let x = seen[o.0 as int]->Some_0;
        let (r1, r2) = (rewrite_of(cert, c1), rewrite_of(cert, c2));
        lemma_same_fraction(
            r1->Partition_parts[k1].len() as int,
            r1->Partition_extent as int,
            r2->Partition_parts[k2].len() as int,
            r2->Partition_extent as int,
            x.0 as int,
            x.1 as int,
        );
    }
}

// ---------------------------------------------------------------- Executable
/// `a * b` does not overflow.
fn mul(a: u64, b: u64) -> (r: u128)
    ensures
        r == a * b,
{
    proof {
        lemma_mul_inequality(a as int, u64::MAX as int, b as int);
        lemma_mul_inequality(b as int, u64::MAX as int, u64::MAX as int);
        lemma_mul_is_commutative(b as int, u64::MAX as int);
    }
    a as u128 * b as u128
}

/// Every slice of a value of `len` elements is exact.
fn check_slices_exact(len: u64, parts: &[IntervalsData], extent: u64, steps: &mut u64) -> (r: bool)
    requires
        parts_canonical(parts@, extent as int),
    ensures
        r ==> forall|k: int|
            0 <= k < parts@.len() ==> (len * #[trigger] width(parts@, k)) % (extent as int) == 0,
{
    proof {
        lemma_canon_pos(parts@, extent as int);
    }
    let mut k: usize = 0;
    while k < parts.len()
        invariant
            parts_canonical(parts@, extent as int),
            extent > 0,
            k <= parts@.len(),
            forall|j: int|
                0 <= j < k ==> (len * #[trigger] width(parts@, j)) % (extent as int) == 0,
        decreases parts@.len() - k,
    {
        count(steps, 1);
        proof {
            reveal(parts_canonical);
        }
        assert(parts@[k as int].ranges@.len() == 1);
        assert(part_lo(parts@, k as int) < part_hi(parts@, k as int));
        let (lo, hi) = parts[k].ranges[0];
        let rest = mul(len, hi - lo) % (extent as u128);
        if rest != 0 {
            return false;
        }
        assert(width(parts@, k as int) == hi - lo);
        k += 1;
    }
    true
}

/// Slice op `o` takes `w` of `e`: recorded at its first use, compared at every later one.
fn record_or_compare_fraction(
    seen: &mut Vec<Option<(u64, u64)>>,
    o: u64,
    w: u64,
    e: u64,
    steps: &mut u64,
) -> (r: bool)
    requires
        e > 0,
    ensures
        seen_grows(old(seen)@, final(seen)@),
        r ==> use_fits(final(seen)@, o, w as int, e as int),
{
    count(steps, 1);
    if o >= seen.len() as u64 {
        return false;
    }
    match seen[o as usize] {
        None => {
            seen.set(o as usize, Some((w, e)));
            true
        },
        Some((w0, e0)) => {
            let same = mul(w, e0) == mul(w0, e);
            e0 > 0 && same
        },
    }
}

/// One op per part, each taking its part's fraction.
fn check_slice_operators(
    ops: &[u64],
    parts: &[IntervalsData],
    extent: u64,
    seen: &mut Vec<Option<(u64, u64)>>,
    steps: &mut u64,
) -> (r: bool)
    requires
        parts_canonical(parts@, extent as int),
    ensures
        seen_grows(old(seen)@, final(seen)@),
        r ==> ops@.len() == parts@.len() && forall|k: int|
            0 <= k < parts@.len() ==> use_fits(
                final(seen)@,
                #[trigger] ops@[k],
                width(parts@, k),
                extent as int,
            ),
{
    if ops.len() != parts.len() {
        return false;
    }
    proof {
        lemma_canon_pos(parts@, extent as int);
    }
    let mut k: usize = 0;
    while k < parts.len()
        invariant
            parts_canonical(parts@, extent as int),
            extent > 0,
            ops@.len() == parts@.len(),
            k <= parts@.len(),
            seen_grows(old(seen)@, seen@),
            forall|j: int|
                0 <= j < k ==> use_fits(seen@, #[trigger] ops@[j], width(parts@, j), extent as int),
        decreases parts@.len() - k,
    {
        proof {
            reveal(parts_canonical);
        }
        assert(parts@[k as int].ranges@.len() == 1);
        assert(part_lo(parts@, k as int) < part_hi(parts@, k as int));
        let (lo, hi) = parts[k].ranges[0];
        let ghost s0 = seen@;
        if !record_or_compare_fraction(seen, ops[k], hi - lo, extent, steps) {
            return false;
        }
        proof {
            assert(width(parts@, k as int) == hi - lo);
            assert forall|j: int| 0 <= j < k implies use_fits(
                seen@,
                #[trigger] ops@[j],
                width(parts@, j),
                extent as int,
            ) by {
                assert(use_fits(s0, ops@[j], width(parts@, j), extent as int));
                assert(s0[ops@[j] as int] is Some);
            }
        }
        k += 1;
    }
    true
}

/// A split node, as its slices are checked: its parts and its use of the parts table.
pub(crate) struct Split<'a> {
    pub(crate) node: usize,
    pub(crate) extent: u64,
    pub(crate) parts: &'a [IntervalsData],
    pub(crate) part_use: &'a PartUseData,
}

impl Split<'_> {
    pub(crate) open spec fn cut(&self) -> Cut {
        Cut { parts: self.parts@, extent: self.extent as int, part_use: *self.part_use }
    }
}

/// Input `i` of a split node.
fn check_input(
    g: &GraphData,
    split: &Split,
    i: usize,
    seen: &mut Vec<Option<(u64, u64)>>,
    steps: &mut u64,
) -> (r: Result<(), GraphRefusal>)
    requires
        split.node < g.nodes@.len(),
        i < g.nodes@[split.node as int].inputs@.len(),
        parts_canonical(split.parts@, split.extent as int),
    ensures
        seen_grows(old(seen)@, final(seen)@),
        r is Ok ==> input_ok(
            *g,
            g.nodes@[split.node as int].inputs@[i as int],
            split.cut(),
            i as int,
            final(seen)@,
        ),
{
    count(steps, 1);
    let at = Some(NodeIx(split.node as u64));
    let (q, s) = (split.part_use, &g.nodes[split.node].inputs[i].source);
    if i < q.in_axes.len() && q.in_axes[i].is_some() {
        let len = if s.base.0 < g.lens.len() as u64 {
            g.lens[s.base.0 as usize]
        } else {
            0
        };
        if !check_slices_exact(len, split.parts, split.extent, steps) {
            return Err(
                refuse_node(
                    "a part takes a fraction of the input that is not a whole number of elements",
                    at,
                    i as u64,
                ),
            );
        }
    }
    if i < q.in_slices.len() {
        if let Some(ops) = &q.in_slices[i] {
            if !check_slice_operators(ops.ops.as_slice(), split.parts, split.extent, seen, steps) {
                return Err(
                    refuse_node("slice operation takes two different fractions", at, i as u64),
                );
            }
        }
    }
    Ok(())
}

/// The slices of split node `split.node`, whose use of the parts table is `h`.
pub(crate) fn check_slices(
    g: &GraphData,
    c: &[RewriteData],
    split: &Split,
    Ghost(h): Ghost<int>,
    seen: &mut Vec<Option<(u64, u64)>>,
    steps: &mut u64,
) -> (r: Result<(), GraphRefusal>)
    requires
        c@.len() <= g.nodes@.len(),
        split.node < c@.len(),
        c@[split.node as int] matches RewriteData::Partition { axis, extent, parts } && extent
            == split.extent && parts@ == split.parts@ && split_use(
            *g,
            split.node as int,
            axis.den(),
            extent,
            parts@,
            h,
        ),
        *split.part_use == g.parts@[h],
    ensures
        seen_grows(old(seen)@, final(seen)@),
        r is Ok ==> split_ok(*g, c@, split.node as int, final(seen)@),
{
    let ghost ins = g.nodes@[split.node as int].inputs@;
    let mut i: usize = 0;
    while i < g.nodes[split.node].inputs.len()
        invariant
            split.node < c@.len() <= g.nodes@.len(),
            ins == g.nodes@[split.node as int].inputs@,
            parts_canonical(split.parts@, split.extent as int),
            i <= ins.len(),
            seen_grows(old(seen)@, seen@),
            forall|j: int| 0 <= j < i ==> input_ok(*g, #[trigger] ins[j], split.cut(), j, seen@),
        decreases ins.len() - i,
    {
        let ghost s0 = seen@;
        check_input(g, split, i, seen, steps)?;
        proof {
            assert forall|j: int| 0 <= j < i implies input_ok(
                *g,
                #[trigger] ins[j],
                split.cut(),
                j,
                seen@,
            ) by {
                assert(input_ok(*g, ins[j], split.cut(), j, s0));
                lemma_slices_grow(split.cut(), j, s0, seen@);
            }
        }
        i += 1;
    }
    assert(entry_ok(*g, c@, split.node as int, h, seen@));
    Ok(())
}

} // verus!
