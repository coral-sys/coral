//! The model graph and its rewrites are admissible: `check_admissible` gives the core's
//! `admissible_data`.
//!
//! The certificate lists one rewrite a node, for the first nodes of the graph; the rest are
//! unchanged. The kinds:
//! - a node left as it is;
//! - a node computed more than once (`Replicate`, for example a sum that one kernel computes
//!   unrounded for itself and rounded for later readers): at least one copy, a continuous
//!   operation, and every input that reads it names one of its copies (`copies`);
//! - a node split in parts (`Partition`): the parts table lists its operations (`split`), and
//!   slices have whole and agreeing lengths (`slice_lens`);
//! - a node replaced by a proved law (`ProvedLaw`): the law table has a law use for it, whose small
//!   graph is well formed and depends on every input of the replaced node (`law`). That the law is
//!   true is the library's claim, not checked here.
//!
//! That the rewritten graph is again well formed is the core's `lemma_derive_dag_shape`; the
//! rewritten graph is not built here.
use crate::copies::*;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_rewrites::law_indices::*;
use crate::law::*;
use crate::model_graph::*;
use coral_graph_ir::parts::*;
use coral_graph_ir::refusal::*;
use coral_graph_ir::steps::count;
use crate::slice_lens::*;
use crate::split::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::dag::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// Node `b`'s rewrite passes alone.
spec fn rewrite_passes(g: GraphData, rw: RewriteData, b: int) -> bool {
    rewrite_ok(g.den(), reference_node_id(b as u64), rw.den())
}

/// If a law replaces node `b`, its value depends on every input of `b`.
spec fn law_covers_at(g: GraphData, c: Seq<RewriteData>, b: int) -> bool {
    c[b] is ProvedLaw ==> {
        let r = law_of(g.den(), cert_den(c), reference_node_id(b as u64));
        r is Some ==> law_covers(reference_node_id(b as u64), g.nodes@[b].den(), r->Some_0.0)
    }
}

/// Node `b`'s rewrite; its readers' copies have been checked, and `index` is where the law table
/// has it, if a law replaces it. `seen` holds the fraction each slice operation takes.
fn check_rewrite(
    g: &GraphData,
    c: &[RewriteData],
    b: usize,
    index: Option<usize>,
    seen: &mut Vec<Option<(u64, u64)>>,
    steps: &mut u64,
) -> (r: Result<(), GraphRefusal>)
    requires
        b < c@.len() <= g.nodes@.len(),
        operator_graph_wf(g.den()),
        partition_table_canonical(g.parts@),
        copies_named(*g, c@[b as int], b as int),
        c@[b as int] matches RewriteData::ProvedLaw { law, .. } ==> law_found(
            g.laws@,
            law,
            b as u64,
            g.laws@.len(),
            index,
        ),
    ensures
        seen_grows(old(seen)@, final(seen)@),
        r is Ok ==> rewrite_passes(*g, c@[b as int], b as int) && split_ok(
            *g,
            c@,
            b as int,
            final(seen)@,
        ) && law_covers_at(*g, c@, b as int),
{
    count(steps, 1);
    let at = Some(NodeIx(b as u64));
    proof {
        reveal(RewriteData::den);
        reveal(rewrite_ok);
    }
    match &c[b] {
        RewriteData::Identity => Ok(()),
        RewriteData::Replicate { copies, uses } => {
            let op = g.nodes[b].op;
            if *copies < 1 {
                return Err(refuse_node("copied node without a copy", at, 0));
            }
            if op >= g.kinds.len() as u64
                || !matches!(g.kinds[op as usize], OpKindData::Continuous) {
                return Err(refuse_node("copied node's operation is not continuous", at, op));
            }
            assert(g.den().kinds[g.den().nodes[reference_node_id(b as u64)].op] is Continuous) by {
                reveal(GraphData::den);
            }
            Ok(())
        },
        RewriteData::Partition { axis, extent, parts } => {
            let h = check_partition(g, b, axis, *extent, parts.as_slice(), steps)?;
            let split = Split {
                node: b,
                extent: *extent,
                parts: parts.as_slice(),
                part_use: &g.parts[h],
            };
            check_slices(g, c, &split, Ghost(h as int), seen, steps)
        },
        RewriteData::ProvedLaw { law, added } => {
            let h = match index {
                Some(h) => h,
                None => return Err(refuse_node("law table has no law use for the node", at, *law)),
            };
            check_law(g, b, &g.laws[h], *added, steps)?;
            proof {
                let n = reference_node_id(b as u64);
                lemma_law_apply_reference_graph(*g, LawId(*law as nat), n);
                assert(cert_den(c@).rewrites.contains_key(n) && cert_den(c@).rewrites[n]
                    == c@[b as int].den());
            }
            Ok(())
        },
    }
}

/// No fraction known, one place for each operation.
fn none_seen(n: usize, steps: &mut u64) -> Vec<Option<(u64, u64)>> {
    let mut seen = Vec::new();
    let mut o: usize = 0;
    while o < n
        decreases n - o,
    {
        count(steps, 1);
        seen.push(None);
        o += 1;
    }
    seen
}

/// **The model graph and its rewrites are admissible** (module doc).
pub fn check_admissible(g: &GraphData, c: &[RewriteData], steps: &mut u64) -> (r: Result<
    (),
    GraphRefusal,
>)
    ensures
        r is Ok ==> admissible_data(g.den(), cert_den(c@)),
{
    check_model_graph(g, steps)?;
    if c.len() > g.nodes.len() {
        return Err(
            refuse_node(
                "certificate has more rewrites than the graph has nodes",
                None,
                c.len() as u64,
            ),
        );
    }
    if !check_partition_table_canonical(g.parts.as_slice(), steps) {
        return Err(
            refuse_node(
                "parts table has a use whose parts are not one ascending interval each that cover the extent",
                None,
                0,
            ),
        );
    }
    check_copies(g, c, steps)?;
    let indices = law_indices(g.laws.as_slice(), c, steps);
    let mut seen = none_seen(g.kinds.len(), steps);
    let mut b: usize = 0;
    while b < c.len()
        invariant
            b <= c@.len() <= g.nodes@.len(),
            operator_graph_wf(g.den()),
            partition_table_canonical(g.parts@),
            indices@.len() == c@.len(),
            forall|x: int|
                0 <= x < c@.len() ==> #[trigger] law_index_ok(
                    g.laws@,
                    c@,
                    indices@,
                    g.laws@.len(),
                    x,
                ),
            forall|x: int| 0 <= x < b ==> #[trigger] law_covers_at(*g, c@, x),
            forall|x: int| 0 <= x < c@.len() ==> copies_named(*g, #[trigger] c@[x], x),
            forall|x: int| 0 <= x < b ==> rewrite_passes(*g, #[trigger] c@[x], x),
            forall|x: int| 0 <= x < b ==> #[trigger] split_ok(*g, c@, x, seen@),
        decreases c@.len() - b,
    {
        let ghost s0 = seen@;
        assert(copies_named(*g, c@[b as int], b as int));
        assert(law_index_ok(g.laws@, c@, indices@, g.laws@.len(), b as int));
        check_rewrite(g, c, b, indices[b], &mut seen, steps)?;
        proof {
            assert forall|x: int| 0 <= x < b implies #[trigger] split_ok(*g, c@, x, seen@) by {
                assert(split_ok(*g, c@, x, s0));
                lemma_split_grows(*g, c@, x, s0, seen@);
            }
        }
        b += 1;
    }
    proof {
        lemma_admissible(*g, c@, seen@);
    }
    Ok(())
}

// ---------------------------------------------------------------- From the data to the core's
// clause
/// Every law's value depends on every input of the node it replaces.
proof fn lemma_laws(g: GraphData, c: Seq<RewriteData>)
    requires
        c.len() <= g.nodes@.len(),
        c.len() <= u64::MAX,
        forall|x: int| 0 <= x < c.len() ==> #[trigger] law_covers_at(g, c, x),
    ensures
        laws_cover(g.den(), cert_den(c)),
{
    reveal(laws_cover);
    let (g1, cert) = (g.den(), cert_den(c));
    assert forall|n: GraphNodeId| #[trigger] law_of(g1, cert, n) is Some implies law_covers(
        n,
        g1.nodes[n],
        law_of(g1, cert, n)->Some_0.0,
    ) by {
        reveal(GraphData::den);
        reveal(RewriteData::den);
        assert(cert.rewrites.contains_key(n));
        let b = n.base as int;
        assert(n == reference_node_id(b as u64) && cert.rewrites[n] == c[b].den());
        assert(law_covers_at(g, c, b));
        assert(g1.nodes[n] == g.nodes@[b].den());
    }
}

proof fn lemma_admissible(g: GraphData, c: Seq<RewriteData>, seen: Seen)
    requires
        operator_graph_wf(g.den()),
        c.len() <= g.nodes@.len(),
        c.len() <= u64::MAX,
        forall|x: int| 0 <= x < c.len() ==> rewrite_passes(g, #[trigger] c[x], x),
        forall|x: int| 0 <= x < c.len() ==> #[trigger] split_ok(g, c, x, seen),
        forall|x: int| 0 <= x < c.len() ==> #[trigger] law_covers_at(g, c, x),
    ensures
        admissible_data(g.den(), cert_den(c)),
{
    let (g1, cert) = (g.den(), cert_den(c));
    assert forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) implies g1.nodes.contains_key(n) && n.sub == 0 && rewrite_ok(
        g1,
        n,
        cert.rewrites[n],
    ) by {
        reveal(GraphData::den);
        reveal(RewriteData::den);
        let b = n.base as int;
        assert(rewrite_passes(g, c[b], b));
        assert(n == reference_node_id(b as u64));
        assert(cert.rewrites[n] == c[b].den());
    }
    lemma_laws(g, c);
    lemma_slices(g, c, seen);
    assert(rewrites_ok(g1, cert)) by {
        reveal(rewrites_ok);
    }
    lemma_derive_dag_shape(g1, cert);
    reveal(admissible_data);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    const LEAF: u64 = 0;
    const OP: u64 = 1;
    const DISCRETE: u64 = 2;
    /// An operation split like `OP`, with its own use of the parts table.
    const OTHER: u64 = 3;
    const SLICE: [u64; 2] = [4, 5];
    const OUT_SLICE: [u64; 2] = [6, 7];
    const CONCAT: u64 = 8;

    fn now(base: u64) -> InputData {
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

    fn node(op: u64, reads: &[u64]) -> NodeData {
        NodeData {
            op,
            inputs: reads.iter().map(|b| now(*b)).collect(),
        }
    }

    /// Every value has `len` elements.
    fn graph(nodes: Vec<NodeData>, len: u64, parts: Vec<PartUseData>) -> GraphData {
        let n = nodes.len() as u64;
        let mut kinds = vec![
            OpKindData::Weight,
            OpKindData::Continuous,
            OpKindData::Discrete,
        ];
        kinds.extend((OTHER..=CONCAT).map(|_| OpKindData::Continuous));
        GraphData {
            nodes,
            kinds,
            laws: vec![],
            parts,
            stages: vec![StageData {
                nodes: (0..n).collect(),
                outputs: vec![n - 1],
            }],
            lens: vec![len; n as usize],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        }
    }

    fn refused(cause: &'static str, node: u64, value: u64) -> Result<(), GraphRefusal> {
        Err(refuse_node(cause, Some(NodeIx(node)), value))
    }

    // ------------------------------------------------------------ Copies
    fn copies(copies: u64, entries: &[(u64, u64, u64)]) -> RewriteData {
        let use_of = |&(consumer, input, copy)| UseData {
            consumer: NodeIdData {
                base: NodeIx(consumer),
                sub: 0,
            },
            input,
            copy,
        };
        RewriteData::Replicate {
            copies,
            uses: entries.iter().map(use_of).collect(),
        }
    }

    /// The add and norm kernel: `sum = a + b` (node 2) is read by the norm (node 4, with weight 3)
    /// and by a later node 5. The kernel computes the sum twice, unrounded for the norm and rounded
    /// for the later reader. Node `at` is rewritten.
    fn add_norm(at: usize, rewrite: RewriteData) -> Result<(), GraphRefusal> {
        let nodes = vec![
            node(LEAF, &[]),
            node(LEAF, &[]),
            node(OP, &[0, 1]),
            node(LEAF, &[]),
            node(OP, &[2, 3]),
            node(OP, &[2, 4]),
        ];
        let mut cert: Vec<_> = (0..at).map(|_| RewriteData::Identity).collect();
        cert.push(rewrite);
        check_admissible(&graph(nodes, 1, vec![]), &cert, &mut 0)
    }

    #[test]
    fn a_sum_computed_twice_is_two_copies() {
        assert_eq!(add_norm(2, copies(2, &[(4, 0, 0), (5, 0, 1)])), Ok(()));
        // An entry for an input that does not read the sum is ignored; the last entry of an input
        // counts.
        assert_eq!(
            add_norm(2, copies(2, &[(4, 1, 9), (4, 0, 9), (4, 0, 0), (5, 0, 1)])),
            Ok(())
        );
        let unnamed = "input reads a copied node and names no copy";
        assert_eq!(add_norm(2, copies(1, &[(4, 0, 0)])), refused(unnamed, 5, 0));
        let past = "input names a copy past the node's copies";
        assert_eq!(
            add_norm(2, copies(1, &[(4, 0, 0), (5, 0, 1)])),
            refused(past, 5, 1)
        );
        assert_eq!(
            add_norm(2, copies(2, &[(4, 0, 0), (4, 0, 2), (5, 0, 1)])),
            refused(past, 4, 2)
        );
        // Node 5 has no reader, so only the count can fail.
        assert_eq!(
            add_norm(5, copies(0, &[])),
            refused("copied node without a copy", 5, 0)
        );
        assert_eq!(
            add_norm(3, copies(1, &[(4, 1, 0)])),
            refused("copied node's operation is not continuous", 3, LEAF)
        );
    }

    #[test]
    fn certificate_refuses_a_discrete_copy_and_an_extra_rewrite() {
        let g = graph(vec![node(LEAF, &[]), node(DISCRETE, &[0])], 1, vec![]);
        let discrete = [RewriteData::Identity, copies(1, &[])];
        assert_eq!(
            check_admissible(&g, &discrete, &mut 0),
            refused("copied node's operation is not continuous", 1, DISCRETE)
        );
        let extra = [
            RewriteData::Identity,
            RewriteData::Identity,
            RewriteData::Identity,
        ];
        let cause = "certificate has more rewrites than the graph has nodes";
        assert_eq!(
            check_admissible(&g, &extra, &mut 0),
            Err(refuse_node(cause, None, 3))
        );
    }

    // ------------------------------------------------------------ Splits
    fn parts(bounds: &[(u64, u64)]) -> Vec<IntervalsData> {
        bounds
            .iter()
            .map(|b| IntervalsData { ranges: vec![*b] })
            .collect()
    }

    fn split(bounds: &[(u64, u64)]) -> RewriteData {
        RewriteData::Partition {
            axis: AxisData::Output,
            extent: bounds.last().unwrap().1,
            parts: parts(bounds),
        }
    }

    /// `op` split along its output, which its first input is read along too; its second input is
    /// read whole.
    fn part_use(op: u64, bounds: &[(u64, u64)]) -> PartUseData {
        PartUseData {
            op,
            axis: AxisData::Output,
            extent: bounds.last().unwrap().1,
            parts: parts(bounds),
            ops: vec![op; 2],
            combine: CONCAT,
            in_axes: vec![Some(AxisData::Output), None],
            in_slices: vec![
                Some(OpListData {
                    ops: SLICE.to_vec(),
                }),
                None,
            ],
            out_slices: Some(OpListData {
                ops: OUT_SLICE.to_vec(),
            }),
        }
    }

    const HALVES: [(u64, u64); 2] = [(0, 1), (1, 2)];

    /// Nodes 2 (`OP`) and 3 (`OTHER`) read weight 0 in slices and weight 1 whole. Node 2 is split
    /// in halves, node 3 by `second`, both through the slice operations `SLICE`. All values have
    /// `len` elements.
    fn two_splits(
        len: u64,
        second: &[(u64, u64)],
        change: fn(&mut GraphData, &mut Vec<RewriteData>),
    ) -> Result<(), GraphRefusal> {
        let nodes = vec![
            node(LEAF, &[]),
            node(LEAF, &[]),
            node(OP, &[0, 1]),
            node(OTHER, &[0, 1]),
        ];
        let mut g = graph(
            nodes,
            len,
            vec![part_use(OP, &HALVES), part_use(OTHER, second)],
        );
        let mut c = vec![
            RewriteData::Identity,
            RewriteData::Identity,
            split(&HALVES),
            split(second),
        ];
        change(&mut g, &mut c);
        check_admissible(&g, &c, &mut 0)
    }

    #[test]
    fn slices_have_whole_and_agreeing_lengths() {
        assert_eq!(two_splits(8, &HALVES, |_, _| ()), Ok(()));
        // The same fractions over another extent.
        assert_eq!(two_splits(8, &[(0, 2), (2, 4)], |_, _| ()), Ok(()));
        // Two readers of one slice that disagree on its length: halves, against a quarter and three
        // quarters.
        assert_eq!(
            two_splits(8, &[(0, 1), (1, 4)], |_, _| ()),
            refused("slice operation takes two different fractions", 3, 0)
        );
        let cause = "a part takes a fraction of the input that is not a whole number of elements";
        assert_eq!(two_splits(7, &HALVES, |_, _| ()), refused(cause, 2, 0));
        // Node 2 reads node 3 in slices, and a law with one node of its own replaces node 3.
        let from_law = |g: &mut GraphData, c: &mut Vec<RewriteData>| {
            g.nodes[2].inputs[0] = now(3);
            g.laws = vec![LawUseData {
                law: 7,
                node: 3,
                nodes: vec![
                    (
                        id(3, 0),
                        NodeData {
                            op: OP,
                            inputs: vec![inner(3, 1)],
                        },
                    ),
                    (
                        id(3, 1),
                        NodeData {
                            op: OP,
                            inputs: vec![now(0), now(1)],
                        },
                    ),
                ],
                lens: vec![(
                    id(3, 1),
                    LenRuleData {
                        konst: 0,
                        coeff: 1,
                        of: id(3, 0),
                    },
                )],
            }];
            c[3] = RewriteData::ProvedLaw { law: 7, added: 1 };
        };
        assert_eq!(two_splits(8, &HALVES, from_law), Ok(()));
    }

    #[test]
    fn each_split_rule_refuses_by_name() {
        let check = |change| two_splits(8, &HALVES, change);
        let table = "parts table has a use whose parts are not one ascending interval each that cover the extent";
        assert_eq!(
            check(|g, _| g.parts[1].parts[0].ranges[0].1 = 2),
            Err(refuse_node(table, None, 0))
        );
        let cover = "split's parts are not one ascending interval each that cover the extent";
        assert_eq!(
            check(|_, c| c[2] = split(&[(0, 1), (2, 3)])),
            refused(cover, 2, 3)
        );
        assert_eq!(
            check(|_, c| c[0] = split(&HALVES)),
            refused("split of a client input, a weight or a decision", 0, LEAF)
        );
        // A decision, such as a router's: the laws are shown of exact results alone, so no rewrite
        // may touch one.
        assert_eq!(
            check(|g, _| g.nodes[2].op = DISCRETE),
            refused(
                "split of a client input, a weight or a decision",
                2,
                DISCRETE
            )
        );
        assert_eq!(
            check(|g, _| g.parts[0].combine = DISCRETE),
            refused(
                "combine operation is a leaf, a decision or has no kind",
                2,
                DISCRETE
            )
        );
        assert_eq!(
            check(|g, _| g.parts[0].ops[1] = DISCRETE),
            refused(
                "part operation is a leaf, a decision or has no kind",
                2,
                DISCRETE
            )
        );
        assert_eq!(
            check(|_, c| c[2] = split(&[(0, 1), (1, 3)])),
            refused("parts table has no entry for the split", 2, OP)
        );
        let ops = "split lists another number of part operations than parts";
        assert_eq!(check(|g, _| g.parts[0].ops.push(OP)), refused(ops, 2, 3));
        let inputs = "split lists another number of inputs than the node has";
        assert_eq!(
            check(|g, _| g.parts[0].in_axes.push(None)),
            refused(inputs, 2, 3)
        );
        let both = "sliced input without both an axis and slice operations";
        assert_eq!(
            check(|g, _| g.parts[0].in_axes[0] = None),
            refused(both, 2, 0)
        );
        let slices = "input's slice operations are not one continuous operation a part";
        assert_eq!(
            check(|g, _| g.parts[0].in_slices[0] = Some(OpListData {
                ops: vec![SLICE[0]]
            })),
            refused(slices, 2, 0)
        );
        assert_eq!(
            check(|g, _| g.kinds[SLICE[1] as usize] = OpKindData::Discrete),
            refused(slices, 2, 0)
        );
        let out = "output slice operations go with a split along the output, and only with it";
        assert_eq!(
            check(|g, _| g.parts[0].out_slices = None),
            refused(out, 2, 0)
        );
        let out_ops = "output's slice operations are not one continuous operation a part";
        assert_eq!(
            check(|g, _| g.kinds[OUT_SLICE[0] as usize] = OpKindData::Discrete),
            refused(out_ops, 2, 0)
        );
        assert_eq!(
            check(|g, _| g.parts[0].combine = LEAF),
            refused(
                "combine operation is a leaf, a decision or has no kind",
                2,
                LEAF
            )
        );
        assert_eq!(
            check(|g, _| g.parts[0].ops[1] = 99),
            refused("part operation is a leaf, a decision or has no kind", 2, 99)
        );
    }

    // ------------------------------------------------------------ Laws
    fn id(base: u64, sub: u64) -> NodeIdData {
        NodeIdData {
            base: NodeIx(base),
            sub,
        }
    }

    /// The law's own node `sub` of node `base`, read in the same step.
    fn inner(base: u64, sub: u64) -> InputData {
        InputData {
            source: id(base, sub),
            edge: 0,
            lo: 0,
            hi: Some(1),
            pick: PickData::Each,
        }
    }

    fn history(base: u64) -> InputData {
        InputData {
            hi: None,
            ..now(base)
        }
    }

    /// Law 7 at node `b`, which reads `x` (node 0) now and the history of `y` (node 1): node 0 of
    /// the law reads its nodes 1 and 2, node 1 reads `x`, and node 2 reads node 1 and `y`.
    fn law_use(b: u64) -> LawUseData {
        let nd = |inputs| NodeData { op: OP, inputs };
        let rule = |sub| {
            (
                id(b, sub),
                LenRuleData {
                    konst: 0,
                    coeff: 1,
                    of: id(b * (sub % 2), 0),
                },
            )
        };
        LawUseData {
            law: 7,
            node: b,
            nodes: vec![
                (id(b, 2), nd(vec![inner(b, 1), history(1)])),
                (id(b, 0), nd(vec![inner(b, 1), inner(b, 2)])),
                (id(b, 1), nd(vec![now(0)])),
            ],
            lens: vec![rule(1), rule(2)],
        }
    }

    fn law_graph(n: u64) -> (GraphData, Vec<RewriteData>) {
        let mut nodes = vec![node(LEAF, &[]), node(LEAF, &[])];
        nodes.extend((0..n).map(|_| NodeData {
            op: OP,
            inputs: vec![now(0), history(1)],
        }));
        let mut g = graph(nodes, 8, vec![]);
        g.laws = (2..n + 2).map(law_use).collect();
        let mut c = vec![RewriteData::Identity, RewriteData::Identity];
        c.extend((0..n).map(|_| RewriteData::ProvedLaw { law: 7, added: 2 }));
        (g, c)
    }

    /// Nodes 2 and 3 are replaced by the law; `change` breaks one thing about node 3.
    fn with_law(change: fn(&mut GraphData, &mut LawUseData)) -> Result<(), GraphRefusal> {
        let (mut g, c) = law_graph(2);
        let mut law_use = g.laws.pop().unwrap();
        change(&mut g, &mut law_use);
        g.laws.push(law_use);
        check_admissible(&g, &c, &mut 0)
    }

    #[test]
    fn a_law_replaces_a_node() {
        assert_eq!(with_law(|_, _| ()), Ok(()));
        // The last use for the node and its law counts; uses of other laws do not.
        let broken = |law| LawUseData {
            law,
            node: 3,
            nodes: vec![],
            lens: vec![],
        };
        let (mut g, c) = law_graph(2);
        g.laws.insert(0, broken(7));
        g.laws.push(broken(8));
        assert_eq!(check_admissible(&g, &c, &mut 0), Ok(()));
        // An input listed twice is one input to depend on.
        assert_eq!(with_law(|g, _| g.nodes[3].inputs.push(now(0))), Ok(()));
    }

    /// Node 3 replaced by a chain of 100 nodes, whose rewrite says that it adds `said`.
    fn long_law(said: u64) -> Result<(), GraphRefusal> {
        let (mut g, mut c) = law_graph(2);
        let chain = |s| {
            if s == 1 {
                vec![now(0), history(1)]
            } else {
                vec![inner(3, s - 1)]
            }
        };
        let mut nodes = vec![(
            id(3, 0),
            NodeData {
                op: OP,
                inputs: vec![inner(3, 100)],
            },
        )];
        nodes.extend((1..=100).map(|s| {
            (
                id(3, s),
                NodeData {
                    op: OP,
                    inputs: chain(s),
                },
            )
        }));
        let lens = (1..=100)
            .map(|s| {
                (
                    id(3, s),
                    LenRuleData {
                        konst: 0,
                        coeff: 1,
                        of: id(3, 0),
                    },
                )
            })
            .collect();
        g.laws[1] = LawUseData {
            law: 7,
            node: 3,
            nodes,
            lens,
        };
        c[3] = RewriteData::ProvedLaw {
            law: 7,
            added: said,
        };
        check_admissible(&g, &c, &mut 0)
    }

    #[test]
    fn a_law_adds_as_many_nodes_as_its_rewrite_says() {
        assert_eq!(long_law(100), Ok(()));
        let cause = "law adds another number of nodes than its rewrite says";
        for said in [0, 99, 101, u64::MAX] {
            assert_eq!(long_law(said), refused(cause, 3, 101));
        }
        assert_eq!(
            with_law(|_, law_use| law_use.nodes.clear()),
            refused(cause, 3, 0)
        );
    }

    #[test]
    fn each_law_rule_refuses_by_name() {
        let no_law_use = "law table has no law use for the node";
        assert_eq!(
            with_law(|_, law_use| law_use.law = 8),
            refused(no_law_use, 3, 7)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.node = 1),
            refused(no_law_use, 3, 7)
        );
        let leaf = |g: &mut GraphData, _: &mut LawUseData| g.nodes[3] = node(LEAF, &[]);
        assert_eq!(
            with_law(leaf),
            refused(
                "law replaces a client input, a weight or a decision",
                3,
                LEAF
            )
        );
        let decision = |g: &mut GraphData, _: &mut LawUseData| g.nodes[3].op = DISCRETE;
        assert_eq!(
            with_law(decision),
            refused(
                "law replaces a client input, a weight or a decision",
                3,
                DISCRETE
            )
        );

        let outside = "law's node is not numbered under the replaced node";
        assert_eq!(
            with_law(|_, law_use| law_use.nodes[2].0.base = NodeIx(2)),
            refused(outside, 3, 1)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.nodes[2].0.sub = 3),
            refused(outside, 3, 3)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.nodes[2].0.sub = 2),
            refused("law lists a node twice", 3, 2)
        );
        let kind = "law's operation is a leaf, a decision or has no kind";
        assert_eq!(
            with_law(|_, law_use| law_use.nodes[2].1.op = LEAF),
            refused(kind, 3, LEAF)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.nodes[2].1.op = DISCRETE),
            refused(kind, 3, DISCRETE)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.nodes[2].1.op = 99),
            refused(kind, 3, 99)
        );
    }

    #[test]
    fn a_law_reads_the_node_s_inputs_or_its_own_lower_nodes() {
        let cause = "law's input is neither the replaced node's nor a lower node of the law in the same step";
        // Each change is to an input of the law's node with the number given.
        let reads = |change| with_law(change);
        assert_eq!(
            reads(|_, law_use| law_use.nodes[2].1.inputs[0] = inner(3, 2)),
            refused(cause, 3, 1),
            "a higher node: a cycle"
        );
        assert_eq!(
            reads(|_, law_use| law_use.nodes[2].1.inputs[0] = inner(3, 1)),
            refused(cause, 3, 1),
            "itself"
        );
        assert_eq!(
            reads(|_, law_use| law_use.nodes[0].1.inputs[0] = inner(3, 0)),
            refused(cause, 3, 2),
            "the replaced node's value"
        );
        assert_eq!(
            reads(|_, law_use| law_use.nodes[0].1.inputs[0] = inner(3, 9)),
            refused(cause, 3, 2),
            "a node it does not list"
        );
        assert_eq!(
            reads(|_, law_use| law_use.nodes[0].1.inputs[0].hi = None),
            refused(cause, 3, 2),
            "its own node's history"
        );
        assert_eq!(
            reads(|_, law_use| law_use.nodes[0].1.inputs[1] = now(1)),
            refused(cause, 3, 2),
            "y in another window"
        );
        assert_eq!(
            reads(|_, law_use| law_use.nodes[0].1.inputs[1] = history(2)),
            refused(cause, 3, 2),
            "a node the replaced one does not read"
        );
    }

    #[test]
    fn a_law_s_value_depends_on_every_input() {
        let cause = "law's value does not depend on an input of the replaced node";
        // Nothing reads y; then only node 2 does, and the law's value no longer reads node 2.
        assert_eq!(
            with_law(|_, law_use| law_use.nodes[0].1.inputs[1] = now(0)),
            refused(cause, 3, 1)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.nodes[1].1.inputs[1] = inner(3, 1)),
            refused(cause, 3, 1)
        );
    }

    #[test]
    fn each_length_rule_of_a_law_refuses_by_name() {
        let place = "law's length rule is not for one of its internal nodes";
        assert_eq!(
            with_law(|_, law_use| law_use.lens[1].0.sub = 0),
            refused(place, 3, 0)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.lens[1].0.sub = 9),
            refused(place, 3, 9)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.lens[1].0.sub = 1),
            refused("law has two length rules for one node", 3, 1)
        );
        let source = "law's length rule reads neither the replaced node nor one of its sources";
        assert_eq!(
            with_law(|_, law_use| law_use.lens[1].1.of = id(2, 0)),
            refused(source, 3, 2)
        );
        assert_eq!(
            with_law(|_, law_use| law_use.lens.truncate(1)),
            refused("law's internal node has no length rule", 3, 2)
        );
    }

    // ------------------------------------------------------------ Cost
    /// Chains where every node but the first is copied twice, or split in halves, and one copied
    /// node with `n` readers.
    #[test]
    fn steps_are_linear_in_nodes_and_uses() {
        let chained = |n: u64| {
            (0..n)
                .map(|b| {
                    if b == 0 {
                        node(LEAF, &[])
                    } else {
                        node(OP, &[b - 1, 0])
                    }
                })
                .collect::<Vec<_>>()
        };
        let copied = |n: u64| {
            let of = |b| match b {
                0 => RewriteData::Identity,
                b if b + 1 < n => copies(2, &[(b + 1, 0, 1)]),
                _ => copies(2, &[]),
            };
            (
                graph(chained(n), 8, vec![]),
                (0..n).map(of).collect::<Vec<_>>(),
            )
        };
        let halved = |n: u64| {
            let of = |b| {
                if b == 0 {
                    RewriteData::Identity
                } else {
                    split(&HALVES)
                }
            };
            (
                graph(chained(n), 8, vec![part_use(OP, &HALVES)]),
                (0..n).map(of).collect::<Vec<_>>(),
            )
        };
        let shared = |n: u64| {
            let readers: Vec<_> = (2..n).map(|b| (b, 0, b % 2)).collect();
            let nodes = (0..n)
                .map(|b| {
                    if b == 0 {
                        node(LEAF, &[])
                    } else {
                        node(OP, &[u64::from(b > 1)])
                    }
                })
                .collect();
            (
                graph(nodes, 8, vec![]),
                vec![RewriteData::Identity, copies(2, &readers)],
            )
        };
        for make in [
            &copied as &dyn Fn(u64) -> (GraphData, Vec<RewriteData>),
            &halved,
            &shared,
            &law_graph,
        ] {
            let s = [1_000, 10_000, 100_000].map(|n| {
                let (g, c) = make(n);
                let mut steps = 0;
                assert_eq!(check_admissible(&g, &c, &mut steps), Ok(()));
                steps
            });
            println!("check_admissible: {s:?} steps at 1,000, 10,000 and 100,000 nodes");
            assert_eq!((s[1] - s[0]) / 9_000, (s[2] - s[1]) / 90_000);
        }
    }
}
