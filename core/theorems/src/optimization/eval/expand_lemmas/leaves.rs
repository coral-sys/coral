//! **A rewrite adds no leaf.** The optimized graph's client inputs and weights are the reference
//! graph's, each under its own id, so a statement about the model's weights covers every weight a
//! served graph reads. Copies are of continuous operators, a leaf is never split, and slices,
//! parts, combines and the nodes of a law are never leaves (`admissible_data`).
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact2::lemma_slice_kind;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::expand_lemmas::lemmas::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// Every leaf of the optimized graph is a leaf of the reference graph: the same id, the same
/// operator.
pub proof fn lemma_leaf_kept(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        admissible_data(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        is_leaf(g1, derive(g1, cert).nodes[m].op),
    ensures
        m.sub == 0,
        g1.nodes.contains_key(m),
        derive(g1, cert).nodes[m].op == g1.nodes[m].op,
{
    let b = base_id(m);
    let rw = rewrite_of(cert, b);
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_derive_node(g1, cert, m);
    lemma_expand(g1, cert, b, m);
    if expand_base(g1, cert, b).contains_key(m) {
        lemma_expand_cases(g1, cert, b, m);
        lemma_rewire(cert, b, m, g1.nodes[b]);
        if !(rw is Identity) {
            assert(cert.rewrites.contains_key(b));
            assert(rewrite_ok(g1, b, cert.rewrites[b]));
            reveal(rewrite_ok);
            reveal(part_ops_listed);
        }
    } else {
        let o = slice_op_of(cert, b, m);
        let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| #[trigger]
            slice_use(g1, cert, c, i, k, b, o);
        lemma_slice_kind(g1, cert, c, i, k, b, o);
    }
}

} // verus!
