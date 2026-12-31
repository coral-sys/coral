//! **The edge that the port of an auxiliary input stands for** ([`lemma_value_group`]). The groups
//! of the kinds of auxiliary input are distinct from all other groups, so comparing that one edge
//! decides `group_edge_ok`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
use vstd::prelude::*;

verus! {

/// `kind` is what `value_kind` finds in the group `g`. If it is a kind, `group_edge_ok` says
/// exactly that the rule has this kind and that its edge is `n.value + kind`. If it is none, the
/// clause about auxiliary inputs asks nothing of `g`.
pub(super) proof fn lemma_value_group(n: KeyParts, l: LinksV, g: AffineData, kind: Option<u64>)
    requires
        kind matches Some(k) ==> is_const(g.den(), value_group(k)),
        kind is None ==> forall|k: u64| !is_const(g.den(), #[trigger] value_group(k)),
    ensures
        kind matches Some(k) ==> group_edge_ok(n, l, g.den()) == (k < l.aux_input_kinds.len()
            && EdgeId((n.value + k) as nat) == l.aux_input_kinds[k as int].edge),
        kind is None ==> !(is_const(g.den(), g.den().linear.constant) && kind_in(g.den()) >= 0),
{
    reveal(group_edge_ok);
    let a = g.den();
    assert(a.linear.constant == g.linear.constant as int);
    if let Some(k) = kind {
        assert(kind_in(a) == k as int);
    } else if is_const(a, a.linear.constant) && kind_in(a) >= 0 {
        let k = kind_in(a) as u64;
        assert(value_group(k) == a.linear.constant);
    }
}

} // verus!
