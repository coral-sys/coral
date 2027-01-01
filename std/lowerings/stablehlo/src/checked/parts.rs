//! **A node that is all chips' parts, one behind the other, and that no operation makes**
//! (`check_all_parts`): the logits of a row, where the chips share the rows of a token's choice
//! and none has the logits of all rows. The walk names the part. The node has the value that a
//! gather of the parts would give (`all_parts`), so it is `coral/concat` of them, and every chip
//! has it. It is a word of the proof and no value of the module, so whatever reads it as one is
//! refused: an operand that is this node (`nodes::is_value_of`), and an output that stores
//! it ([`super::outputs`]). A token's choice takes the parts ([`super::chosen`]).
//!
//! Which chip has which part is asked of the contract's node: operand `p` is what chip `p` has.
use super::asked::{is_number, No};
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::held::{NodesAsked, PortAsked};
use super::joined::check_parts;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::noted::lemma_listed_node;
#[cfg(verus_keep_ghost)]
use super::unit::ValueSeen;
use crate::ir::is_float;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, ops::all_gather, HloMeaning};
use crate::proofs::operators::{known_operator, ProvedOperator};
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, joins::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::Concat;
use vstd::prelude::*;

verus! {

/// The type of all parts of type `own` one behind the other.
pub(crate) open spec fn whole_type(own: Ty, chips: int) -> Ty {
    Ty { element: own.element, shape: seq![own.shape[0], (own.shape[1] * chips) as u64] }
}

/// **The parts of all chips, one behind the other**: what a gather of them gives.
pub(crate) open spec fn all_parts(part: HloMeaning, own: Ty, chips: int) -> HloMeaning {
    means::all_gather(Cut { axis: 1, parts: chips as u64 }, part, whole_type(own, chips))
}

/// It has its type.
pub(crate) proof fn lemma_all_parts_typed(f: ModuleValues, at: ValueSeen)
    ensures
        at.of is PartsOfAll ==> typed_as(at.meaning(f), type_seen(f, at)),
{
    reveal(typed_as);
    reveal(all_gather);
}

/// The words of `coral/concat` for one row of as many parts as chips, each `own` numbers long.
fn are_even(words: &[u64], own: u64, chips: u64) -> (r: bool)
    ensures
        r ==> words@.len() == chips + 1 && words@[0] == 1 && forall|p: int|
            0 < p < words@.len() ==> #[trigger] words@[p] == own,
{
    if chips == u64::MAX || words.len() as u64 != chips + 1 || words[0] != 1 {
        return false;
    }
    let mut p: usize = 1;
    while p < words.len()
        invariant
            1 <= p <= words@.len(),
            forall|q: int| 0 < q < p ==> #[trigger] words@[q] == own,
        decreases words@.len() - p,
    {
        if words[p] != own {
            return false;
        }
        p += 1;
    }
    true
}

/// Whether node `b`, which the walk says is all chips' parts of a value, is their
/// `coral/concat`.
pub(crate) fn check_all_parts(x: NodesAsked<'_>, b: usize, asks: Ghost<Seq<PortAsked>>) -> (r:
    Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].at.of is PartsOfAll,
    ensures
        r is Ok ==> node_right(x.held(), asks@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (node, seen) = (&x.asked.contract.body[b], &x.who.nodes[b]);
    let (part, chips) = (seen.at.value, x.f.module().chips);
    if seen.note < x.f.notes().len() || seen.at.bits_of.is_some() {
        return Err("all chips' parts, and a note or a mark beside it");
    }
    if chips < 2 || seen.chip >= chips {
        return Err("all chips' parts on a chip that the mesh has not, or of one chip");
    }
    if node.op >= x.ops.len() as u64 {
        return Err("an operator that the plan has not");
    }
    let row = &x.ops[node.op as usize];
    match known_operator(row.id.as_str()) {
        Some(ProvedOperator::Concat) => {},
        _ => return Err("all chips' parts, of a node that is no list of them"),
    }
    let Some(own) = x.steps.ty(part) else {
        return Err("a value that the module has not");
    };
    if own.shape.len() != 2 || !is_float(own.element) || !are_even(
        &row.attributes,
        own.shape[1],
        chips,
    ) {
        return Err("parts of another length than the operator's words say");
    }
    let Some(long) = own.shape[1].checked_mul(chips) else {
        return Err("a value of another length than the node's");
    };
    if long > i64::MAX as u64 || !node.len.words.is_empty() || !is_number(
        &node.len.linear,
        long as i64,
    ) {
        return Err("a value of another length than the node's");
    }
    let most = x.asked.most_items()?;
    if most > own.shape[0] {
        return Err("more items than the value has rows");
    }
    let from = check_parts(x, b, part)?;
    proof {
        let (h, f, at) = (x.held(), x.f.values(), seen.at);
        let (ty, words) = (f.ty(part), row.attributes@);
        let whole = whole_type(ty, chips as int);
        assert(type_seen(f, at) == whole && whole.shape[1] == long);
        x.lemma_head(b as int, ProvedOperator::Concat, words, (own.shape[0], most));
        lemma_has_types(x.steps);
        assert(typed_as((f.m)(part), ty)) by {
            reveal(has_types);
            reveal(typed_as);
        }
        reveal(node_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) && gives_on(h, u, b as int) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            lemma_unit(h, u);
            reveal(head_right);
            let (y, m) = (u.nodes[b as int].m, (f.m)(part));
            assert(y == all_parts(m, ty, chips as int) && u.p.chips == chips);
            lemma_gathered(y, m, chips, ty, whole);
            let ws = attr_words(words);
            assert(ProvedOperator::Concat.joins(ws, chips as int, own.shape[0] as int, m, y));
            lemma_listed_node(u, b as int, ws, own.shape[0] as int, m, from@, (ty, whole));
        }
    }
    Ok(())
}

} // verus!
