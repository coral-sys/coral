//! **A node that joins the chips** (`compose::values`, a sum or a list over the chips): on every
//! chip it is the contract's sum over the ranks, or the whole row.
//!
//! A cut plan has a node for each rank's part, and rank `p`'s is on chip `p`. The join has them all
//! as operands, so where another node takes every operand on its own chip, the join takes operand
//! `p` **on chip `p`** (`parts_on_chips`). What the text's sum and list over the chips are is said
//! in [`crate::proofs::joins`]; here they become the node of the contract (`lemma_join_node`), and
//! what a node of any rank takes from it on its own chip (`lemma_join_operand`).
//!
//! Which run of a weight chip `p` multiplies with is no part of a join: rank `p`'s own node says
//! it. Two parts of a sum that change places give the same sum, and nothing here calls that wrong;
//! two parts of a list do not.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, unit::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, elements::lemma_row_is, joins::*, outputs::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{concat_exact, Concat};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// **Operand `p` of node `b` is the row that `x` is on chip `p`**, for as many operands as there
/// are chips: each chip's part once, in the chips' order.
#[verifier::opaque]
pub open spec fn parts_on_chips(u: Lowered, b: int, x: HloMeaning) -> bool {
    &&& u.k.body[b].args.len() == u.p.chips
    &&& forall|p: int|
        0 <= p < u.p.chips ==> #[trigger] u.operand_on(b, p, OperandMeaning::Rows(x), p)
}

/// **Node `b` joins the parts `x` of all chips by operator `A`.**
#[verifier::opaque]
pub(crate) open spec fn is_join<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
) -> bool {
    &&& 0 <= b < u.k.body.len() && is_operator::<A>(u.sem, u.k.body[b].op, words)
    &&& joins::<A>(words, u.p.chips as int, rows, x, u.nodes[b].m)
    &&& u.node_shaped(b, rows) && parts_on_chips(u, b, x)
}

/// An operand that is an earlier node is that node's row on the node's chip: rank `p`'s part, where
/// that node is rank `p`'s.
pub proof fn lemma_part_is_node(u: Lowered, b: int, a: int, d: nat)
    requires
        u.k.body[b].args[a] == Operand::Body(d),
        d < b < u.k.body.len(),
    ensures
        u.operand_on(b, a, OperandMeaning::Rows(u.nodes[d as int].m), u.nodes[d as int].chip),
{
    reveal(tensors_at);
    reveal(Lowered::operand_on);
    reveal(Lowered::nodes_known);
    reveal(tensor_of);
    let (x, c) = (OperandMeaning::Rows(u.nodes[d as int].m), u.nodes[d as int].chip);
    assert forall|r: ProgramLaunch, i: int| #[trigger] u.nodes_known(r, i, b) implies {
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let ts = tensors_at(x, u.start(r), c, i);
        ts is Some && operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == ts->0
    } by {
        assert(u.node_known(r, i, d as int));
    }
}

/// What is so on the node's own chip is what the node takes.
pub proof fn lemma_on_own_chip(u: Lowered, b: int, a: int, x: OperandMeaning)
    requires
        u.operand_on(b, a, x, u.nodes[b].chip),
    ensures
        u.operand_is(b, a, x),
{
    reveal(Lowered::operand_on);
    reveal(Lowered::operand_is);
}

/// **A join of one node a rank**: operand `p` is node `parts[p]`, which is on chip `p` and is there
/// the text's one value `x`.
pub proof fn lemma_parts_are_nodes(u: Lowered, b: int, x: HloMeaning, parts: Seq<nat>)
    requires
        b < u.k.body.len(),
        parts.len() == u.p.chips && u.k.body[b].args.len() == u.p.chips,
        forall|p: int|
            0 <= p < parts.len() ==> {
                &&& u.k.body[b].args[p] == Operand::Body(#[trigger] parts[p]) && parts[p] < b
                &&& u.nodes[parts[p] as int] == NodePlace { chip: p, m: x }
            },
    ensures
        parts_on_chips(u, b, x),
{
    reveal(parts_on_chips);
    assert forall|p: int| 0 <= p < u.p.chips implies #[trigger] u.operand_on(
        b,
        p,
        OperandMeaning::Rows(x),
        p,
    ) by {
        lemma_part_is_node(u, b, p, parts[p]);
    }
}

/// The operands of the contract's node are the chips' rows.
proof fn lemma_given_parts(u: Lowered, r: ProgramLaunch, i: int, b: int, x: HloMeaning)
    requires
        parts_on_chips(u, b, x),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        ({
            let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
            &&& u.start(r).exact && u.start(r).chips == u.p.chips
            &&& parts_known(x, u.start(r), i)
            &&& body_ins(u.k, u.unit(r), ins, i, b) == parts_of(x, u.start(r), i)
        }),
{
    reveal(tensors_at);
    let w = u.start(r);
    assert(w.exact && w.chips == u.p.chips) by {
        reveal(crate::meaning::border::world);
    }
    let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
    let given = body_ins(u.k, u.unit(r), ins, i, b);
    reveal(Lowered::operand_on);
    reveal(parts_on_chips);
    assert forall|p: int| 0 <= p < w.chips implies #[trigger] is_row(x(w), p, i) && given[p]
        == seq![row_of(x(w), p, i)] by {
        assert(u.operand_on(b, p, OperandMeaning::Rows(x), p));
        reveal(tensor_of);
        assert(tensors_at(OperandMeaning::Rows(x), w, p, i) is Some);
    }
    assert(parts_known(x, w, i)) by {
        reveal(parts_known);
    }
    let parts = parts_of(x, w, i);
    assert forall|p: int| 0 <= p < w.chips implies #[trigger] given[p] == parts[p] by {
        assert(is_row(x(w), p, i));
    }
    assert(given.len() == u.k.body[b].args.len() && parts.len() == w.chips);
    assert(given =~= parts);
}

/// Where the node has a value, so has its operator on the chips' rows.
proof fn lemma_join_defined<A: OpSpec>(
    u: Lowered,
    r: ProgramLaunch,
    i: int,
    b: int,
    words: Seq<nat>,
    x: HloMeaning,
)
    requires
        is_operator::<A>(u.sem, u.k.body[b].op, words),
        parts_on_chips(u, b, x),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
        node_defined(u.exact(), u.k, u.unit(r), i, b),
    ensures
        A::exact(words, parts_of(x, u.start(r), i)) is Some,
{
    lemma_given_parts(u, r, i, b, x);
    let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
    let given = body_ins(u.k, u.unit(r), ins, i, b);
    reveal(is_operator);
    reveal(node_defined);
    let t = choose|t: Tensor| #[trigger] (u.exact().policy.rel)(u.k.body[b].op, given, t);
    assert((u.sem.policy.exact)(u.k.body[b].op, given) == A::exact(words, given));
}

/// **A join is the contract's node**, on whichever chip that node is said to be: its operator's
/// exact value of all ranks' operands. So it owes nothing more.
pub(crate) proof fn lemma_join_node<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
)
    requires
        is_join::<A>(u, b, words, rows, x),
    ensures
        u.node_owed(b),
{
    reveal(is_join);
    reveal(Lowered::node_owed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) && node_defined(u.exact(), u.k, u.unit(r), i, b) implies u.node_known(r, i, b) by {
        let (w, c, ev) = (u.start(r), u.nodes[b].chip, u.unit(r));
        lemma_given_parts(u, r, i, b, x);
        lemma_join_defined::<A>(u, r, i, b, words, x);
        assert(body_len(r.m0, r.args, u.k, i, b) == Some((u.nodes[b].m)(w).ty.shape[1] as int) && i
            < rows && 0 <= c < w.chips) by {
            reveal(Lowered::node_shaped);
        }
        assert(joins_at::<A>(words, x, u.nodes[b].m, w, c, i)) by {
            reveal(joins);
        }
        reveal(joins_at);
        assert(ev.body_values[(i, b)] == row_of((u.nodes[b].m)(w), c, i));
        assert(ev.body_values[(i, b)].len() == (u.nodes[b].m)(w).ty.shape[1]) by {
            reveal(row_of);
        }
        reveal(is_operator);
    }
}

/// **Every chip has the value of node `j`**: in each run of the unit's own, for each item whose
/// request's nodes up to `j` are known, each chip knows the row, and it is the row on the node's
/// own chip.
#[verifier::opaque]
pub open spec fn on_every_chip(u: Lowered, j: int) -> bool {
    forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, j + 1) && 0 <= c < u.p.chips
            ==> #[trigger] has_row_of(u, r, i, j, c)
}

/// Chip `c` knows item `i`'s row of node `j`'s value, and it is the one on the node's own chip.
#[verifier::opaque]
pub open spec fn has_row_of(u: Lowered, r: ProgramLaunch, i: int, j: int, c: int) -> bool {
    let v = (u.nodes[j].m)(u.start(r));
    is_row(v, c, i) && row_of(v, c, i) == row_of(v, u.nodes[j].chip, i)
}

/// **A join is on every chip**, whichever its node is said to be on.
pub(crate) proof fn lemma_join_everywhere<A: OpSpec>(
    u: Lowered,
    d: int,
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
)
    requires
        0 <= d,
        is_join::<A>(u, d, words, rows, x),
    ensures
        on_every_chip(u, d),
{
    let (m, there) = (u.nodes[d].m, u.nodes[d].chip);
    reveal(is_join);
    reveal(on_every_chip);
    assert forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, d + 1) && 0 <= c
            < u.p.chips implies #[trigger] has_row_of(u, r, i, d, c) by {
        let w = u.start(r);
        lemma_known_with(u, r, i, d);
        assert(node_defined(u.exact(), u.k, u.unit(r), i, d)) by {
            reveal(node_defined);
        }
        lemma_given_parts(u, r, i, d, x);
        lemma_join_defined::<A>(u, r, i, d, words, x);
        assert(i < rows && 0 <= there < w.chips) by {
            reveal(Lowered::node_shaped);
            assert(body_len(r.m0, r.args, u.k, i, d) == Some(m(w).ty.shape[1] as int));
        }
        assert(joins_at::<A>(words, x, m, w, c, i) && joins_at::<A>(words, x, m, w, there, i)) by {
            reveal(joins);
        }
        lemma_one_on_all_chips::<A>(words, x, m, w, (there, c), i);
        assert(is_row(m(w), c, i)) by {
            reveal(joins_at);
        }
        reveal(has_row_of);
    }
}

/// **What a node takes from a value that every chip has, it takes on its own chip.**
pub proof fn lemma_everywhere_operand(u: Lowered, d: nat, of: (int, int), chip: int)
    requires
        on_every_chip(u, d as int),
        u.k.body[of.0].args[of.1] == Operand::Body(d),
        d < of.0 < u.k.body.len(),
        0 <= chip < u.p.chips,
    ensures
        u.operand_on(of.0, of.1, OperandMeaning::Rows(u.nodes[d as int].m), chip),
{
    reveal(tensors_at);
    let (b, a) = of;
    let x = OperandMeaning::Rows(u.nodes[d as int].m);
    reveal(Lowered::operand_on);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies u.operand_there((r, i), (b, a), x, chip) by {
        lemma_sources_before(u, r, i, b, d as int);
        assert(has_row_of(u, r, i, d as int, chip)) by {
            reveal(on_every_chip);
        }
        reveal(has_row_of);
        reveal(tensor_of);
    }
}

/// The same of a join.
pub(crate) proof fn lemma_join_operand<A: OpSpec>(
    u: Lowered,
    d: nat,
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
    of: (int, int),
    chip: int,
)
    requires
        is_join::<A>(u, d as int, words, rows, x),
        u.k.body[of.0].args[of.1] == Operand::Body(d),
        d < of.0 < u.k.body.len(),
        0 <= chip < u.p.chips,
    ensures
        u.operand_on(of.0, of.1, OperandMeaning::Rows(u.nodes[d as int].m), chip),
{
    lemma_join_everywhere::<A>(u, d as int, words, rows, x);
    lemma_everywhere_operand(u, d, of, chip);
}

// ---------------------------------------------------------------- A list of the parts
/// **Parts in order are `coral/concat` of the chips' known rows**: the list over the chips, as a
/// node's proof takes it.
pub(crate) proof fn lemma_list_joins(
    words: Seq<nat>,
    chips: int,
    rows: int,
    v: (HloMeaning, HloMeaning),
    given: Ty,
    made: Ty,
)
    requires
        chips > 0,
        words.len() == chips + 1 && words[0] == 1,
        given.shape.len() == 2 && made.shape.len() == 2 && made.element == given.element,
        float_format(given.element),
        forall|j: int| 1 <= j < words.len() ==> #[trigger] words[j] == given.shape[1],
        made.shape[1] == given.shape[1] * chips,
        typed_as(v.0, given) && typed_as(v.1, made),
        in_order(v.1, v.0, chips, given.shape[1] as int),
    ensures
        joins::<Concat>(words, chips, rows, v.0, v.1),
{
    let (x, out, own) = (v.0, v.1, given.shape[1] as int);
    lemma_concats(words, chips, rows, v, given, made);
    reveal(joins);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= i
            < rows implies #[trigger] joins_at::<Concat>(words, x, out, w, c, i) by {
        reveal(joins_at);
        let parts = Seq::new(w.chips, |p: int| row_of(x(w), p, i));
        assert(each_alone(parts) =~= parts_of(x, w, i));
        if parts_known(x, w, i) && concat_exact(words, parts_of(x, w, i)) is Some {
            let want = concat_exact(words, each_alone(parts))->0;
            let f = given.element;
            assert(x(w).ty == given && out(w).ty == made) by {
                reveal(typed_as);
            }
            assert forall|p: int| 0 <= p < chips implies #[trigger] has_row(
                x(w),
                p,
                i,
                f,
                parts[p],
            ) by {
                reveal(parts_known);
                assert(is_row(x(w), p, i));
                reveal(is_row);
                reveal(row_of);
                reveal(has_row);
            }
            assert(has_row(out(w), c, i, f, want)) by {
                reveal(concats);
            }
            assert(want.len() == own * chips) by {
                reveal(has_row);
            }
            vstd::arithmetic::mul::lemma_mul_is_commutative(own, chips);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell(out(w), c, i, e)
                == HloNum::Real(want[e]) by {
                lemma_index_digits(e as nat, chips as nat, own as nat);
                let (p, q) = (e / own, e % own);
                assert(cell(out(w), c, i, p * own + q) == cell(x(w), p, i, q)) by {
                    reveal(in_order);
                }
                assert(cell(x(w), p, i, q) is Real) by {
                    reveal(parts_known);
                    assert(is_row(x(w), p, i));
                    reveal(is_row);
                }
                reveal(has_row);
            }
            lemma_row_is(out(w), c, i, want);
        }
    }
}

/// The value of a node whose numbers the text keeps as bits: these read as numbers of their format.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each node's proof names
pub open spec fn read_as(bits: HloMeaning, to: Ty) -> HloMeaning {
    means::bits_as(bits, to)
}

/// Bits in order are numbers in order.
pub(crate) proof fn lemma_bits_in_order(
    v: (HloMeaning, HloMeaning),
    chips: int,
    own: int,
    bits: (Ty, Ty),
    to: (Ty, Ty),
)
    requires
        in_order(v.1, v.0, chips, own),
        typed_as(v.0, bits.0) && typed_as(v.1, bits.1) && bits.0.element == bits.1.element,
        !float_format(bits.0.element) && float_format(to.0.element) && to.0.element == to.1.element,
    ensures
        in_order(read_as(v.1, to.1), read_as(v.0, to.0), chips, own),
{
    reveal(in_order);
    let (x, out) = (read_as(v.0, to.0), read_as(v.1, to.1));
    assert forall|w: RunStart, c: int, i: int, p: int, q: int|
        (w.exact || !float_format(x(w).ty.element)) && w.chips == chips && 0 <= c < chips && 0 <= p
            < chips && 0 <= q < own implies #[trigger] cell(out(w), c, i, p * own + q)
        == #[trigger] cell(x(w), p, i, q) by {
        reveal(typed_as);
        assert(v.0(w).ty == bits.0 && v.1(w).ty == bits.1);
        assert(cell(v.1(w), c, i, p * own + q) == cell(v.0(w), p, i, q));
    }
}

} // verus!
