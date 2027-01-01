//! `coral/cut-gated-silu`: `coral/gated-silu` of a gate and a second input that the lowering cuts
//! at the limit first. A gate far below 0 is not cut.
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Number, UnaryOperation};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::real::lemma_over_pos;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{activation::GatedSilu, places::lemma_each_is_one};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{
    cut_gated_silu::{at_most, within, CutGatedSilu},
    shaped::ShapedOp,
};
use vstd::prelude::*;

verus! {

/// The limit, a quotient of whole numbers.
pub(crate) open spec fn limit_of(limit: (i64, u64)) -> real {
    limit.0 as real / limit.1 as real
}

/// The limit, for each number.
pub(crate) open spec fn all_at(limit: (i64, u64), to: Ty) -> HloMeaning {
    means::constant(Number::Ratio(limit.0, limit.1), to)
}

/// `x`, no number of it above the limit.
pub(crate) open spec fn cut_above(x: HloMeaning, limit: (i64, u64), to: Ty) -> HloMeaning {
    means::binary(BinaryOperation::Minimum, x, all_at(limit, to), to)
}

/// The same, and none below the limit's negative.
pub(crate) open spec fn cut_both(x: HloMeaning, limit: (i64, u64), to: Ty) -> HloMeaning {
    means::binary(
        BinaryOperation::Maximum,
        cut_above(x, limit, to),
        means::unary(UnaryOperation::Negate, all_at(limit, to), to),
        to,
    )
}

/// One of the two inputs: as it is given, with its type, and with the same numbers in the type that
/// is computed in.
pub ghost struct CutInput {
    /// As it is given.
    pub given: HloMeaning,
    /// Its type.
    pub ty: Ty,
    /// The same numbers.
    pub same: HloMeaning,
}

impl CutInput {
    /// The input has these numbers, in rows as those of `to`.
    pub(crate) open spec fn stands(self, to: Ty) -> bool {
        &&& float_format(to.element) && typed_as(self.given, self.ty) && self.ty.shape == to.shape
        &&& same_numbers(self.same, self.given)
    }
}

/// One row of an input, cut in both ways. The limit is above 0: of a negative one the two cuts
/// would not be the operator's.
proof fn lemma_cut_row(x: CutInput, limit: (i64, u64), to: Ty, (w, c, i): (RunStart, int, int))
    requires
        w.exact && limit.0 > 0 && limit.1 > 0,
        x.stands(to) && is_row((x.given)(w), c, i),
    ensures
        ({
            let (t, l) = (row_of((x.given)(w), c, i), limit_of(limit));
            let (one, both) = (cut_above(x.same, limit, to)(w), cut_both(x.same, limit, to)(w));
            &&& is_row(one, c, i) && row_of(one, c, i) == Seq::new(
                t.len(),
                |e: int| at_most(t[e], l),
            )
            &&& is_row(both, c, i) && row_of(both, c, i) == Seq::new(
                t.len(),
                |e: int| within(t[e], l),
            )
        }),
{
    let (v, t, l) = ((x.given)(w), row_of((x.given)(w), c, i), limit_of(limit));
    let (one_cut, both) = (cut_above(x.same, limit, to)(w), cut_both(x.same, limit, to)(w));
    assert(v.ty == x.ty) by {
        reveal(typed_as);
    }
    assert(v.ty.shape.len() == 2 && t.len() == v.ty.shape[1]) by {
        reveal(is_row);
        reveal(row_of);
    }
    lemma_over_pos(limit.0 as real, limit.1 as real);
    assert forall|e: int| 0 <= e < t.len() implies #[trigger] cell((x.same)(w), c, i, e)
        == HloNum::Real(t[e]) by {
        reveal(is_row);
        reveal(row_of);
        reveal(same_numbers);
        assert(is_known(v.ty.element, cell(v, c, i, e)));
    }
    assert forall|e: int| 0 <= e < t.len() implies #[trigger] cell(one_cut, c, i, e)
        == HloNum::Real(at_most(t[e], l)) by {
        assert(cell((x.same)(w), c, i, e) == HloNum::Real(t[e]));
        reveal(number);
        reveal(two);
        reveal(two_reals);
    }
    assert forall|e: int| 0 <= e < t.len() implies #[trigger] cell(both, c, i, e) == HloNum::Real(
        within(t[e], l),
    ) by {
        assert(cell(one_cut, c, i, e) == HloNum::Real(at_most(t[e], l)));
        reveal(number);
        reveal(one);
        reveal(two);
        reveal(two_reals);
    }
    lemma_row_is(one_cut, c, i, Seq::new(t.len(), |e: int| at_most(t[e], l)));
    lemma_row_is(both, c, i, Seq::new(t.len(), |e: int| within(t[e], l)));
}

/// **`gated-silu` of the two that are cut is the operator's value.**
pub(crate) proof fn lemma_cut_gated_silu(
    words: Seq<nat>,
    rows: int,
    (gate, up): (CutInput, CutInput),
    limit: (i64, u64),
    to: Ty,
    out: HloMeaning,
)
    requires
        words.len() == 4 && words[1] == limit.0 && words[2] == limit.1,
        limit.0 > 0 && limit.1 > 0,
        gate.stands(to) && up.stands(to),
        lowers::<GatedSilu>(
            seq![words[0], words[3]],
            rows,
            seq![
                OperandMeaning::Rows(cut_above(gate.same, limit, to)),
                OperandMeaning::Rows(cut_both(up.same, limit, to)),
            ],
            out,
        ),
    ensures
        lowers::<ShapedOp<CutGatedSilu>>(
            words,
            rows,
            seq![OperandMeaning::Rows(gate.given), OperandMeaning::Rows(up.given)],
            out,
        ),
{
    reveal(tensors_at);
    let given = seq![OperandMeaning::Rows(gate.given), OperandMeaning::Rows(up.given)];
    let cut = seq![
        OperandMeaning::Rows(cut_above(gate.same, limit, to)),
        OperandMeaning::Rows(cut_both(up.same, limit, to)),
    ];
    let own = seq![words[0], words[3]];
    let l = limit_of(limit);
    assert(words[1] as real / words[2] as real == l);
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<
        ShapedOp<CutGatedSilu>,
    >(words, given, out, w, c, i) by {
        assert(lowers_at::<GatedSilu>(own, cut, out, w, c, i));
        reveal(lowers_at);
        if all_known(given, w, c, i) {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensors_at(given[0], w, c, i) is Some && tensors_at(given[1], w, c, i) is Some);
            lemma_cut_row(gate, limit, to, (w, c, i));
            lemma_cut_row(up, limit, to, (w, c, i));
            assert forall|a: int| 0 <= a < cut.len() implies (#[trigger] tensors_at(
                cut[a],
                w,
                c,
                i,
            )) is Some by {
                assert(a == 0 || a == 1);
            }
            let (ins, cuts) = (tensors_of(given, w, c, i), tensors_of(cut, w, c, i));
            let (g, u) = (ins[0][0], ins[1][0]);
            assert(cuts =~= seq![
                seq![Seq::new(g.len(), |e: int| at_most(g[e], l))],
                seq![Seq::new(u.len(), |e: int| within(u[e], l))],
            ]);
            if <ShapedOp<CutGatedSilu> as OpSpec>::exact(words, ins) is Some {
                assert(ins[0][0].len() == words[0] && ins[1][0].len() == words[0]);
                lemma_each_is_one(cuts, 2);
                assert(<GatedSilu as OpSpec>::exact(own, cuts)->0 =~= <ShapedOp<
                    CutGatedSilu,
                > as OpSpec>::exact(words, ins)->0);
            }
        }
    }
}

} // verus!
