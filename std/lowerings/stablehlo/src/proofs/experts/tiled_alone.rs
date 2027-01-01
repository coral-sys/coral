//! **What one expert makes of a row is the same by its own weights and by those of a whole layer**
//! (`lemma_part_alone`). The pinned kernel of DeepSeek-V4's experts is believed of one expert
//! at a time, by the bytes that the arrays have of it ([`super::tiled_call`]); the contract's
//! operator has the weights of all experts of a chip behind one another. Byte `b` of expert `q` is
//! byte `q` times an expert's bytes plus `b` there, and so is each scale.
//!
//! An expert's two matrices have 4,096 rows, of 4,096 codes (gate, then up) and of 2,048 (down),
//! two in a byte, and a scale for 32.
#[cfg(verus_keep_ghost)]
use super::tiled_call::*;
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts::{
        exact_row, expert_inside, expert_part, fp4_at, fp4_code, fp4_dot, fp4_in, scale_number,
        scale_powers, taken_off,
    },
    mx::mx_row,
};
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// `whole` has `own` as its part `q`, of parts that are as long.
#[verifier::opaque]
pub(crate) open spec fn has_part(whole: Tensor, own: Tensor, q: int) -> bool {
    &&& 0 <= q * own.len() && q * own.len() + own.len() <= whole.len()
    &&& forall|b: int| 0 <= b < own.len() ==> #[trigger] whole[q * own.len() + b] == own[b]
}

/// The rows of a matrix of one expert.
pub(crate) open spec fn matrix_rows() -> int {
    4096
}

/// The codes and the scales of a matrix of `columns`, in a whole layer and of one expert.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct Stored {
    /// The codes of the layer.
    pub whole: Tensor,
    /// Those of the expert.
    pub own: Tensor,
    /// The scales of the layer.
    pub scales: Tensor,
    /// Those of the expert.
    pub own_scales: Tensor,
}

impl Stored {
    /// The expert is number `q`, and a row has `columns` numbers.
    pub(crate) open spec fn right(self, q: int, columns: int) -> bool {
        &&& columns == 4096 || columns == 2048
        &&& 0 <= q && self.own.len() == matrix_rows() * columns / 2 && self.own_scales.len()
            == matrix_rows() * columns / 32
        &&& has_part(self.whole, self.own, q) && has_part(self.scales, self.own_scales, q)
    }
}

/// A scale of the expert is the one that stands behind those of the experts before it.
proof fn lemma_scale_alone(m: Stored, q: int, columns: int, shift: nat, k: int)
    requires
        m.right(q, columns) && 0 <= k < m.own_scales.len(),
    ensures
        scale_powers(m.scales, 0, shift)[q * m.own_scales.len() + k] == scale_powers(
            m.own_scales,
            0,
            shift,
        )[k],
{
    reveal(has_part);
    assert(m.scales[q * m.own_scales.len() + k] == m.own_scales[k]);
}

/// The place of a number of expert `q`, behind the experts before it: two to a byte, and 32 to a
/// scale.
proof fn lemma_places_behind((q, r, c): (int, int, int), columns: int)
    requires
        columns == 4096 || columns == 2048,
        0 <= q && 0 <= r < matrix_rows() && 0 <= c < columns,
    ensures
        ({
            let (e, d) = (r * columns + c, (q * matrix_rows() + r) * columns + c);
            let (codes, scales) = (matrix_rows() * columns / 2, matrix_rows() * columns / 32);
            &&& d / 2 == q * codes + e / 2 && d % 2 == e % 2 && 0 <= e / 2 < codes
            &&& d / 32 == q * scales + e / 32 && 0 <= e / 32 < scales
        }),
{
    let cells = 4096 * columns;
    let (codes, scales) = (cells / 2, cells / 32);
    lemma_mul_is_distributive_add_other_way(columns, q * 4096, r);
    lemma_mul_is_associative(q, 4096, columns);
    lemma_mul_is_associative(q, codes, 2);
    lemma_mul_is_associative(q, scales, 32);
    lemma_mul_inequality(r, 4095, columns);
    lemma_mul_nonnegative(r, columns);
    assert(codes * 2 == cells && scales * 32 == cells);
    assert(q * cells == (q * codes) * 2 && q * cells == (q * scales) * 32);
}

/// **A number of the expert's matrix** is the one of its row behind the experts before it.
proof fn lemma_number_alone(m: Stored, (q, columns): (int, nat), shift: nat, (r, c): (int, int))
    requires
        m.right(q, columns as int) && 0 <= r < matrix_rows() && 0 <= c < columns,
    ensures
        fp4_at(m.whole, scale_powers(m.scales, 0, shift), columns, 32, q * matrix_rows() + r, c)
            == fp4_at(m.own, scale_powers(m.own_scales, 0, shift), columns, 32, r, c),
{
    let (e, d) = (r * columns + c, (q * matrix_rows() + r) * columns + c);
    let (codes, scales) = (m.own.len() as int, m.own_scales.len() as int);
    lemma_places_behind((q, r, c), columns as int);
    assert(codes == matrix_rows() * columns / 2 && scales == matrix_rows() * columns / 32);
    assert(m.whole[q * codes + e / 2] == m.own[e / 2]) by {
        reveal(has_part);
    }
    lemma_scale_alone(m, q, columns as int, shift, e / 32);
    assert(fp4_code(m.whole, d) == fp4_code(m.own, e));
}

/// So is the product of one of its rows with `x`.
proof fn lemma_dot_alone(
    m: Stored,
    (q, form): (int, (nat, nat)),
    shift: nat,
    r: int,
    (row, of_one): (int, (nat, nat)),
    x: Tensor,
)
    requires
        m.right(q, x.len() as int) && 0 <= r < matrix_rows() && row == q * matrix_rows() + r,
        form.0 == 0 && of_one.0 == 0,
    ensures
        fp4_dot(form, m.whole, scale_powers(m.scales, 0, shift), 32, row, x) == fp4_dot(
            of_one,
            m.own,
            scale_powers(m.own_scales, 0, shift),
            32,
            r,
            x,
        ),
{
    let (all, own) = (scale_powers(m.scales, 0, shift), scale_powers(m.own_scales, 0, shift));
    let (a, b) = (
        Seq::new(x.len(), |c: int| fp4_in(form, m.whole, all, x.len(), 32, row, c)),
        Seq::new(x.len(), |c: int| fp4_in(of_one, m.own, own, x.len(), 32, r, c)),
    );
    assert forall|c: int| 0 <= c < x.len() implies a[c] == b[c] by {
        lemma_number_alone(m, (q, x.len()), shift, (r, c));
    }
    assert(a =~= b);
}

/// Inputs of the operator whose weights are those of the kernel's experts from `moved` on, as far
/// as expert `q` of them goes.
pub(crate) open spec fn has_expert_at(
    ins: Seq<Seq<Tensor>>,
    x: TiledCall,
    (moved, q): (int, int),
) -> bool {
    let of = |port: int, operand: int|
        {
            let own = x.bytes(operand, moved + q);
            has_part(ins[port][0], own, q)
        };
    &&& 0 <= q && of(3, 6) && of(4, 7) && of(5, 8) && of(6, 9)
    &&& x.bytes(6, moved + q).len() == 8388608 && x.bytes(7, moved + q).len() == 524288
    &&& x.bytes(8, moved + q).len() == 4194304 && x.bytes(9, moved + q).len() == 262144
}

/// What goes into the down product is the same.
proof fn lemma_inside_alone(
    words: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    x: TiledCall,
    (moved, q): (int, int),
    share: real,
)
    requires
        words_fit(words) && has_expert_at(ins, x, (moved, q)),
        mx_row(ins[0][0], words[6], 8, words[7]).len() == width(),
    ensures
        expert_inside(words, ins, q) == expert_inside(
            of_one_expert(words),
            x.alone(ins[0][0], moved + q, share),
            0,
        ),
{
    let one = x.alone(ins[0][0], moved + q, share);
    let (w, u) = (of_one_expert(words), mx_row(ins[0][0], words[6], 8, words[7]));
    let m = Stored { whole: ins[3][0], own: one[3][0], scales: ins[4][0], own_scales: one[4][0] };
    assert(one[0][0] == ins[0][0] && w[6] == words[6] && w[7] == words[7]);
    assert(taken_off(words) == 0 && taken_off(w) == 0);
    assert(m.right(q, 4096));
    let (a, b) = (expert_inside(words, ins, q), expert_inside(w, one, 0));
    reveal(expert_inside);
    assert(a.len() == inner() && b.len() == inner());
    assert forall|i: int| 0 <= i < inner() implies a[i] == b[i] by {
        let (form, rows) = ((words[12], 2 * words[3]), 2 * w[3]);
        lemma_dot_alone(m, (q, form), words[13], i, (2 * q * words[3] + i, (w[12], rows)), u);
        lemma_dot_alone(
            m,
            (q, form),
            words[13],
            inner() + i,
            ((2 * q + 1) * words[3] + i, (w[12], rows)),
            u,
        );
    }
    assert(a =~= b);
}

/// **And the expert's part of the sum**, with the share of the choice that names it.
pub(crate) proof fn lemma_part_alone(
    words: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    x: TiledCall,
    moved: int,
    (j, e): (int, int),
)
    requires
        words_fit(words) && 0 <= e < width(),
        mx_row(ins[0][0], words[6], 8, words[7]).len() == width(),
        ({
            let q = ins[1][0][j].floor() - words[9];
            0 <= q < words[10] && has_expert_at(ins, x, (moved, q))
        }),
    ensures
        ({
            let q = ins[1][0][j].floor() - words[9];
            expert_part(words, ins, j, e) == expert_part(
                of_one_expert(words),
                x.alone(ins[0][0], moved + q, ins[2][0][j]),
                0,
                e,
            )
        }),
{
    let (q, share) = (ins[1][0][j].floor() - words[9], ins[2][0][j]);
    let (w, one) = (of_one_expert(words), x.alone(ins[0][0], moved + q, share));
    lemma_inside_alone(words, ins, x, (moved, q), share);
    let inside = expert_inside(words, ins, q);
    assert(inside.len() == inner()) by {
        reveal(expert_inside);
    }
    let y = exact_row(inside, words[6]);
    let m = Stored { whole: ins[5][0], own: one[5][0], scales: ins[6][0], own_scales: one[6][0] };
    assert(m.right(q, 2048));
    assert(one[1][0][0] == 0real && 0real.floor() == 0);
    assert(w[9] == 0 && w[10] == 1 && w[12] == words[12] && w[2] == words[2] && w[13] == words[13]);
    lemma_dot_alone(
        m,
        (q, (words[12], words[2])),
        words[13],
        e,
        (q * words[2] + e, (w[12], w[2])),
        y,
    );
}

} // verus!
