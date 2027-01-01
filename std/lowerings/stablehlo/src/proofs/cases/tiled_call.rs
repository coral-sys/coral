//! **A call that the statement about V4's experts' kernel speaks of**
//! ([`crate::proofs::experts::tiled_call`]), so that it is no empty one: 32 rows, 32 experts and 36
//! tiles, of which the first has one place, row 0's, for expert 0, and all others none. Everything
//! that the statement asks of a list, of a row and of the weights holds of it at once.
//!
//! The row is the rounding of any row at all, each share is 1, and each byte of the weights is 120,
//! as most of the checkpoint's scales are. What the sum is does not matter here, only that it is
//! asked for, and that the known kernel names a number for it: also where the row before its
//! rounding has numbers of 2^128 and more, which no float has (`the_known_kernel_names_it`).
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::experts::{
    tiled_call::*,
    tiled_known::{known_sum, lemma_all_given},
};
#[cfg(verus_keep_ghost)]
use coral_math::field::pow2_real;
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts::{is_scale, scales_ok},
    mx::mx_row,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// V4's words for its experts on a chip of a TPU, without the last product's.
spec fn v4_words() -> Seq<nat> {
    seq![256, 6, 4096, 2048, 10, 1, 128, 33, 32, 0, 32, 0, 0, 117]
}

/// A row of numbers of 2^130, beyond all floats of 32 bits.
spec fn beyond_all_floats() -> Tensor {
    Seq::new(4096, |i: int| pow2_real(130))
}

/// An operand whose elements are the same on every chip.
spec fn on_all(element: Element, shape: Seq<u64>, at: spec_fn(HloIndex) -> HloNum) -> HloValue {
    HloValue { ty: Ty { element, shape }, at: |c: int, i: HloIndex| at(i) }
}

/// The call, for the rounding of the row `u`.
spec fn one_place(u: Tensor) -> TiledCall {
    let none = |i: HloIndex| HloNum::Int(0);
    let byte = |i: HloIndex| HloNum::Int(120);
    let first_alone = |i: HloIndex|
        HloNum::Int(
            if i[0] == 0 {
                1
            } else {
                0
            },
        );
    let row = |i: HloIndex| HloNum::Real(mx_row(u, 128, 8, 33)[i[1]]);
    TiledCall {
        xs: seq![
            on_all(Element::Bf16, seq![32, 4096], row),
            on_all(Element::I32, seq![192], none),
            on_all(Element::I32, seq![36], none),
            on_all(Element::I32, seq![36], none),
            on_all(Element::I32, seq![36], first_alone),
            on_all(Element::F32, seq![192], |i: HloIndex| HloNum::Real(1real)),
            on_all(Element::U8, seq![32, 2, 2048, 2048], byte),
            on_all(Element::U8, seq![32, 2, 2048, 128], byte),
            on_all(Element::U8, seq![32, 4096, 1024], byte),
            on_all(Element::U8, seq![32, 4096, 64], byte),
        ],
        chip: 0,
    }
}

/// Its scales are ones that the operator takes.
proof fn lemma_its_scales(u: Tensor, table: int, q: int)
    requires
        table == 7 || table == 9,
    ensures
        scales_ok(one_place(u).bytes(table, q), 0, 117),
{
    let b = one_place(u).bytes(table, q);
    reveal(scales_ok);
    assert forall|i: int| 0 <= i < b.len() implies is_scale((#[trigger] b[i]).floor() + 0, 117) by {
        assert(b[i] == 120real);
    }
}

/// The weights of each expert are ones that the kernel holds.
proof fn lemma_its_weights(u: Tensor, q: int)
    ensures
        one_place(u).weights_right(q, 117),
{
    let x = one_place(u);
    reveal(TiledCall::weights_right);
    lemma_its_scales(u, 7, q);
    lemma_its_scales(u, 9, q);
    assert forall|table: int, i: HloIndex| 6 <= table < 10 implies #[trigger] x.element(table, i)
        == HloNum::Int(120) by {
        assert(table == 6 || table == 7 || table == 8 || table == 9);
    }
}

/// **The statement asks for a number of it**, each one of row 0, which the first tile names.
proof fn the_statement_speaks_of_a_call(u: Tensor, e: int)
    requires
        0 <= e < 4096 && u.len() == 4096,
    ensures
        may_add(one_place(u), v4_words(), u, 0, e),
        one_place(u).names(0, 0, 0),
{
    let (x, words) = (one_place(u), v4_words());
    assert(x.tiles_right()) by {
        reveal(TiledCall::tiles_right);
        reveal(TiledCall::tables_known);
        assert forall|table: int, g: int| 2 <= table < 5 implies (#[trigger] x.at1(
            table,
            g,
        )) is Int by {
            assert(table == 2 || table == 3 || table == 4);
        }
    }
    assert(x.row_whole(words, u, 0)) by {
        reveal(TiledCall::row_whole);
        assert forall|n: int| 0 <= n < 4096 implies #[trigger] x.at2(0, 0, n) == HloNum::Real(
            mx_row(u, words[6], 8, words[7])[n],
        ) by {
            assert(seq![0, n][1] == n);
        }
        assert forall|g: int, n: int| #[trigger] x.names(g, n, 0) implies x.at1(
            5,
            x.begin(g) + n,
        ) is Real && x.weights_right(x.expert(g), words[13]) by {
            lemma_its_weights(u, x.expert(g));
        }
    }
}

/// **The known kernel names a number for it**, also for a row that no float has before it is
/// rounded: the exact rounding of such a row is a row of numbers like any other.
proof fn the_known_kernel_names_it(e: int)
    requires
        0 <= e < 4096,
    ensures
        known_sum(one_place(beyond_all_floats()).xs)(0, seq![0, e]) is Real,
{
    let u = beyond_all_floats();
    let x = one_place(u);
    the_statement_speaks_of_a_call(u, e);
    lemma_all_given(x, v4_words(), u, 0, e);
    assert(x == TiledCall { xs: x.xs, chip: 0 });
    reveal(known_sum);
}

} // verus!
