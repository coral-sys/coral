//! **A weight that lies as codes and scales, made as one value**: each code times the scale of its
//! block ([`crate::proofs::scaled_weight`]).
use super::{exact_enough, in_format, refuse};
use crate::builder::{same_shape, ModuleBuilder};
use crate::checked::note::LoweringNote;
use crate::ir::{is_float, BinaryOperation, Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::HloIndex;
#[cfg(verus_keep_ghost)]
use crate::proofs::{rows::typed_as, scaled::*, scaled_weight::*};
use crate::why::EmitError;
use vstd::prelude::*;

verus! {

/// The product of two sizes, if a 64-bit number counts it.
fn times(a: u64, b: u64) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == a * b,
{
    a.checked_mul(b)
}

/// **The weight of codes and scales**, both floats: `blocks[0]` blocks of `block[0]` rows below
/// each other, `blocks[1]` of `block[1]` columns beside each other, and a scale for each. It comes
/// as `Bf16`, `[rows, columns]`. A code of 4 binary digits times a scale of as many is exact there.
///
/// The scales are laid along the rows first and then over them, so that the last side of what is
/// laid down is the matrix's own: with all four sides at once the last two are the blocks of a row
/// and the columns of one, and for a matrix of two such blocks that costs the chip ten times as
/// much.
///
/// The value's note says of what it is made, so a check finds the port that it is.
///
/// # Errors
/// Codes or scales that are no floats, or not of the shapes that the blocks say.
pub(crate) fn scaled_weight(
    b: &mut ModuleBuilder,
    (blocks, block): ([u64; 2], [u64; 2]),
    (codes, scales): (Val, Val),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let shape = old(b).type_of(codes).shape;
            &&& old(b).has(codes) && old(b).has(scales) && final(b).has(v)
            &&& whole_blocks(shape, blocks@, block@) && old(b).type_of(scales).shape == blocks@
            &&& final(b).type_of(v) == (Ty { element: Element::Bf16, shape })
            &&& is_scaled(
                final(b).m(v),
                (old(b).m(codes), old(b).m(scales)),
                (block@[0], block@[1]),
                shape,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(codes) || !b.knows(scales) {
        return refuse("weight", "the module has no such value");
    }
    if !is_float(b.element(codes)) || !is_float(b.element(scales)) {
        return refuse("weight", "codes or scales that are no floats");
    }
    let ([a, s], [rows, columns]) = (blocks, block);
    let (Some(down), Some(along)) = (times(a, rows), times(s, columns)) else {
        return refuse("weight", "more numbers than a 64-bit number counts");
    };
    if rows == 0 || columns == 0 || !same_shape(b.shape(codes), &[down, along]) || !same_shape(
        b.shape(scales),
        &blocks,
    ) {
        return refuse("weight", "codes or scales of another shape than the blocks say");
    }
    b.has_right_books();
    let ghost (was, shape) = (*b, seq![down, along]);
    let wide = exact_enough(b, codes)?;
    let ghost m_wide = b.m(wide);
    let kept = exact_enough(b, scales)?;
    let ghost m_kept = b.m(kept);
    let y = b.broadcast(kept, &[a, s, columns], &[0, 1])?;
    let y = b.reshape(y, &[a, along])?;
    let ghost m_y = b.m(y);
    let z = b.broadcast(y, &[a, rows, along], &[0, 2])?;
    let z = b.reshape(z, &[down, along])?;
    let ghost m_z = b.m(z);
    // They stand whole before the weight is made: the same value, which the compiler may not take
    // apart again.
    let spread = b.barrier(z)?;
    let ghost m_spread = b.m(spread);
    let product = b.binary(BinaryOperation::Multiply, wide, spread)?;
    let ghost m_product = b.m(product);
    let v = in_format(b, product, Element::Bf16)?;
    proof {
        if was.wf() {
            let (e, f) = (was.type_of(codes).element, was.type_of(scales).element);
            let to = Ty { element: Element::F32, shape };
            let of = |i: HloIndex| block_of(i, rows, columns);
            assert([down, along]@ =~= shape && blocks@ =~= seq![a, s] && block@ =~= seq![
                rows,
                columns,
            ]);
            assert([0usize, 1usize]@ =~= seq![0usize, 1usize] && [0usize, 2usize]@ =~= seq![
                0usize,
                2usize,
            ]);
            assert([a, s, columns]@ =~= seq![a, s, columns] && [a, along]@ =~= seq![a, along]);
            assert([a, rows, along]@ =~= seq![a, rows, along]);
            was.lemma_typed_as(codes);
            was.lemma_typed_as(scales);
            b.lemma_typed_as(wide);
            b.lemma_typed_as(v);
            assert(whole_blocks(shape, blocks@, block@)) by {
                reveal(whole_blocks);
            }
            assert(seq![a, s, columns].len() != seq![a, along].len());
            lemma_over_columns(m_kept, seq![a, s, columns], along);
            lemma_over_rows(m_y, seq![a, rows, along], down);
            lemma_over_both((m_kept, m_y, m_z), (shape, blocks@, block@));
            assert(spreads(m_spread, m_kept, shape, of)) by {
                reveal(spreads);
            }
            lemma_weight(
                (was.m(codes), was.m(scales)),
                (m_wide, m_kept, m_spread),
                (e, f),
                (shape, blocks@, block@),
                b.m(v),
            );
            b.lemma_keeps(was, codes);
            b.lemma_keeps(was, scales);
            let now = b.values();
            assert((now.m)(codes) == was.m(codes) && (now.m)(scales) == was.m(scales) && (now.m)(v)
                == b.m(v) && now.ty(codes).shape == shape);
            reveal(LoweringNote::holds);
        }
    }
    b.note(LoweringNote::Weighed { codes, scales, rows, columns, value: v });
    Ok(v)
}

} // verus!
