//! The split of a slice by its columns. A row of the input consists of several blocks, each as wide
//! as a row of the result, and the slice takes one of them. An example is the slice that takes an
//! expert's gate matrix from a weight in which its gate and up matrices are stored one after the
//! other. A part has its run of every block, and takes the same block from a row of such runs. So
//! the cut of the gate matrix and that of the up matrix read the same piece of the weight.
#[cfg(verus_keep_ghost)]
use crate::partition::by_rows::lemma_row_of_place;
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use crate::partition::reads::*;
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_row, row};
use coral_op_dense::copy::Slice;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{columns_of, Concat};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row, lemma_by_row_ext, lemma_by_row_len, single};
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A slice that takes one block of each row.
#[derive(Clone, Copy)]
pub struct RowBlock {
    /// The rows.
    pub rows: u64,
    /// Blocks per row.
    pub blocks: u64,
    /// The index of the block that the slice takes.
    pub at: u64,
    /// Entries per block.
    pub width: u64,
}

impl RowBlock {
    /// The words of the slice that takes the block out of rows whose blocks have `m` entries.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn words(self, m: nat) -> Seq<nat> {
        seq![self.rows as nat, self.blocks as nat * m, self.at as nat * m, m]
    }

    /// The split into runs of the block, `w` entries per unit: a part reads its run of every block
    /// of the input.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn split(self, w: nat) -> OpSplit {
        OpSplit {
            whole: self.words(self.width as nat),
            part: |m: nat| self.words(m),
            w,
            reads: seq![Some((self.rows as nat * self.blocks as nat, w))],
        }
    }
}

/// The words of a slice that takes a block, from the block's own numbers.
pub proof fn lemma_block_words(b: RowBlock, words: Seq<u64>)
    requires
        words.len() == 4,
        words[0] == b.rows && words[1] == b.width * b.blocks && words[2] == b.width * b.at
            && words[3] == b.width,
    ensures
        attr_words(words) == b.words(b.width as nat),
{
    vstd::arithmetic::mul::lemma_mul_is_commutative(b.width as int, b.blocks as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(b.width as int, b.at as int);
    assert(attr_words(words) =~= b.words(b.width as nat));
}

/// Whether part 0 is a slice that takes another number of columns than the whole: then the split is
/// checked as one by columns. A slice for which this is false is split by rows.
pub fn by_columns(x: &SplitAxis, u: &PartUseData) -> bool {
    !u.ops.is_empty() && check_op_family::<Slice>(x.ops, u.ops[0]) && word_of(x.ops, u.ops[0], 3)
        != word_of(x.ops, u.op, 3)
}

/// The ops of the split: the slice takes one block of each row, and every part takes the same block
/// from its runs of the blocks.
#[verifier::opaque]
pub open spec fn columns_ops(x: SplitAxis, u: PartUseData, b: RowBlock, w: nat) -> bool {
    &&& b.at < b.blocks
    &&& b.width == x.extent * w
    &&& split_ops::<Slice>(x, u, b.split(w))
    &&& outputs_ok(x, u, b.rows as nat, w)
}

/// The slice's value on rows whose blocks have `m` entries: block `at` of each row.
proof fn lemma_block_value(b: RowBlock, m: nat, t: Tensor)
    requires
        b.at < b.blocks,
        t.len() == b.rows as nat * b.blocks as nat * m,
    ensures
        Slice::exact(b.words(m), seq![seq![t]]) == Some(
            by_row(b.rows as nat, m, |r: nat| row(t, m, r * b.blocks as nat + b.at as nat)),
        ),
{
    let (rows, blocks, at) = (b.rows as nat, b.blocks as nat, b.at as nat);
    vstd::arithmetic::mul::lemma_mul_is_associative(rows as int, blocks as int, m as int);
    let ins = seq![seq![t]];
    assert(single(ins, 1)) by {
        reveal(single);
    }
    let f = |r: nat| columns_of(row(ins[0][0], blocks * m, r), at * m, m);
    let g = |r: nat| row(t, m, r * blocks + at);
    assert forall|r: nat| r < rows implies #[trigger] f(r) == g(r) by {
        lemma_row_of_place(t, rows, blocks, m, r, at);
        reveal(row);
    }
    lemma_by_row_ext(rows, m, f, g);
}

/// From its run of every block, part `k` computes its cut of the slice's value.
proof fn lemma_block_part(x: SplitAxis, b: RowBlock, w: nat, t: Tensor, k: int)
    requires
        x.wf(),
        b.at < b.blocks,
        b.width == x.extent * w,
        0 <= k < x.parts@.len(),
        t.len() == b.rows as nat * b.blocks as nat * b.width as nat,
    ensures
        Slice::exact(
            b.words(x.width(k, w)),
            seq![seq![x.cuts(b.rows as nat * b.blocks as nat, w).cut(t, k)]],
        ) == Some(
            x.cuts(b.rows as nat, w).cut(
                Slice::exact(b.words(b.width as nat), seq![seq![t]])->0,
                k,
            ),
        ),
{
    let (rows, blocks, at, width, m) = (
        b.rows as nat,
        b.blocks as nat,
        b.at as nat,
        b.width as nat,
        x.width(k, w),
    );
    let (c, d) = (x.cuts(rows * blocks, w), x.cuts(rows, w));
    lemma_axis_cuts(x, rows * blocks, w);
    lemma_axis_cuts(x, rows, w);
    let s = c.cut(t, k);
    lemma_by_row_len(rows * blocks, m, |r: nat| c.piece(t, k, r));
    lemma_block_value(b, m, s);
    lemma_block_value(b, width, t);
    let h = |r: nat| row(t, width, r * blocks + at);
    let y = by_row(rows, width, h);
    let (f, g) = (|r: nat| row(s, m, r * blocks + at), |r: nat| d.piece(y, k, r));
    assert forall|r: nat| r < rows implies #[trigger] f(r) == g(r) by {
        lemma_digits(r, rows, at, blocks);
        lemma_cut_row(c, t, k, r * blocks + at);
        lemma_row(t, rows * blocks, width, r * blocks + at);
        lemma_by_row(rows, width, h, r);
    }
    lemma_by_row_ext(rows, m, f, g);
}

/// **From its runs of every block a part computes its run of the block that the slice takes**, and
/// part 0 is defined only where the slice is.
proof fn lemma_block_cuts(x: SplitAxis, b: RowBlock, w: nat)
    requires
        x.wf(),
        b.at < b.blocks,
        b.width == x.extent * w,
    ensures
        gives_cuts::<Slice>(x, b.split(w), b.rows as nat),
        part_fixes_shape::<Slice>(x, b.split(w)),
{
    let (z, rows, blocks, width) = (b.split(w), b.rows as nat, b.blocks as nat, b.width as nat);
    vstd::arithmetic::mul::lemma_mul_is_associative(rows as int, blocks as int, width as int);
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger] single(cs, 1) implies cs =~= seq![
        seq![cs[0][0]],
    ] by {
        reveal(single);
        assert(cs[0] =~= seq![cs[0][0]]);
    }
    assert forall|cs: Seq<Seq<Tensor>>|
        fits_reads(x, z.reads, cs) == (single(cs, 1) && cs[0][0].len() == rows * blocks
            * width) by {
        reveal(fits_reads);
        if single(cs, 1) && cs[0][0].len() == rows * blocks * width {
            assert forall|i: int| 0 <= i < z.reads.len() && z.reads[i] is Some implies (
            #[trigger] cs[i])[0].len() == z.reads[i]->Some_0.0 * (x.extent as nat
                * z.reads[i]->Some_0.1) by {}
        } else if fits_reads(x, z.reads, cs) {
            assert(cs[0][0].len() == z.reads[0]->Some_0.0 * (x.extent as nat
                * z.reads[0]->Some_0.1));
        }
    }
    assert(gives_cuts::<Slice>(x, z, rows)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] Slice::exact(z.whole, cs) is Some implies {
            &&& fits_reads(x, z.reads, cs)
            &&& Slice::exact(z.whole, cs)->0.len() == rows * (x.extent as nat * z.w)
            &&& forall|k: int|
                0 <= k < x.parts@.len() ==> #[trigger] value_of_part::<Slice>(x, z, cs, k) == Some(
                    x.cuts(rows, z.w).cut(Slice::exact(z.whole, cs)->0, k),
                )
        } by {
            let t = cs[0][0];
            assert(cs == seq![seq![t]]);
            lemma_block_value(b, width, t);
            lemma_by_row_len(rows, width, |r: nat| row(t, width, r * blocks + b.at as nat));
            assert forall|k: int| 0 <= k < x.parts@.len() implies #[trigger] value_of_part::<Slice>(
                x,
                z,
                cs,
                k,
            ) == Some(x.cuts(rows, z.w).cut(Slice::exact(z.whole, cs)->0, k)) by {
                assert(read_ins(x, z.reads, cs, k) =~= seq![
                    seq![x.cuts(rows * blocks, w).cut(t, k)],
                ]);
                lemma_block_part(x, b, w, t, k);
            }
        }
        reveal(gives_cuts);
    }
    assert(part_fixes_shape::<Slice>(x, z)) by {
        reveal(part_fixes_shape);
    }
}

/// **The split of a slice by its columns is exact**: core's statement for the partition.
pub proof fn lemma_columns_split<O: At<Slice, S> + At<Concat, C>, S, C>(
    x: SplitAxis,
    u: PartUseData,
    b: RowBlock,
    w: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        columns_ops(x, u, b, w),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    reveal(columns_ops);
    lemma_block_cuts(x, b, w);
    lemma_cut_split::<O, Slice, S, S, C>(x, u, b.split(w), b.rows as nat);
}

} // verus!
