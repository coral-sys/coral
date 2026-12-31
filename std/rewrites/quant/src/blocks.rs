//! **Rounding goes block by block, so it splits between blocks.** A block's scale comes from the
//! block's own numbers. A part that holds whole blocks finds the same scales; a part that begins or
//! ends inside a block would find another one.
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::{lemma_cut_bounds, lemma_cut_entry, Cuts};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_block, lemma_index_digits, lemma_shift_digits, row};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::lemma_by_row_len;
#[cfg(verus_keep_ghost)]
use coral_op_quant::fp8::{quant_exact, quant_shaped, rounded_with};
#[cfg(verus_keep_ghost)]
use coral_op_quant::scale::{group_magnitude, scale_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// What every part shares with the whole operator: the blocks' size, and which scale a block gets.
pub ghost struct Blocks {
    /// Numbers a block.
    pub group: nat,
    /// The operator's word `scale_form`.
    pub scale_form: nat,
}

/// The quantizer's words for `places` rows of `width` numbers.
// verus-lint: allow(no-new-open-spec): the operator's four words, in its order
pub open spec fn quant_words(z: Blocks, places: nat, width: nat) -> Seq<nat> {
    seq![places, width, z.group, z.scale_form]
}

/// Every cut of a row, its two ends included, is between two blocks.
#[verifier::opaque]
pub open spec fn between_blocks(c: Cuts, group: nat) -> bool {
    group > 0 && forall|k: int| 0 <= k <= c.n() ==> (#[trigger] c.b[k] * c.w) % group == 0
}

/// `r` rows of `m` blocks and `q` more blocks, in numbers.
proof fn lemma_blocks_before(r: nat, m: nat, q: nat, group: nat)
    ensures
        r * (m * group) == (r * m) * group,
        (r * m + q) * group == r * (m * group) + q * group,
{
    vstd::arithmetic::mul::lemma_mul_is_associative(r as int, m as int, group as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
        group as int,
        (r * m) as int,
        q as int,
    );
}

/// A multiple is its quotient times the divisor.
proof fn lemma_whole(x: nat, group: nat)
    requires
        group > 0,
        x % group == 0,
    ensures
        x == (x / group) * group,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x as int, group as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(group as int, x as int / group as int);
}

/// The row and every part hold whole blocks.
pub proof fn lemma_part_whole(c: Cuts, group: nat, k: int)
    requires
        c.wf(),
        0 <= k < c.n(),
        between_blocks(c, group),
    ensures
        group > 0,
        c.width() % group == 0,
        c.part_width(k) % group == 0,
{
    reveal(between_blocks);
    lemma_cut_bounds(c, k);
    let (lo, hi) = (c.b[k] * c.w, c.b[k + 1] * c.w);
    assert((c.b[c.n() as int] * c.w) % group == 0);
    lemma_whole(lo, group);
    lemma_whole(hi, group);
    let (l, h) = (lo / group, hi / group);
    vstd::arithmetic::mul::lemma_mul_is_distributive_sub_other_way(
        group as int,
        h as int,
        l as int,
    );
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(h - l, group as int);
}

/// Take rows of `m` blocks, and in row `r` the number `j` after the first `l` blocks: which block
/// of the value it is in, and where that block begins.
proof fn lemma_block_there(r: nat, m: nat, l: nat, j: nat, group: nat)
    requires
        group > 0,
    ensures
        (r * (m * group) + (l * group + j)) as nat / group == r * m + l + j / group,
        (r * m + l + j / group) * group == r * (m * group) + (l * group + (j / group) * group),
{
    lemma_blocks_before(r, m, l, group);
    lemma_blocks_before(r, m, l + j / group, group);
    lemma_blocks_before(1, l, j / group, group);
    lemma_shift_digits(r * m + l, j, group);
}

/// `count` numbers of row `r` of a part, from number `at` of that row on, are the numbers of the
/// whole value at the place where the part was cut from.
proof fn lemma_same_numbers(c: Cuts, t: Tensor, k: int, r: nat, at: nat, count: nat)
    requires
        c.wf(),
        0 <= k < c.n(),
        t.len() == c.rows * c.width(),
        r < c.rows,
        count > 0,
        at + count <= c.part_width(k),
    ensures
        ({
            let (from, there) = (r * c.part_width(k) + at, r * c.width() + (c.b[k] * c.w + at));
            c.cut(t, k).subrange(from as int, (from + count) as int) == t.subrange(
                there as int,
                (there + count) as int,
            )
        }),
{
    let (from, there) = (r * c.part_width(k) + at, r * c.width() + (c.b[k] * c.w + at));
    lemma_cut_entry(c, t, k, r, (at + count - 1) as nat);
    let (part, whole) = (
        c.cut(t, k).subrange(from as int, (from + count) as int),
        t.subrange(there as int, (there + count) as int),
    );
    assert forall|i: int| 0 <= i < count implies part[i] == whole[i] by {
        lemma_cut_entry(c, t, k, r, (at + i) as nat);
    }
    assert(part =~= whole);
}

/// **Entry `(r, j)` of a part stands in the same block, of the same numbers, as in the whole
/// value.**
pub proof fn lemma_same_block(c: Cuts, t: Tensor, k: int, r: nat, j: nat, group: nat)
    requires
        c.wf(),
        0 <= k < c.n(),
        t.len() == c.rows * c.width(),
        r < c.rows,
        j < c.part_width(k),
        between_blocks(c, group),
    ensures
        row(c.cut(t, k), group, (r * c.part_width(k) + j) as nat / group) == row(
            t,
            group,
            (r * c.width() + (c.b[k] * c.w + j)) as nat / group,
        ),
{
    let (v, lo, width) = (c.part_width(k), c.b[k] * c.w, c.width());
    lemma_part_whole(c, group, k);
    assert(lo % group == 0) by {
        reveal(between_blocks);
    }
    lemma_whole(lo, group);
    lemma_whole(v, group);
    lemma_whole(width, group);
    let (l, n, m, q) = (lo / group, v / group, width / group, j / group);
    lemma_block_there(r, n, 0, j, group);
    lemma_block_there(r, m, l, j, group);
    lemma_index_digits(j, n, group);
    lemma_block(q, n, group);
    lemma_same_numbers(c, t, k, r, q * group, group);
    reveal(row);
}

/// The quantizer's value for one tensor.
proof fn lemma_quant_value(z: Blocks, places: nat, width: nat, t: Tensor) -> (y: Tensor)
    requires
        t.len() == places * width,
        z.group > 0,
        width % z.group == 0,
    ensures
        quant_exact(quant_words(z, places, width), seq![seq![t]]) == Some(y),
        y.len() == t.len(),
        forall|i: int|
            0 <= i < t.len() ==> #[trigger] y[i] == rounded_with(
                scale_of(
                    z.scale_form,
                    group_magnitude(z.scale_form, row(t, z.group, i as nat / z.group)),
                ),
                t[i],
            ),
{
    let (w, ins) = (quant_words(z, places, width), seq![seq![t]]);
    reveal(quant_exact);
    reveal(quant_shaped);
    let y = quant_exact(w, ins)->Some_0;
    lemma_whole(width, z.group);
    lemma_blocks_before(places, width / z.group, 0, z.group);
    lemma_shift_digits(places * (width / z.group), 0, z.group);
    assert forall|i: int| 0 <= i < t.len() implies #[trigger] y[i] == rounded_with(
        scale_of(z.scale_form, group_magnitude(z.scale_form, row(t, z.group, i as nat / z.group))),
        t[i],
    ) by {
        lemma_group_there(t.len(), z.group, i as nat);
    }
    y
}

/// Every number of whole blocks is in one of them.
pub proof fn lemma_group_there(len: nat, group: nat, i: nat)
    requires
        i < len,
        group > 0,
        len % group == 0,
    ensures
        i / group < len / group,
{
    lemma_whole(len, group);
    lemma_index_digits(i, len / group, group);
}

/// **Each part, rounded by itself, is the same cut of the row rounded whole**, number for number.
pub proof fn lemma_quant_part(c: Cuts, z: Blocks, t: Tensor, k: int)
    requires
        c.wf(),
        0 <= k < c.n(),
        t.len() == c.rows * c.width(),
        between_blocks(c, z.group),
    ensures
        quant_exact(quant_words(z, c.rows, c.width()), seq![seq![t]]) matches Some(y) && y.len()
            == c.rows * c.width() && quant_exact(
            quant_words(z, c.rows, c.part_width(k)),
            seq![seq![c.cut(t, k)]],
        ) == Some(c.cut(y, k)),
{
    let (v, x) = (c.part_width(k), c.cut(t, k));
    lemma_by_row_len(c.rows, v, |r: nat| c.piece(t, k, r));
    lemma_part_whole(c, z.group, k);
    let y = lemma_quant_value(z, c.rows, c.width(), t);
    let s = lemma_quant_value(z, c.rows, v, x);
    lemma_by_row_len(c.rows, v, |r: nat| c.piece(y, k, r));
    assert forall|i: int| 0 <= i < s.len() implies s[i] == c.cut(y, k)[i] by {
        lemma_index_digits(i as nat, c.rows, v);
        let (r, j) = (i as nat / v, i as nat % v);
        lemma_cut_entry(c, t, k, r, j);
        lemma_cut_entry(c, y, k, r, j);
        lemma_same_block(c, t, k, r, j, z.group);
    }
    assert(s =~= c.cut(y, k));
}

} // verus!
