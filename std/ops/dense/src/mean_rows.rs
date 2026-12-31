//! The mean of groups of rows: how the patches in one block of an image become one row.
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use crate::examples::{lemma_known_product, lemma_one_row, lemma_two_terms};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::sum::sum_range;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/mean-rows`. Words: groups, count, width, format. Input: `groups` groups of `count` rows
/// of `width`. Row `g` of the result is the mean of the rows of group `g`, element by element.
pub struct MeanRows;

/// The mean of the `count` rows of one group.
// verus-lint: allow(no-new-open-spec): the meaning of `mean-rows` at one group
pub open spec fn mean_of_rows(x: Tensor, count: nat, width: nat) -> Tensor {
    Seq::new(width, |e: int| sum_range(|k: int| x[k * width + e], 0, count as int) / count as real)
}

/// The value of `mean-rows`.
// verus-lint: allow(no-new-open-spec): the meaning of `mean-rows`
pub open spec fn mean_rows_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (groups, count, width) = (w[0], w[1], w[2]);
    if single(ins, 1) && ins[0][0].len() == groups * (count * width) {
        Some(
            by_row(
                groups,
                width,
                |g: nat| mean_of_rows(row(ins[0][0], count * width, g), count, width),
            ),
        )
    } else {
        None
    }
}

impl Named for MeanRows {
    open spec fn id() -> Seq<char> {
        "coral/mean-rows"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/mean-rows"
    }
}

impl OpSpec for MeanRows {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x72,
            0x88,
            0x98,
            0x9b,
            0x85,
            0xed,
            0xd3,
            0xc8,
            0x46,
            0xa3,
            0x58,
            0x05,
            0x25,
            0x16,
            0x76,
            0x67,
            0x1f,
            0x56,
            0xa1,
            0x4a,
            0x70,
            0x6e,
            0x79,
            0x61,
            0x06,
            0x9a,
            0x82,
            0xc3,
            0xc4,
            0x6f,
            0x11,
            0xfc,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && (w[3] == 0 || w[3] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        mean_rows_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
        }
        if w.len() != 4 {
            return None;
        }
        let want = [product(w[0], product(w[1], w[2])?)];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(mean_rows_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[0], w[2])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && check_number_format(w[3]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **The mean of the rows `[1, 2]` and `[5, 10]` is `[3, 6]`.** A mean within each row would give
/// `[1.5, 7.5]`.
pub proof fn example_mean_rows()
    ensures
        MeanRows::exact(seq![1, 2, 2, 0], seq![seq![seq![1real, 2real, 5real, 10real]]]) == Some(
            seq![3real, 6real],
        ),
{
    reveal(single);
    let x = seq![1real, 2real, 5real, 10real];
    let (w, ins) = (seq![1nat, 2nat, 2nat, 0nat], seq![seq![x]]);
    let (groups, count, width) = (w[0], w[1], w[2]);
    let f = |g: nat| mean_of_rows(row(ins[0][0], count * width, g), count, width);
    assert(2nat * 2nat == 4) by (compute);
    assert(1nat * 4nat == 4) by (compute);
    lemma_known_product(count, width, 2, 2, 4);
    lemma_known_product(groups, count * width, 1, 4, 4);
    crate::examples::lemma_only_row(x, 4);
    assert(row(x, 4, 0) =~= x);
    let of = |e: int| (|k: int| x[k * 2nat + e]);
    lemma_two_terms(of(0));
    lemma_two_terms(of(1));
    assert(mean_of_rows(x, 2, 2) =~= seq![3real, 6real]) by {
        assert(sum_range(|k: int| x[k * 2nat + 0], 0, 2) == 6real);
        assert(sum_range(|k: int| x[k * 2nat + 1], 0, 2) == 12real);
    }
    assert(f(0) == seq![3real, 6real]);
    lemma_one_row(2, f);
    assert(mean_rows_exact(w, ins) == Some(by_row(groups, width, f)));
}

} // verus!
