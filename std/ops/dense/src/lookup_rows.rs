//! A lookup in some consecutive rows of a table: what one GPU computes of `coral/lookup` when the
//! rows of the table are split over several GPUs.
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::copy::{is_whole, table_row};
#[cfg(verus_keep_ghost)]
use crate::examples::lemma_one_row;
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/lookup-rows`. Words: places, rows, width, from. Inputs: `places` row numbers; `rows` rows
/// of `width`, which are the rows `from .. from + rows` of a larger table. At each place the result
/// has the row that the number names in the larger table, or a row of zeros if that row is not
/// among these. With `from` 0 it is `coral/lookup`. So if a table is split into such runs of rows,
/// the sum of the results over all runs is the lookup in the whole table. A number that is not
/// whole names no row, and the operator is then undefined.
pub struct LookupRows;

/// The value of `lookup-rows`.
#[verifier::opaque]
pub open spec fn lookup_rows_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (places, rows, width, from) = (w[0], w[1], w[2], w[3]);
    if single(ins, 2) && ins[0][0].len() == places && ins[1][0].len() == rows * width && (forall|
        p: int,
    |
        0 <= p < places ==> is_whole(#[trigger] ins[0][0][p], ins[0][0][p].floor())) {
        Some(
            by_row(
                places,
                width,
                |p: nat| table_row(ins[1][0], rows, width, ins[0][0][p as int] - from as real),
            ),
        )
    } else {
        None
    }
}

impl Named for LookupRows {
    open spec fn id() -> Seq<char> {
        "coral/lookup-rows"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/lookup-rows"
    }
}

impl OpSpec for LookupRows {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x3a,
            0xb7,
            0x15,
            0xfe,
            0x26,
            0x64,
            0x0b,
            0x82,
            0x31,
            0xf2,
            0x87,
            0x5a,
            0x6a,
            0xd7,
            0x8c,
            0xb2,
            0x1a,
            0x33,
            0xd7,
            0x98,
            0x32,
            0x49,
            0x46,
            0x6d,
            0xe7,
            0xd4,
            0xb5,
            0x9c,
            0xfe,
            0x18,
            0x59,
            0x6a,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[2] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        lookup_rows_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(lookup_rows_exact);
            lemma_by_row_lens();
        }
        if w.len() != 4 {
            return None;
        }
        let want = [Some(w[0]), product(w[1], w[2])];
        if lens_are(lens, &want) {
            proof {
                assert(0real.floor() == 0);
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(want@[1] == Some(lens@[1]));
                assert(lookup_rows_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[0], w[2])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[2] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **The table `[[1, 2], [3, 4], [5, 6]]` in two runs**: its first row, and the two after it.
/// Number 2 names the last row: the second run gives that row, and the first one gives zeros.
/// Number 3 names no row of the table, and both give zeros.
pub proof fn example_lookup_rows()
    ensures
        ({
            let (head, tail) = (seq![seq![1real, 2real]], seq![seq![3real, 4real, 5real, 6real]]);
            &&& LookupRows::exact(seq![1nat, 1, 2, 0], seq![seq![seq![2real]], head]) == Some(
                seq![0real, 0real],
            )
            &&& LookupRows::exact(seq![1nat, 2, 2, 1], seq![seq![seq![2real]], tail]) == Some(
                seq![5real, 6real],
            )
            &&& LookupRows::exact(seq![1nat, 1, 2, 0], seq![seq![seq![3real]], head]) == Some(
                seq![0real, 0real],
            )
            &&& LookupRows::exact(seq![1nat, 2, 2, 1], seq![seq![seq![3real]], tail]) == Some(
                seq![0real, 0real],
            )
        }),
{
    reveal(single);
    reveal(lookup_rows_exact);
    let (head, tail) = (seq![1real, 2real], seq![3real, 4real, 5real, 6real]);
    assert(2real.floor() == 2 && 3real.floor() == 3 && 1real.floor() == 1);
    assert((2real - 0nat as real).floor() == 2 && (3real - 0nat as real).floor() == 3);
    assert((2real - 1nat as real).floor() == 1 && (3real - 1nat as real).floor() == 2);
    assert(1nat * 2nat == 2 && 2nat * 2nat == 4 && 0nat * 2nat == 0) by (compute);
    lemma_row(tail, 2, 2, 1);
    assert(row(tail, 2, 1) =~= seq![5real, 6real]);
    assert(zero_tensor(2) =~= seq![0real, 0real]);
    let at = |t: Tensor, rows: nat, from: nat, x: real|
        |p: nat| table_row(t, rows, 2, seq![x][p as int] - from as real);
    lemma_one_row(2, at(head, 1, 0, 2real));
    lemma_one_row(2, at(tail, 2, 1, 2real));
    lemma_one_row(2, at(head, 1, 0, 3real));
    lemma_one_row(2, at(tail, 2, 1, 3real));
}

} // verus!
