//! **The rows of the prompt's words, made once and kept.** A step of the prompt looks its word's
//! row up and keeps it; a round takes the rows of its request's whole prompt from there and does
//! not look them up again.
#[cfg(verus_keep_ghost)]
use coral::author::library::operator::{attr_words, one_each, unlimited};
use coral::author::library::operator::{Named, OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral::spec::eval::Tensor;
use coral::spec::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `external.block/kept-rows`. Words: the prompt's places, the answer's, the numbers of a row.
/// Inputs: a row for each place, and the kept rows of the prompt's words, one a member and in
/// order. Result: the rows of all places, those of the prompt's words the kept ones. The words are
/// the last ones of the prompt's places; the places before them are padding, and keep the row that
/// they have.
pub struct KeptRows;

/// Every kept row has `width` numbers, and there are no more than the prompt has places.
#[verifier::opaque]
pub open spec fn rows_fit(context: nat, width: nat, kept: Seq<Tensor>) -> bool {
    kept.len() <= context && forall|j: int|
        0 <= j < kept.len() ==> (#[trigger] kept[j]).len() == width
}

/// Number `k` of the result: of a kept row where its place holds a word of the prompt, else of the
/// row that the place has.
pub open spec fn number_at(w: Seq<nat>, rows: Tensor, kept: Seq<Tensor>, k: int) -> real {
    let word = k / w[2] as int - (w[0] - kept.len());
    if 0 <= word < kept.len() {
        kept[word][k % w[2] as int]
    } else {
        rows[k]
    }
}

/// The rows of all places.
#[verifier::opaque]
pub open spec fn with_kept(w: Seq<nat>, rows: Tensor, kept: Seq<Tensor>) -> Tensor {
    Seq::new(rows.len(), |k: int| number_at(w, rows, kept, k))
}

/// Three words, none of them 0.
pub open spec fn three_words(w: Seq<nat>) -> bool {
    w.len() == 3 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1
}

/// The same check of the words.
fn are_three(w: &[u64]) -> (ok: bool)
    ensures
        ok == three_words(attr_words(w@)),
{
    w.len() == 3 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1
}

/// Zeros of the lengths `lens`, one member an input.
spec fn zeros(lens: Seq<u64>) -> Seq<Seq<Tensor>> {
    Seq::new(lens.len(), |i: int| seq![Seq::new(lens[i] as nat, |k: int| 0real)])
}

proof fn lemma_zeros(lens: Seq<u64>)
    ensures
        one_each(zeros(lens), lens),
{
    reveal(one_each);
}

impl Named for KeptRows {
    open spec fn id() -> Seq<char> {
        "external.block/kept-rows"@
    }

    fn id_exec() -> (s: &'static str) {
        "external.block/kept-rows"
    }
}

impl OpSpec for KeptRows {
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

    // The digest of a name and a version of this library's choosing: nobody compares an outside
    // operator's with its text.
    fn meaning_exec() -> [u8; 32] {
        [
            0xec,
            0x1a,
            0xd6,
            0x53,
            0x09,
            0x48,
            0x63,
            0x53,
            0x52,
            0x35,
            0xf7,
            0x70,
            0x6a,
            0xd5,
            0x09,
            0x41,
            0x80,
            0x09,
            0x9b,
            0xc1,
            0x18,
            0xa2,
            0x77,
            0xfc,
            0x82,
            0xe3,
            0xe2,
            0xd8,
            0x2b,
            0x8f,
            0x6d,
            0xf3,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        three_words(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if ins.len() == 2 && ins[0].len() == 1 && ins[0][0].len() == (w[0] + w[1]) * w[2]
            && rows_fit(w[0], w[2], ins[1]) {
            Some(with_kept(w, ins[0][0], ins[1]))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if !are_three(w) || lens.len() != 2 || lens[1] != w[2] {
            return None;
        }
        let places = w[0].checked_add(w[1])?;
        if places.checked_mul(w[2]) != Some(lens[0]) {
            return None;
        }
        proof {
            reveal(with_kept);
            reveal(rows_fit);
            lemma_zeros(lens@);
            assert(Self::exact(attr_words(w@), zeros(lens@)) is Some);
        }
        Some(lens[0])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if are_three(w) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **Three places of a prompt, of which two hold words, and one of the answer**, with rows of two
/// numbers. The padding and the answer keep their rows, and the two words have the kept ones, in
/// order.
pub proof fn example_rows()
    ensures
        KeptRows::exact(
            seq![3nat, 1, 2],
            seq![
                seq![seq![1real, 1real, 2real, 2real, 3real, 3real, 4real, 4real]],
                seq![seq![5real, 6real], seq![7real, 8real]],
            ],
        ) == Some(seq![1real, 1real, 5real, 6real, 7real, 8real, 4real, 4real]),
{
    reveal(with_kept);
    reveal(rows_fit);
    let (w, rows) = (
        seq![3nat, 1, 2],
        seq![1real, 1real, 2real, 2real, 3real, 3real, 4real, 4real],
    );
    let kept = seq![seq![5real, 6real], seq![7real, 8real]];
    assert((3nat + 1) * 2 == 8) by (compute);
    assert(with_kept(w, rows, kept) =~= seq![
        1real,
        1real,
        5real,
        6real,
        7real,
        8real,
        4real,
        4real,
    ]);
}

} // verus!
