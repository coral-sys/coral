//! **An answer of several blocks, by two operators of this library's own.** The value that goes
//! from one round to the next is the whole answer: masks at first, and filled one block after the
//! other. A block is *open* once every block before it is full.
//!
//! - [`OpenMarks`] says which places the others see: no padding, and no place of a block that is
//!   not open.
//! - [`OpenLogits`] keeps a place whose block is not open from being filled: at every token it has
//!   the least logit of the round. `coral/unmask` fills the surest place first, and of equals the
//!   first one, so an open place always goes before.
//!
//! So a round sees and does what it would if the answer ended with its open block. How many places
//! are filled after each round is the schedule's to say, which counts the whole answer.
#[cfg(verus_keep_ghost)]
use coral::author::library::block_ops::id_real;
#[cfg(verus_keep_ghost)]
use coral::author::library::operator::{attr_words, one_each, unlimited};
use coral::author::library::operator::{Named, OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral::spec::eval::Tensor;
use coral::spec::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `external.block/open-marks`. Words: the prompt's places, the answer's, the id of an unused place
/// of the prompt, the places of a block, the mask's id. Input: the ids of all places. Result: 1 for
/// a place that the others see, else 0.
pub struct OpenMarks;

/// `external.block/open-logits`. Words: the prompt's places, the answer's, the tokens, the places
/// of a block, the mask's id. Inputs: the logits of the answer's places, and the ids of all places.
/// Result: the logits with the places held back.
pub struct OpenLogits;

/// The first place of the block that place `j` of the answer lies in.
pub open spec fn block_start(block: nat, j: nat) -> nat {
    (j / block) * block
}

/// The block of place `j` of the answer is open: no place of a block before it holds the mask. The
/// answer's places come behind the `context` places of the prompt.
#[verifier::opaque]
pub open spec fn is_open(context: nat, block: nat, mask: nat, ids: Tensor, j: nat) -> bool {
    forall|i: int| 0 <= i < block_start(block, j) ==> #[trigger] ids[context + i] != id_real(mask)
}

/// Place `j` of all is seen: it is no padding, and one of the answer's lies in an open block.
pub open spec fn is_seen(w: Seq<nat>, ids: Tensor, j: nat) -> bool {
    ids[j as int] != id_real(w[2]) && (j < w[0] || is_open(
        w[0],
        w[3],
        w[4],
        ids,
        (j - w[0]) as nat,
    ))
}

/// The least of the first `k` numbers of `l`, or 0 of none.
#[verifier::opaque]
pub open spec fn least(l: Tensor, k: nat) -> real
    decreases k,
{
    if k == 0 {
        0real
    } else {
        let before = least(l, (k - 1) as nat);
        if k == 1 || l[k - 1] < before {
            l[k - 1]
        } else {
            before
        }
    }
}

/// The marks of the `n` places.
#[verifier::opaque]
pub open spec fn marks(w: Seq<nat>, n: nat, ids: Tensor) -> Tensor {
    Seq::new(
        n,
        |j: int|
            if is_seen(w, ids, j as nat) {
                1real
            } else {
                0real
            },
    )
}

/// The logits `l`, with the places held back whose block is not open.
#[verifier::opaque]
pub open spec fn held_back(w: Seq<nat>, l: Tensor, ids: Tensor) -> Tensor {
    Seq::new(
        l.len(),
        |k: int|
            if is_open(w[0], w[3], w[4], ids, (k / w[2] as int) as nat) {
                l[k]
            } else {
                least(l, l.len())
            },
    )
}

/// Five words, none of the first two and of the fourth 0: a prompt, an answer and a block have
/// places.
pub open spec fn five_words(w: Seq<nat>) -> bool {
    w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1
}

/// The same check of the words.
fn are_five(w: &[u64]) -> (ok: bool)
    ensures
        ok == five_words(attr_words(w@)),
{
    w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1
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

impl Named for OpenMarks {
    open spec fn id() -> Seq<char> {
        "external.block/open-marks"@
    }

    fn id_exec() -> (s: &'static str) {
        "external.block/open-marks"
    }
}

impl OpSpec for OpenMarks {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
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
            0xef,
            0x1f,
            0x84,
            0xc3,
            0x62,
            0x0c,
            0x73,
            0x1f,
            0x22,
            0xa1,
            0xe3,
            0x85,
            0xb0,
            0xe0,
            0x4e,
            0xef,
            0x71,
            0xfe,
            0x25,
            0xe3,
            0x5d,
            0xee,
            0x14,
            0x12,
            0x36,
            0x43,
            0x2e,
            0x37,
            0xc9,
            0x89,
            0x3f,
            0x13,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        five_words(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if ins.len() == 1 && ins[0].len() == 1 && ins[0][0].len() == w[0] + w[1] {
            Some(marks(w, w[0] + w[1], ins[0][0]))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if !are_five(w) || lens.len() != 1 || Some(lens[0]) != w[0].checked_add(w[1]) {
            return None;
        }
        proof {
            reveal(marks);
            lemma_zeros(lens@);
            assert(Self::exact(attr_words(w@), zeros(lens@)) is Some);
        }
        Some(lens[0])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if are_five(w) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

impl Named for OpenLogits {
    open spec fn id() -> Seq<char> {
        "external.block/open-logits"@
    }

    fn id_exec() -> (s: &'static str) {
        "external.block/open-logits"
    }
}

impl OpSpec for OpenLogits {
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
            0x4a,
            0xae,
            0x1f,
            0x84,
            0x65,
            0x45,
            0xf0,
            0x59,
            0xc4,
            0x46,
            0x24,
            0x49,
            0xcc,
            0x24,
            0x15,
            0x3c,
            0xa9,
            0x74,
            0x75,
            0x8a,
            0x3b,
            0x48,
            0xe3,
            0x11,
            0xe0,
            0x38,
            0x33,
            0x5b,
            0x6a,
            0xc2,
            0x3d,
            0xa2,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        five_words(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1 && ins[0][0].len() == w[1]
            * w[2] && ins[1][0].len() == w[0] + w[1] {
            Some(held_back(w, ins[0][0], ins[1][0]))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if !are_five(w) || lens.len() != 2 || Some(lens[0]) != w[1].checked_mul(w[2]) || Some(
            lens[1],
        ) != w[0].checked_add(w[1]) {
            return None;
        }
        proof {
            reveal(held_back);
            lemma_zeros(lens@);
            assert(Self::exact(attr_words(w@), zeros(lens@)) is Some);
        }
        Some(lens[0])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if are_five(w) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **No place that is held back goes before an open one**: at every token its logit is at most any
/// logit of the round, so `coral/unmask`, which takes the first of equals, fills the open place.
pub proof fn lemma_least(l: Tensor, k: nat, i: int)
    requires
        0 <= i < k <= l.len(),
    ensures
        least(l, k) <= l[i],
    decreases k,
{
    reveal_with_fuel(least, 2);
    if i < k - 1 {
        lemma_least(l, (k - 1) as nat, i);
    }
}

/// A block is shut while place `i` of one before it holds the mask.
pub proof fn lemma_shut(context: nat, block: nat, mask: nat, ids: Tensor, j: nat, i: int)
    requires
        0 <= i < block_start(block, j),
        ids[context + i] == id_real(mask),
    ensures
        !is_open(context, block, mask, ids, j),
{
    reveal(is_open);
}

/// **Two blocks of two places behind a prompt of one word**, the mask's id 9. While the first block
/// has a mask the second one is not seen, and once it is full the second one is, with its masks.
pub proof fn example_marks()
    ensures
        ({
            let w = seq![1nat, 4, 10, 2, 9];
            let (half, full) = (
                seq![3real, 5real, 9real, 9real, 9real],
                seq![3real, 5real, 6real, 9real, 9real],
            );
            &&& OpenMarks::exact(w, seq![seq![half]]) == Some(
                seq![1real, 1real, 1real, 0real, 0real],
            )
            &&& OpenMarks::exact(w, seq![seq![full]]) == Some(
                seq![1real, 1real, 1real, 1real, 1real],
            )
        }),
{
    reveal(marks);
    reveal(is_open);
    let w = seq![1nat, 4, 10, 2, 9];
    let (half, full) = (
        seq![3real, 5real, 9real, 9real, 9real],
        seq![3real, 5real, 6real, 9real, 9real],
    );
    assert(block_start(2, 0) == 0 && block_start(2, 1) == 0 && block_start(2, 2) == 2
        && block_start(2, 3) == 2) by (compute);
    assert(id_real(9) == 9real && id_real(10) == 10real);
    lemma_shut(1, 2, 9, half, 2, 1);
    lemma_shut(1, 2, 9, half, 3, 1);
    assert forall|i: int| 0 <= i < 2 implies #[trigger] full[1nat + i] != id_real(9) by {
        assert(i == 0 || i == 1);
    }
    assert(OpenMarks::exact(w, seq![seq![half]])->0 =~= seq![1real, 1real, 1real, 0real, 0real]);
    assert(OpenMarks::exact(w, seq![seq![full]])->0 =~= seq![1real, 1real, 1real, 1real, 1real]);
}

} // verus!
