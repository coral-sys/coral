//! **An entry stands for a block of tokens.** It is a weighted mean of one row for each token of
//! the block, with weights for each element. This module also has the operators that look up a
//! position's row in a table and the one that multiplies a row by a Hadamard matrix before it is
//! compared.
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::one_tensor_each;
use coral_op_shaped::shaped::{product, Meaning};
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, real::root, sum::sum_range, vector::softmax};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// `coral/block-entry`. Words: block, before, width, format; `before` is 0 or 1. Inputs: a row of
/// values and a row of gates for each step, each of `(1 + before) * width` numbers. The gates
/// already include the weight of their step's place in the block (`coral/lookup-in-block`).
///
/// An entry is made of the last `(1 + before) * block` steps, or of all steps if there are fewer.
/// **The place of a step is counted from the end**: the last step has the last place of its block.
/// So in a step that closes a block, these are the block's own steps and, with `before`, those of
/// the block before it. In any other step the result is a value too, that of a block that ends
/// there.
///
/// Number `e` is the mean of the values for `e`, weighted by the softmax of the gates for `e`. With
/// `before`, the first `width` numbers of a row are used for the steps of the block before, and the
/// others for those of the block itself.
pub struct BlockEntry;

/// How many of the `n` steps are used: the last `most`, or all if there are fewer.
// verus-lint: allow(no-new-open-spec): how far back an entry reads
pub open spec fn steps_read(n: nat, most: nat) -> nat {
    if n <= most {
        n
    } else {
        most
    }
}

/// The place of the `m`-th step that is used, counted from the start of the first block that a full
/// entry reads.
// verus-lint: allow(no-new-open-spec): the place of a step, counted from the end
pub open spec fn block_place(w: Seq<nat>, n: nat, m: int) -> int {
    let most = (1 + w[1]) * w[0];
    m + most - steps_read(n, most)
}

/// The index in a row of the number for element `e` of the entry, for a step at this place.
// verus-lint: allow(no-new-open-spec): which half of a row a block reads
pub open spec fn column_at(w: Seq<nat>, place: int, e: int) -> int {
    place / w[0] as int * w[2] + e
}

/// The tensor of the `m`-th step that is used.
// verus-lint: allow(no-new-open-spec): a step counted from the first that is read
pub open spec fn read_at(w: Seq<nat>, x: Seq<Tensor>, m: int) -> Tensor {
    x[x.len() - steps_read(x.len(), (1 + w[1]) * w[0]) + m]
}

/// The weights of the steps for element `e`.
#[verifier::opaque]
pub open spec fn entry_shares(w: Seq<nat>, ins: Seq<Seq<Tensor>>, e: int) -> Tensor {
    let n = ins[1].len();
    softmax(
        Seq::new(
            steps_read(n, (1 + w[1]) * w[0]),
            |m: int| { read_at(w, ins[1], m)[column_at(w, block_place(w, n, m), e)] },
        ),
    )
}

impl Meaning for BlockEntry {
    open spec fn name() -> Seq<char> {
        "coral/block-entry"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/block-entry"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xb4,
            0xfa,
            0xfe,
            0x52,
            0xe3,
            0x36,
            0x01,
            0xab,
            0x2b,
            0x54,
            0x8b,
            0x5b,
            0x37,
            0x17,
            0x43,
            0x5f,
            0xb7,
            0xe9,
            0x0a,
            0xe3,
            0x55,
            0x73,
            0x75,
            0x15,
            0xf9,
            0x81,
            0x8f,
            0xca,
            0x1b,
            0x53,
            0xa3,
            0xa6,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] <= 1 && w[2] >= 1 && w[3] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        let all = (1 + w[1]) * w[2];
        seq![all, all]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        ins[0].len() >= 1 && ins[1].len() == ins[0].len()
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[2]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, e: int) -> real {
        let n = ins[0].len();
        let share = entry_shares(w, ins, e);
        sum_range(
            |m: int| share[m] * read_at(w, ins[0], m)[column_at(w, block_place(w, n, m), e)],
            0,
            steps_read(n, (1 + w[1]) * w[0]) as int,
        )
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 4 || w[0] < 1 || w[1] > 1 || w[2] < 1 || w[3] > 1 {
            return None;
        }
        let all = product(w[1] + 1, w[2])?;
        let takes = vec![all, all];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[2]))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
    }
}

/// `coral/lookup-in-block`. Words: block, width. Inputs: a position; a table of `block` rows of
/// `width`. The result is the row for the position's place in its block.
pub struct LookupInBlock;

impl Meaning for LookupInBlock {
    open spec fn name() -> Seq<char> {
        "coral/lookup-in-block"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/lookup-in-block"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x21,
            0x7e,
            0x6c,
            0x8b,
            0x2f,
            0x8c,
            0xa2,
            0x9f,
            0x13,
            0x46,
            0x47,
            0x56,
            0x73,
            0x19,
            0xea,
            0xe9,
            0xb0,
            0x77,
            0x78,
            0x9d,
            0x7f,
            0xbb,
            0x04,
            0x4f,
            0x2e,
            0x9e,
            0x39,
            0x26,
            0xde,
            0x90,
            0x73,
            0x83,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![1, w[0] * w[1]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        ins[1][0][ins[0][0][0].floor() % w[0] as int * w[1] + i]
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 2 || w[0] < 1 || w[1] < 1 {
            return None;
        }
        let takes = vec![1, product(w[0], w[1])?];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[1]))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

/// `coral/lookup-back`. Words: rows, width, back. Inputs: a position; a table of `rows` rows of
/// `width`. The result is the row `back` places before the position: an entry is rotated by the
/// position of its block's first token, but is made in the step of the last. **A place before the
/// first row gives the first row, and one after the last row gives the last**, so there is a result
/// at every position. No closed block ends before position `back`, and none reads a row that is
/// substituted in this way.
pub struct LookupBack;

/// The index of the row that is used for the position `p`.
// verus-lint: allow(no-new-open-spec): which row a position reads
pub open spec fn row_back(w: Seq<nat>, p: int) -> int {
    if p < w[2] {
        0
    } else if p - w[2] >= w[0] {
        w[0] - 1
    } else {
        p - w[2]
    }
}

impl Meaning for LookupBack {
    open spec fn name() -> Seq<char> {
        "coral/lookup-back"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/lookup-back"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xa5,
            0x76,
            0x19,
            0xec,
            0x1d,
            0xba,
            0xc5,
            0x17,
            0x0e,
            0x45,
            0x39,
            0x27,
            0xcd,
            0x12,
            0x36,
            0x58,
            0x87,
            0x2e,
            0xc1,
            0x5f,
            0xb7,
            0x03,
            0xf9,
            0xe2,
            0xe6,
            0x13,
            0x03,
            0x75,
            0x23,
            0x53,
            0xd0,
            0x45,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![1, w[0] * w[1]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        ins[1][0][row_back(w, ins[0][0][0].floor()) * w[1] + i]
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 3 || w[0] < 1 || w[1] < 1 {
            return None;
        }
        let takes = vec![1, product(w[0], w[1])?];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[1]))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

/// `coral/hadamard`. Words: rows, width, format; `width` is a power of two. Input: `rows` rows of
/// `width`. Each row is multiplied by the Hadamard matrix of its size and divided by the square
/// root of the size. So each number of the result depends on every number of the row, and all dot
/// products of two rows are preserved.
pub struct Hadamard;

/// `n` is a power of two.
// verus-lint: allow(no-new-open-spec): the sizes that have such a matrix
pub open spec fn power_of_two(n: nat) -> bool
    decreases n,
{
    n == 1 || (n >= 2 && n % 2 == 0 && power_of_two(n / 2))
}

/// Entry `(i, j)` of the matrix: -1 if the binary forms of `i` and `j` have an odd number of ones
/// in common, else 1.
// verus-lint: allow(no-new-open-spec): the matrix by its rule
pub open spec fn hadamard_sign(i: nat, j: nat) -> real
    decreases i,
{
    if i == 0 {
        1real
    } else if i % 2 == 1 && j % 2 == 1 {
        -hadamard_sign(i / 2, j / 2)
    } else {
        hadamard_sign(i / 2, j / 2)
    }
}

/// Decides `power_of_two`.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn is_power_of_two(n: u64) -> (r: bool)
    ensures
        r == power_of_two(n as nat),
    decreases n,
{
    if n == 1 {
        true
    } else if n >= 2 && n % 2 == 0 {
        is_power_of_two(n / 2)
    } else {
        false
    }
}

impl Meaning for Hadamard {
    open spec fn name() -> Seq<char> {
        "coral/hadamard"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/hadamard"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xdf,
            0xab,
            0xe3,
            0x4f,
            0x4d,
            0xa4,
            0x40,
            0x16,
            0x1c,
            0x0b,
            0x31,
            0xed,
            0xc2,
            0x77,
            0x7e,
            0x72,
            0x72,
            0x60,
            0x70,
            0x38,
            0x90,
            0x57,
            0x75,
            0x0c,
            0xde,
            0x27,
            0xc9,
            0xef,
            0x73,
            0x9d,
            0x04,
            0x52,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && power_of_two(w[1]) && w[2] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        let width = w[1] as int;
        let x = row(ins[0][0], w[1], (i / width) as nat);
        sum_range(|j: int| hadamard_sign((i % width) as nat, j as nat) * x[j], 0, width) / root(
            2,
            w[1] as real,
        )->Some_0
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 3 || w[0] < 1 || w[2] > 1 || !is_power_of_two(w[1]) {
            return None;
        }
        let n = product(w[0], w[1])?;
        let takes = vec![n];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, n))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

} // verus!
