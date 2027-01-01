//! **Attention over the last tokens and over block entries.** All heads read one row for each
//! token, and that row is both its key and its value. The output of a head is rotated back by the
//! token's own position, and passes through a shorter row that is computed group by group.
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::one_tensor_each;
use coral_op_shaped::shaped::{product, Meaning};
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, linalg::xdot, real::root, sum::sum_range};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// `coral/attend-blocks`. Words: heads, width, turned, group, window, block, chosen, format.
/// `block` is 0 without entries; otherwise it is the number of steps that one entry stands for.
///
/// **A kept row of `width` numbers is stored in three parts**: the first `width - turned` numbers
/// in a small format, one scale for each `group` of them, and the last `turned` numbers unscaled.
///
/// Inputs, in order:
/// - the queries, `heads` rows of `width`;
/// - one number for each head, the sink;
/// - the three parts of one row for each step, of which the last `window` rows are read;
/// - with a `block`, the three parts of one entry for each closed block of steps, oldest first. All
///   of them are read, and there may be none;
/// - with `chosen` at least 1, `chosen` numbers of entries. Only the entries that these numbers
///   name are read. Of the numbers, only as many count as there are entries, from the first on. A
///   number that belongs to no entry, such as -1, names none. A choice has its -1s at the end
///   (`coral/block-choice`), so this leaves out no entry that it chose.
///
/// A row or an entry is its own key and value. Its score is its dot product with the query, divided
/// by the square root of `width`. The result of a head is the sum of what it reads, each weighted
/// by the exponential of its score, divided by the sum of all these exponentials and the
/// exponential of the head's sink.
pub struct AttendBlocks;

/// How many numbers of a kept row are scaled.
// verus-lint: allow(no-new-open-spec): a size of a kept row
pub open spec fn scaled(w: Seq<nat>) -> nat {
    (w[1] - w[2]) as nat
}

/// The `m`-th row whose three parts are the inputs from `at` on: the scaled numbers multiplied by
/// their scales, then the unscaled ones.
// verus-lint: allow(no-new-open-spec): a kept row from its parts
pub open spec fn kept_row(w: Seq<nat>, ins: Seq<Seq<Tensor>>, at: int, m: int) -> Tensor {
    Seq::new(
        w[1],
        |e: int|
            if e < scaled(w) {
                ins[at][m][e] * ins[at + 1][m][e / w[3] as int]
            } else {
                ins[at + 2][m][e - scaled(w)]
            },
    )
}

/// The sum of `f` over exactly the rows of the window and the entries that are read.
#[verifier::opaque]
pub open spec fn over_read(w: Seq<nat>, ins: Seq<Seq<Tensor>>, f: spec_fn(Tensor) -> real) -> real {
    let (count, last) = (
        ins[2].len(),
        if ins[2].len() <= w[4] {
            ins[2].len()
        } else {
            w[4]
        },
    );
    let window = sum_range(|m: int| f(kept_row(w, ins, 2, m)), count - last, count as int);
    let entry = |j: int| f(kept_row(w, ins, 5, j));
    let entries = if w[5] == 0 {
        0real
    } else if w[6] == 0 {
        sum_range(entry, 0, ins[5].len() as int)
    } else {
        sum_range(
            |c: int|
                if c < ins[5].len() && 0 <= ins[8][0][c].floor() < ins[5].len() {
                    entry(ins[8][0][c].floor())
                } else {
                    0real
                },
            0,
            w[6] as int,
        )
    };
    window + entries
}

/// The exponential of the score of `x`, a row or an entry, for the query `q` of a head.
// verus-lint: allow(no-new-open-spec): one term of attention
pub open spec fn pull(q: Tensor, x: Tensor, width: nat) -> real {
    exp(xdot(q, x) / root(2, width as real)->Some_0)
}

/// Each of the rows from input `at` on has all three of its parts.
// verus-lint: allow(no-new-open-spec): as many scales and unscaled numbers as rows
pub open spec fn whole_rows(ins: Seq<Seq<Tensor>>, at: int) -> bool {
    ins[at + 1].len() == ins[at].len() && ins[at + 2].len() == ins[at].len()
}

impl Meaning for AttendBlocks {
    open spec fn name() -> Seq<char> {
        "coral/attend-blocks"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/attend-blocks"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xde,
            0xa9,
            0x34,
            0xef,
            0x52,
            0x43,
            0xd9,
            0x7c,
            0x8f,
            0x2b,
            0x27,
            0xb6,
            0xbd,
            0xc4,
            0x91,
            0xf8,
            0x2d,
            0x97,
            0x02,
            0x16,
            0xa6,
            0x6f,
            0x63,
            0x3e,
            0xc6,
            0xa8,
            0x0f,
            0xbd,
            0xdd,
            0x06,
            0xcf,
            0x81,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        &&& w.len() == 8 && w[0] >= 1 && 1 <= w[2] < w[1] && w[3] >= 1 && scaled(w) % w[3] == 0
        &&& w[4] >= 1 && (w[5] == 0 ==> w[6] == 0) && w[7] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        let kept = seq![scaled(w), scaled(w) / w[3], w[2]];
        let near = seq![w[0] * w[1], w[0]] + kept;
        if w[5] == 0 {
            near
        } else if w[6] == 0 {
            near + kept
        } else {
            (near + kept).push(w[6])
        }
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        &&& ins[0].len() == 1 && ins[1].len() == 1 && ins[2].len() >= 1 && whole_rows(ins, 2)
        &&& w[5] != 0 ==> whole_rows(ins, 5)
        &&& w[6] != 0 ==> ins[8].len() == 1
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        let (h, e) = (i / w[1] as int, i % w[1] as int);
        let q = row(ins[0][0], w[1], h as nat);
        over_read(w, ins, |x: Tensor| pull(q, x, w[1]) * x[e]) / (over_read(
            w,
            ins,
            |x: Tensor| pull(q, x, w[1]),
        ) + exp(ins[1][0][h]))
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 8 || w[0] < 1 || w[2] < 1 || w[2] >= w[1] || w[3] < 1 || (w[1] - w[2]) % w[3]
            != 0 {
            return None;
        }
        if w[4] < 1 || (w[5] == 0 && w[6] != 0) || w[7] > 1 {
            return None;
        }
        let n = product(w[0], w[1])?;
        let (codes, scales) = (w[1] - w[2], (w[1] - w[2]) / w[3]);
        let takes = if w[5] == 0 {
            vec![n, w[0], codes, scales, w[2]]
        } else if w[6] == 0 {
            vec![n, w[0], codes, scales, w[2], codes, scales, w[2]]
        } else {
            vec![n, w[0], codes, scales, w[2], codes, scales, w[2], w[6]]
        };
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, n))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
    }
}

/// `coral/attend-block`: the attention of a block of draft tokens. Words: heads, width, turned,
/// group, window, each, format. Inputs: the queries, the sinks, and the three parts of one kept row
/// for each step, as for [`AttendBlocks`]. A block is `each` tokens that are proposed together, the
/// last ones of the request. Each of them reads the same rows: the last `window` before the block
/// and the whole block.
///
/// **The formula is over the rows that the operator is given.** The kernel's contract
/// (`coral_kernel_contract_parts::drafted::attend_own_block`) gives it, for each token of the
/// block, the window, except the rows before position `first_row` of the request, and the whole
/// block, including the tokens after that one. It states the kernel's result for these rows. A node
/// of a graph reads no step after its own. So the node gives a token only the past and the block up
/// to that token: fewer rows than the contract names, and therefore a different value from the
/// kernel's. Such a node occurs only in the graph of a drafter, whose plans state no value, and
/// each draft token is verified against the token that the model itself picks.
pub struct AttendBlock;

/// The words of [`AttendBlocks`] for the same rows, with the past and the block as one window and
/// no entries.
// verus-lint: allow(no-new-open-spec): the words of the operator whose formula this one has
pub open spec fn past_and_block(w: Seq<nat>) -> Seq<nat> {
    seq![w[0], w[1], w[2], w[3], w[4] + w[5], 0, 0, w[6]]
}

impl Meaning for AttendBlock {
    open spec fn name() -> Seq<char> {
        "coral/attend-block"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/attend-block"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xd2,
            0x9e,
            0xe5,
            0x66,
            0x52,
            0x06,
            0x2b,
            0x07,
            0xe3,
            0x41,
            0x73,
            0xe1,
            0xc6,
            0x6d,
            0xd3,
            0x1e,
            0xd6,
            0xc3,
            0xb8,
            0x80,
            0x0c,
            0x46,
            0x39,
            0x1d,
            0xb4,
            0x0d,
            0x5c,
            0xb2,
            0x4f,
            0x43,
            0x6f,
            0xe7,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        &&& w.len() == 7 && w[0] >= 1 && 1 <= w[2] < w[1] && w[3] >= 1 && scaled(w) % w[3] == 0
        &&& w[4] >= 1 && w[5] >= 1 && w[6] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1], w[0], scaled(w), scaled(w) / w[3], w[2]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        ins[0].len() == 1 && ins[1].len() == 1 && ins[2].len() >= 1 && whole_rows(ins, 2)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        AttendBlocks::at(past_and_block(w), ins, i)
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 7 || w[0] < 1 || w[2] < 1 || w[2] >= w[1] || w[3] < 1 || (w[1] - w[2]) % w[3]
            != 0 {
            return None;
        }
        if w[4] < 1 || w[5] < 1 || w[6] > 1 {
            return None;
        }
        let n = product(w[0], w[1])?;
        let takes = vec![n, w[0], w[1] - w[2], (w[1] - w[2]) / w[3], w[2]];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, n))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
    }
}

/// `coral/unrotate-pairs`. Words: heads, dim, format. Inputs: `heads` rows of `dim`; `dim / 2`
/// cosines; as many sines. Elements `2 i` and `2 i + 1` of a head are rotated back by angle `i`:
/// the same as `coral/rotate-pairs` with the sines negated.
pub struct UnrotatePairs;

impl Meaning for UnrotatePairs {
    open spec fn name() -> Seq<char> {
        "coral/unrotate-pairs"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/unrotate-pairs"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xb6,
            0xc1,
            0x52,
            0x87,
            0x17,
            0x0b,
            0x6d,
            0x72,
            0x04,
            0x78,
            0xd6,
            0xd6,
            0xf8,
            0x04,
            0x44,
            0x42,
            0x9c,
            0x7c,
            0x2a,
            0x9e,
            0x17,
            0xad,
            0xf9,
            0x70,
            0x8c,
            0x5f,
            0x28,
            0x2c,
            0x3d,
            0x14,
            0xbc,
            0x1b,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 2 && w[1] % 2 == 0 && w[2] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1], w[1] / 2, w[1] / 2]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        let (x, e) = (row(ins[0][0], w[1], (i / w[1] as int) as nat), i % w[1] as int);
        x[e] * ins[1][0][e / 2] + (if e % 2 == 0 {
            x[e + 1]
        } else {
            -x[e - 1]
        }) * ins[2][0][e / 2]
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 3 || w[0] < 1 || w[1] < 2 || w[1] % 2 != 0 || w[2] > 1 {
            return None;
        }
        let n = product(w[0], w[1])?;
        let takes = vec![n, w[1] / 2, w[1] / 2];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, n))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

/// `coral/grouped-matmul`. Words: groups, out, in, format. Inputs: a row of `groups * in` numbers;
/// a weight of `groups * out` rows of `in`. Part `g` of the row is multiplied by rows `g * out` to
/// `(g + 1) * out` of the weight, the last one excluded.
pub struct GroupedMatmul;

impl Meaning for GroupedMatmul {
    open spec fn name() -> Seq<char> {
        "coral/grouped-matmul"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/grouped-matmul"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x06,
            0x71,
            0xd1,
            0x9b,
            0x4b,
            0xdd,
            0x7f,
            0x21,
            0x24,
            0x99,
            0x94,
            0x4b,
            0x42,
            0x91,
            0x19,
            0xbc,
            0xa5,
            0xde,
            0xb5,
            0x02,
            0xf6,
            0x8f,
            0x6f,
            0x6a,
            0x7f,
            0x46,
            0x5b,
            0x2d,
            0xc9,
            0x8e,
            0xbf,
            0xf5,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[2], w[0] * w[1] * w[2]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        xdot(row(ins[1][0], w[2], i as nat), row(ins[0][0], w[2], (i / w[1] as int) as nat))
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 4 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] > 1 {
            return None;
        }
        let out = product(w[0], w[1])?;
        let takes = vec![product(w[0], w[2])?, product(out, w[2])?];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, out))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

} // verus!
