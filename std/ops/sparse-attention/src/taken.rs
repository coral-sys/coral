//! **Attention over the last tokens and over the entries that a choice has taken**, where the
//! choice is a truth for each entry and not a list of numbers (`coral/choice-by-scores`).
use crate::attend::AttendBlocks;
#[cfg(verus_keep_ghost)]
use crate::attend::{scaled, whole_rows};
use coral_op_shaped::shaped::Meaning;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;
use vstd::prelude::*;

verus! {

/// `coral/attend-taken-blocks`. Words: heads, width, turned, group, window, block, words, format.
/// Inputs: those of [`AttendBlocks`] with entries, and in place of the numbers of the chosen
/// entries `words` whole numbers, each with the truths of 32 entries in its lowest bits. **Entry
/// `j` is read if bit `j % 32` of number `j / 32` is set.** All else is as for [`AttendBlocks`].
pub struct AttendTakenBlocks;

/// Bit `i` of the whole number `x`.
// verus-lint: allow(no-new-open-spec): what a truth is
pub open spec fn bit_of(x: real, i: int) -> bool {
    x.floor() / pow2(i as nat) as int % 2 == 1
}

/// Entry `j` is taken by the truths `t`.
// verus-lint: allow(no-new-open-spec): the layout of the truths
pub open spec fn is_taken_by(t: Tensor, j: int) -> bool {
    bit_of(t[j / 32], j % 32)
}

/// The truths of `n` entries as [`AttendBlocks`] is given a choice: `n` numbers, that of each entry
/// that is taken at its own place, and -1 at the others.
// verus-lint: allow(no-new-open-spec): the same choice in the other form
pub open spec fn as_names(t: Tensor, n: nat) -> Tensor {
    Seq::new(
        n,
        |j: int|
            if is_taken_by(t, j) {
                j as real
            } else {
                -1real
            },
    )
}

/// The words of the [`AttendBlocks`] that reads as many numbers as there are entries.
// verus-lint: allow(no-new-open-spec): the words of the operator whose formula this one has
pub open spec fn with_names(w: Seq<nat>, n: nat) -> Seq<nat> {
    seq![w[0], w[1], w[2], w[3], w[4], w[5], n, w[7]]
}

/// Its inputs.
// verus-lint: allow(no-new-open-spec): the inputs of the operator whose formula this one has
pub open spec fn names_for(ins: Seq<Seq<Tensor>>) -> Seq<Seq<Tensor>> {
    ins.update(8, seq![as_names(ins[8][0], ins[5].len())])
}

impl Meaning for AttendTakenBlocks {
    open spec fn name() -> Seq<char> {
        "coral/attend-taken-blocks"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/attend-taken-blocks"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xaa,
            0x05,
            0x2c,
            0x42,
            0x79,
            0x21,
            0xb5,
            0x86,
            0xf6,
            0xac,
            0x46,
            0x8e,
            0x97,
            0x5f,
            0x57,
            0x54,
            0x0c,
            0x12,
            0xb0,
            0x2e,
            0x86,
            0x5f,
            0x66,
            0x99,
            0xdb,
            0x07,
            0xd7,
            0xd8,
            0x32,
            0x05,
            0xf6,
            0x50,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        &&& w.len() == 8 && w[0] >= 1 && 1 <= w[2] < w[1] && w[3] >= 1 && scaled(w) % w[3] == 0
        &&& w[4] >= 1 && w[5] >= 1 && w[6] >= 1 && w[7] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        AttendBlocks::takes(w)
    }

    /// There is a truth for each entry.
    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        AttendBlocks::counts(w, ins) && ins[5].len() <= 32 * w[6]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        AttendBlocks::at(with_names(w, ins[5].len()), names_for(ins), i)
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 8 || w[5] == 0 || w[6] == 0 {
            return None;
        }
        AttendBlocks::sizes(w)
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        let kept = seq![scaled(w), scaled(w) / w[3], w[2]];
        let near = seq![w[0] * w[1], w[0]] + kept;
        assert(near.len() == 5 && (near + kept).push(w[6]).len() == 9);
        assert(ins[0].len() == 1 && ins[1].len() == 1 && ins[2].len() == 1 && ins[3].len() == 1
            && ins[4].len() == 1 && ins[5].len() == 1 && ins[6].len() == 1 && ins[7].len() == 1
            && ins[8].len() == 1);
    }
}

} // verus!
