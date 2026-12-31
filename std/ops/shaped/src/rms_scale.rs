//! A norm without a weight: each number over the root of the mean of its row's squares.
#[cfg(verus_keep_ghost)]
use crate::shaped::one_tensor_each;
use crate::shaped::{product, Meaning};
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, norm::mean_square, real::root};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The square root of `epsilon` plus the mean of the squares of `x`.
// verus-lint: allow(no-new-open-spec): the divisor of a norm without a weight
pub open spec fn spread(x: Tensor, epsilon: real) -> real {
    root(2, mean_square(x) + epsilon)->Some_0
}

/// `coral/rms-scale`. Words: rows, width, epsilon as numerator and denominator, format. Input:
/// `rows` rows of `width`. Each number is divided by the square root of epsilon plus the mean of
/// its row's squares: a norm without a weight.
pub struct RmsScale;

impl Meaning for RmsScale {
    open spec fn name() -> Seq<char> {
        "coral/rms-scale"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/rms-scale"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xf2,
            0xd9,
            0x57,
            0x4d,
            0x51,
            0x4c,
            0x65,
            0xc3,
            0xab,
            0xd9,
            0xf1,
            0x41,
            0xb4,
            0x86,
            0x2e,
            0x4d,
            0x3c,
            0x91,
            0xc6,
            0x7d,
            0x20,
            0xad,
            0x81,
            0xee,
            0x67,
            0x23,
            0x2a,
            0x98,
            0x48,
            0x05,
            0x2c,
            0xa7,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && w[4] <= 1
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
        ins[0][0][i] / spread(
            row(ins[0][0], w[1], (i / w[1] as int) as nat),
            w[2] as real / w[3] as real,
        )
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 5 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] < 1 || w[4] > 1 {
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
