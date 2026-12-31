//! A gated activation with a limit: the SiLU of a gate, times an up, where both are cut at the
//! limit. A gate far below 0 is not cut.
#[cfg(verus_keep_ghost)]
use crate::shaped::one_tensor_each;
use crate::shaped::Meaning;
#[cfg(verus_keep_ghost)]
use coral_math::vector::silu;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// `coral/cut-gated-silu`. Words: length, a limit as numerator and denominator, format. Inputs:
/// `length` gates; as many ups. The result is `silu(gate) up`, where a gate above the limit counts
/// as the limit, and an up beyond the limit on either side as the limit on that side. A gate far
/// below 0 is not cut.
pub struct CutGatedSilu;

/// `x`, or the limit where that is less.
// verus-lint: allow(no-new-open-spec): the cut of a gate
pub open spec fn at_most(x: real, limit: real) -> real {
    if x <= limit {
        x
    } else {
        limit
    }
}

/// `x`, cut to the range from `-limit` to `limit`.
// verus-lint: allow(no-new-open-spec): the cut of an up
pub open spec fn within(x: real, limit: real) -> real {
    if x < -limit {
        -limit
    } else {
        at_most(x, limit)
    }
}

impl Meaning for CutGatedSilu {
    open spec fn name() -> Seq<char> {
        "coral/cut-gated-silu"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/cut-gated-silu"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x34,
            0x63,
            0xda,
            0xcb,
            0x72,
            0x57,
            0x68,
            0xa4,
            0xa9,
            0xa8,
            0x10,
            0x4c,
            0x4b,
            0x9e,
            0x55,
            0xad,
            0x27,
            0xc7,
            0xd8,
            0x15,
            0x0a,
            0xd7,
            0xf8,
            0x5c,
            0x98,
            0xf6,
            0x9e,
            0xdb,
            0x83,
            0x9b,
            0x28,
            0x0c,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0], w[0]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        let limit = w[1] as real / w[2] as real;
        silu(at_most(ins[0][0][i], limit)) * within(ins[1][0][i], limit)
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 4 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] > 1 {
            return None;
        }
        let takes = vec![w[0], w[0]];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[0]))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

} // verus!
