//! The product of a row with the matrix of each expert chosen for it.
use crate::places::{check_number_format, product};
#[cfg(verus_keep_ghost)]
use crate::experts::names_experts;
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, linalg::xmv};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/expert-product`. Words: experts, chosen, in, out, own, from, count, parts, format.
/// Inputs: one row of `in`, or `chosen` rows of `in` if `own` is 1; the numbers of the `chosen`
/// experts; then the weights of the experts `from .. from + count` in order, each `out` rows of
/// `in`. They come in `parts` inputs that hold equally many experts, since a checkpoint stores one
/// tensor for all experts or one per expert.
///
/// Row `j` of the result is the `j`-th chosen expert's weight times the input row, or times input
/// row `j` if `own` is 1. It is zeros for an expert whose weight is not among the inputs: another
/// GPU has it. The operator does not require the numbers to differ: a graph feeds it the result of
/// `expert-choice`.
pub struct ExpertProduct;

/// How many rows the first input has.
// verus-lint: allow(no-new-open-spec): the word `own`
pub open spec fn rows_in(w: Seq<nat>) -> nat {
    if w[4] == 1 {
        w[1]
    } else {
        1
    }
}

/// How many experts' weights one weight input holds.
// verus-lint: allow(no-new-open-spec): the word `parts`
pub open spec fn part_size(w: Seq<nat>) -> nat {
    (w[6] as int / w[7] as int) as nat
}

/// The weight of expert `from + b`, for `b` below `count`.
// verus-lint: allow(no-new-open-spec): where `expert-product` finds a weight
pub open spec fn expert_block(w: Seq<nat>, ins: Seq<Seq<Tensor>>, b: int) -> Tensor {
    let size = part_size(w) as int;
    row(ins[2 + b / size][0], w[3] * w[2], (b % size) as nat)
}

/// Row `j` of the result.
// verus-lint: allow(no-new-open-spec): the meaning of `expert-product` at one taken expert
pub open spec fn expert_row(w: Seq<nat>, ins: Seq<Seq<Tensor>>, j: nat) -> Tensor {
    let (inner, out) = (w[2], w[3]);
    let block = ins[1][0][j as int].floor() - w[5];
    let x = row(
        ins[0][0],
        inner,
        if w[4] == 1 {
            j
        } else {
            0
        },
    );
    if 0 <= block < w[6] {
        xmv(expert_block(w, ins, block), out, inner, x)
    } else {
        zero_tensor(out)
    }
}

/// The inputs have the lengths the words give.
#[verifier::opaque]
pub open spec fn product_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& single(ins, 2 + w[7])
    &&& ins[0][0].len() == rows_in(w) * w[2] && ins[1][0].len() == w[1]
    &&& forall|k: int|
        2 <= k < ins.len() ==> (#[trigger] ins[k])[0].len() == part_size(w) * (w[3] * w[2])
}

/// The value of `expert-product`.
#[verifier::opaque]
pub open spec fn expert_product_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if product_fits(w, ins) && names_experts(ins[1][0], w[0]) {
        Some(by_row(w[1], w[3], |j: nat| expert_row(w, ins, j)))
    } else {
        None
    }
}

/// `product_fits` spelled out input by input, for words with `parts` 1: one input holds all the
/// weights.
pub proof fn lemma_fits_one_weight(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() == 9 && w[7] == 1,
    ensures
        product_fits(w, ins) <==> {
            &&& ins.len() == 3 && ins[0].len() == 1 && ins[1].len() == 1 && ins[2].len() == 1
            &&& ins[0][0].len() == rows_in(w) * w[2] && ins[1][0].len() == w[1]
            &&& ins[2][0].len() == w[6] * (w[3] * w[2])
        },
{
    vstd::arithmetic::div_mod::lemma_div_basics(w[6] as int);
    assert(part_size(w) == w[6]);
    reveal(product_fits);
    reveal(single);
}

impl Named for ExpertProduct {
    open spec fn id() -> Seq<char> {
        "coral/expert-product"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/expert-product"
    }
}

/// The lengths of the row input and of one weight input, or `None` if a product on the way
/// overflows a `u64`.
fn part_lens(w: &[u64]) -> (r: Option<(u64, u64)>)
    requires
        ExpertProduct::wf(attr_words(w@)),
    ensures
        r matches Some((x, m)) ==> {
            &&& x == rows_in(attr_words(w@)) * w@[2]
            &&& m == part_size(attr_words(w@)) * (w@[3] * w@[2])
        },
{
    let rows = if w[4] == 1 {
        w[1]
    } else {
        1
    };
    Some((product(rows, w[2])?, product(w[6] / w[7], product(w[3], w[2])?)?))
}

/// `expert-product` has a value on all-zero inputs of the lengths that the words give.
proof fn lemma_product_has_value(w: Seq<nat>, lens: Seq<u64>)
    requires
        ExpertProduct::wf(w),
        lens.len() == 2 + w[7],
        lens[0] == rows_in(w) * w[2] && lens[1] == w[1],
        forall|k: int| 2 <= k < lens.len() ==> #[trigger] lens[k] == part_size(w) * (w[3] * w[2]),
    ensures
        one_each(inputs(lens, 0real), lens),
        expert_product_exact(w, inputs(lens, 0real)) is Some,
{
    let ins = inputs(lens, 0real);
    reveal(expert_product_exact);
    lemma_inputs(lens, 0real);
    assert(ins[0][0] == level(lens[0] as nat, 0real) && ins[1][0] == level(lens[1] as nat, 0real));
    assert(product_fits(w, ins)) by {
        reveal(product_fits);
        assert forall|k: int| 2 <= k < ins.len() implies (#[trigger] ins[k])[0].len() == part_size(
            w,
        ) * (w[3] * w[2]) by {
            assert(ins[k][0] == level(lens[k] as nat, 0real));
        }
    }
    assert(names_experts(ins[1][0], w[0])) by {
        reveal(names_experts);
        assert(0real.floor() == 0);
    }
}

impl OpSpec for ExpertProduct {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), Some(PortBound::Unlimited))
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
            0x30,
            0xa9,
            0x1c,
            0x48,
            0xe2,
            0x56,
            0xc6,
            0x3e,
            0xa1,
            0xec,
            0x81,
            0x63,
            0x4c,
            0x93,
            0x97,
            0xab,
            0x36,
            0x49,
            0x5f,
            0x09,
            0x83,
            0xd5,
            0xcf,
            0xd8,
            0xee,
            0x40,
            0xc8,
            0x84,
            0x32,
            0x43,
            0x62,
            0x0c,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 9
        &&& 1 <= w[1] <= w[0]
        &&& w[2] >= 1 && w[3] >= 1 && (w[4] == 0 || w[4] == 1)
        &&& w[6] >= 1 && w[5] + w[6] <= w[0]
        &&& w[7] >= 1 && w[6] as int % w[7] as int == 0
        &&& w[8] == 0 || w[8] == 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        expert_product_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(expert_product_exact);
            lemma_by_row_lens();
        }
        Self::check(w)?;
        let (x, m) = part_lens(w)?;
        if lens.len() < 2 || (lens.len() - 2) as u64 != w[7] || lens[0] != x || lens[1] != w[1] {
            return None;
        }
        let mut k: usize = 2;
        while k < lens.len()
            invariant
                2 <= k <= lens@.len(),
                forall|i: int| 2 <= i < k ==> #[trigger] lens@[i] == m,
            decreases lens@.len() - k,
        {
            if lens[k] != m {
                return None;
            }
            k += 1;
        }
        proof {
            lemma_product_has_value(attr_words(w@), lens@);
        }
        product(w[1], w[3])
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 9 || w[1] == 0 || w[1] > w[0] || w[2] == 0 || w[3] == 0 || w[4] > 1
            || !check_number_format(w[8]) {
            return None;
        }
        if w[6] == 0 || w[7] == 0 || w[6] % w[7] != 0 || w[5] > w[0] || w[6] > w[0] - w[5] {
            return None;
        }
        Some(OpKind::Continuous)
    }
}

} // verus!
