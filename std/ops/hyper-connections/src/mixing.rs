//! **The copies of the hidden row** (hyper-connections). Each half of a layer works on one row, a
//! weighted sum of the copies. Its result is added to every copy, and the old copies are mixed by a
//! matrix whose rows and columns each add up to 1, or nearly: the matrix is balanced a fixed number
//! of times. The weights and the matrix are computed from the copies themselves, at every token.
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::one_tensor_each;
use coral_op_shaped::shaped::{product, Meaning};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::row,
    linalg::{xcol, xdot},
    sum::sum,
    vector::softmax,
};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::rms_scale::spread;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The sigmoid.
// verus-lint: allow(no-new-open-spec): a real function by its formula
pub open spec fn sigmoid(x: real) -> real {
    1real / (1real + exp(-x))
}

/// Number `i` from which the mixing is computed: the dot product of row `i` of the weight `f` with
/// all copies, divided by their `spread`.
// verus-lint: allow(no-new-open-spec): one step of the meaning of the mixing
pub open spec fn mix_input(x: Tensor, f: Tensor, i: int, epsilon: real) -> real {
    xdot(row(f, x.len(), i as nat), x) / spread(x, epsilon)
}

/// Each number of the matrix `a`, `k` by `k`, divided by the sum of its column plus `epsilon`.
// verus-lint: allow(no-new-open-spec): one half of a balancing
pub open spec fn by_columns(a: Tensor, k: nat, epsilon: real) -> Tensor {
    Seq::new(k * k, |i: int| a[i] / (sum(xcol(a, k, k, (i % k as int) as nat)) + epsilon))
}

/// Each number divided by the sum of its row plus `epsilon`.
// verus-lint: allow(no-new-open-spec): the other half
pub open spec fn by_rows(a: Tensor, k: nat, epsilon: real) -> Tensor {
    Seq::new(k * k, |i: int| a[i] / (sum(row(a, k, (i / k as int) as nat)) + epsilon))
}

/// `a` after `n` balancing rounds, each by rows and then by columns.
// verus-lint: allow(no-new-open-spec): the balancing of the mixing's matrix
pub open spec fn balanced(a: Tensor, k: nat, epsilon: real, n: nat) -> Tensor
    decreases n,
{
    if n == 0 {
        a
    } else {
        by_columns(by_rows(balanced(a, k, epsilon, (n - 1) as nat), k, epsilon), k, epsilon)
    }
}

/// `coral/hyper-weights`. Words: copies, width, rounds, the epsilon of the norm and that of the
/// weights, each as numerator and denominator, format. Inputs: the copies, `copies` rows of
/// `width`; the weight `f`, `(2 + copies) * copies` rows, each as long as all the copies together;
/// three scales; and one offset for each row of `f`.
///
/// `z[i]` is the number of row `i` of `f` (`mix_input`), multiplied by a scale, plus the row's
/// offset. The first `copies` of them use the first scale and give the input weights,
/// `sigmoid(z) + epsilon`. The next `copies` use the second scale and give the output weights,
/// `2 sigmoid(z)`. The others use the third scale and give the matrix: the softmax of each row plus
/// `epsilon`. Each number of it is divided by the sum of its column plus `epsilon`, and the matrix
/// is then balanced `rounds - 1` times.
pub struct HyperWeights;

/// `z[i]`: number `i` before the sigmoid or the softmax that turns it into a weight.
// verus-lint: allow(no-new-open-spec): one step of the meaning of `hyper-weights`
pub open spec fn mix_level(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
    let part = if i < w[0] {
        0int
    } else if i < 2 * w[0] {
        1int
    } else {
        2int
    };
    mix_input(ins[0][0], ins[1][0], i, w[3] as real / w[4] as real) * ins[2][0][part] + ins[3][0][i]
}

/// The matrix before it is balanced: the softmax of each row plus `epsilon`.
// verus-lint: allow(no-new-open-spec): one step of the meaning of `hyper-weights`
pub open spec fn mix_start(w: Seq<nat>, ins: Seq<Seq<Tensor>>, epsilon: real) -> Tensor {
    let k = w[0] as int;
    Seq::new(
        w[0] * w[0],
        |i: int|
            softmax(Seq::new(w[0], |c: int| mix_level(w, ins, 2 * k + i / k * k + c)))[i % k]
                + epsilon,
    )
}

impl Meaning for HyperWeights {
    open spec fn name() -> Seq<char> {
        "coral/hyper-weights"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/hyper-weights"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x4d,
            0x5f,
            0xbf,
            0x1f,
            0x11,
            0x52,
            0x26,
            0x6b,
            0x60,
            0x45,
            0x96,
            0xc6,
            0x84,
            0x86,
            0xec,
            0xac,
            0x52,
            0x2f,
            0x82,
            0x21,
            0x88,
            0x58,
            0x4b,
            0xaa,
            0x32,
            0x1f,
            0x3e,
            0x9a,
            0x2f,
            0xbb,
            0x72,
            0x64,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        &&& w.len() == 8 && w[7] <= 1
        &&& forall|i: int| 0 <= i < 7 ==> #[trigger] w[i] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        let mix = (2 + w[0]) * w[0];
        seq![w[0] * w[1], mix * (w[0] * w[1]), 3, mix]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        (2 + w[0]) * w[0]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        let (k, epsilon) = (w[0], w[5] as real / w[6] as real);
        if i < k {
            sigmoid(mix_level(w, ins, i)) + epsilon
        } else if i < 2 * k {
            2real * sigmoid(mix_level(w, ins, i))
        } else {
            balanced(
                by_columns(mix_start(w, ins, epsilon), k, epsilon),
                k,
                epsilon,
                (w[2] - 1) as nat,
            )[i - 2 * k]
        }
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 8 || w[7] > 1 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] < 1 || w[4] < 1
            || w[5] < 1 || w[6] < 1 {
            return None;
        }
        let mix = product(w[0].checked_add(2)?, w[0])?;
        let all = product(w[0], w[1])?;
        let takes = vec![all, product(mix, all)?, 3, mix];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, mix))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

/// `coral/hyper-last`. Words: copies, width, the two epsilons, each as numerator and denominator,
/// format. Inputs: the copies; a weight with one row for each copy; one scale; one offset for each
/// copy. The result is the weights by which the copies after the last layer are added:
/// `sigmoid(z) + epsilon`, like the input weights of a layer's half.
pub struct HyperLast;

impl Meaning for HyperLast {
    open spec fn name() -> Seq<char> {
        "coral/hyper-last"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/hyper-last"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x20,
            0x75,
            0x3e,
            0xa6,
            0xb9,
            0xa7,
            0x7d,
            0x7b,
            0xdd,
            0x86,
            0x49,
            0x0d,
            0xcf,
            0xac,
            0x3a,
            0x1b,
            0x5d,
            0x0a,
            0x2d,
            0xe0,
            0x0e,
            0xd1,
            0x3f,
            0xb4,
            0xd8,
            0xe0,
            0x05,
            0x3b,
            0x80,
            0xf5,
            0x6b,
            0x4f,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        &&& w.len() == 7 && w[6] <= 1
        &&& forall|i: int| 0 <= i < 6 ==> #[trigger] w[i] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1], w[0] * (w[0] * w[1]), 1, w[0]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        let z = mix_input(ins[0][0], ins[1][0], i, w[2] as real / w[3] as real) * ins[2][0][0]
            + ins[3][0][i];
        sigmoid(z) + w[4] as real / w[5] as real
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 7 || w[6] > 1 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] < 1 || w[4] < 1
            || w[5] < 1 {
            return None;
        }
        let all = product(w[0], w[1])?;
        let takes = vec![all, product(w[0], all)?, 1, w[0]];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[0]))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

/// `coral/hyper-in`. Words: copies, width, format. Inputs: the copies; one weight for each copy.
/// The result is their weighted sum.
pub struct HyperIn;

impl Meaning for HyperIn {
    open spec fn name() -> Seq<char> {
        "coral/hyper-in"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/hyper-in"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xc0,
            0xcd,
            0xf1,
            0x6d,
            0x22,
            0xed,
            0x51,
            0x88,
            0xb6,
            0x9e,
            0xa7,
            0x33,
            0xf1,
            0x02,
            0xef,
            0x91,
            0xf1,
            0x1d,
            0x87,
            0x2c,
            0x38,
            0xae,
            0xe7,
            0xbf,
            0x9a,
            0xb6,
            0xf5,
            0x88,
            0x93,
            0xf8,
            0xe6,
            0x4b,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && w[2] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1], w[0]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        xdot(ins[1][0], xcol(ins[0][0], w[0], w[1], i as nat))
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 3 || w[0] < 1 || w[1] < 1 || w[2] > 1 {
            return None;
        }
        let takes = vec![product(w[0], w[1])?, w[0]];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[1]))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

/// `coral/hyper-out`. Words: copies, width, format. Inputs: the result of a layer's half, `width`
/// numbers; the old copies; one weight for each copy; and the matrix, row by row. New copy `c` is
/// the result times weight `c`, plus the sum of the old copies weighted by **column** `c` of the
/// matrix.
pub struct HyperOut;

impl Meaning for HyperOut {
    open spec fn name() -> Seq<char> {
        "coral/hyper-out"@
    }

    fn name_exec() -> (s: &'static str) {
        "coral/hyper-out"
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x42,
            0xfd,
            0x70,
            0x3d,
            0xf3,
            0x3f,
            0xb4,
            0x0e,
            0xa2,
            0xf3,
            0xe4,
            0x7e,
            0x41,
            0x32,
            0xe8,
            0xaa,
            0x45,
            0xfa,
            0xbb,
            0x52,
            0x60,
            0xf2,
            0xeb,
            0xd5,
            0x18,
            0x8a,
            0xf8,
            0xe6,
            0x9f,
            0xfe,
            0x25,
            0x16,
        ]
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && w[2] <= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[1], w[0] * w[1], w[0], w[0] * w[0]]
    }

    open spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_tensor_each(ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real {
        let (copy, e) = (i / w[1] as int, i % w[1] as int);
        ins[2][0][copy] * ins[0][0][e] + xdot(
            xcol(ins[3][0], w[0], w[0], copy as nat),
            xcol(ins[1][0], w[0], w[1], e as nat),
        )
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 3 || w[0] < 1 || w[1] < 1 || w[2] > 1 {
            return None;
        }
        let all = product(w[0], w[1])?;
        let takes = vec![w[1], all, w[0], product(w[0], w[0])?];
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, all))
    }

    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
    }
}

} // verus!
